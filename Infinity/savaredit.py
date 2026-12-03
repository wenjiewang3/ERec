"""Paper-based SAVAREdit reimplementation (arXiv:2603.28367v1).

Implements CFTL, FFN feature blending, SPSA warmup, and REINFORCE AFI.
This is independent code, not author code or an exact reproduction of the
unpublished supplementary settings. All choices are recorded by the runner.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from sava_runtime import InfinityEditor
from sava_runtime import MultiPromptConditioning


@dataclass(frozen=True)
class Settings:
    # One global preset for every editing type; no category enters this class.
    gamma: int = 0
    tau_coarse: float = 0.1
    tau_fine: float = 0.3
    cfg: float = 3.0
    temperature: float = 1.0
    lambda_clip: float = 3.0
    lambda_ssim: float = 1.0
    spsa_steps: int = 2
    spsa_lr: float = 0.2
    spsa_epsilon: float = 0.1
    pg_steps: int = 2
    pg_batch_size: int = 2
    pg_lr: float = 0.03
    initial_injection: float = 0.5
    initial_scale_begin: int = 5
    initial_scale_end: int = 8
    initial_layer: int = 0
    feature_cache_device: str = "cpu"
    gradient_checkpointing: bool = True
    seed: int = 42


def cftl_mask(source_probability, target_probability, source_bits, coarse, fine):
    """Eq.4/6/10; spatial coarse mask uses mean probability drop over bits.

    The paper leaves the bit-to-spatial reduction unspecified. Mean reduction
    is an explicit implementation choice, not an attributed author setting.
    Inputs have shape [1, spatial_positions, bits, 2] and [1, positions, bits].
    """
    indices = source_bits.long().unsqueeze(-1)
    drop = source_probability.gather(-1, indices).squeeze(-1)
    drop = drop - target_probability.gather(-1, indices).squeeze(-1)
    spatial_mask = drop.mean(dim=-1, keepdim=True) > coarse
    bit_mask = drop > fine
    return spatial_mask & bit_mask, drop


class SAVAREdit(InfinityEditor):
    def __init__(self, model, vae, text_encoder, text_tokenizer, *, settings=None, device="cuda:0"):
        super().__init__(model, vae, text_encoder, text_tokenizer, device=device, dtype=torch.bfloat16)
        self.settings = settings or Settings()
        self.model.requires_grad_(False)
        self.vae.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        if model.apply_spatial_patchify or not model.use_bit_label:
            raise ValueError("This audited implementation requires d32 bit labels, no spatial patchify")
        self.blocks = list(model.unregistered_blocks)
        self.handles = []
        self.mode = None
        self.current_scale = 0
        self.weights = None
        self.source_features = {}
        self.teacher_source_features = {}
        self.scale_sizes = []
        # Nonfused FFN supports autograd in eval and the same equations.
        for layer, block in enumerate(self.blocks):
            if hasattr(block.ffn, "fused_mlp_func"):
                block.ffn.fused_mlp_func = None
            self.handles.append(block.ffn.register_forward_hook(self._make_hook(layer)))

    def _make_hook(self, layer):
        def hook(module, inputs, output):
            if self.mode == "source_capture":
                self.source_features[self.current_scale, layer] = output.detach().to(
                    self.settings.feature_cache_device,
                )
                return output
            if self.mode == "target":
                source = self.source_features[self.current_scale, layer].to(output.device)
                weight = self.weights[self.current_scale, layer].to(output.dtype)
                return weight * source + (1 - weight) * output
            if self.mode == "teacher":
                source = self.teacher_source_features[layer].to(output.device)
                if source.shape != output.shape:
                    raise ValueError(f"teacher feature alignment failed: {source.shape} != {output.shape}")
                weight = torch.repeat_interleave(self.weights[:, layer], self.scale_sizes)
                weight = weight.view(1, -1, 1).to(output.dtype)
                return weight * source + (1 - weight) * output
            return output
        return hook

    @torch.no_grad()
    def _native_conditioning(self, prompt):
        text = self.encode_text(prompt)
        kv, lens, cu, max_len = text
        native_null = kv.clone()
        offset = 0
        for length in lens:
            native_null[offset:offset + length] = self.model.cfg_uncond[:length]
            offset += length
        positive = self._prepare_text_conditioning(text)
        null = self._prepare_text_conditioning((native_null, lens, cu, max_len))
        cond = torch.cat([positive[0], null[0]], dim=0)
        gss = torch.cat([positive[1], null[1]], dim=0)
        ca = (
            torch.cat([positive[2][0], null[2][0]], dim=0),
            torch.cat([positive[2][1], null[2][1][1:] + positive[2][1][-1]]),
            max(positive[2][2], null[2][2]),
        )
        return MultiPromptConditioning(cond, gss, ca, bs=2, n_prompts=2, per_branch_B=1)

    def _initial_state(self, conditioning):
        return (conditioning.cond_BD.unsqueeze(1) + self.model.pos_start.expand(2, 1, -1)).to(self.dtype)

    def _code(self, bits, pn):
        indices = bits.reshape(1, pn[1], pn[2], -1).unsqueeze(1)
        return self.vae.quantizer.lfq.indices_to_codes(indices, label_type="bit_label")

    def _next_input(self, codes, next_size):
        raw = F.interpolate(codes, size=next_size, mode=self.vae.quantizer.z_interplote_up).squeeze(-3)
        raw = raw.reshape(1, raw.shape[1], -1).permute(0, 2, 1)
        return self.model.word_embed(self.model.norm0_ve(raw)).repeat(2, 1, 1)

    def _guided(self, logits, positions):
        logits = logits.float().reshape(2, positions, -1, 2)
        guided = logits[1:2] + self.settings.cfg * (logits[0:1] - logits[1:2])
        return guided / self.settings.temperature

    @torch.no_grad()
    def prepare_source(self, image, source_prompt, target_prompt, schedule):
        self.schedule = [tuple(pn) for pn in schedule]
        if len(self.schedule) != 13 or any(pn[0] != 1 for pn in self.schedule):
            raise ValueError("SAVAREdit source settings expect the 13-scale pn=1M schedule")
        self.scale_sizes = torch.tensor([pn[1] * pn[2] for pn in schedule], device=self.device)
        with torch.autocast("cuda", enabled=False):
            # Matches the existing controlled ERec encoder precision.
            self.source_bits = [b.reshape(1, pn[1] * pn[2], -1).long() for b, pn in zip(
                self.vae.encode(image.float(), scale_schedule=self.schedule)[3], self.schedule,
            )]
        self.source_conditioning = self._native_conditioning(source_prompt)
        self.target_conditioning = self._native_conditioning(target_prompt)
        self.source_features.clear()
        self.teacher_source_features.clear()
        self.source_probabilities = []
        state = self._initial_state(self.source_conditioning)
        total_codes = 0
        self.mode = "source_capture"
        self._enable_kv_caching(True)
        try:
            for si, pn in enumerate(self.schedule):
                self.current_scale = si
                hidden = self._forward_blocks(state, self.source_conditioning.cond_BD_gss,
                    self.source_conditioning.ca_kv, self.schedule, si)
                logits = self._get_logits(hidden, self.source_conditioning.cond_BD)
                self.source_probabilities.append(self._guided(logits, pn[1] * pn[2]).softmax(-1).detach())
                total_codes = total_codes + F.interpolate(self._code(self.source_bits[si], pn),
                    size=self.schedule[-1], mode=self.vae.quantizer.z_interplote_up)
                if si < len(self.schedule) - 1:
                    state = self._next_input(total_codes, self.schedule[si + 1])
        finally:
            self.mode = None
            self._enable_kv_caching(False)
        for layer in range(len(self.blocks)):
            self.teacher_source_features[layer] = torch.cat(
                [self.source_features[si, layer] for si in range(len(self.schedule))], dim=1,
            )
        self.source_feature_bytes = sum(t.numel() * t.element_size() for t in self.source_features.values())

    @torch.no_grad()
    def rollout(self, weights, seed, *, trajectory=False):
        self.weights = weights
        self.mode = "target"
        state = self._initial_state(self.target_conditioning)
        rng = torch.Generator(device=self.device).manual_seed(seed)
        total_codes = 0
        actions, selections, masks, observed_logits, scales = [], [], [], [], []
        self._enable_kv_caching(True)
        try:
            for si, pn in enumerate(self.schedule):
                self.current_scale = si
                hidden = self._forward_blocks(state, self.target_conditioning.cond_BD_gss,
                    self.target_conditioning.ca_kv, self.schedule, si)
                logits = self._guided(self._get_logits(hidden, self.target_conditioning.cond_BD), pn[1] * pn[2])
                probability = logits.softmax(-1)
                sampled = torch.bernoulli(probability[..., 1], generator=rng).long()
                mask, drop = cftl_mask(self.source_probabilities[si], probability,
                    self.source_bits[si], self.settings.tau_coarse, self.settings.tau_fine)
                if si < self.settings.gamma:
                    mask.zero_()
                selected = torch.where(mask, sampled, self.source_bits[si])
                actions.append(sampled.detach())
                selections.append(selected.detach())
                masks.append(mask.detach())
                if trajectory:
                    observed_logits.append(logits.detach().cpu())
                scales.append({"scale_idx": si, "mask_fraction": mask.float().mean().item(),
                    "bit_change_fraction": (selected != self.source_bits[si]).float().mean().item()})
                total_codes = total_codes + F.interpolate(self._code(selected, pn),
                    size=self.schedule[-1], mode=self.vae.quantizer.z_interplote_up)
                if si < len(self.schedule) - 1:
                    state = self._next_input(total_codes, self.schedule[si + 1])
        finally:
            self.mode = None
            self._enable_kv_caching(False)
        image = ((self.vae.decode(total_codes.squeeze(-3)) + 1) / 2).clamp(0, 1)
        if trajectory:
            return image, {"actions": actions, "selections": selections, "masks": masks,
                "guided_logits": observed_logits, "scales": scales}
        return image, {"scales": scales}

    @torch.no_grad()
    def _trajectory_inputs(self, selections):
        states = [self._initial_state(self.target_conditioning)]
        codes = 0
        for si, (selected, pn) in enumerate(zip(selections[:-1], self.schedule[:-1])):
            codes = codes + F.interpolate(self._code(selected, pn), size=self.schedule[-1],
                mode=self.vae.quantizer.z_interplote_up)
            states.append(self._next_input(codes, self.schedule[si + 1]))
        return torch.cat(states, dim=1).detach()

    def _teacher_logits(self, selections):
        """Full scale-causal replay; gradients pass through all layer/scale paths.

        Fixed sampled actions supply the previous-scale VAE inputs. Full replay
        avoids retaining generation/decode graphs and avoids truncated cache
        gradients. Each transformer block is checkpointed for H100 memory.
        """
        x = self._trajectory_inputs(selections)
        scale_ids = torch.repeat_interleave(torch.arange(len(self.schedule), device=self.device), self.scale_sizes)
        bias = torch.zeros((len(scale_ids), len(scale_ids)), device=self.device, dtype=self.dtype)
        bias.masked_fill_(scale_ids[:, None] < scale_ids[None, :], -torch.inf)
        bias = bias[None, None]
        self.mode = "teacher"
        cond = self.target_conditioning
        for layer, block in enumerate(self.blocks):
            if layer == 0 or not self.model.add_lvl_embeding_only_first_block:
                x = self.model.add_lvl_embeding_for_x_BLC(x, self.schedule, need_to_pad=0)
            def call(state, block=block):
                return block(x=state, cond_BD=cond.cond_BD_gss, ca_kv=cond.ca_kv,
                    attn_bias_or_two_vector=bias, attn_fn=None, scale_schedule=self.schedule,
                    rope2d_freqs_grid=self.model.rope2d_freqs_grid, scale_ind=0)
            x = checkpoint(call, x, use_reentrant=False) if self.settings.gradient_checkpointing else call(x)
        return self._guided(self._get_logits(x, cond.cond_BD), len(scale_ids))

    def _functional_attention(self, attention, x, previous_k, previous_v, si):
        """Native SelfAttention equations with explicit immutable KV state.

        The sequence shapes and computation order match cached generation.
        Passing KV tensors through checkpoint preserves all earlier-scale
        derivatives and avoids mutating hidden caches during recomputation.
        """
        from infinity.models.basic import apply_rotary_emb
        if attention.using_flash:
            raise ValueError("Audited gradient replay requires native SDPA layout")
        batch, length, channels = x.shape
        qkv = F.linear(x, attention.mat_qkv.weight,
            torch.cat((attention.q_bias, attention.zero_k_bias, attention.v_bias)))
        qkv = qkv.view(batch, length, 3, attention.num_heads, attention.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if attention.cos_attn:
            scale = attention.scale_mul_1H11.clamp_max(attention.max_scale_mul).exp()
            query = F.normalize(query, dim=-1, eps=1e-12).mul(scale).contiguous()
            key = F.normalize(key, dim=-1, eps=1e-12).contiguous()
            value = value.contiguous()
        else:
            query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
        if self.model.rope2d_freqs_grid is not None:
            query, key = apply_rotary_emb(query, key, self.schedule, self.model.rope2d_freqs_grid,
                attention.pad_to_multiplier, attention.rope2d_normalized_by_hw, si)
        all_k = torch.cat((previous_k, key), dim=2)
        all_v = torch.cat((previous_v, value), dim=2)
        attended = F.scaled_dot_product_attention(query, all_k, all_v,
            scale=attention.scale, attn_mask=None, dropout_p=0)
        attended = attended.transpose(1, 2).reshape(batch, length, channels)
        return attention.proj_drop(attention.proj(attended)), all_k, all_v

    def _functional_block(self, block, x, previous_k, previous_v, weight, source_feature, si):
        cond = self.target_conditioning
        with torch.autocast("cuda", enabled=False):
            if block.shared_aln:
                gamma1, gamma2, scale1, scale2, shift1, shift2 = (block.ada_gss + cond.cond_BD_gss).unbind(2)
            else:
                gamma1, gamma2, scale1, scale2, shift1, shift2 = block.ada_lin(
                    cond.cond_BD_gss).view(-1, 1, 6, block.C).unbind(2)
        if block.fused_norm_func is not None:
            raise ValueError("Audited gradient replay requires INFINITY_FUSED_NORM=0")
        self_attention_input = block.ln_wo_grad(x.float()).mul(scale1.add(1)).add_(shift1)
        attention_output, new_k, new_v = self._functional_attention(
            block.sa, self_attention_input, previous_k, previous_v, si)
        x = x + block.drop_path(attention_output.mul_(gamma1))
        x = x + block.ca(block.ca_norm(x), cond.ca_kv).float().mul_(block.ca_gamma)
        ffn = block.ffn(block.ln_wo_grad(x.float()).mul(scale2.add(1)).add_(shift2))
        ratio = weight.to(ffn.dtype)
        blended = ratio * source_feature + (1 - ratio) * ffn
        x = x + block.drop_path(blended.mul(gamma2))
        return x, new_k, new_v

    def _cached_teacher_logits(self, selections):
        """Exact cached-shape replay with full gradients through preceding KV."""
        self.mode = None
        raw_inputs = self._trajectory_inputs(selections).split(self.scale_sizes.tolist(), dim=1)
        caches = []
        for block in self.blocks:
            shape = (2, block.sa.num_heads, 0, block.sa.head_dim)
            caches.append((torch.empty(shape, device=self.device, dtype=torch.float32),
                torch.empty(shape, device=self.device, dtype=self.dtype)))
        all_logits = []
        for si, (state, pn) in enumerate(zip(raw_inputs, self.schedule)):
            for layer, block in enumerate(self.blocks):
                if layer == 0 or not self.model.add_lvl_embeding_only_first_block:
                    # Clone protects detached raw input from in-place level embedding.
                    state = self.model.add_lvl_embeding(state.clone(), si, self.schedule)
                previous_k, previous_v = caches[layer]
                source_feature = self.source_features[si, layer].to(state.device)
                def call(hidden, prev_k, prev_v, weight, source, block=block, si=si):
                    return self._functional_block(block, hidden, prev_k, prev_v, weight, source, si)
                arguments = (state, previous_k, previous_v, self.weights[si, layer], source_feature)
                if self.settings.gradient_checkpointing:
                    state, new_k, new_v = checkpoint(call, *arguments, use_reentrant=False)
                else:
                    state, new_k, new_v = call(*arguments)
                caches[layer] = (new_k, new_v)
            all_logits.append(self._guided(self._get_logits(state, self.target_conditioning.cond_BD),
                pn[1] * pn[2]))
        return torch.cat(all_logits, dim=1)

    def policy_gradient(self, weights, trajectory, reward):
        """Eq.14 likelihood-ratio gradient, summed over actual editable bits."""
        self.weights = weights
        self._enable_kv_caching(False)
        try:
            logits = self._cached_teacher_logits(trajectory["selections"])
            actions = torch.cat(trajectory["actions"], dim=1)
            mask = torch.cat(trajectory["masks"], dim=1)
            # Threshold masks are piecewise constant; do not differentiate the
            # hard localization operation. Bits restored by TR are deterministic.
            log_policy = logits.log_softmax(-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            loss = -float(reward) * (log_policy * mask).sum() / self.settings.pg_batch_size
            reference = torch.cat(trajectory["guided_logits"], dim=1).to(logits.device)
            replay_max_error = float((reference - logits.detach()).abs().max().item())
            replay_mean_error = float((reference - logits.detach()).abs().mean().item())
            reference_prob = reference.softmax(-1)
            replay_prob = logits.detach().softmax(-1)
            replay_kl = float((reference_prob * (reference.log_softmax(-1)
                - logits.detach().log_softmax(-1))).sum(-1).mean().item())
            replay_max_probability_error = float((reference_prob - replay_prob).abs().max().item())
            if replay_kl > 0.001 or replay_max_probability_error > 0.15:
                raise RuntimeError(f"Teacher replay differs from sampled policy: KL={replay_kl:.6f}, "
                    f"max probability error={replay_max_probability_error:.4f}")
            loss.backward()
            return {"loss": float(loss.detach()), "edited_bits": int(mask.sum()),
                "teacher_replay_max_logit_error": replay_max_error,
                "teacher_replay_mean_logit_error": replay_mean_error,
                "teacher_replay_mean_kl": replay_kl,
                "teacher_replay_max_probability_error": replay_max_probability_error}
        finally:
            self.mode = None

    def edit_image(self, image, source_prompt, target_prompt, *, schedule, reward_fn: Callable,
                   progress: Callable | None = None):
        cfg = self.settings
        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
            self.prepare_source(image, source_prompt, target_prompt, schedule)
        weights = torch.zeros((len(schedule), len(self.blocks)), device=self.device)
        weights[cfg.initial_scale_begin:cfg.initial_scale_end + 1, cfg.initial_layer] = cfg.initial_injection
        record = {"config": asdict(cfg), "source_feature_bytes": self.source_feature_bytes,
            "spsa": [], "policy_gradient": [], "implementation": "independent_paper_based_SAVAREdit_CFTL_FI_SPSA_AFI"}
        rng = torch.Generator(device=self.device).manual_seed(cfg.seed + 500)
        for step in range(cfg.spsa_steps):
            direction = (torch.randint(0, 2, weights.shape, generator=rng, device=self.device) * 2 - 1).float()
            plus = (weights + cfg.spsa_epsilon * direction).clamp(0, 1)
            minus = (weights - cfg.spsa_epsilon * direction).clamp(0, 1)
            common_seed = cfg.seed + 100 + step
            with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
                plus_image, _ = self.rollout(plus, common_seed)
                plus_reward = float(reward_fn(plus_image))
                minus_image, _ = self.rollout(minus, common_seed)
                minus_reward = float(reward_fn(minus_image))
            difference = (plus_reward - minus_reward) / (2 * cfg.spsa_epsilon)
            weights = (weights + cfg.spsa_lr * difference * direction).clamp(0, 1)
            del plus_image, minus_image
            record["spsa"].append({"step": step, "plus_reward": plus_reward, "minus_reward": minus_reward,
                "common_seed": common_seed, "weight_mean": weights.mean().item()})
            if progress: progress({"phase": "SPSA", **record["spsa"][-1]})
        weights = torch.nn.Parameter(weights)
        optimizer = torch.optim.Adam([weights], lr=cfg.pg_lr)
        for step in range(cfg.pg_steps):
            optimizer.zero_grad()
            samples = []
            for sample in range(cfg.pg_batch_size):
                seed = cfg.seed + 1000 + step * cfg.pg_batch_size + sample
                with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
                    generated, trajectory = self.rollout(weights.detach(), seed, trajectory=True)
                    reward = float(reward_fn(generated))
                del generated
                with torch.enable_grad(), torch.autocast("cuda", dtype=self.dtype):
                    diagnostics = self.policy_gradient(weights, trajectory, reward)
                samples.append({"seed": seed, "reward": reward, **diagnostics})
                del trajectory
                if progress: progress({"phase": "AFI", "step": step, "sample": sample, **samples[-1]})
            if weights.grad is None or not torch.isfinite(weights.grad).all():
                raise RuntimeError("AFI failed to produce finite policy gradients")
            gradient_norm = weights.grad.norm().item()
            optimizer.step()
            with torch.no_grad(): weights.clamp_(0, 1)
            record["policy_gradient"].append({"step": step, "samples": samples,
                "gradient_norm": gradient_norm, "weight_mean": weights.mean().item()})
        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
            edited, diagnostics = self.rollout(weights.detach(), cfg.seed)
        record.update(diagnostics)
        record["weights"] = weights.detach().cpu().tolist()
        record["rollout_count"] = 2 * cfg.spsa_steps + cfg.pg_steps * cfg.pg_batch_size + 1
        self.source_features.clear()
        self.teacher_source_features.clear()
        return edited, record
