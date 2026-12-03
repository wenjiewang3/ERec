"""
AREdit: Training-Free Text-Guided Image Editing with Visual Autoregressive Model
Implementation of Algorithm 1 (Randomness Caching) and Algorithm 2 (Text-guided Editing)
Based on: https://arxiv.org/abs/2503.23897
"""

import time
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import PIL.Image as PImage
from torchvision.transforms.functional import to_tensor
from typing import List, Optional, Tuple

from tools.run_erec import encode_prompt, transform


# ---------------------------------------------------------------------------
# Internal helper: single-scale transformer forward
# ---------------------------------------------------------------------------

def _forward_one_scale(
    model,
    last_stage,
    cond_BD_or_gss,
    ca_kv,
    cond_BD,
    scale_schedule,
    si,
    cfg,
    tau,
    B,
    bs,
    abs_cfg_insertion_layers,
    add_cfg_on_logits,
    cached_attn_maps=None,       # Wk from cache (for attention control)
    return_attn_maps=False,      # whether to return attention maps
):
    """
    Run all transformer blocks for scale `si` and compute logits.

    Returns
    -------
    logits_BlV : Tensor [B, h*w, d*2]   (CFG-mixed, divided by tau)
    last_stage  : Tensor updated hidden states
    attn_maps   : list of attention weight tensors (only if return_attn_maps=True)
    """
    attn_maps_collected = []
    layer_idx = 0

    for block_idx, b in enumerate(model.block_chunks):
        # Level embedding
        if model.add_lvl_embeding_only_first_block and block_idx == 0:
            last_stage = model.add_lvl_embeding(last_stage, si, scale_schedule)
        if not model.add_lvl_embeding_only_first_block:
            last_stage = model.add_lvl_embeding(last_stage, si, scale_schedule)

        for m in b.module:
            last_stage = m(
                x=last_stage,
                cond_BD=cond_BD_or_gss,
                ca_kv=ca_kv,
                attn_bias_or_two_vector=None,
                attn_fn=None,
                scale_schedule=scale_schedule,
                rope2d_freqs_grid=model.rope2d_freqs_grid,
                scale_ind=si,
            )
            # Mid-layer CFG injection
            if (cfg != 1) and (layer_idx in abs_cfg_insertion_layers):
                last_stage = cfg * last_stage[:B] + (1 - cfg) * last_stage[B:]
                last_stage = torch.cat((last_stage, last_stage), 0)
            layer_idx += 1

    # --- Logits -----------------------------------------------------------------
    if (cfg != 1) and add_cfg_on_logits:
        logits_BlV = model.get_logits(last_stage, cond_BD).mul(1.0 / tau)
        logits_BlV = cfg * logits_BlV[:B] + (1 - cfg) * logits_BlV[B:]
    else:
        logits_BlV = model.get_logits(last_stage[:B], cond_BD[:B]).mul(1.0 / tau)

    return logits_BlV, last_stage


# ---------------------------------------------------------------------------
# Helper: build conditioning tensors shared by both passes
# ---------------------------------------------------------------------------

def _build_conditioning(model, label_B_or_BLT, B):
    kv_compact, lens, cu_seqlens_k, max_seqlen_k = label_B_or_BLT
    bs = 2 * B

    # Unconditional part (CFG)
    kv_compact_un = kv_compact.clone()
    total = 0
    for le in lens:
        kv_compact_un[total: total + le] = (model.cfg_uncond)[:le]
        total += le

    kv_compact_full = torch.cat((kv_compact, kv_compact_un), dim=0)
    cu_seqlens_k_full = torch.cat(
        (cu_seqlens_k, cu_seqlens_k[1:] + cu_seqlens_k[-1]), dim=0
    )

    kv_compact_full = model.text_norm(kv_compact_full)
    sos = cond_BD = model.text_proj_for_sos(
        (kv_compact_full, cu_seqlens_k_full, max_seqlen_k)
    )
    kv_proj = model.text_proj_for_ca(kv_compact_full)
    ca_kv = kv_proj, cu_seqlens_k_full, max_seqlen_k

    last_stage = sos.unsqueeze(1).expand(bs, 1, -1) + model.pos_start.expand(bs, 1, -1)

    with torch.amp.autocast("cuda", enabled=False):
        cond_BD_or_gss = model.shared_ada_lin(cond_BD.float()).float().contiguous()

    return cond_BD, cond_BD_or_gss, ca_kv, last_stage, bs


def _parse_cfg_layers(model, cfg_insertion_layer):
    abs_cfg_insertion_layers = []
    add_cfg_on_logits = False
    leng = len(model.unregistered_blocks)
    for item in cfg_insertion_layer:
        if item == 0:
            add_cfg_on_logits = True
        elif item < 0:
            abs_cfg_insertion_layers.append(leng + item)
        else:
            raise ValueError(f"cfg_insertion_layer={item} not valid")
    return abs_cfg_insertion_layers, add_cfg_on_logits


def _kv_cache(model, enable: bool):
    for b in model.unregistered_blocks:
        attn = b.sa if hasattr(b, "sa") else b.attn
        attn.kv_caching(enable)


def _update_last_stage(model, vae, summed_codes, vae_scale_schedule, si, scale_schedule, bs, B):
    """Interpolate summed codes to next scale and project to word embeddings."""
    last_stage = F.interpolate(
        summed_codes, size=vae_scale_schedule[si + 1], mode=vae.quantizer.z_interplote_up
    )
    last_stage = last_stage.squeeze(-3)
    if model.apply_spatial_patchify:
        last_stage = torch.nn.functional.pixel_unshuffle(last_stage, 2)
    last_stage = last_stage.reshape(*last_stage.shape[:2], -1)
    last_stage = torch.permute(last_stage, [0, 2, 1])
    last_stage = model.word_embed(model.norm0_ve(last_stage))
    last_stage = last_stage.repeat(bs // B, 1, 1)
    return last_stage


# ---------------------------------------------------------------------------
# Algorithm 1: Randomness Caching
# ---------------------------------------------------------------------------

@torch.no_grad()
def randomness_caching(
    infinity_model,
    vae,
    source_img,          # str path OR torch.Tensor [1, C, H, W] already on CUDA
    text_tokenizer,
    text_encoder,
    source_prompt: str,
    scale_schedule,
    cfg_list,
    tau_list,
    B: int = 1,
    cfg_insertion_layer=None,
    enable_positive_prompt: bool = False,
    tgt_h: int = 512,
    tgt_w: int = 512,
):
    """
    Algorithm 1 from AREdit paper.

    1. Encode the source image with the VAE to obtain Rqueue (bit labels) and
       the transformer input features F̃queue.
    2. Teacher-force the transformer with source prompt + ground-truth tokens
       to collect probability distributions Pqueue at every scale.

    Returns
    -------
    Rqueue : list[Tensor]  bit labels per scale, each [B, 1, h, w, d]
    Pqueue : list[Tensor]  per-bit probabilities [B, h, w, d, 2]  (on CPU)
    """
    if cfg_insertion_layer is None:
        cfg_insertion_layer = [0]

    model = infinity_model

    # --- VAE encode --------------------------------------------------------------
    if isinstance(source_img, str):
        with Image.open(source_img) as img:
            pil = img.convert("RGB")
        inp = transform(pil, tgt_h, tgt_w).unsqueeze(0).cuda()
    elif isinstance(source_img, torch.Tensor):
        inp = source_img.cuda()
        if inp.dim() == 3:
            inp = inp.unsqueeze(0)
    else:
        raise TypeError(f"source_img must be str or Tensor, got {type(source_img)}")

    if model.apply_spatial_patchify:
        vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
    else:
        vae_scale_schedule = scale_schedule

    _, _, _, all_bit_indices, _, _ = vae.encode(inp, scale_schedule=vae_scale_schedule)
    Rqueue = all_bit_indices   # list of [B, 1, h, w, d] tensors

    # --- Text conditioning -------------------------------------------------------
    src_cond = encode_prompt(text_tokenizer, text_encoder, source_prompt, enable_positive_prompt)

    # --- Build conditioning vectors ----------------------------------------------
    cond_BD, cond_BD_or_gss, ca_kv, last_stage, bs = _build_conditioning(model, src_cond, B)
    abs_cfg_insertion_layers, add_cfg_on_logits = _parse_cfg_layers(model, cfg_insertion_layer)

    if not isinstance(cfg_list, list):
        cfg_list = [cfg_list] * len(scale_schedule)
    if not isinstance(tau_list, list):
        tau_list = [tau_list] * len(scale_schedule)

    # --- Teacher-forced forward pass --------------------------------------------
    _kv_cache(model, True)

    Pqueue = []
    num_stages_minus_1 = len(scale_schedule) - 1
    summed_codes = 0

    with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16, cache_enabled=True):
        for si, pn in enumerate(scale_schedule):
            cfg = cfg_list[si]
            tau = tau_list[si]

            logits_BlV, last_stage = _forward_one_scale(
                model, last_stage, cond_BD_or_gss, ca_kv, cond_BD,
                scale_schedule, si, cfg, tau, B, bs,
                abs_cfg_insertion_layers, add_cfg_on_logits,
            )

            # Probabilities: logits_BlV shape [B, h*w, d*2] -> reshape -> softmax
            tmp_bs, tmp_seq_len = logits_BlV.shape[:2]
            logits_for_prob = logits_BlV.reshape(tmp_bs, tmp_seq_len, -1, 2)  # [B, h*w, d, 2]
            probs = torch.softmax(logits_for_prob.float(), dim=-1)             # [B, h*w, d, 2]
            probs = probs.reshape(B, pn[1], pn[2], -1, 2)                     # [B, h, w, d, 2]
            Pqueue.append(probs.cpu())

            # Use ground-truth bit labels (teacher forcing)
            idx_Bld = Rqueue[si]  # [B, 1, h, w, d]
            codes = vae.quantizer.lfq.indices_to_codes(idx_Bld, label_type="bit_label")

            if si != num_stages_minus_1:
                summed_codes += F.interpolate(
                    codes, size=vae_scale_schedule[-1], mode=vae.quantizer.z_interplote_up
                )
                last_stage = _update_last_stage(
                    model, vae, summed_codes, vae_scale_schedule, si, scale_schedule, bs, B
                )
            else:
                summed_codes += codes

    _kv_cache(model, False)

    # print(f"[AREdit] Randomness caching done: {len(Rqueue)} scales cached.")
    return Rqueue, Pqueue


# ---------------------------------------------------------------------------
# Algorithm 2: Text-guided image editing
# ---------------------------------------------------------------------------

@torch.no_grad()
def aredit_editing(
    infinity_model,
    vae,
    text_tokenizer,
    text_encoder,
    target_prompt: str,
    Rqueue,
    Pqueue,
    scale_schedule,
    cfg_list,
    tau_list,
    gamma: int = 3,         # low-frequency reuse steps (k <= gamma uses cached tokens)
    tau_mask: float = 0.2,  # threshold for adaptive fine-grained mask
    B: int = 1,
    g_seed=None,
    cfg_insertion_layer=None,
    top_k: int = 900,
    top_p: float = 0.97,
    enable_positive_prompt: bool = False,
    tgt_h: int = 512,
    tgt_w: int = 512,
):
    """
    Algorithm 2 from AREdit paper.

    For k <= gamma  : reuse cached bit labels Rqueue[k] (low-frequency preservation).
    For k >  gamma  : compute adaptive mask Mk from probability difference,
                      blend cached and freshly-sampled tokens.

    Returns
    -------
    img : Tensor [H, W, 3] uint8 (BGR, on CPU) – ready for cv2.imwrite
    """
    if cfg_insertion_layer is None:
        cfg_insertion_layer = [0]

    model = infinity_model
    if g_seed is not None:
        model.rng.manual_seed(g_seed)
        rng = model.rng
    else:
        rng = None

    if model.apply_spatial_patchify:
        vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
    else:
        vae_scale_schedule = scale_schedule

    # --- Text conditioning (target prompt) --------------------------------------
    tgt_cond = encode_prompt(text_tokenizer, text_encoder, target_prompt, enable_positive_prompt)

    cond_BD, cond_BD_or_gss, ca_kv, last_stage, bs = _build_conditioning(model, tgt_cond, B)
    abs_cfg_insertion_layers, add_cfg_on_logits = _parse_cfg_layers(model, cfg_insertion_layer)

    if not isinstance(cfg_list, list):
        cfg_list = [cfg_list] * len(scale_schedule)
    if not isinstance(tau_list, list):
        tau_list = [tau_list] * len(scale_schedule)

    # Sampling helper (mirrors the existing codebase)
    # from infinity.models.basic
    # import sample_with_top_k_top_p_also_inplace_modifying_logits_ as _sample

    _kv_cache(model, True)

    num_stages_minus_1 = len(scale_schedule) - 1
    summed_codes = 0
    stt = time.time()

    with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16, cache_enabled=True):
        for si, pn in enumerate(scale_schedule):
            cfg = cfg_list[si]
            tau = tau_list[si]

            # ------------------------------------------------------------------ #
            # k <= gamma : reuse cached tokens, skip sampling entirely
            # ------------------------------------------------------------------ #
            if si < gamma:
                # Just use the cached bit labels; still need to run the transformer
                # so its KV cache is correctly populated for future scales.
                logits_BlV, last_stage = _forward_one_scale(
                    model, last_stage, cond_BD_or_gss, ca_kv, cond_BD,
                    scale_schedule, si, cfg, tau, B, bs,
                    abs_cfg_insertion_layers, add_cfg_on_logits,
                )
                idx_Bld = Rqueue[si]  # [B, 1, h, w, d] – cached labels

            # ------------------------------------------------------------------ #
            # k > gamma : adaptive fine-grained mask + token re-assembling
            # ------------------------------------------------------------------ #
            else:
                logits_BlV, last_stage = _forward_one_scale(
                    model, last_stage, cond_BD_or_gss, ca_kv, cond_BD,
                    scale_schedule, si, cfg, tau, B, bs,
                    abs_cfg_insertion_layers, add_cfg_on_logits,
                )

                tmp_bs, tmp_seq_len = logits_BlV.shape[:2]

                # Target probabilities P_tgt_k  [B, h, w, d, 2]
                logits_for_prob = logits_BlV.reshape(tmp_bs, tmp_seq_len, -1, 2)
                P_tgt = torch.softmax(logits_for_prob.float(), dim=-1)  # [B, h*w, d, 2]
                P_tgt = P_tgt.reshape(B, pn[1], pn[2], -1, 2)           # [B, h, w, d, 2]

                # Cached probability P_k  [B, h, w, d, 2]  (on CPU → GPU)
                P_cached = Pqueue[si].cuda()  # [B, h, w, d, 2]

                # Cached bit labels  [B, 1, h, w, d]
                R_cached = Rqueue[si]          # 0 or 1 per bit

                # Gather P_cached[..., R_cached] and P_tgt[..., R_cached]
                # R_cached squeezed: [B, h, w, d]
                R_idx = R_cached.squeeze(1).long()  # [B, h, w, d]

                # torch.gather needs matching dim; expand last dim=2 → index 0 or 1
                p_src = torch.gather(P_cached, dim=-1, index=R_idx.unsqueeze(-1)).squeeze(-1)   # [B, h, w, d]
                p_tgt = torch.gather(P_tgt,    dim=-1, index=R_idx.unsqueeze(-1)).squeeze(-1)   # [B, h, w, d]

                # Adaptive fine-grained mask  Mk ∈ {0,1}^{B x h x w x d}
                # Mk = 1 → allow modification (prob of cached label dropped)
                # Mk = 0 → keep cached label
                Mk = ((p_src - p_tgt) > tau_mask).bool()  # [B, h, w, d]

                # Sample fresh tokens from P_tgt  (R'_k)
                logits_for_sample = logits_BlV.reshape(tmp_bs, -1, 2)   # [B, h*w*d, 2]
                R_prime_flat = _sample(logits_for_sample, rng=rng, top_k=top_k, top_p=top_p, num_samples=1)[:, :, 0]
                R_prime = R_prime_flat.reshape(B, pn[1], pn[2], -1)     # [B, h, w, d]

                # Token re-assembling:  R_tgt_k = Mk ⊙ R'_k + (1-Mk) ⊙ R_k
                R_tgt = torch.where(Mk, R_prime, R_idx)   # [B, h, w, d]
                idx_Bld = R_tgt.unsqueeze(1)              # [B, 1, h, w, d]

            # --- Decode tokens to codes and accumulate -------------------------
            codes = vae.quantizer.lfq.indices_to_codes(idx_Bld, label_type="bit_label")

            if si != num_stages_minus_1:
                summed_codes += F.interpolate(
                    codes, size=vae_scale_schedule[-1], mode=vae.quantizer.z_interplote_up
                )
                last_stage = _update_last_stage(
                    model, vae, summed_codes, vae_scale_schedule, si, scale_schedule, bs, B
                )
            else:
                summed_codes += codes

    _kv_cache(model, False)

    # --- Decode to image -------------------------------------------------------
    img = vae.decode(summed_codes.squeeze(-3))
    img = (img + 1) / 2
    img = img.permute(0, 2, 3, 1).mul_(255).to(torch.uint8).flip(dims=(3,))
    img = img[0]  # [H, W, 3]

    elapsed = time.time() - stt
    print(f"[AREdit] Editing done in {elapsed:.2f}s")
    return img


# ---------------------------------------------------------------------------
# Convenience wrapper  (drop-in replacement for regenerate_one_img)
# ---------------------------------------------------------------------------

def aredit_one_img(
    infinity_model,
    vae,
    text_tokenizer,
    text_encoder,
    input_dict,
    cfg_list=3.0,
    tau_list=0.5,
    scale_schedule=None,
    gamma: int = 3,
    tau_mask: float = 0.2,
    top_k: int = 900,
    top_p: float = 0.97,
    cfg_insertion_layer=None,
    vae_type: int = 0,
    g_seed=None,
    enable_positive_prompt: bool = False,
    tgt_h: int = 512,
    tgt_w: int = 512,
):
    """
    High-level entry point matching the signature of the original
    `regenerate_one_img`.

    input_dict keys:
        "source_imgs_path"  : str path to source image
        "source_prompt"     : source text prompt
        "target_prompt"     : target text prompt for editing
    """
    if cfg_insertion_layer is None:
        cfg_insertion_layer = [0]

    t_total = time.time()

    # ---- Step 1: cache randomness -------------------------------------------
    print("[AREdit] Step 1/2 – Randomness caching …")
    t0 = time.time()
    Rqueue, Pqueue = randomness_caching(
        infinity_model=infinity_model,
        vae=vae,
        source_img=input_dict["source_imgs_path"],
        text_tokenizer=text_tokenizer,
        text_encoder=text_encoder,
        source_prompt=input_dict["source_prompt"],
        scale_schedule=scale_schedule,
        cfg_list=cfg_list,
        tau_list=tau_list,
        B=1,
        cfg_insertion_layer=cfg_insertion_layer,
        enable_positive_prompt=enable_positive_prompt,
        tgt_h=tgt_h,
        tgt_w=tgt_w,
    )
    print(f"[AREdit] Caching took {time.time() - t0:.2f}s")

    # ---- Step 2: editing ----------------------------------------------------
    print("[AREdit] Step 2/2 – Editing …")
    t1 = time.time()
    img = aredit_editing(
        infinity_model=infinity_model,
        vae=vae,
        text_tokenizer=text_tokenizer,
        text_encoder=text_encoder,
        target_prompt=input_dict["target_prompt"],
        Rqueue=Rqueue,
        Pqueue=Pqueue,
        scale_schedule=scale_schedule,
        cfg_list=cfg_list,
        tau_list=tau_list,
        gamma=gamma,
        tau_mask=tau_mask,
        B=1,
        g_seed=g_seed,
        cfg_insertion_layer=cfg_insertion_layer,
        top_k=top_k,
        top_p=top_p,
        enable_positive_prompt=enable_positive_prompt,
        tgt_h=tgt_h,
        tgt_w=tgt_w,
    )
    print(f"[AREdit] Editing took {time.time() - t1:.2f}s")
    print(f"[AREdit] Total: {time.time() - t_total:.2f}s")

    return img, Rqueue, Pqueue

def _sample(logits_BlV: torch.Tensor, top_k: int = 0, top_p: float = 0.0, rng=None, num_samples=1) -> torch.Tensor:  # return idx, shaped (B, l)
    B, l, V = logits_BlV.shape

    if top_p > 0:
        sorted_logits, sorted_idx = logits_BlV.sort(dim=-1, descending=False)
        sorted_idx_to_remove = sorted_logits.softmax(dim=-1).cumsum_(dim=-1) <= (1 - top_p)
        sorted_idx_to_remove[..., -1:] = False
        logits_BlV.masked_fill_(sorted_idx_to_remove.scatter(sorted_idx.ndim - 1, sorted_idx, sorted_idx_to_remove), -torch.inf)

    # sample (have to squeeze cuz multinomial can only be used on 2D tensor)
    replacement = num_samples >= 0
    num_samples = abs(num_samples)
    return torch.multinomial(logits_BlV.softmax(dim=-1).view(-1, V), num_samples=num_samples, replacement=replacement, generator=rng).view(B, l, num_samples)
