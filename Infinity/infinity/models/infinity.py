"""
Definition of Infinity transformer model.
"""

import math
import random
import time
from contextlib import nullcontext
from functools import partial
from typing import List, Optional, Tuple, Union, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models import register_model
from torch.utils.checkpoint import checkpoint
from PIL import Image
import numpy as np

import infinity.utils.dist as dist
from infinity.utils.dist import for_visualize
from infinity.models.basic import (
    flash_attn_func,
    flash_fused_op_installed,
    AdaLNBeforeHead,
    CrossAttnBlock,
    SelfAttnBlock,
    CrossAttention,
    FastRMSNorm,
    precompute_rope2d_freqs_grid,
)
from infinity.utils import misc
from infinity.models.flex_attn import FlexAttn
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates

try:
    from infinity.models.fused_op import fused_ada_layer_norm, fused_ada_rms_norm
except:
    fused_ada_layer_norm, fused_ada_rms_norm = None, None


class MultiInpIdentity(nn.Module):
    def forward(self, x, *args, **kwargs):
        return x


class TextAttentivePool(nn.Module):
    def __init__(self, Ct5: int, D: int):
        super().__init__()
        self.Ct5, self.D = Ct5, D
        if D > 4096:
            self.head_dim = 64
        else:
            self.head_dim = 128

        self.num_heads = Ct5 // self.head_dim
        self.ca = CrossAttention(
            for_attn_pool=True, embed_dim=self.D, kv_dim=Ct5, num_heads=self.num_heads
        )

    def forward(self, ca_kv):
        return self.ca(None, ca_kv).squeeze(1)


class SharedAdaLin(nn.Linear):
    def forward(self, cond_BD):
        C = self.weight.shape[0] // 6
        return super().forward(cond_BD).reshape(-1, 1, 6, C)  # B16C


class MultipleLayers(nn.Module):
    def __init__(self, ls, num_blocks_in_a_chunk, index):
        super().__init__()
        self.module = nn.ModuleList()
        for i in range(index, index + num_blocks_in_a_chunk):
            self.module.append(ls[i])

    def forward(
        self,
        x,
        cond_BD,
        ca_kv,
        attn_bias_or_two_vector,
        attn_fn=None,
        scale_schedule=None,
        checkpointing_full_block=False,
        rope2d_freqs_grid=None,
    ):
        h = x
        for m in self.module:
            if checkpointing_full_block:
                h = torch.utils.checkpoint.checkpoint(
                    m,
                    h,
                    cond_BD,
                    ca_kv,
                    attn_bias_or_two_vector,
                    attn_fn,
                    scale_schedule,
                    rope2d_freqs_grid,
                    use_reentrant=False,
                )
            else:
                h = m(
                    h,
                    cond_BD,
                    ca_kv,
                    attn_bias_or_two_vector,
                    attn_fn,
                    scale_schedule,
                    rope2d_freqs_grid,
                )
        return h


class Infinity(nn.Module):
    def __init__(
        self,
        vae_local,
        text_channels=0,
        text_maxlen=0,  # text-cond generation
        selecting_idx=None,  # class-cond generation
        embed_dim=1024,
        depth=16,
        num_heads=16,
        mlp_ratio=4.0,  # model's architecture
        drop_rate=0.0,
        drop_path_rate=0.0,  # drop out and drop path
        norm_eps=1e-6,
        rms_norm=False,  # norm layer
        shared_aln=False,
        head_aln=True,  # adaptive norm
        cond_drop_rate=0.1,  # for classifier-free guidance
        rand_uncond=False,
        cross_attn_layer_scale=-1.0,
        nm0=False,
        tau=1,
        cos_attn=True,
        swiglu=False,
        raw_scale_schedule=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16),
        head_depth=1,
        top_p=0.0,
        top_k=0.0,
        customized_flash_attn=False,
        fused_mlp=False,
        fused_norm=False,
        block_chunks=1,
        checkpointing=None,
        pad_to_multiplier=0,
        use_flex_attn=False,
        batch_size=2,
        add_lvl_embeding_only_first_block=1,
        use_bit_label=1,
        rope2d_each_sa_layer=0,
        rope2d_normalized_by_hw=0,
        pn=None,
        train_h_div_w_list=None,
        video_frames=1,
        always_training_scales=20,
        apply_spatial_patchify=0,
        inference_mode=False,
    ):
        # set hyperparameters
        self.C = embed_dim
        self.inference_mode = inference_mode
        self.apply_spatial_patchify = apply_spatial_patchify
        if self.apply_spatial_patchify:
            self.d_vae = vae_local.embed_dim * 4
        else:
            self.d_vae = vae_local.embed_dim
        self.use_bit_label = use_bit_label
        self.codebook_dim = self.d_vae
        self.V = (self.codebook_dim * 2) if self.use_bit_label else vae_local.vocab_size
        self.bit_mask = vae_local.quantizer.lfq.mask if self.use_bit_label else None
        self.Ct5 = text_channels
        self.depth = depth
        self.num_heads = num_heads
        self.batch_size = batch_size
        self.mlp_ratio = mlp_ratio
        self.cond_drop_rate = cond_drop_rate
        self.norm_eps = norm_eps
        self.prog_si = -1
        self.pn = pn
        self.train_h_div_w_list = (
            train_h_div_w_list if train_h_div_w_list else h_div_w_templates
        )
        self.video_frames = video_frames
        self.always_training_scales = always_training_scales

        assert add_lvl_embeding_only_first_block in [0, 1]
        self.add_lvl_embeding_only_first_block = add_lvl_embeding_only_first_block
        assert rope2d_each_sa_layer in [0, 1]
        self.rope2d_each_sa_layer = rope2d_each_sa_layer
        self.rope2d_normalized_by_hw = rope2d_normalized_by_hw
        print(
            f"self.codebook_dim: {self.codebook_dim}, self.add_lvl_embeding_only_first_block: {self.add_lvl_embeding_only_first_block}, \
            self.use_bit_label: {self.use_bit_label}, self.rope2d_each_sa_layer: {rope2d_each_sa_layer}, self.rope2d_normalized_by_hw: {self.rope2d_normalized_by_hw}"
        )
        head_up_method = ""
        word_patch_size = 1 if head_up_method in {"", "no"} else 2
        if word_patch_size > 1:
            assert all(
                raw_pn % word_patch_size == 0 for raw_pn in raw_scale_schedule
            ), (
                f"raw_scale_schedule={raw_scale_schedule}, not compatible with word_patch_size={word_patch_size}"
            )

        self.checkpointing = checkpointing
        self.pad_to_multiplier = max(1, pad_to_multiplier)

        customized_kernel_installed = any(
            "Infinity" in arg_name for arg_name in flash_attn_func.__code__.co_varnames
        )
        self.customized_flash_attn = (
            customized_flash_attn and customized_kernel_installed
        )
        if customized_flash_attn and not customized_kernel_installed:
            import inspect, warnings

            file_path = inspect.getsourcefile(flash_attn_func)
            line_number = inspect.getsourcelines(flash_attn_func)[1]
            info = (
                f">>>>>> Customized FlashAttention2 is not installed or compiled, but specified in args by --flash=1. Set customized_flash_attn = False. <<<<<<\n"
                f">>>>>> `flash_attn_func` is in [line {line_number}] [file {file_path}] <<<<<<\n"
                f">>>>>> {flash_attn_func.__code__.co_varnames=} <<<<<<\n"
            )
            warnings.warn(info, ImportWarning)
            print(info, flush=True)

        self.raw_scale_schedule = (
            raw_scale_schedule  # 'raw' means before any patchifying
        )
        self.first_l = 1
        # solve top-p top-k sampling hyperparameters
        self.top_p, self.top_k = (
            max(min(top_p, 1), 0),
            (round(top_k * self.V) if 0 < top_k < 1 else round(top_k)),
        )
        if self.top_p < 1e-5:
            self.top_p = 0
        if self.top_k >= self.V or self.top_k <= 0:
            self.top_k = 0

        t = torch.zeros(dist.get_world_size(), device=dist.get_device())
        t[dist.get_rank()] = float(flash_fused_op_installed)
        dist.barrier()
        dist.allreduce(t)
        assert round(t.sum().item()) in {0, dist.get_world_size()}, (
            f"flash_fused_op_installed: {t}"
        )

        super().__init__()
        self.rng = torch.Generator(device=dist.get_device())
        self.maybe_record_function = nullcontext
        self.text_maxlen = text_maxlen
        self.t2i = text_channels != 0

        # [inp & position embedding]
        init_std = math.sqrt(1 / self.C / 3)
        self.norm0_cond = nn.Identity()
        if self.t2i:
            self.selecting_idx = None
            self.num_classes = 0
            self.D = self.C

            cfg_uncond = torch.empty(self.text_maxlen, self.Ct5)
            rng = torch.Generator(device="cpu")
            rng.manual_seed(0)
            torch.nn.init.trunc_normal_(cfg_uncond, std=1.2, generator=rng)
            cfg_uncond /= self.Ct5**0.5
            if rand_uncond:
                self.register_buffer("cfg_uncond", cfg_uncond)
            else:
                self.cfg_uncond = nn.Parameter(cfg_uncond)

            self.text_norm = FastRMSNorm(
                self.Ct5, elementwise_affine=True, eps=norm_eps
            )
            self.text_proj_for_sos = TextAttentivePool(self.Ct5, self.D)
            self.text_proj_for_ca = nn.Sequential(
                nn.Linear(self.Ct5, self.D),
                nn.GELU(approximate="tanh"),
                nn.Linear(self.D, self.D),
            )
        else:  # class-label cond
            if selecting_idx is None:
                num_classes = 1000
                print(
                    f"======= WARNING: selecting_idx not specified, set to 1/{num_classes} @ {dist.get_device()} ======="
                )
                selecting_idx = torch.full(
                    (1, num_classes),
                    fill_value=1 / num_classes,
                    dtype=torch.float32,
                    device=dist.get_device(),
                )
            self.selecting_idx = selecting_idx
            self.num_classes = selecting_idx.shape[-1]
            self.D = self.C
            self.class_emb = nn.Embedding(self.num_classes + 1, self.C)
            nn.init.trunc_normal_(self.class_emb.weight.data, mean=0, std=init_std)

        self.pos_start = nn.Parameter(torch.empty(1, self.first_l, self.C))
        nn.init.trunc_normal_(self.pos_start.data, mean=0, std=init_std)
        if self.rope2d_each_sa_layer:
            rope2d_freqs_grid = precompute_rope2d_freqs_grid(
                dim=self.C // self.num_heads,
                dynamic_resolution_h_w=dynamic_resolution_h_w,
                pad_to_multiplier=self.pad_to_multiplier,
                rope2d_normalized_by_hw=self.rope2d_normalized_by_hw,
            )
            self.rope2d_freqs_grid = rope2d_freqs_grid
        else:
            raise ValueError(
                f"self.rope2d_each_sa_layer={self.rope2d_each_sa_layer} not implemented"
            )
        self.lvl_embed = nn.Embedding(15, self.C)
        nn.init.trunc_normal_(self.lvl_embed.weight.data, mean=0, std=init_std)

        # [input layers] input norm && input embedding
        norm_layer = partial(FastRMSNorm if rms_norm else nn.LayerNorm, eps=norm_eps)
        self.norm0_ve = norm_layer(self.d_vae) if nm0 else nn.Identity()
        self.word_embed = nn.Linear(self.d_vae, self.C)

        # [shared adaptive layernorm mapping network]
        self.shared_ada_lin = (
            nn.Sequential(nn.SiLU(inplace=False), SharedAdaLin(self.D, 6 * self.C))
            if shared_aln
            else nn.Identity()
        )

        # fused norm
        if fused_norm:
            fused_norm_func = fused_ada_rms_norm if rms_norm else fused_ada_layer_norm
            if fused_norm_func is not None:  # pre-compile
                B = 2
                x = torch.randn(B, 1, self.C).requires_grad_(True)
                scale = torch.randn(B, 1, self.C).mul_(0.01).requires_grad_(True)
                shift = torch.randn(B, 1, self.C).mul_(0.01).requires_grad_(True)
                # fused_norm_func(C=self.C, eps=self.norm_eps, x=x, scale=scale, shift=shift).mean().backward()
                del B, x, scale, shift
        else:
            fused_norm_func = None

        # [backbone and head]
        self.use_flex_attn = use_flex_attn
        self.attn_fn_compile_dict = {}
        self.batch_size = batch_size
        if self.use_flex_attn:
            self.attn_fn_compile_dict = self.compile_flex_attn()

        self.drop_path_rate = drop_path_rate
        dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, depth)
        ]  # dpr means drop path rate (linearly increasing)
        self.unregistered_blocks = []
        for block_idx in range(depth):
            block = (CrossAttnBlock if self.t2i else SelfAttnBlock)(
                embed_dim=self.C,
                kv_dim=self.D,
                cross_attn_layer_scale=cross_attn_layer_scale,
                cond_dim=self.D,
                act=True,
                shared_aln=shared_aln,
                norm_layer=norm_layer,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop=drop_rate,
                drop_path=dpr[block_idx],
                tau=tau,
                cos_attn=cos_attn,
                swiglu=swiglu,
                customized_flash_attn=self.customized_flash_attn,
                fused_mlp=fused_mlp,
                fused_norm_func=fused_norm_func,
                checkpointing_sa_only=self.checkpointing == "self-attn",
                use_flex_attn=use_flex_attn,
                batch_size=batch_size,
                pad_to_multiplier=pad_to_multiplier,
                rope2d_normalized_by_hw=rope2d_normalized_by_hw,
            )
            self.unregistered_blocks.append(block)

        # [head]
        V = self.V
        if head_aln:
            self.head_nm = AdaLNBeforeHead(
                self.C,
                self.D,
                act=True,
                norm_layer=norm_layer,
                fused_norm_func=fused_norm_func,
            )
            self.head = (
                nn.Linear(self.C, V)
                if head_depth == 1
                else nn.Sequential(
                    nn.Linear(self.C, self.C, bias=True),
                    nn.GELU(approximate="tanh"),
                    nn.Linear(self.C, V),
                )
            )
        else:
            self.head_nm = MultiInpIdentity()
            self.head = (
                nn.Sequential(norm_layer(self.C), nn.Linear(self.C, V))
                if head_depth == 1
                else nn.Sequential(
                    norm_layer(self.C),
                    nn.Linear(self.C, self.C, bias=True),
                    nn.GELU(approximate="tanh"),
                    nn.Linear(self.C, V),
                )
            )

        self.num_block_chunks = block_chunks or 1
        self.num_blocks_in_a_chunk = depth // block_chunks
        print(f"{self.num_blocks_in_a_chunk=}, {depth=}, {block_chunks=}")
        assert self.num_blocks_in_a_chunk * block_chunks == depth
        if self.num_block_chunks == 1:
            self.blocks = nn.ModuleList(self.unregistered_blocks)
        else:
            self.block_chunks = nn.ModuleList()
            for i in range(self.num_block_chunks):
                self.block_chunks.append(
                    MultipleLayers(
                        self.unregistered_blocks,
                        self.num_blocks_in_a_chunk,
                        i * self.num_blocks_in_a_chunk,
                    )
                )
        print(
            f"\n[constructor]  ==== customized_flash_attn={self.customized_flash_attn} (using_flash={sum((b.sa.using_flash if self.t2i else b.attn.using_flash) for b in self.unregistered_blocks)}/{self.depth}), fused_mlp={fused_mlp} (fused_mlp={sum(b.ffn.fused_mlp_func is not None for b in self.unregistered_blocks)}/{self.depth}) ==== \n"
            f"    [Infinity config ] embed_dim={embed_dim}, num_heads={num_heads}, depth={depth}, mlp_ratio={mlp_ratio}, swiglu={swiglu} num_blocks_in_a_chunk={self.num_blocks_in_a_chunk}\n"
            f"    [drop ratios] drop_rate={drop_rate}, drop_path_rate={drop_path_rate:g} ({torch.linspace(0, drop_path_rate, depth)})",
            end="\n\n",
            flush=True,
        )

    def compile_flex_attn(self):
        attn_fn_compile_dict = {}
        for h_div_w in self.train_h_div_w_list:
            h_div_w_template = h_div_w_templates[
                np.argmin(np.abs(float(h_div_w) - h_div_w_templates))
            ]
            full_scale_schedule = dynamic_resolution_h_w[h_div_w_template][self.pn][
                "scales"
            ]
            if self.inference_mode:
                apply_flex_attn_scales = list(range(1, 1 + len(full_scale_schedule)))
                mask_type = "infinity_infer_mask_with_kv_cache"
                auto_padding = True
            else:
                mask_type = "var"
                auto_padding = False
                apply_flex_attn_scales = [
                    min(self.always_training_scales, len(full_scale_schedule))
                ]
            for scales_num in apply_flex_attn_scales:
                print(
                    f"====== apply flex attn hdivw: {h_div_w} scales: {scales_num} ======"
                )
                scale_schedule = full_scale_schedule[:scales_num]
                scale_schedule = [
                    (min(t, self.video_frames // 4 + 1), h, w)
                    for (t, h, w) in scale_schedule
                ]
                patchs_nums_tuple = tuple(scale_schedule)
                SEQ_L = sum(pt * ph * pw for pt, ph, pw in patchs_nums_tuple)
                aligned_L = (
                    SEQ_L + (self.pad_to_multiplier - SEQ_L % self.pad_to_multiplier)
                    if SEQ_L % self.pad_to_multiplier != 0
                    else SEQ_L
                )
                attn_fn = FlexAttn(
                    block_scales=patchs_nums_tuple,
                    mask_type=mask_type,
                    B=self.batch_size,
                    H=self.num_heads,
                    L=aligned_L,
                    auto_padding=auto_padding,
                )
                attn_fn_compile_dict[patchs_nums_tuple] = attn_fn

            if (
                self.video_frames > 1
            ):  # append image attn_fn when self.video_frames > 1 (namely videos)
                scale_schedule = [(1, h, w) for (t, h, w) in scale_schedule]
                patchs_nums_tuple = tuple(scale_schedule)
                SEQ_L = sum(pt * ph * pw for pt, ph, pw in patchs_nums_tuple)
                aligned_L = (
                    SEQ_L + (self.pad_to_multiplier - SEQ_L % self.pad_to_multiplier)
                    if SEQ_L % self.pad_to_multiplier != 0
                    else SEQ_L
                )
                attn_fn = FlexAttn(
                    block_scales=patchs_nums_tuple,
                    mask_type=mask_type,
                    B=self.batch_size,
                    H=self.num_heads,
                    L=aligned_L,
                )
                attn_fn_compile_dict[patchs_nums_tuple] = attn_fn
        return attn_fn_compile_dict

    def get_logits(self, h: torch.Tensor, cond_BD: Optional[torch.Tensor]):
        """
        :param h: hidden_state, shaped (B or batch_size, L or seq_len, C or hidden_dim)
        :param cond_BD: shaped (B or batch_size, D or cond_dim)
        :param tau: temperature
        :return: logits, shaped (B or batch_size, V or vocabulary_size)
        """
        with torch.amp.autocast("cuda", enabled=False):
            return self.head(self.head_nm(h.float(), cond_BD.float()))

    def add_lvl_embeding(self, feature, scale_ind, scale_schedule, need_to_pad=0):
        bs, seq_len, c = feature.shape
        patch_t, patch_h, patch_w = scale_schedule[scale_ind]
        t_mul_h_mul_w = patch_t * patch_h * patch_w
        assert t_mul_h_mul_w + need_to_pad == seq_len
        feature[:, :t_mul_h_mul_w] += self.lvl_embed(
            scale_ind
            * torch.ones((bs, t_mul_h_mul_w), dtype=torch.int).to(feature.device)
        )
        return feature

    def add_lvl_embeding_for_x_BLC(self, x_BLC, scale_schedule, need_to_pad=0):
        ptr = 0
        x_BLC_list = []
        for scale_ind, patch_t_h_w in enumerate(scale_schedule):
            scale_seq_len = np.array(patch_t_h_w).prod()
            x_BLC_this_scale = x_BLC[
                :, ptr : ptr + scale_seq_len
            ]  # shape: [bs, patch_h*patch_w, c]
            ptr += scale_seq_len
            x_BLC_this_scale = self.add_lvl_embeding(
                x_BLC_this_scale, scale_ind, scale_schedule
            )
            x_BLC_list.append(x_BLC_this_scale)
        assert x_BLC.shape[1] == (ptr + need_to_pad), (
            f"{x_BLC.shape[1]} != {ptr} + {need_to_pad}"
        )
        x_BLC_list.append(x_BLC[:, ptr:])
        x_BLC = torch.cat(x_BLC_list, dim=1)
        return x_BLC

    def forward(
        self,
        label_B_or_BLT: Union[
            torch.LongTensor, Tuple[torch.FloatTensor, torch.IntTensor, int]
        ],
        x_BLC_wo_prefix: torch.Tensor,
        scale_schedule: List[Tuple[int]],
        cfg_infer=False,
        **kwargs,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:  # returns logits_BLV
        """
        label_B_or_BLT: label_B or (kv_compact, cu_seqlens_k, max_seqlen_k)
        :return: logits BLV, V is vocab_size
        """
        if cfg_infer:
            return self.autoregressive_infer_cfg(
                label_B_or_BLT=label_B_or_BLT, scale_schedule=scale_schedule, **kwargs
            )

        x_BLC_wo_prefix = x_BLC_wo_prefix.float()  # input should be float32
        B = x_BLC_wo_prefix.shape[0]

        # [1. get input sequence x_BLC]
        with torch.amp.autocast("cuda", enabled=False):
            kv_compact, lens, cu_seqlens_k, max_seqlen_k = label_B_or_BLT
            # drop cond
            total = 0
            for le in lens:
                if random.random() < self.cond_drop_rate:
                    kv_compact[total : total + le] = self.cfg_uncond[:le]
                total += le
            must_on_graph = self.cfg_uncond[0, 0] * 0
            kv_compact = self.text_norm(kv_compact).contiguous()
            sos = cond_BD = (
                self.text_proj_for_sos((kv_compact, cu_seqlens_k, max_seqlen_k))
                .float()
                .contiguous()
            )  # cond_BD should be float32
            kv_compact = self.text_proj_for_ca(kv_compact).contiguous()
            kv_compact[0, 0] += must_on_graph
            ca_kv = kv_compact, cu_seqlens_k, max_seqlen_k

            cond_BD_or_gss = self.shared_ada_lin(
                cond_BD
            ).contiguous()  # gss: gamma, scale, shift; cond_BD_or_gss should be float32

            sos = sos.unsqueeze(1).expand(B, 1, -1) + self.pos_start.expand(B, 1, -1)
            x_BLC = torch.cat(
                (sos, self.word_embed(self.norm0_ve(x_BLC_wo_prefix))), dim=1
            )

            # [1.1. pad the seqlen dim]
            l_end = x_BLC.shape[1]
            need_to_pad = (
                l_end + self.pad_to_multiplier - 1
            ) // self.pad_to_multiplier * self.pad_to_multiplier - l_end  # 0

            if self.customized_flash_attn:
                Infinity_visible_kvlen = self.Infinity_visible_kvlen[:l_end]
                Infinity_invisible_qlen = self.Infinity_invisible_qlen[:l_end]
                attn_bias_or_two_vector = (
                    Infinity_visible_kvlen,
                    Infinity_invisible_qlen,
                )
                # todo: solve need_to_pad here
            elif self.use_flex_attn:
                if need_to_pad:
                    x_BLC = F.pad(x_BLC, (0, 0, 0, need_to_pad))
                assert x_BLC.shape[-1] % 128 == 0, "x_BLC.shape[-1] % 128 != 0"
                attn_bias_or_two_vector = None
            else:
                d: torch.Tensor = torch.cat(
                    [
                        torch.full((pn[0] * pn[1] * pn[2],), i)
                        for i, pn in enumerate(scale_schedule)
                    ]
                ).view(1, l_end, 1)
                dT = d.transpose(1, 2)  # dT: 11L
                attn_bias_for_masking = torch.where(d >= dT, 0.0, -torch.inf).reshape(
                    1, 1, l_end, l_end
                )
                attn_bias = attn_bias_for_masking[
                    :, :, :l_end, :l_end
                ].contiguous()  # attn_bias: 11LL
                if need_to_pad:
                    attn_bias = F.pad(
                        attn_bias, (0, need_to_pad, 0, need_to_pad), value=-torch.inf
                    )
                    attn_bias[0, 0, l_end:, 0] = 0
                    x_BLC = F.pad(x_BLC, (0, 0, 0, need_to_pad))
                attn_bias_or_two_vector = attn_bias.type_as(x_BLC).to(x_BLC.device)

        if self.use_flex_attn:
            attn_fn = self.attn_fn_compile_dict[tuple(scale_schedule)]
        else:
            attn_fn = None

        # [2. block loop]
        SelfAttnBlock.forward, CrossAttnBlock.forward
        checkpointing_full_block = self.checkpointing == "full-block" and self.training
        if self.num_block_chunks == 1:
            for i, b in enumerate(self.blocks):
                if self.add_lvl_embeding_only_first_block and i == 0:
                    x_BLC = self.add_lvl_embeding_for_x_BLC(
                        x_BLC, scale_schedule, need_to_pad
                    )
                if not self.add_lvl_embeding_only_first_block:
                    x_BLC = self.add_lvl_embeding_for_x_BLC(
                        x_BLC, scale_schedule, need_to_pad
                    )
                if checkpointing_full_block:
                    x_BLC = torch.utils.checkpoint.checkpoint(
                        b,
                        x_BLC,
                        cond_BD_or_gss,
                        ca_kv,
                        attn_bias_or_two_vector,
                        attn_fn,
                        scale_schedule,
                        self.rope2d_freqs_grid,
                        use_reentrant=False,
                    )
                else:
                    x_BLC = b(
                        x=x_BLC,
                        cond_BD=cond_BD_or_gss,
                        ca_kv=ca_kv,
                        attn_bias_or_two_vector=attn_bias_or_two_vector,
                        attn_fn=attn_fn,
                        scale_schedule=scale_schedule,
                        rope2d_freqs_grid=self.rope2d_freqs_grid,
                    )
        else:
            for i, chunk in enumerate(self.block_chunks):  # this path
                if self.add_lvl_embeding_only_first_block and i == 0:
                    x_BLC = self.add_lvl_embeding_for_x_BLC(
                        x_BLC, scale_schedule, need_to_pad
                    )
                if not self.add_lvl_embeding_only_first_block:
                    x_BLC = self.add_lvl_embeding_for_x_BLC(
                        x_BLC, scale_schedule, need_to_pad
                    )
                x_BLC = chunk(
                    x=x_BLC,
                    cond_BD=cond_BD_or_gss,
                    ca_kv=ca_kv,
                    attn_bias_or_two_vector=attn_bias_or_two_vector,
                    attn_fn=attn_fn,
                    scale_schedule=scale_schedule,
                    checkpointing_full_block=checkpointing_full_block,
                    rope2d_freqs_grid=self.rope2d_freqs_grid,
                )

        # [3. unpad the seqlen dim, and then get logits]
        return self.get_logits(
            x_BLC[:, :l_end], cond_BD
        )  # return logits BLV, V is vocab_size

    @torch.no_grad()
    def autoregressive_infer_cfg(
        self,
        vae=None,
        scale_schedule=None,  # # 决定生成的尺度序列，例如 [(1,1), (2,2), (4,4)...]
        label_B_or_BLT=None,  # # 文本条件 (Prompt) 的 Embedding
        B=1,  # # Batch Size (一次生成几张图)
        negative_label_B_or_BLT=None,  # 负向提示词 (Negative Prompt)
        force_gt_Bhw=None,
        g_seed=None,
        cfg_list=[],
        tau_list=[],
        cfg_sc=3,
        top_k=0,
        top_p=0.0,
        returns_vemb=0,
        ratio_Bl1=None,
        gumbel=0,
        norm_cfg=False,
        cfg_exp_k: float = 0.0,
        cfg_insertion_layer=[-5],  # CFG 插入层级控制
        vae_type=0,
        softmax_merge_topk=-1,
        ret_img=False,
        trunk_scale=1000,
        gt_leak=0,
        gt_ls_Bl=None,
        inference_mode=False,
        save_img_path=None,
        sampling_per_bits=1,
    ):  # returns List[idx_Bl]
        if g_seed is None:
            rng = None
        else:
            self.rng.manual_seed(g_seed)
            rng = self.rng
        assert len(cfg_list) >= len(scale_schedule)
        assert len(tau_list) >= len(scale_schedule)

        # scale_schedule is used by infinity, vae_scale_schedule is used by vae if there exists a spatial patchify,
        # we need to convert scale_schedule to vae_scale_schedule by multiply 2 to h and w
        if self.apply_spatial_patchify:
            vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
        else:
            vae_scale_schedule = scale_schedule

        # --- 3. 准备条件输入 (Conditioning) ---
        # label_B_or_BLT 包含了文本 Prompt 的编码信息 (kv_compact)
        kv_compact, lens, cu_seqlens_k, max_seqlen_k = label_B_or_BLT
        # [核心逻辑]: 构造 CFG (Classifier-Free Guidance) 的 Batch
        bs = 2 * B
        # if not negative_label_B_or_BLT:

        # 构造无条件部分 (Unconditional Input)
        kv_compact_un = kv_compact.clone()
        total = 0
        for le in lens:
            kv_compact_un[total : total + le] = (self.cfg_uncond)[:le]
            total += le

        # 拼接到一起: [有条件, 无条件]
        kv_compact = torch.cat((kv_compact, kv_compact_un), dim=0)
        cu_seqlens_k = torch.cat(
            (cu_seqlens_k, cu_seqlens_k[1:] + cu_seqlens_k[-1]), dim=0
        )

        # 对文本条件做 Normalization 和 Projection
        kv_compact = self.text_norm(kv_compact)

        # SOS (Start of Sequence): 生成起始 Token，类似“画板的第一个点”
        sos = cond_BD = self.text_proj_for_sos(
            (kv_compact, cu_seqlens_k, max_seqlen_k)
        )  # sos shape: [2, 4096]

        # Cross Attention 的 Key/Value
        kv_compact = self.text_proj_for_ca(kv_compact)  # kv_compact shape: [304, 4096]
        ca_kv = kv_compact, cu_seqlens_k, max_seqlen_k
        # 初始化上一阶段的输出 (last_stage)，初始就是 SOS + 位置编码
        last_stage = sos.unsqueeze(1).expand(bs, 1, -1) + self.pos_start.expand(
            bs, 1, -1
        )

        # 混合精度处理条件
        with torch.amp.autocast("cuda", enabled=False):
            cond_BD_or_gss = self.shared_ada_lin(cond_BD.float()).float().contiguous()

        accu_BChw, cur_L, ret = (
            None,
            0,
            [],
        )  # current length, list of reconstructed images
        idx_Bl_list, idx_Bld_list = [], []

        # --- 4. 开启 KV Caching (加速自回归) ---
        # 因为每一层生成都会复用之前的计算结果，所以开启 KV Cache
        if inference_mode:
            for b in self.unregistered_blocks:
                (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(True)
        else:
            assert self.num_block_chunks > 1
            for block_chunk_ in self.block_chunks:
                for module in block_chunk_.module.module:
                    (
                        module.sa if isinstance(module, CrossAttnBlock) else module.attn
                    ).kv_caching(True)

        # --- 5. 解析 CFG 插入位置 ---
        # 这是一个高级技巧：CFG 不仅仅可以在最后 logits 层做，也可以在中间层做
        abs_cfg_insertion_layers = []
        add_cfg_on_logits, add_cfg_on_probs = False, False
        leng = len(self.unregistered_blocks)
        for item in cfg_insertion_layer:
            if item == 0:  # add cfg on logits
                add_cfg_on_logits = True
            elif item == 1:  # add cfg on probs
                add_cfg_on_probs = True  # todo in the future, we may want to add cfg on logits and probs
            elif item < 0:  # determine to add cfg at item-th layer's output
                assert leng + item > 0, (
                    f"cfg_insertion_layer: {item} is not valid since len(unregistered_blocks)={self.num_block_chunks}"
                )
                abs_cfg_insertion_layers.append(leng + item)
            else:
                raise ValueError(f"cfg_insertion_layer: {item} is not valid")

        num_stages_minus_1 = len(scale_schedule) - 1
        summed_codes = 0

        # 核心循环：Scale by Scale 生成
        for si, pn in enumerate(scale_schedule):  # si: i-th segment
            cfg = cfg_list[si]
            if si >= trunk_scale:
                break
            # Flex Attention 相关配置 (优化注意力计算)
            cur_L += np.array(pn).prod()
            need_to_pad = 0
            attn_fn = None
            if self.use_flex_attn:
                attn_fn = self.attn_fn_compile_dict.get(
                    tuple(scale_schedule[: (si + 1)]), None
                )

            # assert self.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L].sum() == 0, f'AR with {(self.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L] != 0).sum()} / {self.attn_bias_for_masking[:, :, last_L:cur_L, :cur_L].numel()} mask item'
            layer_idx = 0
            # --- 遍历所有 Transformer Block ---
            for block_idx, b in enumerate(self.block_chunks):
                # 添加 Level Embedding (告诉模型当前是第几层分辨率)
                # last_stage shape: [4, 1, 2048], cond_BD_or_gss.shape: [4, 1, 6, 2048], ca_kv[0].shape: [64, 2048], ca_kv[1].shape [5], ca_kv[2]: int
                if self.add_lvl_embeding_only_first_block and block_idx == 0:
                    last_stage = self.add_lvl_embeding(
                        last_stage, si, scale_schedule, need_to_pad=need_to_pad
                    )
                if not self.add_lvl_embeding_only_first_block:
                    last_stage = self.add_lvl_embeding(
                        last_stage, si, scale_schedule, need_to_pad=need_to_pad
                    )

                # --- Block 前向计算 ---
                for m in b.module:
                    # m() 是 Block 的 forward，计算注意力等
                    last_stage = m(
                        x=last_stage,
                        cond_BD=cond_BD_or_gss,
                        ca_kv=ca_kv,
                        attn_bias_or_two_vector=None,
                        attn_fn=attn_fn,
                        scale_schedule=scale_schedule,
                        rope2d_freqs_grid=self.rope2d_freqs_grid,
                        scale_ind=si,
                    )
                    # [CFG 注入点 1]: 中间层特征混合
                    # 如果配置了在中间层做 CFG，就在这里根据公式混合特征
                    # Formula: Result = CFG * Cond + (1-CFG) * Uncond
                    if (cfg != 1) and (layer_idx in abs_cfg_insertion_layers):
                        # print(f'add cfg={cfg} on {layer_idx}-th layer output')
                        last_stage = cfg * last_stage[:B] + (1 - cfg) * last_stage[B:]
                        last_stage = torch.cat((last_stage, last_stage), 0)
                    layer_idx += 1

            # --- 7. 计算 Logits (预测概率) ---
            if (cfg != 1) and add_cfg_on_logits:
                # [CFG 注入点 2]: Logits 层面混合 (最常用的方式)
                # 先算出所有 Logits，除以温度 tau (这里是 0.5)
                # tau 越小，分布越尖锐，生成的图越确定/清晰；tau 越大越发散
                # print(f'add cfg on add_cfg_on_logits')
                logits_BlV = self.get_logits(last_stage, cond_BD).mul(1 / tau_list[si])

                # 执行 CFG 公式
                # logits_BlV[:B] 是有条件结果，logits_BlV[B:] 是无条件结果
                logits_BlV = cfg * logits_BlV[:B] + (1 - cfg) * logits_BlV[B:]
            else:
                # 如果不需 CFG，直接取有条件的前半部分
                logits_BlV = self.get_logits(last_stage[:B], cond_BD[:B]).mul(
                    1 / tau_list[si]
                )

            # --- 8. 采样 (Sampling) ---
            # 此时 logits_BlV 已经是混合后的结果，只剩 B 个样本
            tmp_bs, tmp_seq_len = logits_BlV.shape[:2]
            logits_BlV = logits_BlV.reshape(tmp_bs, -1, 2)
            idx_Bld = sample_with_top_k_top_p_also_inplace_modifying_logits_(
                logits_BlV,
                rng=rng,
                top_k=top_k or self.top_k,
                top_p=top_p or self.top_p,
                num_samples=1,
            )[:, :, 0]
            idx_Bld = idx_Bld.reshape(tmp_bs, tmp_seq_len, -1)

            assert returns_vemb
            if si < gt_leak:
                idx_Bld = gt_ls_Bl[si]
            else:
                # 处理 patchify 和 pixel shuffle (类似上采样)
                assert pn[0] == 1
                idx_Bld = idx_Bld.reshape(
                    B, pn[1], pn[2], -1
                )  # shape: [B, h, w, d] or [B, h, w, 4d]
                if self.apply_spatial_patchify:  # unpatchify operation
                    idx_Bld = idx_Bld.permute(0, 3, 1, 2)  # [B, 4d, h, w]
                    idx_Bld = torch.nn.functional.pixel_shuffle(
                        idx_Bld, 2
                    )  # [B, d, 2h, 2w]
                    idx_Bld = idx_Bld.permute(0, 2, 3, 1)  # [B, 2h, 2w, d]
                idx_Bld = idx_Bld.unsqueeze(1)  # [B, 1, h, w, d] or [B, 1, 2h, 2w, d]

            idx_Bld_list.append(idx_Bld)
            # 将索引转回 Codebook 向量
            codes = vae.quantizer.lfq.indices_to_codes(
                idx_Bld, label_type="bit_label"
            )  # [B, d, 1, h, w] or [B, d, 1, 2h, 2w]

            # [关键]: 残差累加 (Residual Accumulation)
            # VAR 通常是预测 Residual，所以要累加到之前的 summed_codes 上
            if si != num_stages_minus_1:
                # 插值上采样，准备作为下一阶段的输入 (Condition)
                summed_codes += F.interpolate(
                    codes,
                    size=vae_scale_schedule[-1],
                    mode=vae.quantizer.z_interplote_up,
                )
                last_stage = F.interpolate(
                    summed_codes,
                    size=vae_scale_schedule[si + 1],
                    mode=vae.quantizer.z_interplote_up,
                )  # [B, d, 1, h, w] or [B, d, 1, 2h, 2w]
                # 调整形状以适应 Transformer 输入 [Batch, Seq_Len, Dim]
                last_stage = last_stage.squeeze(-3)  # [B, d, h, w] or [B, d, 2h, 2w]
                if self.apply_spatial_patchify:  # patchify operation
                    last_stage = torch.nn.functional.pixel_unshuffle(
                        last_stage, 2
                    )  # [B, 4d, h, w]
                last_stage = last_stage.reshape(
                    *last_stage.shape[:2], -1
                )  # [B, d, h*w] or [B, 4d, h*w]
                last_stage = torch.permute(
                    last_stage, [0, 2, 1]
                )  # [B, h*w, d] or [B, h*w, 4d]
            else:
                summed_codes += codes  # 最后一层直接加，不用再变了

            if si != num_stages_minus_1:
                last_stage = self.word_embed(self.norm0_ve(last_stage))
                last_stage = last_stage.repeat(bs // B, 1, 1)

        # --- 10. 清理与解码 ---
        # 关闭 KV Caching
        if inference_mode:
            for b in self.unregistered_blocks:
                (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(False)
        else:
            assert self.num_block_chunks > 1
            for block_chunk_ in self.block_chunks:
                for module in block_chunk_.module.module:
                    (
                        module.sa if isinstance(module, CrossAttnBlock) else module.attn
                    ).kv_caching(False)

        img = vae.decode(summed_codes.squeeze(-3))

        img = (img + 1) / 2
        img = img.permute(0, 2, 3, 1).mul_(255).to(torch.uint8).flip(dims=(3,))
        return img

    @for_visualize
    def vis_key_params(self, ep):
        return

    def load_state_dict(self, state_dict: Dict[str, Any], strict=False, assign=False):
        for k in state_dict:
            if "cfg_uncond" in k:
                old, new = state_dict[k], self.cfg_uncond.data
                min_tlen = min(old.shape[0], new.shape[0])
                if min_tlen == old.shape[0]:
                    state_dict[k] = torch.cat(
                        (old.to(device=new.device, dtype=new.dtype), new[min_tlen:])
                    )
                else:
                    state_dict[k] = old[:min_tlen]

        for buf_name in (
            "lvl_1L",
            "attn_bias_for_masking",
            "Infinity_visible_kvlen",
            "Infinity_invisible_qlen",
        ):
            state_dict.pop(buf_name, None)
            if hasattr(self, buf_name):
                state_dict[buf_name] = getattr(self, buf_name)

        return super().load_state_dict(
            state_dict=state_dict, strict=strict, assign=assign
        )

    def special_init(
        self,
        aln_init: float,
        aln_gamma_init: float,
        scale_head: float,
        scale_proj: int,
    ):
        # init head's norm
        if isinstance(self.head_nm, AdaLNBeforeHead):
            self.head_nm.ada_lin[-1].weight.data.mul_(
                aln_init
            )  # there's no gamma for head
            if (
                hasattr(self.head_nm.ada_lin[-1], "bias")
                and self.head_nm.ada_lin[-1].bias is not None
            ):
                self.head_nm.ada_lin[-1].bias.data.zero_()

        # init head's proj
        if scale_head >= 0:
            if isinstance(self.head, nn.Linear):
                self.head.weight.data.mul_(scale_head)
                self.head.bias.data.zero_()
            elif isinstance(self.head, nn.Sequential):
                self.head[-1].weight.data.mul_(scale_head)
                self.head[-1].bias.data.zero_()

        depth = len(self.unregistered_blocks)
        for block_idx, sab in enumerate(self.unregistered_blocks):
            sab: Union[SelfAttnBlock, CrossAttnBlock]
            # init proj
            scale = 1 / math.sqrt(2 * depth if scale_proj == 1 else 2 * (1 + block_idx))
            if scale_proj == 1:
                if self.t2i:
                    sab.sa.proj.weight.data.mul_(scale)
                    sab.ca.proj.weight.data.mul_(scale)
                else:
                    sab.attn.proj.weight.data.mul_(scale)
                sab.ffn.fc2.weight.data.mul_(scale)
            # if sab.using_swiglu:
            #     nn.init.ones_(sab.ffn.fcg.bias)
            #     nn.init.trunc_normal_(sab.ffn.fcg.weight, std=1e-5)

            # init ada_lin
            if hasattr(sab, "ada_lin"):
                lin = sab.ada_lin[-1]
                lin.weight.data[: 2 * self.C].mul_(aln_gamma_init)  # init gamma
                lin.weight.data[2 * self.C :].mul_(aln_init)  # init scale and shift
                if hasattr(lin, "bias") and lin.bias is not None:
                    lin.bias.data.zero_()
            elif hasattr(sab, "ada_gss"):
                sab.ada_gss.data[:, :, :2, :].mul_(aln_gamma_init)  # init gamma
                sab.ada_gss.data[:, :, 2:, :].mul_(aln_init)  # init scale and shift

    def extra_repr(self):
        return f"drop_path_rate={self.drop_path_rate}"

    def get_layer_id_and_scale_exp(self, para_name: str):
        raise NotImplementedError

    @torch.no_grad()
    def autoregressive_infer_cfg_erec_trio(
        self,
        vae=None,
        scale_schedule=None,
        label_B_or_BLT=None,
        B=1,
        negative_label_B_or_BLT=None,
        force_gt_Bhw=None,
        g_seed=None,
        cfg_list=[],
        tau_list=[],
        cfg_sc=3,
        top_k=0,
        top_p=0.0,
        returns_vemb=0,
        ratio_Bl1=None,
        gumbel=0,
        norm_cfg=False,
        cfg_exp_k: float = 0.0,
        cfg_insertion_layer=[-5],
        vae_type=0,
        softmax_merge_topk=-1,
        ret_img=False,
        trunk_scale=1000,
        gt_leak=0,
        gt_ls_Bl=None,
        inference_mode=False,
        save_img_path=None,
        sampling_per_bits=1,
        tau_low=0.10,
        tau_high=0.05,
        ind_sample=True,
        source_rep=False,
    ):
        if g_seed is None:
            rng = None
        else:
            self.rng.manual_seed(g_seed)
            rng = self.rng

        B_gen = 2
        bs_cfg = 2 * B_gen  # 4

        if self.apply_spatial_patchify:
            vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
        else:
            vae_scale_schedule = scale_schedule

        final_h, final_w = vae_scale_schedule[-1][1], vae_scale_schedule[-1][2]

        # --- 1. 解包 Cond Tuple 获取 Lengths ---
        # kv, lens, cu, max_seq = cond_tuple
        src_cond_tuple = label_B_or_BLT[0]
        tgt_cond_tuple = label_B_or_BLT[1]
        src_len = src_cond_tuple[1][0]
        tgt_len = tgt_cond_tuple[1][0]

        # 辅助函数: 获取投影后的 KV, SOS (不包含 cu_seqlens, 我们后面动态算)
        def get_cond_components_raw(cond_tuple):
            kv, lens, cu, max_seq = cond_tuple

            # Uncond
            kv_un = kv.clone()
            total = 0
            for le in lens:
                kv_un[total : total + le] = (self.cfg_uncond)[:le]
                total += le

            # Cond
            kv_norm = self.text_norm(kv)
            sos_cond = self.text_proj_for_sos((kv_norm, cu, max_seq))
            k_cond = self.text_proj_for_ca(kv_norm)  # 只拿 Projected KV Tensor

            # Uncond
            kv_un_norm = self.text_norm(kv_un)
            sos_uncond = self.text_proj_for_sos((kv_un_norm, cu, max_seq))
            k_uncond = self.text_proj_for_ca(kv_un_norm)  # 只拿 Projected KV Tensor

            return sos_cond, k_cond, sos_uncond, k_uncond

        # 获取 Raw Tensors
        sos_src, k_src, sos_un_src, k_un_src = get_cond_components_raw(src_cond_tuple)
        sos_tgt, k_tgt, _, _ = get_cond_components_raw(tgt_cond_tuple)
        # 注意: 我们这里复用 src 的 uncond 作为通用的 uncond (假设无条件都是空)

        # 预计算 AdaLN
        with torch.amp.autocast("cuda", enabled=False):
            cond_BD_src = self.shared_ada_lin(sos_src.float()).float().contiguous()
            cond_BD_tgt = self.shared_ada_lin(sos_tgt.float()).float().contiguous()
            cond_BD_un = self.shared_ada_lin(sos_un_src.float()).float().contiguous()

        # --- 初始化 Last Stage ---
        # [Src, Src, Un_Src, Un_Src]
        init_sos = torch.cat([sos_src, sos_src, sos_un_src, sos_un_src], dim=0)
        last_stage = init_sos.unsqueeze(1) + self.pos_start.expand(bs_cfg, 1, -1)

        # --- 动态计算 cu_seqlens 的辅助函数 ---
        def recompute_cu_seqlens(length_list, device):
            # 1. 计算 cumulative sum
            cu_seqlens = torch.tensor(
                [0] + length_list, device=device, dtype=torch.int32
            ).cumsum(0)
            # 2. 计算 max_seqlen
            max_seqlen = max(length_list)
            return cu_seqlens.int(), max_seqlen

        # KV Cache Setup
        if inference_mode:
            for b in self.unregistered_blocks:
                (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(True)
        else:
            for block_chunk_ in self.block_chunks:
                for module in block_chunk_.module.module:
                    (
                        module.sa if isinstance(module, CrossAttnBlock) else module.attn
                    ).kv_caching(True)

        abs_cfg_insertion_layers = []
        add_cfg_on_logits = False
        leng = len(self.unregistered_blocks)
        for item in cfg_insertion_layer:
            if item == 0:
                add_cfg_on_logits = True
            elif item < 0:
                abs_cfg_insertion_layers.append(leng + item)

        summed_codes = 0
        gt_summed_codes = 0  # <--- 平行宇宙的完美 GT
        num_stages_minus_1 = len(scale_schedule) - 1

        # ============================================================
        # 核心循环
        # ============================================================
        accu_BChw, cur_L, ret = None, 0, []
        idx_Bld_list = []
        js_dist_list = []
        # l2_dist_list = []
        # gt_conf_list = []
        background_ratio = None
        for si, pn in enumerate(scale_schedule):
            # print(f"si: {si}")
            cfg = cfg_list[si]
            if si >= trunk_scale:
                break

            cur_L += np.array(pn).prod()
            need_to_pad = 0
            attn_fn = None
            if self.use_flex_attn:
                attn_fn = self.attn_fn_compile_dict.get(
                    tuple(scale_schedule[: (si + 1)]), None
                )

            # ------------------------------------------------------------------
            # 动态组装 Batch Condition & 计算对应的 cu_seqlens
            # Batch Order: [Pipeline A, Pipeline B, Uncond A, Uncond B]
            # ------------------------------------------------------------------

            if si < gt_leak:
                # Case A: [Src, Src, Un_Src, Un_Src]
                curr_cond_BD_batch = torch.cat(
                    [cond_BD_src, cond_BD_src, cond_BD_un, cond_BD_un], dim=0
                )
                curr_sos_batch = torch.cat(
                    [sos_src, sos_src, sos_un_src, sos_un_src], dim=0
                )

                # 拼接 KV
                curr_k = torch.cat([k_src, k_src, k_un_src, k_un_src], dim=0)
                # 长度列表
                curr_lens = [src_len, src_len, src_len, src_len]

            else:
                # Case B: [Src, Tgt, Un_Src, Un_Src]
                curr_cond_BD_batch = torch.cat(
                    [cond_BD_src, cond_BD_tgt, cond_BD_un, cond_BD_un], dim=0
                )
                curr_sos_batch = torch.cat(
                    [sos_src, sos_tgt, sos_un_src, sos_un_src], dim=0
                )

                # 拼接 KV
                curr_k = torch.cat([k_src, k_tgt, k_un_src, k_un_src], dim=0)
                # 长度列表 (注意第二个变成了 tgt_len)
                curr_lens = [src_len, tgt_len, src_len, src_len]

            # [关键修复]: 动态重新计算 cu_seqlens_k
            curr_cu, curr_max = recompute_cu_seqlens(curr_lens, device=curr_k.device)
            curr_ca_kv = (curr_k, curr_cu, curr_max)

            # ------------------------------------------------------------------

            layer_idx = 0
            for block_idx, b in enumerate(self.block_chunks):
                if self.add_lvl_embeding_only_first_block and block_idx == 0:
                    last_stage = self.add_lvl_embeding(
                        last_stage, si, scale_schedule, need_to_pad=need_to_pad
                    )
                if not self.add_lvl_embeding_only_first_block:
                    last_stage = self.add_lvl_embeding(
                        last_stage, si, scale_schedule, need_to_pad=need_to_pad
                    )

                for m in b.module:
                    last_stage = m(
                        x=last_stage,
                        cond_BD=curr_cond_BD_batch,
                        ca_kv=curr_ca_kv,  # <--- 使用修正后的 ca_kv
                        attn_bias_or_two_vector=None,
                        attn_fn=attn_fn,
                        scale_schedule=scale_schedule,
                        rope2d_freqs_grid=self.rope2d_freqs_grid,
                        scale_ind=si,
                    )

                    if (cfg != 1) and (layer_idx in abs_cfg_insertion_layers):
                        cond_feat = last_stage[:B_gen]
                        uncond_feat = last_stage[B_gen:]
                        guided = uncond_feat + cfg * (cond_feat - uncond_feat)
                        last_stage = torch.cat((guided, guided), 0)
                    layer_idx += 1

            # --- Logits (不变) ---
            if (cfg != 1) and add_cfg_on_logits:
                logits_BlV = self.get_logits(last_stage, curr_sos_batch).mul(
                    1 / tau_list[si]
                )
                logits_cond = logits_BlV[:B_gen]
                logits_uncond = logits_BlV[B_gen:]
                logits_BlV = logits_uncond + cfg * (logits_cond - logits_uncond)
            else:
                logits_BlV = self.get_logits(
                    last_stage[:B_gen], curr_sos_batch[:B_gen]
                ).mul(1 / tau_list[si])

            if si >= gt_leak:
                js_dist = compute_token_level_jsd(logits_BlV)
                h, w = pn[1], pn[2]
                js_matrix = js_dist.view(h, w).detach().float().cpu()
                js_mean = js_matrix.mean().item()
                js_dist_list.append(
                    {
                        "si": si,
                        "resolution": (h, w),
                        "matrix": js_matrix,
                        "mean": js_mean,
                    }
                )

            tmp_bs, tmp_seq_len = logits_BlV.shape[:2]

            logits_for_sampling = logits_BlV.reshape(tmp_bs, -1, 2)
            # print(f"si: {si}, pn: {pn}, logits_BlV: {logits_BlV.shape}")
            if ind_sample:
                idx_Bld = sample_with_top_k_top_p_also_inplace_modifying_logits_(
                    logits_for_sampling,
                    rng=rng,
                    top_k=top_k,
                    top_p=top_p,
                    num_samples=1,
                )[:, :, 0]
            else:
                idx_Bld = sample_with_shared_gumbel_noise(
                    logits_for_sampling,
                    rng=rng,
                    top_k=top_k,
                    top_p=top_p,
                    num_samples=1,
                )[:, :, 0]

            idx_Bld = idx_Bld.reshape(tmp_bs, tmp_seq_len, -1)

            #### --- GT Leakage ---
            if si < gt_leak:
                gt_token = gt_ls_Bl[si]
                # [Fix]: gt_token 通常是 5 维的 [1, 1, H, W, 32]
                # 之前的 repeat(B_gen, 1, 1, 1) 会报错，因为少了一个维度
                if gt_token.shape[0] == 1:
                    # 动态构建 repeat 参数，保证无论 gt_token 是几维都能工作
                    repeat_dims = [1] * gt_token.ndim
                    repeat_dims[0] = B_gen
                    gt_token = gt_token.repeat(*repeat_dims)
                idx_Bld = gt_token
            else:
                idx_Bld = idx_Bld.reshape(B_gen, pn[1], pn[2], -1)
                if self.apply_spatial_patchify:
                    idx_Bld = idx_Bld.permute(0, 3, 1, 2)
                    idx_Bld = torch.nn.functional.pixel_shuffle(idx_Bld, 2)
                    idx_Bld = idx_Bld.permute(0, 2, 3, 1)
                idx_Bld = idx_Bld.unsqueeze(1)

            idx_Bld_list.append(idx_Bld)
            codes = vae.quantizer.lfq.indices_to_codes(idx_Bld, label_type="bit_label")

            # 获取纯净的 GT Codes
            D = idx_Bld.shape[-1]
            gt_src = gt_ls_Bl[si].to(idx_Bld.device).to(idx_Bld.dtype)
            gt_flat = gt_src.reshape(1, -1, D)
            batch_size = idx_Bld.shape[0]
            tokens_per_sample = idx_Bld.numel() // (batch_size * D)
            if gt_flat.shape[1] == tokens_per_sample:
                target_single_shape = (1,) + idx_Bld.shape[1:]
                gt_indices = gt_flat.reshape(target_single_shape)
                gt_indices = gt_indices.expand(batch_size, *idx_Bld.shape[1:])
                gt_codes = vae.quantizer.lfq.indices_to_codes(
                    gt_indices, label_type="bit_label"
                )
            else:
                print(
                    f"⚠️ Warning at L{si}: GT tokens {gt_flat.shape[1]} != Gen tokens {tokens_per_sample}. Using generated codes for GT stream."
                )

            # tau_high = 0.6
            if si != num_stages_minus_1:
                # A. 累加生成的 Codes
                # 使用 vae_scale_schedule[-1] 意味着我们总是在最终分辨率上累加
                current_up = F.interpolate(
                    codes,
                    size=vae_scale_schedule[-1],
                    mode=vae.quantizer.z_interplote_up,
                )
                summed_codes += current_up

                gt_current_up = F.interpolate(
                    gt_codes,
                    size=vae_scale_schedule[-1],
                    mode=vae.quantizer.z_interplote_up,
                )
                gt_summed_codes += gt_current_up

                # abs
                # if si >= gt_leak and js_dist is not None:
                #     mask_flat = (js_dist.view(-1) < ((si - bias)* tau_low)).float().to(summed_codes.device) # [L]
                # mask_flat = (js_dist.view(-1) < tau_low).float().to(summed_codes.device) # [L]

                # quantile
                if si >= gt_leak and js_dist is not None:
                    js_flat = js_dist.view(-1)

                    if si == gt_leak:
                        # 在 gt_leak 层，用绝对阈值 tau_low 计算背景百分比，并记录下来
                        background_ratio = (js_flat < tau_low).float().mean().item()

                    if background_ratio is not None and background_ratio > 0:
                        # 之后每层都用同一个百分比，动态找分位数阈值
                        # quantile(background_ratio) 即找到最小的 background_ratio 部分对应的分位值
                        dynamic_threshold = torch.quantile(
                            js_flat.float(), background_ratio
                        )
                        mask_flat = (
                            (js_flat <= dynamic_threshold)
                            .float()
                            .to(summed_codes.device)
                        )
                    else:
                        mask_flat = torch.zeros_like(js_flat).to(summed_codes.device)

                    curr_h, curr_w = pn[1], pn[2]
                    mask_spatial = mask_flat.view(1, 1, curr_h, curr_w)  # [1, 1, h, w]
                    final_size = summed_codes.shape[-2:]  # (Final_H, Final_W)
                    mask_upsampled = F.interpolate(
                        mask_spatial, size=final_size, mode="nearest"
                    )
                    summed_codes = (
                        mask_upsampled * gt_summed_codes
                        + (1 - mask_upsampled) * summed_codes
                    )

                last_stage = F.interpolate(
                    summed_codes,
                    size=vae_scale_schedule[si + 1],
                    mode=vae.quantizer.z_interplote_up,
                )

                last_stage = last_stage.squeeze(-3)
                if self.apply_spatial_patchify:
                    last_stage = torch.nn.functional.pixel_unshuffle(last_stage, 2)
                last_stage = last_stage.reshape(*last_stage.shape[:2], -1)
                last_stage = torch.permute(last_stage, [0, 2, 1])
            else:
                summed_codes += codes
                gt_summed_codes += gt_codes
                half_B = codes.shape[0] // 2

                # # 1. Source Stream 依然强制对齐 GT
                # summed_codes[:half_B] = gt_summed_codes[:half_B]

                if len(js_dist_list) > 0:
                    target_hw = summed_codes.shape[-2:]

                    acc_map = accumulate_js_maps(
                        js_dist_list, target_size=target_hw, gt_leak=gt_leak, norm=False
                    ).to(summed_codes.device)

                    if acc_map.ndim == 2:
                        acc_map = acc_map.unsqueeze(0).unsqueeze(0)
                    if acc_map.shape[-2:] != target_hw:
                        acc_map = F.interpolate(
                            acc_map,
                            size=target_hw,
                            mode="bilinear",
                            align_corners=False,
                        )

                    final_mask = (acc_map < tau_high).float()
                    final_mask = final_mask.unsqueeze(2)

                    # === Source Stream ===
                    if source_rep:
                        # 原逻辑：强制全量对齐 GT
                        summed_codes[:half_B] = gt_summed_codes[:half_B]
                    else:
                        # 新逻辑：只替换 JS 低的区域
                        summed_codes[:half_B] = (
                            final_mask * gt_summed_codes[:half_B]
                            + (1 - final_mask) * summed_codes[:half_B]
                        )

                    target_gen = summed_codes[half_B:]
                    target_gt = gt_summed_codes[half_B:]
                    summed_codes[half_B:] = (
                        final_mask * target_gt + (1 - final_mask) * target_gen
                    )
                else:
                    if source_rep:
                        summed_codes[:half_B] = gt_summed_codes[:half_B]

            if si != num_stages_minus_1:
                last_stage = self.word_embed(self.norm0_ve(last_stage))
                last_stage = torch.cat([last_stage, last_stage], dim=0)

        if inference_mode:
            for b in self.unregistered_blocks:
                (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(False)
        else:
            for block_chunk_ in self.block_chunks:
                for module in block_chunk_.module.module:
                    (
                        module.sa if isinstance(module, CrossAttnBlock) else module.attn
                    ).kv_caching(False)

        final_resolution = (vae_scale_schedule[-1][1], vae_scale_schedule[-1][2])
        acc_map = accumulate_js_maps(
            js_dist_list, target_size=final_resolution, gt_leak=gt_leak
        )
        acc_map_norm = accumulate_js_maps(
            js_dist_list, target_size=final_resolution, gt_leak=gt_leak, norm=True
        )

        if acc_map is not None:
            acc_mean = acc_map.mean().item()
            acc_mean_norm = acc_map.mean().item()
            js_dist_list.append(
                {
                    "si": "accumulated",
                    "resolution": final_resolution,
                    "matrix": acc_map,
                    "mean": acc_mean,
                }
            )
            js_dist_list.append(
                {
                    "si": "accumulated_normed",
                    "resolution": final_resolution,
                    "matrix": acc_map_norm,
                    "mean": acc_mean_norm,
                }
            )

            bg_mask_vis = final_mask.squeeze().float().cpu()  # [H, W]
            js_dist_list.append(
                {
                    "si": "bg_mask",
                    "resolution": tuple(target_hw),
                    "matrix": bg_mask_vis,  # 0 = 生成区, 1 = 背景保护区
                    "mean": bg_mask_vis.mean().item(),
                    "tau_high": tau_high,
                }
            )

        img = vae.decode(summed_codes.squeeze(-3))
        img = (img + 1) / 2
        img = img.permute(0, 2, 3, 1).mul_(255).to(torch.uint8).flip(dims=(3,))

        return img, js_dist_list  # [js_dist_list, gt_conf_list, l2_dist_list]


def sample_with_shared_gumbel_noise(
    logits_BlV: torch.Tensor,
    top_k: int = 0,
    top_p: float = 0.0,
    rng=None,
    num_samples=1,
) -> torch.Tensor:
    B, l, V = logits_BlV.shape
    if top_p > 0:
        sorted_logits, sorted_idx = logits_BlV.sort(dim=-1, descending=False)
        sorted_idx_to_remove = sorted_logits.softmax(dim=-1).cumsum_(dim=-1) <= (
            1 - top_p
        )
        sorted_idx_to_remove[..., -1:] = False
        logits_BlV.masked_fill_(
            sorted_idx_to_remove.scatter(
                sorted_idx.ndim - 1, sorted_idx, sorted_idx_to_remove
            ),
            -torch.inf,
        )

    epsilon = 1e-10
    uniforms = torch.rand(
        (1, l, V), generator=rng, device=logits_BlV.device, dtype=logits_BlV.dtype
    )
    gumbel_noise = -torch.log(-torch.log(uniforms + epsilon) + epsilon)
    perturbed_logits = logits_BlV + gumbel_noise
    sample_idx = perturbed_logits.argmax(dim=-1).unsqueeze(-1)

    return sample_idx


def compute_token_level_jsd(logits_BlV):
    """
    鲁棒版: 计算 Source 和 Target 在 Token Level 的 Jensen-Shannon Distance。
    自动适配 32 bits (dim=64), 56 bits (dim=112) 或其他维度。

    Args:
        logits_BlV: Shape [2, Seq_Len, Channels]
                    例如 [2, 144, 112] 或 [2, 144, 64]
    """
    # 1. 自动推断维度
    # B=2, L=Seq_Len, D=Channels (e.g., 112)
    B, L, D = logits_BlV.shape

    assert B == 2, "Batch size must be 2 (Source vs Target)"
    assert D % 2 == 0, f"Last dimension {D} must be even (Bits * 2 classes)"

    # 动态计算 Bit 数 (例如 112 // 2 = 56)
    num_bits = D // 2

    # 2. Reshape 分离出 Bits 和 Classes
    # [2, L, D] -> [2, L, Num_Bits, 2]
    # 这样我们保留了 L 维度，不需要后面再 view 回来，更安全
    logits_reshaped = logits_BlV.view(B, L, num_bits, 2)

    logits_src = logits_reshaped[0]  # [L, Num_Bits, 2]
    logits_tgt = logits_reshaped[1]  # [L, Num_Bits, 2]

    # 3. 计算概率分布
    p = F.softmax(logits_src, dim=-1)
    q = F.softmax(logits_tgt, dim=-1)
    m = 0.5 * (p + q)

    # 4. 计算 KL 散度
    # KL(P||M) = sum(P * (log P - log M))
    # F.kl_div(input=log_probs, target=probs) = target * (log(target) - input)
    log_m = torch.log(m + 1e-10)

    # 在 dim=-1 (Class 0/1) 上求和，得到每个 Bit 的散度
    kl_pm = F.kl_div(log_m, p, reduction="none").sum(dim=-1)  # [L, Num_Bits]
    kl_qm = F.kl_div(log_m, q, reduction="none").sum(dim=-1)  # [L, Num_Bits]

    # 5. 计算 JS Divergence (每个 Bit 的)
    jsd_bits = 0.5 * (kl_pm + kl_qm)
    jsd_bits = jsd_bits / math.log(2)  # 归一化到 [0, 1]

    # 6. 聚合到 Token Level (Mean over Bits)
    # 在 dim=1 (Num_Bits) 上求平均
    jsd_tokens = jsd_bits.mean(dim=-1)  # [L]

    # 7. 开根号得到距离
    js_distance = torch.sqrt(jsd_tokens)

    return js_distance.unsqueeze(0)  # [1, L]


def accumulate_js_maps(js_dist_list, target_size, gt_leak=0, norm=False):
    """
    辅助函数：将各层的 JS Distance Map 上采样并累加到目标分辨率。

    Args:
        js_dist_list: 包含每层 js_matrix 的列表
        target_size: tuple (H, W)，通常是 vae_scale_schedule[-1] 的大小
        gt_leak: 过滤阈值，只累加 >= gt_leak 的层

    Returns:
        accumulated_map: Tensor [H, W], 归一化后的累积热力图
    """
    if not js_dist_list:
        return None

    final_h, final_w = target_size
    accumulated_map = torch.zeros((final_h, final_w), dtype=torch.float32)
    valid_count = 0

    for item in js_dist_list:
        # 1. 过滤逻辑：跳过非整数 si (比如已经存在的 'accumulated') 或 小于 gt_leak 的层
        if not isinstance(item["si"], int) or item["si"] < gt_leak:
            continue

        # 2. 获取当前层矩阵 (CPU Tensor [h, w])
        current_map = item["matrix"]

        # 3. 上采样 (Nearest Neighbor 以保留 Token 边界感)
        # [h, w] -> [1, 1, h, w] -> [1, 1, H, W] -> [H, W]
        upsampled = F.interpolate(
            current_map.unsqueeze(0).unsqueeze(0),
            size=(final_h, final_w),
            mode="nearest",
        ).squeeze()

        # 4. 残差累加
        accumulated_map += upsampled
        valid_count += 1

    if valid_count == 0:
        return None

    if norm:
        max_val = accumulated_map.max()
        if max_val > 1e-6:
            accumulated_map /= max_val

    return accumulated_map


def sample_with_top_k_top_p_also_inplace_modifying_logits_(
    logits_BlV: torch.Tensor,
    top_k: int = 0,
    top_p: float = 0.0,
    rng=None,
    num_samples=1,
) -> torch.Tensor:  # return idx, shaped (B, l)
    B, l, V = logits_BlV.shape

    if top_p > 0:
        sorted_logits, sorted_idx = logits_BlV.sort(dim=-1, descending=False)
        sorted_idx_to_remove = sorted_logits.softmax(dim=-1).cumsum_(dim=-1) <= (
            1 - top_p
        )
        sorted_idx_to_remove[..., -1:] = False
        logits_BlV.masked_fill_(
            sorted_idx_to_remove.scatter(
                sorted_idx.ndim - 1, sorted_idx, sorted_idx_to_remove
            ),
            -torch.inf,
        )

    # sample (have to squeeze cuz multinomial can only be used on 2D tensor)
    replacement = num_samples >= 0
    num_samples = abs(num_samples)
    return torch.multinomial(
        logits_BlV.softmax(dim=-1).view(-1, V),
        num_samples=num_samples,
        replacement=replacement,
        generator=rng,
    ).view(B, l, num_samples)


def sampling_with_top_k_top_p_also_inplace_modifying_probs_(
    probs_BlV: torch.Tensor, top_k: int = 0, top_p: float = 0.0, rng=None, num_samples=1
) -> torch.Tensor:  # return idx, shaped (B, l)
    B, l, V = probs_BlV.shape
    if top_k > 0:
        top_k = min(top_k, V)
        idx_to_remove = probs_BlV < probs_BlV.topk(
            top_k, largest=True, sorted=False, dim=-1
        )[0].amin(dim=-1, keepdim=True)
        probs_BlV.masked_fill_(idx_to_remove, 0)
    if top_p > 0:
        sorted_probs, sorted_idx = probs_BlV.sort(dim=-1, descending=False)
        sorted_idx_to_remove = sorted_probs.softmax(dim=-1).cumsum_(dim=-1) <= (
            1 - top_p
        )
        sorted_idx_to_remove[..., -1:] = False
        probs_BlV.masked_fill_(
            sorted_idx_to_remove.scatter(
                sorted_idx.ndim - 1, sorted_idx, sorted_idx_to_remove
            ),
            0,
        )
    # sample (have to squeeze cuz multinomial can only be used on 2D tensor)
    probs_BlV = probs_BlV / probs_BlV.sum(-1, keepdims=True)
    replacement = num_samples >= 0
    num_samples = abs(num_samples)
    return torch.multinomial(
        probs_BlV.view(-1, V),
        num_samples=num_samples,
        replacement=replacement,
        generator=rng,
    ).view(B, l, num_samples)


def get_params_num(d, w, mlp):
    m = round(mlp * w / 256) * 256
    s = d * (w**2 * 8 + w * m * 2)  # sa+ca, mlp
    s += w**2 * 6  # saln
    s += 4096 * w  # pred
    s += 32 * w  # we

    Ct5 = 4096
    s += Ct5 * w * 4  # T5 attn pool
    s += Ct5 * w + w * w  # T5 mlp
    return f"{s / 1e9:.2f}B"


TIMM_KEYS = {
    "img_size",
    "pretrained",
    "pretrained_cfg",
    "pretrained_cfg_overlay",
    "global_pool",
}


@register_model
def infinity_2b(
    depth=32, embed_dim=2048, num_heads=2048 // 128, drop_path_rate=0.1, **kwargs
):
    return Infinity(
        depth=depth,
        embed_dim=embed_dim,
        num_heads=num_heads,
        mlp_ratio=4,
        drop_path_rate=drop_path_rate,
        **{k: v for k, v in kwargs.items() if k not in TIMM_KEYS},
    )


@register_model
def infinity_20b(
    depth=58, embed_dim=4608, num_heads=4608 // 128, drop_path_rate=0.25, **kwargs
):
    return Infinity(
        depth=depth,
        embed_dim=embed_dim,
        num_heads=num_heads,
        mlp_ratio=4,
        drop_path_rate=drop_path_rate,
        **{k: v for k, v in kwargs.items() if k not in TIMM_KEYS},
    )


# model configuration for scaling Infinity transformer
@register_model
def infinity_layer12(
    depth=12, embed_dim=768, num_heads=8, drop_path_rate=0.1, **kwargs
):
    return Infinity(
        depth=depth,
        embed_dim=embed_dim,
        num_heads=num_heads,
        mlp_ratio=4,
        drop_path_rate=drop_path_rate,
        **{k: v for k, v in kwargs.items() if k not in TIMM_KEYS},
    )


@register_model
def infinity_layer16(
    depth=16, embed_dim=1152, num_heads=12, drop_path_rate=0.1, **kwargs
):
    return Infinity(
        depth=depth,
        embed_dim=embed_dim,
        num_heads=num_heads,
        mlp_ratio=4,
        drop_path_rate=drop_path_rate,
        **{k: v for k, v in kwargs.items() if k not in TIMM_KEYS},
    )


@register_model
def infinity_layer24(
    depth=24, embed_dim=1536, num_heads=16, drop_path_rate=0.1, **kwargs
):
    return Infinity(
        depth=depth,
        embed_dim=embed_dim,
        num_heads=num_heads,
        mlp_ratio=4,
        drop_path_rate=drop_path_rate,
        **{k: v for k, v in kwargs.items() if k not in TIMM_KEYS},
    )


@register_model
def infinity_layer32(
    depth=32, embed_dim=2080, num_heads=20, drop_path_rate=0.1, **kwargs
):
    return Infinity(
        depth=depth,
        embed_dim=embed_dim,
        num_heads=num_heads,
        mlp_ratio=4,
        drop_path_rate=drop_path_rate,
        **{k: v for k, v in kwargs.items() if k not in TIMM_KEYS},
    )


@register_model
def infinity_layer40(
    depth=40, embed_dim=2688, num_heads=24, drop_path_rate=0.1, **kwargs
):
    return Infinity(
        depth=depth,
        embed_dim=embed_dim,
        num_heads=num_heads,
        mlp_ratio=4,
        drop_path_rate=drop_path_rate,
        **{k: v for k, v in kwargs.items() if k not in TIMM_KEYS},
    )


@register_model
def infinity_layer48(
    depth=48, embed_dim=3360, num_heads=28, drop_path_rate=0.1, **kwargs
):
    return Infinity(
        depth=depth,
        embed_dim=embed_dim,
        num_heads=num_heads,
        mlp_ratio=4,
        drop_path_rate=drop_path_rate,
        **{k: v for k, v in kwargs.items() if k not in TIMM_KEYS},
    )
