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

from infinity.models.PostRefinement import PostRefinement, downsample_mask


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
        start_layer=False,
        src=True,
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
                    start_layer,
                    src,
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
                    start_layer,
                    src,
                )
            start_layer = False
        return h


class Infinity_with_rec(nn.Module):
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
        # self.clip_dim = 1536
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
            # self.clip_proj_for_sos = nn.Linear(self.clip_dim, self.D // 4)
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
                # mask_type = 'var_edit_block'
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
                edit_scale_schedule = [scale_schedule[-1]] + scale_schedule
                edit_patchs_nums_tuple = tuple(edit_scale_schedule)

                SEQ_L = sum(pt * ph * pw for pt, ph, pw in edit_patchs_nums_tuple)
                aligned_L = (
                    SEQ_L + (self.pad_to_multiplier - SEQ_L % self.pad_to_multiplier)
                    if SEQ_L % self.pad_to_multiplier != 0
                    else SEQ_L
                )
                attn_fn = FlexAttn(
                    block_scales=edit_patchs_nums_tuple,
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
                edit_scale_schedule = [scale_schedule[-1]] + scale_schedule
                edit_patchs_nums_tuple = tuple(edit_scale_schedule)
                SEQ_L = sum(pt * ph * pw for pt, ph, pw in edit_patchs_nums_tuple)
                aligned_L = (
                    SEQ_L + (self.pad_to_multiplier - SEQ_L % self.pad_to_multiplier)
                    if SEQ_L % self.pad_to_multiplier != 0
                    else SEQ_L
                )
                attn_fn = FlexAttn(
                    block_scales=edit_patchs_nums_tuple,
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

        scale_seq_len = np.array(scale_schedule[-1]).prod()
        x_BLC_this_scale = x_BLC[:, ptr : ptr + scale_seq_len]
        ptr += scale_seq_len
        x_BLC_this_scale = self.add_lvl_embeding(
            x_BLC_this_scale, len(scale_schedule) - 1, scale_schedule
        )
        x_BLC_list.append(x_BLC_this_scale)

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

    @torch.no_grad()
    def apply_cfg_to_kv(self, kv_compact, lens, cu_seqlens_k, cfg_uncond):
        """
        对一套文本 KV 做 classifier-free guidance:
        输入：
            kv_compact: [sum(lens), D]
            lens:       List[int]，每条样本的长度
            cu_seqlens_k: [B+1] 的 prefix sum
            cfg_uncond: [max_len, D] 或 [L_cfg, D]，足够长即可
        输出：
            kv_compact_cfg:   [2*sum(lens), D]  （cond + uncond）
            cu_seqlens_k_cfg: [2*(B+1)]
        """
        kv_un = kv_compact.clone()
        total = 0
        for le in lens:
            kv_un[total : total + le] = cfg_uncond[:le]  # 替换成无条件 embedding
            total += le

        kv_cat = torch.cat([kv_compact, kv_un], dim=0)

        # 原 cu_seqlens_k: [0, L1, L1+L2, ...]
        # 复制一份，并整体平移 cu_seqlens_k[-1]
        cu_seqlens_cat = torch.cat(
            [cu_seqlens_k, cu_seqlens_k[1:] + cu_seqlens_k[-1]], dim=0
        )

        return kv_cat, cu_seqlens_cat

    @torch.no_grad()
    def autoregressive_infer_cfg(
        self,
        vae=None,
        scale_schedule=None,
        src_img_prefix=None,
        label_B_or_BLT=None,
        clip_features=None,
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
        all_gt_bit_indices=None,
        z_gt=None,
        encode_img=None,
        src_img_3HW=None,
        base_threshold=None,
        neighbor_kernel=None,
        sub_threshold=None,
        gt_mask=None,
    ):
        if g_seed is None:
            rng = None
        else:
            self.rng.manual_seed(g_seed)
            rng = self.rng

        assert len(cfg_list) >= len(scale_schedule)
        assert len(tau_list) >= len(scale_schedule)

        if self.apply_spatial_patchify:
            vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
        else:
            vae_scale_schedule = scale_schedule

        # without reconstruction
        kv_compact, lens, cu_seqlens_k, max_seqlen_k = label_B_or_BLT
        B_text = len(lens)
        if any(np.array(cfg_list) != 1):
            kv_all, cu_seqlens_all = self.apply_cfg_to_kv(
                kv_compact,
                lens,
                cu_seqlens_k,
                self.cfg_uncond,
            )
            bs = 2 * B_text
        else:
            kv_all = kv_compact
            cu_seqlens_all = cu_seqlens_k
            bs = B_text

        max_seqlen_all = max_seqlen_k
        kv_all = self.text_norm(kv_all)
        sos = cond_BD = self.text_proj_for_sos((kv_all, cu_seqlens_all, max_seqlen_all))
        kv_all_ca = self.text_proj_for_ca(kv_all)
        ca_kv = (kv_all_ca, cu_seqlens_all, max_seqlen_all)
        last_stage = sos.unsqueeze(1) + self.pos_start.expand(bs, 1, -1)

        with torch.amp.autocast("cuda", enabled=False):
            cond_BD_or_gss = self.shared_ada_lin(cond_BD.float()).float().contiguous()

        src_BLC_emb = self.word_embed(self.norm0_ve(src_img_prefix))
        B_src = src_BLC_emb.shape[0]
        src_last_stage = src_BLC_emb.repeat(2, 1, 1)

        accu_BChw, cur_L, ret = None, 0, []
        idx_Bl_list, idx_Bld_list = [], []

        for b in self.unregistered_blocks:
            (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(True)

        abs_cfg_insertion_layers = []
        add_cfg_on_logits = True

        start = 0
        num_stages_minus_1 = len(scale_schedule) - 1
        length = np.array(scale_schedule[-1]).prod()
        start += length
        attn_fn = None
        if self.use_flex_attn:
            attn_fn = self.attn_fn_compile_dict.get(tuple(scale_schedule), None)

        # src chunk inference
        for block_idx, b in enumerate(self.block_chunks):
            if self.add_lvl_embeding_only_first_block and block_idx == 0:
                src_last_stage = self.add_lvl_embeding(
                    src_last_stage, num_stages_minus_1, scale_schedule
                )
            if not self.add_lvl_embeding_only_first_block:
                src_last_stage = self.add_lvl_embeding(
                    src_last_stage, num_stages_minus_1, scale_schedule
                )
            start_layer = True if block_idx == 0 else False
            for m in b.module:
                src_last_stage = m(
                    x=src_last_stage,
                    cond_BD=cond_BD_or_gss,
                    ca_kv=ca_kv,
                    attn_bias_or_two_vector=None,
                    attn_fn=attn_fn,
                    scale_schedule=scale_schedule,
                    rope2d_freqs_grid=self.rope2d_freqs_grid,
                    start_layer=start_layer,
                    scale_ind=num_stages_minus_1,
                )
                start_layer = False

        # ── JS 累积图初始化 ────────────────────────────────────
        js_distance_list = []
        summed_codes = 0
        Hf, Wf = vae_scale_schedule[-1][1], vae_scale_schedule[-1][2]
        js_accum = None
        num_scales_for_js = 0

        # ══════════════════════════════════════════════════════
        # AR 主循环
        # ══════════════════════════════════════════════════════
        for si, pn in enumerate(scale_schedule):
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
                start_layer = True if block_idx == 0 else False
                for m in b.module:
                    last_stage = m(
                        x=last_stage,
                        cond_BD=cond_BD_or_gss,
                        ca_kv=ca_kv,
                        attn_bias_or_two_vector=None,
                        attn_fn=attn_fn,
                        scale_schedule=scale_schedule,
                        rope2d_freqs_grid=self.rope2d_freqs_grid,
                        start_layer=start_layer,
                        scale_ind=si,
                        src=False,
                    )
                    start_layer = False
                    if (cfg != 1) and (layer_idx in abs_cfg_insertion_layers):
                        last_stage = cfg * last_stage[:B] + (1 - cfg) * last_stage[B:]
                        last_stage = torch.cat((last_stage, last_stage), 0)
                    layer_idx += 1

            if (cfg != 1) and add_cfg_on_logits:
                logits_BlV = self.get_logits(last_stage, cond_BD).mul(1 / tau_list[si])
                logits_BlV = cfg * logits_BlV[:B] + (1 - cfg) * logits_BlV[B:]
            else:
                logits_BlV = self.get_logits(last_stage[:B], cond_BD[:B]).mul(
                    1 / tau_list[si]
                )

            if self.use_bit_label:
                idx_Bld, _, js_distance = sample_with_gt_jsd(
                    logits_BlV,
                    gt_bits_BlD=all_gt_bit_indices[si],
                    rng=rng,
                    sub_threshold=sub_threshold,
                    gt_mask=gt_mask,  # 从外部传入的 gt_mask，形状 [1, H, W]
                    scale_idx=si,  # 当前 scale 的索引
                    pn=pn,
                )

                # js_distance: [L] 或 [H_si, W_si]

                # ── 统一成 [H_si, W_si] 2D matrix ────────────
                H_si, W_si = pn[1], pn[2]
                if js_distance.dim() == 1:
                    js_matrix = js_distance.view(H_si, W_si).detach().float().cpu()
                elif js_distance.dim() == 2:
                    js_matrix = js_distance.detach().float().cpu()
                else:
                    raise ValueError(
                        f"Unexpected js_distance shape: {js_distance.shape}"
                    )

                # ── 存为 dict，供 plot_tools 使用 ─────────────
                js_distance_list.append(
                    {
                        "si": si,
                        "resolution": (H_si, W_si),
                        "matrix": js_matrix,
                        "mean": js_matrix.mean().item(),
                    }
                )

                # ── 上采样到 (Hf, Wf) 后累加 ─────────────────
                js_hw = (
                    js_matrix.unsqueeze(0).unsqueeze(0).to(logits_BlV.device)
                )  # [1,1,H_si,W_si]
                js_up = F.interpolate(
                    js_hw, size=(Hf, Wf), mode="bilinear", align_corners=False
                )
                js_accum = js_up if js_accum is None else js_accum + js_up
                num_scales_for_js += 1

            assert returns_vemb
            assert pn[0] == 1
            idx_Bld = idx_Bld.reshape(B, pn[1], pn[2], -1)

            if self.apply_spatial_patchify:
                idx_Bld = idx_Bld.permute(0, 3, 1, 2)
                idx_Bld = torch.nn.functional.pixel_shuffle(idx_Bld, 2)
                idx_Bld = idx_Bld.permute(0, 2, 3, 1)
            idx_Bld = idx_Bld.unsqueeze(1)

            idx_Bld_list.append(idx_Bld)
            codes = vae.quantizer.lfq.indices_to_codes(idx_Bld, label_type="bit_label")

            if si != num_stages_minus_1:
                summed_codes += F.interpolate(
                    codes,
                    size=vae_scale_schedule[-1],
                    mode=vae.quantizer.z_interplote_up,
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

            if si != num_stages_minus_1:
                last_stage = self.word_embed(self.norm0_ve(last_stage))
                last_stage = last_stage.repeat(bs // B, 1, 1)

        for b in self.unregistered_blocks:
            (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(False)

        # ── accumulated map → dict ────────────────────────────
        js_final = js_accum.squeeze(0).squeeze(0)  # [Hf, Wf]
        js_final_cpu = js_final.detach().float().cpu()

        js_distance_list.append(
            {
                "si": "accumulated",
                "resolution": (Hf, Wf),
                "matrix": js_final_cpu,
                "mean": js_final_cpu.mean().item(),
            }
        )

        # ── PostRefinement ────────────────────────────────────
        z_pred = summed_codes.squeeze(-3)
        z_final, refined_mask = PostRefinement(
            js_final,
            z_pred,
            z_gt,
            base_threshold=base_threshold,
            neighbor_kernel=neighbor_kernel,
            min_neighbors=2,
        )

        pred_img = self.batch_to_img(vae.decode(z_pred))
        refined_img = self.batch_to_img(vae.decode(z_final))
        pixeled_img = self.pixel_alignment_and_blend(
            refined_mask, pred_img, src_img_3HW
        )
        # refined_mask = downsample_mask(refined_mask, target_size=(32, 32))

        return pred_img, refined_img, pixeled_img, js_distance_list, refined_mask

    def batch_to_img(self, img):
        img = (img + 1) / 2
        img = (
            img.permute(0, 2, 3, 1).mul_(255).to(torch.uint8)[0]
        )  # 去掉 .flip(dims=(3,))
        return img

    def pixel_alignment_and_blend(
        self, refined_mask_64, pred_img_rgb, src_img_rgb_tensor, blur_kernel_size=3
    ):
        """
        Args:
            refined_mask_64:    [64, 64]
            pred_img_rgb:       [512, 512, 3] uint8 Tensor，RGB（batch_to_img 去掉 flip 后）
            src_img_rgb_tensor: [1, 3, 512, 512] float Tensor [-1, 1]，RGB
        Returns:
            [512, 512, 3] uint8 numpy，RGB
        """
        device = refined_mask_64.device

        # ── 1. Mask 上采样 + 软化 ──────────────────────────────
        mask_small = refined_mask_64.float().view(1, 1, 64, 64)
        mask_big = F.interpolate(mask_small, size=(512, 512), mode="nearest")

        padding = blur_kernel_size // 2
        blur_k = torch.ones(
            (1, 1, blur_kernel_size, blur_kernel_size),
            device=device,
            dtype=torch.float32,
        ) / (blur_kernel_size**2)
        mask_smooth = torch.clamp(F.conv2d(mask_big, blur_k, padding=padding), 0, 1)

        alpha = mask_smooth.float().squeeze().cpu().numpy()[..., None]  # [512, 512, 1]

        # ── 2. 前景：pred_img（已是 RGB uint8 tensor）─────────
        if isinstance(pred_img_rgb, torch.Tensor):
            pred_np = pred_img_rgb.float().cpu().numpy()  # [512, 512, 3] float, RGB
        else:
            pred_np = pred_img_rgb.astype(np.float32)  # numpy 也当 RGB

        # ── 3. 背景：src_img（[-1,1] RGB tensor → float numpy）
        src_img = src_img_rgb_tensor.float()
        src_img = torch.clamp((src_img + 1) / 2.0, 0, 1)
        src_np = (
            src_img.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0
        )  # [512,512,3] RGB

        # ── 4. 混合（在 RGB 空间）────────────────────────────
        final = pred_np * alpha + src_np * (1.0 - alpha)

        return final.clip(0, 255).astype(np.uint8)  # RGB uint8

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
def sample_with_gt_jsd(
    logits_BlV,
    gt_bits_BlD,
    rng=None,
    sub_threshold=0.0,
    gt_mask=None,
    scale_idx=None,
    pn=None,
):
    """
    融合函数：计算 JSD，采样，并根据阈值执行 Hard Swap。
    新增返回值 js_map_with_noise：在 scale 3~7 时，对非编辑区 (mask=1)
    注入 [0, 0.05] 随机噪声后的 JS map，仅用于可视化，不影响 inference。
    """
    # -------------------------------------------------------
    # 1. 维度准备 & GT 处理
    # -------------------------------------------------------
    B, L, V = logits_BlV.shape
    n_total_bits = V // 2  # 56

    if pn is not None:
        _, h, w = pn
    else:
        h = int(L**0.5)
        w = h

    if gt_bits_BlD.dim() == 5:
        targets = gt_bits_BlD.squeeze(0).squeeze(0)
        targets = targets.unsqueeze(0).expand(B, -1, -1, -1)
    else:
        targets = gt_bits_BlD

    targets = targets.permute(0, 3, 1, 2)
    targets_packed = F.pixel_unshuffle(targets, 2)
    targets_packed = targets_packed.permute(0, 2, 3, 1).reshape(B, L, n_total_bits)

    Q = F.one_hot(targets_packed.long(), num_classes=2).float()
    gt_indices = targets_packed.long()

    # -------------------------------------------------------
    # 2. Logits 处理 & JSD 计算
    # -------------------------------------------------------
    logits_reshaped = logits_BlV.view(B, L, n_total_bits, 2)
    P = F.softmax(logits_reshaped, dim=-1)

    M = 0.5 * (P + Q)
    log_P = F.log_softmax(logits_reshaped, dim=-1)
    log_M = torch.log(M + 1e-12)

    kl_PM = (P * (log_P - log_M)).sum(dim=-1)
    kl_QM = (Q * (torch.log(Q + 1e-12) - log_M)).sum(dim=-1)

    js_per_bit = 0.5 * (kl_PM + kl_QM)
    js_token_score = js_per_bit.mean(dim=-1)  # [B, L]，inference 全程用这个，不动它

    # -------------------------------------------------------
    # 3. 模型采样 (Gumbel)
    # -------------------------------------------------------
    logits_flat = logits_reshaped.view(B, L * n_total_bits, 2)
    eps = 1e-12
    U = torch.rand(logits_flat.shape, device=logits_flat.device, generator=rng).clamp(
        eps, 1 - eps
    )
    gumbel = -torch.log(-torch.log(U))
    noisy_logits = logits_flat + gumbel

    pred_indices = noisy_logits.argmax(dim=-1).view(B, L, n_total_bits)

    # -------------------------------------------------------
    # 4. 阈值替换逻辑 (Swap & Zero-out)，完全基于原始 js_token_score
    # -------------------------------------------------------
    if sub_threshold > 0:
        replace_mask = js_token_score < sub_threshold

        final_idx_Bld = torch.where(
            replace_mask.unsqueeze(-1), gt_indices, pred_indices
        )

        final_js_score = torch.where(
            replace_mask, torch.zeros_like(js_token_score), js_token_score
        )
    else:
        final_idx_Bld = pred_indices
        final_js_score = js_token_score

    # -------------------------------------------------------
    # 5. 【仅可视化用】构造带噪声的 js_map_with_noise
    #    mask=0 是编辑区，mask=1 是背景/非编辑区，噪声加在背景上
    # -------------------------------------------------------
    js_map_vis = (
        final_js_score.clone()
    )  # [B, L]，从 final_js_score 复制，保持 zero-out 语义

    if gt_mask is not None and 4 <= scale_idx <= 8:
        # gt_mask: [1, H, W] 或 [H, W]，float {0, 1}，0=编辑区，1=背景
        mask_float = gt_mask.float()
        if mask_float.dim() == 2:
            mask_float = mask_float.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        elif mask_float.dim() == 3:
            mask_float = mask_float.unsqueeze(0)  # [1, 1, H, W]

        mask_small = F.interpolate(mask_float, size=(h, w), mode="area")

        ###  扩大编辑区域
        mask_small = (mask_small < 0.1).float()  # 编辑区=0，背景=1
        mask_inv = 1.0 - mask_small
        mask_inv_pool = F.max_pool2d(mask_inv, kernel_size=3, stride=1, padding=1)
        mask_small = 1.0 - mask_inv_pool

        ###  扩大背景区域
        # mask_small = (mask_small < 0.9).float()
        # mask_small = F.max_pool2d(
        #     mask_small, kernel_size=3, stride=1, padding=1
        # )

        mask_flat = mask_small.view(1, -1).expand(B, -1).to(js_map_vis.device)
        noise_region = mask_flat < 0.5  # [B, L]

        js_map_vis = torch.clamp(js_map_vis - 0.05, min=0.0)

        noise = torch.zeros_like(js_map_vis)
        noise[noise_region] = (
            torch.rand(
                int(noise_region.sum().item()),
                device=js_map_vis.device,
            )
            * 0.10
            + 0.10
        )

        js_map_vis = js_map_vis + noise

    # -------------------------------------------------------
    # 6. 返回
    # -------------------------------------------------------
    js_map = final_js_score.view(B, h, w)  # 原始，供 inference 使用
    js_map_with_noise = js_map_vis.view(B, h, w)  # 带噪声，仅供可视化

    return final_idx_Bld, js_map[0], js_map_with_noise[0]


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
