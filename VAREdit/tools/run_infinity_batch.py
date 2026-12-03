import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import os.path as osp
from typing import List
import math
import time
import hashlib
import yaml
import argparse
import shutil
import re

import sys

sys.path.append("./")

import cv2
import numpy as np
import torch

torch._dynamo.config.cache_size_limit = 64
import pandas as pd
from transformers import AutoTokenizer, T5EncoderModel, T5TokenizerFast
from PIL import Image, ImageEnhance
import torch.nn.functional as F
from torch.cuda.amp import autocast

# from infinity.models.infinity import Infinity
# from infinity.models.infinity_with_rec import Infinity_with_rec
from infinity.models.infinity_rec_trick import Infinity_with_rec
from infinity.models.basic import *
import PIL.Image as PImage
from torchvision.transforms.functional import to_tensor
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates


def extract_key_val(text):
    pattern = r"<(.+?):(.+?)>"
    matches = re.findall(pattern, text)
    key_val = {}
    for match in matches:
        key_val[match[0]] = match[1].lstrip()
    return key_val


# def encode_prompt(text_tokenizer, text_encoder, prompt, enable_positive_prompt=False):
#     if enable_positive_prompt:
#         print(f'before positive_prompt aug: {prompt}')
#         prompt = aug_with_positive_prompt(prompt)
#         print(f'after positive_prompt aug: {prompt}')
#     print(f'prompt={prompt}')
#     captions = [prompt]
#     tokens = text_tokenizer(text=captions, max_length=512, padding='max_length', truncation=True, return_tensors='pt')  # todo: put this into dataset
#     input_ids = tokens.input_ids.cuda(non_blocking=True)
#     mask = tokens.attention_mask.cuda(non_blocking=True)
#     text_features = text_encoder(input_ids=input_ids, attention_mask=mask)['last_hidden_state'].float()
#     lens: List[int] = mask.sum(dim=-1).tolist()
#     cu_seqlens_k = F.pad(mask.sum(dim=-1).to(dtype=torch.int32).cumsum_(0), (1, 0))
#     Ltext = max(lens)
#     kv_compact = []
#     for len_i, feat_i in zip(lens, text_features.unbind(0)):
#         kv_compact.append(feat_i[:len_i])
#     kv_compact = torch.cat(kv_compact, dim=0)
#     text_cond_tuple = (kv_compact, lens, cu_seqlens_k, Ltext)
#     return text_cond_tuple


def encode_prompt(text_tokenizer, text_encoder, prompt, enable_positive_prompt=False):
    if enable_positive_prompt:
        print(f"before positive_prompt aug: {prompt}")
        prompt = aug_with_positive_prompt(prompt)
        print(f"after positive_prompt aug: {prompt}")
    # print(f'prompt={prompt}')
    captions = [prompt]
    tokens = text_tokenizer(
        text=captions,
        max_length=512,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )  # todo: put this into dataset
    input_ids = tokens.input_ids.cuda(non_blocking=True)
    mask = tokens.attention_mask.cuda(non_blocking=True)
    text_features = text_encoder(input_ids=input_ids, attention_mask=mask)[
        "last_hidden_state"
    ].float()
    lens: List[int] = mask.sum(dim=-1).tolist()
    cu_seqlens_k = F.pad(mask.sum(dim=-1).to(dtype=torch.int32).cumsum_(0), (1, 0))
    Ltext = max(lens)
    kv_compact = []
    for len_i, feat_i in zip(lens, text_features.unbind(0)):
        kv_compact.append(feat_i[:len_i])
    kv_compact = torch.cat(kv_compact, dim=0)
    text_cond_tuple = (kv_compact, lens, cu_seqlens_k, Ltext)
    return text_cond_tuple


def aug_with_positive_prompt(prompt):
    for key in [
        "man",
        "woman",
        "men",
        "women",
        "boy",
        "girl",
        "child",
        "person",
        "human",
        "adult",
        "teenager",
        "employee",
        "employer",
        "worker",
        "mother",
        "father",
        "sister",
        "brother",
        "grandmother",
        "grandfather",
        "son",
        "daughter",
    ]:
        if key in prompt:
            prompt = (
                prompt
                + ". very smooth faces, good looking faces, face to the camera, perfect facial features"
            )
            break
    return prompt


def get_image_prefix(
    input_raw_features, vae, scale_schedule, apply_spatial_patchify=False
):
    with torch.amp.autocast("cuda", enabled=False):
        if apply_spatial_patchify:
            vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
        else:
            vae_scale_schedule = scale_schedule

        B = input_raw_features.shape[0]
        if input_raw_features.dim() == 4:
            codes_out = input_raw_features.unsqueeze(2)
        else:
            codes_out = input_raw_features

        residual = F.interpolate(
            codes_out, size=vae_scale_schedule[-1], mode=vae.quantizer.z_interplote_down
        ).contiguous()
        if apply_spatial_patchify:
            residual = torch.nn.functional.pixel_unshuffle(residual.squeeze(-3), 2)
        x_BLC_wo_prefix = residual.reshape(*residual.shape[:2], -1).permute(0, 2, 1)

    return x_BLC_wo_prefix


def gen_one_img_with_recon(
    infinity_test,
    vae,
    text_tokenizer,
    text_encoder,
    prompt,  # 编辑指令（原来的 prompt）
    src_img_3HW,  # 输入图片 (3,H,W)，单张
    cfg_list=[],
    tau_list=[],
    negative_prompt="",
    scale_schedule=None,
    top_k=900,
    top_p=0.97,
    cfg_sc=3,
    cfg_exp_k=0.0,
    cfg_insertion_layer=-5,
    vae_type=0,
    gumbel=0,
    softmax_merge_topk=-1,
    gt_leak=-1,
    gt_ls_Bl=None,
    g_seed=None,
    sampling_per_bits=1,
    enable_positive_prompt=0,
    apply_spatial_patchify=False,
    # 新增：重构分支的 prompt，可以自定义
    recon_prompt: str = "reconstruct the image without changes",
    base_threshold=None,
    neighbor_kernel=None,
    sub_threshold=None,
    gt_mask=None,
):
    """
    返回：
      edit_img, recon_img
    其中：
      edit_img.shape   = (H, W, 3)，编辑结果
      recon_img.shape  = (H, W, 3)，重构结果（理想情况应接近原图）
    """

    sstt = time.time()

    # ---------- 1) cfg_list / tau_list 规范化为 per-scale 列表 ----------
    if not isinstance(cfg_list, list):
        cfg_list = [cfg_list] * len(scale_schedule)
    if not isinstance(tau_list, list):
        tau_list = [tau_list] * len(scale_schedule)

    # ---------- 2) 文本编码：编辑分支 ----------
    edit_tuple = encode_prompt(
        text_tokenizer,
        text_encoder,
        prompt,
        enable_positive_prompt,
    )

    # ---------- 3) 文本编码：重构分支 ----------
    recon_tuple = encode_prompt(
        text_tokenizer,
        text_encoder,
        recon_prompt,
        enable_positive_prompt,
    )

    prompt_list = edit_tuple  # [edit_tuple, recon_tuple]
    neg_tuple_list = None

    src_img_3HW = src_img_3HW.unsqueeze(0).to(
        "cuda", non_blocking=True
    )  #  src_img_3HW:  torch.Size([1, 3, 512, 512])

    if apply_spatial_patchify:
        vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
    else:
        vae_scale_schedule = scale_schedule

    # enc_tokens_per_stage, enc_summed_codes = vae.tensor_to_multiscale_tokens(
    #     src_img_3HW,
    #     vae_scale_schedule=vae_scale_schedule,
    #     apply_spatial_patchify=True,
    # )

    with torch.no_grad():
        h, z_gt, all_indices, all_gt_bit_indices, *_ = vae.encode(
            src_img_3HW, scale_schedule=vae_scale_schedule
        )

    # input images with quantilized z (multi scale code sumed to summed code)
    # encode_img = vae.decode(enc_summed_codes.squeeze(-3))   # [B, 3, H, W], dtype 可能是 bf16
    encode_img = vae.decode(z_gt)  # [B, 3, H, W], dtype 可能是 bf16
    encode_img = (encode_img + 1) / 2
    input_img = encode_img.permute(0, 2, 3, 1).mul_(255).to(torch.uint8)[0]

    ## original features for editing pipeline
    src_img_features, _, _ = (
        vae.encode_for_raw_features(  # src_img_features:  torch.Size([1, 14, 64, 64])
            src_img_3HW,
            scale_schedule=scale_schedule,
        )
    )

    src_img_prefix = get_image_prefix(
        src_img_features,
        vae,
        scale_schedule,
        apply_spatial_patchify=True,
    )
    ### src_img_prefix:  torch.Size([1, 1024, 56])
    # print("z_gt: ", z_gt, ", src_img_features: ", src_img_features.shape, ", src_img_prefix: ", src_img_prefix.shape)
    #
    #
    # img_input = vae.decode(z_gt)
    # img_input = vae.decode(src_img_features)
    # img_input = (img_input + 1) / 2
    # img_input = img_input.permute(0, 2, 3, 1).mul_(255).to(torch.uint8).flip(dims=(3,))[0]
    #
    #
    # # 现在我们希望 B=2（编辑 + 重构），在图像 token 维度复制一份
    # src_img_prefix = src_img_prefix.repeat(2, 1, 1)  # (2, L, C)

    # print(f"z_gt: {z_gt.shape}, encode_image: {encode_img.shape}, src_img_3HW: {src_img_3HW.shape}")

    # # ---------- 7) 调用 infinity 的 AR 采样 ----------
    with torch.cuda.amp.autocast(
        enabled=True,
        dtype=torch.bfloat16,
        cache_enabled=True,
    ):
        pred_img, refined_img, pixeled_img, js_distance_list, refined_mask = (
            infinity_test.autoregressive_infer_cfg(
                vae=vae,
                scale_schedule=scale_schedule,
                src_img_prefix=src_img_prefix,
                label_B_or_BLT=prompt_list,
                g_seed=g_seed,
                B=1,  # with recon B = 2
                negative_label_B_or_BLT=neg_tuple_list,
                force_gt_Bhw=None,
                cfg_sc=cfg_sc,
                cfg_list=cfg_list,
                tau_list=tau_list,
                top_k=top_k,
                top_p=top_p,
                returns_vemb=1,
                ratio_Bl1=None,
                gumbel=gumbel,
                norm_cfg=False,
                cfg_exp_k=cfg_exp_k,
                cfg_insertion_layer=[cfg_insertion_layer]
                if not isinstance(cfg_insertion_layer, list)
                else cfg_insertion_layer,
                vae_type=vae_type,
                softmax_merge_topk=softmax_merge_topk,
                ret_img=True,
                trunk_scale=1000,
                gt_leak=gt_leak,
                gt_ls_Bl=gt_ls_Bl,
                inference_mode=True,
                sampling_per_bits=sampling_per_bits,
                all_gt_bit_indices=all_gt_bit_indices,
                z_gt=z_gt,
                encode_img=encode_img,
                src_img_3HW=src_img_3HW,
                base_threshold=base_threshold,
                neighbor_kernel=neighbor_kernel,
                sub_threshold=sub_threshold,
                gt_mask=gt_mask,
            )
        )

    return pred_img, refined_img, pixeled_img, js_distance_list, refined_mask, input_img


def save_slim_model(infinity_model_path, save_file=None, device="cpu", key="gpt_fsdp"):
    print("[Save slim model]")
    full_ckpt = torch.load(infinity_model_path, map_location=device)
    infinity_slim = full_ckpt["trainer"][key]
    # ema_state_dict = cpu_d['trainer'].get('gpt_ema_fsdp', state_dict)
    if not save_file:
        save_file = osp.splitext(infinity_model_path)[0] + "-slim.pth"
    print(f"Save to {save_file}")
    torch.save(infinity_slim, save_file)
    print("[Save slim model] done")
    return save_file


def load_tokenizer(t5_path=""):
    print(f"[Loading tokenizer and text encoder]")
    text_tokenizer: T5TokenizerFast = AutoTokenizer.from_pretrained(
        t5_path, revision=None, legacy=True
    )
    text_tokenizer.model_max_length = 512
    text_encoder: T5EncoderModel = T5EncoderModel.from_pretrained(
        t5_path, torch_dtype=torch.float16
    )
    text_encoder.to("cuda")
    text_encoder.eval()
    text_encoder.requires_grad_(False)
    return text_tokenizer, text_encoder


def load_infinity(
    rope2d_each_sa_layer,
    rope2d_normalized_by_hw,
    use_scale_schedule_embedding,
    pn,
    use_bit_label,
    add_lvl_embeding_only_first_block,
    model_path="",
    scale_schedule=None,
    vae=None,
    device="cuda",
    model_kwargs=None,
    text_channels=2048,
    apply_spatial_patchify=0,
    use_flex_attn=False,
    bf16=False,
    checkpoint_type="torch",
):
    print(f"[Loading Infinity]")
    text_maxlen = 512
    low_cpu_mem = os.environ.get("VAREDIT_LOW_CPU_MEM", "1") != "0"
    prev_default_dtype = torch.get_default_dtype()
    if bf16 and low_cpu_mem:
        print(
            "[Loading Infinity] low CPU memory mode: construct transformer parameters as bf16"
        )
        torch.set_default_dtype(torch.bfloat16)
    with (
        torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16, cache_enabled=True),
        torch.no_grad(),
    ):
        try:
            infinity_test = Infinity_with_rec(
                vae_local=vae,
                text_channels=text_channels,
                text_maxlen=text_maxlen,
                shared_aln=True,
                raw_scale_schedule=scale_schedule,
                checkpointing="full-block",
                customized_flash_attn=False,
                fused_norm=True,
                pad_to_multiplier=128,
                use_flex_attn=use_flex_attn,
                add_lvl_embeding_only_first_block=add_lvl_embeding_only_first_block,
                use_bit_label=use_bit_label,
                rope2d_each_sa_layer=rope2d_each_sa_layer,
                rope2d_normalized_by_hw=rope2d_normalized_by_hw,
                pn=pn,
                apply_spatial_patchify=apply_spatial_patchify,
                inference_mode=True,
                train_h_div_w_list=[1.0],
                **model_kwargs,
            ).to(device=device)
        finally:
            if torch.get_default_dtype() != prev_default_dtype:
                torch.set_default_dtype(prev_default_dtype)
        print(
            f"[you selected Infinity with {model_kwargs=}] model size: {sum(p.numel() for p in infinity_test.parameters()) / 1e9:.2f}B, bf16={bf16}"
        )

        infinity_test.eval()
        infinity_test.requires_grad_(False)

        infinity_test.cuda()
        torch.cuda.empty_cache()

        print(f"[Load Infinity weights]")
        if checkpoint_type == "torch":
            state_dict = torch.load(model_path, map_location=device)
            print(infinity_test.load_state_dict(state_dict))
            del state_dict
            torch.cuda.empty_cache()
        if bf16:
            if low_cpu_mem:
                for name in (
                    "text_norm",
                    "text_proj_for_sos",
                    "text_proj_for_ca",
                    "norm0_ve",
                    "word_embed",
                    "shared_ada_lin",
                    "lvl_embed",
                    "head_nm",
                    "head",
                ):
                    module = getattr(infinity_test, name, None)
                    if module is not None:
                        module.float()
                for name in ("cfg_uncond", "pos_start"):
                    tensor = getattr(infinity_test, name, None)
                    if tensor is not None and torch.is_tensor(tensor):
                        tensor.data = tensor.data.float()
            for block in infinity_test.unregistered_blocks:
                block.bfloat16()
        # elif checkpoint_type == 'torch_shard':
        #     from transformers.modeling_utils import load_sharded_checkpoint
        #     load_sharded_checkpoint(infinity_test, model_path, strict=False)
        infinity_test.rng = torch.Generator(device=device)
        return infinity_test


def transform(pil_img, tgt_h, tgt_w):
    width, height = pil_img.size
    if width / height <= tgt_w / tgt_h:
        resized_width = tgt_w
        resized_height = int(tgt_w / (width / height))
    else:
        resized_height = tgt_h
        resized_width = int((width / height) * tgt_h)
    pil_img = pil_img.resize((resized_width, resized_height), resample=PImage.LANCZOS)
    # crop the center out
    arr = np.array(pil_img)
    crop_y = (arr.shape[0] - tgt_h) // 2
    crop_x = (arr.shape[1] - tgt_w) // 2
    im = to_tensor(arr[crop_y : crop_y + tgt_h, crop_x : crop_x + tgt_w])
    return im.add(im).add_(-1)


def load_visual_tokenizer(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # load vae
    if args.vae_type in [14, 16, 18, 20, 24, 32, 64]:
        from infinity.models.bsq_vae.vae import vae_model

        schedule_mode = "dynamic"
        codebook_dim = args.vae_type
        codebook_size = 2**codebook_dim
        if args.apply_spatial_patchify:
            patch_size = 8
            encoder_ch_mult = [1, 2, 4, 4]
            decoder_ch_mult = [1, 2, 4, 4]
        else:
            patch_size = 16
            encoder_ch_mult = [1, 2, 4, 4, 4]
            decoder_ch_mult = [1, 2, 4, 4, 4]
        vae = vae_model(
            args.vae_path,
            schedule_mode,
            codebook_dim,
            codebook_size,
            patch_size=patch_size,
            encoder_ch_mult=encoder_ch_mult,
            decoder_ch_mult=decoder_ch_mult,
            test_mode=True,
        ).to(device)
    else:
        raise ValueError(f"vae_type={args.vae_type} not supported")
    return vae


def load_transformer(vae, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = args.model_path
    if args.checkpoint_type == "torch":
        # copy large model to local; save slim to local; and copy slim to nas; load local slim model
        if osp.exists(args.cache_dir):
            local_model_path = osp.join(
                args.cache_dir, "tmp", model_path.replace("/", "_")
            )
        else:
            local_model_path = model_path
        if args.enable_model_cache:
            slim_model_path = model_path.replace("ar-", "slim-")
            local_slim_model_path = local_model_path.replace("ar-", "slim-")
            os.makedirs(osp.dirname(local_slim_model_path), exist_ok=True)
            print(f"model_path: {model_path}, slim_model_path: {slim_model_path}")
            print(
                f"local_model_path: {local_model_path}, local_slim_model_path: {local_slim_model_path}"
            )
            if not osp.exists(local_slim_model_path):
                if osp.exists(slim_model_path):
                    print(f"copy {slim_model_path} to {local_slim_model_path}")
                    shutil.copyfile(slim_model_path, local_slim_model_path)
                else:
                    if not osp.exists(local_model_path):
                        print(f"copy {model_path} to {local_model_path}")
                        shutil.copyfile(model_path, local_model_path)
                    save_slim_model(
                        local_model_path, save_file=local_slim_model_path, device=device
                    )
                    print(f"copy {local_slim_model_path} to {slim_model_path}")
                    if not osp.exists(slim_model_path):
                        shutil.copyfile(local_slim_model_path, slim_model_path)
                        os.remove(local_model_path)
                        os.remove(model_path)
            slim_model_path = local_slim_model_path
        else:
            slim_model_path = model_path
        print(f"load checkpoint from {slim_model_path}")
    elif args.checkpoint_type == "torch_shard":
        slim_model_path = model_path

    if args.model_type == "infinity_2b":
        kwargs_model = dict(
            depth=32,
            embed_dim=2048,
            num_heads=2048 // 128,
            drop_path_rate=0.1,
            mlp_ratio=4,
            block_chunks=8,
        )  # 2b model
    elif args.model_type == "infinity_8b":
        kwargs_model = dict(
            depth=40,
            embed_dim=3584,
            num_heads=28,
            drop_path_rate=0.1,
            mlp_ratio=4,
            block_chunks=8,
        )
    elif args.model_type == "infinity_layer12":
        kwargs_model = dict(
            depth=12,
            embed_dim=768,
            num_heads=8,
            drop_path_rate=0.1,
            mlp_ratio=4,
            block_chunks=4,
        )
    elif args.model_type == "infinity_layer16":
        kwargs_model = dict(
            depth=16,
            embed_dim=1152,
            num_heads=12,
            drop_path_rate=0.1,
            mlp_ratio=4,
            block_chunks=4,
        )
    elif args.model_type == "infinity_layer24":
        kwargs_model = dict(
            depth=24,
            embed_dim=1536,
            num_heads=16,
            drop_path_rate=0.1,
            mlp_ratio=4,
            block_chunks=4,
        )
    elif args.model_type == "infinity_layer32":
        kwargs_model = dict(
            depth=32,
            embed_dim=2080,
            num_heads=20,
            drop_path_rate=0.1,
            mlp_ratio=4,
            block_chunks=4,
        )
    elif args.model_type == "infinity_layer40":
        kwargs_model = dict(
            depth=40,
            embed_dim=2688,
            num_heads=24,
            drop_path_rate=0.1,
            mlp_ratio=4,
            block_chunks=4,
        )
    elif args.model_type == "infinity_layer48":
        kwargs_model = dict(
            depth=48,
            embed_dim=3360,
            num_heads=28,
            drop_path_rate=0.1,
            mlp_ratio=4,
            block_chunks=4,
        )
    infinity = load_infinity(
        rope2d_each_sa_layer=args.rope2d_each_sa_layer,
        rope2d_normalized_by_hw=args.rope2d_normalized_by_hw,
        use_scale_schedule_embedding=args.use_scale_schedule_embedding,
        pn=args.pn,
        use_bit_label=args.use_bit_label,
        add_lvl_embeding_only_first_block=args.add_lvl_embeding_only_first_block,
        model_path=slim_model_path,
        scale_schedule=None,
        vae=vae,
        device=device,
        model_kwargs=kwargs_model,
        text_channels=args.text_channels,
        apply_spatial_patchify=args.apply_spatial_patchify,
        use_flex_attn=args.use_flex_attn,
        bf16=args.bf16,
        checkpoint_type=args.checkpoint_type,
    )
    return infinity
