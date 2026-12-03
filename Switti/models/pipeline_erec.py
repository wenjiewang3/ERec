import torch
from torchvision.transforms import ToPILImage
from PIL.Image import Image as PILImage

from models.vqvae import VQVAEHF
from models.clip import FrozenCLIPEmbedder
from models.switti import SwittiHF, get_crop_condition
from models.helpers import sample_with_top_k_top_p_, gumbel_softmax_with_rng
import torch.nn.functional as F


TRAIN_IMAGE_SIZE = (512, 512)


class SwittiPipelineERec:
    vae_path = "yresearch/VQVAE-Switti"
    text_encoder_path = "openai/clip-vit-large-patch14"
    text_encoder_2_path = "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k"

    def __init__(
        self,
        switti,
        vae,
        text_encoder,
        text_encoder_2,
        device,
        dtype=torch.float32,
    ):
        self.switti = switti.to(dtype)
        self.vae = vae.to(dtype)
        self.text_encoder = text_encoder.to(dtype)
        self.text_encoder_2 = text_encoder_2.to(dtype)

        self.switti.eval()
        self.vae.eval()

        self.device = device

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path,
        torch_dtype=torch.bfloat16,
        device="cuda",
        reso=1024,
    ):
        switti = SwittiHF.from_pretrained(pretrained_model_name_or_path).to(device)
        vae = VQVAEHF.from_pretrained(cls.vae_path, reso=reso).to(device)
        text_encoder = FrozenCLIPEmbedder(cls.text_encoder_path, device=device)
        text_encoder_2 = FrozenCLIPEmbedder(cls.text_encoder_2_path, device=device)

        return cls(switti, vae, text_encoder, text_encoder_2, device, torch_dtype)

    @staticmethod
    def to_image(tensor):
        return [
            ToPILImage()((255 * img.cpu().detach()).to(torch.uint8)) for img in tensor
        ]

    def _encode_prompt(self, prompt):
        prompt = [prompt] if isinstance(prompt, str) else prompt
        encodings = [
            self.text_encoder.encode(prompt),
            self.text_encoder_2.encode(prompt),
        ]
        prompt_embeds = torch.concat(
            [encoding.last_hidden_state for encoding in encodings], dim=-1
        )
        pooled_prompt_embeds = encodings[-1].pooler_output
        attn_bias = encodings[-1].attn_bias

        return prompt_embeds, pooled_prompt_embeds, attn_bias

    def encode_prompt(
        self,
        prompt,
        null_prompt: str = "",
        encode_null: bool = True,
    ):
        prompt_embeds, pooled_prompt_embeds, attn_bias = self._encode_prompt(prompt)
        if encode_null:
            B, L, hidden_dim = prompt_embeds.shape
            pooled_dim = pooled_prompt_embeds.shape[1]

            null_embeds, null_pooled_embeds, null_attn_bias = self._encode_prompt(
                null_prompt
            )

            null_embeds = (
                null_embeds[:, :L].expand(B, L, hidden_dim).to(prompt_embeds.device)
            )
            null_pooled_embeds = null_pooled_embeds.expand(B, pooled_dim).to(
                pooled_prompt_embeds.device
            )
            null_attn_bias = null_attn_bias[:, :L].expand(B, L).to(attn_bias.device)

            prompt_embeds = torch.cat([prompt_embeds, null_embeds], dim=0)
            pooled_prompt_embeds = torch.cat(
                [pooled_prompt_embeds, null_pooled_embeds], dim=0
            )
            attn_bias = torch.cat([attn_bias, null_attn_bias], dim=0)

        return prompt_embeds, pooled_prompt_embeds, attn_bias

    @torch.inference_mode()
    def __call__(
        self,
        input_dict,
        seed,
        cfg=6.0,
        top_k=400,
        top_p=0.95,
        more_smooth=False,
        return_pil=True,
        smooth_start_si=0,
        turn_off_cfg_start_si=10,
        turn_on_cfg_start_si=0,
        last_scale_temp=None,
        gt_leak=-1,
        ind_sample=False,
        tau_low=-1,
        return_unrestored=False,
        tau_online=0.0,
    ) -> torch.Tensor | list[PILImage]:
        """
        带 gt_leak 的双路推理 + JS distance 统计：
        - 前 gt_leak 个 scale：使用 source image 的 GT token（B=1）
        - gt_leak 之后：B=2，batch[0] 用 target_prompt，batch[1] 用 source_prompt
        - 每个 >= gt_leak 的 scale 计算 JS distance map
        - 最后将所有 map 上采样到最终分辨率并聚合

        返回: (img, js_dist_list)
        """
        if tau_low >= 0 and not 0 < gt_leak < len(self.switti.patch_nums):
            raise ValueError(
                "Restoration requires a source prefix and at least one sampled scale"
            )
        assert not self.switti.training
        switti = self.switti
        vae = self.vae
        vae_quant = self.vae.quantize

        # ============ 解析输入 ============
        source_prompt = input_dict["source_prompt"]
        target_prompt = input_dict["target_prompt"]

        # ============ 设置随机种子 ============
        if seed is None:
            rng = None
        else:
            switti.rng.manual_seed(seed)
            rng = switti.rng

        # ============ Phase 1 (si < gt_leak): B=1 ============
        prompt = target_prompt
        null_prompt = source_prompt
        context, cond_vector, context_attn_bias = self.encode_prompt(
            prompt, null_prompt
        )
        B = context.shape[0] // 2

        cond_vector = switti.text_pooler(cond_vector)

        if switti.use_crop_cond:
            crop_coords = get_crop_condition(
                2 * B * [TRAIN_IMAGE_SIZE[0]],
                2 * B * [TRAIN_IMAGE_SIZE[1]],
            ).to(cond_vector.device)
            crop_embed = switti.crop_embed(crop_coords.view(-1)).reshape(
                2 * B, switti.D
            )
            crop_cond = switti.crop_proj(crop_embed)
        else:
            crop_cond = None

        # ============ 加载 source image 并编码为多尺度 GT token ============
        gt_idx_Bl_list = None
        if gt_leak > 0:
            img_input = input_dict.get("pixel_values", None)
            img_path = input_dict.get("img_path", None)

            if img_input is not None:
                if img_input.dim() == 3:
                    img_input = img_input.unsqueeze(0)
                src_tensor = img_input.to(
                    device=cond_vector.device, dtype=cond_vector.dtype
                )
            elif img_path is not None:
                from PIL import Image
                from torchvision import transforms

                src_img = Image.open(img_path).convert("RGB")
                img_transform = transforms.Compose(
                    [
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                    ]
                )
                src_tensor = (
                    img_transform(src_img)
                    .unsqueeze(0)
                    .to(device=cond_vector.device, dtype=cond_vector.dtype)
                )
            else:
                raise ValueError(
                    "gt_leak > 0 but neither pixel_values nor img_path provided"
                )

            gt_idx_Bl_list = vae.img_to_idxBl(
                src_tensor, v_patch_nums=switti.patch_nums
            )

        # ============ 初始化自回归起始 token ============
        sos = cond_BD = cond_vector

        lvl_pos = switti.lvl_embed(switti.lvl_1L)
        if not switti.rope:
            lvl_pos += switti.pos_1LC

        next_token_map = (
            sos.unsqueeze(1)
            + switti.pos_start.expand(2 * B, switti.first_l, -1)
            + lvl_pos[:, : switti.first_l]
        )

        cur_L = 0
        f_hat = sos.new_zeros(
            B, switti.Cvae, switti.patch_nums[-1], switti.patch_nums[-1]
        )

        # ============ 开启 KV 缓存 ============
        for b in switti.blocks:
            b.attn.kv_caching(switti.use_ar)
            b.cross_attn.kv_caching(True)

        background_ratio = 0.0
        source_partial = None
        expanded = False

        # ============ JS distance 收集列表 ============
        js_dist_list = []

        # ============ 逐阶段自回归生成 ============
        for si, pn in enumerate(switti.patch_nums):
            ratio = si / switti.num_stages_minus_1
            x_BLC = next_token_map

            if switti.rope:
                freqs_cis = switti.freqs_cis[:, cur_L : cur_L + pn * pn]
            else:
                freqs_cis = switti.freqs_cis

            # ============ CFG 关闭逻辑 ============
            if si >= turn_off_cfg_start_si:
                apply_smooth = False
                x_BLC = x_BLC[:B]
                context = context[:B]
                context_attn_bias = context_attn_bias[:B]
                freqs_cis = freqs_cis[:B]
                cond_BD = cond_BD[:B]
                if crop_cond is not None:
                    crop_cond = crop_cond[:B]
                for b in switti.blocks:
                    if b.attn.caching and b.attn.cached_k is not None:
                        b.attn.cached_k = b.attn.cached_k[:B]
                        b.attn.cached_v = b.attn.cached_v[:B]
                    if b.cross_attn.caching and b.cross_attn.cached_k is not None:
                        b.cross_attn.cached_k = b.cross_attn.cached_k[:B]
                        b.cross_attn.cached_v = b.cross_attn.cached_v[:B]
            else:
                apply_smooth = more_smooth

            # ============ 判断当前 scale 是否使用 GT token ============
            if gt_leak > 0 and si < gt_leak:
                # ===== GT LEAK 模式 (B=1) =====
                for block in switti.blocks:
                    x_BLC = block(
                        x=x_BLC,
                        cond_BD=cond_BD,
                        attn_bias=None,
                        context=context,
                        context_attn_bias=context_attn_bias,
                        freqs_cis=freqs_cis,
                        crop_cond=crop_cond,
                    )
                cur_L += pn * pn

                gt_idx = gt_idx_Bl_list[si]
                h_BChw = vae_quant.embedding(gt_idx)
                h_BChw = h_BChw.transpose_(1, 2).reshape(B, switti.Cvae, pn, pn)

            else:
                # ===== 正常生成模式 =====

                # ------ 扩展 B=1 → B=2 ------
                if gt_leak > 0 and not expanded:
                    expanded = True
                    B = 2

                    dual_prompt = target_prompt + source_prompt
                    context, cond_vector_new, context_attn_bias = self.encode_prompt(
                        dual_prompt, source_prompt
                    )
                    cond_vector_new = switti.text_pooler(cond_vector_new)
                    cond_BD = cond_vector_new

                    if switti.use_crop_cond:
                        crop_coords = get_crop_condition(
                            2 * B * [TRAIN_IMAGE_SIZE[0]],
                            2 * B * [TRAIN_IMAGE_SIZE[1]],
                        ).to(cond_BD.device)
                        crop_embed = switti.crop_embed(crop_coords.view(-1)).reshape(
                            2 * B, switti.D
                        )
                        crop_cond = switti.crop_proj(crop_embed)

                    for b in switti.blocks:
                        if b.attn.caching and b.attn.cached_k is not None:
                            b.attn.cached_k = b.attn.cached_k.repeat_interleave(
                                2, dim=0
                            )
                            b.attn.cached_v = b.attn.cached_v.repeat_interleave(
                                2, dim=0
                            )
                        if b.cross_attn.caching and b.cross_attn.cached_k is not None:
                            b.cross_attn.cached_k = None
                            b.cross_attn.cached_v = None

                    f_hat = f_hat.repeat(2, 1, 1, 1)
                    x_BLC = x_BLC.repeat_interleave(2, dim=0)

                    if switti.rope:
                        freqs_cis = switti.freqs_cis[:, cur_L : cur_L + pn * pn]

                # Transformer 前向
                for block in switti.blocks:
                    x_BLC = block(
                        x=x_BLC,
                        cond_BD=cond_BD,
                        attn_bias=None,
                        context=context,
                        context_attn_bias=context_attn_bias,
                        freqs_cis=freqs_cis,
                        crop_cond=crop_cond,
                    )
                cur_L += pn * pn

                logits_BlV = switti.get_logits(x_BLC, cond_BD)

                # CFG 引导策略
                if si < turn_on_cfg_start_si:
                    logits_BlV = logits_BlV[:B]
                elif si >= turn_on_cfg_start_si and si < turn_off_cfg_start_si:
                    t = cfg * ratio
                    logits_BlV = (1 + t) * logits_BlV[:B] - t * logits_BlV[B:]
                elif last_scale_temp is not None:
                    logits_BlV = logits_BlV / last_scale_temp

                # ============ 计算 JS distance (CFG 后的 logits) ============
                if gt_leak > 0 and si >= gt_leak and B > 1:
                    js_dist = calculate_js_distance_map(logits_BlV)  # (L,)
                    h, w = pn, pn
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

                if ind_sample and B > 1:
                    # 共享 gumbel 噪声采样
                    idx_Bl = sample_with_shared_gumbel_noise(
                        logits_BlV,
                        rng=rng,
                        top_k=top_k,
                        top_p=top_p,
                        num_samples=1,
                    )[:, :, 0]
                else:
                    # 独立采样
                    idx_Bl = sample_with_top_k_top_p_(
                        logits_BlV,
                        rng=rng,
                        top_k=top_k,
                        top_p=top_p,
                        num_samples=1,
                    )[:, :, 0]
                h_BChw = vae_quant.embedding(idx_Bl)

                h_BChw = h_BChw.transpose_(1, 2).reshape(B, switti.Cvae, pn, pn)

            # ============ 更新累积特征图 & 准备下一阶段输入 ============
            f_hat, next_token_map = vae_quant.get_next_autoregressive_input(
                si,
                len(switti.patch_nums),
                f_hat,
                h_BChw,
            )

            if tau_online > 0 and si == gt_leak - 1:
                source_partial = f_hat[:1].clone()
            if tau_online > 0 and gt_leak <= si < switti.num_stages_minus_1:
                source_h = vae_quant.embedding(gt_idx_Bl_list[si]).transpose(1, 2)
                source_h = source_h.reshape(1, switti.Cvae, pn, pn)
                source_partial, _ = vae_quant.get_next_autoregressive_input(
                    si, len(switti.patch_nums), source_partial, source_h
                )
                if si == gt_leak:
                    background_ratio = (js_dist < tau_online).float().mean().item()
                if background_ratio > 0:
                    cutoff = torch.quantile(js_dist.float(), background_ratio)
                    bg = (js_dist <= cutoff).reshape(1, 1, pn, pn).float()
                    bg = F.interpolate(bg, size=f_hat.shape[-2:], mode="nearest").bool()
                    f_hat = torch.where(bg, source_partial, f_hat)
                    next_pn = switti.patch_nums[si + 1]
                    next_token_map = F.interpolate(
                        f_hat, size=(next_pn, next_pn), mode="area"
                    )
                js_dist_list[-1]["online_background_fraction"] = background_ratio

            if si != switti.num_stages_minus_1:
                next_token_map = next_token_map.view(B, switti.Cvae, -1).transpose(1, 2)
                next_token_map = (
                    switti.word_embed(next_token_map)
                    + lvl_pos[:, cur_L : cur_L + switti.patch_nums[si + 1] ** 2]
                )
                next_token_map = next_token_map.repeat(2, 1, 1)

        # ============ 聚合 JS distance：所有生成 scale 上采样到最终分辨率求和 ============
        if len(js_dist_list) > 0:
            final_pn = switti.patch_nums[-1]
            upsampled_maps = []
            for entry in js_dist_list:
                js_map = entry["matrix"]  # (h, w)
                js_map_up = (
                    F.interpolate(
                        js_map.unsqueeze(0).unsqueeze(0),  # (1, 1, h, w)
                        size=(final_pn, final_pn),
                        mode="bilinear",
                        align_corners=False,
                    )
                    .squeeze(0)
                    .squeeze(0)
                )  # (final_pn, final_pn)
                upsampled_maps.append(js_map_up)

            aggregated_map = torch.stack(upsampled_maps, dim=0).sum(
                dim=0
            )  # (final_pn, final_pn)
            js_dist_list.append(
                {
                    "si": "aggregated",
                    "resolution": (final_pn, final_pn),
                    "matrix": aggregated_map,
                    "mean": aggregated_map.mean().item(),
                }
            )

        # ============ 关闭 KV 缓存 ============
        for b in switti.blocks:
            b.attn.kv_caching(False)
            b.cross_attn.kv_caching(False)

        # ============ VAE 解码 ============
        if tau_low >= 0:
            embeddings = [
                vae_quant.embedding(ids).transpose(1, 2).reshape(1, switti.Cvae, pn, pn)
                for ids, pn in zip(gt_idx_Bl_list, switti.patch_nums)
            ]
            source = vae_quant.embed_to_fhat(embeddings, last_one=True).to(f_hat)
            mask = (aggregated_map >= tau_low).to(f_hat.device)
            restored = torch.where(mask, f_hat[:1], source)
            outputs = [restored, f_hat[1:]]
            if return_unrestored:
                outputs.extend([f_hat[:1], source])
            f_hat = torch.cat(outputs)
        img = vae.fhat_to_img(f_hat).add(1).mul(0.5)

        if return_pil:
            img = self.to_image(img)

        return img, js_dist_list


def calculate_js_distance_map(logits):
    """
    计算 batch[0] (target) 和 batch[1] (source) 之间逐 token 的 JS distance。
    使用 log2 作为 base，JS divergence in bits。
    :param logits: (2, L, V) — CFG 后的 logits，[0]=target, [1]=source
    :return: (L,) — 每个 token 位置的 JS distance，范围 [0, 1]
    """
    eps = 1e-10
    probs = F.softmax(logits.float(), dim=-1)  # [2, L, V]

    p = probs[0]  # target prob: [L, V]
    q = probs[1]  # source prob: [L, V]

    m = 0.5 * (p + q)
    kl_p_m = torch.sum(p * (torch.log2(p + eps) - torch.log2(m + eps)), dim=-1)  # [L]
    kl_q_m = torch.sum(q * (torch.log2(q + eps) - torch.log2(m + eps)), dim=-1)  # [L]
    js_div = 0.5 * (kl_p_m + kl_q_m)
    return js_div.clamp_min(0)


def sample_with_shared_gumbel_noise(
    logits_BlV: torch.Tensor,
    top_k: int = 0,
    top_p: float = 0.0,
    rng=None,
    num_samples=1,
) -> torch.Tensor:  # return idx, shaped (B, l, num_samples)
    B, l, V = logits_BlV.shape

    # 1. 正常的 Top-K / Top-P 过滤 (保持不变)
    # ---------------------------------------------------------
    if top_k > 0:
        idx_to_remove = logits_BlV < logits_BlV.topk(
            top_k, largest=True, sorted=False, dim=-1
        )[0].amin(dim=-1, keepdim=True)
        logits_BlV.masked_fill_(idx_to_remove, -torch.inf)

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
    # ---------------------------------------------------------

    # 2. [核心修改] 使用 Gumbel-Max Trick 实现共享采样
    # ---------------------------------------------------------

    # 确保 Batch Size 是偶数 (Source + Target)
    assert B % 2 == 0, (
        "Batch size must be even for shared sampling (Source + Target pair)."
    )
    half_B = B // 2

    # A. 生成一半的均匀分布噪声 U ~ Uniform(0, 1)
    # shape: [B/2, l, V]
    uniform_noise = torch.rand(
        (half_B, l, V), generator=rng, device=logits_BlV.device, dtype=torch.float32
    )

    # B. 转换为 Gumbel 噪声: G = -log(-log(U + eps) + eps)
    # 加上 eps 防止 log(0)
    eps = 1e-10
    gumbel_noise_half = -torch.log(-torch.log(uniform_noise + eps) + eps)

    # C. [关键步骤] 复制噪声，使其在 Batch 维度共享
    # Source (0) 和 Target (1) 将使用完全相同的噪声矩阵
    # shape: [B, l, V]
    gumbel_noise_shared = torch.cat([gumbel_noise_half, gumbel_noise_half], dim=0)

    # D. 应用 Gumbel-Max Trick
    # Sample = argmax(Logits + Noise)
    # 这里的 Logits 已经被 mask 过了 (-inf)，所以不合法的 token 不会被选中
    scores = logits_BlV + gumbel_noise_shared

    # E. 获取结果
    if num_samples == 1:
        # 最常见情况：取最大值
        return scores.argmax(dim=-1, keepdim=True)  # (B, l, 1)
    else:
        # 如果需要多个样本，取 Top-K 个最大的 Score
        # 注意：这相当于不放回采样 (Without Replacement)
        return scores.topk(num_samples, dim=-1).indices  # (B, l, num_samples)
