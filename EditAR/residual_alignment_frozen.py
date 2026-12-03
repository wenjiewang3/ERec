import torch
import torch.nn.functional as F


@torch.no_grad()
def apply_vq_residuals_on_bg(
    refined_pred_pixels: torch.Tensor,  # [B,3,H,W]  已解码的编辑结果
    residuals: torch.Tensor,  # [B,3,H,W]  （input_img - decoded_img）
    bg_mask_tokens: torch.Tensor,  # [B, T]     T=Hc*Wc，1=背景，0=编辑区
    qzshape=[
        32,
        32,
    ],  # 形如 (B, Hc, Wc) 或 (Hc, Wc)；若为 None 将从 T 推断为 sqrt(T)×sqrt(T)
    feather_px: int = 0,  # 羽化像素（在 H×W 空间），0 表示不羽化
    lowpass_sigma: float = 0,  # 1.5,          # 对 residuals 做高斯低通的 sigma；<=0 表示不低通
    clamp01: bool = True,  # 是否把输出裁到 [0,1]
):
    assert refined_pred_pixels.shape == residuals.shape, (
        "refined_pred_pixels 与 residuals 形状必须一致"
    )
    B, C, H, W = refined_pred_pixels.shape
    dev = refined_pred_pixels.device

    # ---- 1) 解析 code-grid 尺寸 (Hc, Wc)
    Hc, Wc = int(qzshape[-2]), int(qzshape[-1])

    # ---- 2) 把块级 mask [B,T] → [B,1,Hc,Wc] → 最近邻上采样到 [B,1,H,W]
    residuals = residuals.to(dev)
    mask_tok = bg_mask_tokens.view(B, 1, Hc, Wc).to(device=dev, dtype=torch.float32)
    mask_img = F.interpolate(
        mask_tok, size=(H, W), mode="bilinear"
    )  # 0/1 背景掩码（像素级）

    #### ---- 3) 可选：对 mask 做羽化（避免硬边）——用平均池当作简易低通
    if feather_px and feather_px > 0:
        k = 2 * feather_px + 1
        pad = feather_px
        mask_img = F.avg_pool2d(
            F.pad(mask_img, (pad, pad, pad, pad), mode="reflect"),
            kernel_size=k,
            stride=1,
        )
        mask_img = mask_img.clamp_(0.0, 1.0)

    out = refined_pred_pixels + mask_img.to(dtype=refined_pred_pixels.dtype) * residuals
    return out  # , mask_img
