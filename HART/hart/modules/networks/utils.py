import torch
from torch import nn as nn
from torch.nn import functional as F


def sample_with_top_k_top_p_(
    logits_BlV: torch.Tensor,
    top_k: int = 0,
    top_p: float = 0.0,
    rng=None,
    num_samples=1,
) -> torch.Tensor:  # return idx, shaped (B, l)
    B, l, V = logits_BlV.shape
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
    # sample (have to squeeze cuz torch.multinomial can only be used for 2D tensor)
    replacement = num_samples >= 0
    num_samples = abs(num_samples)

    return torch.multinomial(
        logits_BlV.softmax(dim=-1).view(-1, V),
        num_samples=num_samples,
        replacement=replacement,
        generator=rng,
    ).view(B, l, num_samples)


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
        (half_B, l, V), generator=rng, device=logits_BlV.device, dtype=logits_BlV.dtype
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


def gumbel_softmax_with_rng(
    logits: torch.Tensor,
    tau: float = 1,
    hard: bool = False,
    eps: float = 1e-10,
    dim: int = -1,
    rng: torch.Generator = None,
) -> torch.Tensor:
    if rng is None:
        return F.gumbel_softmax(logits=logits, tau=tau, hard=hard, eps=eps, dim=dim)

    gumbels = (
        -torch.empty_like(logits, memory_format=torch.legacy_contiguous_format)
        .exponential_(generator=rng)
        .log()
    )
    gumbels = (logits + gumbels) / tau
    y_soft = gumbels.softmax(dim)

    if hard:
        index = y_soft.max(dim, keepdim=True)[1]
        y_hard = torch.zeros_like(
            logits, memory_format=torch.legacy_contiguous_format
        ).scatter_(dim, index, 1.0)
        ret = y_hard - y_soft.detach() + y_soft
    else:
        ret = y_soft
    return ret


def drop_path(
    x, drop_prob: float = 0.0, training: bool = False, scale_by_keep: bool = True
):  # taken from timm
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (
        x.ndim - 1
    )  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):  # taken from timm
    def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True):
        super().__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)

    def extra_repr(self):
        return f"(drop_prob=...)"
