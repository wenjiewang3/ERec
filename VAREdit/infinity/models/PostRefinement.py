import torch
import torch.nn.functional as F
import numpy as np
import cv2

import torch
import torch.nn.functional as F

import torch
import torch.nn.functional as F


def PostRefinement(
    js_map,
    z_pred,
    z_gt,
    base_threshold=2.0,  # 初筛阈值
    neighbor_kernel=1,  # 邻域大小
    min_neighbors=2,
):  # 最小投票数
    """
    Latent Mask Refinement (无平滑版):
    1. Hard Thresholding (初筛)
    2. Neighbor Voting (邻域投票去噪/填补空洞)
    3. Hard Blending (硬替换)
    """
    device = js_map.device

    # 1. 初步二值化 (Hard Thresholding)
    # js_map: [H, W] -> binary_map: [1, 1, H, W]
    binary_map = (js_map > base_threshold).float().unsqueeze(0).unsqueeze(0)

    # 2. 构造“计数器”卷积核
    # 一个全是 1 的卷积核，用来计算局部区域内的和
    padding = neighbor_kernel // 2
    voting_kernel = torch.ones((1, 1, neighbor_kernel, neighbor_kernel), device=device)

    # 3. 执行计数 (邻域投票)
    with torch.no_grad():
        # neighbor_counts: 记录每个点周围(包含自己)有多少个点是 > threshold 的
        neighbor_counts = F.conv2d(binary_map, voting_kernel, padding=padding, stride=1)

    # 4. 逻辑判断 (Logical Operation)
    # 逻辑：如果周围(包括自己) 亮的点数 >= min_neighbors，则认为这是有效的编辑区
    # 结果是纯粹的 0 或 1
    refined_mask = (neighbor_counts >= min_neighbors).float()
    z_final = z_pred * refined_mask + z_gt * (1 - refined_mask)

    return z_final, refined_mask.squeeze()


def downsample_mask(mask, target_size=(32, 32)):
    """
    独立下采样函数：将 Mask 调整到指定尺寸 (默认 32x32)。

    参数:
        mask (Tensor): 输入的 mask，形状可以是 [H, W], [1, H, W] 或 [B, C, H, W]。
                       支持 64x64 等任意尺寸。
        target_size (tuple): 目标尺寸，例如 (32, 32)。

    返回:
        Tensor: 下采样后的 mask，形状与输入保持一致 (除了 H, W 变了)。
                保持二值特性 (0 或 1)。
    """
    # 1. 记录原始维度，方便最后还原
    original_dim = mask.dim()

    # 2. 升维：F.interpolate 需要 [Batch, Channel, H, W] 4维输入
    if original_dim == 2:  # [H, W] -> [1, 1, H, W]
        x = mask.unsqueeze(0).unsqueeze(0)
    elif original_dim == 3:  # [C, H, W] -> [1, C, H, W]
        x = mask.unsqueeze(0)
    else:
        x = mask

    # 3. 执行下采样
    # mode='nearest' 是关键，它能保证二值 mask 不会产生模糊的浮点数
    x_down = F.interpolate(x, size=target_size, mode="nearest")

    # 4. 还原维度
    if original_dim == 2:
        return x_down.squeeze(0).squeeze(0)  # [32, 32]
    elif original_dim == 3:
        return x_down.squeeze(0)  # [C, 32, 32]

    return x_down  # [B, C, 32, 32]
