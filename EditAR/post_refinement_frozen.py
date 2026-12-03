import math
import torch
import torch.nn.functional as F


@torch.no_grad()
def PostRefinement2_step(
    ar_pred_token: torch.Tensor,  # [B, 1024] (long)
    ar_rec_token: torch.Tensor,  # [B, 1024] (long)  # 未直接使用，但保接口
    input_img_indices: torch.Tensor,  # [B, 1024] (long)
    nll_pred_on_input: torch.Tensor,  # [B, 1024] (float)
    nll_rec_on_input: torch.Tensor,  # [B, 1024] (float)
    js: torch.Tensor,  # [B, 1024] (float)
    q_js_hi: float = 0.7,  # JS 高阈：编辑种子
    q_pred_lo: float = 3.0,  # NLL_pred 低阈：背景
    q_rec_hi: float = 10.0,  # NLL_rec 高阈：重构不佳 -> 背景
    neigh_kernel: int = 5,  # 5×5 邻域
):
    """
    返回:
      results: dict
        {
          'seed'     : {'edit_mask':[B,N](bool), 'bg_mask':[B,N](bool), 'refined':[B,N](long)},
          'cand'     : {'edit_mask':..., 'bg_mask':..., 'refined':...},
          'stage_3a' : {'edit_mask':..., 'bg_mask':..., 'refined':...},
          'final'    : {'edit_mask':..., 'bg_mask':..., 'refined':...},
          'aux'      : { 一些原子中间量，便于 ablation/可视化 }
        }
    约定：refined = 在 bg_mask==True 的位置用 input 覆盖，编辑区保留 pred。
    """
    dev = ar_pred_token.device
    ar_pred_token = ar_pred_token.to(device=dev, dtype=torch.long)
    ar_rec_token = ar_rec_token.to(device=dev, dtype=torch.long)
    input_img_indices = input_img_indices.to(device=dev, dtype=torch.long)
    nll_pred_on_input = nll_pred_on_input.to(device=dev)
    nll_rec_on_input = nll_rec_on_input.to(device=dev)
    js = js.to(device=dev)

    B, N = ar_pred_token.shape
    G = int(math.sqrt(N))
    assert G * G == N, f"N must be a perfect square, got N={N}"

    def _apply_replace(
        pred_tokens: torch.Tensor, bg_mask: torch.Tensor
    ) -> torch.Tensor:
        out = pred_tokens.clone()
        out[bg_mask] = input_img_indices[bg_mask]
        return out

    # === 1) JS 高 & 邻域统计 ===
    js_high = js >= q_js_hi  # [B,N] bool
    js_high_2d = js_high.view(B, 1, G, G).float()
    k = torch.ones((1, 1, neigh_kernel, neigh_kernel), device=dev)
    pad = neigh_kernel // 2
    neigh_cnt = (
        F.conv2d(js_high_2d, k, padding=pad).view(B, N) - js_high.float()
    )  # [B,N]
    has_high_neigh = neigh_cnt >= 1

    # 种子编辑区（只用“JS高且有高邻居”）
    seed_edit = js_high & has_high_neigh  # [B,N] bool
    seed_bg = ~seed_edit  # [B,N]
    refined_seed = _apply_replace(ar_pred_token, seed_bg)  # [B,N] long

    # 一次扩张补充后的候选编辑区
    supplement = (~js_high) & has_high_neigh  # [B,N]
    cand_edit = seed_edit | supplement  # [B,N]
    cand_bg = ~cand_edit
    refined_cand = _apply_replace(ar_pred_token, cand_bg)

    # === 3a) 在 cand 内：NLL_pred 低 → 背景 ===
    bg_low_pred = cand_edit & (nll_pred_on_input <= q_pred_lo)  # [B,N]
    edit_mask_stage_a = cand_edit & ~bg_low_pred  # [B,N]
    bg_mask_stage_a = ~edit_mask_stage_a
    refined_stage_a = _apply_replace(ar_pred_token, bg_mask_stage_a)

    # === 3b) 在剩余 high_pred 中：NLL_rec 高 → 背景 ===
    high_pred = cand_edit & ~bg_low_pred
    bg_high_rec = high_pred & (nll_rec_on_input >= q_rec_hi)  # [B,N]

    # 最终
    edit_mask_final = cand_edit & ~(bg_low_pred | bg_high_rec)  # [B,N]
    bg_mask_final = ~edit_mask_final
    refined_final = _apply_replace(ar_pred_token, bg_mask_final)

    results = {
        "seed": {
            "edit_mask": seed_edit,
            "bg_mask": seed_bg,
            "refined": refined_seed,
        },
        "cand": {
            "edit_mask": cand_edit,
            "bg_mask": cand_bg,
            "refined": refined_cand,
        },
        "stage_3a": {
            "edit_mask": edit_mask_stage_a,
            "bg_mask": bg_mask_stage_a,
            "refined": refined_stage_a,
        },
        "final": {
            "edit_mask": edit_mask_final,
            "bg_mask": bg_mask_final,
            "refined": refined_final,
        },
    }
    return results
