# Modified from:
#   gpt-fast: https://github.com/pytorch-labs/gpt-fast/blob/main/generate.py
#   DiT:      https://github.com/facebookresearch/DiT/blob/main/models.py
import torch
import torch.nn as nn
from torch.nn import functional as F
import torch._dynamo.config
import torch._inductor.config
from tqdm import tqdm
import math
import copy
# torch._inductor.config.coordinate_descent_tuning = True
# torch._inductor.config.triton.unique_kernel_names = True
# torch._inductor.config.fx_graph_cache = True # Experimental feature to reduce compilation times, will be on by default in future
### from https://huggingface.co/transformers/v3.2.0/_modules/transformers/generation_utils.html


@torch.no_grad()
def hash_uniform64(
    seed_u64: int, step_i: int, token_ids: torch.Tensor, eps: float = 1e-8
):
    """
    生成与 (seed, step_i, token_id) 绑定的 u ∈ (0,1)，不依赖 uint64。
    token_ids: LongTensor [..., K] 或 [..., V]
    return: FloatTensor [..., K] in (0,1)
    """
    dev = token_ids.device
    x = token_ids.to(torch.int64)

    # 32-bit 掩码与常量（都放在 int64 容器里做位运算）
    MASK32 = torch.as_tensor(0xFFFFFFFF, dtype=torch.int64, device=dev)
    A1 = torch.as_tensor(
        0x9E3779B9, dtype=torch.int64, device=dev
    )  # 32-bit golden ratio
    A2 = torch.as_tensor(0x85EBCA6B, dtype=torch.int64, device=dev)  # 混合常量
    S1 = torch.as_tensor(0xA5A5A5A5, dtype=torch.int64, device=dev)  # 盐1
    S2 = torch.as_tensor(0x3C6EF372, dtype=torch.int64, device=dev)  # 盐2

    s = torch.as_tensor(int(seed_u64), dtype=torch.int64, device=dev)
    i = torch.as_tensor(int(step_i), dtype=torch.int64, device=dev)

    # 先把 (seed, step, token) 混成一个 32-bit 状态
    z = (s ^ ((i * A1) & MASK32) ^ ((x * A2) & MASK32)) & MASK32

    def mix32(v: torch.Tensor) -> torch.Tensor:
        # Wang/wyhash 风格 32-bit finalizer（在 int64 容器中模拟 32-bit）
        v = v ^ (v >> 16)
        v = (v * torch.as_tensor(0x7FEB352D, dtype=torch.int64, device=dev)) & MASK32
        v = v ^ (v >> 15)
        v = (v * torch.as_tensor(0x846CA68B, dtype=torch.int64, device=dev)) & MASK32
        v = v ^ (v >> 16)
        return v & MASK32

    # 生成两份独立的 32-bit 随机数（不同盐）
    hi32 = mix32(z ^ S1)  # 高位源
    lo32 = mix32(z ^ S2)  # 低位源

    # 取 26 + 27 bit 组成 53 bit 尾数
    hi26 = (hi32 >> 6) & torch.as_tensor((1 << 26) - 1, dtype=torch.int64, device=dev)
    lo27 = (lo32 >> 5) & torch.as_tensor((1 << 27) - 1, dtype=torch.int64, device=dev)
    mant = (hi26.to(torch.float64) * (1 << 27)) + lo27.to(torch.float64)  # [..]

    u = (mant * (1.0 / (1 << 53))).clamp(eps, 1.0 - eps).to(torch.float32)
    return u


@torch.no_grad()
def gumbel_from_uniform(u: torch.Tensor, g_scale=1.0):
    return -torch.log(-torch.log(u)) * g_scale


@torch.no_grad()
def sample_edit_with_rec_separate_topk(
    pred_logit,  # [B, V]
    rec_logit,  # [B, V]
    input_token_i,  # [B] long
    seed,
    step,
    top_k=16384,
    tau=1.0,
    pred_logits_enhanced=None,  # [B, V] or None
    use_enhanced_cfg=True,
    cfg_enhanced=-1,
    js_high_threshold=0.7,
    enable_online_enhanced_cfg=True,
):
    if cfg_enhanced <= 3.0 or not enable_online_enhanced_cfg:
        use_enhanced_cfg = False

    B, V = rec_logit.shape
    K = min(top_k, V)

    # 1) 各自 top-K（不做并集；候选大小都为 K）
    idx_pred = torch.topk(pred_logit, K, dim=-1).indices  # [B,K]
    idx_rec = torch.topk(rec_logit, K, dim=-1).indices  # [B,K]

    # 2) 对“各自 top-K 的 token id”按 token id 生成 Gumbel（同一 id ⇒ 同一噪声）
    g_pred = gumbel_from_uniform(hash_uniform64(seed, step, idx_pred))  # [B,K]
    g_rec = gumbel_from_uniform(hash_uniform64(seed, step, idx_rec))  # [B,K]

    # 3) 各自在自己的 top-K 上打分 + 采样（保持各自“截断 multinomial”）
    score_pred = (pred_logit.gather(1, idx_pred) / tau) + g_pred  # [B,K]
    score_rec = (rec_logit.gather(1, idx_rec) / tau) + g_rec  # [B,K]
    pick_pred = score_pred.argmax(dim=-1, keepdim=True)  # [B,1]
    pick_rec = score_rec.argmax(dim=-1, keepdim=True)  # [B,1]
    y_edit = idx_pred.gather(1, pick_pred).squeeze(1)  # [B]
    y_rec = idx_rec.gather(1, pick_rec).squeeze(1)  # [B]

    # The edit and reconstruction branches are sampled independently with
    # coupled per-token Gumbel noise. Discrepancy is used by enhanced CFG below
    # and by post-refinement downstream.
    one_js_div, editing_mask, one_nll_pred, one_nll_rec = logit_compare(
        pred_logit,
        rec_logit,
        input_token_i,
        js_hi=js_high_threshold,
    )

    mask_has_one = editing_mask.bool().any()
    if use_enhanced_cfg and mask_has_one:
        idx_enh = torch.topk(pred_logits_enhanced, K, dim=-1).indices  # [B,K]
        g_enh = gumbel_from_uniform(hash_uniform64(seed, step, idx_enh))  # [B,K]
        score_enh = (pred_logits_enhanced.gather(1, idx_enh) / tau) + g_enh  # [B,K]
        pick_enh = score_enh.argmax(dim=-1, keepdim=True)  # [B,1]
        y_enh = idx_enh.gather(1, pick_enh).squeeze(1)  # [B]
        y_edit = torch.where(editing_mask, y_enh, y_edit)

    return y_rec, y_edit, one_nll_pred, one_nll_rec, one_js_div


def logit_compare(
    pred_logit,
    rec_logit,
    input_token_i,
    js_hi: float = 0.7,
    nll_pred_hi: float = 8.0,
    nll_rec_lo: float = 3.0,
    eps=1e-12,
):
    B, V = rec_logit.shape  # B * 16K
    input_token = input_token_i  # B
    pred_prob = pred_logit.softmax(dim=-1)
    rec_prob = rec_logit.softmax(dim=-1)

    ##### ---- NLL wrt input token ----
    nll_pred = -torch.log(
        pred_prob.gather(1, input_token[:, None]).clamp_min(eps)
    ).squeeze(1)  # [B]
    nll_rec = -torch.log(
        rec_prob.gather(1, input_token[:, None]).clamp_min(eps)
    ).squeeze(1)  # [B]

    js_div = js_bits_from_probs(pred_prob, rec_prob, dim=-1)
    trigger_mask = (
        (js_div > js_hi) & (nll_pred > nll_pred_hi) & (nll_rec < nll_rec_lo)
    )  # [B]

    return js_div, trigger_mask, nll_pred, nll_rec


@torch.no_grad()
def js_bits_from_probs(
    P: torch.Tensor, Q: torch.Tensor, dim: int = -1, eps: float = 1e-12
) -> torch.Tensor:
    ### ---- JS Divergence between pred and rec ----
    # m = 0.5 * (pred_prob + rec_prob)  # mixture distribution
    # kl_pred_m = (pred_prob * (pred_prob.clamp_min(eps).log() - m.clamp_min(eps).log())).sum(dim=-1)
    # kl_rec_m  = (rec_prob  * (rec_prob.clamp_min(eps).log()  - m.clamp_min(eps).log())).sum(dim=-1)
    # js_div = 0.5 * (kl_pred_m + kl_rec_m)  # [B]

    # log base
    LN2 = math.log(2.0)
    assert P.shape == Q.shape and P.shape[-1] >= 2
    M = 0.5 * (P + Q)
    P = P.clamp_min(eps)
    Q = Q.clamp_min(eps)
    M = M.clamp_min(eps)
    kl_pm = (P * ((torch.log(P) - torch.log(M)) / LN2)).sum(dim=dim)
    kl_qm = (Q * ((torch.log(Q) - torch.log(M)) / LN2)).sum(dim=dim)
    return 0.5 * (kl_pm + kl_qm)


def prefill(
    model,
    seed,
    input_txt_embs: torch.Tensor,
    input_img_indices: torch.Tensor,
    input_mode: torch.Tensor,
    input_pos: torch.Tensor,
    cfg_scale: float,
    top_k: int,
    input_token_i=None,
    cfg_enhanced=None,
    temperature: float = 1,
    js_high_threshold=0.7,
    logits_recorder=None,
    enable_online_enhanced_cfg=True,
):
    logits, _, _ = model(
        input_txt_embs=input_txt_embs,
        input_img_indices=input_img_indices,
        edited_img_indices=None,
        input_mode=input_mode,
        input_pos=input_pos,
    )
    logits_combined = logits
    logits_combined_pred, logits_combined_rec = torch.split(
        logits_combined, len(logits_combined) // 2, dim=0
    )

    if cfg_scale > 1.0:
        # pred combined
        logits_pred_cond, logits_pred_uncond = torch.split(
            logits_combined_pred, len(logits_combined) // 4, dim=0
        )
        pred_logits = (
            logits_pred_uncond + (logits_pred_cond - logits_pred_uncond) * cfg_scale
        )
        pred_logit = pred_logits[:, -1, :]
        pred_logits_enhanced = (
            pred_logits + (logits_pred_cond - logits_pred_uncond) * cfg_enhanced
        )
        pred_logit_enhanced = pred_logits_enhanced[:, -1, :]
        # rec combined
        logits_rec_cond, logits_rec_uncond = torch.split(
            logits_combined_rec, len(logits_combined) // 4, dim=0
        )
        rec_logits = (
            logits_rec_uncond + (logits_rec_cond - logits_rec_uncond) * cfg_scale
        )
        rec_logit = rec_logits[:, -1, :]
        if logits_recorder is not None:
            logits_recorder.record(
                0,
                edit_cond=logits_pred_cond[:, -1, :],
                edit_uncond=logits_pred_uncond[:, -1, :],
                reconstruction_cond=logits_rec_cond[:, -1, :],
                reconstruction_uncond=logits_rec_uncond[:, -1, :],
            )
    else:
        if logits_recorder is not None:
            raise ValueError("four-branch logits recording requires cfg_scale > 1.0")
        pred_logit = logits_combined_pred[:, -1, :]
        rec_logit = logits_combined_rec[:, -1, :]
        pred_logit_enhanced = pred_logit

    # rec token sampling using gumbel max
    # rec_token, u_rec = gumbel_sample_rec_coupled( rec_logits, 0, seed, tau=temperature, topk=top_k)
    # pred_token = sample_edit_with_shared_u(pred_logits, rec_logits, rec_token, u_rec, top_k)
    # sampled
    rec_token, pred_token, one_nll_pred, one_nll_rec, one_js = (
        sample_edit_with_rec_separate_topk(
            pred_logit,
            rec_logit,
            input_token_i,
            seed,
            step=0,
            top_k=top_k,
            tau=temperature,
            pred_logits_enhanced=pred_logit_enhanced,
            js_high_threshold=js_high_threshold,
            cfg_enhanced=cfg_enhanced,
            enable_online_enhanced_cfg=enable_online_enhanced_cfg,
        )
    )

    return (
        pred_token.unsqueeze(1),
        rec_token.unsqueeze(1),
        one_nll_pred,
        one_nll_rec,
        one_js,
    )


def decode_one_token(
    model,
    seed,
    step,
    input_token_i: torch.Tensor,
    cur_pred_token: torch.Tensor,
    cur_rec_token: torch.Tensor,
    input_pos: torch.Tensor,
    cfg_scale: float,
    cfg_flag: bool,
    top_k: int,
    temperature: float = 1,
    cfg_enhanced=None,
    js_high_threshold=0.7,
    logits_recorder=None,
    enable_online_enhanced_cfg=True,
):
    assert input_pos.shape[-1] == 1

    if cfg_scale > 1.0:
        pred_token_combined = torch.cat([cur_pred_token, cur_pred_token])
        rec_token_combined = torch.cat([cur_rec_token, cur_rec_token])
        x_combined = torch.cat([pred_token_combined, rec_token_combined])

        # print(f"step: {step}, cur_pred_token: {cur_pred_token.shape}, cur_rec_token: {cur_rec_token.shape}")

        logits_combined, _, _ = model(
            input_txt_embs=None,
            input_img_indices=None,
            edited_img_indices=x_combined,
            input_pos=input_pos,
        )
        logits_combined_pred, logits_combined_rec = torch.split(
            logits_combined, len(logits_combined) // 2, dim=0
        )
        # pred combined
        logits_pred_cond, logits_pred_uncond = torch.split(
            logits_combined_pred, len(logits_combined) // 4, dim=0
        )
        logits_rec_cond, logits_rec_uncond = torch.split(
            logits_combined_rec, len(logits_combined) // 4, dim=0
        )
        if logits_recorder is not None:
            logits_recorder.record(
                step,
                edit_cond=logits_pred_cond[:, -1, :],
                edit_uncond=logits_pred_uncond[:, -1, :],
                reconstruction_cond=logits_rec_cond[:, -1, :],
                reconstruction_uncond=logits_rec_uncond[:, -1, :],
            )
        if cfg_flag:
            pred_logits = (
                logits_pred_uncond + (logits_pred_cond - logits_pred_uncond) * cfg_scale
            )
            rec_logits = (
                logits_rec_uncond + (logits_rec_cond - logits_rec_uncond) * cfg_scale
            )
            pred_logits_enhanced = (
                pred_logits + (logits_pred_cond - logits_pred_uncond) * cfg_enhanced
            )
        else:
            pred_logits = logits_pred_cond
            rec_logits = logits_rec_cond
            pred_logits_enhanced = pred_logits
    else:
        if logits_recorder is not None:
            raise ValueError("four-branch logits recording requires cfg_scale > 1.0")
        x = torch.cat([cur_pred_token, cur_rec_token])
        logits_combined, _, _ = model(
            input_txt_embs=None,
            input_img_indices=None,
            edited_img_indices=x,
            input_pos=input_pos,
        )
        pred_logits, rec_logits = torch.split(
            logits_combined, len(logits_combined) // 2, dim=0
        )
        pred_logits_enhanced = pred_logits

    pred_logit = pred_logits[:, -1, :]
    rec_logit = rec_logits[:, -1, :]
    pred_logit_enhanced = pred_logits_enhanced[:, -1, :]

    # rec token sampling using gumbel max
    # rec_token, u_rec = gumbel_sample_rec_coupled(rec_logit, step, seed, tau=temperature, topk=top_k)
    # pred_token = sample_edit_with_shared_u(pred_logit, rec_logit, rec_token, u_rec)

    rec_token, pred_token, one_nll_pred, one_nll_rec, one_js = (
        sample_edit_with_rec_separate_topk(
            pred_logit,
            rec_logit,
            input_token_i,
            seed,
            step=step,
            top_k=top_k,
            tau=temperature,
            pred_logits_enhanced=pred_logit_enhanced,
            js_high_threshold=js_high_threshold,
            cfg_enhanced=cfg_enhanced,
            enable_online_enhanced_cfg=enable_online_enhanced_cfg,
        )
    )

    return (
        pred_token.unsqueeze(1),
        rec_token.unsqueeze(1),
        one_nll_pred,
        one_nll_rec,
        one_js,
    )


def decode_n_tokens(
    model,
    seed,
    cur_pred_token: torch.Tensor,
    cur_rec_token: torch.Tensor,
    input_pos: torch.Tensor,
    num_new_tokens: int,
    cfg_scale: float,
    cfg_interval: int,
    top_k: int,
    input_tokens: torch.Tensor = None,
    cfg_enhanced=None,
    js_high_threshold=0.7,
    logits_recorder=None,
    enable_online_enhanced_cfg=True,
):
    # new_tokens, new_probs = [], []

    new_rec_tokens = []
    new_pred_tokens = []

    nll_pred_list = []
    nll_rec_list = []
    js_list = []

    cfg_flag = True
    for i in tqdm(range(num_new_tokens)):
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False, enable_mem_efficient=False, enable_math=True
        ):
            # Actually better for Inductor to codegen attention here
            if cfg_interval > -1 and i > cfg_interval:
                cfg_flag = False
            pred_token, rec_token, one_nll_pred, one_nll_rec, one_js = decode_one_token(
                model,
                seed,
                i + 1,
                input_tokens[:, i + 1],
                cur_pred_token,
                cur_rec_token,
                input_pos,
                cfg_scale,
                cfg_flag,
                top_k,
                cfg_enhanced=cfg_enhanced,
                js_high_threshold=js_high_threshold,
                logits_recorder=logits_recorder,
                enable_online_enhanced_cfg=enable_online_enhanced_cfg,
            )
            input_pos += 1
            new_pred_tokens.append(pred_token.clone())
            new_rec_tokens.append(rec_token.clone())

            nll_pred_list.append(one_nll_pred)
            nll_rec_list.append(one_nll_rec)
            js_list.append(one_js)

            cur_pred_token = pred_token.view(-1, 1)
            cur_rec_token = rec_token.view(-1, 1)
    return new_pred_tokens, new_rec_tokens, nll_pred_list, nll_rec_list, js_list


@torch.no_grad()
def generate_ERec(
    model,
    seed,
    input_txt_embs,
    rec_txt_embs,
    input_img_indices,
    input_mode,
    max_new_tokens,
    cfg_scale=1.0,
    cfg_enhanced=6.0,
    cfg_interval=-1,
    top_k=16384,
    js_high_threshold=0.7,
    logits_recorder=None,
    enable_online_enhanced_cfg=True,
    top_p=1.0,
    sample_logits=True,
    emb_masks=None,
    temperature=1.0,
):
    B = input_img_indices.shape[0]
    #### pred input cat
    if model.model_type == "edit":
        if cfg_scale > 1.0:
            input_txt_null = (
                torch.zeros_like(input_txt_embs) + model.cls_embedding.uncond_embedding
            )
            input_txt_combined = torch.cat([input_txt_embs, input_txt_null])
            input_img_combined = torch.cat([input_img_indices, input_img_indices])
            input_mode_combined = torch.cat([input_mode, input_mode])
        else:
            input_txt_combined = input_txt_embs
            input_img_combined = input_img_indices
            input_mode_combined = input_mode
        T = input_txt_combined.shape[1] + input_img_combined.shape[1]

        if cfg_scale > 1.0:
            input_txt_null_rec = (
                torch.zeros_like(rec_txt_embs) + model.cls_embedding.uncond_embedding
            )
            input_txt_combined_rec = torch.cat([rec_txt_embs, input_txt_null_rec])
            input_img_combined_rec = torch.cat([input_img_indices, input_img_indices])
            input_mode_combined_rec = torch.cat([input_mode, input_mode])
        else:
            input_txt_combined_rec = rec_txt_embs
            input_img_combined_rec = input_img_indices
            input_mode_combined_rec = input_mode
    else:
        raise Exception("please check model type")

    # cat pred and rec input token into one batch (B * [1024 + 120] -> 2B * [1024 + 120] or 2B*[1024 + 120] -> 4B*[1024 + 120] if using cfg > 1.0)

    input_txt_combined_total = torch.cat([input_txt_combined, input_txt_combined_rec])
    input_img_combined_total = torch.cat([input_img_combined, input_img_combined_rec])
    input_mode_combined_total = torch.cat(
        [input_mode_combined, input_mode_combined_rec]
    )

    T_new = T + max_new_tokens
    max_seq_length = T_new
    max_batch_size = 2 * B

    device = input_img_indices.device
    with torch.device(device):
        max_batch_size_cfg = max_batch_size * 2 if cfg_scale > 1.0 else max_batch_size
        model.setup_caches(
            max_batch_size=max_batch_size_cfg,
            max_seq_length=max_seq_length,
            dtype=model.tok_embeddings.weight.dtype,
        )

    # create an empty tensor of the expected final shape and fill in the current tokens
    pred_seq = torch.empty((B, T_new), dtype=torch.int, device=device)
    rec_seq = torch.empty((B, T_new), dtype=torch.int, device=device)

    input_pos = torch.arange(0, T, device=device)
    next_pred_token, next_rec_token, first_nll_pred, first_nll_rec, fisrt_token_js = (
        prefill(
            model,
            seed,
            input_txt_combined_total,
            input_img_combined_total,
            input_mode_combined_total,
            input_pos,
            cfg_scale,
            top_k,
            input_token_i=input_img_indices[:, 0],
            cfg_enhanced=cfg_enhanced,
            js_high_threshold=js_high_threshold,
            logits_recorder=logits_recorder,
            enable_online_enhanced_cfg=enable_online_enhanced_cfg,
        )
    )

    # print("prefill: ", next_pred_token.shape, next_rec_token.shape, first_pred_prob.shape, first_rec_prob.shape)

    # next_pred_token = input_img_indices[:, 0].unsqueeze(1)
    # next_rec_token = input_img_indices[:, 0].unsqueeze(1)

    pred_seq[:, T : T + 1] = next_pred_token
    rec_seq[:, T : T + 1] = next_rec_token

    input_pos = torch.tensor([T], device=device, dtype=torch.int)
    pred_tokens, rec_tokens, nll_pred_list, nll_rec_list, js_list = decode_n_tokens(
        model,
        seed,
        next_pred_token,
        next_rec_token,
        input_pos,
        max_new_tokens - 1,
        cfg_scale,
        cfg_interval,
        top_k,
        input_tokens=input_img_indices,
        cfg_enhanced=cfg_enhanced,
        js_high_threshold=js_high_threshold,
        logits_recorder=logits_recorder,
        enable_online_enhanced_cfg=enable_online_enhanced_cfg,
    )

    pred_seq[:, T + 1 :] = torch.cat(pred_tokens, dim=1)
    rec_seq[:, T + 1 :] = torch.cat(rec_tokens, dim=1)

    nll_pred_list.insert(0, first_nll_pred)
    nll_rec_list.insert(0, first_nll_rec)
    js_list.insert(0, fisrt_token_js)

    return pred_seq[:, T:], rec_seq[:, T:], nll_pred_list, nll_rec_list, js_list
