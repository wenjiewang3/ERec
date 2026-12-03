import math
import numpy as np
import torch
import torch.nn.functional as F

def sample_gumbel(shape, device, dtype, eps=1e-20):
    U = torch.empty(shape, device=device, dtype=dtype).uniform_().clamp(eps, 1 - eps)
    return -torch.log(-torch.log(U))


def sample_gumbel_truncated(mu: torch.Tensor, trunc: torch.Tensor, eps=1e-20) -> torch.Tensor:
    """
    Sample z ~ Gumbel(mu, 1) conditioned on z < trunc (element-wise).
    Uses inverse-CDF method:
        F(z) = exp(-exp(-(z - mu)))
        u ~ Uniform(0, F(trunc))
        z  = mu - log(-log(u))
    """
    F_trunc = torch.exp(-torch.exp(-(trunc - mu))).clamp(eps, 1 - eps)
    u = torch.empty_like(mu).uniform_().clamp(eps, 1 - eps) * F_trunc
    return mu - torch.log(-torch.log(u.clamp(eps, 1 - eps)))


# ============================================================
# Algorithm 1 — Location-aware Argmax Inversion (LAI)
# ============================================================

def lai(r: torch.LongTensor, p: torch.Tensor, tau: float = 18.0) -> torch.Tensor:
    """
    r : [B, l]      ground-truth token indices
    p : [B, l, C]   log-probabilities from model
    Returns q : [B, l, C]  s.t. argmax(q[b,i]) == r[b,i]
    """
    C = p.shape[-1]
    r_mask = F.one_hot(r, num_classes=C).to(p.dtype)                    # [B, l, C]
    l_max  = (r_mask * p).sum(dim=-1, keepdim=True)                     # [B, l, 1]
    q_max  = sample_gumbel(l_max.shape, p.device, p.dtype) + l_max      # [B, l, 1]
    trunc  = q_max - tau                                                 # [B, l, 1]
    q      = sample_gumbel_truncated(mu=p, trunc=trunc)                  # [B, l, C]
    q      = q * (1.0 - r_mask) + q_max * r_mask                        # [B, l, C]
    return q


# ============================================================
# Algorithm 2 — VARIN Inversion
# ============================================================

@torch.no_grad()
def varin_inversion(model, B, src_tokens, label_B,
                    context_position_ids, context_mask,
                    tau=18.0, cfg=3.0):
    """
    Returns list of K-1 inverse noise tensors n_t = q_t - p_t, each [B, l_k, C].
    src_tokens: list of K tensors [B, l_k] (long) from VAR encoder.
    """
    sos = cond_BD = model.context_embed(
        model.context_norm(
            torch.cat((label_B, torch.zeros_like(label_B)), dim=0)
        )
    )
    pos_ids_2b = torch.cat(
        (context_position_ids, torch.zeros_like(context_position_ids)), dim=0
    )
    b0 = context_mask.shape[0]
    mask_2b = torch.cat((context_mask, torch.zeros_like(context_mask)))
    mask_2b[b0:, 0] = 1

    lvl_pos = (model.lvl_embed(model.lvl_1L) + model.pos_1LC
               if model.pos_1LC is not None
               else model.lvl_embed(model.lvl_1L))

    if model.pos_start is not None:
        next_token_map = (sos.expand(2 * B, model.first_l, -1)
                          + model.pos_start.expand(2 * B, model.first_l, -1)
                          + lvl_pos[:, :model.first_l])
    else:
        next_token_map = sos.expand(2 * B, model.first_l, -1) + lvl_pos[:, :model.first_l]

    cur_L = 0
    f_hat = sos.new_zeros(B, model.Cvae, model.patch_nums[-1], model.patch_nums[-1])

    for blk in model.blocks:
        blk.attn.kv_caching(True)

    inverse_noises = []

    for si, pn in enumerate(model.patch_nums[:-1]):
        ratio = si / model.num_stages_minus_1
        cur_L += (model.context_token if si == 0 else pn * pn)

        cond_BD_or_gss = model.shared_ada_lin(cond_BD)
        x = next_token_map
        for blk in model.blocks:
            x = blk(x=x, cond_BD=cond_BD_or_gss, attn_bias=None,
                    si=si, context_position_ids=pos_ids_2b, context_mask=mask_2b)

        logits_BlV = model.get_logits(x, cond_BD)           # [2B, l, C]
        t = cfg * ratio
        logits_BlV = (1 + t) * logits_BlV[:B] - t * logits_BlV[B:]  # [B, l, C]
        if si == 0:
            logits_BlV = logits_BlV[:, [-1], :]

        # LAI → inverse noise
        r_t = src_tokens[si]                                 # [B, l_k]
        q_t = lai(r_t, logits_BlV, tau=tau)                  # [B, l_k, C]
        inverse_noises.append(q_t - logits_BlV)              # n_t

        # Teacher-forced: use GT tokens to build next_token_map
        h = model.vae_quant_proxy[0].embedding(r_t)          # [B, l_k, Cvae]
        h = h.transpose_(1, 2).reshape(B, model.Cvae, pn, pn)
        f_hat, next_token_map = model.vae_quant_proxy[0].get_next_autoregressive_input(
            si, len(model.patch_nums), f_hat, h, patch_nums=model.patch_nums)
        next_token_map = next_token_map.view(B, model.Cvae, -1).transpose(1, 2)
        next_token_map = (model.word_embed(next_token_map)
                          + lvl_pos[:, cur_L: cur_L + model.patch_nums[si + 1] ** 2])
        next_token_map = next_token_map.repeat(2, 1, 1)

    for blk in model.blocks:
        blk.attn.kv_caching(False)

    return inverse_noises


# ============================================================
# Algorithm 3 — Editing by VARIN
# ============================================================

@torch.no_grad()
def varin_edit(model, B, tgt_label_B, inverse_noises, src_tokens,
               context_position_ids, context_mask,
               start_scale=6, lam_start=1.0, cfg=3.0,
               tau=18.0, g_seed=None,
               final_stage=0, num_maskgit_iters=1):
    """
    Returns edited image [B, 3, H, W] in [0, 1].
    """
    if g_seed is not None:
        model.rng.manual_seed(g_seed)
    rng = model.rng if g_seed is not None else None

    sos = cond_BD = model.context_embed(
        model.context_norm(
            torch.cat((tgt_label_B, torch.zeros_like(tgt_label_B)), dim=0)
        )
    )
    pos_ids_2b = torch.cat(
        (context_position_ids, torch.zeros_like(context_position_ids)), dim=0
    )
    b0 = context_mask.shape[0]
    mask_2b = torch.cat((context_mask, torch.zeros_like(context_mask)))
    mask_2b[b0:, 0] = 1

    lvl_pos = (model.lvl_embed(model.lvl_1L) + model.pos_1LC
               if model.pos_1LC is not None
               else model.lvl_embed(model.lvl_1L))

    if model.pos_start is not None:
        next_token_map = (sos.expand(2 * B, model.first_l, -1)
                          + model.pos_start.expand(2 * B, model.first_l, -1)
                          + lvl_pos[:, :model.first_l])
    else:
        next_token_map = sos.expand(2 * B, model.first_l, -1) + lvl_pos[:, :model.first_l]

    cur_L = 0
    f_hat = sos.new_zeros(B, model.Cvae, model.patch_nums[-1], model.patch_nums[-1])
    K = len(model.patch_nums)
    total_edit_scales = max((K - 1) - start_scale, 1)

    for blk in model.blocks:
        blk.attn.kv_caching(True)

    for si, pn in enumerate(model.patch_nums[:-1]):
        ratio = si / model.num_stages_minus_1
        cur_L += (model.context_token if si == 0 else pn * pn)

        cond_BD_or_gss = model.shared_ada_lin(cond_BD)
        x = next_token_map
        for blk in model.blocks:
            x = blk(x=x, cond_BD=cond_BD_or_gss, attn_bias=None,
                    si=si, context_position_ids=pos_ids_2b, context_mask=mask_2b)

        if si == model.num_stages_minus_1:
            last_layer_cond = x

        logits_BlV = model.get_logits(x, cond_BD)
        t = cfg * ratio
        logits_BlV = (1 + t) * logits_BlV[:B] - t * logits_BlV[B:]
        if si == 0:
            logits_BlV = logits_BlV[:, [-1], :]

        if si < start_scale:
            # ---- prefix: keep source tokens unchanged ----
            idx_Bl = src_tokens[si]
        else:
            # ---- editing: VARIN interpolation (Algorithm 3 line 6) ----
            lam = lam_start * max(1.0 - (si - start_scale) / total_edit_scales, 0.0)
            g   = sample_gumbel(logits_BlV.shape, logits_BlV.device, logits_BlV.dtype)
            n_t = inverse_noises[si] if si < len(inverse_noises) else torch.zeros_like(logits_BlV)
            q_t = logits_BlV + (1.0 - lam) * g + lam * n_t
            idx_Bl = q_t.argmax(dim=-1)

        h = model.vae_quant_proxy[0].embedding(idx_Bl)
        h = h.transpose_(1, 2).reshape(B, model.Cvae, pn, pn)
        f_hat, next_token_map = model.vae_quant_proxy[0].get_next_autoregressive_input(
            si, K, f_hat, h, patch_nums=model.patch_nums)
        next_token_map = next_token_map.view(B, model.Cvae, -1).transpose(1, 2)
        next_token_map = (model.word_embed(next_token_map)
                          + lvl_pos[:, cur_L: cur_L + model.patch_nums[si + 1] ** 2])
        next_token_map = next_token_map.repeat(2, 1, 1)

    # ---- last scale: MaskGiT ----
    si    = K - 1
    ratio = si / model.num_stages_minus_1
    mask   = torch.ones(B, model.last_level_pns, device=sos.device)
    tokens = torch.zeros(B, model.last_level_pns, model.Cvae, device=sos.device)
    orders = model.sample_orders(B)

    for step in range(num_maskgit_iters):
        mask_ratio = np.cos(math.pi / 2.0 * (step + 1) / num_maskgit_iters)
        mask_len   = torch.Tensor([np.floor(model.last_level_pns * mask_ratio)]).to(sos.device)
        mask_len   = torch.maximum(
            torch.ones(1, device=sos.device),
            torch.minimum(mask.sum(dim=-1, keepdim=True) - 1, mask_len),
        )
        mask_next    = mask_by_order(mask_len[0], orders, B, model.last_level_pns)
        mask_to_pred = (mask[:B].bool() if step >= num_maskgit_iters - 1
                        else torch.logical_xor(mask[:B].bool(), mask_next.bool()))
        mask = mask_next

        cur_mask = torch.cat([mask_to_pred, mask_to_pred], dim=0).nonzero(as_tuple=True)
        x = next_token_map[cur_mask].reshape(2 * B, -1, model.C)

        cond_BD_or_gss = model.shared_ada_lin(cond_BD)
        for blk in model.blocks:
            x = blk(x=x, cond_BD=cond_BD_or_gss, attn_bias=None,
                    si=K - 1, m_maskgit=cur_mask,
                    context_position_ids=pos_ids_2b, context_mask=mask_2b)

        last_layer_cond = x
        logits_BlV = model.get_logits(x, cond_BD)
        t = cfg * ratio
        logits_BlV = (1 + t) * logits_BlV[:B] - t * logits_BlV[B:]

        idx_Bl = sample_with_top_k_top_p_(
            logits_BlV, rng=rng, top_k=300, top_p=0.0, num_samples=1
        )[:, :, 0]
        h_BChw = model.vae_quant_proxy[0].embedding(idx_Bl)

        if final_stage == 0:
            disc_cond = model.word_embed(model.vae_quant_proxy[0].embedding(idx_Bl))
            disc_cond = torch.cat([disc_cond, disc_cond], dim=0)
            last_stage_cond = model.decoder_norm(last_layer_cond + disc_cond)
            bs, seq_len, _ = last_stage_cond.shape
            h_diff = model.diffloss.sample(
                z=last_stage_cond.reshape(bs * seq_len, -1), temperature=1.0, cfg=t
            ).reshape(bs, seq_len, -1)
            h_diff, _ = h_diff.chunk(2, dim=0)
            tokens[mask_to_pred] = (h_BChw + h_diff).reshape(-1, model.Cvae)
        else:
            tokens[mask_to_pred] = h_BChw.reshape(-1, model.Cvae)

    h_final = tokens.transpose(1, 2).reshape(
        B, model.Cvae, model.patch_nums[-1], model.patch_nums[-1])
    f_hat += h_final

    for blk in model.blocks:
        blk.attn.kv_caching(False)

    return model.vae_proxy[0].fhat_to_img(f_hat).add_(1).mul_(0.5)


# ============================================================
# Sampling helpers (inlined to avoid import issues)
# ============================================================

def sample_with_top_k_top_p_(logits_BlV, top_k=0, top_p=0.0, rng=None, num_samples=1):
    B, l, V = logits_BlV.shape
    if top_k > 0:
        idx_to_remove = logits_BlV < logits_BlV.topk(
            top_k, largest=True, sorted=False, dim=-1
        )[0].amin(dim=-1, keepdim=True)
        logits_BlV.masked_fill_(idx_to_remove, -torch.inf)
    if top_p > 0:
        sorted_logits, sorted_idx = logits_BlV.sort(dim=-1, descending=False)
        sorted_idx_to_remove = sorted_logits.softmax(dim=-1).cumsum_(dim=-1) <= (1 - top_p)
        sorted_idx_to_remove[..., -1:] = False
        logits_BlV.masked_fill_(
            sorted_idx_to_remove.scatter(sorted_idx.ndim - 1, sorted_idx, sorted_idx_to_remove),
            -torch.inf,
        )
    replacement = num_samples >= 0
    num_samples = abs(num_samples)
    return torch.multinomial(
        logits_BlV.softmax(dim=-1).view(-1, V),
        num_samples=num_samples,
        replacement=replacement,
        generator=rng,
    ).view(B, l, num_samples)


def mask_by_order(mask_len, order, bsz, seq_len):
    masking = torch.zeros(bsz, seq_len).cuda()
    masking = torch.scatter(
        masking, dim=-1,
        index=order[:, :mask_len.long()],
        src=torch.ones(bsz, seq_len).cuda(),
    ).bool()
    return masking


# ============================================================
# Save helper
# ============================================================
