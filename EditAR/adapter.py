import json
from types import SimpleNamespace
import torch
from torchvision.transforms import ToPILImage


def load_models(args, precision):
    from tokenizer.tokenizer_image.vq_model import VQ_models

    vq = (
        VQ_models["VQ-16"](codebook_size=16384, codebook_embed_dim=8)
        .to(args.device)
        .eval()
    )
    ckpt = torch.load(args.vq_ckpt, map_location="cpu", weights_only=False)
    vq.load_state_dict(ckpt["model"])
    del ckpt

    # Release inference entrypoint disables weight initialization before loading.
    setattr(torch.nn.Linear, "reset_parameters", lambda self: None)
    setattr(torch.nn.LayerNorm, "reset_parameters", lambda self: None)
    from autoregressive.models.gpt_edit import GPT_models
    from language.t5 import T5Embedder

    gpt = (
        GPT_models["GPT-XL"](
            vocab_size=16384,
            block_size=1024,
            num_classes=1000,
            cls_token_num=120,
            model_type="edit",
            model_mode="joint_cls_emb",
            resid_dropout_p=0.1,
            ffn_dropout_p=0.1,
            token_dropout_p=0.1,
            distill_mode=None,
        )
        .to(device=args.device, dtype=precision)
        .eval()
    )
    ckpt = torch.load(args.gpt_ckpt, map_location="cpu", weights_only=False)
    weight = next(
        (ckpt[key] for key in ("model", "module", "state_dict") if key in ckpt), None
    )
    if weight is None:
        raise RuntimeError("Invalid GPT checkpoint: missing model/module/state_dict")
    incompatible = gpt.load_state_dict(weight, strict=False)
    load_report = {
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
    }
    print("CHECKPOINT_LOAD " + json.dumps(load_report), flush=True)
    if any(key.endswith(("weight", "bias")) for key in incompatible.missing_keys):
        raise RuntimeError(
            "Checkpoint missing learned parameters; refusing random weights"
        )
    del ckpt, weight
    t5 = T5Embedder(
        device=args.device,
        local_cache=True,
        cache_dir=args.t5_path,
        dir_or_name="flan-t5-xl",
        torch_dtype=precision,
        model_max_length=120,
    )
    rec = t5.tokenizer(
        args.recon_prompt,
        max_length=120,
        padding="max_length",
        truncation=True,
        return_attention_mask=True,
        add_special_tokens=True,
        return_tensors="pt",
    )
    rec_emb = t5.model(
        input_ids=rec["input_ids"].to(args.device),
        attention_mask=rec["attention_mask"].to(args.device),
    )["last_hidden_state"].detach()
    return vq, gpt, t5, rec_emb, load_report


def edit(weights, tensor, case, seed):
    a = SimpleNamespace(
        device="cuda",
        vq_ckpt=weights / "vq_ds16_t2i.pt",
        gpt_ckpt=weights / "editar_release.pt",
        t5_path=str(weights),
        recon_prompt="reconstruct the image without any change",
    )
    models = load_models(a, torch.bfloat16)
    from generate_shared_frozen import generate_ERec
    from post_refinement_frozen import PostRefinement2_step
    from residual_alignment_frozen import apply_vq_residuals_on_bg

    vq, gpt, t5, _, report = models
    # Reconstruction prompt is encoded per edit to include its recurring cost.
    source = tensor.unsqueeze(0).cuda()
    _, _, [_, _, tokens] = vq.encode(source)
    tokens = tokens.reshape(1, -1)
    text = t5.tokenizer(
        case["instruction"],
        max_length=120,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    emb = t5.model(
        input_ids=text["input_ids"].cuda(), attention_mask=text["attention_mask"].cuda()
    )["last_hidden_state"].detach()
    mode = torch.ones(1, device="cuda", dtype=torch.long)
    if case["method"] == "editar":
        from autoregressive.models.generate_edit import generate

        ids = generate(gpt, emb, tokens, mode, 1024, cfg_scale=3.0, top_k=2048)
        image = vq.decode_code(ids, [1, 8, 32, 32])
        return ToPILImage()(((image[0].float().cpu() + 1) / 2).clamp(0, 1))
    text = t5.tokenizer(
        a.recon_prompt,
        max_length=120,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    rec_emb = t5.model(
        input_ids=text["input_ids"].cuda(), attention_mask=text["attention_mask"].cuda()
    )["last_hidden_state"].detach()
    pred, rec, npred, nrec, js = generate_ERec(
        gpt,
        seed,
        emb,
        rec_emb,
        tokens,
        mode,
        1024,
        cfg_scale=3.0,
        cfg_enhanced=6.0,
        top_k=2048,
        js_high_threshold=0.7,
        enable_online_enhanced_cfg=True,
        top_p=1.0,
    )
    arm = PostRefinement2_step(
        pred,
        rec,
        tokens,
        torch.stack(npred, 1),
        torch.stack(nrec, 1),
        torch.stack(js, 1),
        q_js_hi=0.7,
        neigh_kernel=5,
    )["final"]
    result = apply_vq_residuals_on_bg(
        vq.decode_code(arm["refined"], [1, 8, 32, 32]),
        source - vq.decode_code(tokens, [1, 8, 32, 32]),
        arm["bg_mask"],
    )
    return ToPILImage()(((result[0].float().cpu() + 1) / 2).clamp(0, 1))
