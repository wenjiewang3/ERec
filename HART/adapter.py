import torch
from torchvision.transforms import ToPILImage


def edit(weights, tensor, case, seed):
    from transformers import AutoModel, AutoTokenizer
    from hart.modules.models.transformer import HARTForT2I
    from hart.utils import encode_prompts, llm_system_prompt

    model_path = weights / "hart-0.7b-1024px/llm"
    text_path = weights / "Qwen2-VL-1.5B-Instruct"
    model = AutoModel.from_pretrained(str(model_path)).eval()
    state = torch.load(
        model_path / "ema_model.bin", map_location="cpu", weights_only=False
    )
    model.load_state_dict(state, strict=True)
    del state
    model = model.cuda()
    tokenizer = AutoTokenizer.from_pretrained(str(text_path))
    encoder = AutoModel.from_pretrained(str(text_path)).cuda().eval()

    def encode(prompts):
        return encode_prompts(prompts, encoder, tokenizer, 300, llm_system_prompt, True)

    source = tensor.unsqueeze(0).cuda()
    # HART's VAE must stay outside FP16 autocast.
    mixed = model.vae_proxy[0].img_to_idxBl_and_frest(source)
    tokens = mixed[:-1]
    with torch.autocast("cuda", dtype=torch.float16):
        if case["method"] == "varin":
            from varin import varin_inversion, varin_edit

            _, sm, sp, sc = encode([case["source_prompt"]])
            _, tm, tp, tc = encode([case["target_prompt"]])
            noises = varin_inversion(model, 1, tokens, sc, sp, sm, tau=18, cfg=4.5)
            image = varin_edit(model, 1, tc, noises, tokens, tp, tm, start_scale=6,
                               cfg=4.5, tau=18, g_seed=seed)
            return ToPILImage()(image[0].float().clamp(0, 1).cpu())
        _, mask, pos, ctx = encode([case["source_prompt"], case["target_prompt"]])
        image, _ = model.autoregressive_infer_cfg_erec_quantile(
            B=2,
            label_B=ctx,
            context_position_ids=pos,
            context_mask=mask,
            cfg=4.5,
            g_seed=seed,
            more_smooth=False,
            gt_tokens=torch.cat(tokens, 1).repeat(2, 1),
            gt_leak=6,
            gt_last_feature=mixed[-1].repeat(2, 1, 1),
            ind_sample=False,
            tau_low=0.10,
            tau_high=1.0,
            source_img=source,
            pixel_aligned=False,
            edit_type="unknown",
        )
        return ToPILImage()(image[1].float().clamp(0, 1).cpu())
