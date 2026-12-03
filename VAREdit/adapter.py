from types import SimpleNamespace
import numpy as np
from PIL import Image
from tools import run_infinity_batch as original


def modelargs(weights):
    return SimpleNamespace(
        pn="0.25M",
        model_path=str(weights / "8B-512.pth"),
        vae_path=str(weights / "infinity_vae_d56_f8_14_patchify.pth"),
        text_encoder_ckpt=str(weights / "flan-t5-xl"),
        cfg_insertion_layer=0,
        vae_type=14,
        add_lvl_embeding_only_first_block=1,
        use_bit_label=1,
        model_type="infinity_8b",
        rope2d_each_sa_layer=1,
        rope2d_normalized_by_hw=2,
        use_scale_schedule_embedding=0,
        sampling_per_bits=1,
        text_channels=2048,
        apply_spatial_patchify=1,
        h_div_w_template=1.0,
        use_flex_attn=0,
        cache_dir="/dev/shm",
        checkpoint_type="torch",
        seed=42,
        bf16=1,
        enable_positive_prompt=0,
        enable_model_cache=False,
    )


def edit(weights, tensor, case, seed):
    from infinity.utils.dynamic_resolution import (
        dynamic_resolution_h_w,
        h_div_w_templates,
    )

    if case["method"] == "varedit":
        from tools import run_infinity as runtime
    else:
        runtime = original
    a = modelargs(weights)
    tokenizer, encoder = runtime.load_tokenizer(a.text_encoder_ckpt)
    vae = runtime.load_visual_tokenizer(a)
    model = runtime.load_transformer(vae, a)
    template = h_div_w_templates[np.argmin(abs(h_div_w_templates - 1))]
    schedule = [
        (1, h, w) for _, h, w in dynamic_resolution_h_w[template][a.pn]["scales"]
    ]
    if case["method"] == "varedit":
        image = runtime.gen_one_img(model, vae, tokenizer, encoder, case["instruction"], tensor,
                                    cfg_list=4.0, tau_list=0.5, scale_schedule=schedule,
                                    cfg_insertion_layer=[0], vae_type=14, g_seed=seed, gt_leak=0,
                                    sampling_per_bits=1, apply_spatial_patchify=1)
        return Image.fromarray(image.flip(-1).cpu().numpy())
    values = original.gen_one_img_with_recon(
        model,
        vae,
        tokenizer,
        encoder,
        case["instruction"],
        tensor,
        cfg_list=3.0,
        tau_list=0.01,
        scale_schedule=schedule,
        cfg_insertion_layer=[0],
        vae_type=14,
        g_seed=seed,
        gt_leak=0,
        sampling_per_bits=1,
        enable_positive_prompt=0,
        apply_spatial_patchify=1,
        base_threshold=1.5,
        neighbor_kernel=5,
        sub_threshold=0.10,
    )
    return Image.fromarray(values[2])
