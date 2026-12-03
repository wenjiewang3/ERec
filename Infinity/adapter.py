from types import SimpleNamespace
import numpy as np
from PIL import Image
from tools import run_erec as original


def modelargs(weights):
    return SimpleNamespace(
        pn="1M",
        model_path=str(weights / "infinity_2b_reg.pth"),
        vae_path=str(weights / "infinity_vae_d32reg.pth"),
        text_encoder_ckpt=str(weights / "flan-t5-xl"),
        cfg_insertion_layer=0,
        vae_type=32,
        add_lvl_embeding_only_first_block=1,
        use_bit_label=1,
        model_type="infinity_2b",
        rope2d_each_sa_layer=1,
        rope2d_normalized_by_hw=2,
        use_scale_schedule_embedding=0,
        sampling_per_bits=1,
        text_channels=2048,
        apply_spatial_patchify=0,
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

    a = modelargs(weights)
    tokenizer, encoder = original.load_tokenizer(a.text_encoder_ckpt)
    vae = original.load_visual_tokenizer(a)
    model = original.load_transformer(vae, a)
    template = h_div_w_templates[np.argmin(abs(h_div_w_templates - 1))]
    schedule = [
        (1, h, w) for _, h, w in dynamic_resolution_h_w[template][a.pn]["scales"]
    ]
    image = original.erec_one_img(
        1024,
        model,
        vae,
        tokenizer,
        encoder,
        dict(
            source_imgs_path=tensor,
            source_prompt=case["source_prompt"],
            target_prompt=case["target_prompt"],
        ),
        cfg_list=3.0,
        tau_list=0.5,
        top_k=900,
        top_p=0.97,
        cfg_sc=3,
        cfg_insertion_layer=[0],
        vae_type=32,
        gt_leak=3,
        g_seed=seed,
        sampling_per_bits=1,
        enable_positive_prompt=0,
        apply_spatial_patchify=0,
        scale_schedule=schedule,
        tau_low=0.0,
        tau_high=4.25,
        ind_sample=False,
    )[0][1]
    return Image.fromarray(image.flip(-1).cpu().numpy())
