import torch
from models.pipeline_erec import SwittiPipelineERec


def edit(weights, tensor, case, seed):
    pipeline = SwittiPipelineERec
    pipeline.vae_path = str(weights / "vae")
    pipeline.text_encoder_path = str(weights / "clip")
    pipeline.text_encoder_2_path = str(weights / "bigg")
    model = pipeline.from_pretrained(
        str(weights / "switti"), torch_dtype=torch.float32, reso=512
    )
    images, _ = model(
        dict(
            pixel_values=tensor.unsqueeze(0).cuda(),
            source_prompt=[case["source_prompt"]],
            target_prompt=[case["target_prompt"]],
        ),
        seed=seed,
        cfg=6.0,
        gt_leak=4,
        ind_sample=True,
        turn_on_cfg_start_si=2,
        turn_off_cfg_start_si=8,
        last_scale_temp=0.1,
        tau_online=0.55,
        tau_low=4.8,
    )
    return images[0]
