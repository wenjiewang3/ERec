import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity
from torchvision.transforms.functional import to_pil_image
from transformers import CLIPModel, CLIPProcessor
from savaredit import SAVAREdit, Settings


def run(weights, model, vae, encoder, tokenizer, schedule, tensor, case, seed):
    settings = Settings(seed=seed, tau_coarse=0.025, tau_fine=0.20)
    editor = SAVAREdit(model, vae, encoder, tokenizer, settings=settings)
    clip = CLIPModel.from_pretrained(weights / "clip-vit-large-patch14").cuda().eval()
    processor = CLIPProcessor.from_pretrained(weights / "clip-vit-large-patch14")
    source = to_pil_image((tensor + 1) / 2).resize((512, 512), Image.Resampling.BILINEAR)
    source_reward = np.asarray(source, dtype=np.float32) / 255
    target_prompt = case["target_prompt"]
    with torch.no_grad():
        text = processor(text=[target_prompt], return_tensors="pt", padding=True, truncation=True).to("cuda:0")
        text_feature = clip.get_text_features(**text)
        if not isinstance(text_feature, torch.Tensor): text_feature = text_feature.pooler_output
        text_feature = F.normalize(text_feature.float(), dim=-1)
    def reward_fn(generated):
        rgb = (generated.detach().float().cpu()[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
        reward_image = Image.fromarray(rgb).resize((512, 512), Image.Resampling.BILINEAR)
        with torch.no_grad():
            inputs = processor(images=reward_image, return_tensors="pt").to("cuda:0")
            image_feature = clip.get_image_features(**inputs)
            if not isinstance(image_feature, torch.Tensor): image_feature = image_feature.pooler_output
            cosine = (F.normalize(image_feature.float(), dim=-1) * text_feature).sum().item()
        ssim = structural_similarity(source_reward, np.asarray(reward_image, dtype=np.float32) / 255,
            channel_axis=2, data_range=1, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
        result = settings.lambda_clip * cosine + settings.lambda_ssim * float(ssim)
        return result
    edited, _ = editor.edit_image(tensor.unsqueeze(0).cuda(), case["source_prompt"],
                                  target_prompt, schedule=schedule, reward_fn=reward_fn)
    return to_pil_image(edited[0].detach().float().cpu().clamp(0, 1))
