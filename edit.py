"""Edit one RGB image with a prepared ERec backbone."""

import argparse
from pathlib import Path
import random
import sys

MODELS = {
    "EditAR": (512, 83),
    "VAREdit": (512, 42),
    "Infinity": (1024, 42),
    "HART": (1024, 42),
    "Switti": (512, 42),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", choices=MODELS)
    parser.add_argument(
        "--repo", required=True, type=Path, help="Prepared backbone checkout"
    )
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--instruction")
    parser.add_argument("--source-prompt")
    parser.add_argument("--target-prompt")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--method", default="erec", type=str.lower,
                        choices=["erec", "editar", "varedit", "aredit", "savaredit", "varin"])
    args = parser.parse_args()
    backbones = {"editar": "EditAR", "varedit": "VAREdit", "aredit": "Infinity",
                 "savaredit": "Infinity", "varin": "HART"}
    if args.method != "erec" and backbones[args.method] != args.backbone:
        parser.error(f"--method {args.method} requires backbone {backbones[args.method]}")
    if args.backbone in ("EditAR", "VAREdit"):
        if not args.instruction:
            parser.error("Supply --instruction for this editor.")
    elif not (args.source_prompt and args.target_prompt):
        parser.error("Supply both --source-prompt and --target-prompt for this editor.")
    if not (args.repo / "adapter.py").is_file():
        parser.error("Prepare the backbone checkout as described in README.md.")
    if not args.weights.is_dir() or not args.image.is_file():
        parser.error("Check --weights and --image.")
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from torchvision.transforms.functional import to_tensor

    if not torch.cuda.is_available():
        parser.error("This implementation requires CUDA.")
    sys.path.insert(0, str(args.repo.resolve()))
    from adapter import edit

    size, default_seed = MODELS[args.backbone]
    seed = default_seed if args.seed is None else args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    with Image.open(args.image) as image:
        resampling = (
            Image.Resampling.BICUBIC
            if args.backbone == "Switti"
            else Image.Resampling.LANCZOS
        )
        rgb = ImageOps.fit(image.convert("RGB"), (size, size), method=resampling)
        tensor = to_tensor(rgb).mul(2).sub(1)
    with torch.inference_mode(args.method != "savaredit"):
        result = edit(args.weights.resolve(), tensor, vars(args), seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output, format="PNG")


if __name__ == "__main__":
    main()
