# ERec: Editing by Reconstruction

Single-image inference for reconstruction-guided editing with **EditAR, VAREdit, Infinity, HART, and Switti**. Each named directory contains the ERec-specific code and the model files it modifies. The remaining architecture and CUDA dependencies come from the corresponding public backbone. Each run writes one RGB PNG.

The adapter defaults below are single-image inference settings. To reproduce a paper result, use the configuration reported for that experiment.

## Prepare a backbone

Use a fresh checkout and install its official inference environment, including its CUDA extensions. Use Python 3.10 or later and a CUDA GPU supporting the selected backbone's precision. Install the overlay into that checkout. Keep Infinity and VAREdit in separate checkouts because both use the Python package name `infinity`.

From the repository root, for example:

```sh
git clone https://github.com/FoundationVision/Infinity.git backbones/Infinity
# Follow the Infinity installation instructions in this checkout.
cp -R Infinity/. backbones/Infinity/
python edit.py Infinity --repo backbones/Infinity --weights weights/Infinity \
  --image source.png --source-prompt "a black bicycle against a wall" \
  --target-prompt "a red bicycle against a wall" --output edited.png
```

For any other method, copy its named directory into its own fresh checkout in the same way. Always invoke the repository's top-level `edit.py` from the appropriate backbone environment. `--weights` points to the parent directory of the files listed below. Hugging Face model directories include their configuration, tokenizer files where applicable, and weights.

| Method | Upstream code / installation | Contents of its weights directory |
|---|---|---|
| EditAR | [EditAR project](https://jitengmu.github.io/EditAR/) | `editar_release.pt`, `vq_ds16_t2i.pt`, `flan-t5-xl/` |
| VAREdit | [HiDream-ai/VAREdit](https://github.com/HiDream-ai/VAREdit) | `8B-512.pth`, `infinity_vae_d56_f8_14_patchify.pth`, `flan-t5-xl/` |
| Infinity | [FoundationVision/Infinity](https://github.com/FoundationVision/Infinity) | `infinity_2b_reg.pth`, `infinity_vae_d32reg.pth`, `flan-t5-xl/` |
| HART | [mit-han-lab/hart](https://github.com/mit-han-lab/hart) | Official `hart-0.7b-1024px/` directory with sibling `llm/` and `tokenizer/`, including `llm/ema_model.bin`; `Qwen2-VL-1.5B-Instruct/` |
| Switti | [Switti project](https://yandex-research.github.io/switti/) | Local snapshots named `switti/` (yresearch/Switti), `vae/` (yresearch/VQVAE-Switti), `clip/` (openai/clip-vit-large-patch14), and `bigg/` (laion/CLIP-ViT-bigG-14-laion2B-39B-b160k) |

### Environment by backbone

Prepare a separate Linux/CUDA environment for each checkout. The versions below come from the upstream setup instructions and are starting points for this overlay. A clean GPU installation of each combination has yet to be tested with this archive.

| Backbone | Environment and installation, from the backbone checkout |
|---|---|
| EditAR | Python 3.10, PyTorch 2.2.1, CUDA 12.1 toolchain. In the activated environment install CUDA NVCC 12.1 and run `python -m pip install -r requirements.txt` as in upstream `install.sh`. |
| VAREdit | Use Python 3.10 with a CUDA-enabled PyTorch build. Run `python -m pip install -r requirements.txt`, then install `flash_attn` built for that PyTorch/CUDA combination. |
| Infinity | Install CUDA-enabled PyTorch and `python -m pip install -r requirements.txt`. Upstream documents PyTorch 2.5.1+ for FlexAttention. This adapter sets `use_flex_attn=0`; the included attention module still imports `flash_attn`. |
| HART | Python 3.10. Install the NVIDIA CUDA toolkit, run `python -m pip install -e .`, then run `python setup.py install` from `hart/kernels/` in the same environment. |
| Switti | Python 3.11, PyTorch 2.4.1, torchvision 0.19.1, torchaudio 2.4.1 and pytorch-cuda 12.4. Install the checkout's `requirements.txt`. NVIDIA Apex is optional. |

### Checkpoint sources

Use the destination names in the table above. For encoder and Hugging Face model directories, retain the full snapshot layout, including config files, shards and tokenizer assets. The command-line argument points at the method-specific parent, e.g. `--weights weights/EditAR`.

- **EditAR** — [editing checkpoint](https://huggingface.co/datasets/JitengMu/CVPR2025_EditAR_release), [VQ checkpoint](https://huggingface.co/peizesun/llamagen_t2i/resolve/main/vq_ds16_t2i.pt), [FLAN-T5-XL](https://huggingface.co/google/flan-t5-xl).
- **VAREdit** — [VAREdit transformer and patchified VAE](https://huggingface.co/HiDream-ai/VAREdit), [FLAN-T5-XL](https://huggingface.co/google/flan-t5-xl). Select the 8B **512** checkpoint.
- **Infinity** — [2B transformer](https://huggingface.co/FoundationVision/infinity/blob/main/infinity_2b_reg.pth), [32-bit regularized VAE](https://huggingface.co/FoundationVision/Infinity/blob/main/infinity_vae_d32reg.pth), [FLAN-T5-XL](https://huggingface.co/google/flan-t5-xl).
- **HART** — [generator, EMA and tokenizer](https://huggingface.co/mit-han-lab/hart-0.7b-1024px), [text encoder](https://huggingface.co/mit-han-lab/Qwen2-VL-1.5B-Instruct).
- **Switti** — [generator](https://huggingface.co/yresearch/Switti), [VAE](https://huggingface.co/yresearch/VQVAE-Switti), [CLIP-L](https://huggingface.co/openai/clip-vit-large-patch14), [CLIP-bigG](https://huggingface.co/laion/CLIP-ViT-bigG-14-laion2B-39B-b160k).

## Inputs and settings

**Instruction-based editors** take the source image and an editing instruction. For example, after preparing EditAR:

```sh
python edit.py EditAR --repo backbones/EditAR --weights weights/EditAR \
  --image source.png --instruction "Change the bicycle from black to red." --output edited.png
```

**Infinity, HART and Switti** take a source caption and a target caption, as in the first example. Captions describe the scenes before and after the edit. All five methods accept an optional integer `--seed`. The input is converted to RGB and center-cropped to a square. The PNG is saved at the adapter's output resolution. No input mask or dataset manifest is needed.

| Method | Input | Default seed | Settings in the single-image adapter |
|---|---|---:|---|
| EditAR | 512 px | 83 | GPT-XL, coupled sampling, top-k 2048, CFG 3, JS threshold 0.7, refinement kernel 5 |
| VAREdit | 512 px | 42 | 8B model, CFG 3, temperature 0.01, online threshold 0.10, final threshold 1.5, kernel 5, pixel-aligned output |
| Infinity | 1024 px | 42 | 2B model, coupled sampling, three anchored scales, online threshold 0, final threshold 4.25 |
| HART | 1024 px | 42 | 0.7B EMA, CFG 4.5, six anchored scales, coupled sampling, online threshold 0.10, final threshold 1.0 |
| Switti | 512 px | 42 | CFG 6, four anchored scales, independent sampling, online threshold 0.55, final threshold 4.8 |

These are concrete inference configurations. Benchmark sweeps and dataset-specific comparison settings are outside this package. To inspect or change a setting, start at the corresponding `adapter.py`.

## Where to read the algorithm

- **EditAR** — `generate_shared_frozen.py` generates paired token histories; `post_refinement_frozen.py` and `residual_alignment_frozen.py` restore the background.
- **VAREdit** — `infinity/models/infinity_rec_trick.py` implements paired editing and reconstruction; `PostRefinement.py` in the same directory constructs the restoration mask.
- **Infinity** — `autoregressive_infer_cfg_erec_trio` in `infinity/models/infinity.py` handles scale-wise sampling and final restoration.
- **HART** — `autoregressive_infer_cfg_erec_quantile` in `hart/modules/models/transformer/hart_transformer_t2i.py` implements ERec with HART's discrete and continuous stages.
- **Switti** — `models/pipeline_erec.py` implements paired caption conditioning, per-scale discrepancy, and restoration.

Backbone license notices are included in `licenses/`. Obtain checkpoints from their respective projects under their model terms.
