# [AAAI 2027] AffectDelta: Beyond Emotion Labels for Image Editing

**Xingzu Zhan, Lin Gu, Ruogu Fang**  
**AAAI 2027** · [arXiv:2609.02616](https://arxiv.org/abs/2609.02616)

[Paper](https://arxiv.org/abs/2609.02616) · [Code](https://github.com/XingzuZhan/AffectDelta) · [Dataset & checkpoints](https://huggingface.co/datasets/Zxzgogogo/AffectDelta_AffectPair-249k) · [Source ZIP](releases/AffectDelta_release_20261201.zip?raw=true) · [MIT license](LICENSE)

Official PyTorch implementation of **AffectDelta**. Our paper formulates emotion-driven image editing as a transition between full distributions over eight emotions. A frozen Emotion Distribution Predictor estimates the source state, and the requested change guides a diffusion editor to modify emotion-relevant visual cues while preserving scene content. AffectPair-249K provides paired images and emotion distributions for training.

![AffectDelta overview: distribution-based emotion editing and continuous emotion-strength control](docs/figures/affectdelta-overview.jpg)

*Figure 1 from [our paper](https://arxiv.org/pdf/2609.02616v1#page=1): motivation, conceptual comparison, and continuous emotion-strength control. Figure by Xingzu Zhan, Lin Gu, and Ruogu Fang, reproduced under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

## Source Release

This repository publishes the corrected **December 2, 2026** source package. The original archive retains its build name, `AffectDelta_release_20261201.zip`. The Python code, dependencies, examples, and license files match that archive; this repository adds GitHub usage instructions and the downloadable archive.

- [Download the original corrected ZIP](releases/AffectDelta_release_20261201.zip?raw=true)

## Repository Structure

- `affectdelta/` — Core modules: `InstructPix2Pix` (`diffusers` VAE/UNet/DDIM wrapper), 24-D `EmoConditionEncoder`, ResNet-18 emotion distribution predictor (EDP) loader, and deterministic seeding utilities.
- `train.py` — Single-GPU and multi-GPU (`torchrun` DDP) training on paired WebDataset-style tar shards.
- `infer.py` — Resumable single-pass DDIM inference with continuous target emotion distributions.
- `eval.py` — Resumable evaluation supporting both the ResNet-18 EDP and zero-shot CLIP-8 backends, plus CLIP-I, LPIPS-Alex, SSIM, and PSNR.
- `scripts/download_assets.py` — Downloads public base models (`timbrooks/instruct-pix2pix`, `CompVis/stable-diffusion-v1-4` scheduler, `openai/clip-vit-large-patch14`, and Torchvision AlexNet) into local caches.
- `scripts/prepare_test_data.py` — Extracts the complete published test split and creates the CSV used by inference and evaluation.
- `examples/` — Minimal synthetic CSV and 224x224 RGB images illustrating the input schema.

## Installation

Use Linux and an NVIDIA CUDA GPU for training and inference. Start by cloning this repository, or extract the source ZIP and enter its top-level directory:

```bash
git clone https://github.com/XingzuZhan/AffectDelta.git
cd AffectDelta
```

Run the commands below from the repository root.

**Option A: Standard installation (Python >= 3.10)**

Install PyTorch matching your system CUDA version, then install direct dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_assets.py --torch-home assets/torch
```

**Option B: Exact verified lockfile (Linux x86_64, Python 3.13, CUDA 13.0)**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python scripts/download_assets.py --torch-home assets/torch
```

Exact package and runtime metadata for the verified environment are recorded in `environment.json`. After running `scripts/download_assets.py`, `train.py`, `infer.py`, and `eval.py` operate offline from local caches by default (pass `--allow-model-download` to permit online fetching).

## Pretrained Weights & Dataset

The **dataset and pretrained checkpoints** are hosted together on Hugging Face:
[Zxzgogogo/AffectDelta_AffectPair-249k](https://huggingface.co/datasets/Zxzgogogo/AffectDelta_AffectPair-249k).

Download the matched step-100000 UNet and emotion encoder, plus the EDP, into this code directory:

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Zxzgogogo/AffectDelta_AffectPair-249k", repo_type="dataset", revision="9237b02d1fe51589a41912e61aea2d10ba14d575", allow_patterns=["checkpoints/*"], local_dir=".")'
```

The [checkpoint directory](https://huggingface.co/datasets/Zxzgogogo/AffectDelta_AffectPair-249k/tree/9237b02d1fe51589a41912e61aea2d10ba14d575/checkpoints) contains:

```text
checkpoints/
  epoch040_step0100000_unet.pt
  epoch040_step0100000_emoenc.pt
  emo_predictor_finetuned_emoeditor_order_lmdb.pt
```

The published data contains **243,864 training pairs** and **4,977 test pairs**. Weights and image data are downloaded from Hugging Face; the Git repository contains code and small synthetic schema examples.

The EDP is used for source emotion prediction, the training emotion loss, and EDP-based evaluation. The base diffusion models are downloaded separately by `scripts/download_assets.py`.

## Inference

To run on the published test split, download and extract it without resizing or re-encoding images:

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Zxzgogogo/AffectDelta_AffectPair-249k", repo_type="dataset", revision="9237b02d1fe51589a41912e61aea2d10ba14d575", allow_patterns=["data/test/*", "annotations/test.csv"], local_dir="data/AffectPair")'
python scripts/prepare_test_data.py \
  --dataset-root data/AffectPair \
  --output-dir data/test
```

The output directory must be empty. Use `data/test/emotions.csv` as `--emotions-csv` in both commands below. All test pairs are retained in their annotation order; `sample_index` is their zero-based row number. Extraction requires additional disk space for both images of every test pair.

For custom inputs, prepare an input CSV following `examples/emotions.csv`. Image paths may be absolute or relative to the CSV directory. Required columns for inference are `sample_index`, `key`, `source_file`, `target_emotion`, `edit_text`, and the eight `target_<emotion>_probability` columns in fixed class order:

```text
amusement, anger, awe, contentment, disgust, excitement, fear, sadness
```

`key` and non-negative `sample_index` values must be unique, and `target_emotion` must match the argmax of the target distribution. Each row is deterministically seeded with `seed_base + sample_index` (`edit_text` is recorded as metadata only; conditioning uses the continuous emotion distributions).

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py \
  --emotions-csv examples/emotions.csv \
  --checkpoint-dir checkpoints \
  --output-dir outputs/inference \
  --batch-size 8 \
  --diffusion-steps 30 \
  --seed-base 75863
```

To evaluate custom checkpoints produced by `train.py`, pass `--unet-checkpoint` and `--emoenc-checkpoint` (or point `--checkpoint-dir` to a directory containing a single `*_unet.pt` / `*_emoenc.pt` pair). Outputs inside `outputs/inference/` include `images/<key>.png`, `manifest.jsonl`, `run.json`, and `complete.json`. Add `--resume` with unchanged arguments to continue an interrupted run, or `--validate-only` to verify inputs without loading GPU models.

The bundled images are synthetic input-format examples, not model results. For the full test split, replace `examples/emotions.csv` with `data/test/emotions.csv` in both inference and evaluation commands. Lower `--batch-size` if GPU memory is insufficient; start a new output directory when changing run settings.

## Evaluation

For full evaluation, the CSV additionally requires `target_file`, `source_emotion`, and the eight `source_<emotion>_probability` columns, and `manifest.jsonl` must contain one generated image per CSV key:

```bash
CUDA_VISIBLE_DEVICES=0 python eval.py \
  --emotions-csv examples/emotions.csv \
  --manifest outputs/inference/manifest.jsonl \
  --evaluation-dir outputs/evaluation \
  --emotion-evaluator edp \
  --edp-checkpoint checkpoints/emo_predictor_finetuned_emoeditor_order_lmdb.pt \
  --torch-home assets/torch \
  --device cuda \
  --precision fp16 \
  --batch-size 8 \
  --image-workers 4 \
  --fail-fast
```

`eval.py` writes `results.jsonl`, `per_image_metrics.csv`, and `summary.json`, reporting Top-1 accuracy, macro F1, balanced accuracy, base-2 JSD, Normalized Affective Progress (NAP), Delta Cosine (`delta_cos`), CLIP-I, LPIPS-Alex, SSIM, and PSNR (JSON `null` denotes positive infinity for identical images).

## Training

Download the published training shards and annotation index:

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Zxzgogogo/AffectDelta_AffectPair-249k", repo_type="dataset", revision="9237b02d1fe51589a41912e61aea2d10ba14d575", allow_patterns=["data/train/*", "annotations/train.csv"], local_dir="data/AffectPair")'
```

Pass the download root (`data/AffectPair`) to `--dataset-root`. Training reads `data/train/train-*.tar` directly and counts pairs using `annotations/train.csv`; no image extraction or completion markers are needed. Each pair contains `<key>.source.png`, `<key>.target.png`, and `<key>.json`, with `key` and `emotion` in the JSON. Training uses the source and target probability distributions and does not require edit text.

The legacy `shards/shard-*.tar` layout with sibling `*.done.json` completion markers remains supported.

Example multi-GPU DDP training command (set the number of GPUs and per-GPU batch size for your hardware):

```bash
torchrun --standalone --nproc_per_node=2 train.py \
  --dataset-root data/AffectPair \
  --output-root outputs/training \
  --run-name affectdelta \
  --emotion-loss-predictor checkpoints/emo_predictor_finetuned_emoeditor_order_lmdb.pt \
  --batch-size 48 \
  --grad-accum-steps 1 \
  --max-steps 100000 \
  --max-epochs 100 \
  --image-size 224 \
  --seed 75863 \
  --emotion-loss-weight 0.1
```

Single-GPU training can also be launched directly with `python train.py ...`. Run `python train.py --help` for checkpointing, visualization, and graceful stop options.

### Checkpoints and resuming

Checkpoints are written to `outputs/training/affectdelta/checkpoints/`. Re-running the training command with the same run directory automatically resumes `latest.pt`; use a new `--run-name` for a separate experiment. Mid-epoch resume requires compatible batch size, gradient accumulation, worker count, shuffle buffer, random seed, and GPU world size. The loader rejects incompatible mid-epoch settings.

Inference uses the separately exported `*_unet.pt` and `*_emoenc.pt` files. Select the matching pair explicitly if a checkpoint directory contains several training snapshots. The published step-100000 pair and EDP are sufficient for inference; the download does not include the optimizer-bearing `latest.pt` needed to resume the original training run.

## License

The source code in this repository is released under the [MIT License](LICENSE). Pretrained base models and third-party assets remain subject to their respective licenses as documented in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).

## Citation

If you use AffectDelta, its checkpoints, or AffectPair-249K in your research, please cite our paper:

```bibtex
@inproceedings{zhan2027affectdelta,
  title     = {AffectDelta: Beyond Emotion Labels for Image Editing},
  author    = {Zhan, Xingzu and Gu, Lin and Fang, Ruogu},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://arxiv.org/abs/2609.02616}
}
```
