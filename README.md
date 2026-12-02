# [AAAI 2027] AffectDelta: Beyond Emotion Labels for Image Editing

**Xingzu Zhan, Lin Gu, Ruogu Fang**  
**AAAI 2027** · [arXiv:2609.02616](https://arxiv.org/abs/2609.02616)

[Paper](https://arxiv.org/abs/2609.02616) · [Dataset & checkpoints](https://huggingface.co/datasets/Zxzgogogo/AffectDelta_AffectPair-249k) · [MIT license](LICENSE)

Official PyTorch implementation of **AffectDelta**. Our paper formulates emotion-driven image editing as a transition between full distributions over eight emotions. A frozen Emotion Distribution Predictor estimates the source state, and the requested change guides a diffusion editor to modify emotion-relevant visual cues while preserving scene content. AffectPair-249K provides paired images and emotion distributions for training.

![AffectDelta overview: distribution-based emotion editing and continuous emotion-strength control](docs/figures/affectdelta-overview.jpg)

*Figure 1 from [our paper](https://arxiv.org/pdf/2609.02616v1#page=1), by Xingzu Zhan, Lin Gu, and Ruogu Fang ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).*

## Installation

Use Linux and an NVIDIA CUDA GPU for training and inference. Clone the repository:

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

**Option B: Pinned environment (Linux x86_64, Python 3.13, CUDA 13.0)**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python scripts/download_assets.py --torch-home assets/torch
```

See `environment.json` for runtime details. The scripts use local model caches by default; pass `--allow-model-download` to allow downloads at runtime.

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

## Inference

Download and prepare the published test split:

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Zxzgogogo/AffectDelta_AffectPair-249k", repo_type="dataset", revision="9237b02d1fe51589a41912e61aea2d10ba14d575", allow_patterns=["data/test/*", "annotations/test.csv"], local_dir="data/AffectPair")'
python scripts/prepare_test_data.py \
  --dataset-root data/AffectPair \
  --output-dir data/test
```

The output directory must be empty. Use `data/test/emotions.csv` as `--emotions-csv` in the inference and evaluation commands below.

For custom inputs, follow the synthetic example in `examples/emotions.csv`. Image paths may be absolute or relative to the CSV directory. Required columns for inference are `sample_index`, `key`, `source_file`, `target_emotion`, `edit_text`, and the eight `target_<emotion>_probability` columns in fixed class order:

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

For custom checkpoints, pass the matching `--unet-checkpoint` and `--emoenc-checkpoint`, or use `--checkpoint-dir` with a single exported pair. Generated images are saved under `outputs/inference/images/`, with `manifest.jsonl` for evaluation.

Add `--resume` with unchanged arguments to continue an interrupted run, or `--validate-only` to check inputs before loading models. Lower `--batch-size` if GPU memory is insufficient; use a new output directory when changing run settings.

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

`eval.py` saves per-image metrics and aggregate results to `results.jsonl`, `per_image_metrics.csv`, and `summary.json`.

## Training

Download the published training shards and annotation index:

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Zxzgogogo/AffectDelta_AffectPair-249k", repo_type="dataset", revision="9237b02d1fe51589a41912e61aea2d10ba14d575", allow_patterns=["data/train/*", "annotations/train.csv"], local_dir="data/AffectPair")'
```

Pass `data/AffectPair` to `--dataset-root`. Training reads `data/train/train-*.tar` directly with `annotations/train.csv`; no image extraction is needed.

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

For single-GPU training, use `python train.py` with the same arguments. Run `python train.py --help` for additional options.

### Checkpoints and resuming

Checkpoints are written to `outputs/training/affectdelta/checkpoints/`. Re-running the training command with the same run directory automatically resumes `latest.pt`; use a new `--run-name` for a separate experiment. Mid-epoch resume requires compatible batch size, gradient accumulation, worker count, shuffle buffer, random seed, and GPU world size. The loader rejects incompatible mid-epoch settings.

Inference uses the exported `*_unet.pt` and `*_emoenc.pt` pair. Published checkpoints support inference; resuming training requires a local `latest.pt` containing optimizer state.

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
