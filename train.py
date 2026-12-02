#!/usr/bin/env python3
"""Single-GPU and distributed AffectDelta trainer for paired-image tar shards.

Training uses source- and target-aware emotion conditioning:

  * the UNet predicts epsilon/noise;
  * the UNet condition is E([source_probs, target_probs, target_probs - source_probs]);
  * a frozen emotion predictor applies weight * JSD(P(predicted_x0), target_probs);

Image tensors stay in [0, 1] in the dataloader and are converted to [-1, 1]
immediately before VAE encoding. Target latents are scaled by the VAE scaling
factor; source conditioning latents are unscaled, matching InstructPix2Pix.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import random
import shutil
import tarfile
import textwrap
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFile
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as ddp_default_hooks
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from torchvision import transforms

from affectdelta.dataset import public_training_shards
from affectdelta.emo_condition_model import (
    CONDITION_DIM,
    EmoConditionEncoder,
    build_emotion_condition,
)
from affectdelta.ip2p import DDIM_SOURCE, IP2P_SOURCE, InstructPix2Pix
from affectdelta.utils import load_emo_predictor


ImageFile.LOAD_TRUNCATED_IMAGES = True

DEFAULT_IP2P_REVISION = "31519b5cb02a7fd89b906d88731cd4d6a7bbf88d"
DEFAULT_SCHEDULER_REVISION = "133a221b8aa7292a167afc5127cb63fb5005638b"

CLASSES = (
    "amusement",
    "anger",
    "awe",
    "contentment",
    "disgust",
    "excitement",
    "fear",
    "sadness",
)


def is_distributed() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def read_stop_file_mode(path: Path | None) -> str:
    """Return the requested stop mode without making a missing file fatal."""
    if path is None or not path.exists():
        return "none"
    try:
        contents = path.read_text(encoding="utf-8")
    except OSError:
        return "none"
    if "mode=epoch_boundary" in contents:
        return "epoch_boundary"
    return "immediate"


def setup_distributed() -> tuple[int, int, int]:
    if not is_distributed():
        return 0, 0, 1
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return local_rank, dist.get_rank(), dist.get_world_size()


def distributed_barrier() -> None:
    if not (dist.is_available() and dist.is_initialized()):
        return
    if dist.get_backend() == "nccl" and torch.cuda.is_available():
        dist.barrier(device_ids=[torch.cuda.current_device()])
    else:
        dist.barrier()


def distributed_any(value: bool, device: torch.device) -> bool:
    if not (dist.is_available() and dist.is_initialized()):
        return value
    flag = torch.tensor(int(value), device=device, dtype=torch.int64)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def seed_everything(seed: int, rank: int) -> None:
    seed = int(seed) + int(rank)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def amp_dtype(name: str) -> torch.dtype:
    return torch.bfloat16 if name == "bf16" else torch.float16


def autocast_context(args: argparse.Namespace, device: torch.device):
    return torch.autocast(
        device_type=device.type,
        dtype=amp_dtype(args.amp_dtype),
        enabled=args.amp and device.type == "cuda",
    )


def atomic_torch_save(payload, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def atomic_json_dump(payload, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
        handle.write("\n")
    os.replace(temporary, path)


def unwrap(module: nn.Module) -> nn.Module:
    return module.module if isinstance(module, DDP) else module


def make_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )


def discover_shards(dataset_root: Path) -> tuple[list[Path], dict[Path, int]]:
    if (dataset_root / "annotations" / "train.csv").is_file():
        return public_training_shards(dataset_root)
    shard_dir = dataset_root / "shards"
    shards = sorted(shard_dir.glob("shard-*.tar"))
    if not shards:
        raise FileNotFoundError(f"No shard-*.tar files under {shard_dir}")

    counts: dict[Path, int] = {}
    for shard in shards:
        marker = shard.with_suffix(".done.json")
        if not marker.exists():
            raise FileNotFoundError(f"Missing completion marker for {shard}: {marker}")
        payload = json.loads(marker.read_text(encoding="utf-8"))
        if payload.get("status") != "done":
            raise ValueError(f"Incomplete marker {marker}: {payload}")
        if int(payload.get("bytes", -1)) != shard.stat().st_size:
            raise ValueError(f"Tar size does not match marker: {shard}")
        counts[shard] = int(payload["samples"])

    done = dataset_root / ".done.json"
    if done.exists():
        payload = json.loads(done.read_text(encoding="utf-8"))
        expected_shards = int(payload.get("shards", len(shards)))
        expected_pairs = int(payload.get("pairs", sum(counts.values())))
        if len(shards) != expected_shards or sum(counts.values()) != expected_pairs:
            raise ValueError(
                f"Dataset completion marker mismatch: shards={len(shards)}/{expected_shards} "
                f"pairs={sum(counts.values())}/{expected_pairs}"
            )
    return shards, counts


def shuffled_shards(shards: Sequence[Path], seed: int, epoch: int) -> list[Path]:
    ordered = list(shards)
    random.Random(int(seed) + int(epoch) * 1_000_003).shuffle(ordered)
    return ordered


def rank_shards(
    shards: Sequence[Path],
    seed: int,
    epoch: int,
    rank: int,
    world_size: int,
    counts: dict[Path, int] | None = None,
) -> list[Path]:
    ordered = shuffled_shards(shards, seed, epoch)
    if world_size < 8:
        return ordered[rank::world_size]

    if counts is None:
        raise ValueError("shard sample counts are required for 8-GPU balancing")

    positions = {path: index for index, path in enumerate(ordered)}
    assignments: list[list[Path]] = [[] for _ in range(world_size)]
    totals = [0 for _ in range(world_size)]
    largest_first = sorted(ordered, key=lambda path: counts[path], reverse=True)
    for path in largest_first:
        target_rank = min(range(world_size), key=lambda item: (totals[item], item))
        assignments[target_rank].append(path)
        totals[target_rank] += counts[path]
    for assigned in assignments:
        assigned.sort(key=positions.__getitem__)
    return assignments[rank]


def batches_for_epoch(
    shards: Sequence[Path],
    counts: dict[Path, int],
    seed: int,
    epoch: int,
    world_size: int,
    num_workers: int,
    batch_size: int,
    grad_accum_steps: int,
) -> tuple[int, list[int], list[int]]:
    """Return a DDP-safe common batch count across all ranks and workers."""
    worker_count = max(int(num_workers), 1)
    rank_batches: list[int] = []
    rank_samples: list[int] = []
    for rank in range(world_size):
        assigned = rank_shards(
            shards, seed, epoch, rank, world_size, counts=counts
        )
        samples = sum(counts[path] for path in assigned)
        rank_samples.append(samples)
        worker_batches = []
        for worker_id in range(worker_count):
            worker_samples = sum(counts[path] for path in assigned[worker_id::worker_count])
            worker_batches.append(worker_samples // batch_size)
        rank_batches.append(sum(worker_batches))

    common = min(rank_batches)
    common -= common % grad_accum_steps
    if common <= 0:
        raise ValueError(
            f"No full common batches: rank_batches={rank_batches}, batch_size={batch_size}"
        )
    return common, rank_batches, rank_samples


class PairedTarDataset(IterableDataset):
    """Streaming reader for paired-image WebDataset-style tar shards."""

    def __init__(
        self,
        shards: Sequence[Path],
        shard_counts: dict[Path, int],
        transform,
        seed: int,
        epoch: int,
        rank: int,
        world_size: int,
        sample_shuffle_buffer: int,
    ) -> None:
        super().__init__()
        self.shards = tuple(shards)
        self.shard_counts = dict(shard_counts)
        self.transform = transform
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.sample_shuffle_buffer = int(sample_shuffle_buffer)

    def _decode_sample(self, key: str, parts: dict[str, bytes], shard: Path):
        missing = {"source", "target", "json"}.difference(parts)
        if missing:
            raise ValueError(f"{shard}:{key} missing members {sorted(missing)}")

        metadata = json.loads(parts["json"].decode("utf-8"))
        metadata_key = metadata.get("key", metadata.get("__key__"))
        if str(metadata_key) != key:
            raise ValueError(
                f"{shard}:{key} JSON key mismatch: {metadata_key!r}"
            )
        edit_text = str(metadata.get("edit_text") or "").strip()

        emotion = metadata["emotion"]
        source_probs = emotion["source_probabilities"]
        target_probs = emotion["target_probabilities"]
        source_vector = torch.tensor([float(source_probs[name]) for name in CLASSES])
        target_vector = torch.tensor([float(target_probs[name]) for name in CLASSES])
        with Image.open(io.BytesIO(parts["source"])) as image:
            source = self.transform(image.convert("RGB"))
        with Image.open(io.BytesIO(parts["target"])) as image:
            target = self.transform(image.convert("RGB"))

        return (
            source,
            target,
            source_vector,
            target_vector,
            edit_text,
            str(metadata.get("id", key)),
            str(emotion["source_top1"]),
            str(emotion["target_top1"]),
        )

    def _iter_shard(self, shard: Path):
        current_key: str | None = None
        parts: dict[str, bytes] = {}
        with tarfile.open(shard, mode="r|") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                name = member.name
                key = name.split(".", 1)[0]
                if current_key is not None and key != current_key:
                    yield self._decode_sample(current_key, parts, shard)
                    parts = {}
                current_key = key

                if name.endswith(".json"):
                    kind = "json"
                elif f"{key}.source." in name:
                    kind = "source"
                elif f"{key}.target." in name:
                    kind = "target"
                else:
                    raise ValueError(f"Unexpected tar member name: {shard}:{name}")
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise ValueError(f"Unable to extract {shard}:{name}")
                parts[kind] = extracted.read()

        if current_key is not None:
            yield self._decode_sample(current_key, parts, shard)

    @staticmethod
    def _buffer_shuffle(iterable: Iterable, size: int, rng: random.Random):
        if size <= 1:
            yield from iterable
            return
        buffer = []
        for item in iterable:
            if len(buffer) < size:
                buffer.append(item)
                continue
            index = rng.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = item
        rng.shuffle(buffer)
        yield from buffer

    def __iter__(self) -> Iterator:
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        num_workers = worker.num_workers if worker is not None else 1
        assigned = rank_shards(
            self.shards,
            self.seed,
            self.epoch,
            self.rank,
            self.world_size,
            counts=self.shard_counts,
        )[worker_id::num_workers]
        rng = random.Random(
            self.seed
            + self.epoch * 1_000_003
            + self.rank * 10_007
            + worker_id * 101
        )

        def samples():
            for shard in assigned:
                yield from self._iter_shard(shard)

        yield from self._buffer_shuffle(samples(), self.sample_shuffle_buffer, rng)


class AffectDeltaTrainModule(nn.Module):
    def __init__(self, unet: nn.Module, emotion_encoder: nn.Module) -> None:
        super().__init__()
        self.unet = unet
        self.emotion_encoder = emotion_encoder

    def forward(self, model_input, timesteps, emotion_condition):
        emotion_hidden = self.emotion_encoder(emotion_condition)
        return self.unet(
            model_input,
            timesteps,
            encoder_hidden_states=emotion_hidden,
        ).sample

    def encode_emotion(self, emotion_condition):
        return self.emotion_encoder(emotion_condition)


def scale_images_for_vae(images: torch.Tensor) -> torch.Tensor:
    """Convert dataloader [0, 1] tensors to the VAE's required [-1, 1]."""
    return images.float().mul(2.0).sub(1.0)


def encode_training_latents(
    auto_encoder: nn.Module,
    source: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply the asymmetric InstructPix2Pix latent contract."""
    source_px = scale_images_for_vae(source)
    target_px = scale_images_for_vae(target)
    vae_dtype = next(auto_encoder.parameters()).dtype

    target_latents = auto_encoder.encode(target_px.to(dtype=vae_dtype)).latent_dist.sample()
    target_latents = target_latents * auto_encoder.config.scaling_factor
    source_latents = auto_encoder.encode(source_px.to(dtype=vae_dtype)).latent_dist.mode()
    return target_latents, source_latents, target_px, source_px


def build_noise_prediction_batch(
    scheduler,
    target_latents: torch.Tensor,
    source_latents: torch.Tensor,
    noise: torch.Tensor,
    timesteps: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    noisy_target = scheduler.add_noise(target_latents, noise, timesteps)
    model_input = torch.cat([noisy_target, source_latents], dim=1)
    return model_input, noisy_target


def jensen_shannon_divergence(
    predicted_probabilities: torch.Tensor,
    target_probabilities: torch.Tensor,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """Mean base-2 JSD; its per-sample range is [0, 1]."""
    if predicted_probabilities.shape != target_probabilities.shape:
        raise ValueError(
            "Predicted/target emotion shape mismatch: "
            f"{predicted_probabilities.shape} != {target_probabilities.shape}"
        )
    predicted = predicted_probabilities.float().clamp_min(epsilon)
    target = target_probabilities.float().clamp_min(epsilon)
    predicted = predicted / predicted.sum(dim=-1, keepdim=True).clamp_min(epsilon)
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(epsilon)
    midpoint = 0.5 * (predicted + target)
    predicted_kl = (
        predicted * (torch.log2(predicted) - torch.log2(midpoint))
    ).sum(dim=-1)
    target_kl = (target * (torch.log2(target) - torch.log2(midpoint))).sum(dim=-1)
    return (0.5 * (predicted_kl + target_kl)).mean()


def load_frozen_emotion_predictor(path: Path, device: torch.device) -> nn.Module:
    if not path.is_file():
        raise FileNotFoundError(f"Emotion predictor checkpoint not found: {path}")
    predictor = load_emo_predictor(path, num_classes=len(CLASSES), map_location="cpu")
    predictor = predictor.to(device)
    predictor.requires_grad_(False).eval()
    return predictor


def compute_emotion_jsd_loss(
    args: argparse.Namespace,
    train_module: nn.Module,
    ip2p_model,
    emotion_predictor: nn.Module,
    clean_latents: torch.Tensor,
    source_latents: torch.Tensor,
    emotion_condition: torch.Tensor,
    target_probabilities: torch.Tensor,
) -> torch.Tensor:
    """Recover differentiable predicted x0 images and match their emotion distribution."""
    count = min(args.emotion_loss_batch_size, clean_latents.shape[0])
    indices = torch.randperm(clean_latents.shape[0], device=clean_latents.device)[:count]
    clean_subset = clean_latents[indices].detach()
    source_subset = source_latents[indices].detach()
    condition_subset = emotion_condition[indices]
    target_subset = target_probabilities[indices]

    timesteps = torch.randint(
        0,
        args.emotion_loss_max_timestep + 1,
        (count,),
        device=clean_subset.device,
        dtype=torch.long,
    )
    noise = torch.randn_like(clean_subset)
    noisy_latents = ip2p_model.scheduler.add_noise(clean_subset, noise, timesteps)
    model_input = torch.cat([noisy_latents, source_subset], dim=1)
    predicted_noise = train_module(model_input, timesteps, condition_subset)

    alpha = ip2p_model.alphas[timesteps].view(-1, 1, 1, 1)
    alpha = alpha.to(device=predicted_noise.device, dtype=predicted_noise.dtype)
    predicted_x0 = (
        noisy_latents - (1.0 - alpha).sqrt() * predicted_noise
    ) / alpha.sqrt()
    predicted_x0 = predicted_x0.clamp(
        -args.emotion_loss_x0_clip,
        args.emotion_loss_x0_clip,
    )
    decoded = ip2p_model.auto_encoder.decode(
        predicted_x0 / ip2p_model.auto_encoder.config.scaling_factor
    ).sample
    predicted_images = (decoded / 2.0 + 0.5).clamp(0.0, 1.0)
    predicted_probabilities = torch.softmax(
        emotion_predictor(predicted_images.float()),
        dim=-1,
    )
    return jensen_shannon_divergence(
        predicted_probabilities,
        target_subset,
    )


def rank_ordered_init(
    factory,
    rank: int,
    world_size: int,
    description: str,
    init_root: Path,
):
    """Serialize large model loads across ranks to limit peak host memory."""
    if world_size <= 1:
        print(f"rank={rank} initializing {description}", flush=True)
        return factory()

    component = "".join(character if character.isalnum() else "_" for character in description)
    init_dir = init_root / component
    if rank == 0:
        shutil.rmtree(init_dir, ignore_errors=True)
        init_dir.mkdir(parents=True, exist_ok=True)
    distributed_barrier()

    def marker(marker_rank: int) -> Path:
        return init_dir / f"rank{marker_rank}.done"

    def wait_for(path: Path, timeout_seconds: float = 1800.0) -> None:
        started = time.time()
        while not path.exists():
            if time.time() - started > timeout_seconds:
                raise TimeoutError(f"Timed out waiting for initialization marker: {path}")
            time.sleep(0.25)

    if rank > 0:
        wait_for(marker(rank - 1))
    print(f"rank={rank} initializing {description}", flush=True)
    result = factory()
    own_marker = marker(rank)
    temporary = own_marker.with_name(f".{own_marker.name}.{os.getpid()}.tmp")
    temporary.write_text(f"rank={rank} pid={os.getpid()} time={time.time()}\n", encoding="utf-8")
    os.replace(temporary, own_marker)
    for marker_rank in range(world_size):
        wait_for(marker(marker_rank))
    distributed_barrier()
    if rank == 0:
        shutil.rmtree(init_dir, ignore_errors=True)
    return result


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    array = (
        tensor.detach()
        .float()
        .mul(255)
        .clamp(0, 255)
        .byte()
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    return Image.fromarray(array)


def save_training_visualization(
    args: argparse.Namespace,
    step: int,
    epoch: int,
    ip2p_model,
    train_module: nn.Module,
    source: torch.Tensor,
    target: torch.Tensor,
    emotion_condition: torch.Tensor,
    prompts: Sequence[str],
    sample_ids: Sequence[str],
    source_labels: Sequence[str],
    target_labels: Sequence[str],
    device: torch.device,
) -> None:
    count = min(args.visualize_num_images, source.shape[0])
    if count <= 0:
        return
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed + step * 17)
    preview_indices_cpu = torch.randperm(source.shape[0], generator=generator)[:count]
    preview_indices = preview_indices_cpu.to(device)

    module = unwrap(train_module)
    module_was_training = module.training
    module.eval()
    ip2p_model.unet.eval()
    try:
        with torch.no_grad(), autocast_context(args, device):
            condition = module.encode_emotion(emotion_condition[preview_indices])
            edited = ip2p_model(
                condition,
                source[preview_indices],
                diffusion_steps=args.visualize_diffusion_steps,
            )
    finally:
        ip2p_model.scheduler.config.num_train_timesteps = ip2p_model.num_train_timesteps
        if module_was_training:
            module.train()
            ip2p_model.unet.train()

    out_dir = Path(args.visualization_dir) / f"step_{step:07d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    rows = []
    for output_index, batch_index in enumerate(preview_indices_cpu.tolist()):
        source_image = tensor_to_pil(source[batch_index])
        edited_image = tensor_to_pil(edited[output_index])
        target_image = tensor_to_pil(target[batch_index])
        prefix = f"{output_index:02d}"
        source_image.save(out_dir / f"{prefix}_source.png")
        edited_image.save(out_dir / f"{prefix}_edited.png")
        target_image.save(out_dir / f"{prefix}_target.png")
        prompt = str(prompts[batch_index])
        records.append(
            {
                "index": output_index,
                "batch_index": batch_index,
                "id": str(sample_ids[batch_index]),
                "edit_text": prompt,
                "source_top1": str(source_labels[batch_index]),
                "target_top1": str(target_labels[batch_index]),
                "source": f"{prefix}_source.png",
                "edited": f"{prefix}_edited.png",
                "target": f"{prefix}_target.png",
            }
        )
        rows.append((source_image, edited_image, target_image, prompt, records[-1]))

    atomic_json_dump(
        {"step": step, "epoch": epoch, "samples": records},
        out_dir / "metadata.json",
    )

    width, height = rows[0][0].size
    header_height = 66
    column_gap = 8
    canvas = Image.new(
        "RGB",
        (width * 3 + column_gap * 4, len(rows) * (height + header_height) + column_gap),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for row_index, (source_image, edited_image, target_image, prompt, record) in enumerate(rows):
        y = column_gap + row_index * (height + header_height)
        title = (
            f"{record['source_top1']} -> {record['target_top1']} | "
            + "\n".join(textwrap.wrap(prompt, width=92)[:2])
        )
        draw.multiline_text((column_gap, y), title, fill="black", spacing=2)
        image_y = y + header_height
        canvas.paste(source_image, (column_gap, image_y))
        canvas.paste(edited_image, (width + column_gap * 2, image_y))
        canvas.paste(target_image, (width * 2 + column_gap * 3, image_y))
        draw.text((column_gap, image_y), "source", fill="white", stroke_width=1, stroke_fill="black")
        draw.text(
            (width + column_gap * 2, image_y),
            "edited",
            fill="white",
            stroke_width=1,
            stroke_fill="black",
        )
        draw.text(
            (width * 2 + column_gap * 3, image_y),
            "target",
            fill="white",
            stroke_width=1,
            stroke_fill="black",
        )
    canvas.save(Path(args.visualization_dir) / f"step_{step:07d}.png")
    print(
        f"[visualization] saved {count} random pairs at step={step} to {out_dir}",
        flush=True,
    )


def save_checkpoint(
    args: argparse.Namespace,
    train_module: nn.Module,
    optimizer,
    scaler,
    epoch: int,
    step: int,
    next_epoch: int,
    next_batch_idx: int,
    permanent_weights: bool,
) -> None:
    module = unwrap(train_module)
    checkpoint_world_size = (
        dist.get_world_size()
        if dist.is_available() and dist.is_initialized()
        else 1
    )
    payload = {
        "format": "affectdelta_emotion_only_ps_pt_delta_jsd_v1",
        "epoch": epoch,
        "step": step,
        "next_epoch": next_epoch,
        "next_batch_idx": next_batch_idx,
        "unet": module.unet.state_dict(),
        "emotion_encoder": module.emotion_encoder.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "args": vars(args),
        "contract": {
            "objective": "epsilon_noise_mse_plus_emotion_jsd",
            "dataloader_image_range": [0.0, 1.0],
            "vae_image_range": [-1.0, 1.0],
            "target_latent_scaled": True,
            "source_condition_latent_scaled": False,
            "model_input_order": ["noisy_target", "source_condition"],
            "emotion_condition": "concat_source_target_delta",
            "emotion_condition_dim": CONDITION_DIM,
            "emotion_loss": "jsd_log2_predicted_x0",
            "emotion_loss_weight": args.emotion_loss_weight,
            "emotion_loss_batch_size": args.emotion_loss_batch_size,
            "emotion_loss_max_timestep": args.emotion_loss_max_timestep,
            "world_size": checkpoint_world_size,
            "batch_size": args.batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "effective_num_workers": max(int(args.num_workers), 1),
            "sample_shuffle_buffer": args.sample_shuffle_buffer,
            "seed": args.seed,
            "global_batch_size": (
                args.batch_size * checkpoint_world_size * args.grad_accum_steps
            ),
            "sharding_version": (
                "balanced_lpt_v1" if checkpoint_world_size >= 8 else "legacy_stride_v1"
            ),
        },
    }
    latest = Path(args.checkpoint_dir) / "latest.pt"
    atomic_torch_save(payload, latest)
    if permanent_weights:
        prefix = f"epoch{epoch:03d}_step{step:07d}"
        unet_out = Path(args.checkpoint_dir) / f"{prefix}_unet.pt"
        emoenc_out = Path(args.checkpoint_dir) / f"{prefix}_emoenc.pt"
        if not (unet_out.is_file() and emoenc_out.is_file()):
            atomic_torch_save(module.unet.state_dict(), unet_out)
            atomic_torch_save(module.emotion_encoder.state_dict(), emoenc_out)
    print(
        f"[checkpoint] step={step} epoch={epoch} next={next_epoch}:{next_batch_idx} "
        f"permanent_weights={permanent_weights} saved={latest}",
        flush=True,
    )


def load_checkpoint(path: Path, train_module, optimizer, scaler, args):
    try:
        state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    contract = state.get("contract") or {}
    saved_args = state.get("args") or {}
    expected = {
        "objective": "epsilon_noise_mse_plus_emotion_jsd",
        "vae_image_range": [-1.0, 1.0],
        "target_latent_scaled": True,
        "source_condition_latent_scaled": False,
        "model_input_order": ["noisy_target", "source_condition"],
        "emotion_condition": "concat_source_target_delta",
        "emotion_condition_dim": CONDITION_DIM,
        "emotion_loss": "jsd_log2_predicted_x0",
        "emotion_loss_weight": args.emotion_loss_weight,
        "emotion_loss_batch_size": args.emotion_loss_batch_size,
        "emotion_loss_max_timestep": args.emotion_loss_max_timestep,
    }
    for key, value in expected.items():
        if contract.get(key) != value:
            raise ValueError(
                f"Checkpoint contract mismatch for {key}: {contract.get(key)!r} != {value!r}"
            )
    step = int(state["step"])
    next_epoch = int(state.get("next_epoch", state.get("epoch", 0)))
    next_batch = int(state.get("next_batch_idx", 0))
    saved_world_size = contract.get("world_size")
    current_world_size = (
        dist.get_world_size()
        if dist.is_available() and dist.is_initialized()
        else 1
    )
    if next_batch != 0:
        if saved_world_size is not None and int(saved_world_size) != current_world_size:
            raise ValueError(
                "Refusing a mid-epoch world-size change: "
                f"saved_world_size={saved_world_size} current_world_size={current_world_size} "
                f"next_epoch={next_epoch} next_batch={next_batch}"
            )
        saved_batch_size = contract.get("batch_size", saved_args.get("batch_size"))
        if saved_batch_size is not None and int(saved_batch_size) != int(args.batch_size):
            raise ValueError(
                "Refusing a mid-epoch batch-size change: "
                f"saved_batch_size={saved_batch_size} current_batch_size={args.batch_size} "
                f"next_epoch={next_epoch} next_batch={next_batch}"
            )
        saved_grad_accum = contract.get("grad_accum_steps", saved_args.get("grad_accum_steps"))
        if saved_grad_accum is not None and int(saved_grad_accum) != int(args.grad_accum_steps):
            raise ValueError(
                "Refusing a mid-epoch grad-accum-steps change: "
                f"saved_grad_accum_steps={saved_grad_accum} current_grad_accum_steps={args.grad_accum_steps} "
                f"next_epoch={next_epoch} next_batch={next_batch}"
            )
        saved_workers = contract.get(
            "effective_num_workers",
            max(int(saved_args["num_workers"]), 1) if "num_workers" in saved_args else None,
        )
        current_workers = max(int(args.num_workers), 1)
        if saved_workers is not None and int(saved_workers) != current_workers:
            raise ValueError(
                "Refusing a mid-epoch worker-count change: "
                f"saved_effective_workers={saved_workers} current_effective_workers={current_workers} "
                f"next_epoch={next_epoch} next_batch={next_batch}"
            )
        saved_shuffle = contract.get(
            "sample_shuffle_buffer", saved_args.get("sample_shuffle_buffer")
        )
        if saved_shuffle is not None and int(saved_shuffle) != int(args.sample_shuffle_buffer):
            raise ValueError(
                "Refusing a mid-epoch sample-shuffle-buffer change: "
                f"saved={saved_shuffle} current={args.sample_shuffle_buffer} "
                f"next_epoch={next_epoch} next_batch={next_batch}"
            )
        saved_seed = contract.get("seed", saved_args.get("seed"))
        if saved_seed is not None and int(saved_seed) != int(args.seed):
            raise ValueError(
                "Refusing a mid-epoch seed change: "
                f"saved_seed={saved_seed} current_seed={args.seed} "
                f"next_epoch={next_epoch} next_batch={next_batch}"
            )
    module = unwrap(train_module)
    module.unet.load_state_dict(state["unet"], strict=True)
    module.emotion_encoder.load_state_dict(state["emotion_encoder"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and state.get("scaler") is not None:
        scaler.load_state_dict(state["scaler"])
    print(
        f"[resume] loaded {path} step={step} next_epoch={next_epoch} "
        f"next_batch={next_batch} saved_world_size={saved_world_size} "
        f"current_world_size={current_world_size}",
        flush=True,
    )
    return step, next_epoch, next_batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train AffectDelta emotion-conditioned image editing models."
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--num-workers", type=int, default=5)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--sample-shuffle-buffer", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--max-epochs", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument(
        "--stop-file",
        type=Path,
        default=None,
        help="Save a resumable checkpoint and stop when this file appears.",
    )
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--emotion-loss-weight", type=float, default=0.1)
    parser.add_argument("--emotion-loss-batch-size", type=int, default=4)
    parser.add_argument("--emotion-loss-max-timestep", type=int, default=250)
    parser.add_argument("--emotion-loss-x0-clip", type=float, default=10.0)
    parser.add_argument(
        "--emotion-loss-predictor",
        type=Path,
        default=Path(__file__).resolve().parent
        / "checkpoints/emo_predictor_finetuned_emoeditor_order_lmdb.pt",
    )
    parser.add_argument("--ip2p-model", default=IP2P_SOURCE, help="cached model ID or local snapshot directory")
    parser.add_argument("--ip2p-revision", default=DEFAULT_IP2P_REVISION)
    parser.add_argument("--scheduler-model", default=DDIM_SOURCE, help="cached model ID or local snapshot directory")
    parser.add_argument("--scheduler-revision", default=DEFAULT_SCHEDULER_REVISION)
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="allow Hugging Face Hub to fetch missing base models; default uses local cache only",
    )
    parser.add_argument("--seed", type=int, default=75863)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", action="store_false", dest="amp")
    parser.add_argument("--amp-dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument(
        "--ddp-comm-dtype",
        choices=("fp32", "bf16", "fp16"),
        default="fp32",
        help="Optional DDP gradient wire compression; optimizer gradients remain FP32.",
    )
    parser.add_argument("--channels-last", action="store_true", default=True)
    parser.add_argument("--no-channels-last", action="store_false", dest="channels_last")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument(
        "--random-init-unet",
        action="store_true",
        help="Initialize UNet from config instead of pretrained InstructPix2Pix weights.",
    )
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--visualize-every", type=int, default=1000)
    parser.add_argument("--visualize-num-images", type=int, default=5)
    parser.add_argument("--visualize-diffusion-steps", type=int, default=20)
    parser.add_argument("--stop-after-min", type=float, default=0.0)
    parser.add_argument("--stop-at-unix", type=float, default=0.0)
    parser.add_argument("--auto-resume", action="store_true", default=True)
    parser.add_argument("--no-auto-resume", action="store_false", dest="auto_resume")
    args = parser.parse_args()

    if args.batch_size <= 0 or args.num_workers < 0:
        parser.error("batch size must be positive and workers non-negative")
    if args.grad_accum_steps <= 0:
        parser.error("grad accumulation must be positive")
    if args.emotion_loss_weight < 0:
        parser.error("emotion loss weight must be non-negative")
    if args.emotion_loss_batch_size <= 0:
        parser.error("emotion loss batch size must be positive")
    if not 0 <= args.emotion_loss_max_timestep < 1000:
        parser.error("emotion loss max timestep must be in [0, 999]")
    if args.emotion_loss_x0_clip <= 0:
        parser.error("emotion loss x0 clip must be positive")
    if args.save_every <= 0 or args.visualize_every <= 0 or args.log_every <= 0:
        parser.error("save/visualize/log intervals must be positive")
    if args.visualize_num_images <= 0:
        parser.error("--visualize-num-images must be positive")
    if args.stop_after_min < 0 or args.stop_at_unix < 0:
        parser.error("stop deadlines must be non-negative")
    return args


def main() -> None:
    args = parse_args()
    if not args.allow_model_download:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training")

    local_rank, rank, world_size = setup_distributed()
    supported_world_sizes = {1, 2, 4, 8}
    if world_size not in supported_world_sizes:
        raise ValueError(
            f"Supported world sizes are {sorted(supported_world_sizes)}; got WORLD_SIZE={world_size}"
        )
    device = torch.device(f"cuda:{local_rank}")
    seed_everything(args.seed, rank)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    run_dir = (args.output_root / args.run_name).expanduser().resolve()
    args.checkpoint_dir = str(run_dir / "checkpoints")
    args.visualization_dir = str(run_dir / "visualizations")
    init_root = Path(os.environ.get("AFFECTDELTA_INIT_DIR", str(run_dir / ".dist_init")))
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(args.visualization_dir).mkdir(parents=True, exist_ok=True)
    if rank == 0:
        atomic_json_dump(vars(args), run_dir / "launch_config.json")
        print(f"run_dir={run_dir} world_size={world_size}", flush=True)
        print(f"gpu={torch.cuda.get_device_name(device)}", flush=True)

    shards, shard_counts = discover_shards(args.dataset_root)
    total_samples = sum(shard_counts.values())
    transform = make_transform(args.image_size)
    if rank == 0:
        print(
            f"dataset={args.dataset_root} shards={len(shards)} samples={total_samples}",
            flush=True,
        )

    def model_factory():
        return InstructPix2Pix(
            device,
            ip2p_model=args.ip2p_model,
            ip2p_revision=args.ip2p_revision,
            scheduler_model=args.scheduler_model,
            scheduler_revision=args.scheduler_revision,
            local_files_only=not args.allow_model_download,
            dtype=torch.float32,
            random_init_unet=args.random_init_unet,
        ).to(device)

    ip2p_model = rank_ordered_init(
        model_factory,
        rank,
        world_size,
        "IP2P base model",
        init_root,
    )
    print(f"rank={rank} IP2P base model ready", flush=True)
    ip2p_model.requires_grad_(False)
    ip2p_model.auto_encoder.requires_grad_(False)
    ip2p_model.auto_encoder.eval()
    ip2p_model.unet.requires_grad_(True)
    if args.channels_last:
        ip2p_model.auto_encoder.to(memory_format=torch.channels_last)
        ip2p_model.unet.to(memory_format=torch.channels_last)
        print(f"rank={rank} channels_last conversion ready", flush=True)
    if args.gradient_checkpointing:
        ip2p_model.unet.enable_gradient_checkpointing()

    emotion_encoder = EmoConditionEncoder().to(device)
    train_module: nn.Module = AffectDeltaTrainModule(ip2p_model.unet, emotion_encoder).to(device)
    train_module.train()
    ip2p_model.unet.train()
    if world_size > 1:
        print(f"rank={rank} entering DDP construction", flush=True)
        train_module = DDP(
            train_module,
            device_ids=[local_rank],
            output_device=local_rank,
        )
        print(f"rank={rank} DDP construction ready", flush=True)
        if args.ddp_comm_dtype != "fp32":
            compression_hook = {
                "bf16": ddp_default_hooks.bf16_compress_hook,
                "fp16": ddp_default_hooks.fp16_compress_hook,
            }[args.ddp_comm_dtype]
            train_module.register_comm_hook(None, compression_hook)
            print(
                f"rank={rank} ddp_comm_dtype={args.ddp_comm_dtype} "
                "optimizer_gradient_dtype=fp32",
                flush=True,
            )

    emotion_predictor = None
    if args.emotion_loss_weight > 0:
        emotion_predictor = rank_ordered_init(
            lambda: load_frozen_emotion_predictor(
                args.emotion_loss_predictor,
                device,
            ),
            rank,
            world_size,
            "frozen emotion predictor",
            init_root,
        )
        if args.channels_last:
            emotion_predictor.to(memory_format=torch.channels_last)
        print(f"rank={rank} frozen emotion predictor ready", flush=True)
    if rank == 0:
        shutil.rmtree(init_root, ignore_errors=True)
        print(
            "emotion_condition=[p_source,p_target,p_target-p_source] "
            f"dim={CONDITION_DIM}",
            flush=True,
        )
        print(
            "emotion_loss=jsd_log2_predicted_x0 "
            f"weight={args.emotion_loss_weight} "
            f"batch={args.emotion_loss_batch_size} "
            f"max_t={args.emotion_loss_max_timestep} "
            f"predictor={args.emotion_loss_predictor}",
            flush=True,
        )

    parameters = [parameter for parameter in train_module.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )
    scaler_enabled = args.amp and args.amp_dtype == "fp16"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    step = 0
    start_epoch = 0
    resume_batch_idx = 0
    latest = Path(args.checkpoint_dir) / "latest.pt"
    if args.auto_resume and latest.exists():
        step, start_epoch, resume_batch_idx = load_checkpoint(
            latest, train_module, optimizer, scaler, args
        )
    distributed_barrier()

    if args.max_steps > 0 and step >= args.max_steps:
        if rank == 0:
            print(f"[complete] checkpoint step={step} already reached max_steps={args.max_steps}", flush=True)
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
        return

    prediction_type = getattr(ip2p_model.scheduler.config, "prediction_type", "epsilon")
    if prediction_type != "epsilon":
        raise ValueError(
            f"Training requires scheduler prediction_type=epsilon, got {prediction_type}"
        )

    start_time = time.time()
    if args.stop_at_unix > 0:
        deadline = args.stop_at_unix
        deadline_source = "absolute"
    elif args.stop_after_min > 0:
        deadline = start_time + args.stop_after_min * 60
        deadline_source = "relative"
    else:
        deadline = None
        deadline_source = "none"
    if rank == 0:
        print(
            f"deadline_source={deadline_source} stop_at_unix={deadline or 0:.3f}",
            flush=True,
        )
    initial_step = step
    wrote_contract = False
    stop_requested = False
    deadline_pending = False
    epoch = start_epoch

    try:
        while epoch < args.max_epochs and not stop_requested:
            common_batches, rank_batches, rank_samples = batches_for_epoch(
                shards,
                shard_counts,
                args.seed,
                epoch,
                world_size,
                args.num_workers,
                args.batch_size,
                args.grad_accum_steps,
            )
            if rank == 0:
                print(
                    f"epoch={epoch:03d} rank_samples={rank_samples} "
                    f"rank_batches={rank_batches} common_batches={common_batches} "
                    f"updates={common_batches // args.grad_accum_steps}",
                    flush=True,
                )

            dataset = PairedTarDataset(
                shards,
                shard_counts,
                transform,
                args.seed,
                epoch,
                rank,
                world_size,
                args.sample_shuffle_buffer,
            )
            loader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                pin_memory=True,
                prefetch_factor=args.prefetch_factor if args.num_workers else None,
                persistent_workers=False,
                drop_last=True,
            )
            optimizer.zero_grad(set_to_none=True)
            epoch_resume_batch = resume_batch_idx if epoch == start_epoch else 0
            if epoch_resume_batch and rank == 0:
                print(
                    f"[resume] fast-forwarding {epoch_resume_batch} deterministic batches in epoch {epoch}",
                    flush=True,
                )

            for batch_idx, batch in enumerate(loader):
                if batch_idx >= common_batches:
                    break
                if batch_idx < epoch_resume_batch:
                    continue
                (
                    source,
                    target,
                    source_probabilities,
                    target_probabilities,
                    prompts,
                    sample_ids,
                    source_labels,
                    target_labels,
                ) = batch
                source = source.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                source_probabilities = source_probabilities.to(
                    device, non_blocking=True
                ).float()
                target_probabilities = target_probabilities.to(
                    device, non_blocking=True
                ).float()
                emotion_condition = build_emotion_condition(
                    source_probabilities,
                    target_probabilities,
                )
                if args.channels_last:
                    source = source.contiguous(memory_format=torch.channels_last)
                    target = target.contiguous(memory_format=torch.channels_last)

                with torch.no_grad(), autocast_context(args, device):
                    target_latents, source_latents, target_px, source_px = encode_training_latents(
                        ip2p_model.auto_encoder, source, target
                    )

                if not wrote_contract:
                    raw_range_bad = bool(
                        source.min().item() < -1e-6
                        or source.max().item() > 1.000001
                        or target.min().item() < -1e-6
                        or target.max().item() > 1.000001
                    )
                    vae_range_bad = bool(
                        source_px.min().item() < -1.000001
                        or source_px.max().item() > 1.000001
                        or target_px.min().item() < -1.000001
                        or target_px.max().item() > 1.000001
                    )
                    if distributed_any(raw_range_bad or vae_range_bad, device):
                        raise ValueError("Observed image tensor outside the declared VAE range contract")
                    if rank == 0:
                        contract = {
                            "status": "verified_on_first_batch",
                            "objective": "epsilon_noise_mse_plus_emotion_jsd",
                            "scheduler_prediction_type": prediction_type,
                            "emotion_condition": "concat_source_target_delta",
                            "emotion_condition_dim": emotion_condition.shape[-1],
                            "emotion_loss": "jsd_log2_predicted_x0",
                            "emotion_loss_weight": args.emotion_loss_weight,
                            "emotion_loss_batch_size": args.emotion_loss_batch_size,
                            "emotion_loss_max_timestep": args.emotion_loss_max_timestep,
                            "emotion_loss_predictor": str(args.emotion_loss_predictor),
                            "dataloader_source_minmax": [source.min().item(), source.max().item()],
                            "dataloader_target_minmax": [target.min().item(), target.max().item()],
                            "vae_source_minmax": [source_px.min().item(), source_px.max().item()],
                            "vae_target_minmax": [target_px.min().item(), target_px.max().item()],
                            "vae_dtype": str(next(ip2p_model.auto_encoder.parameters()).dtype),
                            "target_latent_scaling_factor": float(
                                ip2p_model.auto_encoder.config.scaling_factor
                            ),
                            "source_condition_scaling_factor": None,
                            "model_input_order": ["noisy_target", "source_condition"],
                            "target_latent_mean_std": [
                                target_latents.float().mean().item(),
                                target_latents.float().std().item(),
                            ],
                            "source_latent_mean_std": [
                                source_latents.float().mean().item(),
                                source_latents.float().std().item(),
                            ],
                        }
                        atomic_json_dump(contract, run_dir / "vae_contract_verified.json")
                        print("vae_contract=" + json.dumps(contract), flush=True)
                    wrote_contract = True

                noise = torch.randn_like(target_latents)
                timesteps = torch.randint(
                    0,
                    ip2p_model.scheduler.config.num_train_timesteps,
                    (target_latents.shape[0],),
                    device=device,
                    dtype=torch.long,
                )
                model_input, _ = build_noise_prediction_batch(
                    ip2p_model.scheduler,
                    target_latents,
                    source_latents,
                    noise,
                    timesteps,
                )
                if model_input.shape[1] != 8:
                    raise ValueError(f"Expected 8-channel [noisy_target,source] input, got {model_input.shape}")

                is_update = (batch_idx + 1) % args.grad_accum_steps == 0
                emotion_due = (
                    is_update
                    and emotion_predictor is not None
                    and args.emotion_loss_weight > 0
                )
                sync_context = (
                    train_module.no_sync()
                    if isinstance(train_module, DDP) and (not is_update or emotion_due)
                    else nullcontext()
                )
                with sync_context:
                    with autocast_context(args, device):
                        predicted_noise = train_module(
                            model_input, timesteps, emotion_condition
                        )
                        noise_loss = F.mse_loss(
                            predicted_noise.float(), noise.float()
                        )
                        base_loss = noise_loss
                        backward_loss = base_loss / args.grad_accum_steps
                    scaler.scale(backward_loss).backward()

                if not is_update:
                    continue

                emotion_loss = torch.zeros((), device=device)
                weighted_emotion_loss = torch.zeros((), device=device)
                if emotion_due:
                    with autocast_context(args, device):
                        emotion_loss = compute_emotion_jsd_loss(
                            args,
                            train_module,
                            ip2p_model,
                            emotion_predictor,
                            target_latents,
                            source_latents,
                            emotion_condition,
                            target_probabilities,
                        )
                        weighted_emotion_loss = (
                            args.emotion_loss_weight * emotion_loss
                        )
                    scaler.scale(weighted_emotion_loss).backward()

                total_loss = base_loss + weighted_emotion_loss

                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    parameters, args.max_grad_norm
                )
                nonfinite = distributed_any(
                    not bool(torch.isfinite(grad_norm).item()), device
                )
                if nonfinite:
                    optimizer.zero_grad(set_to_none=True)
                    if scaler.is_enabled():
                        # Reset per-optimizer unscale state and keep the FP16 loss
                        # scale identical across all DDP ranks even if only one rank
                        # observed non-finite gradients.
                        scaler.update(scaler.get_scale() * scaler.get_backoff_factor())
                    if rank == 0:
                        print(
                            f"[warn] skipped nonfinite update epoch={epoch} batch={batch_idx} "
                            f"grad_norm={grad_norm.item()}",
                            flush=True,
                        )
                    continue
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if rank == 0 and step % args.log_every == 0:
                    elapsed = time.time() - start_time
                    run_steps = max(step - initial_step, 1)
                    steps_per_second = run_steps / max(elapsed, 1e-6)
                    samples_per_second = (
                        run_steps
                        * args.batch_size
                        * args.grad_accum_steps
                        * world_size
                        / max(elapsed, 1e-6)
                    )
                    approximately_total = (
                        args.max_steps
                        if args.max_steps > 0
                        else (common_batches // args.grad_accum_steps) * args.max_epochs
                    )
                    eta_hours = max(approximately_total - step, 0) / max(
                        steps_per_second, 1e-9
                    ) / 3600
                    print(
                        f"epoch={epoch:03d} batch={batch_idx:05d} step={step:07d} "
                        f"loss={total_loss.item():.6f} noise_loss={noise_loss.item():.6f} "
                        f"emotion_loss={emotion_loss.item():.6f} "
                        f"emotion_weight={args.emotion_loss_weight:.1f} "
                        f"grad_norm={grad_norm.item():.4f} "
                        f"samples/s={samples_per_second:.2f} steps/s={steps_per_second:.4f} "
                        f"eta_h={eta_hours:.2f} "
                        f"peak_alloc_gb={torch.cuda.max_memory_allocated(device)/(1024**3):.2f}",
                        flush=True,
                    )

                save_due = step % args.save_every == 0
                visualize_due = step % args.visualize_every == 0
                if save_due or visualize_due:
                    distributed_barrier()
                    if rank == 0:
                        if save_due:
                            save_checkpoint(
                                args,
                                train_module,
                                optimizer,
                                scaler,
                                epoch,
                                step,
                                epoch,
                                batch_idx + 1,
                                permanent_weights=True,
                            )
                        if visualize_due:
                            save_training_visualization(
                                args,
                                step,
                                epoch,
                                ip2p_model,
                                train_module,
                                source,
                                target,
                                emotion_condition,
                                prompts,
                                sample_ids,
                                source_labels,
                                target_labels,
                                device,
                            )
                    distributed_barrier()

                reached_max = args.max_steps > 0 and step >= args.max_steps
                reached_deadline = deadline is not None and time.time() >= deadline
                stop_file_mode = read_stop_file_mode(args.stop_file)
                reached_stop_file = stop_file_mode == "immediate"
                reached_epoch_boundary_stop = stop_file_mode == "epoch_boundary"
                if dist.is_available() and dist.is_initialized():
                    stop_flags = torch.tensor(
                        [
                            int(reached_max),
                            int(reached_deadline),
                            int(reached_stop_file),
                            int(reached_epoch_boundary_stop),
                        ],
                        device=device,
                        dtype=torch.int64,
                    )
                    dist.all_reduce(stop_flags, op=dist.ReduceOp.MAX)
                    reached_max = bool(stop_flags[0].item())
                    deadline_now_pending = bool(stop_flags[1].item())
                    reached_stop_file = bool(stop_flags[2].item())
                    reached_epoch_boundary_stop = bool(stop_flags[3].item())
                else:
                    deadline_now_pending = reached_deadline

                graceful_stop_now_pending = (
                    deadline_now_pending or reached_epoch_boundary_stop
                )
                if graceful_stop_now_pending and not deadline_pending:
                    deadline_pending = True
                    if rank == 0:
                        print(
                            "[graceful_stop] requested; finishing the current epoch "
                            "so the checkpoint can resume with a different world size",
                            flush=True,
                        )
                if reached_max or reached_stop_file:
                    distributed_barrier()
                    if rank == 0:
                        stop_reason = "stop_file" if reached_stop_file and not reached_max else "max_steps"
                        resume_epoch = epoch + 1 if (batch_idx + 1) >= common_batches else epoch
                        resume_batch = 0 if (batch_idx + 1) >= common_batches else (batch_idx + 1)
                        print(
                            f"[stop] reason={stop_reason}; saving checkpoint",
                            flush=True,
                        )
                        save_checkpoint(
                            args,
                            train_module,
                            optimizer,
                            scaler,
                            epoch,
                            step,
                            resume_epoch,
                            resume_batch,
                            # Reaching --max-steps finishes training, so always emit
                            # standalone *_unet.pt and *_emoenc.pt inference weights.
                            permanent_weights=bool(reached_max and step > 0),
                        )
                    distributed_barrier()
                    stop_requested = True
                    break

            if stop_requested:
                break

            is_final_epoch = (epoch + 1) >= args.max_epochs and not deadline_pending
            distributed_barrier()
            if rank == 0:
                save_checkpoint(
                    args,
                    train_module,
                    optimizer,
                    scaler,
                    epoch,
                    step,
                    epoch + 1,
                    0,
                    permanent_weights=bool(is_final_epoch and step > 0),
                )
            distributed_barrier()
            resume_batch_idx = 0
            epoch += 1
            if deadline_pending:
                if rank == 0:
                    print(
                        f"[stop] reason=deadline epoch_boundary next={epoch}:0",
                        flush=True,
                    )
                stop_requested = True

        if rank == 0 and not stop_requested:
            if step > 0:
                final_epoch = max(epoch - 1, 0)
                prefix = f"epoch{final_epoch:03d}_step{step:07d}"
                unet_out = Path(args.checkpoint_dir) / f"{prefix}_unet.pt"
                emoenc_out = Path(args.checkpoint_dir) / f"{prefix}_emoenc.pt"
                if not (unet_out.is_file() and emoenc_out.is_file()):
                    module = unwrap(train_module)
                    atomic_torch_save(module.unet.state_dict(), unet_out)
                    atomic_torch_save(module.emotion_encoder.state_dict(), emoenc_out)
            atomic_json_dump(
                {
                    "status": "complete",
                    "step": step,
                    "epochs": epoch,
                    "finished_at": dt.datetime.now().isoformat(),
                    "emotion_condition": "concat_source_target_delta",
                    "emotion_condition_dim": CONDITION_DIM,
                    "emotion_loss": "jsd_log2_predicted_x0",
                    "emotion_loss_weight": args.emotion_loss_weight,
                },
                run_dir / "training_complete.json",
            )
            print(f"[complete] epochs={epoch} step={step}", flush=True)
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
