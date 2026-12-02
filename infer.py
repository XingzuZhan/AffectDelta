#!/usr/bin/env python3
"""Resumable AffectDelta inference with continuous target emotion distributions.

Inference runs single-pass (no-CFG) DDIM sampling conditioned on source image
latents and projected 24-D emotion embeddings ``[p_source, p_target, p_target - p_source]``,
constructing one independently seeded Gaussian target latent per CSV row.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from PIL import Image
from torchvision import transforms


RUNNER_VERSION = 5
IMAGE_SIZE = 224
DEFAULT_DIFFUSION_STEPS = 30
SEED_BASE = 75863
EMOTIONS = (
    "amusement",
    "anger",
    "awe",
    "contentment",
    "disgust",
    "excitement",
    "fear",
    "sadness",
)
EXPECTED_CONDITION_MODE = "concat_source_target_delta"
EXPECTED_CONDITION_DIM = 24

REPO = Path(__file__).resolve().parent / "affectdelta"
CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
DEFAULT_UNET_FILENAME = "epoch040_step0100000_unet.pt"
DEFAULT_EMOENC_FILENAME = "epoch040_step0100000_emoenc.pt"
DEFAULT_EDP_FILENAME = "emo_predictor_finetuned_emoeditor_order_lmdb.pt"
EMOTION_ENCODER_CHECKPOINT = CHECKPOINT_DIR / DEFAULT_EMOENC_FILENAME
UNET_CHECKPOINT = CHECKPOINT_DIR / DEFAULT_UNET_FILENAME
EDP_CHECKPOINT = CHECKPOINT_DIR / DEFAULT_EDP_FILENAME
EMOTIONS_CSV = Path("examples/emotions.csv")
IP2P_MODEL = "timbrooks/instruct-pix2pix"
IP2P_REVISION = "31519b5cb02a7fd89b906d88731cd4d6a7bbf88d"
SCHEDULER_MODEL = "CompVis/stable-diffusion-v1-4"
SCHEDULER_REVISION = "133a221b8aa7292a167afc5127cb63fb5005638b"
ALLOW_MODEL_DOWNLOAD = False
RUNTIME_CODE_FILES = (
    REPO / "__init__.py",
    REPO / "emo_condition_model.py",
    REPO / "emo_model.py",
    REPO / "ip2p.py",
    REPO / "runtime.py",
    REPO / "utils.py",
)
SAFE_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
STEP_PREFIX_PATTERN = re.compile(r"^epoch(?P<epoch>\d+)_step(?P<step>\d+)_unet\.pt$")


class ContractError(RuntimeError):
    """A reproducibility or resume contract was violated."""


@dataclass(frozen=True)
class InputRow:
    position: int
    sample_index: int
    key: str
    source_path: Path
    target_emotion: str
    target_probabilities: tuple[float, ...]
    edit_text: str

    @property
    def seed(self) -> int:
        return SEED_BASE + self.sample_index

    @property
    def output_relative_path(self) -> Path:
        return Path("images") / f"{self.key}.png"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def fsync_directory(directory: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(directory, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    value = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    atomic_write_bytes(path, value.encode("utf-8"))


def append_jsonl_fsync(path: Path, records: Sequence[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(canonical_json(record) + "\n" for record in records).encode("utf-8")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("short write while appending manifest")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    fsync_directory(path.parent)


def repair_manifest_tail(path: Path) -> bool:
    """Drop only an invalid, non-newline-terminated crash tail."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return False
    boundary = data.rfind(b"\n") + 1
    tail = data[boundary:]
    try:
        decoded = json.loads(tail.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise ValueError("manifest row is not an object")
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        descriptor = os.open(path, os.O_WRONLY)
        try:
            os.ftruncate(descriptor, boundary)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    else:
        descriptor = os.open(path, os.O_WRONLY | os.O_APPEND)
        try:
            os.write(descriptor, b"\n")
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    fsync_directory(path.parent)
    return True


def load_input_rows(csv_path: Path) -> list[InputRow]:
    csv_path = csv_path.expanduser().resolve()
    required = {
        "sample_index",
        "key",
        "source_file",
        "target_emotion",
        "edit_text",
        *(f"target_{emotion}_probability" for emotion in EMOTIONS),
    }
    rows: list[InputRow] = []
    seen_keys: set[str] = set()
    seen_sample_indices: set[int] = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = sorted(required - set(reader.fieldnames or ()))
        if missing:
            raise ContractError(f"emotions CSV is missing columns: {', '.join(missing)}")
        for line_number, raw in enumerate(reader, start=2):
            key = (raw.get("key") or "").strip()
            if not SAFE_KEY.fullmatch(key):
                raise ContractError(f"unsafe or empty key at CSV line {line_number}: {key!r}")
            if key in seen_keys:
                raise ContractError(f"duplicate key at CSV line {line_number}: {key}")
            seen_keys.add(key)
            try:
                sample_index = int(raw["sample_index"])
            except (TypeError, ValueError) as error:
                raise ContractError(f"invalid sample_index at CSV line {line_number}") from error
            if sample_index < 0 or sample_index in seen_sample_indices:
                raise ContractError(
                    f"negative or duplicate sample_index at CSV line {line_number}: "
                    f"{sample_index}"
                )
            seen_sample_indices.add(sample_index)
            target_emotion = (raw.get("target_emotion") or "").strip().lower()
            if target_emotion not in EMOTIONS:
                raise ContractError(
                    f"invalid target_emotion at CSV line {line_number}: {target_emotion!r}"
                )
            try:
                target_values = np.asarray(
                    [float(raw[f"target_{emotion}_probability"]) for emotion in EMOTIONS],
                    dtype=np.float64,
                )
            except (TypeError, ValueError) as error:
                raise ContractError(
                    f"invalid target distribution at CSV line {line_number}"
                ) from error
            if (
                target_values.shape != (len(EMOTIONS),)
                or not np.isfinite(target_values).all()
                or np.any(target_values < 0)
                or float(target_values.sum()) <= 0
            ):
                raise ContractError(f"invalid target distribution at CSV line {line_number}")
            target_top1 = EMOTIONS[int(np.argmax(target_values))]
            if target_emotion != target_top1:
                raise ContractError(
                    f"target-emotion/top1 mismatch at CSV line {line_number}: "
                    f"{target_emotion} != {target_top1}"
                )
            source_raw = (raw.get("source_file") or "").strip()
            source_path = Path(source_raw).expanduser()
            if not source_path.is_absolute():
                source_path = csv_path.parent / source_path
            source_path = Path(os.path.abspath(source_path))
            rows.append(
                InputRow(
                    position=len(rows),
                    sample_index=sample_index,
                    key=key,
                    source_path=source_path,
                    target_emotion=target_emotion,
                    target_probabilities=tuple(float(value) for value in target_values),
                    edit_text=(raw.get("edit_text") or "").strip(),
                )
            )
    if not rows:
        raise ContractError("emotions CSV contains no rows")
    return rows


def resolve_paired_checkpoint_paths(
    checkpoint_dir: Path,
    unet_checkpoint: Path | None,
    emoenc_checkpoint: Path | None,
) -> tuple[Path, Path]:
    if (unet_checkpoint is None) != (emoenc_checkpoint is None):
        raise ContractError(
            "Provide both --unet-checkpoint and --emoenc-checkpoint, or neither"
        )
    if unet_checkpoint is not None and emoenc_checkpoint is not None:
        return unet_checkpoint.expanduser().resolve(), emoenc_checkpoint.expanduser().resolve()

    default_unet = checkpoint_dir / DEFAULT_UNET_FILENAME
    default_emoenc = checkpoint_dir / DEFAULT_EMOENC_FILENAME
    if default_unet.is_file() and default_emoenc.is_file():
        return default_unet.resolve(), default_emoenc.resolve()

    if checkpoint_dir.is_dir():
        unet_candidates = sorted(checkpoint_dir.glob("*_unet.pt"))
        paired = [
            (candidate, checkpoint_dir / f"{candidate.name[:-8]}_emoenc.pt")
            for candidate in unet_candidates
            if (checkpoint_dir / f"{candidate.name[:-8]}_emoenc.pt").is_file()
        ]
        if len(paired) == 1:
            return paired[0][0].resolve(), paired[0][1].resolve()
        if len(paired) > 1:
            names = ", ".join(item[0].name for item in paired)
            raise ContractError(
                f"Multiple checkpoint pairs found in {checkpoint_dir} ({names}); "
                "specify --unet-checkpoint and --emoenc-checkpoint explicitly"
            )
    return default_unet.resolve(), default_emoenc.resolve()


def load_state_dict_mmap(path: Path) -> dict[str, torch.Tensor]:
    kwargs: dict[str, Any] = {"map_location": "cpu", "weights_only": True, "mmap": True}
    try:
        state = torch.load(path, **kwargs)
    except TypeError:
        kwargs.pop("mmap", None)
        kwargs.pop("weights_only", None)
        state = torch.load(path, **kwargs)
    if not isinstance(state, dict) or not all(torch.is_tensor(value) for value in state.values()):
        raise ContractError(f"checkpoint is not a raw tensor state_dict: {path}")
    return state


def inspect_paired_checkpoints(
    emotion_encoder_path: Path, unet_path: Path
) -> dict[str, Any]:
    emotion_encoder = load_state_dict_mmap(emotion_encoder_path)
    unet = load_state_dict_mmap(unet_path)
    expected_encoder_shapes = {
        "fc.0.weight": (256, 24),
        "fc.0.bias": (256,),
        "fc.2.weight": (512, 256),
        "fc.2.bias": (512,),
        "fc.4.weight": (768, 512),
        "fc.4.bias": (768,),
        "fc.6.weight": (59136, 768),
        "fc.6.bias": (59136,),
    }
    actual_encoder_shapes = {
        key: tuple(value.shape) for key, value in emotion_encoder.items()
    }
    if actual_encoder_shapes != expected_encoder_shapes:
        raise ContractError(
            f"emotion encoder state schema differs: {actual_encoder_shapes}"
        )
    expected_unet_shapes = {
        "conv_in.weight": (320, 8, 3, 3),
        "conv_in.bias": (320,),
        "conv_out.weight": (4, 320, 3, 3),
        "conv_out.bias": (4,),
    }
    for key, shape in expected_unet_shapes.items():
        value = unet.get(key)
        if not torch.is_tensor(value) or tuple(value.shape) != shape:
            raise ContractError(
                f"UNet state schema differs at {key}: {getattr(value, 'shape', None)}"
            )
    if len(unet) != 686:
        raise ContractError(f"UNet state key count differs: {len(unet)} != 686")

    match = STEP_PREFIX_PATTERN.match(unet_path.name)
    epoch = int(match.group("epoch")) if match else None
    step = int(match.group("step")) if match else None
    result = {
        "epoch": epoch,
        "step": step,
        "condition_mode": EXPECTED_CONDITION_MODE,
        "condition_dim": EXPECTED_CONDITION_DIM,
        "emotion_encoder_state_keys": len(emotion_encoder),
        "unet_state_keys": len(unet),
        "emotion_encoder_shapes": {
            key: list(shape) for key, shape in expected_encoder_shapes.items()
        },
        "unet_boundary_shapes": {
            key: list(shape) for key, shape in expected_unet_shapes.items()
        },
    }
    del emotion_encoder, unet
    gc.collect()
    return result


def resolve_hf_snapshots(*, allow_download: bool = False) -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    local_only = not allow_download

    def resolve(model: str, revision: str, patterns: list[str] | None = None) -> Path:
        candidate = Path(model).expanduser()
        if candidate.is_dir():
            return candidate.resolve()
        return Path(
            snapshot_download(
                model,
                revision=revision,
                allow_patterns=patterns,
                local_files_only=local_only,
            )
        ).resolve()

    ip2p_snapshot = resolve(IP2P_MODEL, IP2P_REVISION, ["unet/config.json", "vae/*"])
    scheduler_snapshot = resolve(SCHEDULER_MODEL, SCHEDULER_REVISION, ["scheduler/*"])
    required_assets = {
        "ip2p_unet_config": ip2p_snapshot / "unet/config.json",
        "ip2p_vae_config": ip2p_snapshot / "vae/config.json",
        "ip2p_vae_weights": ip2p_snapshot / "vae/diffusion_pytorch_model.safetensors",
        "scheduler_config": scheduler_snapshot / "scheduler/scheduler_config.json",
    }
    missing = [name for name, path in required_assets.items() if not path.is_file()]
    if missing:
        raise ContractError(f"cached base-model assets are missing: {', '.join(missing)}")
    assets = {
        name: {"path": str(path.resolve()), "sha256": sha256_file(path.resolve())}
        for name, path in required_assets.items()
    }
    return {
        "ip2p_model_id": IP2P_MODEL,
        "ip2p_snapshot": str(ip2p_snapshot),
        "ip2p_revision": ip2p_snapshot.name,
        "scheduler_model_id": SCHEDULER_MODEL,
        "scheduler_snapshot": str(scheduler_snapshot),
        "scheduler_revision": scheduler_snapshot.name,
        "assets": assets,
    }


def code_contract() -> dict[str, Any]:
    paths = (Path(__file__).resolve(), *RUNTIME_CODE_FILES)
    entries: dict[str, dict[str, Any]] = {}
    for path in paths:
        resolved = path.resolve()
        if not resolved.is_file():
            raise ContractError(f"runtime code file is missing: {resolved}")
        entries[str(resolved)] = {
            "sha256": sha256_file(resolved),
            "size": resolved.stat().st_size,
        }
    return {
        "files": entries,
        "combined_sha256": sha256_bytes(canonical_json(entries).encode("utf-8")),
    }


def runtime_versions() -> dict[str, Any]:
    import diffusers
    import PIL
    import torchvision
    import transformers

    return {
        "python": sys.version,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "torchvision": torchvision.__version__,
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
    }


def build_run_document(
    *,
    rows: Sequence[InputRow],
    csv_path: Path,
    emotion_encoder_path: Path,
    unet_path: Path,
    edp_path: Path,
    batch_size: int,
    diffusion_steps: int,
    allow_download: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    for path, label in (
        (csv_path, "emotions CSV"),
        (emotion_encoder_path, "emotion encoder checkpoint"),
        (unet_path, "UNet checkpoint"),
        (edp_path, "EDP checkpoint"),
    ):
        if not path.is_file():
            raise ContractError(f"{label} is missing: {path}")

    print(f"hashing checkpoint files: {emotion_encoder_path}, {unet_path}", flush=True)
    emotion_encoder_sha256 = sha256_file(emotion_encoder_path)
    unet_sha256 = sha256_file(unet_path)
    edp_sha256 = sha256_file(edp_path)
    checkpoint_metadata = inspect_paired_checkpoints(emotion_encoder_path, unet_path)
    hf_contract = resolve_hf_snapshots(allow_download=allow_download)
    source_code = code_contract()
    versions = runtime_versions()
    immutable = {
        "runner_version": RUNNER_VERSION,
        "repo": str(REPO.resolve()),
        "code": source_code,
        "runtime_versions": versions,
        "emotions": EMOTIONS,
        "image_preprocessing": "PIL_RGB->Resize((224,224))->ToTensor([0,1]);no_normalize",
        "image_size": IMAGE_SIZE,
        "condition_mode": EXPECTED_CONDITION_MODE,
        "condition_dim": EXPECTED_CONDITION_DIM,
        "condition_layout": (
            "[predicted_source_probs,normalized_csv_target_distribution,target-source]"
        ),
        "target_contract": (
            "use the full continuous 8-D CSV target distribution; target_emotion is "
            "its argmax label"
        ),
        "source_probability_model": "ResNet18 EDP",
        "target_latent_initialization": "independently seeded pure Gaussian",
        "generation_mode": "single_pass",
        "diffusion_steps": diffusion_steps,
        "seed_formula": f"{SEED_BASE}+sample_index",
        "batch_size": batch_size,
        "batch_membership": "contiguous CSV chunks fixed by batch_size",
        "resume_recompute": "recompute an entire incomplete fixed batch; verify committed prefix",
        "input_rows": len(rows),
        "first_key": rows[0].key,
        "last_key": rows[-1].key,
        "emotions_csv": {
            "path": str(csv_path),
            "sha256": sha256_file(csv_path),
            "size": csv_path.stat().st_size,
        },
        "paired_checkpoints": {
            "emotion_encoder": {
                "path": str(emotion_encoder_path),
                "sha256": emotion_encoder_sha256,
                "size": emotion_encoder_path.stat().st_size,
            },
            "unet": {
                "path": str(unet_path),
                "sha256": unet_sha256,
                "size": unet_path.stat().st_size,
            },
            "metadata": checkpoint_metadata,
        },
        "edp_checkpoint": {
            "path": str(edp_path),
            "sha256": edp_sha256,
            "size": edp_path.stat().st_size,
        },
        "base_assets": hf_contract,
    }
    run_signature = sha256_bytes(canonical_json(immutable).encode("utf-8"))
    document = {
        "record_type": "run",
        "created_at": utc_now(),
        "run_signature": run_signature,
        "contract": immutable,
    }
    return document, hf_contract


def prepare_output_directory(
    output_dir: Path,
    run_document: dict[str, Any],
    resume: bool,
) -> None:
    output_dir = output_dir.resolve()
    run_path = output_dir / "run.json"
    manifest_path = output_dir / "manifest.jsonl"
    if resume:
        if not run_path.is_file():
            raise ContractError(f"--resume requires {run_path}")
        existing = json.loads(run_path.read_text(encoding="utf-8"))
        if existing.get("run_signature") != run_document["run_signature"]:
            raise ContractError(
                "resume run signature differs; use the original code, data, checkpoint, "
                "environment, batch size, and step count"
            )
        if canonical_json(existing.get("contract")) != canonical_json(
            run_document["contract"]
        ):
            raise ContractError("resume contract differs despite matching signature")
        if repair_manifest_tail(manifest_path):
            print("recovered an incomplete final manifest write", flush=True)
        return

    if output_dir.exists() and any(output_dir.iterdir()):
        raise ContractError(
            f"output directory is not empty: {output_dir}; use --resume only for the same run"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_path, run_document)
    atomic_write_bytes(manifest_path, b"")


def validate_png(path: Path) -> tuple[str, tuple[int, int]]:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            mode = image.mode
            size = image.size
    except Exception as error:
        raise ContractError(f"invalid output PNG {path}: {error}") from error
    if mode != "RGB" or size != (IMAGE_SIZE, IMAGE_SIZE):
        raise ContractError(
            f"output PNG contract mismatch for {path}: mode={mode}, size={size}"
        )
    return mode, size


def read_and_validate_manifest(
    manifest_path: Path,
    output_dir: Path,
    rows: Sequence[InputRow],
    run_signature: str,
    batch_size: int,
    diffusion_steps: int,
) -> list[dict[str, Any]]:
    if not manifest_path.exists():
        return []
    records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.endswith("\n"):
                raise ContractError(f"manifest line {line_number} lacks a final newline")
            if not line.strip():
                raise ContractError(f"blank manifest line {line_number}")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ContractError(f"invalid manifest JSON at line {line_number}") from error
            if not isinstance(record, dict):
                raise ContractError(f"manifest line {line_number} is not an object")
            position = len(records)
            if position >= len(rows):
                raise ContractError("manifest contains more records than the input CSV")
            row = rows[position]
            expected = {
                "record_type": "output",
                "run_signature": run_signature,
                "position": position,
                "sample_index": row.sample_index,
                "key": row.key,
                "source": str(row.source_path),
                "target_emotion": row.target_emotion,
                "target_probabilities": list(row.target_probabilities),
                "text": row.target_emotion,
                "seed": row.seed,
                "batch_index": position // batch_size,
                "batch_start_position": (position // batch_size) * batch_size,
                "batch_size_configured": batch_size,
                "diffusion_steps": diffusion_steps,
                "target_contract": "csv_continuous_distribution",
                "condition_mode": EXPECTED_CONDITION_MODE,
                "output": str(row.output_relative_path),
            }
            for field, value in expected.items():
                if record.get(field) != value:
                    raise ContractError(
                        f"manifest line {line_number} field {field!r} differs: "
                        f"{record.get(field)!r} != {value!r}"
                    )
            if not row.source_path.is_file():
                raise ContractError(f"source image disappeared: {row.source_path}")
            source_sha256 = sha256_file(row.source_path)
            if record.get("source_sha256") != source_sha256:
                raise ContractError(f"source content changed for key {row.key}")
            output_path = output_dir / row.output_relative_path
            if not output_path.is_file():
                raise ContractError(f"committed output is missing for key {row.key}: {output_path}")
            validate_png(output_path)
            output_sha256 = sha256_file(output_path)
            if record.get("output_sha256") != output_sha256:
                raise ContractError(f"output content changed for key {row.key}")
            records.append(record)
    return records


def load_models(hf_contract: dict[str, Any], device: torch.device):
    from affectdelta import ip2p as ip2p_module
    from affectdelta import runtime as runtime_module

    emotion_state = load_state_dict_mmap(EMOTION_ENCODER_CHECKPOINT.resolve())
    emotion_encoder = runtime_module.make_emotion_encoder(EXPECTED_CONDITION_DIM)
    emotion_encoder.load_state_dict(emotion_state, strict=True)
    del emotion_state
    emotion_encoder.to(device).requires_grad_(False).eval()
    print(f"loaded 24-D emotion encoder: {EMOTION_ENCODER_CHECKPOINT}", flush=True)

    ip2p_model = ip2p_module.InstructPix2Pix(
        device,
        ip2p_model=hf_contract["ip2p_snapshot"],
        scheduler_model=hf_contract["scheduler_snapshot"],
        local_files_only=not ALLOW_MODEL_DOWNLOAD,
        dtype=torch.float16,
        load_pretrained_unet=False,
    )
    unet_state = load_state_dict_mmap(UNET_CHECKPOINT.resolve())
    ip2p_model.unet.load_state_dict(unet_state, strict=True)
    del unet_state
    ip2p_model.requires_grad_(False).eval()
    print(f"loaded UNet checkpoint: {UNET_CHECKPOINT}", flush=True)

    emotion_predictor = runtime_module.load_emo_predictor(
        EDP_CHECKPOINT.resolve()
    ).to(device)
    emotion_predictor.requires_grad_(False).eval()
    print(f"loaded source EDP: {EDP_CHECKPOINT}", flush=True)
    model_info = {
        "checkpoint_source": {
            "emotion_encoder": str(EMOTION_ENCODER_CHECKPOINT.resolve()),
            "unet": str(UNET_CHECKPOINT.resolve()),
        },
        "encoder_input_dim": EXPECTED_CONDITION_DIM,
        "condition_mode": EXPECTED_CONDITION_MODE,
    }
    return (
        emotion_encoder,
        ip2p_model,
        emotion_predictor,
        model_info,
    ), runtime_module.seed_everything


def build_transform():
    return transforms.Compose(
        [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor()]
    )


def load_source_batch(rows: Sequence[InputRow], transform) -> torch.Tensor:
    tensors = []
    for row in rows:
        if not row.source_path.is_file():
            raise ContractError(f"source image is missing: {row.source_path}")
        with Image.open(row.source_path) as image:
            tensors.append(transform(image.convert("RGB")))
    return torch.stack(tensors)


def build_condition(
    source_probabilities: torch.Tensor,
    rows: Sequence[InputRow],
) -> torch.Tensor:
    target_probabilities = torch.tensor(
        [row.target_probabilities for row in rows],
        device=source_probabilities.device,
        dtype=torch.float32,
    )
    target_totals = target_probabilities.sum(dim=-1, keepdim=True)
    if not torch.isfinite(target_totals).all() or bool((target_totals <= 0).any()):
        raise ContractError("invalid target distribution total after float32 conversion")
    target_probabilities = target_probabilities / target_totals
    if target_probabilities.shape != source_probabilities.shape:
        raise ContractError(
            "source/target probability shape mismatch: "
            f"{tuple(source_probabilities.shape)} != {tuple(target_probabilities.shape)}"
        )
    return torch.cat(
        [
            source_probabilities.float(),
            target_probabilities,
            target_probabilities - source_probabilities.float(),
        ],
        dim=-1,
    )


def batched_raw_single_pass(
    ip2p_model,
    encoder_hidden_states: torch.Tensor,
    source_images: torch.Tensor,
    diffusion_steps: int,
    seeds: Sequence[int],
    seed_everything: Callable[[int, torch.device], None],
    device: torch.device,
) -> torch.Tensor:
    """Run single-pass (no-CFG) DDIM inference with per-row deterministic Gaussian noise."""
    if source_images.shape[0] != len(seeds):
        raise ValueError("source batch size and seed count differ")
    if encoder_hidden_states.shape[0] != len(seeds):
        raise ValueError("condition batch size and seed count differ")
    if len(seeds) == 1:
        seed_everything(int(seeds[0]), device)
        return ip2p_model(
            encoder_hidden_states.half(),
            source_images.half(),
            diffusion_steps=diffusion_steps,
        )

    latent_h = source_images.shape[-2] // 8
    latent_w = source_images.shape[-1] // 8
    sigma = float(ip2p_model.scheduler.init_noise_sigma)
    initial_latents = []
    for seed in seeds:
        seed_everything(int(seed), device)
        latent = torch.randn((1, 4, latent_h, latent_w), device=device, dtype=torch.float16)
        initial_latents.append(latent * sigma)
    latents = torch.cat(initial_latents, dim=0)
    return ip2p_model(
        encoder_hidden_states.half(),
        source_images.half(),
        diffusion_steps=diffusion_steps,
        initial_latents=latents,
    )


def tensor_to_png_bytes(image_tensor: torch.Tensor) -> bytes:
    array = (
        image_tensor.detach()
        .mul(255)
        .clamp(0, 255)
        .byte()
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    image = Image.fromarray(array, mode="RGB")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def make_manifest_record(
    *,
    row: InputRow,
    run_signature: str,
    batch_size: int,
    diffusion_steps: int,
    source_sha256: str,
    output_sha256: str,
) -> dict[str, Any]:
    batch_start = (row.position // batch_size) * batch_size
    return {
        "record_type": "output",
        "run_signature": run_signature,
        "position": row.position,
        "sample_index": row.sample_index,
        "key": row.key,
        "source": str(row.source_path),
        "source_sha256": source_sha256,
        "target_emotion": row.target_emotion,
        "target_probabilities": list(row.target_probabilities),
        "text": row.target_emotion,
        "edit_text_unused": row.edit_text,
        "target_contract": "csv_continuous_distribution",
        "condition_mode": EXPECTED_CONDITION_MODE,
        "seed": row.seed,
        "batch_index": row.position // batch_size,
        "batch_start_position": batch_start,
        "batch_size_configured": batch_size,
        "diffusion_steps": diffusion_steps,
        "output": str(row.output_relative_path),
        "output_sha256": output_sha256,
        "width": IMAGE_SIZE,
        "height": IMAGE_SIZE,
        "mode": "RGB",
    }


def write_progress(
    output_dir: Path,
    run_signature: str,
    completed: int,
    total: int,
    started_at: float,
) -> None:
    elapsed = time.monotonic() - started_at
    rate = completed / elapsed if elapsed > 0 else 0.0
    remaining = total - completed
    cuda_memory = {}
    if torch.cuda.is_available():
        cuda_memory = {
            "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated() / (1024**3),
            "cuda_peak_reserved_gib": torch.cuda.max_memory_reserved() / (1024**3),
        }
    atomic_write_json(
        output_dir / "progress.json",
        {
            "record_type": "progress",
            "updated_at": utc_now(),
            "run_signature": run_signature,
            "completed": completed,
            "total": total,
            "elapsed_this_process_seconds": elapsed,
            "images_per_second_this_process": rate,
            "eta_this_process_seconds": remaining / rate if rate > 0 else None,
            **cuda_memory,
        },
    )


def run_inference(
    *,
    rows: Sequence[InputRow],
    output_dir: Path,
    run_document: dict[str, Any],
    hf_contract: dict[str, Any],
    batch_size: int,
    diffusion_steps: int,
) -> None:
    manifest_path = output_dir / "manifest.jsonl"
    completed_records = read_and_validate_manifest(
        manifest_path,
        output_dir,
        rows,
        run_document["run_signature"],
        batch_size,
        diffusion_steps,
    )
    completed = len(completed_records)
    if completed == len(rows):
        print(f"already complete: {completed}/{len(rows)}", flush=True)
        return

    device = torch.device("cuda:0")
    models, seed_everything = load_models(hf_contract, device)
    emotion_encoder, ip2p_model, emotion_predictor, model_info = models
    expected_checkpoint_source = {
        "emotion_encoder": str(EMOTION_ENCODER_CHECKPOINT.resolve()),
        "unet": str(UNET_CHECKPOINT.resolve()),
    }
    if model_info["checkpoint_source"] != expected_checkpoint_source:
        raise ContractError(f"unexpected checkpoint source: {model_info}")
    transform = build_transform()
    started_at = time.monotonic()

    with torch.inference_mode():
        for batch_start in range(0, len(rows), batch_size):
            batch_end = min(batch_start + batch_size, len(rows))
            batch_rows = rows[batch_start:batch_end]
            if completed >= batch_end:
                continue
            if completed < batch_start:
                raise ContractError(
                    f"manifest is not a contiguous prefix: completed={completed}, "
                    f"batch_start={batch_start}"
                )
            print(
                f"batch={batch_start // batch_size} rows={batch_start}:{batch_end} "
                f"committed_prefix={completed}",
                flush=True,
            )
            source_hashes = [sha256_file(row.source_path) for row in batch_rows]
            source_images = load_source_batch(batch_rows, transform).to(device=device)
            source_probabilities = torch.softmax(
                emotion_predictor(source_images.float()), dim=-1
            ).detach()
            condition = build_condition(source_probabilities, batch_rows)
            if condition.shape != (len(batch_rows), EXPECTED_CONDITION_DIM):
                raise ContractError(f"unexpected condition shape: {tuple(condition.shape)}")
            encoder_hidden_states = emotion_encoder(condition.float())
            edited = batched_raw_single_pass(
                ip2p_model,
                encoder_hidden_states,
                source_images,
                diffusion_steps,
                [row.seed for row in batch_rows],
                seed_everything,
                device,
            )
            png_payloads = [tensor_to_png_bytes(edited[index]) for index in range(len(batch_rows))]

            new_records: list[dict[str, Any]] = []
            for row, source_hash, png_payload in zip(
                batch_rows, source_hashes, png_payloads, strict=True
            ):
                output_hash = sha256_bytes(png_payload)
                output_path = output_dir / row.output_relative_path
                if row.position < completed:
                    committed = completed_records[row.position]
                    if committed["output_sha256"] != output_hash:
                        raise ContractError(
                            "recomputed committed output differs for incomplete-batch key "
                            f"{row.key}; refusing to continue"
                        )
                    continue
                atomic_write_bytes(output_path, png_payload)
                validate_png(output_path)
                new_records.append(
                    make_manifest_record(
                        row=row,
                        run_signature=run_document["run_signature"],
                        batch_size=batch_size,
                        diffusion_steps=diffusion_steps,
                        source_sha256=source_hash,
                        output_sha256=output_hash,
                    )
                )
            append_jsonl_fsync(manifest_path, new_records)
            completed += len(new_records)
            completed_records.extend(new_records)
            write_progress(
                output_dir,
                run_document["run_signature"],
                completed,
                len(rows),
                started_at,
            )
            print(f"committed={completed}/{len(rows)}", flush=True)
            del source_images, source_probabilities, condition, encoder_hidden_states, edited
            torch.cuda.empty_cache()

    if completed != len(rows):
        raise ContractError(f"run ended incomplete: {completed}/{len(rows)}")
    atomic_write_json(
        output_dir / "complete.json",
        {
            "record_type": "complete",
            "completed_at": utc_now(),
            "run_signature": run_document["run_signature"],
            "records": completed,
            "manifest_sha256": sha256_file(manifest_path),
        },
    )
    print(f"complete: {completed}/{len(rows)}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AffectDelta single-pass inference with continuous target distributions"
    )
    parser.add_argument("--emotions-csv", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument(
        "--unet-checkpoint",
        type=Path,
        help="explicit UNet state_dict (.pt); auto-discovered from --checkpoint-dir when omitted",
    )
    parser.add_argument(
        "--emoenc-checkpoint",
        type=Path,
        help="explicit emotion encoder state_dict (.pt); auto-discovered from --checkpoint-dir when omitted",
    )
    parser.add_argument(
        "--edp-checkpoint",
        type=Path,
        help=f"default: <checkpoint-dir>/{DEFAULT_EDP_FILENAME}",
    )
    parser.add_argument("--ip2p-model", default=IP2P_MODEL, help="cached model ID or local snapshot directory")
    parser.add_argument("--ip2p-revision", default=IP2P_REVISION)
    parser.add_argument("--scheduler-model", default=SCHEDULER_MODEL, help="cached model ID or local snapshot directory")
    parser.add_argument("--scheduler-revision", default=SCHEDULER_REVISION)
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="allow Hugging Face Hub to download missing base assets; default is local cache only",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--diffusion-steps", type=int, default=DEFAULT_DIFFUSION_STEPS)
    parser.add_argument(
        "--seed-base",
        type=int,
        default=SEED_BASE,
        help=(
            "per-row seed is seed_base + sample_index; the value is signed "
            "into run.json (default: %(default)s)"
        ),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="hash and validate all immutable inputs without creating output or loading CUDA models",
    )
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.diffusion_steps <= 0:
        parser.error("--diffusion-steps must be positive")
    if args.seed_base < 0:
        parser.error("--seed-base must be non-negative")
    if args.validate_only and args.resume:
        parser.error("--validate-only and --resume are mutually exclusive")
    if (args.unet_checkpoint is None) != (args.emoenc_checkpoint is None):
        parser.error("provide both --unet-checkpoint and --emoenc-checkpoint, or neither")
    return args


def main() -> None:
    global SEED_BASE, EMOTIONS_CSV, CHECKPOINT_DIR, EDP_CHECKPOINT
    global EMOTION_ENCODER_CHECKPOINT, UNET_CHECKPOINT
    global IP2P_MODEL, IP2P_REVISION, SCHEDULER_MODEL, SCHEDULER_REVISION
    global ALLOW_MODEL_DOWNLOAD

    args = parse_args()
    ALLOW_MODEL_DOWNLOAD = bool(args.allow_model_download)
    if not ALLOW_MODEL_DOWNLOAD:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    SEED_BASE = args.seed_base
    EMOTIONS_CSV = args.emotions_csv.expanduser().resolve()
    CHECKPOINT_DIR = args.checkpoint_dir.expanduser().resolve()
    UNET_CHECKPOINT, EMOTION_ENCODER_CHECKPOINT = resolve_paired_checkpoint_paths(
        CHECKPOINT_DIR, args.unet_checkpoint, args.emoenc_checkpoint
    )
    EDP_CHECKPOINT = (
        args.edp_checkpoint or CHECKPOINT_DIR / DEFAULT_EDP_FILENAME
    ).expanduser().resolve()
    IP2P_MODEL, IP2P_REVISION = args.ip2p_model, args.ip2p_revision
    SCHEDULER_MODEL, SCHEDULER_REVISION = args.scheduler_model, args.scheduler_revision

    csv_path = EMOTIONS_CSV.resolve()
    emotion_encoder_path = EMOTION_ENCODER_CHECKPOINT.resolve()
    unet_path = UNET_CHECKPOINT.resolve()
    edp_path = EDP_CHECKPOINT.resolve()
    rows = load_input_rows(csv_path)
    run_document, hf_contract = build_run_document(
        rows=rows,
        csv_path=csv_path,
        emotion_encoder_path=emotion_encoder_path,
        unet_path=unet_path,
        edp_path=edp_path,
        batch_size=args.batch_size,
        diffusion_steps=args.diffusion_steps,
        allow_download=ALLOW_MODEL_DOWNLOAD,
    )
    print(
        json.dumps(
            {
                "status": "validated",
                "run_signature": run_document["run_signature"],
                "rows": len(rows),
                "batch_size": args.batch_size,
                "diffusion_steps": args.diffusion_steps,
                "checkpoint_step": run_document["contract"]["paired_checkpoints"]["metadata"]["step"],
            },
            indent=2,
        ),
        flush=True,
    )
    if args.validate_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no output directory was modified")
    if torch.cuda.device_count() != 1:
        print(
            f"CUDA exposes {torch.cuda.device_count()} devices; this process uses cuda:0 only",
            flush=True,
        )
    output_dir = args.output_dir.expanduser().resolve()
    prepare_output_directory(output_dir, run_document, args.resume)
    run_inference(
        rows=rows,
        output_dir=output_dir,
        run_document=run_document,
        hf_contract=hf_contract,
        batch_size=args.batch_size,
        diffusion_steps=args.diffusion_steps,
    )


if __name__ == "__main__":
    main()
