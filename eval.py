#!/usr/bin/env python3
"""Evaluate AffectDelta outputs with zero-shot CLIP-8 or the ResNet-18 EDP.

The emotion-distribution backend is explicit: ``clip`` uses zero-shot CLIP,
while ``edp`` uses the eight-class ResNet-18 emotion distribution predictor.
CLIP image features still supply source/output CLIP-I in both modes, and LPIPS
uses the standard pretrained AlexNet backbone from the ``lpips`` package.

The evaluator is designed for long jobs: results are appended as JSONL after
every batch, valid rows are skipped on resume, malformed trailing JSON is
repaired, and source-image predictions/features are cached in SQLite.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sqlite3
import stat
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence, TypeVar

import numpy as np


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
DEFAULT_CLIP_MODEL = "openai/clip-vit-large-patch14"
DEFAULT_PROMPT_TEMPLATES = (
    "an image that evokes {}",
    "an image expressing {}",
    "a visual scene associated with {}",
    "an image with a feeling of {}",
)
DEFAULT_EPSILON = 1e-12
EDP_PREPROCESSING = "PIL_RGB->Resize((224,224))->ToTensor([0,1]);no_normalize"
EDP_ARCHITECTURE = "torchvision_resnet18_fc8"
METRICS = (
    "top1", "jsd_base2", "nap", "delta_cos", "clip_i", "lpips_alex",
    "ssim_source_output", "psnr_source_output_db",
    "ssim_target_output", "psnr_target_output_db",
)


def pixel_metrics(source_path: Path, output_path: Path, target_path: Path) -> dict[str, float | None]:
    """Measure RGB image similarity after bilinear resizing to 224 by 224."""
    from PIL import Image
    from skimage.metrics import structural_similarity

    def load(path):
        with Image.open(path) as image:
            return np.asarray(
                image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR),
                dtype=np.float64,
            ) / 255.0

    generated = load(output_path)
    metrics = {}
    for name, path in (("source", source_path), ("target", target_path)):
        reference = load(path)
        mse = float(np.mean((reference - generated) ** 2))
        # JSON null represents positive infinity for identical images.
        metrics[f"psnr_{name}_output_db"] = -10 * math.log10(mse) if mse > 0 else None
        metrics[f"ssim_{name}_output"] = float(structural_similarity(
            reference, generated, data_range=1.0, channel_axis=2, win_size=7,
            gaussian_weights=False, use_sample_covariance=True,
        ))
    return metrics


def summarize_records(records: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Aggregate every successful record using the fixed eight-class order."""
    if not records:
        return None
    confusion = np.zeros((8, 8), dtype=np.int64)
    for record in records:
        target = int(np.argmax(record["target_probability"]))
        output = int(np.argmax(record["predicted_output_probability"]))
        confusion[target, output] += 1
    true_positive = confusion.diagonal().astype(float)
    support, predicted = confusion.sum(axis=1), confusion.sum(axis=0)
    recall = np.divide(true_positive, support, out=np.zeros(8), where=support > 0)
    f1 = np.divide(2 * true_positive, support + predicted, out=np.zeros(8),
                   where=(support + predicted) > 0)
    metrics = {}
    for name in METRICS:
        values = [record["metrics"][name] for record in records]
        metrics[name] = float(np.mean(values)) if all(value is not None for value in values) else None
    return {
        "count": len(records), "metrics": metrics,
        "correct_top1": int(true_positive.sum()),
        "macro_f1_8classes": float(f1.mean()),
        "balanced_accuracy_present_classes": float(recall[support > 0].mean()),
        "positive_affective_progress_rate": float(np.mean([r["metrics"]["nap"] > 0 for r in records])),
        "source_no_edit_baseline": {
            "top1": float(np.mean([top1_match(r["predicted_source_probability"], r["target_probability"]) for r in records])),
            "jsd_base2": float(np.mean([jensen_shannon_base2(r["predicted_source_probability"], r["target_probability"]) for r in records])),
        },
        "confusion_matrix_target_rows_output_columns": confusion.tolist(),
    }


def write_per_image_csv(path: Path, records: Sequence[dict[str, Any]]) -> None:
    columns = ["key", "source_emotion", "target_emotion", "predicted_output_emotion",
               "source", "target", "output", *METRICS]
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in sorted(records, key=lambda row: row["manifest_index"]):
            writer.writerow({column: record["metrics"][column] if column in METRICS else record[column]
                             for column in columns})
    os.replace(temporary, path)


_InputValue = TypeVar("_InputValue")
_OutputValue = TypeVar("_OutputValue")


class OrderedImageExecutor:
    """Run image-loading work in a bounded pool while preserving input order."""

    def __init__(self, workers: int) -> None:
        if workers < 0:
            raise ValueError("image workers must be non-negative")
        self.workers = workers
        self._executor = (
            ThreadPoolExecutor(max_workers=workers, thread_name_prefix="evaluation-image")
            if workers > 1
            else None
        )

    def map(
        self,
        function: Callable[[_InputValue], _OutputValue],
        values: Iterable[_InputValue],
    ) -> list[_OutputValue]:
        # Results are deliberately consumed in order. Thus output-to-item
        # alignment is identical to the serial path and worker exceptions are
        # raised in the caller, where evaluate_resilient can handle them.
        return self.resolve(self.submit(function, values))

    def submit(
        self,
        function: Callable[[_InputValue], _OutputValue],
        values: Iterable[_InputValue],
    ) -> list[Future[_OutputValue]]:
        """Submit bounded work without waiting, retaining the input ordering.

        Returning futures instead of immediately consuming ``executor.map`` is
        what lets the evaluator prepare the next batch while the GPU evaluates
        the current one.  Serial mode uses already-resolved futures, so callers
        have one code path and still observe errors when results are consumed.
        """

        futures: list[Future[_OutputValue]] = []
        if self._executor is not None:
            return [self._executor.submit(function, value) for value in values]
        for value in values:
            future: Future[_OutputValue] = Future()
            try:
                future.set_result(function(value))
            except BaseException as error:
                future.set_exception(error)
            futures.append(future)
        return futures

    @staticmethod
    def resolve(futures: Iterable[Future[_OutputValue]]) -> list[_OutputValue]:
        # Futures are deliberately consumed in submission order. Thus
        # output-to-item alignment remains identical to the serial evaluator.
        return [future.result() for future in futures]

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None


class PrefetchedImages:
    """A deduplicated, lazily-resolved set of CPU-preprocessed images."""

    def __init__(
        self,
        executor: OrderedImageExecutor,
        function: Callable[[Path], Any],
        paths: Iterable[Path],
    ) -> None:
        # A source can also appear as an output, and repeated manifests can
        # contain the same source. Decode/preprocess each path only once within
        # an in-flight batch while preserving first-seen order.
        unique_paths = tuple(dict.fromkeys(paths))
        futures = executor.submit(function, unique_paths)
        self._futures = dict(zip(unique_paths, futures))

    def get(self, paths: Sequence[Path]) -> list[Any]:
        # Resolve only requested paths. If one corrupt PNG caused a batch to be
        # bisected, unaffected singleton retries can still use their futures.
        return [self._futures[path].result() for path in paths]


def normalize_probability(probability: Sequence[float], name: str = "probability") -> np.ndarray:
    """Validate and normalize one finite, non-negative probability vector."""

    value = np.asarray(probability, dtype=np.float64)
    if value.ndim != 1 or value.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D vector, got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains NaN or infinity")
    if np.any(value < 0.0):
        raise ValueError(f"{name} contains a negative value")
    total = float(value.sum())
    if total <= 0.0:
        raise ValueError(f"{name} has zero total mass")
    return value / total


def jensen_shannon_base2(first: Sequence[float], second: Sequence[float]) -> float:
    """Base-2 Jensen-Shannon divergence, in the closed interval [0, 1]."""

    p = normalize_probability(first, "first probability")
    q = normalize_probability(second, "second probability")
    if p.shape != q.shape:
        raise ValueError(f"probability shapes differ: {p.shape} != {q.shape}")
    midpoint = 0.5 * (p + q)
    p_nonzero = p > 0.0
    q_nonzero = q > 0.0
    p_kl = float(np.sum(p[p_nonzero] * np.log2(p[p_nonzero] / midpoint[p_nonzero])))
    q_kl = float(np.sum(q[q_nonzero] * np.log2(q[q_nonzero] / midpoint[q_nonzero])))
    # Numerical noise can otherwise produce values such as -2e-17 or 1+2e-16.
    return float(np.clip(0.5 * (p_kl + q_kl), 0.0, 1.0))


def normalized_affective_progress(
    predicted_source: Sequence[float],
    predicted_output: Sequence[float],
    target: Sequence[float],
    epsilon: float = DEFAULT_EPSILON,
) -> float:
    """NAP = (JSD(p_hat_s,p_t) - JSD(p_hat_o,p_t)) / (JSD(p_hat_s,p_t)+eps)."""

    if epsilon <= 0.0 or not math.isfinite(epsilon):
        raise ValueError("epsilon must be finite and positive")
    predicted_source_array = normalize_probability(predicted_source, "predicted source")
    predicted_output_array = normalize_probability(predicted_output, "predicted output")
    target_array = normalize_probability(target, "target")
    if not (
        predicted_source_array.shape == predicted_output_array.shape == target_array.shape
    ):
        raise ValueError("NAP probability vector shapes differ")
    source_distance = jensen_shannon_base2(predicted_source_array, target_array)
    output_distance = jensen_shannon_base2(predicted_output_array, target_array)
    return float((source_distance - output_distance) / (source_distance + epsilon))


def delta_cosine(
    predicted_source: Sequence[float],
    predicted_output: Sequence[float],
    source: Sequence[float],
    target: Sequence[float],
    epsilon: float = DEFAULT_EPSILON,
) -> float:
    """Cosine alignment between predicted and annotated emotion changes."""

    if epsilon <= 0.0 or not math.isfinite(epsilon):
        raise ValueError("epsilon must be finite and positive")
    predicted_output_array = normalize_probability(predicted_output, "predicted output")
    predicted_source_array = normalize_probability(predicted_source, "predicted source")
    target_array = normalize_probability(target, "target")
    source_array = normalize_probability(source, "source")
    if not (
        predicted_output_array.shape
        == predicted_source_array.shape
        == target_array.shape
        == source_array.shape
    ):
        raise ValueError("Delta-Cos probability vector shapes differ")
    predicted_delta = predicted_output_array - predicted_source_array
    reference_delta = target_array - source_array
    numerator = float(np.dot(predicted_delta, reference_delta))
    denominator = float(np.linalg.norm(predicted_delta) * np.linalg.norm(reference_delta))
    value = numerator / (denominator + epsilon)
    return float(np.clip(value, -1.0, 1.0))


def top1_match(predicted_output: Sequence[float], target: Sequence[float]) -> int:
    output = normalize_probability(predicted_output)
    reference = normalize_probability(target)
    if output.shape != reference.shape:
        raise ValueError(f"probability shapes differ: {output.shape} != {reference.shape}")
    return int(int(np.argmax(output)) == int(np.argmax(reference)))


@dataclass(frozen=True)
class EmotionRow:
    key: str
    source_path: Path
    target_path: Path
    edit_text: str
    source_probability: np.ndarray
    target_probability: np.ndarray
    source_emotion: str
    target_emotion: str


@dataclass(frozen=True)
class EvaluationItem:
    record_id: str
    manifest_index: int
    metadata: EmotionRow
    output_path: Path
    source_fingerprint: str
    manifest_source: str
    text: str


@dataclass(frozen=True)
class PreparedImage:
    """All CPU-side representations derived from one RGB decode."""

    clip_pixel_values: Any | None
    edp_pixel_values: Any | None
    lpips_pixel_values: Any


def _resolve_existing_path(raw_path: str, bases: Sequence[Path]) -> Path:
    path = Path(raw_path).expanduser()
    if path.is_absolute():
        return Path(os.path.abspath(path))
    # ``Path.resolve`` performs filesystem work even in non-strict mode. A
    # lexical absolute path is enough here and is much faster on Lustre/GPFS.
    candidates = [Path(os.path.abspath(base / path)) for base in bases]
    # CSV source/target paths have one authoritative base. Avoid tens of
    # thousands of needless metadata-server round trips on a shared filesystem.
    if len(candidates) == 1:
        return candidates[0]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def load_emotion_rows(csv_path: Path) -> list[EmotionRow]:
    csv_path = csv_path.expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"emotions CSV does not exist: {csv_path}")
    rows: list[EmotionRow] = []
    seen: set[str] = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "key",
            "source_file",
            "target_file",
            "source_emotion",
            "target_emotion",
            "edit_text",
            *(f"source_{emotion}_probability" for emotion in EMOTIONS),
            *(f"target_{emotion}_probability" for emotion in EMOTIONS),
        }
        missing = sorted(required - set(reader.fieldnames or ()))
        if missing:
            raise ValueError(f"emotions CSV is missing columns: {', '.join(missing)}")
        for line_number, raw in enumerate(reader, start=2):
            key = (raw.get("key") or "").strip()
            if not key:
                raise ValueError(f"empty key at CSV line {line_number}")
            if key in seen:
                raise ValueError(f"duplicate key {key!r} at CSV line {line_number}")
            seen.add(key)
            try:
                source_probability = normalize_probability(
                    [float(raw[f"source_{emotion}_probability"]) for emotion in EMOTIONS],
                    f"source probability at CSV line {line_number}",
                )
                target_probability = normalize_probability(
                    [float(raw[f"target_{emotion}_probability"]) for emotion in EMOTIONS],
                    f"target probability at CSV line {line_number}",
                )
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid emotion probabilities at CSV line {line_number}") from error
            source_emotion = (raw.get("source_emotion") or "").strip().lower()
            target_emotion = (raw.get("target_emotion") or "").strip().lower()
            if source_emotion not in EMOTIONS or target_emotion not in EMOTIONS:
                raise ValueError(f"invalid top-1 emotion at CSV line {line_number}")
            rows.append(
                EmotionRow(
                    key=key,
                    source_path=_resolve_existing_path(raw["source_file"], (csv_path.parent,)),
                    target_path=_resolve_existing_path(raw["target_file"], (csv_path.parent,)),
                    edit_text=(raw.get("edit_text") or "").strip(),
                    source_probability=source_probability,
                    target_probability=target_probability,
                    source_emotion=source_emotion,
                    target_emotion=target_emotion,
                )
            )
    if not rows:
        raise ValueError(f"emotions CSV has no data rows: {csv_path}")
    return rows


def _unique_lookup(pairs: Iterable[tuple[str, EmotionRow]]) -> dict[str, EmotionRow]:
    lookup: dict[str, EmotionRow] = {}
    ambiguous: set[str] = set()
    for key, row in pairs:
        if key in lookup and lookup[key].key != row.key:
            ambiguous.add(key)
        else:
            lookup[key] = row
    for key in ambiguous:
        lookup.pop(key, None)
    return lookup


def _json_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return a content hash, never a weak path/mtime checkpoint identity."""

    if chunk_size <= 0:
        raise ValueError("hash chunk size must be positive")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_edp_checkpoint(
    checkpoint: Path, expected_sha256: str | None = None
) -> tuple[Path, str, int]:
    """Resolve and strongly identify an EDP checkpoint, optionally pinning its hash."""

    resolved = checkpoint.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"EDP checkpoint does not exist: {resolved}")
    actual_sha256 = sha256_file(resolved)
    if expected_sha256 is not None and actual_sha256 != expected_sha256.lower():
        raise ValueError(
            f"EDP checkpoint SHA-256 mismatch for {resolved}: expected "
            f"{expected_sha256.lower()}, got {actual_sha256}"
        )
    return resolved, actual_sha256, resolved.stat().st_size


def build_evaluator_signature(
    *,
    emotion_evaluator: str,
    clip_model: str,
    prompt_templates: Sequence[str],
    edp_checkpoint_sha256: str | None,
    lpips_size: int,
    epsilon: float,
    precision: str,
) -> str:
    """Build the resume/cache signature, including strong EDP weight identity."""

    if emotion_evaluator == "clip":
        payload = {
            "metric_version": 4,
            "clip_model": clip_model,
            "prompt_templates": tuple(prompt_templates),
            "lpips_network": "alex",
            "lpips_size": lpips_size,
            "epsilon": epsilon,
            "precision": precision,
            "emotions": EMOTIONS,
        }
    elif emotion_evaluator == "edp":
        if edp_checkpoint_sha256 is None:
            raise ValueError("EDP signature requires a checkpoint SHA-256")
        payload = {
            "metric_version": 4,
            "emotion_evaluator": "edp",
            "edp_architecture": EDP_ARCHITECTURE,
            "edp_preprocessing": EDP_PREPROCESSING,
            "edp_checkpoint_sha256": edp_checkpoint_sha256,
            "edp_precision": "fp32",
            "clip_model_for_clip_i": clip_model,
            "lpips_network": "alex",
            "lpips_size": lpips_size,
            "epsilon": epsilon,
            "clip_precision": precision,
            "emotions": EMOTIONS,
        }
    else:
        raise ValueError(f"unsupported emotion evaluator: {emotion_evaluator}")
    return _json_hash(payload)


def _file_identity(path: Path) -> dict[str, Any]:
    file_stat = path.stat()
    if not stat.S_ISREG(file_stat.st_mode):
        raise FileNotFoundError(f"path is not a regular file: {path}")
    return {
        "path": os.path.abspath(path),
        "size": file_stat.st_size,
        "mtime_ns": file_stat.st_mtime_ns,
    }


def load_evaluation_items(
    manifest_path: Path,
    csv_path: Path,
    rows: Sequence[EmotionRow],
) -> list[EvaluationItem]:
    manifest_path = manifest_path.expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Output manifest does not exist: {manifest_path}")
    by_key = {row.key: row for row in rows}
    by_source = {str(row.source_path): row for row in rows}
    by_name = _unique_lookup((row.source_path.name, row) for row in rows)
    by_stem = _unique_lookup((row.source_path.stem, row) for row in rows)
    items: list[EvaluationItem] = []
    # Accept standard output/source field names across JSONL manifests.
    output_fields = ("output", "output_path", "output_file", "result", "generated")
    source_fields = ("content", "source", "source_path", "source_file", "input")
    with manifest_path.open("r", encoding="utf-8") as handle:
        for manifest_index, line in enumerate(handle):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid JSON at manifest line {manifest_index + 1}: {error}"
                ) from error
            if not isinstance(record, dict):
                raise ValueError(f"manifest line {manifest_index + 1} is not an object")
            if record.get("record_type") in {"run", "run_header", "metadata"}:
                continue
            output_raw = next((record.get(field) for field in output_fields if record.get(field)), None)
            if not isinstance(output_raw, str):
                raise ValueError(f"manifest line {manifest_index + 1} has no output path")
            output_path = _resolve_existing_path(
                output_raw, (manifest_path.parent, csv_path.parent)
            )
            try:
                output_identity = _file_identity(output_path)
            except (FileNotFoundError, OSError) as error:
                raise FileNotFoundError(
                    f"output at manifest line {manifest_index + 1} does not exist: {output_path}"
                ) from error
            source_raw = next((record.get(field) for field in source_fields if record.get(field)), "")
            explicit_key = str(record.get("key") or record.get("sample_key") or "").strip()
            row = by_key.get(explicit_key) if explicit_key else None
            resolved_source: Path | None = None
            if isinstance(source_raw, str) and source_raw:
                resolved_source = _resolve_existing_path(
                    source_raw, (manifest_path.parent, csv_path.parent)
                )
                if row is None:
                    row = by_source.get(str(resolved_source))
                if row is None:
                    row = by_name.get(resolved_source.name) or by_stem.get(resolved_source.stem)
            if row is None:
                raise ValueError(
                    f"cannot match manifest line {manifest_index + 1} to emotions.csv; "
                    "add a 'key' field or a content/source path whose filename is the sample key"
                )
            if resolved_source is not None and resolved_source.resolve() != row.source_path.resolve():
                raise ValueError(f"manifest source path differs from the CSV for key {row.key}")
            try:
                source_identity = _file_identity(row.source_path)
            except (FileNotFoundError, OSError) as error:
                raise FileNotFoundError(
                    f"source image for key {row.key} does not exist: {row.source_path}"
                ) from error
            text = str(record.get("text") or record.get("prompt") or record.get("description") or "")
            identity = {
                "key": row.key,
                "output": output_identity,
                "source": source_identity,
                "target": _file_identity(row.target_path),
                "source_probability": row.source_probability.tolist(),
                "target_probability": row.target_probability.tolist(),
                "source_emotion": row.source_emotion,
                "target_emotion": row.target_emotion,
                "text": text,
            }
            items.append(
                EvaluationItem(
                    record_id=_json_hash(identity),
                    manifest_index=manifest_index,
                    metadata=row,
                    output_path=output_path,
                    source_fingerprint=_json_hash(source_identity),
                    manifest_source=str(resolved_source or source_raw),
                    text=text,
                )
            )
    if not items:
        raise ValueError(f"manifest has no evaluable records: {manifest_path}")
    keys = [item.metadata.key for item in items]
    if len(keys) != len(set(keys)) or set(keys) != set(by_key):
        raise ValueError("Manifest must contain exactly one output for every input CSV key")
    return items


def repair_and_read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL, truncating only an incomplete final row left by a killed job."""

    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    valid_bytes = 0
    with path.open("rb") as handle:
        lines = handle.readlines()
    for index, line in enumerate(lines):
        if not line.strip():
            valid_bytes += len(line)
            continue
        try:
            record = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            if index != len(lines) - 1:
                raise ValueError(f"invalid non-final JSONL row {index + 1} in {path}") from error
            print(f"warning: truncating incomplete final JSONL row in {path}", file=sys.stderr)
            with path.open("r+b") as handle:
                handle.truncate(valid_bytes)
            break
        if not isinstance(record, dict):
            raise ValueError(f"JSONL row {index + 1} in {path} is not an object")
        records.append(record)
        valid_bytes += len(line)
    return records


class SourceCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # A shared cache may be populated by one method while another method
        # starts. WAL plus a bounded busy timeout avoids transient lock errors
        # without weakening the cache key or resume contract.
        self.connection = sqlite3.connect(path, timeout=60.0)
        self.connection.execute("PRAGMA busy_timeout=60000")
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS source_features (
                evaluator_signature TEXT NOT NULL,
                source_fingerprint TEXT NOT NULL,
                source_path TEXT NOT NULL,
                probabilities BLOB NOT NULL,
                clip_feature BLOB NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (evaluator_signature, source_fingerprint)
            )
            """
        )

    def get(self, signature: str, fingerprint: str) -> tuple[np.ndarray, np.ndarray] | None:
        row = self.connection.execute(
            "SELECT probabilities, clip_feature FROM source_features "
            "WHERE evaluator_signature=? AND source_fingerprint=?",
            (signature, fingerprint),
        ).fetchone()
        if row is None:
            return None
        probability = np.frombuffer(row[0], dtype=np.float32).copy()
        feature = np.frombuffer(row[1], dtype=np.float32).copy()
        if probability.shape != (len(EMOTIONS),) or feature.ndim != 1 or feature.size == 0:
            raise ValueError("source cache contains an invalid tensor shape")
        return probability.astype(np.float64), feature

    def put(
        self,
        signature: str,
        fingerprint: str,
        source_path: Path,
        probability: np.ndarray,
        feature: np.ndarray,
    ) -> None:
        self.connection.execute(
            "INSERT OR REPLACE INTO source_features VALUES (?, ?, ?, ?, ?, ?)",
            (
                signature,
                fingerprint,
                str(source_path),
                np.asarray(probability, dtype=np.float32).tobytes(),
                np.asarray(feature, dtype=np.float32).tobytes(),
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def commit(self) -> None:
        self.connection.commit()

    def close(self) -> None:
        self.connection.commit()
        self.connection.close()


class EdpEmotionPredictor:
    """Eight-class ResNet-18 emotion distribution predictor (EDP).

    Uses torchvision ResNet-18 with an eight-output linear classification head
    in ``EMOTIONS`` order, RGB resize to 224x224, ``ToTensor`` in ``[0, 1]``,
    float32 logits, and softmax normalization.
    """

    def __init__(self, checkpoint: Path, device: Any) -> None:
        try:
            import torch
            import torch.nn as nn
            from torchvision import models, transforms
        except ImportError as error:
            raise RuntimeError(
                "EDP evaluation requires torch and torchvision from "
                "requirements-lock.txt"
            ) from error

        self.torch = torch
        self.device = device
        self.preprocess = transforms.Compose(
            [transforms.Resize((224, 224)), transforms.ToTensor()]
        )
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(in_features=512, out_features=len(EMOTIONS), bias=True)
        load_kwargs: dict[str, Any] = {"map_location": "cpu"}
        try:
            state = torch.load(checkpoint, weights_only=True, **load_kwargs)
        except TypeError:  # PyTorch < 2.0 has no weights_only argument.
            state = torch.load(checkpoint, **load_kwargs)
        if not isinstance(state, dict):
            raise TypeError(
                f"EDP checkpoint must be a raw state_dict, got {type(state).__name__}"
            )
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as error:
            raise ValueError(
                f"EDP checkpoint does not match {EDP_ARCHITECTURE}: {checkpoint}"
            ) from error
        self.model = model.requires_grad_(False).eval().to(device=device, dtype=torch.float32)

    def predict_tensors(self, inputs: Sequence[Any]) -> np.ndarray:
        if not inputs:
            return np.empty((0, len(EMOTIONS)), dtype=np.float64)
        batch = self.torch.stack(list(inputs)).to(
            device=self.device, dtype=self.torch.float32
        )
        with self.torch.inference_mode():
            logits = self.model(batch)
            if logits.ndim != 2 or logits.shape[1] != len(EMOTIONS):
                raise ValueError(
                    f"EDP returned logits shape {tuple(logits.shape)}, expected (N,8)"
                )
            probabilities = self.torch.softmax(logits, dim=1)
        result = probabilities.cpu().numpy().astype(np.float64)
        if not np.isfinite(result).all():
            raise ValueError("EDP returned a non-finite probability")
        return result

    def predict_pil(self, images: Sequence[Any]) -> np.ndarray:
        """Compatibility wrapper for callers that have not preprocessed yet."""

        return self.predict_tensors([self.preprocess(image) for image in images])


class IndependentClipEvaluator:
    """CLIP-I/LPIPS evaluator with either CLIP-8 or EDP emotion predictions."""

    def __init__(
        self,
        model_name: str,
        prompt_templates: Sequence[str],
        device_name: str,
        precision: str,
        allow_download: bool,
        torch_home: Path | None,
        lpips_size: int,
        image_workers: int = 8,
        emotion_evaluator: str = "clip",
        edp_checkpoint: Path | None = None,
    ) -> None:
        if torch_home is not None:
            os.environ["TORCH_HOME"] = str(torch_home.expanduser().resolve())
        try:
            import torch
            import torch.nn.functional as torch_functional
            from PIL import Image
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as error:
            raise RuntimeError(
                "missing evaluation dependency; install requirements-lock.txt "
                "(including torch, transformers, Pillow and lpips)"
            ) from error
        try:
            import lpips
        except ImportError as error:
            raise RuntimeError(
                "missing package 'lpips'; install lpips>=0.1.4. Standard LPIPS also "
                "needs pretrained AlexNet weights in the Torch cache."
            ) from error

        self.torch = torch
        self.functional = torch_functional
        self.Image = Image
        if device_name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
        self.device = torch.device(
            "cuda" if device_name == "auto" and torch.cuda.is_available() else
            "cpu" if device_name == "auto" else device_name
        )
        resolved_precision = precision
        if precision == "auto":
            resolved_precision = "fp16" if self.device.type == "cuda" else "fp32"
        if resolved_precision == "fp16" and self.device.type != "cuda":
            raise ValueError("fp16 evaluation is supported only on CUDA; use --precision fp32")
        self.dtype = torch.float16 if resolved_precision == "fp16" else torch.float32
        self.precision = resolved_precision
        self.lpips_size = lpips_size
        if emotion_evaluator not in {"clip", "edp"}:
            raise ValueError(f"unsupported emotion evaluator: {emotion_evaluator}")
        self.emotion_evaluator = emotion_evaluator

        local_only = not allow_download
        model_path = Path(model_name).expanduser()
        if model_path.exists():
            model_name = str(model_path.resolve())
        try:
            self.processor = CLIPProcessor.from_pretrained(
                model_name, local_files_only=local_only
            )
            self.model = CLIPModel.from_pretrained(
                model_name, local_files_only=local_only
            )
        except OSError as error:
            mode = "local path/cache" if local_only else "path, cache, or model hub"
            raise RuntimeError(
                f"cannot load CLIP model {model_name!r} from {mode}. Pass a local "
                "--clip-model path, pre-populate the Hugging Face cache, or explicitly "
                "use --allow-model-download."
            ) from error
        self.model.requires_grad_(False).eval().to(device=self.device, dtype=self.dtype)
        try:
            self.lpips_model = lpips.LPIPS(net="alex", verbose=False)
        except Exception as error:
            raise RuntimeError(
                "cannot initialize standard LPIPS-AlexNet. Ensure lpips is installed and "
                "the ImageNet AlexNet checkpoint is present under $TORCH_HOME/hub/checkpoints "
                "(or point --torch-home at an existing cache)."
            ) from error
        self.lpips_model.requires_grad_(False).eval().to(self.device)
        self.prompt_templates = tuple(prompt_templates)
        self.class_features = None
        self.logit_scale = None
        self.edp = None
        if emotion_evaluator == "clip":
            self.class_features = self._build_class_features()
            self.logit_scale = float(self.model.logit_scale.detach().float().exp().cpu())
        else:
            if edp_checkpoint is None:
                raise ValueError("EDP evaluation requires an EDP checkpoint")
            self.edp = EdpEmotionPredictor(edp_checkpoint, self.device)
        self.image_executor = OrderedImageExecutor(image_workers)

    def close(self) -> None:
        self.image_executor.close()

    def _build_class_features(self):
        torch = self.torch
        prompts = [template.format(emotion) for emotion in EMOTIONS for template in self.prompt_templates]
        encoded = self.processor(text=prompts, padding=True, truncation=True, return_tensors="pt")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.inference_mode():
            features = self.model.get_text_features(**encoded)
            # Transformers 5 returns an object whose pooler_output is already projected.
            if not torch.is_tensor(features):
                features = features.pooler_output
            features = features.float()
        features = self.functional.normalize(features, dim=-1)
        features = features.reshape(len(EMOTIONS), len(self.prompt_templates), -1).mean(dim=1)
        return self.functional.normalize(features, dim=-1)

    def _prepare_image(
        self, path: Path, include_feature_inputs: bool = True
    ) -> PreparedImage:
        """Decode once, then perform all resizing/normalization on a CPU worker."""

        with self.Image.open(path) as image:
            rgb = image.convert("RGB")
        clip_pixel_values = (
            self.processor(images=rgb, return_tensors="pt")["pixel_values"][0].contiguous()
            if include_feature_inputs
            else None
        )
        edp_pixel_values = (
            self.edp.preprocess(rgb).contiguous()
            if include_feature_inputs and self.edp is not None
            else None
        )
        resampling = getattr(self.Image, "Resampling", self.Image).LANCZOS
        lpips_image = rgb.resize((self.lpips_size, self.lpips_size), resampling)
        lpips_array = np.asarray(lpips_image, dtype=np.float32).copy()
        lpips_pixel_values = (
            self.torch.from_numpy(lpips_array).permute(2, 0, 1) / 127.5 - 1.0
        ).contiguous()
        return PreparedImage(
            clip_pixel_values=clip_pixel_values,
            edp_pixel_values=edp_pixel_values,
            lpips_pixel_values=lpips_pixel_values,
        )

    def prefetch_images(
        self,
        paths: Iterable[Path],
        feature_paths: Iterable[Path] | None = None,
    ) -> PrefetchedImages:
        """Begin bounded CPU decode/preprocessing without synchronizing.

        ``feature_paths`` controls which images need CLIP/EDP CPU tensors. All
        images get an LPIPS tensor. This lets source-cache hits skip two
        unnecessary resizes while still decoding the source once for LPIPS.
        """

        path_values = tuple(paths)
        feature_path_set = set(path_values if feature_paths is None else feature_paths)

        def prepare(path: Path) -> PreparedImage:
            return self._prepare_image(path, path in feature_path_set)

        return PrefetchedImages(self.image_executor, prepare, path_values)

    def encode_prepared(
        self, images: Sequence[PreparedImage]
    ) -> tuple[np.ndarray, np.ndarray]:
        if not images:
            return np.empty((0, len(EMOTIONS))), np.empty((0, 0))
        if any(image.clip_pixel_values is None for image in images):
            raise RuntimeError("CLIP CPU preprocessing is missing")
        pixel_values = self.torch.stack(
            [image.clip_pixel_values for image in images]
        ).to(device=self.device, dtype=self.dtype)
        with self.torch.inference_mode():
            features = self.model.get_image_features(pixel_values=pixel_values)
            # Preserve the original projected CLIP embedding across API versions.
            if not self.torch.is_tensor(features):
                features = features.pooler_output
            features = features.float()
            features = self.functional.normalize(features, dim=-1)
            if self.emotion_evaluator == "clip":
                assert self.logit_scale is not None and self.class_features is not None
                probabilities = self.torch.softmax(
                    self.logit_scale * features @ self.class_features.T, dim=-1
                ).cpu().numpy().astype(np.float64)
            else:
                assert self.edp is not None
                edp_inputs = [image.edp_pixel_values for image in images]
                if any(value is None for value in edp_inputs):
                    raise RuntimeError("EDP CPU preprocessing is missing")
                probabilities = self.edp.predict_tensors(edp_inputs)
        return probabilities, features.cpu().numpy().astype(np.float32)

    def encode_images(self, paths: Sequence[Path]) -> tuple[np.ndarray, np.ndarray]:
        """Synchronous compatibility wrapper around the prefetch pipeline."""

        if not paths:
            return np.empty((0, len(EMOTIONS))), np.empty((0, 0))
        prefetched = self.prefetch_images(paths)
        return self.encode_prepared(prefetched.get(paths))

    def lpips_prepared(
        self,
        source_images: Sequence[PreparedImage],
        output_images: Sequence[PreparedImage],
    ) -> np.ndarray:
        if len(source_images) != len(output_images):
            raise ValueError("LPIPS source/output batch lengths differ")
        tensors = (
            self.torch.stack(
                [image.lpips_pixel_values for image in source_images]
            ).to(self.device),
            self.torch.stack(
                [image.lpips_pixel_values for image in output_images]
            ).to(self.device),
        )
        with self.torch.inference_mode():
            distance = self.lpips_model(tensors[0], tensors[1]).float().reshape(
                len(source_images), -1
            )
        return distance.mean(dim=1).cpu().numpy().astype(np.float64)

    def lpips(self, source_paths: Sequence[Path], output_paths: Sequence[Path]) -> np.ndarray:
        """Synchronous compatibility wrapper around the prefetch pipeline."""

        if len(source_paths) != len(output_paths):
            raise ValueError("LPIPS source/output batch lengths differ")
        prefetched = self.prefetch_images(
            [*source_paths, *output_paths], feature_paths=()
        )
        return self.lpips_prepared(
            prefetched.get(source_paths), prefetched.get(output_paths)
        )


def _rounded(values: Sequence[float]) -> list[float]:
    return [round(float(value), 10) for value in values]


def append_records(path: Path, records: Sequence[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def build_summary(
    results_path: Path,
    signature: str,
    expected_record_ids: set[str],
    configuration: dict[str, Any],
) -> dict[str, Any]:
    latest: dict[str, dict[str, Any]] = {}
    for record in repair_and_read_jsonl(results_path):
        if (
            record.get("evaluator_signature") == signature
            and record.get("record_id") in expected_record_ids
        ):
            latest[record["record_id"]] = record
    successful = [record for record in latest.values() if record.get("status") == "ok"]
    failures = [record for record in latest.values() if record.get("status") == "error"]
    metric_names = ("top1", "jsd_base2", "nap", "delta_cos", "clip_i", "lpips_alex")
    means = {
        name: (float(np.mean([float(record["metrics"][name]) for record in successful])) if successful else None)
        for name in metric_names
    }
    overall = summarize_records(successful)
    write_per_image_csv(results_path.parent / "per_image_metrics.csv", successful)
    return {
        "status": "complete" if len(successful) == len(expected_record_ids) else "partial",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "expected_records": len(expected_record_ids),
        "successful_records": len(successful),
        "error_records": len(failures),
        "remaining_records": max(0, len(expected_record_ids) - len(successful)),
        "metrics": {
            "top1_accuracy": means["top1"],
            "jsd_base2_mean": means["jsd_base2"],
            "nap_mean": means["nap"],
            "delta_cos_mean": means["delta_cos"],
            "clip_i_mean": means["clip_i"],
            "lpips_alex_mean": means["lpips_alex"],
            **({name: overall["metrics"][name] for name in METRICS[6:]} if overall else {}),
            "macro_f1_8classes": overall["macro_f1_8classes"] if overall else None,
            "balanced_accuracy_present_classes": overall["balanced_accuracy_present_classes"] if overall else None,
        },
        "overall": overall,
        "by_edit_group": {
            group: summarize_records(group_records)
            for group, within in (("within", True), ("cross", False))
            if (group_records := [r for r in successful if (r["source_emotion"] == r["target_emotion"]) == within])
        },
        "by_target_emotion": {
            emotion: summarize_records(emotion_records)
            for emotion in EMOTIONS
            if (emotion_records := [r for r in successful if r["target_emotion"] == emotion])
        },
        "emotion_order": list(EMOTIONS),
        "definitions": {
            "top1": "argmax(p_hat_output) == argmax(p_target)",
            "jsd_base2": "JSD_base2(p_hat_output, p_target)",
            "nap": "[JSD_base2(p_hat_source,p_target)-JSD_base2(p_hat_output,p_target)]/[JSD_base2(p_hat_source,p_target)+epsilon]",
            "delta_cos": "dot(p_hat_output-p_hat_source,p_target-p_source)/[norm(p_hat_output-p_hat_source)*norm(p_target-p_source)+epsilon]",
            "clip_i": "cosine(CLIP_image(source), CLIP_image(output))",
            "lpips_alex": "standard pretrained LPIPS AlexNet(source, output)",
            "ssim": "RGB 224x224; PIL bilinear; uniform 7x7 window; sample covariance; data_range=1",
            "psnr": "arithmetic mean of per-image dB at RGB 224x224; JSON null means positive infinity",
            "macro_f1_8classes": "mean class F1 over all eight classes; undefined class F1 is zero",
            "balanced_accuracy_present_classes": "mean recall over target classes present in the input",
        },
        "configuration": configuration,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate generated AffectDelta images: emotion, CLIP-I, LPIPS, SSIM, and PSNR."
    )
    parser.add_argument("--emotions-csv", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--evaluation-dir",
        type=Path,
        help="default: <manifest directory>/evaluation_<emotion evaluator>",
    )
    parser.add_argument(
        "--emotion-evaluator",
        choices=("clip", "edp"),
        default="clip",
        help="source/output emotion distribution model (default: clip)",
    )
    parser.add_argument(
        "--edp-checkpoint",
        type=Path,
        help="raw ResNet-18 state_dict; required with --emotion-evaluator edp",
    )
    parser.add_argument(
        "--expected-edp-sha256",
        help="optional 64-hex pin; abort before resume if the EDP content differs",
    )
    parser.add_argument("--clip-model", default=DEFAULT_CLIP_MODEL)
    parser.add_argument("--clip-revision", default="32bd64288804d66eefd0ccbe215aa642df71cc41",
                        help="pinned CLIP revision; ignored when --clip-model is a local directory")
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="allow Hugging Face/torch to fetch missing weights; default is local/cache only",
    )
    parser.add_argument("--torch-home", type=Path, help="Torch cache containing AlexNet weights")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--image-workers",
        type=int,
        default=8,
        help=(
            "bounded PNG decode/CLIP+EDP+LPIPS preprocess threads; 0 or 1 "
            "uses serial loading (default: 8)"
        ),
    )
    parser.add_argument(
        "--prefetch-batches",
        type=int,
        default=1,
        help=(
            "number of future batches CPU-prepared while the GPU evaluates the "
            "current batch; 0 disables lookahead (default: 1)"
        ),
    )
    parser.add_argument(
        "--source-cache",
        type=Path,
        help=(
            "shared SQLite cache for source EDP/CLIP features; default: "
            "<evaluation-dir>/source_cache.sqlite3"
        ),
    )
    parser.add_argument("--lpips-size", type=int, default=256)
    parser.add_argument("--epsilon", type=float, default=DEFAULT_EPSILON)
    parser.add_argument(
        "--prompt-template",
        action="append",
        help="zero-shot template containing one '{}' placeholder; repeat to ensemble",
    )
    parser.add_argument("--summary-every", type=int, default=1000)
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.image_workers < 0:
        parser.error("--image-workers must be non-negative")
    if args.prefetch_batches < 0:
        parser.error("--prefetch-batches must be non-negative")
    if args.lpips_size <= 0:
        parser.error("--lpips-size must be positive")
    if args.summary_every <= 0:
        parser.error("--summary-every must be positive")
    if args.epsilon <= 0.0 or not math.isfinite(args.epsilon):
        parser.error("--epsilon must be finite and positive")
    if args.emotion_evaluator == "edp" and args.edp_checkpoint is None:
        parser.error("--emotion-evaluator edp requires --edp-checkpoint")
    if args.emotion_evaluator != "edp" and args.edp_checkpoint is not None:
        parser.error("--edp-checkpoint is only valid with --emotion-evaluator edp")
    if args.emotion_evaluator == "edp" and args.prompt_template:
        parser.error("--prompt-template is only valid with --emotion-evaluator clip")
    if args.expected_edp_sha256 is not None:
        expected_hash = args.expected_edp_sha256.lower()
        if len(expected_hash) != 64 or any(
            character not in "0123456789abcdef" for character in expected_hash
        ):
            parser.error("--expected-edp-sha256 must contain exactly 64 hexadecimal characters")
        if args.emotion_evaluator != "edp":
            parser.error("--expected-edp-sha256 is only valid with --emotion-evaluator edp")
        args.expected_edp_sha256 = expected_hash
    templates = tuple(args.prompt_template or DEFAULT_PROMPT_TEMPLATES)
    if any(template.count("{}") != 1 for template in templates):
        parser.error("every --prompt-template must contain exactly one '{}' placeholder")
    args.prompt_templates = templates
    return args


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    csv_path = args.emotions_csv.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    clip_model_path = Path(args.clip_model).expanduser()
    resolved_clip_model = (
        str(clip_model_path.resolve()) if clip_model_path.exists() else args.clip_model
    )
    if not clip_model_path.exists():
        from huggingface_hub import snapshot_download
        resolved_clip_model = snapshot_download(
            args.clip_model, revision=args.clip_revision,
            local_files_only=not args.allow_model_download)
    edp_checkpoint: Path | None = None
    edp_sha256: str | None = None
    edp_size: int | None = None
    if args.emotion_evaluator == "edp":
        assert args.edp_checkpoint is not None
        # Verify the actual bytes before touching an evaluation directory or
        # reading prior resume state.
        edp_checkpoint, edp_sha256, edp_size = resolve_edp_checkpoint(
            args.edp_checkpoint, args.expected_edp_sha256
        )
    evaluation_dir = (
        args.evaluation_dir.expanduser().resolve()
        if args.evaluation_dir
        else manifest_path.parent / (
            "evaluation_edp" if args.emotion_evaluator == "edp" else "evaluation_clip8"
        )
    )
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    results_path = evaluation_dir / "results.jsonl"
    summary_path = evaluation_dir / "summary.json"
    cache_path = (
        args.source_cache.expanduser().resolve()
        if args.source_cache is not None
        else evaluation_dir / "source_cache.sqlite3"
    )

    rows = load_emotion_rows(csv_path)
    items = load_evaluation_items(manifest_path, csv_path, rows)
    expected_record_ids = {item.record_id for item in items}
    if len(expected_record_ids) != len(items):
        raise ValueError(
            "manifest contains duplicate evaluations with the same key, source, output, and text"
        )
    configuration = {
        "emotions": list(EMOTIONS),
        "emotion_evaluator": args.emotion_evaluator,
        "clip_model": resolved_clip_model,
        "prompt_templates": (
            list(args.prompt_templates) if args.emotion_evaluator == "clip" else None
        ),
        "edp_architecture": EDP_ARCHITECTURE if edp_checkpoint is not None else None,
        "edp_preprocessing": EDP_PREPROCESSING if edp_checkpoint is not None else None,
        "edp_checkpoint": str(edp_checkpoint) if edp_checkpoint is not None else None,
        "edp_checkpoint_sha256": edp_sha256,
        "edp_checkpoint_bytes": edp_size,
        "edp_precision": "fp32" if edp_checkpoint is not None else None,
        "lpips_network": "alex",
        "lpips_size": args.lpips_size,
        "epsilon": args.epsilon,
        "precision": args.precision,
        "batch_size": args.batch_size,
        "image_workers": args.image_workers,
        "prefetch_batches": args.prefetch_batches,
        "source_cache": str(cache_path),
        "emotions_csv": str(csv_path),
        "manifest": str(manifest_path),
    }
    signature = build_evaluator_signature(
        emotion_evaluator=args.emotion_evaluator,
        clip_model=resolved_clip_model,
        prompt_templates=args.prompt_templates,
        edp_checkpoint_sha256=edp_sha256,
        lpips_size=args.lpips_size,
        epsilon=args.epsilon,
        precision=args.precision,
    )
    previous = repair_and_read_jsonl(results_path)
    completed = {
        record.get("record_id")
        for record in previous
        if record.get("evaluator_signature") == signature and record.get("status") == "ok"
    }
    pending = [item for item in items if item.record_id not in completed]
    print(
        f"records={len(items)} completed={len(items) - len(pending)} pending={len(pending)} "
        f"evaluation_dir={evaluation_dir}",
        flush=True,
    )
    if not pending:
        summary = build_summary(results_path, signature, expected_record_ids, configuration)
        atomic_write_json(summary_path, summary)
        print(f"summary={summary_path}")
        return

    evaluator = IndependentClipEvaluator(
        model_name=resolved_clip_model,
        prompt_templates=args.prompt_templates,
        device_name=args.device,
        precision=args.precision,
        allow_download=args.allow_model_download,
        torch_home=args.torch_home,
        lpips_size=args.lpips_size,
        image_workers=args.image_workers,
        emotion_evaluator=args.emotion_evaluator,
        edp_checkpoint=edp_checkpoint,
    )
    configuration["resolved_device"] = str(evaluator.device)
    configuration["resolved_precision"] = evaluator.precision
    cache = SourceCache(cache_path)
    produced = 0

    def evaluate_batch(
        batch: Sequence[EvaluationItem],
        prefetched: PrefetchedImages,
        prefetched_source_values: dict[str, tuple[np.ndarray, np.ndarray]],
        prefetched_missing: dict[str, Path],
    ) -> None:
        nonlocal produced
        fingerprints = [item.source_fingerprint for item in batch]
        fingerprint_set = set(fingerprints)
        source_values = {
            fingerprint: value
            for fingerprint, value in prefetched_source_values.items()
            if fingerprint in fingerprint_set
        }
        missing = {
            fingerprint: path
            for fingerprint, path in prefetched_missing.items()
            if fingerprint in fingerprint_set
        }
        if missing:
            missing_keys = list(missing)
            missing_paths = [missing[key] for key in missing_keys]
            probabilities, features = evaluator.encode_prepared(
                prefetched.get(missing_paths)
            )
            for index, fingerprint in enumerate(missing_keys):
                value = (probabilities[index], features[index])
                source_values[fingerprint] = value
                cache.put(signature, fingerprint, missing[fingerprint], *value)
            cache.commit()
        source_paths = [item.metadata.source_path for item in batch]
        output_paths = [item.output_path for item in batch]
        source_images = prefetched.get(source_paths)
        output_images = prefetched.get(output_paths)
        output_probabilities, output_features = evaluator.encode_prepared(
            output_images
        )
        lpips_values = evaluator.lpips_prepared(
            source_images,
            output_images,
        )
        records = []
        for index, (item, fingerprint) in enumerate(zip(batch, fingerprints)):
            predicted_source, source_feature = source_values[fingerprint]
            predicted_output = output_probabilities[index]
            target = item.metadata.target_probability
            source = item.metadata.source_probability
            clip_i = float(np.clip(np.dot(source_feature, output_features[index]), -1.0, 1.0))
            metric = {
                "top1": top1_match(predicted_output, target),
                "jsd_base2": jensen_shannon_base2(predicted_output, target),
                "nap": normalized_affective_progress(
                    predicted_source, predicted_output, target, args.epsilon
                ),
                "delta_cos": delta_cosine(
                    predicted_source, predicted_output, source, target, args.epsilon
                ),
                "clip_i": clip_i,
                "lpips_alex": float(lpips_values[index]),
            }
            metric.update(pixel_metrics(item.metadata.source_path, item.output_path, item.metadata.target_path))
            records.append(
                {
                    "status": "ok",
                    "record_id": item.record_id,
                    "evaluator_signature": signature,
                    "emotion_evaluator": args.emotion_evaluator,
                    "manifest_index": item.manifest_index,
                    "key": item.metadata.key,
                    "source": str(item.metadata.source_path),
                    "target": str(item.metadata.target_path),
                    "output": str(item.output_path),
                    "text": item.text,
                    "source_emotion": item.metadata.source_emotion,
                    "target_emotion": item.metadata.target_emotion,
                    "predicted_source_emotion": EMOTIONS[int(np.argmax(predicted_source))],
                    "predicted_output_emotion": EMOTIONS[int(np.argmax(predicted_output))],
                    "source_probability": _rounded(source),
                    "target_probability": _rounded(target),
                    "predicted_source_probability": _rounded(predicted_source),
                    "predicted_output_probability": _rounded(predicted_output),
                    "metrics": metric,
                    "evaluated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
        append_records(results_path, records)
        produced += len(records)
        if produced % args.summary_every < len(records):
            atomic_write_json(
                summary_path,
                build_summary(results_path, signature, expected_record_ids, configuration),
            )
        print(
            f"evaluated={min(len(items), len(items) - len(pending) + produced)}/{len(items)}",
            flush=True,
        )

    def evaluate_resilient(
        batch: Sequence[EvaluationItem],
        prefetched: PrefetchedImages,
        prefetched_source_values: dict[str, tuple[np.ndarray, np.ndarray]],
        prefetched_missing: dict[str, Path],
    ) -> None:
        nonlocal produced
        try:
            evaluate_batch(
                batch,
                prefetched,
                prefetched_source_values,
                prefetched_missing,
            )
        except Exception as error:
            if args.fail_fast:
                raise
            if len(batch) > 1:
                midpoint = len(batch) // 2
                evaluate_resilient(
                    batch[:midpoint],
                    prefetched,
                    prefetched_source_values,
                    prefetched_missing,
                )
                evaluate_resilient(
                    batch[midpoint:],
                    prefetched,
                    prefetched_source_values,
                    prefetched_missing,
                )
                return
            item = batch[0]
            append_records(
                results_path,
                [
                    {
                        "status": "error",
                        "record_id": item.record_id,
                        "evaluator_signature": signature,
                        "emotion_evaluator": args.emotion_evaluator,
                        "manifest_index": item.manifest_index,
                        "key": item.metadata.key,
                        "source": str(item.metadata.source_path),
                        "output": str(item.output_path),
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "evaluated_at": datetime.now(timezone.utc).isoformat(),
                    }
                ],
            )
            produced += 1
            print(f"error key={item.metadata.key}: {error}", file=sys.stderr, flush=True)

    try:
        batches = [
            pending[offset : offset + args.batch_size]
            for offset in range(0, len(pending), args.batch_size)
        ]

        def prefetch_batch(
            batch: Sequence[EvaluationItem],
        ) -> tuple[
            Sequence[EvaluationItem],
            PrefetchedImages,
            dict[str, tuple[np.ndarray, np.ndarray]],
            dict[str, Path],
        ]:
            source_values: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            missing: dict[str, Path] = {}
            for item in batch:
                fingerprint = item.source_fingerprint
                cached = cache.get(signature, fingerprint)
                if cached is None:
                    missing[fingerprint] = item.metadata.source_path
                else:
                    source_values[fingerprint] = cached
            paths = [item.metadata.source_path for item in batch]
            output_paths = [item.output_path for item in batch]
            paths.extend(output_paths)
            feature_paths = [*missing.values(), *output_paths]
            return (
                batch,
                evaluator.prefetch_images(paths, feature_paths=feature_paths),
                source_values,
                missing,
            )

        # Keep only a bounded lookahead in memory. Future batches are submitted
        # before the current GPU work and are consumed strictly in manifest
        # order. With --prefetch-batches 0 this degenerates to the synchronous
        # path while retaining identical metric and error handling code.
        in_flight = [
            prefetch_batch(batch)
            for batch in batches[: min(len(batches), args.prefetch_batches + 1)]
        ]
        next_batch = len(in_flight)
        while in_flight:
            batch, prefetched, source_values, missing = in_flight.pop(0)
            evaluate_resilient(
                batch,
                prefetched,
                source_values,
                missing,
            )
            if next_batch < len(batches):
                in_flight.append(prefetch_batch(batches[next_batch]))
                next_batch += 1
    finally:
        cache.close()
        evaluator.close()
    summary = build_summary(results_path, signature, expected_record_ids, configuration)
    summary["wall_seconds_this_run"] = time.perf_counter() - started
    atomic_write_json(summary_path, summary)
    print(
        f"status={summary['status']} successful={summary['successful_records']}/"
        f"{summary['expected_records']} errors={summary['error_records']} summary={summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
