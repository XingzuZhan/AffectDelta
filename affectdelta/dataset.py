"""Read the public AffectPair TAR-shard annotation format."""

import csv
import math
import re
from pathlib import Path

EMOTIONS = (
    "amusement", "anger", "awe", "contentment",
    "disgust", "excitement", "fear", "sadness",
)


def annotation_rows(dataset_root: Path, split: str):
    """Yield every annotated pair in CSV order, preserving string keys."""
    if split not in ("train", "test"):
        raise ValueError(f"Unsupported split: {split}")
    path = dataset_root / "annotations" / f"{split}.csv"
    required = {"key", "shard", "source", "target", "source_top1", "target_top1"}
    required.update(f"{side}_{emotion}" for side in ("source", "target") for emotion in EMOTIONS)
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for row in reader:
            key = row["key"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in seen:
                raise ValueError(f"{path}: duplicate or invalid key {key!r}")
            seen.add(key)
            if not re.fullmatch(rf"data/{split}/{split}-[0-9]+\.tar", row["shard"]):
                raise ValueError(f"{path}:{key}: invalid shard path {row['shard']!r}")
            for side in ("source", "target"):
                if row[side] != f"{key}.{side}.png":
                    raise ValueError(f"{path}:{key}: invalid {side} member name")
                values = [float(row[f"{side}_{emotion}"]) for emotion in EMOTIONS]
                if any(not math.isfinite(v) or v < 0 for v in values) or sum(values) <= 0:
                    raise ValueError(f"{path}:{key}: invalid {side} probabilities")
                if row[f"{side}_top1"] != EMOTIONS[max(range(8), key=values.__getitem__)]:
                    raise ValueError(f"{path}:{key}: inconsistent {side} top1")
            yield row
    if not seen:
        raise ValueError(f"No pairs in {path}")


def public_training_shards(dataset_root: Path):
    """Count all published training pairs without scanning image payloads."""
    counts = {}
    for row in annotation_rows(dataset_root, "train"):
        shard = dataset_root / row["shard"]
        counts[shard] = counts.get(shard, 0) + 1
    actual = set((dataset_root / "data" / "train").glob("train-*.tar"))
    if actual != set(counts):
        missing = sorted(str(p) for p in set(counts) - actual)
        extra = sorted(str(p) for p in actual - set(counts))
        raise ValueError(f"Training shard/annotation mismatch: missing={missing}, extra={extra}")
    for shard in actual:
        if not shard.is_file() or shard.stat().st_size == 0:
            raise ValueError(f"Missing or empty training shard: {shard}")
    return sorted(counts), counts
