#!/usr/bin/env python3
"""Extract the complete public test split and write the inference/evaluation CSV."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from affectdelta.dataset import EMOTIONS, annotation_rows


def prepare_test_data(dataset_root: Path, output_dir: Path) -> Path:
    rows = list(annotation_rows(dataset_root, "test"))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory must be empty: {output_dir}")
    shards = {}
    for row in rows:
        shards.setdefault(row["shard"], {})[row["key"]] = row
    for name in shards:
        if not (dataset_root / name).is_file():
            raise FileNotFoundError(dataset_root / name)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = output_dir / "images"
    image_dir.mkdir()
    for name, pairs in shards.items():
        expected = {member for row in pairs.values()
                    for member in (row["source"], row["target"], f"{row['key']}.json")}
        seen = set()
        with tarfile.open(dataset_root / name, "r|") as archive:
            for member in archive:
                if not member.isfile() or member.name not in expected or member.name in seen:
                    raise ValueError(f"{name}: unexpected or duplicate member {member.name}")
                seen.add(member.name)
                handle = archive.extractfile(member)
                if handle is None:
                    raise ValueError(f"Cannot read {name}:{member.name}")
                with handle:
                    if member.name.endswith(".json"):
                        metadata = json.load(handle)
                        if metadata.get("key") != member.name.removesuffix(".json"):
                            raise ValueError(f"{name}:{member.name}: JSON key mismatch")
                    else:
                        with (image_dir / member.name).open("xb") as destination:
                            shutil.copyfileobj(handle, destination)
        if seen != expected:
            raise ValueError(f"{name}: missing members {sorted(expected - seen)}")
        print(f"Extracted {name}: {len(pairs)} pairs", flush=True)

    fields = ["sample_index", "key", "source_file", "target_file",
              "source_emotion", "target_emotion", "edit_text"]
    fields += [f"{side}_{emotion}_probability" for side in ("source", "target") for emotion in EMOTIONS]
    csv_path = output_dir / "emotions.csv"
    temporary = output_dir / ".emotions.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(rows):
            output = {"sample_index": index, "key": row["key"], "edit_text": ""}
            for side in ("source", "target"):
                output[f"{side}_file"] = f"images/{row[side]}"
                output[f"{side}_emotion"] = row[f"{side}_top1"]
                for emotion in EMOTIONS:
                    output[f"{side}_{emotion}_probability"] = row[f"{side}_{emotion}"]
            writer.writerow(output)
    os.replace(temporary, csv_path)
    print(f"Prepared {len(rows)} pairs: {csv_path}", flush=True)
    return csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    prepare_test_data(args.dataset_root.expanduser().resolve(), args.output_dir.expanduser().resolve())


if __name__ == "__main__":
    main()
