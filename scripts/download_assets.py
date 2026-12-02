"""Download public base models and evaluation assets into local caches."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--torch-home", type=Path, default=Path("assets/torch"))
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if not args.local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"

    from huggingface_hub import snapshot_download
    import torch

    models = [
        ("timbrooks/instruct-pix2pix", "31519b5cb02a7fd89b906d88731cd4d6a7bbf88d", None),
        ("CompVis/stable-diffusion-v1-4", "133a221b8aa7292a167afc5127cb63fb5005638b", ["scheduler/*"]),
        ("openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41", None),
    ]
    for name, revision, patterns in models:
        path = snapshot_download(
            name,
            revision=revision,
            cache_dir=args.cache_dir,
            allow_patterns=patterns,
            local_files_only=args.local_files_only,
        )
        print(f"{name}: {path}", flush=True)

    alexnet = args.torch_home / "hub/checkpoints/alexnet-owt-7be5be79.pth"
    if not alexnet.is_file():
        if args.local_files_only:
            raise FileNotFoundError(alexnet)
        alexnet.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
            str(alexnet),
            hash_prefix="7be5be79",
        )
    if alexnet.stat().st_size <= 0:
        raise ValueError(f"Empty AlexNet checkpoint: {alexnet}")
    print(f"AlexNet: {alexnet.resolve()}")


if __name__ == "__main__":
    main()
