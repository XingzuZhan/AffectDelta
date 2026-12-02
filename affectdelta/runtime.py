"""Deterministic seeding and encoder factory helpers."""

from __future__ import annotations

import random

import numpy as np
import torch

from .emo_condition_model import CONDITION_DIM
from .emo_model import EmoConditionEncoder
from .utils import load_emo_predictor


def make_emotion_encoder(input_dim: int = CONDITION_DIM) -> EmoConditionEncoder:
    """Construct an emotion condition encoder with ``input_dim`` inputs."""
    return EmoConditionEncoder(input_dim=input_dim)


def seed_everything(random_seed: int, device: torch.device | None = None) -> None:
    """Seed Python, NumPy, and PyTorch RNG states without stdout side effects."""
    seed = int(random_seed)
    torch.manual_seed(seed)
    if device is not None and device.type == "cuda":
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    elif torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


__all__ = ["load_emo_predictor", "make_emotion_encoder", "seed_everything"]
