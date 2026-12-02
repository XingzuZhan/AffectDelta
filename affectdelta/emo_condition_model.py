"""Source, target, and delta emotion-conditioning helpers."""

from __future__ import annotations

import torch

from .emo_model import EmoConditionEncoder

EMOTION_CLASSES = 8
CONDITION_COMPONENTS = 3
CONDITION_DIM = EMOTION_CLASSES * CONDITION_COMPONENTS


def build_emotion_condition(
    source_probabilities: torch.Tensor,
    target_probabilities: torch.Tensor,
) -> torch.Tensor:
    """Concatenate ``[p_source, p_target, p_target - p_source]`` along the last axis."""
    if source_probabilities.shape != target_probabilities.shape:
        raise ValueError(
            "Source/target probability shape mismatch: "
            f"{tuple(source_probabilities.shape)} != {tuple(target_probabilities.shape)}"
        )
    if source_probabilities.ndim < 1 or source_probabilities.shape[-1] != EMOTION_CLASSES:
        raise ValueError(
            f"Expected probability vectors ending in {EMOTION_CLASSES}, "
            f"got {tuple(source_probabilities.shape)}"
        )
    return torch.cat(
        [
            source_probabilities,
            target_probabilities,
            target_probabilities - source_probabilities,
        ],
        dim=-1,
    )


__all__ = [
    "CONDITION_COMPONENTS",
    "CONDITION_DIM",
    "EMOTION_CLASSES",
    "EmoConditionEncoder",
    "build_emotion_condition",
]
