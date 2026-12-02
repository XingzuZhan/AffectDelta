"""Model loading utilities for the eight-class ResNet-18 emotion predictor."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models


def load_emo_predictor(
    checkpoint_path: str | Path,
    *,
    num_classes: int = 8,
    map_location: str | torch.device = "cpu",
) -> nn.Module:
    """Build a ResNet-18 classifier and load its ``state_dict`` in evaluation mode."""
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes, bias=True)
    try:
        state_dict = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    except TypeError:
        state_dict = torch.load(checkpoint_path, map_location=map_location)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model
