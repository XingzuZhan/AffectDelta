"""MLP projection from emotion probability vectors to UNet cross-attention tokens."""

from __future__ import annotations

import torch
import torch.nn as nn


class EmoConditionEncoder(nn.Module):
    """Map an emotion vector of dimension ``input_dim`` to ``(B, 77, 768)`` tokens."""

    def __init__(
        self,
        input_dim: int = 24,
        num_tokens: int = 77,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        self.input_dim = int(input_dim)
        self.num_tokens = int(num_tokens)
        self.embed_dim = int(embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(self.input_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 768),
            nn.ReLU(inplace=True),
            nn.Linear(768, self.num_tokens * self.embed_dim),
        )

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        if condition.ndim < 1 or condition.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim}-D emotion condition, got {tuple(condition.shape)}"
            )
        projected = self.fc(condition)
        return projected.reshape(-1, self.num_tokens, self.embed_dim)


class EmoDirectionEncoder(EmoConditionEncoder):
    """8-D emotion direction encoder retained for 8-class direction vectors."""

    def __init__(self) -> None:
        super().__init__(input_dim=8)
