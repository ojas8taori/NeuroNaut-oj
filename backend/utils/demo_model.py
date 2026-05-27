from __future__ import annotations

from typing import Tuple

import torch
from torch import nn


class DemoNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(1, 8, kernel_size=1)
        self.block = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(8, 8, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(8 * 14 * 14, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = self.skip(x)
        x = self.stem(x)
        x = self.block(x)
        x = x + skip
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def build_demo_model() -> Tuple[nn.Module, Tuple[torch.Tensor, ...]]:
    model = DemoNet().eval()
    example_inputs = (torch.randn(1, 1, 28, 28),)
    return model, example_inputs
