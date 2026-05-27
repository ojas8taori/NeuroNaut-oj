from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class CNN3(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.head(x)


class CNN5(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 96, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(96, 128, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.head(x)


def trace_model(model: nn.Module, out_path: Path, example_shape=(1, 3, 64, 64)) -> None:
    model.eval()
    example = torch.randn(*example_shape)
    traced = torch.jit.trace(model, example)
    traced.save(str(out_path))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    trace_model(CNN3(), out_dir / "cnn3.pt")
    trace_model(CNN5(), out_dir / "cnn5.pt")
    print(f"Saved: {out_dir / 'cnn3.pt'}")
    print(f"Saved: {out_dir / 'cnn5.pt'}")


if __name__ == "__main__":
    main()
