from __future__ import annotations

from io import BytesIO

import torch


def load_model_from_bytes(raw: bytes) -> torch.nn.Module:
    buffer = BytesIO(raw)
    try:
        model = torch.jit.load(buffer, map_location="cpu")
        model.eval()
        return model
    except Exception:
        buffer.seek(0)

    try:
        obj = torch.load(buffer, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError("Unsupported model format. Use TorchScript .pt files.") from exc

    if isinstance(obj, torch.nn.Module):
        obj.eval()
        return obj

    raise ValueError(
        "Weights-only checkpoints require an architecture. Upload a TorchScript model instead."
    )
