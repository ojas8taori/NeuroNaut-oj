# NeuroNaut

NeuroNaut visualizes the actual execution graph of a PyTorch model, not the module tree. It traces the forward pass and renders the real computation flow in 3D.

## What is included

- FastAPI backend with a three-tier graph extraction pipeline (FX, JIT, hooks)
- Three.js frontend served by FastAPI static middleware
- Built-in demo CNN with a residual branch

## Requirements

- Python 3.11
- PyTorch 2.3+

## Quick start

1) Install backend dependencies:

```bash
pip install -r backend/requirements.txt
```

2) Start the API and frontend (Windows cmd):

```cmd
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

3) Open http://localhost:8000 in your browser.

## Uploading models

NeuroNaut expects TorchScript models for safe loading. Create one with tracing or scripting:

```python
import torch
from your_model import Model

model = Model().eval()
example = torch.randn(1, 3, 224, 224)
traced = torch.jit.trace(model, example)
traced.save("model.pt")
```

Upload the resulting .pt file. If your model needs a specific input shape, enter it in the input shape field (comma-separated, batch first).

## Demo model

Click "Load demo model" to visualize a small residual CNN without uploading anything.
