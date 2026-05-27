import torch
from your_model import Model

model = Model().eval()

example = torch.randn(1, 3, 224, 224)

traced = torch.jit.trace(model, example)

traced.save("model.pt")