import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        out += identity
        return self.relu(out)


class LargeCNN(nn.Module):
    def __init__(self, num_blocks=50):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, 3, padding=1)

        self.blocks = nn.Sequential(
            *[ResidualBlock(64) for _ in range(num_blocks)]
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


# STEP 1: Create model
model = LargeCNN(num_blocks=50)
model.eval()  # important for inference

# STEP 2: Create example input
example_input = torch.randn(1, 3, 224, 224)

# STEP 3: Trace the model → THIS creates 'scripted'
scripted = torch.jit.trace(model, example_input)

# STEP 4: Save
scripted.save("large_cnn_residual.pt")

print("Saved large_cnn_residual.pt")