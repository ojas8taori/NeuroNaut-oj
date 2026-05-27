import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        # Convolution layer
        self.conv1 = nn.Conv2d(
            in_channels=3,     # RGB input
            out_channels=16,   # number of filters
            kernel_size=3,     # 3x3 filter
            stride=1,
            padding=1          # keeps spatial size same
        )

        # Second convolution
        self.conv2 = nn.Conv2d(16, 32, 3, stride=1, padding=1)

        # Fully connected layer
        self.fc1 = nn.Linear(32 * 56 * 56, 128)

        # Output layer (example: 10 classes)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        # Input shape: (1, 3, 224, 224)

        x = self.conv1(x)         # → (1, 16, 224, 224)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)   # → (1, 16, 112, 112)

        x = self.conv2(x)        # → (1, 32, 112, 112)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)   # → (1, 32, 56, 56)

        x = torch.flatten(x, 1)  # → (1, 32*56*56)

        x = self.fc1(x)          # → (1, 128)
        x = F.relu(x)

        x = self.fc2(x)          # → (1, 10)

        return x