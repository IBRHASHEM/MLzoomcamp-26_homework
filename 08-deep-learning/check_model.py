import torch
import torch.nn as nn
import torch.nn.functional as F

class HairModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels=3,
            out_channels=32,
            kernel_size=3,
            stride=1,
            padding=0
        )

        self.pool = nn.MaxPool2d(kernel_size=2)

        self.hidden = nn.Linear(32 * 99 * 99, 64)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        x = self.pool(F.relu(self.conv(x)))
        x = x.flatten(start_dim=1)
        x = F.relu(self.hidden(x))
        return self.output(x)


model = HairModel()

total_params = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("Total trainable parameters:", total_params)

sample = torch.randn(2, 3, 200, 200)
result = model(sample)

print("Output shape:", result.shape)
