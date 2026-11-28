
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# Reproducibility
SEED = 42
BATCH_SIZE = 20
EPOCHS = 10

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cpu")
torch.set_num_threads(2)


# Output directory
output_dir = Path("runs/my_training")
output_dir.mkdir(parents=True, exist_ok=True)


# Image normalization
normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)


# Baseline transformation
baseline_transform = transforms.Compose([
    transforms.Resize(
        (200, 200),
        interpolation=transforms.InterpolationMode.BILINEAR
    ),
    transforms.ToTensor(),
    normalize
])


# Evaluation transformation
evaluation_transform = transforms.Compose([
    transforms.Resize(
        (200, 200),
        interpolation=transforms.InterpolationMode.BILINEAR
    ),
    transforms.ToTensor(),
    normalize
])


# Augmented training transformation
augmented_transform = transforms.Compose([
    transforms.Resize(
        (200, 200),
        interpolation=transforms.InterpolationMode.BILINEAR
    ),
    transforms.RandomRotation(
        50,
        interpolation=transforms.InterpolationMode.NEAREST
    ),
    transforms.RandomResizedCrop(
        200,
        scale=(0.9, 1.0),
        ratio=(0.9, 1.1),
        interpolation=transforms.InterpolationMode.BILINEAR
    ),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    normalize
])


# Datasets
baseline_dataset = datasets.ImageFolder(
    "data/train",
    transform=baseline_transform
)

eval_dataset = datasets.ImageFolder(
    "data/test",
    transform=evaluation_transform
)

if len(baseline_dataset) != 800 or len(eval_dataset) != 201:
    raise ValueError("Unexpected dataset size.")

if baseline_dataset.class_to_idx != {"curly": 0, "straight": 1}:
    raise ValueError("Unexpected class mapping.")


# DataLoaders
train_generator = torch.Generator().manual_seed(SEED)

train_loader = DataLoader(
    baseline_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=train_generator
)

eval_loader = DataLoader(
    eval_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# Model
class HairModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(
            3, 32, kernel_size=3, stride=1, padding=0
        )
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.hidden = nn.Linear(32 * 99 * 99, 64)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        x = self.pool(F.relu(self.conv(x)))
        x = x.flatten(start_dim=1)
        x = F.relu(self.hidden(x))
        return self.output(x)


model = HairModel().to(device)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.002,
    momentum=0.8
)


# Training and evaluation
def run_epoch(loader, training):
    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)

            if training:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            predictions = (
                torch.sigmoid(logits) >= 0.5
            )

            batch_size = images.size(0)

            total_loss += loss.item() * batch_size
            total_correct += (
                predictions == labels
            ).sum().item()

            total_examples += batch_size

    return (
        total_loss / total_examples,
        total_correct / total_examples
    )


# History structure
def create_history():
    return {
        "train_loss": [],
        "train_accuracy": [],
        "evaluation_loss": [],
        "evaluation_accuracy": []
    }


# Baseline training
history = create_history()

print("\nStarting baseline training...")

for epoch in range(EPOCHS):
    train_loss, train_accuracy = run_epoch(
        train_loader,
        training=True
    )

    eval_loss, eval_accuracy = run_epoch(
        eval_loader,
        training=False
    )

    history["train_loss"].append(train_loss)
    history["train_accuracy"].append(train_accuracy)
    history["evaluation_loss"].append(eval_loss)
    history["evaluation_accuracy"].append(eval_accuracy)

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy:.4f} | "
        f"Eval Loss: {eval_loss:.4f} | "
        f"Eval Accuracy: {eval_accuracy:.4f}"
    )


with open(output_dir / "history_baseline.json", "w") as f:
    json.dump(history, f, indent=2)

print("\nBaseline training completed.")


# Augmented training dataset
augmented_dataset = datasets.ImageFolder(
    "data/train",
    transform=augmented_transform
)

augmented_generator = torch.Generator().manual_seed(SEED + 1)

augmented_loader = DataLoader(
    augmented_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=augmented_generator
)


# Augmented training
augmented_history = create_history()

print("\nStarting augmented training...")

for epoch in range(EPOCHS):
    train_loss, train_accuracy = run_epoch(
        augmented_loader,
        training=True
    )

    eval_loss, eval_accuracy = run_epoch(
        eval_loader,
        training=False
    )

    augmented_history["train_loss"].append(train_loss)
    augmented_history["train_accuracy"].append(train_accuracy)
    augmented_history["evaluation_loss"].append(eval_loss)
    augmented_history["evaluation_accuracy"].append(eval_accuracy)

    print(
        f"Augmented Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy:.4f} | "
        f"Eval Loss: {eval_loss:.4f} | "
        f"Eval Accuracy: {eval_accuracy:.4f}"
    )


with open(output_dir / "history_augmented.json", "w") as f:
    json.dump(augmented_history, f, indent=2)

print("\nAugmented training completed.")

print(f"Results saved in: {output_dir}")
