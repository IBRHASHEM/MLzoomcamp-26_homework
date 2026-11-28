import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

SEED = 42

transform = transforms.Compose([
    transforms.Resize(
        (200, 200),
        interpolation=transforms.InterpolationMode.BILINEAR
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

train_dataset = datasets.ImageFolder("data/train", transform=transform)
eval_dataset = datasets.ImageFolder("data/test", transform=transform)

generator = torch.Generator().manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=20,
    shuffle=True,
    num_workers=0,
    generator=generator
)

eval_loader = DataLoader(
    eval_dataset,
    batch_size=20,
    shuffle=False,
    num_workers=0
)

images, labels = next(iter(train_loader))

print("Training batch shape:", images.shape)
print("Labels shape:", labels.shape)
print("Training batches:", len(train_loader))
print("Evaluation batches:", len(eval_loader))
