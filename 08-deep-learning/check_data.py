from torchvision.datasets import ImageFolder

train_dataset = ImageFolder("data/train")
test_dataset = ImageFolder("data/test")

print("Classes:", train_dataset.classes)
print("Class mapping:", train_dataset.class_to_idx)
print("Training images:", len(train_dataset))
print("Evaluation images:", len(test_dataset))
