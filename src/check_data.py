
from pathlib import Path
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from dataset import CatsDogsDataset, image_transform


PROJECT_DIR = Path(__file__).resolve().parent.parent

TRAIN_DIR = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "cats_dogs_light"
    / "train"
)

# ساخت دیتاست
dataset = CatsDogsDataset(
    data_dir=TRAIN_DIR,
    transform=image_transform
)

# ساخت DataLoader
loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0
)

# دریافت اولین Batch
images, labels = next(iter(loader))

print("Images shape:", images.shape)
print("Labels shape:", labels.shape)

print("First 10 labels:", labels[:10].tolist())

# نمایش 8 تصویر
fig, axes = plt.subplots(2, 4, figsize=(12, 6))

for i, ax in enumerate(axes.flat):

    image = images[i] * 0.5 + 0.5
    image = image.permute(1, 2, 0).numpy()

    label = labels[i].item()

    class_name = "Dog" if label == 1 else "Cat"

    ax.imshow(image)
    ax.set_title(class_name)
    ax.axis("off")

plt.tight_layout()
plt.show()
