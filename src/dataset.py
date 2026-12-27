
from pathlib import Path
from PIL import Image

from torch.utils.data import Dataset
from torchvision import transforms


class CatsDogsDataset(Dataset):

    def __init__(self, data_dir, transform=None):

        self.data_dir = Path(data_dir)
        self.transform = transform
        self.image_paths = []

        extensions = {".jpg", ".jpeg", ".png"}

        for image_path in sorted(self.data_dir.rglob("*")):

            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in extensions:
                continue

            filename = image_path.name.lower()

            if filename.startswith("cat."):
                label = 0
            elif filename.startswith("dog."):
                label = 1
            else:
                continue

            try:
                with Image.open(image_path) as img:
                    img.verify()

                self.image_paths.append((image_path, label))

            except Exception:
                print("Invalid image:", image_path)

        print(f"Found {len(self.image_paths)} images")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):

        image_path, label = self.image_paths[index]

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# Training transformations
train_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# Validation and test transformations
eval_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])
