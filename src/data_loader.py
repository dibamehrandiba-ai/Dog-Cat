
import torch
from torch.utils.data import DataLoader, random_split, Subset

from config import (
    TRAIN_DIR,
    TEST_DIR,
    BATCH_SIZE,
    VALIDATION_SPLIT
)

from dataset import (
    CatsDogsDataset,
    train_transform,
    eval_transform
)


def create_data_loaders():

    # Load all training images without augmentation
    full_dataset = CatsDogsDataset(
        TRAIN_DIR,
        transform=None
    )

    # Split training data into train and validation
    train_size = int(
        len(full_dataset) * (1 - VALIDATION_SPLIT)
    )

    val_size = len(full_dataset) - train_size

    generator = torch.Generator().manual_seed(42)

    train_subset, val_subset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=generator
    )

    # Create datasets with different transformations
    train_dataset = CatsDogsDataset(
        TRAIN_DIR,
        transform=train_transform
    )

    val_dataset = CatsDogsDataset(
        TRAIN_DIR,
        transform=eval_transform
    )

    # Apply the same split indices
    train_dataset = Subset(
        train_dataset,
        train_subset.indices
    )

    val_dataset = Subset(
        val_dataset,
        val_subset.indices
    )

    # Load test data separately
    test_dataset = CatsDogsDataset(
        TEST_DIR,
        transform=eval_transform
    )

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":

    train_loader, val_loader, test_loader = create_data_loaders()

    print("\nDataset sizes:")
    print("Train:", len(train_loader.dataset))
    print("Validation:", len(val_loader.dataset))
    print("Test:", len(test_loader.dataset))

    images, labels = next(iter(train_loader))

    print("\nBatch information:")
    print("Images shape:", images.shape)
    print("Labels shape:", labels.shape)
    print("First 10 labels:", labels[:10].tolist())
