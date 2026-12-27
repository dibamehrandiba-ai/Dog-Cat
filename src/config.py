
from pathlib import Path
import torch

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_DIR / "data" / "raw" / "cats_dogs_light"
)

TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"

MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"

# Image configuration
IMAGE_SIZE = 128
BATCH_SIZE = 32

# Training configuration
EPOCHS = 15
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2

# Classes
CLASSES = ["cat", "dog"]
NUM_CLASSES = 2

# Device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)
