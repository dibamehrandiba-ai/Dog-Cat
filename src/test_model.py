
import torch
from model import CatsDogsCNN

# Create model
model = CatsDogsCNN()

# Create a fake batch of 32 RGB images
dummy_images = torch.randn(32, 3, 128, 128)

# Forward pass
outputs = model(dummy_images)

print("Input shape:", dummy_images.shape)
print("Output shape:", outputs.shape)

print("\nModel architecture:")
print(model)
