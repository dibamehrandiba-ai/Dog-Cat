
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from config import DEVICE, MODEL_DIR, CLASSES
from dataset import eval_transform
from model import CatsDogsCNN


def load_model():

    model = CatsDogsCNN().to(DEVICE)

    model_path = MODEL_DIR / "best_cats_dogs_cnn.pth"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    state_dict = torch.load(
        model_path,
        map_location=DEVICE
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


def predict_image(image, model):

    # Convert image to RGB
    image = image.convert("RGB")

    # Apply the same preprocessing used during evaluation
    image_tensor = eval_transform(image).unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = F.softmax(outputs, dim=1)[0]

    results = {
        CLASSES[i].capitalize(): float(probabilities[i].item())
        for i in range(len(CLASSES))
    }

    return results


def main():

    if len(sys.argv) < 2:
        print(
            'Usage: python src/predict.py "path/to/image.jpg"'
        )
        return

    image_path = Path(sys.argv[1])

    if not image_path.exists():
        print("Image not found:", image_path)
        return

    model = load_model()

    with Image.open(image_path) as img:
        image = img.convert("RGB")

    results = predict_image(image, model)

    print("\nPrediction results")
    print("-" * 30)

    for label, probability in results.items():
        print(f"{label}: {probability * 100:.2f}%")

    predicted_class = max(results, key=results.get)

    print("-" * 30)
    print("Predicted class:", predicted_class)


if __name__ == "__main__":
    main()
