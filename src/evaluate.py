
import torch
from sklearn.metrics import confusion_matrix, classification_report

from config import DEVICE, MODEL_DIR
from data_loader import create_data_loaders
from model import CatsDogsCNN


def main():

    # Load test data
    _, _, test_loader = create_data_loaders()

    # Create model
    model = CatsDogsCNN().to(DEVICE)

    # Load best saved weights
    model_path = MODEL_DIR / "best_cats_dogs_cnn.pth"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    model.load_state_dict(
        torch.load(model_path, map_location=DEVICE)
    )

    model.eval()

    all_predictions = []
    all_labels = []

    correct = 0
    total = 0

    # Evaluate on test data
    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

    accuracy = 100 * correct / total

    print("\nTest Results")
    print("=" * 40)
    print(f"Test Accuracy: {accuracy:.2f}%")
    print(f"Correct predictions: {correct}")
    print(f"Total images: {total}")

    # Confusion matrix
    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1]
    )

    print("\nConfusion Matrix:")
    print(cm)

    # Classification report
    print("\nClassification Report:")

    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=[0, 1],
            target_names=["Cat", "Dog"],
            zero_division=0
        )
    )


if __name__ == "__main__":
    main()
