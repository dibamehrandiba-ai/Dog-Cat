
import torch
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from config import DEVICE, MODEL_DIR, OUTPUT_DIR
from data_loader import create_data_loaders
from model import CatsDogsCNN


def main():

    _, _, test_loader = create_data_loaders()

    model = CatsDogsCNN().to(DEVICE)

    model_path = MODEL_DIR / "best_cats_dogs_cnn.pth"

    model.load_state_dict(
        torch.load(model_path, map_location=DEVICE)
    )

    model.eval()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_predictions = []
    all_labels = []
    mistakes = []

    image_index = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            for i in range(len(labels)):

                true_label = labels[i].item()
                predicted_label = predictions[i].item()

                all_labels.append(true_label)
                all_predictions.append(predicted_label)

                if true_label != predicted_label:

                    image_path = test_loader.dataset.image_paths[
                        image_index
                    ][0]

                    mistakes.append({
                        "path": image_path,
                        "true": true_label,
                        "predicted": predicted_label
                    })

                image_index += 1

    # Confusion matrix
    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Cat", "Dog"]
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title("Cats vs Dogs - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=150
    )

    plt.close()

    print("Confusion matrix saved!")

    # Show misclassified images
    if len(mistakes) == 0:
        print("No mistakes found!")
        return

    selected = mistakes[:12]

    fig, axes = plt.subplots(3, 4, figsize=(14, 10))

    for ax in axes.flat:
        ax.axis("off")

    for ax, item in zip(axes.flat, selected):

        with Image.open(item["path"]) as img:
            image = img.convert("RGB")

        ax.imshow(image)

        true_name = "Cat" if item["true"] == 0 else "Dog"
        predicted_name = (
            "Cat" if item["predicted"] == 0 else "Dog"
        )

        ax.set_title(
            f"Actual: {true_name}\nPredicted: {predicted_name}"
        )

        ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "misclassified_examples.png",
        dpi=150
    )

    plt.show()

    print("\nAnalysis completed!")
    print("Total mistakes:", len(mistakes))
    print("Saved images in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
