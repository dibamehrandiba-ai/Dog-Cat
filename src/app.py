
import gradio as gr

from predict import load_model, predict_image


model = load_model()


def classify_image(image):

    if image is None:
        return {}

    return predict_image(image, model)


demo = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(
        type="pil",
        label="Upload a cat or dog image"
    ),
    outputs=gr.Label(
        num_top_classes=2,
        label="Prediction"
    ),
    title="🐱 Cats vs Dogs Classifier",
    description=(
        "Upload an image and let the CNN model "
        "predict whether it contains a cat or a dog."
    )
)


if __name__ == "__main__":
    demo.launch()
