# 🐱🐶 Cat and Dog Image Classification

A deep learning project that classifies images into two categories: **Cat** and **Dog**. The project implements a custom Convolutional Neural Network (CNN) and a ResNet18 transfer learning approach using PyTorch.

The goal is to build, train, evaluate, and use an image classification model through both command-line predictions and a simple Gradio web interface.

## 📌 Project Overview

This project includes:

- Image dataset loading and preprocessing.
- Image resizing and normalization.
- Data augmentation to improve model generalization.
- A custom CNN architecture.
- ResNet18 transfer learning.
- Model training and validation.
- Test-set evaluation.
- Confusion matrix and misclassified image analysis.
- Single-image prediction.
- A Gradio web interface.

## 🧠 Model Architectures

### 1. Custom CNN

The first model is a custom Convolutional Neural Network consisting of three convolutional blocks.

Each block contains:

- `Conv2d`: extracts visual features from images.
- `ReLU`: introduces non-linearity.
- `MaxPool2d`: reduces spatial dimensions.

The feature extraction layers are followed by:

- Flatten
- Fully Connected Layer (256 neurons)
- ReLU
- Dropout (0.5)
- Output Layer (2 classes)

**Input image size:** 128 × 128 × 3

**Output classes:** Cat and Dog

### 2. ResNet18 Transfer Learning

The second approach uses a pretrained ResNet18 model with ImageNet weights.

The original classification layer is replaced with a new fully connected layer containing two output classes.

Initially, the pretrained feature extraction layers are frozen, and only the final classification layer is trained.

This approach takes advantage of features learned from a large image dataset.

## 📂 Dataset

The dataset contains 1,400 images:

| Dataset split | Number of images |
|---|---:|
| Training | 800 |
| Validation | 200 |
| Testing | 400 |
| **Total** | **1,400** |

The original training directory contains 1,000 images. It is divided into 800 training images and 200 validation images using a fixed random seed.

The separate test directory contains 400 images and is kept independent of the training process.

Image labels are extracted from filenames:

- `cat.*` → Cat (0)
- `dog.*` → Dog (1)

## 🏗️ Project Structure

```text
Dog&Cat/
│
├── data/
│   ├── raw/
│   │   └── cats_dogs_light/
│   │       ├── train/
│   │       └── test/
│   └── cats_dogs_light.zip
│
├── models/
│   ├── best_cats_dogs_cnn.pth
│   └── best_resnet18.pth
│
├── outputs/
│   ├── confusion_matrix.png
│   └── misclassified_examples.png
│
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── analyze_errors.py
│   ├── model_resnet.py
│   ├── resnet_transforms.py
│   ├── train_resnet.py
│   ├── predict.py
│   └── app.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

Some optional files, such as the ResNet18 training script and Gradio application, should be included when they have been created and tested.

## ⚙️ Technologies

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Pillow
- Scikit-learn
- Gradio

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Dog-Cat-Classification.git
cd Dog-Cat-Classification
```

Replace `YOUR-USERNAME` with your GitHub username.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Prepare the dataset

Extract the dataset into:

```text
data/raw/cats_dogs_light/
```

Make sure the dataset has this structure:

```text
cats_dogs_light/
├── train/
│   ├── cat.0.jpg
│   ├── dog.0.jpg
│   └── ...
└── test/
    ├── cat.1000.jpg
    ├── dog.1000.jpg
    └── ...
```

## 🏋️ Training

### Train the custom CNN

From the project root, run:

```bash
python src/train.py
```

The best model is saved to:

```text
models/best_cats_dogs_cnn.pth
```

### Train


# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train CNN
python src/train.py

# 4. Evaluate CNN
python src/evaluate.py

# 5. Analyze errors
python src/analyze_errors.py

# 6. Run prediction
python src/predict.py "C:\path\to\image.jpg"

# 7. Launch web application
python src/app.py