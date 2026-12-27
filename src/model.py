
import torch
import torch.nn as nn


class CatsDogsCNN(nn.Module):

    def __init__(self):
        super().__init__()

        # Feature extraction layers
        self.features = nn.Sequential(

            # Input: 3 x 128 x 128
            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # 32 x 64 x 64
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # 64 x 32 x 32
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # Classification layers
        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),

            nn.Dropout(p=0.5),

            nn.Linear(256, 2)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x
