import torch.nn as nn


class SmallCNN(nn.Module):
    """Compact CNN with dropout. Dropout is also used for MC-dropout uncertainty."""

    def __init__(self, n_classes=9, p=0.3):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(p)
        self.fc = nn.Linear(128, n_classes)

    def forward(self, x):
        f = self.features(x)
        f = self.pool(f).flatten(1)
        return self.fc(self.drop(f))
