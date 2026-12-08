import torch.nn as nn

from common.constants import FEATURE_DIM


class EmotionMLP(nn.Module):
    """Three-layer classifier on the 34-d AU feature vector."""

    def __init__(self, in_dim: int = FEATURE_DIM, hidden=(128, 64),
                 num_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden[0]), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden[0], hidden[1]), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden[1], num_classes),
        )

    def forward(self, x):
        return self.net(x)
