import torch
import torch.nn as nn


class Classifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        return self.fc(x)