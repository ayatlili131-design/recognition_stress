import torch
import torch.nn as nn

from encoder import CNNEncoder
from projection_head import ProjectionHead


class SSLModel(nn.Module):
    """
    Self-supervised learning model composed of:
    - Encoder
    - Projection Head
    """

    def __init__(self):

        super().__init__()

        self.encoder = CNNEncoder()

        self.projection_head = ProjectionHead()

    def forward(self, x):

        h = self.encoder(x)

        z = self.projection_head(h)

        return h, z