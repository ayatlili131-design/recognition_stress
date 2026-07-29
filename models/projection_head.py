import torch
import torch.nn as nn


class ProjectionHead(nn.Module):
    """
    Two-layer projection head used during self-supervised learning.
    """

    def __init__(self,
                 input_dim=128,
                 hidden_dim=128,
                 output_dim=64):
        super().__init__()

        self.projector = nn.Sequential(

            nn.Linear(input_dim, hidden_dim),

            nn.ReLU(inplace=True),

            nn.Linear(hidden_dim, output_dim)

        )

    def forward(self, x):
        return self.projector(x)