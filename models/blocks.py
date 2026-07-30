import torch
import torch.nn as nn


class ConvBlock(nn.Module):

     def __init__(self, in_channels, out_channels, kernel_size, padding=0, stride=1):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                padding=padding,
                stride=stride
            ),
            nn.BatchNorm1d(out_channels),
            nn.ReLU()
        )

     def forward(self, x):
        return self.block(x)