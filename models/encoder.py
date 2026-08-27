import torch
import torch.nn as nn

from .blocks import ConvBlock



class CNNEncoder(nn.Module):

     def __init__(self, embedding_dim=128):
        super().__init__()


        self.features = nn.Sequential(

             # -------- Stage 1 --------
                ConvBlock(
                    in_channels=4,
                    out_channels=32,
                    kernel_size=2,
                    stride=1
                ),

            # -------- Stage 2 --------
                ConvBlock(
                    in_channels=32,
                    out_channels=32,
                    kernel_size=2,
                    stride=2
                ),

            # -------- Stage 3 --------
                ConvBlock(
                    in_channels=32,
                    out_channels=128,
                    kernel_size=2,
                    stride=1
                ),

             # First Pooling
                nn.MaxPool1d(
                    kernel_size=5
                ),
             # -------- Stage 4 --------
                ConvBlock(
                    in_channels=128,
                    out_channels=256,
                    kernel_size=3,
                    stride=1
                ),
            # Second Pooling
                nn.MaxPool1d(
                    kernel_size=5
                ),
            # -------- Stage 5 --------
                ConvBlock(
                    in_channels=256,
                    out_channels=32,
                    kernel_size=3,
                    padding=1,
                    stride=1
                ),
            # Third Pooling
                nn.MaxPool1d(
                    kernel_size=4
                ),

        )
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32, 64)
       # self.relu = nn.ReLU()

        #self.fc2 = nn.Linear(64, 2)



     def forward(self, x):

        x = self.features(x)
        #print("After CNN:", x.shape)

        x = self.flatten(x)
        #print("After Flatten:", x.shape)

        z = self.fc1(x)
        #x = self.relu(x)

        #z = self.fc2(x)

        return z