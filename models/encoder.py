import torch
import torch.nn as nn

from models.blocks import ConvBlock



class CNNEncoder(nn.Module):

     def __init__(self, embedding_dim=128):
        super().__init__()


        self.features = nn.Sequential(

            ConvBlock(
                in_channels=4,
                out_channels=32,
                kernel_size=5
            ),

            nn.MaxPool1d(
                kernel_size=2
            ),


            ConvBlock(
                in_channels=32,
                out_channels=64,
                kernel_size=5
            ),

            nn.MaxPool1d(
                kernel_size=2
            )
        )


        self.flatten = nn.Flatten()


        self.fc = nn.Linear(
            3648,
            embedding_dim
        )



     def forward(self,x):

        x = self.features(x)

        print("After CNN:", x.shape)

        x = self.flatten(x)

        print("After Flatten:",x.shape)

        z = self.fc(x)

        return z