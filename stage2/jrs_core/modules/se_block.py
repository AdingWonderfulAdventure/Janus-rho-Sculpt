



import torch

import torch.nn as nn





class SEBlock3D(nn.Module):

    



    def __init__(self, channels, reduction=16):

        super().__init__()

        self.channels = channels

        self.reduction = reduction



        

        self.squeeze = nn.AdaptiveAvgPool3d(1)



        

        reduced_channels = max(channels // reduction, 8)  

        self.excitation = nn.Sequential(

            nn.Conv3d(channels, reduced_channels, kernel_size=1, bias=False),

            nn.SiLU(inplace=True),

            nn.Conv3d(reduced_channels, channels, kernel_size=1, bias=False),

            nn.Sigmoid()

        )



    def forward(self, x):

        

        B, C, D, H, W = x.shape



        

        scale = self.squeeze(x)



        

        scale = self.excitation(scale)



        

        return x * scale

