



import torch

import torch.nn as nn





class PreActResBlock3D(nn.Module):

    



    def __init__(self, channels, stride=1):

        super().__init__()

        self.channels = channels



        

        self.norm1 = nn.GroupNorm(8, channels)

        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, stride=stride, padding=1, bias=False)



        self.norm2 = nn.GroupNorm(8, channels)

        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False)



        self.relu = nn.SiLU(inplace=True)



        

        if stride != 1:

            self.shortcut = nn.Sequential(

                nn.GroupNorm(8, channels),

                nn.SiLU(inplace=True),

                nn.Conv3d(channels, channels, kernel_size=1, stride=stride, bias=False)

            )

        else:

            self.shortcut = nn.Identity()



    def forward(self, x):

        

        identity = x



        

        out = self.norm1(x)

        out = self.relu(out)

        out = self.conv1(out)



        out = self.norm2(out)

        out = self.relu(out)

        out = self.conv2(out)



        

        identity = self.shortcut(identity)

        out = out + identity



        return out





class PreActResNeXtBlock3D(nn.Module):

    



    def __init__(self, channels, cardinality=32, width_per_group=32, stride=1):

        super().__init__()

        self.channels = channels

        self.cardinality = cardinality

        self.width_per_group = width_per_group



        

        D = cardinality * width_per_group



        

        self.norm1 = nn.GroupNorm(8, channels)

        self.conv1 = nn.Conv3d(channels, D, kernel_size=1, bias=False)



        self.norm2 = nn.GroupNorm(8, D)

        self.conv2 = nn.Conv3d(D, D, kernel_size=3, stride=stride, padding=1, groups=cardinality, bias=False)



        self.norm3 = nn.GroupNorm(8, D)

        self.conv3 = nn.Conv3d(D, channels, kernel_size=1, bias=False)



        self.relu = nn.SiLU(inplace=True)



        

        if stride != 1:

            self.shortcut = nn.Sequential(

                nn.GroupNorm(8, channels),

                nn.SiLU(inplace=True),

                nn.Conv3d(channels, channels, kernel_size=1, stride=stride, bias=False)

            )

        else:

            self.shortcut = nn.Identity()



    def forward(self, x):

        

        identity = x



        

        out = self.norm1(x)

        out = self.relu(out)

        out = self.conv1(out)



        

        out = self.norm2(out)

        out = self.relu(out)

        out = self.conv2(out)



        

        out = self.norm3(out)

        out = self.relu(out)

        out = self.conv3(out)



        

        identity = self.shortcut(identity)

        out = out + identity



        return out

