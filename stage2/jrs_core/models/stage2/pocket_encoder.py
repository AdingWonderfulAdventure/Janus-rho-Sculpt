



import torch

import torch.nn as nn





from jrs_core.modules.preact_blocks import PreActResBlock3D





class PocketEncoder(nn.Module):

    

    def __init__(self, in_channels=1, feat_channels=192):

        super().__init__()

        if feat_channels % 4 != 0:

            raise ValueError(f"feat_channels must be divisible by 4, got {feat_channels}")

        mid_channels = feat_channels // 2

        low_channels = feat_channels // 4



        

        self.stem = nn.Sequential(

            nn.Conv3d(in_channels, 64, kernel_size=3, padding=1),

            nn.GroupNorm(1, 64),

            nn.SiLU()

        )



        

        self.down1 = nn.Conv3d(64, 64, kernel_size=4, stride=2, padding=1)

        self.res1 = PreActResBlock3D(64)



        

        self.down2 = nn.Conv3d(64, mid_channels, kernel_size=4, stride=2, padding=1)

        self.res2 = PreActResBlock3D(mid_channels)



        

        self.down3 = nn.Conv3d(mid_channels, feat_channels, kernel_size=4, stride=2, padding=1)

        self.res3 = PreActResBlock3D(feat_channels)



    def forward(self, pocket_ed):

        

        h = self.stem(pocket_ed)      

        h = self.down1(h)             

        h = self.res1(h)

        h = self.down2(h)             

        h = self.res2(h)

        h = self.down3(h)             

        h = self.res3(h)

        return h





class AuxPocketDecoder(nn.Module):

    

    def __init__(self, feat_channels=192):

        super().__init__()

        if feat_channels % 4 != 0:

            raise ValueError(f"feat_channels must be divisible by 4, got {feat_channels}")

        mid_channels = feat_channels // 2

        low_channels = feat_channels // 4



        

        self.up1 = nn.Sequential(

            nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False),

            nn.Conv3d(feat_channels, mid_channels, 3, padding=1),

            nn.GroupNorm(1, mid_channels),

            nn.SiLU()

        )



        

        self.up2 = nn.Sequential(

            nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False),

            nn.Conv3d(mid_channels, low_channels, 3, padding=1),

            nn.GroupNorm(1, low_channels),

            nn.SiLU()

        )



        

        self.up3 = nn.Sequential(

            nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False),

            nn.Conv3d(low_channels, 32, 3, padding=1),

            nn.GroupNorm(1, 32),

            nn.SiLU()

        )



        

        self.out = nn.Conv3d(32, 1, kernel_size=1)



    def forward(self, pocket_feat):

        

        h = self.up1(pocket_feat)  

        h = self.up2(h)            

        h = self.up3(h)            

        return self.out(h)         

