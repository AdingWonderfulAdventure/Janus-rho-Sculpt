



import torch

import torch.nn as nn

import torch.nn.functional as F



from jrs_core.modules.preact_blocks import PreActResBlock3D





class GatedFusion(nn.Module):

    

    def __init__(

        self,

        content_dim=32,

        skeleton_channels=5,

        output_dim=32,

        alpha=0.5,

        k=10.0,

        tau=0.4

    ):

        super().__init__()

        self.content_dim = content_dim

        self.skeleton_channels = skeleton_channels

        self.output_dim = output_dim

        self.alpha = alpha

        self.k = k

        self.tau = tau



        

        self.struct_net = nn.Sequential(

            nn.Conv3d(skeleton_channels, output_dim, 3, padding=1),

            nn.GroupNorm(8, output_dim),

            nn.SiLU(inplace=True),

            PreActResBlock3D(output_dim),

            nn.Conv3d(output_dim, output_dim, 3, padding=1)

        )



        

        self.gate_net = nn.Sequential(

            nn.Conv3d(skeleton_channels, output_dim, 3, padding=1),

            nn.GroupNorm(8, output_dim),

            nn.SiLU(inplace=True),

            nn.Conv3d(output_dim, output_dim, 3, padding=1)

        )



        

        self.residual_net = nn.Sequential(

            nn.InstanceNorm3d(content_dim),

            nn.Conv3d(content_dim, output_dim, 3, padding=1),

            nn.SiLU(inplace=True),

            PreActResBlock3D(output_dim),

            nn.Conv3d(output_dim, output_dim, 3, padding=1)

        )



        

        self.register_buffer('null_content', torch.randn(1, content_dim, 1, 1, 1) * 0.02)



    def forward(self, z_content, z_skel_soft, content_dropout_prob=0.0, use_null_content=False):

        

        B = z_content.size(0)



        

        if use_null_content:

            z_content = self.null_content.expand(B, -1, 6, 6, 6)

        elif self.training and content_dropout_prob > 0:

            keep_mask = torch.bernoulli(

                torch.full((B, 1, 1, 1, 1), 1 - content_dropout_prob, device=z_content.device)

            )

            z_content = z_content * keep_mask + self.null_content.expand(B, -1, 6, 6, 6) * (1 - keep_mask)

        

        z_struct = self.struct_net(z_skel_soft)



        

        

        refine_gate = torch.sigmoid(self.gate_net(z_skel_soft))

        gate = refine_gate

        support = torch.ones(

            B, 1, z_skel_soft.size(2), z_skel_soft.size(3), z_skel_soft.size(4),

            device=z_skel_soft.device, dtype=z_skel_soft.dtype

        )



        

        z_residual = self.residual_net(z_content)



        

        z_fused = z_struct + self.alpha * gate * z_residual



        return z_fused, gate, support, z_struct, z_residual

