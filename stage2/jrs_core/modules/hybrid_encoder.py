



import torch

import torch.nn as nn

import torch.nn.functional as F

import math

from jrs_core.modules.se_block import SEBlock3D

from jrs_core.modules.preact_blocks import PreActResBlock3D

from jrs_core.modules.gated_fusion import GatedFusion





def _init_weights_encoder(module):

    

    if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):

        nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')

        if module.bias is not None:

            nn.init.zeros_(module.bias)

    elif isinstance(module, nn.Linear):

        nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')

        if module.bias is not None:

            nn.init.zeros_(module.bias)





class PositionalEncodingMLP(nn.Module):

    

    def __init__(self, out_dim=128, grid_size=6):

        super().__init__()

        self.out_dim = out_dim

        self.grid_size = grid_size



        

        self.mlp = nn.Sequential(

            nn.Linear(4, out_dim),  

            nn.GELU(),

            nn.Linear(out_dim, out_dim)

        )



        

        self.register_buffer('grid_coords', self._create_grid_coords(grid_size))



    def _create_grid_coords(self, grid_size):

        

        coords = torch.linspace(-1, 1, grid_size)

        z, y, x = torch.meshgrid(coords, coords, coords, indexing='ij')

        r = torch.sqrt(x**2 + y**2 + z**2)

        grid = torch.stack([x, y, z, r], dim=-1)  

        return grid.reshape(-1, 4).detach()  



    def forward(self):

        

        return self.mlp(self.grid_coords)





class SkeletonTransformer(nn.Module):

    

    def __init__(self, input_dim=128, hidden_dim=64, out_channels=4, num_heads=8,

                 ffn_dim=256, num_layers=1, dropout=0.1, grid_size=6, pos_enc_mlp=None):

        super().__init__()

        self.input_dim = input_dim

        self.hidden_dim = hidden_dim

        self.out_channels = out_channels

        self.grid_size = grid_size



        

        self.input_proj = nn.Linear(input_dim, hidden_dim)



        

        self.pos_enc_mlp = pos_enc_mlp



        

        self.layers = nn.ModuleList([

            TransformerBlock(hidden_dim, num_heads, ffn_dim, dropout)

            for _ in range(num_layers)

        ])



        

        self.out_norm = nn.LayerNorm(hidden_dim)

        self.head = nn.Linear(hidden_dim, out_channels)



        self._init_weights()



    def _init_weights(self):

        

        nn.init.normal_(self.head.weight, std=0.02)

        nn.init.zeros_(self.head.bias)

        with torch.no_grad():

            self.head.bias[0] = -2.4  



    def forward(self, x):

        

        B = x.size(0)



        

        x = x.view(B, self.input_dim, -1).permute(0, 2, 1)



        

        x = self.input_proj(x)



        

        pos_enc = self.pos_enc_mlp()  



        

        for layer in self.layers:

            x = layer(x, pos_enc)



        

        x = self.out_norm(x)  

        logits = self.head(x)  



        

        logits = logits.permute(0, 2, 1).view(B, self.out_channels, 6, 6, 6)



        return logits





class TransformerBlock(nn.Module):

    

    def __init__(self, dim, num_heads, ffn_dim, dropout=0.1):

        super().__init__()

        self.dim = dim

        self.num_heads = num_heads



        

        self.norm1 = nn.LayerNorm(dim)

        self.norm2 = nn.LayerNorm(dim)



        

        self.q_proj = nn.Linear(dim, dim)

        self.k_proj = nn.Linear(dim, dim)

        self.v_proj = nn.Linear(dim, dim)

        self.out_proj = nn.Linear(dim, dim)

        self.attn_dropout = nn.Dropout(dropout)

        self.attn_scale = (dim // num_heads) ** -0.5



        

        self.ffn = nn.Sequential(

            nn.Linear(dim, ffn_dim),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(ffn_dim, dim),

            nn.Dropout(dropout)

        )



    def forward(self, x, pos_enc=None):

        

        B, N, D = x.shape



        

        x_norm = self.norm1(x)



        

        if pos_enc is not None:

            q = self.q_proj(x_norm + pos_enc)

            k = self.k_proj(x_norm + pos_enc)

        else:

            q = self.q_proj(x_norm)

            k = self.k_proj(x_norm)

        v = self.v_proj(x_norm)  



        

        q = q.view(B, N, self.num_heads, D // self.num_heads).transpose(1, 2)

        k = k.view(B, N, self.num_heads, D // self.num_heads).transpose(1, 2)

        v = v.view(B, N, self.num_heads, D // self.num_heads).transpose(1, 2)



        

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.attn_scale

        attn = F.softmax(attn, dim=-1)

        attn = self.attn_dropout(attn)



        out = torch.matmul(attn, v)

        out = out.transpose(1, 2).contiguous().view(B, N, D)

        out = self.out_proj(out)



        

        x = x + out



        

        x = x + self.ffn(self.norm2(x))



        return x





class DualScaleSharedBackbone(nn.Module):

    

    def __init__(self):

        super().__init__()



        

        self.register_buffer('coord_grid_48', self._create_coord_grid(48))



        

        self.global_stem = nn.Conv3d(1, 32, kernel_size=3, padding=1)  

        self.global_norm = nn.GroupNorm(1, 32)

        self.global_down1 = nn.Sequential(

            nn.GroupNorm(1, 32),

            nn.SiLU(inplace=True),

            nn.Conv3d(32, 64, kernel_size=4, stride=2, padding=1)

        )

        self.global_res1 = PreActResBlock3D(64)

        self.global_se1 = SEBlock3D(64, reduction=16)



        

        self.focus_stem = nn.Conv3d(1, 32, kernel_size=3, padding=1)  

        self.focus_norm = nn.GroupNorm(1, 32)

        self.focus_down1 = nn.Sequential(

            nn.GroupNorm(1, 32),

            nn.SiLU(inplace=True),

            nn.Conv3d(32, 64, kernel_size=4, stride=2, padding=1)

        )

        self.focus_res1 = PreActResBlock3D(64)

        self.focus_se1 = SEBlock3D(64, reduction=16)



        

        self.fuse_se = SEBlock3D(128, reduction=16)

        self.fuse_conv = nn.Conv3d(128, 64, kernel_size=1)

        self.fuse_down = nn.Sequential(

            nn.GroupNorm(1, 64),

            nn.SiLU(inplace=True),

            nn.Conv3d(64, 128, kernel_size=4, stride=2, padding=1)

        )

        self.fuse_res = PreActResBlock3D(128)

        self.fuse_se2 = SEBlock3D(128, reduction=16)



    def _create_coord_grid(self, grid_size):

        

        coords = torch.linspace(-1, 1, grid_size)

        z, y, x = torch.meshgrid(coords, coords, coords, indexing='ij')

        grid = torch.stack([x, y, z], dim=0)

        return grid



    def forward(self, x):

        

        B = x.size(0)



        

        coord_48 = self.coord_grid_48.unsqueeze(0).expand(B, -1, -1, -1, -1)  

        r = torch.sqrt((coord_48 ** 2).sum(dim=1, keepdim=True))  



        

        grad_z = torch.abs(x[:, :, 1:] - x[:, :, :-1])

        grad_y = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])

        grad_x = torch.abs(x[:, :, :, :, 1:] - x[:, :, :, :, :-1])

        grad_mag = torch.zeros_like(x)

        grad_mag[:, :, :-1] += grad_z

        grad_mag[:, :, :, :-1] += grad_y

        grad_mag[:, :, :, :, :-1] += grad_x



        

        g = x  

        g = self.global_stem(g)

        g = self.global_norm(g)

        g = F.silu(g)

        g = self.global_down1(g)  

        g = self.global_res1(g)

        g = self.global_se1(g)



        

        x_center = x[:, :, 12:36, 12:36, 12:36]  

        f = x_center  

        f = self.focus_stem(f)

        f = self.focus_norm(f)

        f = F.silu(f)

        f = self.focus_down1(f)  

        f = self.focus_res1(f)

        f = self.focus_se1(f)



        

        f_pad = F.pad(f, (6, 6, 6, 6, 6, 6))  



        

        h = torch.cat([g, f_pad], dim=1)  

        h = self.fuse_se(h)  

        h = self.fuse_conv(h)  

        h = self.fuse_down(h)  

        h = self.fuse_res(h)

        h = self.fuse_se2(h)



        return h







SharedBackbone = DualScaleSharedBackbone





class ContentBranch(nn.Module):

    

    def __init__(self, latent_dim=64):

        super().__init__()

        self.latent_dim = latent_dim



        

        self.down3_downsample = nn.Sequential(

            nn.GroupNorm(1, 128),

            nn.SiLU(inplace=True),

            nn.Conv3d(128, latent_dim, kernel_size=4, stride=2, padding=1)

        )

        self.down3_resblock = PreActResBlock3D(latent_dim)

        self.se3 = SEBlock3D(latent_dim, reduction=16)



        

        self.mu_head = nn.Conv3d(latent_dim, latent_dim, kernel_size=1)

        self.logvar_head = nn.Conv3d(latent_dim, latent_dim, kernel_size=1)



        

        nn.init.zeros_(self.logvar_head.weight)

        nn.init.constant_(self.logvar_head.bias, -1.4)  



    def forward(self, h):

        

        h = self.down3_downsample(h)

        h = self.down3_resblock(h)

        h = self.se3(h)

        mu = self.mu_head(h)

        logvar = self.logvar_head(h)

        

        logvar = torch.clamp(logvar, min=-10.0, max=2.0)

        return mu, logvar



    def reparameterize(self, mu, logvar):

        

        std = torch.exp(0.5 * logvar)

        eps = torch.randn_like(std)

        return mu + std * eps





class SkeletonBranch(nn.Module):

    

    def __init__(self, skeleton_channels=4, latent_dim=64, pos_enc_mlp=None):

        super().__init__()

        self.skeleton_channels = skeleton_channels

        self.latent_dim = latent_dim



        

        self.down3_downsample = nn.Sequential(

            nn.GroupNorm(1, 128),

            nn.SiLU(inplace=True),

            nn.Conv3d(128, latent_dim, kernel_size=4, stride=2, padding=1)

        )

        self.down3_resblock = PreActResBlock3D(latent_dim)

        self.se3 = SEBlock3D(latent_dim, reduction=16)



        

        self.skeleton_transformer = SkeletonTransformer(

            input_dim=latent_dim,

            hidden_dim=self.latent_dim,

            out_channels=skeleton_channels,

            num_heads=8,

            ffn_dim=self.latent_dim * 4,

            num_layers=1,

            dropout=0.1,

            pos_enc_mlp=pos_enc_mlp

        )



    def forward(self, h):

        

        h = self.down3_downsample(h)

        h = self.down3_resblock(h)

        h = self.se3(h)

        logits = self.skeleton_transformer(h)

        return logits





class ContentStreamEncoder(nn.Module):

    

    def __init__(self, latent_dim=64):

        super().__init__()

        self.latent_dim = latent_dim



        

        self.register_buffer('coord_grid_48', self._create_coord_grid(48))



        

        

        self.conv_in = nn.Conv3d(6, 32, kernel_size=3, padding=1)  

        self.norm_in = nn.GroupNorm(1, 32)



        

        self.down1_downsample = nn.Sequential(

            nn.GroupNorm(1, 32),

            nn.SiLU(inplace=True),

            nn.Conv3d(32, 64, kernel_size=4, stride=2, padding=1)

        )

        self.down1_resblock = PreActResBlock3D(64)

        self.se1 = SEBlock3D(64, reduction=16)



        

        self.down2_downsample = nn.Sequential(

            nn.GroupNorm(1, 64),

            nn.SiLU(inplace=True),

            nn.Conv3d(64, 128, kernel_size=4, stride=2, padding=1)

        )

        self.down2_resblock = PreActResBlock3D(128)

        self.se2 = SEBlock3D(128, reduction=16)



        

        bottleneck_dim = latent_dim * 2

        self.down3_downsample = nn.Sequential(

            nn.GroupNorm(1, 128),

            nn.SiLU(inplace=True),

            nn.Conv3d(128, bottleneck_dim, kernel_size=4, stride=2, padding=1)

        )

        self.down3_resblock = PreActResBlock3D(bottleneck_dim)

        self.se3 = SEBlock3D(bottleneck_dim, reduction=16)



        



        

        self.mu_head = nn.Conv3d(bottleneck_dim, latent_dim, kernel_size=1)

        self.logvar_head = nn.Conv3d(bottleneck_dim, latent_dim, kernel_size=1)



        

        nn.init.zeros_(self.logvar_head.weight)

        nn.init.constant_(self.logvar_head.bias, -1.4)



    def _create_coord_grid(self, grid_size):

        

        coords = torch.linspace(-1, 1, grid_size)

        z, y, x = torch.meshgrid(coords, coords, coords, indexing='ij')

        grid = torch.stack([x, y, z], dim=0)

        return grid



    def forward(self, x):

        

        B = x.size(0)



        

        xyz = self.coord_grid_48.unsqueeze(0).expand(B, -1, -1, -1, -1)  

        r = torch.sqrt((xyz ** 2).sum(dim=1, keepdim=True))  



        

        grad_z = torch.abs(x[:, :, 1:] - x[:, :, :-1])

        grad_y = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])

        grad_x = torch.abs(x[:, :, :, :, 1:] - x[:, :, :, :, :-1])

        grad_mag = torch.zeros_like(x)

        grad_mag[:, :, :-1] += grad_z

        grad_mag[:, :, :, :-1] += grad_y

        grad_mag[:, :, :, :, :-1] += grad_x



        

        x_6ch = torch.cat([x, grad_mag, xyz, r], dim=1)  



        h = self.conv_in(x_6ch)

        h = self.norm_in(h)

        h = F.silu(h)



        

        h = self.down1_downsample(h)  

        h = self.down1_resblock(h)

        h = self.se1(h)



        

        h = self.down2_downsample(h)  

        h = self.down2_resblock(h)

        h = self.se2(h)



        

        h = self.down3_downsample(h)  

        h = self.down3_resblock(h)

        h = self.se3(h)



        

        mu = self.mu_head(h)  

        logvar = self.logvar_head(h)

        logvar = torch.clamp(logvar, min=-10.0, max=2.0)



        return mu, logvar



    def reparameterize(self, mu, logvar):

        

        std = torch.exp(0.5 * logvar)

        eps = torch.randn_like(std)

        return mu + std * eps





class SkeletonStreamEncoder(nn.Module):

    

    def __init__(self, skeleton_channels=4, latent_dim=64, pos_enc_mlp=None):

        super().__init__()

        self.skeleton_channels = skeleton_channels

        self.latent_dim = latent_dim

        self.bottleneck_dim = latent_dim * 2  



        

        self.register_buffer('coord_grid_48', self._create_coord_grid(48))



        

        self.conv_in = nn.Conv3d(6, 32, kernel_size=3, padding=1)  

        self.norm_in = nn.GroupNorm(1, 32)



        

        self.down1_downsample = nn.Sequential(

            nn.GroupNorm(1, 32),

            nn.SiLU(inplace=True),

            nn.Conv3d(32, 64, kernel_size=4, stride=2, padding=1)

        )

        self.down1_resblock = PreActResBlock3D(64)

        self.se1 = SEBlock3D(64, reduction=16)



        

        self.down2_downsample = nn.Sequential(

            nn.GroupNorm(1, 64),

            nn.SiLU(inplace=True),

            nn.Conv3d(64, 128, kernel_size=4, stride=2, padding=1)

        )

        self.down2_resblock = PreActResBlock3D(128)

        self.se2 = SEBlock3D(128, reduction=16)



        

        self.down3_downsample = nn.Sequential(

            nn.GroupNorm(1, 128),

            nn.SiLU(inplace=True),

            nn.Conv3d(128, self.bottleneck_dim, kernel_size=4, stride=2, padding=1)

        )

        self.down3_resblock = PreActResBlock3D(self.bottleneck_dim)

        self.se3 = SEBlock3D(self.bottleneck_dim, reduction=16)



        

        

        self.skeleton_transformer = SkeletonTransformer(

            input_dim=self.bottleneck_dim,

            hidden_dim=self.latent_dim,

            out_channels=skeleton_channels,

            num_heads=8,

            ffn_dim=self.latent_dim * 4,

            num_layers=1,

            dropout=0.1,

            pos_enc_mlp=pos_enc_mlp

        )



    def _create_coord_grid(self, grid_size):

        

        coords = torch.linspace(-1, 1, grid_size)

        z, y, x = torch.meshgrid(coords, coords, coords, indexing='ij')

        grid = torch.stack([x, y, z], dim=0)

        return grid



    def forward(self, x):

        

        B = x.size(0)



        

        xyz = self.coord_grid_48.unsqueeze(0).expand(B, -1, -1, -1, -1)

        r = torch.sqrt((xyz ** 2).sum(dim=1, keepdim=True))



        

        grad_z = torch.abs(x[:, :, 1:] - x[:, :, :-1])

        grad_y = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])

        grad_x = torch.abs(x[:, :, :, :, 1:] - x[:, :, :, :, :-1])

        grad_mag = torch.zeros_like(x)

        grad_mag[:, :, :-1] += grad_z

        grad_mag[:, :, :, :-1] += grad_y

        grad_mag[:, :, :, :, :-1] += grad_x



        

        x_6ch = torch.cat([x, grad_mag, xyz, r], dim=1)



        h = self.conv_in(x_6ch)

        h = self.norm_in(h)

        h = F.silu(h)



        h = self.down1_downsample(h)  

        h = self.down1_resblock(h)

        h = self.se1(h)



        h = self.down2_downsample(h)  

        h = self.down2_resblock(h)

        h = self.se2(h)



        h = self.down3_downsample(h)  

        h = self.down3_resblock(h)

        h = self.se3(h)



        

        logits = self.skeleton_transformer(h)  



        return logits







class ProjectionHead(nn.Module):

    

    def __init__(self, latent_dim=192, grid_size=6, projection_dim=128, num_heads=8):

        super().__init__()

        in_channels = latent_dim

        self.num_heads = num_heads

        self.head_dim = in_channels // num_heads

        self.scale = self.head_dim ** -0.5



        

        self.global_query = nn.Parameter(torch.randn(1, 1, in_channels))



        

        self.to_q = nn.Linear(in_channels, in_channels, bias=False)

        self.to_k = nn.Linear(in_channels, in_channels, bias=False)

        self.to_v = nn.Linear(in_channels, in_channels, bias=False)

        self.out_proj = nn.Linear(in_channels, in_channels)



        

        self.proj = nn.Sequential(

            nn.LayerNorm(in_channels),

            nn.Linear(in_channels, in_channels),

            nn.SiLU(),

            nn.Linear(in_channels, projection_dim)

        )



    def forward(self, x):

        

        B, C, D, H, W = x.shape

        N = D * H * W  



        

        flat_x = x.view(B, C, -1).permute(0, 2, 1)



        

        query = self.global_query.expand(B, -1, -1)



        

        q = self.to_q(query)  

        k = self.to_k(flat_x)  

        v = self.to_v(flat_x)  



        

        q = q.view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)

        k = k.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        v = v.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)



        

        attn = (q @ k.transpose(-2, -1)) * self.scale

        attn = attn.softmax(dim=-1)



        

        out = attn @ v

        out = out.transpose(1, 2).contiguous().view(B, 1, C)

        out = self.out_proj(out).squeeze(1)  



        

        z_proj = self.proj(out)

        z_proj = F.normalize(z_proj, dim=1)

        return z_proj





class AuxAtomTypeHead(nn.Module):

    

    def __init__(self, in_channels=256, num_atom_types=4):

        super().__init__()

        self.in_channels = in_channels

        self.num_atom_types = num_atom_types



        

        hidden_dim = max(32, in_channels // 4)



        

        self.conv1 = nn.Conv3d(in_channels, hidden_dim, kernel_size=1)



        

        self.conv_out = nn.Conv3d(hidden_dim, num_atom_types, kernel_size=1)



        

        self.activation = nn.Softplus()



    def forward(self, h_shared):

        

        x = self.conv1(h_shared)         

        x = torch.relu(x)

        logits = self.conv_out(x)        

        pred_atom_density = self.activation(logits)

        return pred_atom_density





class HybridDualStreamEncoder(nn.Module):

    

    def __init__(

        self,

        latent_dim=64,

        skeleton_channels=1,

        grid_size=6,

        num_atom_types=4,

        projection_dim=128,

        use_projection=True,

        use_aux_head=True

    ):

        super().__init__()

        self.latent_dim = latent_dim

        self.skeleton_channels = skeleton_channels

        self.grid_size = grid_size

        self.num_spatial = skeleton_channels * (grid_size ** 3)

        self.use_projection = use_projection

        self.use_aux_head = use_aux_head



        

        self.pos_enc_mlp = PositionalEncodingMLP(out_dim=latent_dim, grid_size=grid_size)



        

        self.shared_backbone = SharedBackbone()



        

        self.content_branch = ContentBranch(latent_dim=latent_dim)

        self.skeleton_branch = SkeletonBranch(

            skeleton_channels=skeleton_channels,

            latent_dim=latent_dim,

            pos_enc_mlp=self.pos_enc_mlp

        )



        

        self.gated_fusion = GatedFusion(

            content_dim=latent_dim,

            skeleton_channels=skeleton_channels,

            output_dim=latent_dim,

            alpha=0.5

        )



        

        if use_projection:

            self.projection_head = ProjectionHead(

                latent_dim=latent_dim,

                grid_size=grid_size,

                projection_dim=projection_dim

            )



        

        

        if use_aux_head:

            self.aux_atom_head = AuxAtomTypeHead(

                in_channels=128,  

                num_atom_types=num_atom_types

            )



        

        self.apply(_init_weights_encoder)



    def forward(self, x, return_projection=False, return_aux=False, zeta_skeleton_override=None, content_dropout_prob=0.0, use_null_content=False):

        

        B = x.size(0)



        

        h_shared = self.shared_backbone(x)  



        

        mu_content, logvar_content = self.content_branch(h_shared)



        

        if self.training and hasattr(self, 'content_noise_level') and self.content_noise_level > 0:

            noise = torch.randn_like(mu_content) * self.content_noise_level

            mu_content = mu_content + noise



        z_content = self.content_branch.reparameterize(mu_content, logvar_content)

        



        

        logits_skeleton_grid = self.skeleton_branch(h_shared)

        



        

        

        q_logits_skeleton = logits_skeleton_grid.reshape(B, -1)  



        

        if zeta_skeleton_override is not None:

            zeta_skeleton = zeta_skeleton_override  

        else:

            zeta_skeleton = torch.sigmoid(logits_skeleton_grid)  



        z_final, gate, support, z_struct, z_residual = self.gated_fusion(

            z_content, zeta_skeleton,

            content_dropout_prob=content_dropout_prob,

            use_null_content=use_null_content

        )

        

        

        

        

        



        

        output = {

            

            'z_final': z_final,

            'gate': gate,  

            'support': support,  

            'z_struct': z_struct,  

            'z_residual': z_residual,  



            

            'mu_content': mu_content,

            'logvar_content': logvar_content,

            'z_content': z_content,



            

            'q_logits_skeleton': q_logits_skeleton,  

            'logits_skeleton_grid': logits_skeleton_grid,  

        }



        

        if return_projection and self.use_projection:

            z_proj = self.projection_head(z_final)

            output['z_proj'] = z_proj  



        

        if return_aux and self.use_aux_head:

            pred_atom_logits = self.aux_atom_head(h_shared)

            output['pred_atom_logits'] = pred_atom_logits  



        return output









def create_skeleton_mask(cctbx_ed, threshold=0.007, method='pool'):

    

    if method == 'pool':

        

        mask = F.avg_pool3d(cctbx_ed, kernel_size=8, stride=8)

    elif method == 'conv':

        

        raise NotImplementedError("Conv method requires pre-defined conv layer")

    else:

        raise ValueError(f"Unknown method: {method}")



    

    mask = (mask > threshold).float()



    return mask

