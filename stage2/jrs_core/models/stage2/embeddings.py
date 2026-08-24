



import torch

import torch.nn as nn

import math





class Fixed3DSinusoidalPE(nn.Module):

    

    def __init__(self, resolution=6, dim=768):

        super().__init__()

        self.resolution = resolution

        self.dim = dim



        

        pe = self._get_3d_sincos_pe(resolution, dim)

        self.register_buffer('pe', pe)  



    def _get_3d_sincos_pe(self, res, dim):

        

        

        coords = torch.stack(torch.meshgrid(

            torch.arange(res),

            torch.arange(res),

            torch.arange(res),

            indexing='ij'

        ), dim=-1).float()  

        coords = coords.reshape(-1, 3)  



        

        pe = torch.zeros(res**3, dim)



        

        dim_per_axis = dim // 3



        for axis in range(3):  

            for j in range(dim_per_axis // 2):

                freq = 1.0 / (10000 ** (2 * j / dim_per_axis))

                pe[:, axis * dim_per_axis + 2*j] = torch.sin(coords[:, axis] * freq)

                pe[:, axis * dim_per_axis + 2*j + 1] = torch.cos(coords[:, axis] * freq)



        return pe  



    def forward(self, x):

        

        return x + self.pe.unsqueeze(0)





class TimestepEmbedding(nn.Module):

    

    def __init__(self, dim, max_period=10000):

        super().__init__()

        self.dim = dim

        self.max_period = max_period



        

        self.mlp = nn.Sequential(

            nn.Linear(dim, dim * 4),

            nn.SiLU(),

            nn.Linear(dim * 4, dim)

        )



    def forward(self, t):

        

        

        half_dim = self.dim // 2

        freqs = torch.exp(

            -math.log(self.max_period) * torch.arange(half_dim, device=t.device) / half_dim

        )

        args = t[:, None] * freqs[None, :]  

        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  



        

        emb = self.mlp(emb)



        return emb

