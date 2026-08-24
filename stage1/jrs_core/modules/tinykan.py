



import math



import torch

import torch.nn as nn

import torch.nn.functional as F





class TinyKAN(nn.Module):

    



    def __init__(self, channels, K=5, gamma_lr_scale=0.1):

        super().__init__()

        self.channels = channels

        self.K = K

        self.gamma_lr_scale = gamma_lr_scale



        self.gamma_min = [0, 0, 0.5 * math.pi, 1.5 * math.pi, 3.0 * math.pi]

        default_gammas = [0.33 * math.pi, 0.66 * math.pi, 1.0 * math.pi, 2.0 * math.pi, 4.0 * math.pi]



        self.alphas = nn.ParameterList([

            nn.Parameter(torch.randn(1, channels, 1, 1, 1) * 0.01)

            for _ in range(K)

        ])

        self.betas = nn.ParameterList([

            nn.Parameter(torch.randn(1, channels, 1, 1, 1) * 0.01)

            for _ in range(K)

        ])



        self.gammas_raw = nn.ParameterList()

        for k in range(K):

            init_val = default_gammas[k] - self.gamma_min[k]

            self.gammas_raw.append(nn.Parameter(torch.full((1, channels, 1, 1, 1), init_val)))



    def forward(self, x):

        y = F.silu(x)

        for k in range(self.K):

            gamma = self.gamma_min[k] + F.softplus(self.gammas_raw[k])

            gx = gamma * x

            y = y + self.alphas[k] * torch.sin(gx) + self.betas[k] * torch.cos(gx)

        return y



    def get_gammas(self):

        return [self.gamma_min[k] + F.softplus(self.gammas_raw[k]) for k in range(self.K)]



    def get_gamma_params(self):

        return list(self.gammas_raw.parameters())



    def get_other_params(self):

        return list(self.alphas.parameters()) + list(self.betas.parameters())



    def extra_repr(self):

        gamma_vals = [g.mean().item() / math.pi for g in self.get_gammas()]

        gamma_str = ", ".join([f"{g:.2f}pi" for g in gamma_vals])

        return f"channels={self.channels}, K={self.K}, gammas=[{gamma_str}]"
