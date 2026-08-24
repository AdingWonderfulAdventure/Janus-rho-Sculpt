



import torch

import torch.nn as nn

import torch.nn.functional as F





class MixtureGeneric:

    

    def __init__(self, logit_mu, beta=1.0, is_prob=False):

        

        self.logit_mu = logit_mu

        self.beta = beta

        if is_prob:

            self.q = torch.nan_to_num(logit_mu, nan=0.5, posinf=1.0, neginf=0.0).clamp(1e-6, 1.0 - 1e-6)

        else:

            self.q = torch.sigmoid(torch.nan_to_num(logit_mu, nan=0.0, posinf=20.0, neginf=-20.0)).clamp(

                1e-6,

                1.0 - 1e-6,

            )



    def reparameterize(self, is_training=True):

        

        q = self.q

        device = q.device



        

        z = torch.bernoulli(q)  



        

        beta = torch.tensor(self.beta, device=device, dtype=q.dtype)

        norm = -torch.expm1(-beta)  

        rho = torch.rand_like(q, device=device)

        zeta_0 = -torch.log1p(-norm * rho) / beta



        

        zeta = torch.where(z == 1, 1 - zeta_0, zeta_0)



        if is_training:

            

            zeta = self._attach_implicit_gradient(zeta, q, device)



        return zeta



    

    def _attach_implicit_gradient(self, zeta, q, device):

        

        beta = torch.tensor(self.beta, device=device, dtype=zeta.dtype)



        

        norm = -torch.expm1(-beta)

        pdf_0 = beta * torch.exp(-beta * zeta) / norm

        pdf_1 = beta * torch.exp(-beta * (1 - zeta)) / norm

        cdf_0 = (1 - torch.exp(-beta * zeta)) / norm

        cdf_1 = 1 - (1 - torch.exp(-beta * (1 - zeta))) / norm



        

        grad_q = (cdf_0 - cdf_1) / (q * pdf_1 + (1 - q) * pdf_0 + 1e-8)



        

        

        

        grad_term = grad_q * q - (grad_q * q).detach()

        zeta = zeta.detach() + grad_term



        return zeta



    def log_ratio(self, zeta):

        

        

        beta = torch.tensor(self.beta, device=zeta.device, dtype=zeta.dtype)



        norm = -torch.expm1(-beta)



        

        

        log_pdf_1 = torch.log(beta + 1e-10) - torch.log(norm + 1e-10) - beta * (1 - zeta)



        

        

        log_pdf_0 = torch.log(beta + 1e-10) - torch.log(norm + 1e-10) - beta * zeta



        return log_pdf_1 - log_pdf_0



    def entropy(self):

        

        q = self.q



        

        H_bernoulli = -(q * torch.log(q + 1e-10) + (1 - q) * torch.log(1 - q + 1e-10))



        

        beta_tensor = torch.tensor(self.beta, device=q.device, dtype=q.dtype)

        norm = -torch.expm1(-beta_tensor)

        H_exp = 1 - torch.log(beta_tensor / (norm + 1e-10) + 1e-10) - beta_tensor * torch.exp(-beta_tensor) / (norm + 1e-10)



        

        return H_bernoulli + H_exp





class DVAEPosteriorModule(nn.Module):

    

    def __init__(self, beta=1.0, grid_shape=(1, 6, 6, 6)):

        super().__init__()

        self.beta = beta  

        self.grid_shape = grid_shape  



    def set_beta(self, beta):

        

        self.beta = beta



    def forward(self, q_logits_spatial):

        

        B = q_logits_spatial.size(0)

        C, D, H, W = self.grid_shape

        spatial_size = D * H * W  



        

        if C == 4 or C == 5:

            

            logits_grid = q_logits_spatial.view(B, C, D, H, W)

            logits_ch0 = logits_grid[:, 0:1]  

            logits_ch1_n = logits_grid[:, 1:]  



            

            prob_ch0 = torch.sigmoid(logits_ch0)  



            

            logits_ch1_n = torch.nan_to_num(logits_ch1_n, nan=0.0, posinf=20.0, neginf=-20.0)

            prob_ch1_n = F.softmax(logits_ch1_n, dim=1)



            

            probs_grid = torch.cat([prob_ch0, prob_ch1_n], dim=1)  

            probs_flat = probs_grid.view(B, -1)  



            

            mixture_dist = MixtureGeneric(probs_flat, self.beta, is_prob=True)



            

            zeta = mixture_dist.reparameterize(is_training=self.training)

            zeta_spatial = zeta.view(B, C, D, H, W)



            return mixture_dist, zeta_spatial, zeta

        else:

            mixture_dist = MixtureGeneric(q_logits_spatial, self.beta)

            zeta = mixture_dist.reparameterize(is_training=self.training)

            zeta_spatial = zeta.view(B, C, D, H, W)



            return mixture_dist, zeta_spatial, zeta





class DVAEFeatureModule(nn.Module):

    

    def __init__(self):

        super().__init__()



    def forward(self, mu_features):

        

        

        eps = torch.randn_like(mu_features)

        z_features = mu_features + 0.15 * eps



        return z_features

