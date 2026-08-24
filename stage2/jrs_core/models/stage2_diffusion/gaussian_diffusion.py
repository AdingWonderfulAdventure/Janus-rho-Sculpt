



import numpy as np

import torch

import torch.nn.functional as F





class GaussianDiffusion:

    



    def __init__(self, timesteps=1000, beta_start=0.0001, beta_end=0.02):

        self.timesteps = timesteps



        

        betas = np.linspace(beta_start, beta_end, timesteps, dtype=np.float64)

        alphas = 1.0 - betas

        alphas_cumprod = np.cumprod(alphas)

        alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])



        self.betas = betas

        self.alphas_cumprod = alphas_cumprod

        self.alphas_cumprod_prev = alphas_cumprod_prev



        

        self.sqrt_alphas_cumprod = np.sqrt(alphas_cumprod)

        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - alphas_cumprod)



        

        self._tensors = {}



    def _to_tensor(self, arr, t, x):

        

        key = id(arr)

        if key not in self._tensors or self._tensors[key].device != x.device:

            self._tensors[key] = torch.from_numpy(arr).float().to(x.device)

        val = self._tensors[key][t]

        while val.dim() < x.dim():

            val = val.unsqueeze(-1)

        return val



    def _make_subsequence(self, num_steps):

        

        num_steps = max(1, min(int(num_steps), self.timesteps))

        if num_steps >= self.timesteps:

            return list(range(self.timesteps))

        return np.linspace(0, self.timesteps - 1, num_steps, dtype=int).tolist()



    def q_sample(self, x_0, t, noise=None):

        

        if noise is None:

            noise = torch.randn_like(x_0)

        sqrt_alpha = self._to_tensor(self.sqrt_alphas_cumprod, t, x_0)

        sqrt_one_minus_alpha = self._to_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_0)

        return sqrt_alpha * x_0 + sqrt_one_minus_alpha * noise



    def training_losses(self, model_output, x_0, x_t, t):

        

        return F.mse_loss(model_output, x_0)



    def ddim_step(self, x_0_pred, x_t, t_cur, t_prev, eta=0.0):

        

        B = x_t.shape[0]

        device = x_t.device

        t = torch.full((B,), t_cur, device=device, dtype=torch.long)

        alpha_cur = self._to_tensor(self.alphas_cumprod, t, x_t)



        if t_prev >= 0:

            t_prev_tensor = torch.full((B,), t_prev, device=device, dtype=torch.long)

            alpha_prev = self._to_tensor(self.alphas_cumprod, t_prev_tensor, x_t)

        else:

            alpha_prev = torch.ones_like(alpha_cur)



        eps_pred = (x_t - torch.sqrt(alpha_cur) * x_0_pred) / torch.sqrt(1.0 - alpha_cur + 1e-8)

        sigma = eta * torch.sqrt(

            (1.0 - alpha_prev) / (1.0 - alpha_cur + 1e-8) * (1.0 - alpha_cur / (alpha_prev + 1e-8))

        )

        mean_pred = (

            torch.sqrt(alpha_prev) * x_0_pred

            + torch.sqrt(1.0 - alpha_prev - sigma ** 2 + 1e-8) * eps_pred

        )

        noise = torch.randn_like(x_t) if t_cur > 0 else torch.zeros_like(x_t)

        return mean_pred + sigma * noise



    @torch.no_grad()

    def ddim_sample_loop(self, model_fn, shape, device, num_steps=50, eta=0.0):

        

        B = shape[0]

        x = torch.randn(*shape, device=device)



        

        timestep_seq = self._make_subsequence(num_steps)

        timestep_seq_prev = [-1] + timestep_seq[:-1]



        indices = list(zip(reversed(timestep_seq), reversed(timestep_seq_prev)))



        for t_cur, t_prev in indices:

            t = torch.full((B,), t_cur, device=device, dtype=torch.long)

            x_0_pred = model_fn(x, t)

            x = self.ddim_step(x_0_pred, x, t_cur, t_prev, eta=eta)



        return x

