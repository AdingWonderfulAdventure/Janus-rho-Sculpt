



from __future__ import annotations



import torch





class QBMMCMCSampler:

    



    def __init__(self, qbm_prior, device=None, buffer_size=1024, mcmc_num_steps=2):

        self.qbm_prior = qbm_prior

        self.device = torch.device(device) if device is not None else qbm_prior.J.device

        self.buffer_size = int(buffer_size)

        self.mcmc_num_steps = int(mcmc_num_steps)

        self.num_variables = int(qbm_prior.num_spatial)

        self.global_step = torch.tensor(0, dtype=torch.long)

        self.epoch = 0

        self.steps_per_epoch = None

        self.num_mcmc_calls = 0

        self.current_mode = "mcmc"

        self._init_buffer()

        self.mask_even, self.mask_odd = self._create_checkerboard_masks(qbm_prior.grid_shape)



    def _init_buffer(self):

        h = self.qbm_prior.h.detach().to(self.device)

        probs = torch.sigmoid(h).view(1, -1).expand(self.buffer_size, -1)

        self.buffer = (torch.rand_like(probs) < probs).float()



    def _create_checkerboard_masks(self, grid_shape):

        if len(grid_shape) == 4:

            channels, depth, height, width = grid_shape

        elif len(grid_shape) == 3:

            depth, height, width = grid_shape

            channels = 1

        else:

            raise ValueError(f"Unsupported QBM grid_shape: {grid_shape}")

        flat_dim = int(channels * depth * height * width)

        idx = torch.arange(flat_dim, device=self.device)

        spatial = depth * height * width

        channel = idx // spatial

        rem = idx % spatial

        z = rem // (height * width)

        y = (rem // width) % height

        x = rem % width

        parity = (channel + z + y + x) % 2

        return parity == 0, parity == 1



    def set_steps_per_epoch(self, steps_per_epoch):

        self.steps_per_epoch = int(steps_per_epoch)



    def reset_epoch_counter(self):

        self.epoch += 1



    def sample(self, batch_size, z_posterior=None, posterior_inject_ratio=0.0):

        del z_posterior, posterior_inject_ratio

        batch_size = int(batch_size)

        if batch_size <= 0:

            return torch.empty(0, self.num_variables, device=self.device)

        indices = torch.randint(0, self.buffer_size, (batch_size,), device=self.device)

        samples = self.buffer[indices].clone()

        samples = self._sample_mcmc(samples)

        self.buffer[indices] = samples.detach()

        self.num_mcmc_calls += 1

        self.global_step += 1

        return samples



    def _sample_mcmc(self, samples):

        j_sym = (self.qbm_prior.J + self.qbm_prior.J.t()) / 2

        eye = torch.eye(self.num_variables, device=j_sym.device, dtype=j_sym.dtype)

        j_sparse = (j_sym * (1 - eye) * self.qbm_prior.adjacency_mask).to(self.device)

        h = self.qbm_prior.h.to(self.device)

        if self.mask_even.device != self.device:

            self.mask_even = self.mask_even.to(self.device)

            self.mask_odd = self.mask_odd.to(self.device)

        for _ in range(max(self.mcmc_num_steps, 1)):

            self._gibbs_update_block(samples, j_sparse, h, self.mask_even)

            self._gibbs_update_block(samples, j_sparse, h, self.mask_odd)

        return samples



    @staticmethod

    def _gibbs_update_block(samples, j_matrix, h, mask):

        logits = torch.matmul(samples, j_matrix) + h.unsqueeze(0)

        probs = torch.sigmoid(logits)

        new_values = (torch.rand_like(probs) < probs).float()

        samples[:, mask] = new_values[:, mask]



    def get_statistics(self):

        if self.buffer.numel() == 0:

            activation = 0.0

            diversity = 0.0

        else:

            activation = float(self.buffer.mean().item())

            if self.buffer.size(0) > 1:

                diversity = float(self.buffer.float().var(dim=0).mean().item())

            else:

                diversity = 0.0

        return {

            "current_mode": "mcmc",

            "num_mcmc_calls": int(self.num_mcmc_calls),

            "activation_rate": activation,

            "diversity": diversity,

            "buffer_size": int(self.buffer_size),

            "mcmc_num_steps": int(self.mcmc_num_steps),

        }

