



import torch

import torch.nn as nn

import numpy as np





class HybridQBMGaussianPrior(nn.Module):

    

    def __init__(self, grid_shape=(6, 6, 6), feature_dim=64,

                 ising_sparsity_lambda=0.0, ising_target_sparsity=0.108,

                 target_sparsity=0.108,

                 init_base_h=-2.15, init_center_bias=0.0, init_edge_bias=0.0):

        super().__init__()



        self.grid_shape = grid_shape

        self.num_spatial = np.prod(grid_shape)  

        self.feature_dim = feature_dim



        

        

        

        

        

        

        

        

        

        

        

        

        

        

        

        self.ising_sparsity_lambda = ising_sparsity_lambda

        self.ising_target_sparsity = ising_target_sparsity

        self.target_sparsity = target_sparsity

        self.init_base_h = init_base_h

        self.init_center_bias = init_center_bias

        self.init_edge_bias = init_edge_bias



        

        

        

        



        

        if len(grid_shape) == 4:

            C, D, H, W = grid_shape

            spatial_per_channel = D * H * W  

        else:

            

            spatial_per_channel = self.num_spatial

            C = 1



        

        self.J = nn.Parameter(torch.zeros(self.num_spatial, self.num_spatial))



        

        

        

        

        if len(grid_shape) == 4 and C == 4:

            

            

            import math

            target_rate = 0.25

            h_value = math.log(target_rate / (1 - target_rate))  



            h_spatial = []

            for c in range(C):

                h_channel = torch.full((spatial_per_channel,), h_value) + torch.randn(spatial_per_channel) * 0.1

                h_spatial.append(h_channel)



            h_spatial_tensor = torch.cat(h_spatial)

        else:

            

            h_spatial = []

            if len(grid_shape) == 4:

                D, H, W = grid_shape[1], grid_shape[2], grid_shape[3]

            else:

                D, H, W = grid_shape



            center_3d = np.array([D/2 - 0.5, H/2 - 0.5, W/2 - 0.5])

            max_dist = np.linalg.norm(np.array([D, H, W]) - center_3d)



            for idx in range(self.num_spatial):

                d = idx // (H * W)

                h = (idx // W) % H

                w = idx % W

                pos = np.array([float(d), float(h), float(w)])

                dist = np.linalg.norm(pos - center_3d)

                normalized_dist = dist / max_dist

                h_val = init_base_h + init_center_bias + (init_edge_bias - init_center_bias) * normalized_dist

                h_spatial.append(h_val)



            h_spatial_tensor = torch.tensor(h_spatial, dtype=torch.float32)



        self.h = nn.Parameter(h_spatial_tensor)



        

        self.register_buffer('adjacency_mask', self._build_3d_adjacency(grid_shape))



        

        

        

        

        

        with torch.no_grad():

            self.J.data.zero_()



        

        

        self.feature_mu = nn.Parameter(torch.zeros(self.num_spatial, feature_dim))



        

        self.feature_logvar = nn.Parameter(torch.zeros(self.num_spatial, feature_dim))



    def _init_4channel_J(self, grid_shape):

        

        C, D, H, W = grid_shape

        S = D * H * W  

        N = C * S  



        J_init = torch.zeros(N, N)



        

        

        base_coupling = 0.005

        noise_scale = 0.001  



        

        

        for s in range(S):

            for c in range(C):

                c_next = (c + 1) % C  

                i = c * S + s

                j = c_next * S + s

                

                coupling = base_coupling + torch.randn(1).item() * noise_scale

                J_init[i, j] = coupling

                J_init[j, i] = coupling



        

        for c in range(C):

            for s in range(S):

                d = s // (H * W)

                h = (s // W) % H

                w = s % W



                

                neighbors = [

                    (d-1, h, w), (d+1, h, w),

                    (d, h-1, w), (d, h+1, w),

                    (d, h, w-1), (d, h, w+1)

                ]



                for nd, nh, nw in neighbors:

                    if 0 <= nd < D and 0 <= nh < H and 0 <= nw < W:

                        ns = nd * H * W + nh * W + nw

                        i = c * S + s

                        j = c * S + ns

                        

                        coupling = base_coupling + torch.randn(1).item() * noise_scale

                        J_init[i, j] = coupling

                        J_init[j, i] = coupling



        return J_init



    def _build_3d_adjacency(self, shape):

        

        

        if len(shape) == 3:

            D, H, W = shape

            C = 1

        elif len(shape) == 4:

            C, D, H, W = shape

        else:

            raise ValueError(f"shape must be 3-tuple or 4-tuple, got {shape}")



        N = C * D * H * W

        adj = torch.zeros(N, N)



        for i in range(N):

            

            spatial_size = D * H * W

            c = i // spatial_size

            spatial_idx = i % spatial_size

            d = spatial_idx // (H * W)

            h = (spatial_idx // W) % H

            w = spatial_idx % W



            

            neighbors_intra = [

                (c, d - 1, h, w), (c, d + 1, h, w),  

                (c, d, h - 1, w), (c, d, h + 1, w),  

                (c, d, h, w - 1), (c, d, h, w + 1)   

            ]



            for nc, nd, nh, nw in neighbors_intra:

                

                if 0 <= nc < C and 0 <= nd < D and 0 <= nh < H and 0 <= nw < W:

                    j = nc * D * H * W + nd * H * W + nh * W + nw

                    

                    adj[i, j] = 1.0

                    adj[j, i] = 1.0



            

            

            if C > 1:

                c_next = (c + 1) % C

                j = c_next * D * H * W + d * H * W + h * W + w

                

                adj[i, j] = 1.0

                adj[j, i] = 1.0



        return adj



    def hamiltonian_spatial(self, z_spatial):

        

        

        J_sym = (self.J + self.J.t()) / 2

        J_sym = J_sym * (1 - torch.eye(self.num_spatial, device=self.J.device))



        

        J_sparse = J_sym * self.adjacency_mask



        

        coupling = torch.einsum('bi,ij,bj->b', z_spatial, J_sparse, z_spatial)



        

        field = torch.einsum('bi,i->b', z_spatial, self.h)



        

        H = -0.5 * coupling - field



        return H



    def sample_features(self, z_spatial, batch_size=None):

        

        if z_spatial is None:

            assert batch_size is not None

            device = self.feature_mu.device

            B = batch_size

        else:

            B = z_spatial.size(0)

            device = z_spatial.device



        

        eps = torch.randn(B, self.num_spatial, self.feature_dim, device=device)

        f_features = eps * torch.exp(0.5 * self.feature_logvar) + self.feature_mu



        

        if z_spatial is not None:

            

            active_mask = z_spatial.unsqueeze(-1)  

            f_features = f_features * active_mask



        return f_features



    def get_ising_matrix(self):

        

        return self._to_ising_matrix()



    def _to_ising_matrix(self):

        

        num_nodes = self.num_spatial  



        

        ising_mat = torch.zeros((num_nodes + 1, num_nodes + 1), device=self.J.device)



        

        J_sym = (self.J + self.J.t()) / 2

        J_sym = J_sym * (1 - torch.eye(num_nodes, device=self.J.device))



        

        J_sparse = J_sym * self.adjacency_mask



        

        ising_mat[:num_nodes, :num_nodes] = J_sparse / 8



        

        column_sums = J_sparse.sum(dim=0)

        ising_bias = self.h / 4 + column_sums / 8



        

        ising_mat[:num_nodes, -1] = ising_bias

        ising_mat[-1, :num_nodes] = ising_bias



        

        return ising_mat.detach().cpu().numpy()



    def get_block_gibbs_params(self):

        

        if len(self.grid_shape) != 4:

            raise ValueError("get_block_gibbs_params only works for 4-channel mode")



        C = self.grid_shape[0]  

        S = self.num_spatial // C  

        device = self.J.device



        

        J_reshaped = self.J.view(C, S, C, S)



        

        

        

        J_intra = torch.diagonal(J_reshaped, dim1=1, dim2=3).mean(dim=-1)  



        

        J_intra = (J_intra + J_intra.t()) / 2



        

        

        

        spatial_mask = (1 - torch.eye(S, device=device)).view(1, S, 1, S)

        

        J_inter = (J_reshaped * spatial_mask).sum(dim=(1, 3)) / spatial_mask.sum()



        

        J_inter = (J_inter + J_inter.t()) / 2



        

        h_per_channel = self.h.view(C, S).mean(dim=1)  



        return J_intra, J_inter, h_per_channel



    def get_ising_matrix_for_sa(self, sparsity_lambda=None, target_sparsity=None):

        

        

        if sparsity_lambda is None:

            sparsity_lambda = self.ising_sparsity_lambda

        if target_sparsity is None:

            target_sparsity = self.ising_target_sparsity



        num_nodes = self.num_spatial



        

        ising_mat = torch.zeros((num_nodes + 1, num_nodes + 1), device=self.J.device)



        

        J_sym = (self.J + self.J.t()) / 2

        J_sym = J_sym * (1 - torch.eye(num_nodes, device=self.J.device))



        

        J_sparse = J_sym * self.adjacency_mask



        

        

        if sparsity_lambda > 0:

            sparsity_coupling = -2 * sparsity_lambda / num_nodes

            J_with_sparsity = J_sparse + sparsity_coupling * torch.ones_like(J_sparse)

            

            J_with_sparsity = J_with_sparsity * (1 - torch.eye(num_nodes, device=self.J.device))

        else:

            J_with_sparsity = J_sparse



        

        

        if sparsity_lambda > 0:

            h_adjusted = self.h + 2 * sparsity_lambda * target_sparsity

        else:

            h_adjusted = self.h



        

        ising_mat[:num_nodes, :num_nodes] = J_with_sparsity / 8



        

        column_sums = J_with_sparsity.sum(dim=0)

        ising_bias = h_adjusted / 4 + column_sums / 8



        

        ising_mat[:num_nodes, -1] = ising_bias

        ising_mat[-1, :num_nodes] = ising_bias



        return ising_mat.detach().cpu().numpy()

