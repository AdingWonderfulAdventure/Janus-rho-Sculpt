import torch

import torch.nn as nn

import dgl

import dgl.function as fn

from typing import Union, Callable

import scipy

import torch.nn.functional as F



from stage3.models.gvp import GVPConv, GVP, _norm_no_nan

from stage3.models.interpolant_scheduler import InterpolantScheduler

from stage3.models.self_conditioning import SelfConditioningResidualLayer

from stage3.utils.dirflow import DirichletConditionalFlow, simplex_proj

from stage3.utils.embedding import get_time_embedding, _rbf



class EndpointVectorField(nn.Module):



    def __init__(self, n_atom_types: int,

                    canonical_feat_order: list,

                    interpolant_scheduler: InterpolantScheduler,

                    n_charges: int = 6,

                    n_bond_types: int = 4, 

                    n_vec_channels: int = 16,

                    n_cp_feats: int = 0, 

                    n_hidden_scalars: int = 64,

                    n_hidden_edge_feats: int = 64,

                    n_recycles: int = 1,

                    n_molecule_updates: int = 2, 

                    convs_per_update: int = 2,

                    n_message_gvps: int = 3, 

                    n_update_gvps: int = 3,

                    n_expansion_gvps: int = 3,

                    separate_mol_updaters: bool = False,

                    message_norm: Union[float, str] = 100,

                    update_edge_w_distance: bool = False,

                    rbf_dmax = 20,

                    rbf_dim = 16,

                    exclude_charges: bool = False,

                    continuous_inv_temp_schedule = None,

                    continuous_inv_temp_max: float = 10.0,

                    time_embedding_dim: int = 1,

                    a_token_dim: int = 0,

                    c_token_dim: int = 0,

                    e_token_dim: int = 0,

                    attention: bool = False,

                    n_heads: int = 1,

                    s_message_dim: int = None,

                    v_message_dim: int = None,

                    dropout: float = 0.0,

                    has_mask: bool = False,

                    self_conditioning: bool = False,

                    use_dst_feats: bool = False,

                    dst_feat_msg_reduction_factor: float = 4,

                    scprop: float = 0.5,

                    use_ed_frame: bool = False,

                    ed_global_dim: int = 0,

                    use_local_ed_stats: bool = False,

                    local_ed_clip_max: float = 1.0,

                    local_ed_threshold: float = 0.8,

                    local_ed_patch_radius_vox: int = 1,

                    use_protein_clearance_steering: bool = False,

                    protein_clearance_patch_radius_vox: int = 2,

                    protein_clearance_clip_min: float = -2.0,

                    protein_clearance_clip_max: float = 6.0,

                    protein_clearance_margin: float = 0.5,

                    protein_clearance_max_delta: float = 1.0,

                    ed_grid_origin_xyz=None,

                    ed_grid_spacing_xyz=None,

                    ed_grid_shape_xyz=None,

                    

                    

                    

                    

                    

    ):

        super().__init__()



        self.n_atom_types = n_atom_types

        self.n_charges = n_charges

        self.n_bond_types = n_bond_types

        self.n_hidden_scalars = n_hidden_scalars

        self.n_hidden_edge_feats = n_hidden_edge_feats

        self.n_vec_channels = n_vec_channels

        self.message_norm = message_norm

        self.n_recycles = n_recycles

        self.separate_mol_updaters: bool = separate_mol_updaters

        self.exclude_charges = exclude_charges

        self.interpolant_scheduler = interpolant_scheduler

        self.canonical_feat_order = canonical_feat_order

        self.time_embedding_dim = time_embedding_dim

        self.self_conditioning = self_conditioning

        self.has_mask = has_mask

        self.scprop = scprop

        self.use_ed_frame = use_ed_frame

        self.ed_global_dim = int(ed_global_dim)

        self.use_local_ed_stats = bool(use_local_ed_stats)

        self.local_ed_clip_max = float(local_ed_clip_max)

        self.local_ed_threshold = float(local_ed_threshold)

        self.local_ed_patch_radius_vox = int(local_ed_patch_radius_vox)

        self.use_protein_clearance_steering = bool(use_protein_clearance_steering)

        self.protein_clearance_patch_radius_vox = int(protein_clearance_patch_radius_vox)

        self.protein_clearance_clip_min = float(protein_clearance_clip_min)

        self.protein_clearance_clip_max = float(protein_clearance_clip_max)

        self.protein_clearance_margin = float(protein_clearance_margin)

        self.protein_clearance_max_delta = float(protein_clearance_max_delta)



        if self.use_local_ed_stats or self.use_protein_clearance_steering:

            if ed_grid_origin_xyz is None or ed_grid_spacing_xyz is None or ed_grid_shape_xyz is None:

                raise ValueError(

                    "Local-grid conditioning requires ed_grid_origin_xyz / ed_grid_spacing_xyz / ed_grid_shape_xyz."

                )

            self.register_buffer(

                'ed_grid_origin_xyz',

                torch.as_tensor(ed_grid_origin_xyz, dtype=torch.float32),

                persistent=False,

            )

            self.register_buffer(

                'ed_grid_spacing_xyz',

                torch.as_tensor(ed_grid_spacing_xyz, dtype=torch.float32),

                persistent=False,

            )

            self.register_buffer(

                'ed_grid_shape_xyz',

                torch.as_tensor(ed_grid_shape_xyz, dtype=torch.long),

                persistent=False,

            )

        if self.use_local_ed_stats:

            patch_offsets = torch.stack(

                torch.meshgrid(

                    torch.arange(-self.local_ed_patch_radius_vox, self.local_ed_patch_radius_vox + 1, dtype=torch.long),

                    torch.arange(-self.local_ed_patch_radius_vox, self.local_ed_patch_radius_vox + 1, dtype=torch.long),

                    torch.arange(-self.local_ed_patch_radius_vox, self.local_ed_patch_radius_vox + 1, dtype=torch.long),

                    indexing='ij',

                ),

                dim=-1,

            ).reshape(-1, 3)

            self.register_buffer('local_ed_patch_offsets_xyz', patch_offsets, persistent=False)

            self.local_ed_center_idx = int((patch_offsets == 0).all(dim=-1).nonzero(as_tuple=False).item())

            self.local_ed_scalar_dim = 6

            self.local_ed_scalar_proj = nn.Sequential(

                nn.Linear(self.local_ed_scalar_dim, n_hidden_scalars),

                nn.SiLU(),

                nn.Linear(n_hidden_scalars, n_hidden_scalars),

                nn.LayerNorm(n_hidden_scalars),

            )

            self.local_ed_vec_gate = nn.Sequential(

                nn.Linear(self.local_ed_scalar_dim, n_vec_channels),

                nn.Tanh(),

            )

            self._zero_init_local_ed_residuals()

        else:

            self.local_ed_scalar_dim = 0



        if self.use_protein_clearance_steering:

            protein_patch_offsets = torch.stack(

                torch.meshgrid(

                    torch.arange(-self.protein_clearance_patch_radius_vox, self.protein_clearance_patch_radius_vox + 1, dtype=torch.long),

                    torch.arange(-self.protein_clearance_patch_radius_vox, self.protein_clearance_patch_radius_vox + 1, dtype=torch.long),

                    torch.arange(-self.protein_clearance_patch_radius_vox, self.protein_clearance_patch_radius_vox + 1, dtype=torch.long),

                    indexing='ij',

                ),

                dim=-1,

            ).reshape(-1, 3)

            self.register_buffer('protein_clearance_patch_offsets_xyz', protein_patch_offsets, persistent=False)

            self.protein_clearance_center_idx = int(

                (protein_patch_offsets == 0).all(dim=-1).nonzero(as_tuple=False).item()

            )

            self.protein_clearance_scalar_dim = 10

            self.protein_clearance_steering_proj = nn.Sequential(

                nn.Linear(self.protein_clearance_scalar_dim, n_hidden_scalars),

                nn.SiLU(),

                nn.Linear(n_hidden_scalars, 2),

            )

            self._zero_init_protein_clearance_steering()

        else:

            self.protein_clearance_scalar_dim = 0



        if self.exclude_charges:

            raise ValueError("exclude_charges is deprecated")

            



        self.convs_per_update = convs_per_update

        self.n_molecule_updates = n_molecule_updates



        self.rbf_dmax = rbf_dmax

        self.rbf_dim = rbf_dim



        assert n_vec_channels >= 3, 'n_vec_channels must be >= 3'



        self.continuous_inv_temp_schedule = continuous_inv_temp_schedule

        self.continouts_inv_temp_max = continuous_inv_temp_max

        self.continuous_inv_temp_func = self.build_continuous_inv_temp_func(self.continuous_inv_temp_schedule, self.continouts_inv_temp_max) 



        self.n_cat_feats = { 

            'a': n_atom_types,

            'c': n_charges,

            'e': n_bond_types

        }



        n_mask_feats = int(has_mask)



        

        

        

        

        self.token_dims = {

            'a': a_token_dim,

            'c': c_token_dim,

            'e': e_token_dim

        }

        self.token_embeddings = nn.ModuleDict()

        for feat, token_dim in self.token_dims.items():

            if token_dim == 0:

                self.token_embeddings[feat] = None

            else:

                self.token_embeddings[feat] = nn.Embedding(self.n_cat_feats[feat] + n_mask_feats, token_dim)



        

        for modality, token_dim in self.token_dims.items():

            if token_dim == 0:

                self.token_dims[modality] = self.n_cat_feats[modality] + n_mask_feats





        self.scalar_embedding = nn.Sequential(

            nn.Linear(self.token_dims['a'] + self.token_dims['c'] + self.time_embedding_dim + self.ed_global_dim, n_hidden_scalars),

            nn.SiLU(),

            nn.Linear(n_hidden_scalars, n_hidden_scalars),

            nn.SiLU(),

            nn.LayerNorm(n_hidden_scalars)

        )

        if self.ed_global_dim > 0:

            self.null_ed_global = nn.Parameter(torch.zeros((self.ed_global_dim,), dtype=torch.float32))

        else:

            self.null_ed_global = None



        self.edge_embedding = nn.Sequential(

            nn.Linear(self.token_dims['e'], n_hidden_edge_feats),

            nn.SiLU(),

            nn.Linear(n_hidden_edge_feats, n_hidden_edge_feats),

            nn.SiLU(),

            nn.LayerNorm(n_hidden_edge_feats)

        )



        self.conv_layers = []

        for conv_idx in range(convs_per_update*n_molecule_updates):

            self.conv_layers.append(GVPConv(

                scalar_size=n_hidden_scalars,

                vector_size=n_vec_channels,

                n_cp_feats=n_cp_feats,

                edge_feat_size=n_hidden_edge_feats,

                n_message_gvps=n_message_gvps,

                n_update_gvps=n_update_gvps,

                n_expansion_gvps=n_expansion_gvps,

                message_norm=message_norm,

                rbf_dmax=rbf_dmax,

                rbf_dim=rbf_dim,

                attention=attention,

                n_heads=n_heads,

                s_message_dim=s_message_dim,

                v_message_dim=v_message_dim,

                dropout=dropout,

                use_dst_feats=use_dst_feats,

                dst_feat_msg_reduction_factor=dst_feat_msg_reduction_factor

            )

            )

        self.conv_layers = nn.ModuleList(self.conv_layers)



        

        self.node_position_updaters = nn.ModuleList([])

        self.edge_updaters = nn.ModuleList([])

        if self.separate_mol_updaters:

            n_updaters = n_molecule_updates

        else:

            n_updaters = 1

        for _ in range(n_updaters):

            self.node_position_updaters.append(NodePositionUpdate(n_hidden_scalars, n_vec_channels, n_gvps=3, n_cp_feats=n_cp_feats))

            self.edge_updaters.append(EdgeUpdate(n_hidden_scalars, n_hidden_edge_feats, update_edge_w_distance=update_edge_w_distance, rbf_dim=rbf_dim))





        self.node_output_head = nn.Sequential(

            nn.Linear(n_hidden_scalars, n_hidden_scalars),

            nn.SiLU(),

            nn.Linear(n_hidden_scalars, n_atom_types + n_charges)

        )



        self.to_edge_logits = nn.Sequential(

            nn.Linear(n_hidden_edge_feats, n_hidden_edge_feats),

            nn.SiLU(),

            nn.Linear(n_hidden_edge_feats, n_bond_types)

        )



        if self.self_conditioning:

            self.self_conditioning_residual_layer = SelfConditioningResidualLayer(

                n_atom_types=n_atom_types,

                n_charges=n_charges,

                n_bond_types=n_bond_types,

                node_embedding_dim=n_hidden_scalars,

                edge_embedding_dim=n_hidden_edge_feats,

                rbf_dim=rbf_dim,

                rbf_dmax=rbf_dmax

            )



    def build_continuous_inv_temp_func(self, schedule, max_inv_temp=None):



        if schedule is None:

            inv_temp_func = lambda t: 1.0

        elif schedule == 'linear':

            inv_temp_func = lambda t: max_inv_temp*(1 - t)

        elif callable(schedule):

            inv_temp_func = schedule

        else:

            raise ValueError(f'Invalid continuous_inv_temp_schedule: {schedule}')

        return inv_temp_func

        



    def forward(self, 

                g: dgl.DGLGraph, 

                t: torch.Tensor, 

                node_batch_idx: torch.Tensor, 

                upper_edge_mask: torch.Tensor, 

                apply_softmax=False, 

                remove_com=False,

                prev_dst_dict=None,

                ed_grid: torch.Tensor | None = None,

                protein_clearance_grid: torch.Tensor | None = None):

        

        device = g.device



        with g.local_scope():

            



            

            node_scalar_features = []

            if self.token_embeddings['a'] is None:

                node_scalar_features.append(g.ndata['a_t'])

                node_scalar_features.append(g.ndata['c_t'])

            else:

                node_scalar_features.append(self.token_embeddings['a'](g.ndata['a_t'].argmax(dim=-1)))

                node_scalar_features.append(self.token_embeddings['c'](g.ndata['c_t'].argmax(dim=-1)))



            

            if self.time_embedding_dim == 1:

                node_scalar_features.append(t[node_batch_idx].unsqueeze(-1))

            else:

                t_emb = get_time_embedding(t, embedding_dim=self.time_embedding_dim)

                t_emb = t_emb[node_batch_idx]

                node_scalar_features.append(t_emb)



            if self.ed_global_dim > 0:

                if 'ed_global' in g.ndata:

                    ed_global = g.ndata['ed_global']

                else:

                    assert self.null_ed_global is not None

                    ed_global = self.null_ed_global.to(device=device, dtype=node_scalar_features[0].dtype).view(1, -1)

                    ed_global = ed_global.expand(g.num_nodes(), -1)

                node_scalar_features.append(ed_global.to(dtype=node_scalar_features[0].dtype))

            

            node_scalar_features = torch.cat(node_scalar_features, dim=-1)

            node_scalar_features = self.scalar_embedding(node_scalar_features)



            node_positions = g.ndata['x_t']



            num_nodes = g.num_nodes()



            

            node_vec_features = torch.zeros((num_nodes, self.n_vec_channels, 3), device=device)

            

            

            

            if self.use_local_ed_stats and ed_grid is not None:

                local_scalar_residual, local_vec_residual = self.compute_local_ed_residuals(

                    ed_grid=ed_grid,

                    node_positions=node_positions,

                    node_batch_idx=node_batch_idx,

                    dtype=node_scalar_features.dtype,

                )

                node_scalar_features = node_scalar_features + local_scalar_residual

                node_vec_features = node_vec_features + local_vec_residual



            

            if self.token_embeddings['e'] is None:

                edge_features = g.edata['e_t']

            else:

                edge_features = self.token_embeddings['e'](g.edata['e_t'].argmax(dim=-1))

            edge_features = self.edge_embedding(edge_features)



        

        

        

        

        

        

        if self.self_conditioning and prev_dst_dict is None:



            train_self_condition = self.training and (torch.rand(1) > self.scprop).item()

            inference_first_step = not self.training and (t == 0).all().item()



            if train_self_condition or inference_first_step:

                with torch.no_grad():

                    prev_dst_dict = self.denoise_graph(

                        g, 

                        node_scalar_features.clone(), 

                        node_vec_features.clone(), 

                        node_positions.clone(), 

                        edge_features.clone(),

                        node_batch_idx, upper_edge_mask, apply_softmax=True, remove_com=False,

                        ed_grid=ed_grid, protein_clearance_grid=protein_clearance_grid)



        if self.self_conditioning and prev_dst_dict is not None:

            

            node_scalar_features, node_positions, node_vec_features, edge_features = self.self_conditioning_residual_layer(

                g, node_scalar_features, node_positions, node_vec_features, edge_features, 

                prev_dst_dict, node_batch_idx, upper_edge_mask

            )



        

        dst_dict = self.denoise_graph(

            g,

            node_scalar_features,

            node_vec_features,

            node_positions,

            edge_features,

            node_batch_idx,

            upper_edge_mask,

            apply_softmax,

            remove_com,

            ed_grid=ed_grid,

            protein_clearance_grid=protein_clearance_grid,

        )

        return dst_dict



    def _zero_init_local_ed_residuals(self):

        if not self.use_local_ed_stats:

            return

        scalar_linear = self.local_ed_scalar_proj[2]

        if isinstance(scalar_linear, nn.Linear):

            nn.init.zeros_(scalar_linear.weight)

            if scalar_linear.bias is not None:

                nn.init.zeros_(scalar_linear.bias)

        gate_linear = self.local_ed_vec_gate[0]

        if isinstance(gate_linear, nn.Linear):

            nn.init.zeros_(gate_linear.weight)

            if gate_linear.bias is not None:

                nn.init.zeros_(gate_linear.bias)



    def _zero_init_protein_clearance_steering(self):

        if not self.use_protein_clearance_steering:

            return

        final_linear = self.protein_clearance_steering_proj[2]

        if isinstance(final_linear, nn.Linear):

            nn.init.zeros_(final_linear.weight)

            if final_linear.bias is not None:

                nn.init.zeros_(final_linear.bias)





    def denoise_graph(self, g: dgl.DGLGraph,

                      node_scalar_features: torch.Tensor,

                      node_vec_features: torch.Tensor,

                      node_positions: torch.Tensor,

                      edge_features: torch.Tensor, 

                      node_batch_idx: torch.Tensor, 

                      upper_edge_mask: torch.Tensor,

                      apply_softmax: bool = False,

                      remove_com: bool = False,

                      ed_grid: torch.Tensor | None = None,

                      protein_clearance_grid: torch.Tensor | None = None):



        x_diff, d = self.precompute_distances(g)

        for recycle_idx in range(self.n_recycles):

            for conv_idx, conv in enumerate(self.conv_layers):



                

                node_scalar_features, node_vec_features = conv(g, 

                        scalar_feats=node_scalar_features, 

                        coord_feats=node_positions,

                        vec_feats=node_vec_features,

                        edge_feats=edge_features,

                        x_diff=x_diff,

                        d=d

                )



                

                if conv_idx != 0 and (conv_idx + 1) % self.convs_per_update == 0:



                    if self.separate_mol_updaters:

                        updater_idx = conv_idx // self.convs_per_update

                    else:

                        updater_idx = 0



                    prev_node_positions = node_positions

                    node_positions = self.node_position_updaters[updater_idx](node_scalar_features, node_positions, node_vec_features)

                    if self.use_protein_clearance_steering and protein_clearance_grid is not None:

                        base_delta = node_positions - prev_node_positions

                        protein_delta = self.compute_protein_clearance_position_delta(

                            protein_clearance_grid=protein_clearance_grid,

                            node_positions=node_positions,

                            base_delta=base_delta,

                            node_batch_idx=node_batch_idx,

                            dtype=node_positions.dtype,

                        )

                        node_positions = node_positions + protein_delta



                    x_diff, d = self.precompute_distances(g, node_positions)

                    if self.use_local_ed_stats and ed_grid is not None:

                        local_scalar_residual, local_vec_residual = self.compute_local_ed_residuals(

                            ed_grid=ed_grid,

                            node_positions=node_positions,

                            node_batch_idx=node_batch_idx,

                            dtype=node_scalar_features.dtype,

                        )

                        node_scalar_features = node_scalar_features + local_scalar_residual

                        node_vec_features = node_vec_features + local_vec_residual



                    edge_features = self.edge_updaters[updater_idx](g, node_scalar_features, edge_features, d=d)



            

        

        node_scalar_features = self.node_output_head(node_scalar_features)

        atom_type_logits = node_scalar_features[:, :self.n_atom_types]

        if not self.exclude_charges:

            atom_charge_logits = node_scalar_features[:, self.n_atom_types:]



        

        ue_feats = edge_features[upper_edge_mask]

        le_feats = edge_features[~upper_edge_mask]

        edge_logits = self.to_edge_logits(ue_feats + le_feats)



        

        if remove_com:

            g.ndata['x_1_pred'] = node_positions

            g.ndata['x_1_pred'] = g.ndata['x_1_pred'] - dgl.readout_nodes(g, feat='x_1_pred', op='mean')[node_batch_idx]

            node_positions = g.ndata['x_1_pred']



        

        dst_dict = {

            'x': node_positions,

            'a': atom_type_logits,

            'e': edge_logits

        }

        if not self.exclude_charges:

            dst_dict['c'] = atom_charge_logits



        

        

        

        if apply_softmax:

            for feat in dst_dict.keys():

                if feat in ['a', 'c', 'e']: 

                    dst_dict[feat] = torch.softmax(dst_dict[feat], dim=-1) 



        return dst_dict



    def compute_local_ed_residuals(

        self,

        ed_grid: torch.Tensor,

        node_positions: torch.Tensor,

        node_batch_idx: torch.Tensor,

        dtype: torch.dtype,

    ):

        patch = self.sample_local_ed_patch(ed_grid, node_positions, node_batch_idx).clamp_(0.0, self.local_ed_clip_max)

        center = patch[:, self.local_ed_center_idx]

        patch_mean = patch.mean(dim=-1)

        patch_max = patch.max(dim=-1).values

        patch_std = patch.std(dim=-1, unbiased=False)

        patch_frac_ge = (patch >= self.local_ed_threshold).to(patch.dtype).mean(dim=-1)

        grad_vec = self.compute_local_ed_gradient(ed_grid, node_positions, node_batch_idx).to(patch.dtype)

        grad_mag = grad_vec.norm(dim=-1)

        scalar_stats = torch.stack(

            [center, patch_mean, patch_max, patch_std, patch_frac_ge, grad_mag],

            dim=-1,

        )

        scalar_residual = self.local_ed_scalar_proj(scalar_stats.to(dtype=dtype))

        vec_gate = self.local_ed_vec_gate(scalar_stats.to(dtype=dtype))

        grad_norm = grad_vec.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        grad_unit = (grad_vec / grad_norm).to(dtype=dtype)

        vec_residual = vec_gate.unsqueeze(-1) * grad_unit.unsqueeze(1)

        return scalar_residual, vec_residual



    def compute_protein_clearance_position_delta(

        self,

        protein_clearance_grid: torch.Tensor,

        node_positions: torch.Tensor,

        base_delta: torch.Tensor,

        node_batch_idx: torch.Tensor,

        dtype: torch.dtype,

    ) -> torch.Tensor:

        if node_positions.numel() == 0:

            return node_positions.new_zeros((0, 3))



        patch = self.sample_local_grid_patch(

            protein_clearance_grid,

            node_positions,

            node_batch_idx,

            self.protein_clearance_patch_offsets_xyz,

        ).clamp_(self.protein_clearance_clip_min, self.protein_clearance_clip_max)

        center = patch[:, self.protein_clearance_center_idx]

        patch_min = patch.min(dim=-1).values

        patch_mean = patch.mean(dim=-1)

        patch_std = patch.std(dim=-1, unbiased=False)

        frac_lt_zero = (patch < 0.0).to(patch.dtype).mean(dim=-1)

        frac_lt_margin = (patch < self.protein_clearance_margin).to(patch.dtype).mean(dim=-1)

        penetration_mean = (-patch).clamp_min(0.0).mean(dim=-1)



        grad_vec = self.compute_local_grid_gradient(

            protein_clearance_grid,

            node_positions,

            node_batch_idx,

        ).to(patch.dtype)

        grad_mag = grad_vec.norm(dim=-1)

        grad_unit = grad_vec / grad_mag.unsqueeze(-1).clamp_min(1.0e-6)



        normal_dot = (base_delta.to(patch.dtype) * grad_unit).sum(dim=-1)

        inward_mag = (-normal_dot).clamp_min(0.0)

        delta_norm = base_delta.to(patch.dtype).norm(dim=-1)

        scalar_stats = torch.stack(

            [

                center,

                patch_min,

                patch_mean,

                patch_std,

                frac_lt_zero,

                frac_lt_margin,

                penetration_mean,

                grad_mag,

                inward_mag,

                delta_norm,

            ],

            dim=-1,

        )

        steering = self.protein_clearance_steering_proj(scalar_stats.to(dtype=dtype))

        cancel_scale = torch.tanh(steering[:, :1])

        push_scale = torch.tanh(steering[:, 1:2])

        violation = (self.protein_clearance_margin - center).clamp_min(0.0).unsqueeze(-1)

        delta = cancel_scale * inward_mag.unsqueeze(-1) * grad_unit.to(dtype=dtype)

        delta = delta + push_scale * violation.to(dtype=dtype) * grad_unit.to(dtype=dtype)



        delta_norm = delta.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)

        max_delta = float(self.protein_clearance_max_delta)

        if max_delta > 0:

            delta = delta * (max_delta / delta_norm).clamp(max=1.0)

        return delta.to(dtype=node_positions.dtype)



    def sample_local_ed_patch(

        self,

        ed_grid: torch.Tensor,

        node_positions: torch.Tensor,

        node_batch_idx: torch.Tensor,

    ) -> torch.Tensor:

        return self.sample_local_grid_patch(ed_grid, node_positions, node_batch_idx, self.local_ed_patch_offsets_xyz)



    def sample_local_grid_patch(

        self,

        grid: torch.Tensor,

        node_positions: torch.Tensor,

        node_batch_idx: torch.Tensor,

        offsets_xyz: torch.Tensor,

    ) -> torch.Tensor:

        if node_positions.numel() == 0:

            return node_positions.new_zeros((0, int(offsets_xyz.shape[0])))



        grid_xyz = ((node_positions - self.ed_grid_origin_xyz.view(1, 3)) / self.ed_grid_spacing_xyz.view(1, 3).clamp_min(1e-6)).round().to(torch.long)

        patch_xyz = grid_xyz.unsqueeze(1) + offsets_xyz.view(1, -1, 3)

        max_xyz = (self.ed_grid_shape_xyz.view(1, 1, 3) - 1).clamp_min(0)

        patch_xyz = patch_xyz.clamp_min(0)

        patch_xyz = torch.minimum(patch_xyz, max_xyz)

        batch_idx = node_batch_idx.to(torch.long).unsqueeze(1).expand(-1, patch_xyz.size(1))

        x_idx = patch_xyz[..., 0]

        y_idx = patch_xyz[..., 1]

        z_idx = patch_xyz[..., 2]

        patch = grid[batch_idx, 0, z_idx, y_idx, x_idx]

        return patch.to(dtype=node_positions.dtype)



    def sample_local_ed_neighbors(

        self,

        ed_grid: torch.Tensor,

        node_positions: torch.Tensor,

        node_batch_idx: torch.Tensor,

        offsets_xyz: torch.Tensor,

    ) -> torch.Tensor:

        return self.sample_local_grid_neighbors(ed_grid, node_positions, node_batch_idx, offsets_xyz)



    def sample_local_grid_neighbors(

        self,

        grid: torch.Tensor,

        node_positions: torch.Tensor,

        node_batch_idx: torch.Tensor,

        offsets_xyz: torch.Tensor,

    ) -> torch.Tensor:

        grid_xyz = ((node_positions - self.ed_grid_origin_xyz.view(1, 3)) / self.ed_grid_spacing_xyz.view(1, 3).clamp_min(1e-6)).round().to(torch.long)

        query_xyz = grid_xyz.unsqueeze(1) + offsets_xyz.view(1, -1, 3)

        max_xyz = (self.ed_grid_shape_xyz.view(1, 1, 3) - 1).clamp_min(0)

        query_xyz = query_xyz.clamp_min(0)

        query_xyz = torch.minimum(query_xyz, max_xyz)

        batch_idx = node_batch_idx.to(torch.long).unsqueeze(1).expand(-1, query_xyz.size(1))

        x_idx = query_xyz[..., 0]

        y_idx = query_xyz[..., 1]

        z_idx = query_xyz[..., 2]

        vals = grid[batch_idx, 0, z_idx, y_idx, x_idx]

        return vals.to(dtype=node_positions.dtype)



    def compute_local_ed_gradient(

        self,

        ed_grid: torch.Tensor,

        node_positions: torch.Tensor,

        node_batch_idx: torch.Tensor,

    ) -> torch.Tensor:

        return self.compute_local_grid_gradient(ed_grid, node_positions, node_batch_idx)



    def compute_local_grid_gradient(

        self,

        grid: torch.Tensor,

        node_positions: torch.Tensor,

        node_batch_idx: torch.Tensor,

    ) -> torch.Tensor:

        offsets_xyz = torch.tensor(

            [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],

            device=node_positions.device,

            dtype=torch.long,

        )

        neigh = self.sample_local_grid_neighbors(grid, node_positions, node_batch_idx, offsets_xyz)

        spacing = self.ed_grid_spacing_xyz.to(device=node_positions.device, dtype=node_positions.dtype).clamp_min(1e-6)

        grad_x = (neigh[:, 0] - neigh[:, 1]) / (2.0 * spacing[0])

        grad_y = (neigh[:, 2] - neigh[:, 3]) / (2.0 * spacing[1])

        grad_z = (neigh[:, 4] - neigh[:, 5]) / (2.0 * spacing[2])

        return torch.stack([grad_x, grad_y, grad_z], dim=-1)

    

    def precompute_distances(self, g: dgl.DGLGraph, node_positions=None):

        



        with g.local_scope():



            if node_positions is None:

                g.ndata['x_d'] = g.ndata['x_t']

            else:

                g.ndata['x_d'] = node_positions



            g.apply_edges(fn.u_sub_v("x_d", "x_d", "x_diff"))

            dij = _norm_no_nan(g.edata['x_diff'], keepdims=True) + 1e-8

            x_diff = g.edata['x_diff'] / dij

            d = _rbf(dij.squeeze(1), D_max=self.rbf_dmax, D_count=self.rbf_dim)

        

        return x_diff, d

      

    def integrate(self, g: dgl.DGLGraph, 

        node_batch_idx: torch.Tensor,

        upper_edge_mask: torch.Tensor, 

        n_timesteps: int, 

        visualize=False, **kwargs):

        

        endpoint_correction = kwargs.pop('endpoint_correction', None)



        

        t = torch.linspace(0, 1, n_timesteps, device=g.device)



        

        alpha_t = self.interpolant_scheduler.alpha_t(t) 

        alpha_t_prime = self.interpolant_scheduler.alpha_t_prime(t)



        

        for feat in self.canonical_feat_order:

            if feat == 'e':

                data_src = g.edata

            else:

                data_src = g.ndata

            data_src[f'{feat}_t'] = data_src[f'{feat}_0']





        

        if visualize:

            traj_frames = {}

            for feat in self.canonical_feat_order:

                if feat == "e":

                    data_src = g.edata

                    split_sizes = g.batch_num_edges()

                else:

                    data_src = g.ndata

                    split_sizes = g.batch_num_nodes()



                split_sizes = split_sizes.detach().cpu().tolist()

                init_frame = data_src[f'{feat}_0'].detach().cpu()

                init_frame = torch.split(init_frame, split_sizes)

                traj_frames[feat] = [ init_frame ]

                traj_frames[f'{feat}_1_pred'] = []

    

        dst_dict = None

        for s_idx in range(1,t.shape[0]):



            

            s_i = t[s_idx]

            t_i = t[s_idx - 1]

            alpha_t_i = alpha_t[s_idx - 1]

            alpha_s_i = alpha_t[s_idx]

            alpha_t_prime_i = alpha_t_prime[s_idx - 1]



            

            g, dst_dict = self.step(g, 

                s_i, t_i, alpha_t_i, alpha_s_i, alpha_t_prime_i, 

                node_batch_idx, upper_edge_mask, prev_dst_dict=dst_dict,

                endpoint_correction=endpoint_correction,

                correction_step_index=s_idx,

                correction_n_timesteps=int(t.shape[0]),

                **kwargs)



            if visualize:

                for feat in self.canonical_feat_order:



                    if feat == "e":

                        g_data_src = g.edata

                    else:

                        g_data_src = g.ndata



                    if feat == 'e':

                        split_sizes = g.batch_num_edges()

                    else:

                        split_sizes = g.batch_num_nodes()

                    split_sizes = split_sizes.detach().cpu().tolist()

                    frame = g_data_src[f'{feat}_t'].detach().cpu()

                    frame = torch.split(frame, split_sizes)

                    traj_frames[feat].append(frame)





                    

                    ep_key = f'{feat}_1_pred'

                    if ep_key not in g_data_src: 

                        

                        

                        continue

                    ep_frame = g_data_src[ep_key].detach().cpu()

                    ep_frame = torch.split(ep_frame, split_sizes)

                    traj_frames[ep_key].append(ep_frame)



        

        for feat in self.canonical_feat_order:



            if feat == "e":

                g_data_src = g.edata

            else:

                g_data_src = g.ndata



            g_data_src[f'{feat}_1'] = g_data_src[f'{feat}_t']



        if visualize:



            

            

            reshaped_traj_frames = []

            for mol_idx in range(g.batch_size):

                molecule_dict = {}

                for feat in traj_frames.keys():

                    feat_traj = []

                    n_frames = len(traj_frames[feat])

                    for frame_idx in range(n_frames):

                        feat_traj.append(traj_frames[feat][frame_idx][mol_idx])

                    molecule_dict[feat] = torch.stack(feat_traj)

                reshaped_traj_frames.append(molecule_dict)





            return g, reshaped_traj_frames

        

        return g

    

    def step(self, g: dgl.DGLGraph, s_i: torch.Tensor, t_i: torch.Tensor,

             alpha_t_i: torch.Tensor, alpha_s_i: torch.Tensor, alpha_t_prime_i: torch.Tensor,

             node_batch_idx: torch.Tensor, upper_edge_mask: torch.Tensor, 

             prev_dst_dict: dict, inv_temp_func=None, ed_grid: torch.Tensor | None = None,

             protein_clearance_grid: torch.Tensor | None = None,

             endpoint_correction=None,

             correction_step_index: int | None = None,

             correction_n_timesteps: int | None = None,

             **kwargs):

        

        if inv_temp_func is None:

            inv_temp_func = self.continuous_inv_temp_func

        

        

        dst_dict = self(

            g, 

            t=torch.full((g.batch_size,), t_i, device=g.device),

            node_batch_idx=node_batch_idx,

            upper_edge_mask=upper_edge_mask,

            apply_softmax=True,

            remove_com=not self.use_ed_frame,

            prev_dst_dict=prev_dst_dict,

            ed_grid=ed_grid,

            protein_clearance_grid=protein_clearance_grid,

        )

        if endpoint_correction is not None:

            dst_dict = endpoint_correction.correct_endpoint(

                g,

                dst_dict,

                node_batch_idx,

                upper_edge_mask,

                step_index=int(correction_step_index or 0),

                n_timesteps=int(correction_n_timesteps or 0),

            )



        

        for feat_idx, feat in enumerate(self.canonical_feat_order):

            if feat == "e":

                data_src = g.edata

            else:

                data_src = g.ndata



            x_t = data_src[f'{feat}_t']

            x_1 = dst_dict[feat]



            if feat == "e":

                x_t = x_t[upper_edge_mask]



            

            vf = self.vector_field(x_t, x_1, alpha_t_i[feat_idx], alpha_t_prime_i[feat_idx])



            

            vf = vf*inv_temp_func(t_i)



            

            



            

            x_s = x_t + vf*(s_i - t_i)



            if feat == "e":



                

                e_s = torch.zeros_like(g.edata['e_0'])

                e_s[upper_edge_mask] = x_s

                e_s[~upper_edge_mask] = x_s

                x_s = e_s



                e_1 = torch.zeros_like(g.edata['e_0'])

                e_1[upper_edge_mask] = dst_dict[feat]

                e_1[~upper_edge_mask] = dst_dict[feat]

                x_1 = e_1



            

            data_src[f'{feat}_1_pred'] = x_1.detach().clone()



            

            data_src[f'{feat}_t'] = x_s



        return g, dst_dict





    def vector_field(self, x_t, x_1, alpha_t, alpha_t_prime):

        vf = alpha_t_prime/(1 - alpha_t) * (x_1 - x_t)

        return vf





    def sample_conditional_path(self, g, t, node_batch_idx, edge_batch_idx, upper_edge_mask):

        

        

        

        src_weights, dst_weights = self.interpolant_scheduler.interpolant_weights(t)



        for feat_idx, feat in enumerate(self.canonical_feat_order):



            if feat == 'e':

                continue



            src_weight, dst_weight = src_weights[:, feat_idx][node_batch_idx].unsqueeze(-1), dst_weights[:, feat_idx][node_batch_idx].unsqueeze(-1)

            g.ndata[f'{feat}_t'] = src_weight * g.ndata[f'{feat}_0'] + dst_weight * g.ndata[f'{feat}_1_true']



        e_idx = self.canonical_feat_order.index('e')

        src_weight, dst_weight = src_weights[:, e_idx][edge_batch_idx].unsqueeze(-1), dst_weights[:, e_idx][edge_batch_idx].unsqueeze(-1)

        g.edata[f'e_t'] = src_weight * g.edata[f'e_0'] + dst_weight * g.edata[f'e_1_true']



        return g





class VectorField(EndpointVectorField):



    def __init__(self, *args, **kwargs):

        if 'self_conditioning' in kwargs and kwargs['self_conditioning']:

            raise ValueError("self_conditioning is not supported for vector field parameterization")

        super().__init__(*args, **kwargs)



    def forward(self, g: dgl.DGLGraph, t: torch.Tensor, 

                 node_batch_idx: torch.Tensor, upper_edge_mask: torch.Tensor, apply_softmax=False, remove_com=False,

                 ed_grid: torch.Tensor | None = None,

                 protein_clearance_grid: torch.Tensor | None = None):

        

        dst_dict = super().forward(

            g, t, node_batch_idx, upper_edge_mask, apply_softmax, remove_com,

            ed_grid=ed_grid, protein_clearance_grid=protein_clearance_grid,

        )

        dst_dict['x'] = dst_dict['x'] - g.ndata['x_t']

        return dst_dict

    

    def step(self, g: dgl.DGLGraph, s_i: torch.Tensor, t_i: torch.Tensor,

             alpha_t_i: torch.Tensor, alpha_s_i: torch.Tensor, alpha_t_prime_i: torch.Tensor,

             node_batch_idx: torch.Tensor, upper_edge_mask: torch.Tensor, ed_grid: torch.Tensor | None = None,

             protein_clearance_grid: torch.Tensor | None = None):

        

        

        vec_field = self(

            g, 

            t=torch.full((g.batch_size,), t_i, device=g.device),

            node_batch_idx=node_batch_idx,

            upper_edge_mask=upper_edge_mask,

            apply_softmax=False,

            remove_com=False,

            ed_grid=ed_grid,

            protein_clearance_grid=protein_clearance_grid,

        )



        

        for feat_idx, feat in enumerate(self.canonical_feat_order):



            if feat == "e":

                x_t = g.edata[f'e_t'][upper_edge_mask]

            else:

                x_t = g.ndata[f'{feat}_t']



            

            x_s = x_t + vec_field[feat]*(s_i - t_i)



            

            if feat == "e":

                x_t = torch.zeros_like(g.edata['e_0'])

                x_t[upper_edge_mask] = x_s

                x_t[~upper_edge_mask] = x_s

                g.edata[f'{feat}_t'] = x_t

            else:

                x_t = x_s

                g.ndata[f'{feat}_t'] = x_t



        if not self.use_ed_frame:

            g.ndata['x_t'] = g.ndata['x_t'] - dgl.readout_nodes(g, feat='x_t', op='mean')[node_batch_idx]



        return g





class DirichletVectorField(EndpointVectorField):



    def __init__(self, *args, w_max=32, **kwargs):

        super().__init__(*args, **kwargs)

        self.w_max = w_max

        self.categorical_condflows = {}

        self.categorical_condflows['a'] = DirichletConditionalFlow(K=self.n_atom_types, alpha_min=0, alpha_max=w_max+2, alpha_spacing=0.01)

        self.categorical_condflows['c'] = DirichletConditionalFlow(K=self.n_charges, alpha_min=0, alpha_max=w_max+2, alpha_spacing=0.01)

        self.categorical_condflows['e'] = DirichletConditionalFlow(K=self.n_bond_types, alpha_min=0, alpha_max=w_max+2, alpha_spacing=0.01)





        self.n_cat_dict = {

            'a': self.n_atom_types,

            'c': self.n_charges,

            'e': self.n_bond_types

        }



    def alpha_to_w(self, alpha_t):

        return alpha_t*self.w_max + 1



    def sample_conditional_path(self, g, t, node_batch_idx, edge_batch_idx, upper_edge_mask):

        

        

        alpha_t = self.interpolant_scheduler.alpha_t(t) 

        for feat_idx, feat in enumerate(self.canonical_feat_order):



            

            if feat == 'e':

                continue



            if feat == 'x':

                src_weights, dst_weights = 1 - alpha_t, alpha_t

                src_weight, dst_weight = src_weights[:, feat_idx][node_batch_idx].unsqueeze(-1), dst_weights[:, feat_idx][node_batch_idx].unsqueeze(-1)

                g.ndata[f'{feat}_t'] = src_weight * g.ndata[f'{feat}_0'] + dst_weight * g.ndata[f'{feat}_1_true']

            else: 

                alpha_expanded = alpha_t[:, feat_idx][node_batch_idx].unsqueeze(-1)

                w_t = self.alpha_to_w(alpha_expanded)

                dirichlet_params = torch.ones_like(g.ndata[f'{feat}_1_true']) + w_t*g.ndata[f'{feat}_1_true']

                g.ndata[f'{feat}_t'] = torch.distributions.Dirichlet(dirichlet_params).sample()



        

        e_idx = self.canonical_feat_order.index('e')

        alpha_expanded = alpha_t[:, e_idx][edge_batch_idx][upper_edge_mask].unsqueeze(-1)

        w_t = self.alpha_to_w(alpha_expanded)

        dirichlet_params = torch.ones_like(g.edata[f'e_1_true'][upper_edge_mask]) + w_t*(g.edata[f'e_1_true'][upper_edge_mask])

        ue_samples = torch.distributions.Dirichlet(dirichlet_params).sample()

        g.edata['e_t'] = torch.zeros_like(g.edata['e_1_true'])

        g.edata[f'e_t'][upper_edge_mask] = ue_samples

        g.edata[f'e_t'][~upper_edge_mask] = ue_samples



        return g

    

    def step(self, g: dgl.DGLGraph, s_i: torch.Tensor, t_i: torch.Tensor,

             alpha_t_i: torch.Tensor, alpha_s_i: torch.Tensor, alpha_t_prime_i: torch.Tensor,

             node_batch_idx: torch.Tensor, upper_edge_mask: torch.Tensor, prev_dst_dict: dict,

             ed_grid: torch.Tensor | None = None,

             protein_clearance_grid: torch.Tensor | None = None):

        

        

        

        

        dst_dict = self(

            g, 

            t=torch.full((g.batch_size,), t_i, device=g.device),

            node_batch_idx=node_batch_idx,

            upper_edge_mask=upper_edge_mask,

            apply_softmax=True,

            remove_com=not self.use_ed_frame,

            prev_dst_dict=prev_dst_dict,

            ed_grid=ed_grid,

            protein_clearance_grid=protein_clearance_grid,

        )



        

        x_1 = dst_dict['x']

        x_t = g.ndata['x_t']

        vf = self.vector_field(x_t, x_1, alpha_t_i[0], alpha_t_prime_i[0])

        g.ndata['x_t'] = x_t + (s_i - t_i)*vf



        

        g.ndata['x_1_pred'] = x_1.detach().clone()



        

        w_t = self.alpha_to_w(alpha_t_i)

        w_s = self.alpha_to_w(alpha_s_i)





        

        for feat_idx, feat in enumerate(self.canonical_feat_order):

            if feat not in ['a', 'c']:

                continue

            w_t_feat = w_t[feat_idx]

            w_s_feat = w_s[feat_idx]

            x_t = g.ndata[f'{feat}_t'] 



            c_factor = self.categorical_condflows[feat].c_factor(

                x_t.cpu().numpy(),

                w_t_feat.item()

            )

            

            c_factor = torch.from_numpy(c_factor).to(g.device).float()

            if torch.isnan(c_factor).any():

                

                print('NAN c_factor')

                c_factor = torch.nan_to_num(c_factor)



            

            eps = torch.eye(self.n_cat_dict[feat], device=g.device) 



            

            cond_vec_fields = (eps[:, None, :] - x_t[None, :, :]) * c_factor.unsqueeze(0) 

            endpoint_probs = dst_dict[feat] 

            endpoint_probs = endpoint_probs.transpose(0, 1).unsqueeze(-1) 

            marginal_vec_field = ( endpoint_probs * cond_vec_fields ).sum(dim=0)

            

            

            x_s = x_t + marginal_vec_field*(w_s_feat - w_t_feat)



            

            x_s = self.project_simplex(x_s)



            

            g.ndata[f'{feat}_t'] = x_s



            

            g.ndata[f'{feat}_1_pred'] = dst_dict[feat].detach().clone()



        

        e_idx = self.canonical_feat_order.index('e')

        w_t_e = w_t[e_idx]

        w_s_e = w_s[e_idx]

        x_t = g.edata['e_t'][upper_edge_mask] 

        c_factor = self.categorical_condflows['e'].c_factor(

            x_t.cpu().numpy(),

            w_t_e.item()

        )

        c_factor = torch.from_numpy(c_factor).to(g.device).float()

        if torch.isnan(c_factor).any():

            

            print('NAN c_factor')

            c_factor = torch.nan_to_num(c_factor)

        

        eps = torch.eye(self.n_cat_dict['e'], device=g.device) 



        

        cond_vec_fields = (eps[:, None, :] - x_t[None, :, :]) * c_factor.unsqueeze(0) 

        endpoint_probs = dst_dict[feat] 

        endpoint_probs = endpoint_probs.transpose(0, 1).unsqueeze(-1) 

        marginal_vec_field = ( endpoint_probs * cond_vec_fields ).sum(dim=0)

        x_s = x_t + marginal_vec_field*(w_s_e - w_t_e)

        g.edata['e_t'][upper_edge_mask] = x_s

        g.edata['e_t'][~upper_edge_mask] = x_s



        

        e_1_pred = torch.zeros_like(g.edata['e_0'])

        e_1_pred[upper_edge_mask] = dst_dict['e']

        e_1_pred[~upper_edge_mask] = dst_dict['e']

        g.edata['e_1_pred'] = e_1_pred

        

        return g, dst_dict

    

    def project_simplex(self, x_s: torch.Tensor):

        n, c = x_s.shape

        ref_sum = torch.ones(n, dtype=x_s.dtype, device=x_s.device)

        if not torch.allclose(x_s.sum(dim=-1), ref_sum, atol=1e-4) or not (x_s >= 0).all():

            

            x_s = simplex_proj(x_s)

        return x_s



class NodePositionUpdate(nn.Module):



    def __init__(self, n_scalars, n_vec_channels, n_gvps: int = 3, n_cp_feats: int = 0):

        super().__init__()



        self.gvps = []

        for i in range(n_gvps):



            if i == n_gvps - 1:

                vectors_out = 1

                vectors_activation = nn.Identity()

            else:

                vectors_out = n_vec_channels

                vectors_activation = nn.Sigmoid()



            self.gvps.append(

                GVP(

                    dim_feats_in=n_scalars,

                    dim_feats_out=n_scalars,

                    dim_vectors_in=n_vec_channels,

                    dim_vectors_out=vectors_out,

                    n_cp_feats=n_cp_feats,

                    vectors_activation=vectors_activation,

                )

            )

        self.gvps = nn.Sequential(*self.gvps)



    def forward(self, scalars: torch.Tensor, positions: torch.Tensor, vectors: torch.Tensor):

        _, vector_updates = self.gvps((scalars, vectors))

        return positions + vector_updates.squeeze(1)

    

class EdgeUpdate(nn.Module):



    def __init__(self, n_node_scalars, n_edge_feats, update_edge_w_distance=False, rbf_dim=16):

        super().__init__()



        self.update_edge_w_distance = update_edge_w_distance



        input_dim = n_node_scalars*2 + n_edge_feats

        if update_edge_w_distance:

            input_dim += rbf_dim



        self.edge_update_fn = nn.Sequential(

            nn.Linear(input_dim, n_edge_feats),

            nn.SiLU(),

            nn.Linear(n_edge_feats, n_edge_feats),

            nn.SiLU(),

        )



        self.edge_norm = nn.LayerNorm(n_edge_feats)



    def forward(self, g: dgl.DGLGraph, node_scalars, edge_feats, d):

        



        

        src_idxs, dst_idxs = g.edges()



        mlp_inputs = [

            node_scalars[src_idxs],

            node_scalars[dst_idxs],

            edge_feats,

        ]



        if self.update_edge_w_distance:

            mlp_inputs.append(d)



        edge_feats = self.edge_norm(edge_feats + self.edge_update_fn(torch.cat(mlp_inputs, dim=-1)))

        return edge_feats

