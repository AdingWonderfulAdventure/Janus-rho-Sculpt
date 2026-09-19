from typing import Dict, List

import torch

import torch.optim as optim

import torch.nn as nn

import pytorch_lightning as pl

import dgl

import torch.nn.functional as fn

from torch.distributions import Exponential

from pathlib import Path



from stage3.models.lr_scheduler import LRScheduler

from stage3.models.interpolant_scheduler import InterpolantScheduler

from stage3.models.vector_field import EndpointVectorField, VectorField, DirichletVectorField

from stage3.models.ctmc_vector_field import CTMCVectorField

from stage3.models.ed_utils import DEFAULT_FROZEN_ED_BACKBONE_CKPT, FrozenFused24Backbone

from stage3.models.final_chem_correction import FinalChemCorrectionConfig, FinalChemCorrector

from stage3.models.midstep_relocation import integrate_ctmc_with_midstep_relocation



from stage3.data_processing.utils import build_edge_idxs, get_upper_edge_mask, get_batch_idxs

from stage3.data_processing.priors import uniform_simplex_prior, biased_simplex_prior, batched_rigid_alignment, rigid_alignment

from stage3.data_processing.priors import inference_prior_register, edge_prior

from stage3.analysis.molecule_builder import SampledMolecule

from stage3.data_processing.priors import (

    build_grid_coords,

    log1p_ed_gaussian_stats,

    sample_batched_ed_gmm_points,

    sample_batched_gaussian_points,

)

from rdkit import Chem



DEFAULT_CHARGE_VALUES = (-2, -1, 0, 1, 2, 3)

ED_SHAPE_PRIOR_TYPES = {'ed-log1p-gaussian', 'ed-gmm'}

PTABLE = Chem.GetPeriodicTable()





def normalize_charge_values(charge_values):

    if charge_values is None:

        return DEFAULT_CHARGE_VALUES

    out = tuple(int(value) for value in charge_values)

    if len(out) == 0:

        raise ValueError("charge_values must not be empty.")

    if len(set(out)) != len(out):

        raise ValueError(f"charge_values contains duplicates: {out}")

    return out





class Stage3(pl.LightningModule):



    canonical_feat_order = ['x', 'a', 'c', 'e']

    node_feats = ['x', 'a', 'c']

    edge_feats = ['e']



    @staticmethod

    def unpack_batch(batch):

        if isinstance(batch, dgl.DGLGraph):

            return batch, None



        if isinstance(batch, dict):

            if 'graph' not in batch:

                raise KeyError("Expected key 'graph' in batch dictionary.")

            extras = {key: value for key, value in batch.items() if key != 'graph'}

            return batch['graph'], extras



        if isinstance(batch, (tuple, list)) and len(batch) > 0 and isinstance(batch[0], dgl.DGLGraph):

            extras = batch[1:] if len(batch) > 1 else None

            return batch[0], extras



        raise TypeError(f"Unsupported batch type: {type(batch)!r}")



    def __init__(self,

                 atom_type_map: List[str],               

                 processed_data_dir: str | Path,

                 n_atom_charges: int = 6,

                 charge_values: List[int] | None = None,

                 time_scaled_loss: bool = True,

                 exclude_charges: bool = False,

                 weight_ae: bool = False, 

                 target_blur: float = 0.0, 

                 parameterization: str = 'endpoint', 

                 total_loss_weights: Dict[str, float] = {}, 

                 lr_scheduler_config: dict = {},

                 interpolant_scheduler_config: dict = {},

                 vector_field_config: dict = {},

                 prior_config: dict = {},

                 default_n_timesteps: int = 250,

                 ema_weight: float = 0.999, 

                 fake_atom_p: float = 0.0,

                 fake_atom_std: float = 1.0,

                 fake_atom_boundary_frac: float = 0.3,

                 fake_atom_boundary_dist: float = 1.4,

                 fake_atom_boundary_noise: float = 0.2,

                 fake_atom_support_threshold: float = 0.8,

                 distort_p: float = 0.0,

                 distort_t: float = 0.5,

                 explicit_aromaticity: bool = False,

                 use_global_ed: bool = False,

                 global_ed_dim: int = 64,

                 ed_volume_dim: int = 32,

                 frozen_ed_backbone_ckpt: str = str(DEFAULT_FROZEN_ED_BACKBONE_CKPT),

                 support_08_loss_weight: float = 0.0,

                 support_08_threshold: float = 0.8,

                 protein_clash_loss_weight: float = 0.0,

                 protein_clash_margin: float = 0.0,

                 protein_clash_hard_weight: float = 2.0,

                 ):

        super().__init__()



        self.lr_scheduler_config = lr_scheduler_config

        self.atom_type_map = atom_type_map

        self.n_atom_types = len(atom_type_map)

        if charge_values is None:

            self.charge_values = normalize_charge_values(None)

            if int(n_atom_charges) != len(self.charge_values):

                raise ValueError(

                    f"Legacy configuration expects n_atom_charges={len(self.charge_values)}, got {n_atom_charges}. "

                    "Pass charge_values explicitly for non-legacy charge vocabularies."

                )

        else:

            self.charge_values = normalize_charge_values(charge_values)

            n_atom_charges = len(self.charge_values)

        self.n_atom_charges = n_atom_charges

        self.n_bond_types = 5 if explicit_aromaticity else 4

        self.total_loss_weights = total_loss_weights

        self.time_scaled_loss = time_scaled_loss

        self.prior_config = prior_config

        self.exclude_charges = exclude_charges

        self.processed_data_dir = Path(processed_data_dir)

        self.parameterization = parameterization

        self.weight_ae = weight_ae

        self.target_blur = target_blur

        self.default_n_timesteps = default_n_timesteps

        self.distort_p = distort_p

        self.distort_t = distort_t

        self.explicit_aromaticity = explicit_aromaticity

        self.use_global_ed = bool(use_global_ed)

        self.global_ed_dim = int(global_ed_dim) if self.use_global_ed else 0

        self.ed_volume_dim = int(ed_volume_dim)

        self.use_local_ed_stats = bool(vector_field_config.get('use_local_ed_stats', False))

        self.use_protein_clearance_steering = bool(vector_field_config.get('use_protein_clearance_steering', False))

        self.use_ed_shape_prior = str(self.prior_config['x']['type']) in ED_SHAPE_PRIOR_TYPES

        self.support_08_loss_weight = float(support_08_loss_weight)

        self.support_08_threshold = float(support_08_threshold)

        self.use_support_08 = self.support_08_loss_weight > 0.0

        self.protein_clash_loss_weight = float(protein_clash_loss_weight)

        self.protein_clash_margin = float(protein_clash_margin)

        self.protein_clash_hard_weight = float(protein_clash_hard_weight)

        self.use_protein_clash_loss = self.protein_clash_loss_weight > 0.0



        

        self.fake_atom_p = fake_atom_p

        self.fake_atom_std = fake_atom_std

        self.fake_atom_boundary_frac = float(fake_atom_boundary_frac)

        self.fake_atom_boundary_dist = float(fake_atom_boundary_dist)

        self.fake_atom_boundary_noise = float(fake_atom_boundary_noise)

        self.fake_atom_support_threshold = float(fake_atom_support_threshold)

        self.fake_atoms = fake_atom_p > 0

        if self.fake_atoms:

            self.n_atom_types += 1

        atom_vdw_radii = [float(PTABLE.GetRvdw(PTABLE.GetAtomicNumber(symbol))) for symbol in self.atom_type_map]

        if self.fake_atoms:

            atom_vdw_radii.append(0.0)

        self.register_buffer(

            'atom_type_vdw_radii',

            torch.tensor(atom_vdw_radii, dtype=torch.float32),

            persistent=False,

        )



        if self.weight_ae and parameterization == 'vector-field':

            raise NotImplementedError('weighting the atom and edge losses is not yet implemented for the vector-field parameterization')

        

        if self.target_blur != 0.0 and parameterization == 'vector-field':

            raise NotImplementedError('blurring the target distribution is not yet implemented for the vector-field parameterization')

        

        if self.target_blur < 0.0:

            raise ValueError('target_blur must be non-negative')

        

        

        processed_data_dir = self.processed_data_dir

        if not processed_data_dir.exists():

            repo_root = Path(__file__).parent.parent.parent

            processed_data_dir = repo_root / processed_data_dir

            self.processed_data_dir = processed_data_dir



        

        self.configure_prior()



        if self.use_global_ed or self.use_support_08 or self.use_ed_shape_prior or self.use_local_ed_stats or self.use_protein_clearance_steering:

            grid_meta_path = processed_data_dir / 'grid_meta.json'

            if not grid_meta_path.is_file():

                raise FileNotFoundError(f"ED-aware model requires grid_meta.json at {grid_meta_path}")

            import json

            grid_meta = json.loads(grid_meta_path.read_text(encoding='utf-8'))

            self.register_buffer(

                'ed_grid_origin_xyz',

                torch.tensor(grid_meta['grid_origin_local_xyz'], dtype=torch.float32),

                persistent=False,

            )

            self.register_buffer(

                'ed_grid_spacing_xyz',

                torch.tensor(grid_meta['grid_spacing_xyz'], dtype=torch.float32),

                persistent=False,

            )

            self.register_buffer(

                'ed_grid_shape_xyz',

                torch.tensor(grid_meta['grid_shape'], dtype=torch.float32),

                persistent=False,

            )

            self.register_buffer(

                'ed_grid_coords_xyz',

                build_grid_coords(

                    grid_meta['grid_shape'],

                    grid_meta['grid_origin_local_xyz'],

                    grid_meta['grid_spacing_xyz'],

                    dtype=torch.float32,

                ),

                persistent=False,

            )



        if self.use_global_ed:

            self.frozen_ed_backbone = FrozenFused24Backbone(frozen_ed_backbone_ckpt)

            self.ed_fused24_proj = nn.Sequential(

                nn.Conv3d(64, self.ed_volume_dim, kernel_size=1),

                nn.SiLU(),

            )

            self.ed_global_proj = nn.Sequential(

                nn.Linear(self.ed_volume_dim, self.global_ed_dim),

                nn.SiLU(),

                nn.Linear(self.global_ed_dim, self.global_ed_dim),

                nn.LayerNorm(self.global_ed_dim),

            )



        if self.exclude_charges:

            self.node_feats.remove('c')

            self.canonical_feat_order.remove('c')

            self.total_loss_weights.pop('c')



        

        self.n_cat_dict = {

            'a': self.n_atom_types,

            'c': self.n_atom_charges,

            'e': self.n_bond_types,

        }



        for feat in self.canonical_feat_order:

            if feat not in total_loss_weights:

                self.total_loss_weights[feat] = 1.0



                

                print(f'WARNING: no loss weight specified for feature {feat}, using default of 1.0')



        self.exp_dist = Exponential(1.0)

        

        

        self.interpolant_scheduler = InterpolantScheduler(canonical_feat_order=self.canonical_feat_order, 

                                                          **interpolant_scheduler_config)

        

        

        if self.parameterization not in ['endpoint', 'vector-field', 'dirichlet', 'ctmc']:

            raise ValueError(f'parameterization must be one of "endpoint", "vector-field", or "dirichlet", "ctmc", got {self.parameterization}')



        if self.parameterization == 'endpoint':

            vector_field_class = EndpointVectorField

        elif self.parameterization == 'vector-field':

            vector_field_class = VectorField

        elif self.parameterization == 'dirichlet':

            vector_field_class = DirichletVectorField

        elif self.parameterization == 'ctmc':

            vector_field_class = CTMCVectorField



        vector_field_config = dict(vector_field_config)

        vector_field_config.setdefault('ed_global_dim', self.global_ed_dim)

        vector_field_config.setdefault('ed_grid_origin_xyz', self.ed_grid_origin_xyz.tolist() if hasattr(self, 'ed_grid_origin_xyz') else None)

        vector_field_config.setdefault('ed_grid_spacing_xyz', self.ed_grid_spacing_xyz.tolist() if hasattr(self, 'ed_grid_spacing_xyz') else None)

        vector_field_config.setdefault('ed_grid_shape_xyz', self.ed_grid_shape_xyz.tolist() if hasattr(self, 'ed_grid_shape_xyz') else None)



        self.vector_field = vector_field_class(n_atom_types=self.n_atom_types,

                                           canonical_feat_order=self.canonical_feat_order,

                                           interpolant_scheduler=self.interpolant_scheduler, 

                                           n_charges=self.n_atom_charges, 

                                           n_bond_types=self.n_bond_types,

                                           exclude_charges=self.exclude_charges,

                                           fake_atoms=self.fake_atoms,

                                           **vector_field_config)



        

        if self.exclude_charges:

            self.loss_fn_dict.pop('c')



        

        

        self.last_epoch_exact = 0



        self.save_hyperparameters()



    def configure_prior(self):

        

        

        

        



        

        

        



        

        



        

        

        

        

        



        for modality in ['a', 'c', 'e']:

            prior_type = self.prior_config[modality]['type']

            if prior_type != 'ctmc':

                raise NotImplementedError('Only ctmc masked priors are supported for categorical features. All other options depracated.')

                

    def configure_loss_fns(self, device):    

        

        if self.time_scaled_loss:

            reduction = 'none'

        else:

            reduction = 'mean'



        if self.parameterization in  ['endpoint', 'dirichlet', 'ctmc']:

            categorical_loss_fn = nn.CrossEntropyLoss

        elif self.parameterization == 'vector-field':

            categorical_loss_fn = nn.MSELoss





        if self.weight_ae:

            a_kwargs = {'weight': (1 - self.p_a).to(device)}

            e_kwargs = {'weight': (1 - self.p_e).to(device)}

        else:

            a_kwargs = {}

            e_kwargs = {}



        if self.parameterization == 'ctmc':

            cat_kwargs = {'ignore_index': -100}

        else:

            cat_kwargs = {}



        self.loss_fn_dict = {

            'x': nn.MSELoss(reduction=reduction),

            'a': categorical_loss_fn(reduction=reduction, **a_kwargs, **cat_kwargs),

            'c': categorical_loss_fn(reduction=reduction, **cat_kwargs),

            'e': categorical_loss_fn(reduction=reduction, **e_kwargs, **cat_kwargs),

        }



    def training_step(self, batch, batch_idx: int):

        g, _ = self.unpack_batch(batch)



        

        if not hasattr(self, 'batches_per_epoch'):

            self.batches_per_epoch = len(self.trainer.train_dataloader)



        

        epoch_exact = self.current_epoch + batch_idx/self.batches_per_epoch

        self.last_epoch_exact = epoch_exact



        

        self.lr_scheduler.step_lr(epoch_exact)



        

        losses = self(batch)



        

        train_log_dict = {}

        train_log_dict['epoch_exact'] = epoch_exact



        for key in losses:

            train_log_dict[f'{key}_train_loss'] = losses[key]



        total_loss = self.combine_losses(losses, device=g.device)



        self.log_dict(train_log_dict, sync_dist=True)

        self.log('train_total_loss', total_loss, prog_bar=True, on_step=True, sync_dist=True)



        return total_loss

    

    def validation_step(self, batch, batch_idx: int):

        g, _ = self.unpack_batch(batch)



        

        losses = self(batch)



        

        val_log_dict = {

            'epoch_exact': self.last_epoch_exact

        }



        for key in losses:

            val_log_dict[f'{key}_val_loss'] = losses[key]



        self.log_dict(val_log_dict, batch_size=g.batch_size, sync_dist=True)



        

        total_loss = self.combine_losses(losses, device=g.device)



        self.log('val_total_loss', total_loss, prog_bar=True, batch_size=g.batch_size, on_step=False, on_epoch=True, sync_dist=True)



        return total_loss



    def forward(self, batch):

        g, extras = self.unpack_batch(batch)

        

        batch_size = g.batch_size

        device = g.device



        

        

        

        

        if not hasattr(self, 'loss_fn_dict'):

            self.configure_loss_fns(device=g.device)



        

        node_batch_idx, edge_batch_idx = get_batch_idxs(g)



        

        upper_edge_mask = get_upper_edge_mask(g)



        

        

        

        

        



        

        

        

        

        



        

        t = torch.rand(batch_size, device=device).float()



        

        g = self.vector_field.sample_conditional_path(g, t, node_batch_idx, edge_batch_idx, upper_edge_mask)



        if self.distort_p > 0.0:

            t_mask = (t > self.distort_t)[node_batch_idx]

            distort_mask = torch.rand(g.num_nodes(), 1, device=device) < self.distort_p

            distort_mask = distort_mask & t_mask.unsqueeze(-1)

            g.ndata['x_t'] = g.ndata['x_t'] + torch.randn_like(g.ndata['x_t'])*distort_mask*0.5



        ed_grid = self.extract_ed_grid(extras, device=device)

        protein_clearance_grid = self.extract_protein_clearance_grid(extras, device=device)

        if (self.use_global_ed or self.use_support_08 or self.use_local_ed_stats) and ed_grid is None:

            raise ValueError('ED-aware Stage3 requires batched ed_grid input.')

        if self.use_protein_clearance_steering and protein_clearance_grid is None:

            raise ValueError('Protein-clearance steering requires batched protein_clearance_grid input.')



        if ed_grid is not None and self.use_global_ed:

            g.ndata['ed_global'] = self.build_global_ed_condition(ed_grid, node_batch_idx)



        

        vf_output = self.vector_field(

            g,

            t,

            node_batch_idx=node_batch_idx,

            upper_edge_mask=upper_edge_mask,

            ed_grid=ed_grid,

            protein_clearance_grid=protein_clearance_grid,

        )



        

        targets = {}

        alpha_t_prime = self.interpolant_scheduler.alpha_t_prime(t)

        for feat_idx, feat in enumerate(self.canonical_feat_order):

            if feat == 'e':

                data_src = g.edata

            else:

                data_src = g.ndata



            

            if self.parameterization in ['endpoint', 'dirichlet', 'ctmc']:

                target = data_src[f'{feat}_1_true']

                if feat == "e":

                    target = target[upper_edge_mask]

                if feat in ['a', 'c', 'e']:

                    if self.target_blur == 0.0:

                        target = target.argmax(dim=-1)

                    else:

                        target = target + torch.randn_like(target)*self.target_blur

                        target = fn.softmax(target, dim=-1)

            

            elif self.parameterization == 'vector-field':

                alpha_t_prime_i = alpha_t_prime[:, feat_idx]

                x_1 = data_src[f'{feat}_1_true']

                x_0 = data_src[f'{feat}_0']



                if feat == 'e':

                    alpha_t_prime_i = alpha_t_prime_i[edge_batch_idx][upper_edge_mask].unsqueeze(-1)

                    x_1 = x_1[upper_edge_mask]

                    x_0 = x_0[upper_edge_mask]

                else:

                    alpha_t_prime_i = alpha_t_prime_i[node_batch_idx].unsqueeze(-1)



                target = alpha_t_prime_i*(x_1 - x_0)



            

            if self.parameterization == 'ctmc' and feat in ['a', 'c', 'e']:

                if feat == 'e':

                    xt_idxs = data_src[f'{feat}_t'][upper_edge_mask].argmax(-1)

                else:

                    xt_idxs = data_src[f'{feat}_t'].argmax(-1)

                

                target[ xt_idxs != self.n_cat_dict[feat] ] = -100 



            targets[feat] = target



        

        if self.time_scaled_loss:

            time_weights = self.interpolant_scheduler.loss_weights(t)

            

        

        losses = {}

        for feat_idx, feat in enumerate(self.canonical_feat_order):



            # Compute unreduced losses before applying time-dependent weights.
            # Coordinate losses are typically [N, 3], while categorical losses
            # are [N]. Keep weighting elementwise to avoid accidental [N, N]
            # broadcasting for discrete features.
            target = targets[feat]
            raw_loss = self.loss_fn_dict[feat](vf_output[feat], target)

            if self.time_scaled_loss:
                weight = time_weights[:, feat_idx]
                if feat == 'e':
                    weight = weight[edge_batch_idx][upper_edge_mask]
                else:
                    weight = weight[node_batch_idx]

                if raw_loss.ndim == weight.ndim + 1:
                    weight = weight.unsqueeze(-1)
                elif raw_loss.ndim != weight.ndim:
                    raise RuntimeError(
                        f"Unexpected loss/weight shapes for {feat}: "
                        f"loss={tuple(raw_loss.shape)}, weight={tuple(weight.shape)}"
                    )

                losses[feat] = (raw_loss * weight).mean()
            else:
                losses[feat] = raw_loss



        if self.use_support_08 and ed_grid is not None:

            losses['support_08'] = self.compute_support_08_loss(

                ed_grid=ed_grid,

                pred_positions=vf_output['x'],

                node_batch_idx=node_batch_idx,

                timestep=t,

                real_node_mask=self.build_real_node_mask(g),

            )

        if self.use_protein_clash_loss and protein_clearance_grid is not None:

            losses['protein_clash'] = self.compute_protein_clash_loss(

                protein_clearance_grid=protein_clearance_grid,

                pred_positions=vf_output['x'],

                node_batch_idx=node_batch_idx,

                timestep=t,

                atom_types=g.ndata['a_1_true'],

                real_node_mask=self.build_real_node_mask(g),

            )



        return losses



    def combine_losses(self, losses: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:

        total_loss = torch.zeros(1, device=device, requires_grad=False)

        for feat in self.canonical_feat_order:

            total_loss = total_loss + self.total_loss_weights[feat] * losses[feat]

        if 'support_08' in losses:

            total_loss = total_loss + self.support_08_loss_weight * losses['support_08']

        if 'protein_clash' in losses:

            total_loss = total_loss + self.protein_clash_loss_weight * losses['protein_clash']

        return total_loss



    @staticmethod

    def extract_ed_grid(extras, device: torch.device) -> torch.Tensor | None:

        if not isinstance(extras, dict):

            return None

        ed_grid = extras.get('ed_grid')

        if ed_grid is None:

            return None

        if ed_grid.ndim != 5:

            raise ValueError(f"Expected batched ED grid with shape [B, 1, D, H, W], got {tuple(ed_grid.shape)}")

        return ed_grid.to(device=device, dtype=torch.float32, non_blocking=True)



    @staticmethod

    def extract_protein_clearance_grid(extras, device: torch.device) -> torch.Tensor | None:

        if not isinstance(extras, dict):

            return None

        protein_clearance_grid = extras.get('protein_clearance_grid')

        if protein_clearance_grid is None:

            return None

        if protein_clearance_grid.ndim != 5:

            raise ValueError(

                "Expected batched protein clearance grid with shape [B, 1, D, H, W], "

                f"got {tuple(protein_clearance_grid.shape)}"

            )

        return protein_clearance_grid.to(device=device, dtype=torch.float32, non_blocking=True)



    def build_global_ed_condition(self, ed_grid: torch.Tensor, node_batch_idx: torch.Tensor) -> torch.Tensor:

        ed_input = torch.log1p(ed_grid.clamp_min(0.0))

        feat_volume = self.ed_fused24_proj(self.frozen_ed_backbone(ed_input))

        pooled = feat_volume.mean(dim=(-3, -2, -1))

        ed_global = self.ed_global_proj(pooled)

        return ed_global.index_select(0, node_batch_idx.to(torch.long))



    def sample_ed_volume_for_positions(

        self,

        feat_volume: torch.Tensor,

        positions: torch.Tensor,

        node_batch_idx: torch.Tensor,

    ) -> torch.Tensor:

        if positions.numel() == 0:

            return positions.new_zeros((0, int(feat_volume.size(1))))



        batch_size = int(feat_volume.size(0))

        spatial_shape = torch.tensor(

            [int(feat_volume.size(-1)), int(feat_volume.size(-2)), int(feat_volume.size(-3))],

            device=positions.device,

            dtype=positions.dtype,

        )

        base = (positions - self.ed_grid_origin_xyz.view(1, 3)) / self.ed_grid_spacing_xyz.view(1, 3).clamp_min(1e-6)

        coords = base[:, [2, 1, 0]]

        denom = (spatial_shape - 1.0).clamp_min(1.0)

        coords = (coords / denom.view(1, 3)) * 2.0 - 1.0



        order = torch.argsort(node_batch_idx)

        sorted_batch = node_batch_idx.index_select(0, order).to(torch.long)

        counts = torch.bincount(sorted_batch, minlength=batch_size)

        max_n = int(counts.max().item()) if counts.numel() else 0

        if max_n <= 0:

            return positions.new_zeros((positions.size(0), int(feat_volume.size(1))))



        starts = torch.cumsum(counts, dim=0) - counts

        local_rank = torch.arange(sorted_batch.numel(), device=positions.device) - torch.repeat_interleave(starts, counts)



        coords_pad = positions.new_zeros((batch_size, max_n, 3))

        coords_pad[sorted_batch, local_rank] = coords.index_select(0, order)

        sample_grid = coords_pad.unsqueeze(2).unsqueeze(2).to(torch.float32)

        sampled = fn.grid_sample(

            feat_volume.to(torch.float32),

            sample_grid,

            mode='bilinear',

            padding_mode='zeros',

            align_corners=True,

        )

        sampled = sampled.squeeze(-1).squeeze(-1).permute(0, 2, 1).contiguous()

        sampled_sorted = sampled[sorted_batch, local_rank]

        sampled_out = positions.new_zeros((positions.size(0), int(feat_volume.size(1))))

        sampled_out[order] = sampled_sorted.to(dtype=positions.dtype)

        return sampled_out



    def build_real_node_mask(self, g: dgl.DGLGraph) -> torch.Tensor:

        if not self.fake_atoms:

            return torch.ones((g.num_nodes(),), device=g.device, dtype=torch.bool)

        fake_type_idx = self.n_atom_types - 1

        real_mask = g.ndata['a_1_true'].argmax(dim=-1) != fake_type_idx

        return real_mask.to(torch.bool)



    def compute_support_08_loss(

        self,

        ed_grid: torch.Tensor,

        pred_positions: torch.Tensor,

        node_batch_idx: torch.Tensor,

        timestep: torch.Tensor,

        real_node_mask: torch.Tensor,

    ) -> torch.Tensor:

        sampled_ed = self.sample_ed_volume_for_positions(ed_grid, pred_positions, node_batch_idx).squeeze(-1)

        violation = (self.support_08_threshold - sampled_ed).clamp_min(0.0)

        time_weight = timestep.index_select(0, node_batch_idx.to(torch.long)).to(dtype=violation.dtype)

        active_mask = real_node_mask.to(dtype=violation.dtype)

        weighted = violation * time_weight * active_mask

        normalizer = (time_weight * active_mask).sum().clamp_min(1.0)

        return weighted.sum() / normalizer



    def sample_grid_volume_trilinear(

        self,

        grid: torch.Tensor,

        positions: torch.Tensor,

        node_batch_idx: torch.Tensor,

    ) -> torch.Tensor:

        if positions.numel() == 0:

            return positions.new_zeros((0,))



        batch_size = int(grid.size(0))

        spatial_shape = torch.tensor(

            [int(grid.size(-1)), int(grid.size(-2)), int(grid.size(-3))],

            device=positions.device,

            dtype=positions.dtype,

        )

        base = (positions - self.ed_grid_origin_xyz.view(1, 3)) / self.ed_grid_spacing_xyz.view(1, 3).clamp_min(1e-6)

        coords = base[:, [2, 1, 0]]

        denom = (spatial_shape - 1.0).clamp_min(1.0)

        coords = (coords / denom.view(1, 3)) * 2.0 - 1.0



        order = torch.argsort(node_batch_idx)

        sorted_batch = node_batch_idx.index_select(0, order).to(torch.long)

        counts = torch.bincount(sorted_batch, minlength=batch_size)

        max_n = int(counts.max().item()) if counts.numel() else 0

        if max_n <= 0:

            return positions.new_zeros((positions.size(0),))



        starts = torch.cumsum(counts, dim=0) - counts

        local_rank = torch.arange(sorted_batch.numel(), device=positions.device) - torch.repeat_interleave(starts, counts)



        coords_pad = positions.new_zeros((batch_size, max_n, 3))

        coords_pad[sorted_batch, local_rank] = coords.index_select(0, order)

        sample_grid = coords_pad.unsqueeze(2).unsqueeze(2).to(torch.float32)

        sampled = fn.grid_sample(

            grid.to(torch.float32),

            sample_grid,

            mode='bilinear',

            padding_mode='border',

            align_corners=True,

        )

        sampled = sampled.squeeze(1).squeeze(-1).squeeze(-1)

        sampled_sorted = sampled[sorted_batch, local_rank]

        sampled_out = positions.new_zeros((positions.size(0),))

        sampled_out[order] = sampled_sorted.to(dtype=positions.dtype)

        return sampled_out



    def compute_protein_clash_loss(

        self,

        protein_clearance_grid: torch.Tensor,

        pred_positions: torch.Tensor,

        node_batch_idx: torch.Tensor,

        timestep: torch.Tensor,

        atom_types: torch.Tensor,

        real_node_mask: torch.Tensor,

    ) -> torch.Tensor:

        clearance = self.sample_grid_volume_trilinear(protein_clearance_grid, pred_positions, node_batch_idx)

        atom_type_idxs = atom_types.argmax(dim=-1).to(torch.long)

        vdw_radii = self.atom_type_vdw_radii.index_select(0, atom_type_idxs).to(dtype=clearance.dtype)

        overlap = (vdw_radii + self.protein_clash_margin - clearance).clamp_min(0.0)

        violation = overlap.square()



        active = (overlap > 0.0).to(dtype=violation.dtype)

        time_weight = timestep.index_select(0, node_batch_idx.to(torch.long)).to(dtype=violation.dtype)

        real_mask = real_node_mask.to(dtype=violation.dtype)

        weighted = violation * time_weight * real_mask

        normalizer = (time_weight * real_mask * active).sum().clamp_min(1.0)

        return weighted.sum() / normalizer



    def sample_prior(

        self,

        g,

        node_batch_idx: torch.Tensor,

        upper_edge_mask: torch.Tensor,

        ed_grid: torch.Tensor | None = None,

        protein_clearance_grid: torch.Tensor | None = None,

        ed_gmm_seed_offsets: torch.Tensor | None = None,

    ):

        

        

        

        

        num_nodes = g.num_nodes()

        device = g.device



        

        

        for feat in self.node_feats:

            prior_type = self.prior_config[feat]['type']

            if feat == 'x' and prior_type in ED_SHAPE_PRIOR_TYPES:

                if ed_grid is None:

                    raise ValueError(f"{prior_type} prior requires batched ed_grid during sampling.")

                if prior_type == 'ed-log1p-gaussian':

                    mu, cov = log1p_ed_gaussian_stats(

                        ed_grid[:, 0].to(device=device, dtype=torch.float32),

                        self.ed_grid_coords_xyz.to(device=device, dtype=torch.float32),

                        **self.prior_config[feat]['kwargs'],

                    )

                    g.ndata[f'{feat}_0'] = sample_batched_gaussian_points(

                        mu.to(dtype=torch.float32),

                        cov.to(dtype=torch.float32),

                        node_batch_idx,

                    ).to(device=device, dtype=g.ndata['x_1_true'].dtype if 'x_1_true' in g.ndata else torch.float32)

                else:

                    g.ndata[f'{feat}_0'] = sample_batched_ed_gmm_points(

                        ed_grid[:, 0].to(device=device, dtype=torch.float32),

                        self.ed_grid_coords_xyz.to(device=device, dtype=torch.float32),

                        node_batch_idx,

                        protein_clearance_grid=(

                            protein_clearance_grid[:, 0].to(device=device, dtype=torch.float32)

                            if protein_clearance_grid is not None else None

                        ),

                        seed_offsets=ed_gmm_seed_offsets.to(device=device) if ed_gmm_seed_offsets is not None else None,

                        **self.prior_config[feat]['kwargs'],

                    ).to(device=device, dtype=g.ndata['x_1_true'].dtype if 'x_1_true' in g.ndata else torch.float32)

                continue

            else:

                prior_fn = inference_prior_register[prior_type]

                

                

                if feat == 'x':

                    args = [g, node_batch_idx,]

                else:

                    args = [num_nodes, self.n_cat_dict[feat],]



                if feat == 'c' and self.prior_config[feat]['type'] == 'c-given-a':

                    args.append(g.ndata['a_0'])



                kwargs = self.prior_config[feat]['kwargs']

                g.ndata[f'{feat}_0'] = prior_fn(*args, **kwargs).to(device)



        

        g.edata['e_0'] = edge_prior(upper_edge_mask, 

                                    self.prior_config['e'], 

                                    explicit_aromaticity=self.explicit_aromaticity).to(device)

            

        return g

    



    def configure_optimizers(self):

        try:

            weight_decay = self.lr_scheduler_config['weight_decay']

        except KeyError:

            weight_decay = 0



        optimizer = optim.Adam(self.parameters(), lr=self.lr_scheduler_config['base_lr'], weight_decay=weight_decay)

        self.lr_scheduler = LRScheduler(model=self, optimizer=optimizer, **self.lr_scheduler_config)

        return optimizer



    @torch.no_grad()

    def sample(self, n_atoms: torch.Tensor, n_timesteps: int = None, device="cuda:0",

        stochasticity=None, high_confidence_threshold=None, xt_traj=False, ep_traj=False,

        align_traj: bool = True,

        prior=None,

        ed_grid: torch.Tensor | None = None,

        protein_clearance_grid: torch.Tensor | None = None,

        ed_gmm_seed_offsets: torch.Tensor | None = None,

        **kwargs):

        

        if n_timesteps is None:

            n_timesteps = self.default_n_timesteps



        if xt_traj or ep_traj:

            visualize = True

        else:

            visualize = False



        batch_size = n_atoms.shape[0]



        

        edge_idxs_dict = {}

        for n_atoms_i in torch.unique(n_atoms):

            edge_idxs_dict[int(n_atoms_i)] = build_edge_idxs(n_atoms_i)



        

        g = []

        for n_atoms_i in n_atoms:

            edge_idxs = edge_idxs_dict[int(n_atoms_i)]

            g_i = dgl.graph((edge_idxs[0], edge_idxs[1]), num_nodes=n_atoms_i, device=device)

            g.append(g_i)

            



        

        g = dgl.batch(g)



        

        upper_edge_mask = get_upper_edge_mask(g)



        

        node_batch_idx, edge_batch_idx = get_batch_idxs(g)



        if ed_grid is not None:

            if not (self.use_global_ed or self.use_ed_shape_prior or self.use_local_ed_stats):

                raise ValueError("Received ed_grid for sampling, but neither use_global_ed nor an ED-aware x prior is enabled.")

            if int(ed_grid.shape[0]) != int(batch_size):

                raise ValueError(

                    f"ed_grid batch size mismatch: got {int(ed_grid.shape[0])}, expected {int(batch_size)}"

                )

            if self.use_global_ed:

                g.ndata['ed_global'] = self.build_global_ed_condition(ed_grid.to(device), node_batch_idx)

        elif self.use_ed_shape_prior or self.use_local_ed_stats:

            raise ValueError("Sampling with an ED-aware x prior requires ed_grid.")

        if protein_clearance_grid is not None:

            if int(protein_clearance_grid.shape[0]) != int(batch_size):

                raise ValueError(

                    f"protein_clearance_grid batch size mismatch: got {int(protein_clearance_grid.shape[0])}, expected {int(batch_size)}"

                )

        elif self.use_protein_clearance_steering:

            raise ValueError("Sampling with protein-clearance steering requires protein_clearance_grid.")



        

        if prior is None:

            g = self.sample_prior(

                g,

                node_batch_idx,

                upper_edge_mask,

                ed_grid=ed_grid.to(device) if ed_grid is not None else None,

                protein_clearance_grid=(

                    protein_clearance_grid.to(device) if protein_clearance_grid is not None else None

                ),

                ed_gmm_seed_offsets=ed_gmm_seed_offsets,

            )

        else:

            g.ndata['x_0'] = prior['x_0'].to(g.device)

            g.ndata['a_0'] = prior['a_0'].to(g.device)

            g.ndata['c_0'] = prior['c_0'].to(g.device)

            g.edata['e_0'] = prior['e_0'].to(g.device)



            if prior['fake_atoms'] and not self.fake_atom_p > 0:

                

                g.ndata['a_0'] = g.ndata['a_0'][:, 1:] 

            elif not prior['fake_atoms'] and self.fake_atom_p > 0:

                

                g.ndata['a_0'] = torch.cat([torch.zeros(g.ndata['a_0'].shape[0], 1, device=g.device), g.ndata['a_0']], dim=-1)



        midstep_relocate_config = kwargs.pop('midstep_relocate_config', None)

        protein_positions_local_list = kwargs.pop('midstep_relocate_protein_positions_local', None)

        final_chem_correction_config = kwargs.pop('final_chem_correction_config', None)

        endpoint_correction = None

        if final_chem_correction_config is not None:

            cfg_dict = dict(final_chem_correction_config)

            cfg_dict.setdefault('enabled', True)

            final_cfg = FinalChemCorrectionConfig(**cfg_dict)

            if final_cfg.enabled:

                endpoint_correction = FinalChemCorrector(

                    atom_type_map=self.atom_type_map,

                    charge_values=self.charge_values,

                    n_atom_types=self.n_atom_types,

                    n_bond_types=self.n_bond_types,

                    fake_atoms=self.fake_atoms,

                    config=final_cfg,

                )

                endpoint_correction.reset_stats()

        relocation_infos = None

        if midstep_relocate_config is not None:

            if self.parameterization != 'ctmc':

                raise ValueError('midstep relocation currently only supports CTMC sampling.')

            if ed_grid is None:

                raise ValueError('midstep relocation requires batched ed_grid during sampling.')

            if protein_positions_local_list is None:

                raise ValueError('midstep relocation requires protein positions for each sampled molecule.')

            if len(protein_positions_local_list) != int(batch_size):

                raise ValueError(

                    f"midstep relocation protein batch mismatch: got {len(protein_positions_local_list)}, expected {int(batch_size)}"

                )

            g, traj_frames, relocation_infos = integrate_ctmc_with_midstep_relocation(

                model=self,

                g=g,

                node_batch_idx=node_batch_idx,

                edge_batch_idx=edge_batch_idx,

                upper_edge_mask=upper_edge_mask,

                n_timesteps=n_timesteps,

                ed_grid=ed_grid.to(device),

                protein_positions_local_list=protein_positions_local_list,

                visualize=visualize,

                stochasticity=stochasticity,

                high_confidence_threshold=high_confidence_threshold,

                relocate_schedule=dict(midstep_relocate_config.get('relocate_schedule', {})),

                ed_threshold=float(midstep_relocate_config.get('ed_threshold', 0.8)),

                candidate_threshold=float(midstep_relocate_config.get('candidate_threshold', 0.8)),

                min_separation=float(midstep_relocate_config.get('min_separation', 1.2)),

                protein_min_distance=float(midstep_relocate_config.get('protein_min_distance', 2.1)),

                stable_real_window=int(midstep_relocate_config.get('stable_real_window', 1)),

                stable_type_window=int(midstep_relocate_config.get('stable_type_window', 1)),

                neighbor_k=int(midstep_relocate_config.get('neighbor_k', 0)),

                neighbor_distance_tol=float(midstep_relocate_config.get('neighbor_distance_tol', 0.0)),

                max_displacement=float(midstep_relocate_config.get('max_displacement', 0.0)),

                gap_radius=float(midstep_relocate_config.get('gap_radius', 2.5)),

                gap_count_weight=float(midstep_relocate_config.get('gap_count_weight', 0.18)),

                gap_gaussian_sigma=float(midstep_relocate_config.get('gap_gaussian_sigma', 1.6)),

                gap_gaussian_weight=float(midstep_relocate_config.get('gap_gaussian_weight', 0.30)),

                hold_frames=int(midstep_relocate_config.get('hold_frames', 6)),

                hold_strength=float(midstep_relocate_config.get('hold_strength', 0.95)),

                relocate_cooldown=int(midstep_relocate_config.get('relocate_cooldown', 0)),

                edge_distance_cutoff=float(midstep_relocate_config.get('edge_distance_cutoff', 2.2)),

                relocate_mode=str(midstep_relocate_config.get('relocate_mode', 'xt')),

                x1_guidance_strength=float(midstep_relocate_config.get('x1_guidance_strength', 1.0)),

            )

        else:

            integrate_kwargs = {

                'upper_edge_mask': upper_edge_mask,

                'n_timesteps': n_timesteps,

                'visualize': visualize,

                'ed_grid': ed_grid.to(device) if ed_grid is not None else None,

                'protein_clearance_grid': protein_clearance_grid.to(device) if protein_clearance_grid is not None else None,

            }

            if endpoint_correction is not None:

                integrate_kwargs['endpoint_correction'] = endpoint_correction

            if self.parameterization == 'ctmc':

                integrate_kwargs['stochasticity'] = stochasticity

                integrate_kwargs['high_confidence_threshold'] = high_confidence_threshold



            itg_result = self.vector_field.integrate(g, node_batch_idx, **integrate_kwargs, **kwargs)



            if visualize:

                g, traj_frames = itg_result

            else:

                g = itg_result



        if endpoint_correction is not None:

            g = endpoint_correction(

                g,

                node_batch_idx,

                upper_edge_mask,

                step_index=int(n_timesteps),

                n_timesteps=int(n_timesteps),

                force=True,

                allow_severe_fake=True,

            )

            for feat in self.vector_field.canonical_feat_order:

                if feat == "e":

                    g.edata[f"{feat}_1"] = g.edata[f"{feat}_t"]

                else:

                    g.ndata[f"{feat}_1"] = g.ndata[f"{feat}_t"]



        self.last_final_chem_correction_stats = (

            endpoint_correction.get_stats() if endpoint_correction is not None else {}

        )



        g.edata['ue_mask'] = upper_edge_mask

        g = g.to('cpu')



        if self.parameterization == 'ctmc':

            ctmc_mol = True

        else:

            ctmc_mol = False





        molecules = []

        for mol_idx, g_i in enumerate(dgl.unbatch(g)):



            args = [g_i, self.atom_type_map]

            if visualize:

                args.append(traj_frames[mol_idx])



            molecules.append(SampledMolecule(*args, 

                ctmc_mol=ctmc_mol, 

                fake_atoms=self.fake_atoms,

                align_traj=align_traj,

                build_xt_traj=xt_traj,

                build_ep_traj=ep_traj,

                exclude_charges=self.exclude_charges,

                explicit_aromaticity=self.explicit_aromaticity,

                charge_values=self.charge_values,

            ))



        if relocation_infos is not None:

            for mol, relocation_info in zip(molecules, relocation_infos):

                mol.relocation_info = relocation_info



        return molecules
