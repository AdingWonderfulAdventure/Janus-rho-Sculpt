import functools

import json

import math

from pathlib import Path

from typing import Sequence



import dgl

import numpy as np

import torch

from torch.nn.functional import one_hot



from stage3.data_processing.priors import build_grid_coords, coupled_node_prior, edge_prior

from stage3.data_processing.rotations import (

    N_CUBE_ROTATIONS,

    apply_cube_rotation_to_grid,

    apply_cube_rotation_to_positions,

)



DEFAULT_CHARGE_VALUES = (-2, -1, 0, 1, 2, 3)

ED_SHAPE_PRIOR_TYPES = {'ed-log1p-gaussian', 'ed-gmm'}





def normalize_charge_values(charge_values: Sequence[int] | None) -> tuple[int, ...]:

    if charge_values is None:

        return DEFAULT_CHARGE_VALUES

    out = tuple(int(value) for value in charge_values)

    if len(out) == 0:

        raise ValueError("charge_values must not be empty.")

    if len(set(out)) != len(out):

        raise ValueError(f"charge_values contains duplicates: {out}")

    return out





def remap_charge_marginals(

    p_c: torch.Tensor,

    p_c_given_a: torch.Tensor,

    charge_values: tuple[int, ...],

) -> tuple[torch.Tensor, torch.Tensor]:

    if p_c.shape[0] == len(charge_values) and p_c_given_a.shape[1] == len(charge_values):

        return p_c, p_c_given_a



    if p_c.shape[0] != len(DEFAULT_CHARGE_VALUES) or p_c_given_a.shape[1] != len(DEFAULT_CHARGE_VALUES):

        raise ValueError(

            "Unsupported charge marginal shape: "

            f"p_c={tuple(p_c.shape)}, p_c_given_a={tuple(p_c_given_a.shape)}, "

            f"expected {len(charge_values)} or legacy {len(DEFAULT_CHARGE_VALUES)} charge classes."

        )



    legacy_charge_to_idx = {int(value): idx for idx, value in enumerate(DEFAULT_CHARGE_VALUES)}

    try:

        keep_idxs = [legacy_charge_to_idx[int(value)] for value in charge_values]

    except KeyError as exc:

        raise ValueError(f"charge value {exc.args[0]} not present in legacy marginal tensor.") from exc



    return p_c[keep_idxs], p_c_given_a[:, keep_idxs]



def collate(graphs):

    first_item = graphs[0]

    if isinstance(first_item, dgl.DGLGraph):

        return dgl.batch(graphs)



    if isinstance(first_item, dict):

        batch = {

            'graph': dgl.batch([item['graph'] for item in graphs]),

        }

        if 'ed_grid' in first_item:

            batch['ed_grid'] = torch.stack([item['ed_grid'] for item in graphs], dim=0)

        if 'protein_clearance_grid' in first_item:

            batch['protein_clearance_grid'] = torch.stack([item['protein_clearance_grid'] for item in graphs], dim=0)

        if 'rotation_idx' in first_item:

            batch['rotation_idx'] = torch.tensor([int(item['rotation_idx']) for item in graphs], dtype=torch.long)

        if 'ed_path' in first_item:

            batch['ed_path'] = [str(item['ed_path']) for item in graphs]

        return batch



    raise TypeError(f"Unsupported sample type for collation: {type(first_item)!r}")



class MoleculeDataset(torch.utils.data.Dataset):



    def __init__(self, split: str, dataset_config: dict, prior_config: dict):

        super(MoleculeDataset, self).__init__()



        

        self.prior_config = prior_config

        self.dataset_config = dataset_config

        self.fake_atom_p = dataset_config['fake_atom_p']

        self.fake_atom_std = dataset_config['fake_atom_std']

        self.fake_atom_boundary_frac = float(dataset_config.get('fake_atom_boundary_frac', 0.3))

        self.fake_atom_boundary_dist = float(dataset_config.get('fake_atom_boundary_dist', 1.4))

        self.fake_atom_boundary_noise = float(dataset_config.get('fake_atom_boundary_noise', 0.2))

        self.fake_atom_support_threshold = float(dataset_config.get('fake_atom_support_threshold', 0.8))

        self.use_fake_atoms = self.fake_atom_p > 0

        self.explicit_aromaticity = dataset_config['explicit_aromaticity']

        self.n_bond_types = 5 if self.explicit_aromaticity else 4

        self.use_ed_grid = bool(dataset_config.get('use_ed_grid', False))

        self.use_protein_clearance_grid = bool(dataset_config.get('use_protein_clearance_grid', False))

        self.use_ed_frame = bool(dataset_config.get('use_ed_frame', False))

        self.remove_com = bool(dataset_config.get('remove_com', not self.use_ed_frame))

        self.cube_rotation_augmentation = bool(dataset_config.get('cube_rotation_augmentation', False))

        self.apply_cube_rotation = self.cube_rotation_augmentation and split == 'train'

        self.split = str(split)

        self.x_prior_type = str(self.prior_config['x']['type'])

        self.charge_values = normalize_charge_values(dataset_config.get('charge_values'))

        self.charge_value_to_idx = {int(value): idx for idx, value in enumerate(self.charge_values)}



        

        processed_data_dir: Path = Path(dataset_config['processed_data_dir'])



        

        if not processed_data_dir.exists():

            processed_data_dir = Path(__file__).parent.parent.parent / processed_data_dir

            if processed_data_dir.exists():

                dataset_config['processed_data_dir'] = str(processed_data_dir)

            else:

                raise FileNotFoundError(f"processed data directory {dataset_config['processed_data_dir']} not found.")

            

        self.processed_data_dir = processed_data_dir



        

        if dataset_config['dataset_name'] != 'jrs_stage3':

            raise NotImplementedError('unsupported dataset_name')

        data_file = processed_data_dir / f'{split}_data_processed.pt'



        

        data_dict = torch.load(data_file)



        self.positions = data_dict['positions']

        self.atom_types = data_dict['atom_types']

        self.atom_charges = data_dict['atom_charges']

        self.bond_types = data_dict['bond_types']

        self.bond_idxs = data_dict['bond_idxs']

        self.node_idx_array = data_dict['node_idx_array']

        self.edge_idx_array = data_dict['edge_idx_array']

        self.ed_paths: list[str] | None = None

        self.ed_grid_coords: torch.Tensor | None = None

        self.ed_grid_origin_xyz: torch.Tensor | None = None

        self.ed_grid_spacing_xyz: torch.Tensor | None = None

        self.ed_grid_shape: tuple[int, int, int] | None = None



        if self.use_ed_grid or self.x_prior_type in ED_SHAPE_PRIOR_TYPES:

            ed_paths_file = processed_data_dir / f'{split}_data_ed_paths.txt'

            if not ed_paths_file.is_file():

                raise FileNotFoundError(f"ED paths file not found: {ed_paths_file}")



            self.ed_paths = [line.strip() for line in ed_paths_file.read_text(encoding='utf-8').splitlines() if line.strip()]

            if len(self.ed_paths) != int(self.node_idx_array.shape[0]):

                raise ValueError(

                    f"ED path count mismatch for split {split}: got {len(self.ed_paths)} paths, expected {int(self.node_idx_array.shape[0])}"

                )



            grid_meta_path = processed_data_dir / 'grid_meta.json'

            if grid_meta_path.is_file():

                grid_meta = json.loads(grid_meta_path.read_text(encoding='utf-8'))

                grid_shape = grid_meta.get('grid_shape')

                grid_spacing = grid_meta.get('grid_spacing_xyz')

                grid_origin = grid_meta.get('grid_origin_local_xyz')

                if grid_shape is None or grid_spacing is None or grid_origin is None:

                    raise ValueError(f"Incomplete grid metadata in {grid_meta_path}")

                self.ed_grid_coords = build_grid_coords(

                    grid_shape,

                    grid_origin,

                    grid_spacing,

                    dtype=torch.float32,

                )

                self.ed_grid_origin_xyz = torch.tensor(grid_origin, dtype=torch.float32)

                self.ed_grid_spacing_xyz = torch.tensor(grid_spacing, dtype=torch.float32)

                self.ed_grid_shape = tuple(int(v) for v in grid_shape)

                if self.apply_cube_rotation:

                    if grid_shape is None or len(set(int(v) for v in grid_shape)) != 1:

                        raise ValueError("Cube rotation augmentation requires a cubic ED grid.")

                    if grid_spacing is None or len({round(float(v), 6) for v in grid_spacing}) != 1:

                        raise ValueError("Cube rotation augmentation requires isotropic ED grid spacing.")

            elif self.x_prior_type in ED_SHAPE_PRIOR_TYPES:

                raise FileNotFoundError(f"{self.x_prior_type} prior requires grid_meta.json at {grid_meta_path}")



        if self.x_prior_type in ED_SHAPE_PRIOR_TYPES and not self.use_ed_grid:

            raise ValueError(f"{self.x_prior_type} prior requires dataset.use_ed_grid=true so each sample can access ED grids.")



    @functools.cached_property

    def n_atoms_per_graph(self):

        n_atoms = self.node_idx_array[:, 1] - self.node_idx_array[:, 0]

        if self.use_fake_atoms:

            n_atoms = n_atoms*(1+ self.fake_atom_p/2)

            n_atoms = n_atoms.round().long()

        return n_atoms

    

    @functools.cached_property

    def n_edges_per_graph(self):

        return self.n_atoms_per_graph.square()



    def __len__(self):

        return self.node_idx_array.shape[0]

    

    def __getitem__(self, idx):

        node_start_idx = self.node_idx_array[idx, 0]

        node_end_idx = self.node_idx_array[idx, 1]

        edge_start_idx = self.edge_idx_array[idx, 0]

        edge_end_idx = self.edge_idx_array[idx, 1]

        

        

        positions = self.positions[node_start_idx:node_end_idx]

        atom_types = self.atom_types[node_start_idx:node_end_idx].float()

        atom_charges = self.atom_charges[node_start_idx:node_end_idx].long()

        ed_grid = None

        protein_clearance_grid = None

        rotation_idx = 0



        if self.use_ed_grid:

            assert self.ed_paths is not None

            ed_grid_np = np.load(self.ed_paths[idx])

            ed_grid = torch.from_numpy(np.asarray(ed_grid_np, dtype=np.float32)).contiguous()

            if ed_grid.ndim != 3:

                raise ValueError(f"Expected 3D ED grid, got shape {tuple(ed_grid.shape)} for {self.ed_paths[idx]}")

        if self.use_protein_clearance_grid:

            if self.ed_paths is None:

                raise ValueError("protein clearance grid loading requires ed_paths to infer pocket directories.")

            protein_clearance_path = Path(self.ed_paths[idx]).with_name("protein_clearance_grid.npy")

            protein_clearance_np = np.load(protein_clearance_path)

            protein_clearance_grid = torch.from_numpy(np.asarray(protein_clearance_np, dtype=np.float32)).contiguous()

            if protein_clearance_grid.ndim != 3:

                raise ValueError(

                    f"Expected 3D protein clearance grid, got shape {tuple(protein_clearance_grid.shape)} for {protein_clearance_path}"

                )



        

        if self.use_fake_atoms:

            atom_types = torch.cat((atom_types, torch.zeros_like(atom_types[:, 0:1])), dim=1)

            n_real_atoms, _ = positions.shape

            max_num_fake_atoms = math.ceil(n_real_atoms*self.fake_atom_p)

            num_fake_atoms = int(torch.randint(low=0, high=max_num_fake_atoms, size=(1,)).item()) if max_num_fake_atoms > 0 else 0



            if num_fake_atoms > 0:

                num_boundary_fake = 0

                if ed_grid is not None and self.ed_grid_origin_xyz is not None and self.ed_grid_spacing_xyz is not None:

                    num_boundary_fake = min(

                        num_fake_atoms,

                        int(round(num_fake_atoms * self.fake_atom_boundary_frac)),

                    )

                num_duplicate_fake = num_fake_atoms - num_boundary_fake



                fake_atom_pos_blocks = []



                if num_duplicate_fake > 0:

                    anchor_atom_idxs = torch.randint(low=0, high=n_real_atoms, size=(num_duplicate_fake,))

                    duplicate_fake_positions = positions[anchor_atom_idxs]

                    duplicate_fake_positions = duplicate_fake_positions + torch.randn_like(duplicate_fake_positions) * self.fake_atom_std

                    fake_atom_pos_blocks.append(duplicate_fake_positions)



                if num_boundary_fake > 0:

                    boundary_fake_positions = self.sample_boundary_fake_positions(

                        positions=positions[:n_real_atoms],

                        ed_grid=ed_grid,

                        n_boundary_fake=num_boundary_fake,

                    )

                    fake_atom_pos_blocks.append(boundary_fake_positions)



                fake_atom_positions = torch.cat(fake_atom_pos_blocks, dim=0)

                fake_atom_charges = torch.zeros((num_fake_atoms,), dtype=atom_charges.dtype)

                fake_atom_types = torch.zeros((num_fake_atoms, atom_types.shape[1]), dtype=atom_types.dtype)

                fake_atom_types[:, -1] = 1



                positions = torch.cat((positions, fake_atom_positions), dim=0)

                atom_types = torch.cat((atom_types, fake_atom_types), dim=0)

                atom_charges = torch.cat((atom_charges, fake_atom_charges), dim=0)



        if self.apply_cube_rotation:

            rotation_idx = int(torch.randint(low=0, high=N_CUBE_ROTATIONS, size=(1,)).item())

            positions = apply_cube_rotation_to_positions(positions, rotation_idx)

            if ed_grid is not None:

                ed_grid = apply_cube_rotation_to_grid(ed_grid, rotation_idx).contiguous()

            if protein_clearance_grid is not None:

                protein_clearance_grid = apply_cube_rotation_to_grid(protein_clearance_grid, rotation_idx).contiguous()



        if self.remove_com:

            positions = positions - positions.mean(dim=0, keepdim=True)



        

        bond_types = self.bond_types[edge_start_idx:edge_end_idx].int()

        bond_idxs = self.bond_idxs[edge_start_idx:edge_end_idx].long()



        

        n_atoms = positions.shape[0]

        adj = torch.zeros((n_atoms, n_atoms), dtype=torch.int32)



        

        adj[bond_idxs[:,0], bond_idxs[:,1]] = bond_types



        

        upper_edge_idxs = torch.triu_indices(n_atoms, n_atoms, offset=1) 

        upper_edge_labels = adj[upper_edge_idxs[0], upper_edge_idxs[1]]



        

        lower_edge_idxs = torch.stack((upper_edge_idxs[1], upper_edge_idxs[0]))



        edges = torch.cat((upper_edge_idxs, lower_edge_idxs), dim=1)

        edge_labels = torch.cat((upper_edge_labels, upper_edge_labels))



        

        edge_labels = one_hot(edge_labels.to(torch.int64), num_classes=self.n_bond_types).float() 

        charge_idxs = torch.full_like(atom_charges, fill_value=-1)

        for charge_value, charge_idx in self.charge_value_to_idx.items():

            charge_idxs[atom_charges == charge_value] = charge_idx

        if (charge_idxs < 0).any():

            invalid_charges = torch.unique(atom_charges[charge_idxs < 0]).tolist()

            raise ValueError(

                f"Encountered atom charges {invalid_charges} outside configured charge_values={list(self.charge_values)}"

            )

        atom_charges = one_hot(charge_idxs.to(torch.int64), num_classes=len(self.charge_values)).float()



        

        g = dgl.graph((edges[0], edges[1]), num_nodes=n_atoms)



        

        g.edata['e_1_true'] = edge_labels



        

        g.ndata['x_1_true'] = positions

        g.ndata['a_1_true'] = atom_types

        g.ndata['c_1_true'] = atom_charges



        

        dst_dict = {

            'x': positions,

            'a': atom_types,

            'c': atom_charges

        }

        prior_node_feats = coupled_node_prior(

            dst_dict=dst_dict,

            prior_config=self.prior_config,

            ed_grid=ed_grid,

            ed_grid_coords=self.ed_grid_coords,

        )

        for feat in prior_node_feats:

            g.ndata[f'{feat}_0'] = prior_node_feats[feat]



        

        upper_edge_mask = torch.zeros(g.num_edges(), dtype=torch.bool)

        n_upper_edges = upper_edge_idxs.shape[1]

        upper_edge_mask[:n_upper_edges] = True

        g.edata['e_0'] = edge_prior(upper_edge_mask, self.prior_config['e'], explicit_aromaticity=self.explicit_aromaticity)



        if ed_grid is None and protein_clearance_grid is None:

            return g



        out = {

            'graph': g,

            'rotation_idx': rotation_idx,

        }

        if ed_grid is not None:

            out['ed_grid'] = ed_grid.unsqueeze(0)

            out['ed_path'] = self.ed_paths[idx]

        if protein_clearance_grid is not None:

            out['protein_clearance_grid'] = protein_clearance_grid.unsqueeze(0)

        return out



    def sample_ed_nearest(self, positions: torch.Tensor, ed_grid: torch.Tensor) -> torch.Tensor:

        if self.ed_grid_origin_xyz is None or self.ed_grid_spacing_xyz is None or self.ed_grid_shape is None:

            raise ValueError("ED grid metadata is required for boundary fake sampling.")

        grid_origin = self.ed_grid_origin_xyz.to(device=positions.device, dtype=positions.dtype)

        grid_spacing = self.ed_grid_spacing_xyz.to(device=positions.device, dtype=positions.dtype)

        base = (positions - grid_origin.view(1, 3)) / grid_spacing.view(1, 3).clamp_min(1e-6)

        idx = base.round().long()

        for axis, size in enumerate(self.ed_grid_shape):

            idx[:, axis] = idx[:, axis].clamp_(0, int(size) - 1)

        return ed_grid[idx[:, 0], idx[:, 1], idx[:, 2]]



    def sample_boundary_fake_positions(

        self,

        *,

        positions: torch.Tensor,

        ed_grid: torch.Tensor,

        n_boundary_fake: int,

    ) -> torch.Tensor:

        if n_boundary_fake <= 0:

            return positions.new_zeros((0, 3))



        atom_ed = self.sample_ed_nearest(positions, ed_grid)

        order = torch.argsort(atom_ed, descending=False)

        candidate_pool_size = min(

            int(positions.shape[0]),

            max(int(n_boundary_fake * 2), max(4, int(math.ceil(positions.shape[0] * 0.5)))),

        )

        candidate_idxs = order[:candidate_pool_size]

        picked = candidate_idxs[torch.randint(low=0, high=candidate_idxs.shape[0], size=(n_boundary_fake,))]

        anchor_positions = positions[picked]



        support_mask = ed_grid > self.fake_atom_support_threshold

        if bool(support_mask.any()):

            support_center = self.ed_grid_coords[support_mask.reshape(-1)].mean(dim=0).to(

                device=positions.device,

                dtype=positions.dtype,

            )

        else:

            support_center = positions.mean(dim=0)



        outward = anchor_positions - support_center.view(1, 3)

        outward_norm = outward.norm(dim=-1, keepdim=True)

        fallback = anchor_positions - positions.mean(dim=0, keepdim=True)

        fallback_norm = fallback.norm(dim=-1, keepdim=True)

        rand_dir = torch.randn_like(anchor_positions)

        rand_dir = rand_dir / rand_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        outward = torch.where(outward_norm > 1e-6, outward / outward_norm.clamp_min(1e-6), rand_dir)

        outward = torch.where(

            (outward_norm <= 1e-6) & (fallback_norm > 1e-6),

            fallback / fallback_norm.clamp_min(1e-6),

            outward,

        )



        fake_positions = anchor_positions + outward * self.fake_atom_boundary_dist

        fake_positions = fake_positions + torch.randn_like(fake_positions) * self.fake_atom_boundary_noise



        

        for _ in range(3):

            fake_ed = self.sample_ed_nearest(fake_positions, ed_grid)

            inside = fake_ed >= self.fake_atom_support_threshold

            if not bool(inside.any()):

                break

            fake_positions[inside] = fake_positions[inside] + outward[inside] * 0.4



        return fake_positions
