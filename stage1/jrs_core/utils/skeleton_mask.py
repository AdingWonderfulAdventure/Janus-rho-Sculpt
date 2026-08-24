



import torch

import torch.nn.functional as F

from typing import Optional, List, Union





def create_skeleton_mask_atom_based(

    coords: torch.Tensor,

    grid_size: int = 6,

    box_size: float = 48.0,

    atom_radius: float = 1.5,  

    spacing: float = 0.5,      

    use_gaussian: bool = False,  

) -> torch.Tensor:

    

    device = coords.device



    

    if coords.numel() == 0 or len(coords) == 0:

        return torch.zeros(1, 1, grid_size, grid_size, grid_size, device=device)



    

    

    

    

    coords_voxel = (coords - 24.0) * 2.0 + 24.0



    

    atom_radius_voxel = atom_radius * 2.0  



    

    voxel_indices = torch.arange(48, device=device, dtype=torch.float32)

    voxel_centers = voxel_indices + 0.5



    grid_coords = torch.stack(

        torch.meshgrid(voxel_centers, voxel_centers, voxel_centers, indexing='ij'),

        dim=-1

    )  



    

    grid_flat = grid_coords.reshape(-1, 3)



    

    dists = torch.cdist(grid_flat, coords_voxel, p=2)  



    

    in_radius = (dists <= atom_radius_voxel).any(dim=1)  



    

    mask_48 = in_radius.reshape(48, 48, 48).float()



    

    mask_48 = mask_48.unsqueeze(0).unsqueeze(0)  

    mask_6 = F.max_pool3d(mask_48, kernel_size=8, stride=8)  



    return mask_6





def create_skeleton_mask_atom_based_batch(

    coords_list: List[torch.Tensor],

    grid_size: int = 6,

    box_size: float = 48.0,

    atom_radius: float = 1.5,  

    spacing: float = 0.5,      

    use_gaussian: bool = False,  

    atom_types_list: List[torch.Tensor] = None,  

) -> torch.Tensor:

    

    masks = []

    for i, coords in enumerate(coords_list):

        if coords is None or coords.numel() == 0:

            device = coords_list[0].device if coords_list[0] is not None else 'cpu'

            mask = torch.zeros(1, 1, grid_size, grid_size, grid_size, device=device)

        else:

            

            if atom_types_list is not None and i < len(atom_types_list):

                atom_types = atom_types_list[i]

                if atom_types is not None:

                    heavy_mask = (atom_types != 0)

                    coords = coords[heavy_mask]



            if coords.numel() == 0:

                device = coords_list[0].device if coords_list[0] is not None else 'cpu'

                mask = torch.zeros(1, 1, grid_size, grid_size, grid_size, device=device)

            else:

                mask = create_skeleton_mask_atom_based(

                    coords, grid_size, box_size, atom_radius, spacing, use_gaussian

                )

        masks.append(mask)



    return torch.cat(masks, dim=0)  





def create_skeleton_mask_4channel(

    coords: torch.Tensor,

    atom_types: torch.Tensor,

    grid_size: int = 6,

    atom_radius: float = 1.5,

) -> torch.Tensor:

    

    device = coords.device



    

    if coords.numel() == 0 or len(coords) == 0:

        return torch.zeros(1, 4, grid_size, grid_size, grid_size, device=device)



    

    heavy_mask = (atom_types != 0)

    coords_heavy = coords[heavy_mask]

    types_heavy = atom_types[heavy_mask]



    if coords_heavy.numel() == 0:

        return torch.zeros(1, 4, grid_size, grid_size, grid_size, device=device)



    

    coords_voxel = (coords_heavy - 24.0) * 2.0 + 24.0

    atom_radius_voxel = atom_radius * 2.0



    

    voxel_indices = torch.arange(48, device=device, dtype=torch.float32)

    voxel_centers = voxel_indices + 0.5

    grid_coords = torch.stack(

        torch.meshgrid(voxel_centers, voxel_centers, voxel_centers, indexing='ij'),

        dim=-1

    )  

    grid_flat = grid_coords.reshape(-1, 3)  



    

    mask_48 = torch.zeros(4, 48, 48, 48, device=device)



    

    

    c_mask = (types_heavy == 1)

    n_mask = (types_heavy == 2)

    other_mask = (types_heavy >= 3)



    

    for ch_idx, type_mask in enumerate([heavy_mask[heavy_mask], c_mask, n_mask, other_mask]):

        if ch_idx == 0:

            

            selected_coords = coords_voxel

        else:

            selected_coords = coords_voxel[type_mask]



        if selected_coords.numel() == 0:

            continue



        

        dists = torch.cdist(grid_flat, selected_coords, p=2)  

        in_radius = (dists <= atom_radius_voxel).any(dim=1)  

        mask_48[ch_idx] = in_radius.reshape(48, 48, 48).float()



    

    mask_48 = mask_48.unsqueeze(0)  

    mask_6 = F.max_pool3d(mask_48, kernel_size=8, stride=8)  



    return mask_6





def create_skeleton_mask_4channel_batch(

    coords_list: List[torch.Tensor],

    atom_types_list: List[torch.Tensor],

    grid_size: int = 6,

    atom_radius: float = 1.5,

) -> torch.Tensor:

    

    masks = []

    for coords, atom_types in zip(coords_list, atom_types_list):

        if coords is None or coords.numel() == 0:

            device = coords_list[0].device if coords_list[0] is not None else 'cpu'

            mask = torch.zeros(1, 4, grid_size, grid_size, grid_size, device=device)

        else:

            mask = create_skeleton_mask_4channel(coords, atom_types, grid_size, atom_radius)

        masks.append(mask)



    return torch.cat(masks, dim=0)  





def create_skeleton_mask_adaptive(

    ed: torch.Tensor,

    target_activation: float = 0.40,

    pool_method: str = 'avg',

) -> torch.Tensor:

    

    B = ed.shape[0]

    device = ed.device



    

    if pool_method == 'max':

        ed_6x6 = F.max_pool3d(ed, kernel_size=8, stride=8)

    else:

        ed_6x6 = F.avg_pool3d(ed, kernel_size=8, stride=8)



    

    percentile = 1 - target_activation



    masks = []

    for b in range(B):

        ed_flat = ed_6x6[b, 0].flatten()  



        

        thr = torch.quantile(ed_flat, percentile)



        

        if thr <= 0:

            nonzero = ed_flat[ed_flat > 0]

            if len(nonzero) > 0:

                nonzero_ratio = (ed_flat > 0).float().mean().item()

                if nonzero_ratio > 0:

                    adjusted_pct = max(0.0, 1 - target_activation / nonzero_ratio)

                    adjusted_pct = min(adjusted_pct, 0.99)

                    thr = torch.quantile(nonzero, adjusted_pct)



        mask = (ed_6x6[b:b+1] >= thr).float()

        masks.append(mask)



    return torch.cat(masks, dim=0)





def create_skeleton_mask_fixed(

    ed: torch.Tensor,

    threshold: float = 0.001,

) -> torch.Tensor:

    

    mask = F.avg_pool3d(ed, kernel_size=8, stride=8)

    mask = (mask > threshold).float()

    return mask





def _remove_isolated_voxels(binary: torch.Tensor, min_neighbors: int = 2) -> torch.Tensor:

    

    kernel = torch.ones(1, 1, 3, 3, 3, device=binary.device)

    binary_5d = binary.unsqueeze(0).unsqueeze(0)

    neighbor_count = F.conv3d(binary_5d, kernel, padding=1) - binary_5d

    keep_mask = (neighbor_count >= min_neighbors).float()

    filtered = binary_5d * keep_mask

    return filtered.squeeze(0).squeeze(0)





def get_skeleton_mask(

    ed: Optional[torch.Tensor] = None,

    coords: Optional[torch.Tensor] = None,

    coords_list: Optional[List[torch.Tensor]] = None,

    method: str = 'atom_based',

    **kwargs

) -> torch.Tensor:

    

    if method == 'atom_based':

        if coords_list is not None:

            return create_skeleton_mask_atom_based_batch(coords_list, **kwargs)

        elif coords is not None:

            return create_skeleton_mask_atom_based(coords, **kwargs)

        else:

            raise ValueError("atom_based method requires coords or coords_list")

    elif method == 'adaptive':

        if ed is None:

            raise ValueError("adaptive method requires ed")

        return create_skeleton_mask_adaptive(ed, **kwargs)

    elif method == 'fixed':

        if ed is None:

            raise ValueError("fixed method requires ed")

        return create_skeleton_mask_fixed(ed, **kwargs)

    else:

        raise ValueError(f"Unknown method: {method}. Use 'atom_based', 'adaptive', or 'fixed'")

