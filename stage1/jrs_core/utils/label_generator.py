



import torch

import torch.nn.functional as F





class AuxiliaryLabelGenerator:

    



    def __init__(self, grid_size=6, box_size=48.0, num_atom_types=8):

        

        self.grid_size = grid_size

        self.box_size = box_size

        self.num_atom_types = num_atom_types

        self.grid_spacing = box_size / grid_size  



    def generate_background_mask(self, ligand_ed, threshold=0.1, method='max_pool'):

        

        B = ligand_ed.size(0)

        device = ligand_ed.device



        if method == 'max_pool':

            

            

            mask = F.max_pool3d(ligand_ed, kernel_size=8, stride=8)



        elif method == 'avg_pool':

            

            mask = F.avg_pool3d(ligand_ed, kernel_size=8, stride=8)



        elif method == 'trilinear':

            

            mask = F.interpolate(

                ligand_ed,

                size=(self.grid_size, self.grid_size, self.grid_size),

                mode='trilinear',

                align_corners=False

            )



        else:

            raise ValueError(f"Unknown method: {method}")



        

        mask = (mask > threshold).float()



        return mask



    def generate_atom_type_labels(self, coords, atom_types):

        

        B, N, _ = coords.shape

        device = coords.device



        

        labels = torch.zeros(

            B, self.num_atom_types,

            self.grid_size, self.grid_size, self.grid_size,

            device=device

        )



        for b in range(B):

            

            valid_mask = (atom_types[b] >= 0)

            valid_coords = coords[b][valid_mask]  

            valid_types = atom_types[b][valid_mask]  



            if len(valid_types) == 0:

                continue  



            

            

            grid_indices = (valid_coords / self.grid_spacing).long()  



            

            grid_indices = torch.clamp(grid_indices, 0, self.grid_size - 1)



            

            for atom_idx in range(len(valid_types)):

                atom_type = valid_types[atom_idx].item()



                

                if atom_type < 0 or atom_type >= self.num_atom_types:

                    continue



                gi, gj, gk = grid_indices[atom_idx]

                labels[b, atom_type, gi, gj, gk] = 1.0



        return labels



    def generate_atom_type_labels_batched(self, coords_list, atom_types_list):

        

        B = len(coords_list)



        

        device = None

        for c in coords_list:

            if c is not None:

                device = c.device

                break



        if device is None:

            

            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

            return torch.zeros(

                B, self.num_atom_types,

                self.grid_size, self.grid_size, self.grid_size,

                device=device

            )



        

        labels = torch.zeros(

            B, self.num_atom_types,

            self.grid_size, self.grid_size, self.grid_size,

            device=device

        )



        

        all_coords = []

        all_types = []

        batch_indices = []



        for b in range(B):

            coords = coords_list[b]

            atom_types = atom_types_list[b]



            if coords is None or atom_types is None or len(coords) == 0:

                continue



            

            valid_mask = (atom_types >= 0) & (atom_types < self.num_atom_types)

            valid_coords = coords[valid_mask]

            valid_types = atom_types[valid_mask]



            if len(valid_types) == 0:

                continue



            all_coords.append(valid_coords)

            all_types.append(valid_types)

            batch_indices.append(torch.full((len(valid_types),), b, dtype=torch.long, device=device))



        if len(all_coords) == 0:

            return labels  



        

        all_coords = torch.cat(all_coords, dim=0)

        all_types = torch.cat(all_types, dim=0)

        batch_indices = torch.cat(batch_indices, dim=0)



        

        grid_indices = (all_coords / self.grid_spacing).long()  

        grid_indices = torch.clamp(grid_indices, 0, self.grid_size - 1)



        

        

        b_idx = batch_indices  

        t_idx = all_types  

        i_idx = grid_indices[:, 0]  

        j_idx = grid_indices[:, 1]  

        k_idx = grid_indices[:, 2]  



        

        labels[b_idx, t_idx, i_idx, j_idx, k_idx] = 1.0



        return labels



    def generate_atom_type_labels_6class(self, coords_list, atom_types_list):

        

        from jrs_core.utils.label_generator import ATOM_TYPE_REMAP



        B = len(coords_list)



        

        device = None

        for c in coords_list:

            if c is not None:

                device = c.device

                break



        if device is None:

            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')



        

        labels = torch.zeros(

            B, self.grid_size, self.grid_size, self.grid_size,

            dtype=torch.long, device=device

        )



        

        all_coords = []

        all_new_types = []

        batch_indices = []



        for b in range(B):

            coords = coords_list[b]

            atom_types = atom_types_list[b]



            if coords is None or atom_types is None or len(coords) == 0:

                continue



            

            for i in range(len(atom_types)):

                old_type = atom_types[i].item()

                new_type = ATOM_TYPE_REMAP.get(old_type, -1)



                

                if new_type < 0:

                    continue



                all_coords.append(coords[i:i+1])

                all_new_types.append(new_type)

                batch_indices.append(b)



        if len(all_coords) == 0:

            return labels  



        

        all_coords = torch.cat(all_coords, dim=0)  

        all_new_types = torch.tensor(all_new_types, dtype=torch.long, device=device)

        batch_indices = torch.tensor(batch_indices, dtype=torch.long, device=device)



        

        grid_indices = (all_coords / self.grid_spacing).long()

        grid_indices = torch.clamp(grid_indices, 0, self.grid_size - 1)



        

        i_idx = grid_indices[:, 0]

        j_idx = grid_indices[:, 1]

        k_idx = grid_indices[:, 2]



        labels[batch_indices, i_idx, j_idx, k_idx] = all_new_types



        return labels



    def generate_atom_type_labels_gaussian(self, coords_list, atom_types_list, sigma=8.0, threshold=0.05):

        

        B = len(coords_list)

        num_classes = 4  

        num_grids = 216  

        cell_size = self.box_size / self.grid_size

        sigma_sq_2 = 2 * sigma ** 2



        

        device = None

        for c in coords_list:

            if c is not None:

                device = c.device

                break

        if device is None:

            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')



        

        

        

        type_remap = torch.tensor([-1, 0, 1, 2, 3, 3, 3, 3], dtype=torch.long, device=device)



        

        grid_range = torch.arange(self.grid_size, dtype=torch.float32, device=device)

        gi, gj, gk = torch.meshgrid(grid_range, grid_range, grid_range, indexing='ij')

        grid_centers = torch.stack([

            (gi + 0.5) * cell_size,

            (gj + 0.5) * cell_size,

            (gk + 0.5) * cell_size

        ], dim=-1).reshape(-1, 3)  



        

        labels = torch.zeros(

            B, num_classes, self.grid_size, self.grid_size, self.grid_size,

            dtype=torch.float32, device=device

        )



        

        for b in range(B):

            coords = coords_list[b]

            atom_types = atom_types_list[b]



            if coords is None or atom_types is None or len(coords) == 0:

                continue



            coords = coords.to(device)

            atom_types = atom_types.to(device)



            

            atom_types_clamped = atom_types.clamp(0, 7).long()

            new_types = type_remap[atom_types_clamped]  



            

            valid_mask = (new_types >= 0)

            if valid_mask.sum() == 0:

                continue



            valid_coords = coords[valid_mask]  

            valid_types = new_types[valid_mask]  



            

            dist_sq = torch.cdist(grid_centers, valid_coords).pow(2)

            gaussian = torch.exp(-dist_sq / sigma_sq_2)  



            

            density = torch.zeros(num_grids, num_classes, dtype=torch.float32, device=device)

            density.scatter_add_(1, valid_types.unsqueeze(0).expand(num_grids, -1), gaussian)



            

            max_vals = density.amax(dim=0, keepdim=True).clamp(min=1e-8)  

            density_norm = density / max_vals  



            

            labels[b] = (density_norm.t().view(num_classes, self.grid_size, self.grid_size, self.grid_size) > threshold).float()



        return labels



    def generate_atom_type_labels_regression(self, coords_list, atom_types_list,

                                              sigma_label=4.0, sigma_weight=4.0,

                                              base_weight=1.0, max_weight=10.0):

        

        B = len(coords_list)

        num_classes = 4

        num_grids = 216  

        cell_size = self.box_size / self.grid_size

        sigma_label_sq_2 = 2 * sigma_label ** 2

        sigma_weight_sq_2 = 2 * sigma_weight ** 2



        

        device = None

        for c in coords_list:

            if c is not None:

                device = c.device

                break

        if device is None:

            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')



        

        

        

        type_remap = torch.tensor([-1, 0, 1, 2, 3, 3, 3, 3], dtype=torch.long, device=device)



        

        grid_range = torch.arange(self.grid_size, dtype=torch.float32, device=device)

        gi, gj, gk = torch.meshgrid(grid_range, grid_range, grid_range, indexing='ij')

        grid_centers = torch.stack([

            (gi + 0.5) * cell_size,

            (gj + 0.5) * cell_size,

            (gk + 0.5) * cell_size

        ], dim=-1).reshape(-1, 3)  



        

        

        

        max_atoms = max([c.shape[0] if (c is not None and c.numel() > 0) else 0 for c in coords_list])



        if max_atoms == 0:

            

            labels = torch.zeros(B, num_classes, self.grid_size, self.grid_size, self.grid_size,

                                dtype=torch.float32, device=device)

            weights = torch.full((B, num_classes, self.grid_size, self.grid_size, self.grid_size),

                                base_weight, dtype=torch.float32, device=device)

            return labels, weights



        

        padded_coords = torch.zeros(B, max_atoms, 3, device=device)

        padded_types = torch.zeros(B, max_atoms, dtype=torch.long, device=device)

        atom_mask = torch.zeros(B, max_atoms, device=device)



        for i, (coords, atom_types) in enumerate(zip(coords_list, atom_types_list)):

            if coords is not None and coords.numel() > 0:

                n = coords.shape[0]

                padded_coords[i, :n, :] = coords.to(device)

                padded_types[i, :n] = atom_types.to(device).clamp(0, 7)

                atom_mask[i, :n] = 1.0



        

        

        

        

        new_types = type_remap[padded_types]  



        

        valid_mask = (new_types >= 0) & (atom_mask > 0)  



        

        

        

        

        

        

        dist_sq = torch.cdist(grid_centers.unsqueeze(0), padded_coords, p=2).pow(2)  



        

        

        

        gaussian_label = torch.exp(-dist_sq / sigma_label_sq_2)  



        

        gaussian_label = gaussian_label * valid_mask.unsqueeze(1).float()  



        

        

        labels = torch.zeros(B, num_grids, num_classes, dtype=torch.float32, device=device)



        

        types_for_scatter = new_types.clone()

        types_for_scatter[types_for_scatter < 0] = num_classes  



        

        types_expanded = types_for_scatter.unsqueeze(1).expand(B, num_grids, max_atoms)



        

        

        labels_with_dummy = torch.zeros(B, num_grids, num_classes + 1, dtype=torch.float32, device=device)

        labels_with_dummy.scatter_reduce_(2, types_expanded, gaussian_label, reduce='amax', include_self=True)



        

        labels = labels_with_dummy[:, :, :num_classes]  



        

        labels = labels.permute(0, 2, 1).view(B, num_classes, self.grid_size, self.grid_size, self.grid_size)



        

        

        

        

        dist_sq_masked = dist_sq.clone()

        dist_sq_masked[~valid_mask.unsqueeze(1).expand_as(dist_sq)] = 1e10



        

        min_dist_sq = dist_sq_masked.min(dim=2)[0]  



        

        gaussian_weight = torch.exp(-min_dist_sq / sigma_weight_sq_2)  



        

        weight_map = base_weight + (max_weight - base_weight) * gaussian_weight  



        

        weight_map = weight_map.view(B, self.grid_size, self.grid_size, self.grid_size)

        weights = weight_map.unsqueeze(1).expand(B, num_classes, -1, -1, -1).contiguous()



        return labels, weights



    def generate_atom_type_labels_regression_12x12x12(

        self, coords_list, atom_types_list,

        sigma_label=4.0, sigma_weight=4.0,

        base_weight=1.0, max_weight=20.0

    ):

        

        B = len(coords_list)

        num_classes = 4

        grid_size = 12

        num_grids = grid_size ** 3  

        cell_size = self.box_size / grid_size  

        sigma_label_sq_2 = 2 * sigma_label ** 2

        sigma_weight_sq_2 = 2 * sigma_weight ** 2



        

        device = None

        for c in coords_list:

            if c is not None:

                device = c.device

                break

        if device is None:

            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')



        

        type_remap = torch.tensor([-1, 0, 1, 2, 3, 3, 3, 3], dtype=torch.long, device=device)



        

        grid_range = torch.arange(grid_size, dtype=torch.float32, device=device)

        gi, gj, gk = torch.meshgrid(grid_range, grid_range, grid_range, indexing='ij')

        grid_centers = torch.stack([

            (gi + 0.5) * cell_size,

            (gj + 0.5) * cell_size,

            (gk + 0.5) * cell_size

        ], dim=-1).reshape(-1, 3)



        

        max_atoms = max([c.shape[0] if (c is not None and c.numel() > 0) else 0 for c in coords_list])



        if max_atoms == 0:

            labels = torch.zeros(B, num_classes, grid_size, grid_size, grid_size,

                                dtype=torch.float32, device=device)

            weights = torch.full((B, num_classes, grid_size, grid_size, grid_size),

                                base_weight, dtype=torch.float32, device=device)

            return labels, weights



        padded_coords = torch.zeros(B, max_atoms, 3, device=device)

        padded_types = torch.zeros(B, max_atoms, dtype=torch.long, device=device)

        atom_mask = torch.zeros(B, max_atoms, device=device)



        for i, (coords, atom_types) in enumerate(zip(coords_list, atom_types_list)):

            if coords is not None and coords.numel() > 0:

                n = coords.shape[0]

                padded_coords[i, :n, :] = coords.to(device)

                padded_types[i, :n] = atom_types.to(device).clamp(0, 7)

                atom_mask[i, :n] = 1.0



        

        new_types = type_remap[padded_types]

        valid_mask = (new_types >= 0) & (atom_mask > 0)



        

        dist_sq = torch.cdist(grid_centers.unsqueeze(0), padded_coords, p=2).pow(2)



        

        gaussian_label = torch.exp(-dist_sq / sigma_label_sq_2)

        gaussian_label = gaussian_label * valid_mask.unsqueeze(1).float()



        labels = torch.zeros(B, num_grids, num_classes, dtype=torch.float32, device=device)

        types_for_scatter = new_types.clone()

        types_for_scatter[types_for_scatter < 0] = num_classes

        types_expanded = types_for_scatter.unsqueeze(1).expand(B, num_grids, max_atoms)



        

        

        labels_with_dummy = torch.zeros(B, num_grids, num_classes + 1, dtype=torch.float32, device=device)

        labels_with_dummy.scatter_reduce_(2, types_expanded, gaussian_label, reduce='amax', include_self=True)

        labels = labels_with_dummy[:, :, :num_classes]

        labels = labels.permute(0, 2, 1).view(B, num_classes, grid_size, grid_size, grid_size)



        

        dist_sq_masked = dist_sq.clone()

        dist_sq_masked[~valid_mask.unsqueeze(1).expand_as(dist_sq)] = 1e10

        min_dist_sq = dist_sq_masked.min(dim=2)[0]

        gaussian_weight = torch.exp(-min_dist_sq / sigma_weight_sq_2)

        weight_map = base_weight + (max_weight - base_weight) * gaussian_weight

        weight_map = weight_map.view(B, grid_size, grid_size, grid_size)

        weights = weight_map.unsqueeze(1).expand(B, num_classes, -1, -1, -1).contiguous()



        return labels, weights



    def generate_all_labels(self, ligand_ed, coords, atom_types,

                           mask_threshold=0.1, mask_method='max_pool'):

        

        mask = self.generate_background_mask(

            ligand_ed,

            threshold=mask_threshold,

            method=mask_method

        )



        atom_labels = self.generate_atom_type_labels(coords, atom_types)



        return {

            'mask': mask,

            'atom_labels': atom_labels

        }













ATOM_TYPE_MAP = {

    'H': 0,      

    'C': 1,      

    'N': 2,      

    'O': 3,      

    'S': 4,      

    'P': 5,      

    'F': 6,      

    'Other': 7,  

}

























ATOM_TYPE_REMAP = {

    0: -1,  

    1: 1,   

    2: 2,   

    3: 3,   

    4: 4,   

    5: 5,   

    6: 5,   

    7: 5,   

}



NUM_ATOM_CLASSES = 6  



ATOM_TYPE_NAMES_6CLASS = ['BG', 'C', 'N', 'O', 'S', 'Other']







CLASS_WEIGHTS_6CLASS = [0.02, 1.0, 10.0, 5.0, 10.0, 10.0]





ATOM_TYPE_NAMES = ['H', 'C', 'N', 'O', 'S', 'P', 'F', 'Other']

