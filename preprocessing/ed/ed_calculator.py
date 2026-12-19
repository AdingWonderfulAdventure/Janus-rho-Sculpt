
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
import logging
import traceback

logger = logging.getLogger(__name__)


def create_artificial_cell(cif_model, padding=15.0, return_shift=False):
    from cctbx import crystal

    hierarchy = cif_model.get_hierarchy()
    atoms = hierarchy.atoms()
    if atoms.size() == 0:
        raise ValueError("No atoms in model")

    all_coords = []
    valid_coords = []
    for atom in atoms:
        coord = atom.xyz
        all_coords.append(coord)
        element = atom.element.strip().upper()
        if element and element != "X":
            valid_coords.append(coord)

    if not valid_coords:
        raise ValueError("No valid atoms in model")

    valid_coords_array = np.array(valid_coords)
    min_coords = valid_coords_array.min(axis=0)
    max_coords = valid_coords_array.max(axis=0)
    cell_size = float(max(max_coords - min_coords) + 2 * padding)
    crystal_sym = crystal.symmetry(unit_cell=(cell_size, cell_size, cell_size, 90, 90, 90), space_group_symbol="P1")
    cell_center = np.array([cell_size / 2.0] * 3)
    mol_center = (min_coords + max_coords) / 2.0
    shift = cell_center - mol_center

    cif_model.set_crystal_symmetry(crystal_sym)
    shifted_coords = np.array(all_coords) + shift
    for index, atom in enumerate(hierarchy.atoms()):
        atom.set_xyz(tuple(shifted_coords[index]))

    if return_shift:
        return cif_model, shift
    return cif_model


def select_single_conformer_model(cif_model):
    """Select one primary altloc conformer per residue and normalize altloc='' and occ=1.0."""
    from scitbx.array_family import flex

    hierarchy = cif_model.get_hierarchy()
    n_atoms = cif_model.get_number_of_atoms()
    selection = flex.bool(n_atoms, False)

    for model in hierarchy.models():
        for chain in model.chains():
            for rg in chain.residue_groups():
                altloc_stats = {}
                for ag in rg.atom_groups():
                    alt = ag.altloc.strip()
                    if alt == "":
                        continue
                    occ_sum, cnt = altloc_stats.get(alt, (0.0, 0))
                    atoms = list(ag.atoms())
                    altloc_stats[alt] = (occ_sum + sum(float(a.occ) for a in atoms), cnt + len(atoms))

                selected_alt = None
                if altloc_stats:
                    selected_alt = min(
                        altloc_stats.items(),
                        key=lambda item: (-item[1][0], -item[1][1], item[0] != "A", item[0]),
                    )[0]

                for ag in rg.atom_groups():
                    alt = ag.altloc.strip()
                    if alt == "" or alt == selected_alt:
                        for atom in ag.atoms():
                            selection[atom.i_seq] = True

    cleaned = cif_model.select(selection)
    cleaned_h = cleaned.get_hierarchy()
    for model in cleaned_h.models():
        for chain in model.chains():
            for rg in chain.residue_groups():
                for ag in rg.atom_groups():
                    ag.altloc = ""
                    for atom in ag.atoms():
                        atom.occ = 1.0
    return cleaned


class EDCalculator:

    def __init__(self, config: Dict[str, Any]):
        self.grid_size = config.get('grid_size', 12.0)
        self.spacing = config.get('spacing', 0.5)
        self.resolution = config.get('resolution', 2.0)
        self.occupancy = float(config.get('occupancy', 1.0))
        if not 0.0 <= self.occupancy <= 1.0:
            raise ValueError('ED occupancy must be between 0 and 1')
        self.water_cutoff = config.get('water_cutoff', 6.0)
        self.metal_cutoff = config.get('metal_cutoff', 5.0)
        self.key_metals = config.get('key_metals', ['ZN', 'MG', 'CA', 'FE', 'MN', 'CO', 'NI', 'CU'])


        self.mask_radius = config.get('mask_radius', 2.5)


        self.water_residues = ['HOH', 'WAT', 'H2O', 'DOD', 'DIS']


        self.min_burial_score = config.get('min_burial_score', 0.3)
        self.min_pocket_residues = config.get('min_pocket_residues', 8)

        logger.debug(f"EDCalculator initialized: grid_size={self.grid_size}, "
                    f"spacing={self.spacing}, resolution={self.resolution}, "
                    f"mask_radius={self.mask_radius}")

    def generate_grid(self, center: np.ndarray) -> np.ndarray:
        half_size = self.grid_size
        n = int(self.grid_size * 2 / self.spacing)


        x_range = np.linspace(-half_size, half_size - self.spacing, n)
        y_range = np.linspace(-half_size, half_size - self.spacing, n)
        z_range = np.linspace(-half_size, half_size - self.spacing, n)


        X, Y, Z = np.meshgrid(x_range, y_range, z_range, indexing='ij')


        X = X + center[0] + self.spacing / 2
        Y = Y + center[1] + self.spacing / 2
        Z = Z + center[2] + self.spacing / 2


        voxpoints = np.stack([X.flatten(), Y.flatten(), Z.flatten()], axis=1)

        logger.debug(f"Generated grid: shape={voxpoints.shape}, "
                    f"center={center}, range=[{-half_size}, {half_size}]")

        return voxpoints

    def _build_xray_structure_from_hierarchy(self, hierarchy, crystal_symmetry):
        from cctbx import xray, crystal

        logger.debug(f"Building xray_structure: crystal_symmetry={crystal_symmetry}")
        logger.debug(f"  crystal_symmetry type: {type(crystal_symmetry)}")
        logger.debug(f"  crystal_symmetry is None: {crystal_symmetry is None}")


        from cctbx.sgtbx import space_group_info
        sps = crystal.special_position_settings(
            crystal_symmetry=crystal_symmetry,
            min_distance_sym_equiv=0.5
        )
        xrs = xray.structure(special_position_settings=sps)
        n_skipped = 0
        for atom in hierarchy.atoms():
            element = atom.element.strip().upper()

            if element == 'X' or element == '':
                n_skipped += 1
                continue

            site_frac = crystal_symmetry.unit_cell().fractionalize(atom.xyz)
            scatterer = xray.scatterer(
                label=atom.name,
                site=site_frac,
                occupancy=self.occupancy,
                b=15.0,
                scattering_type=element
            )
            xrs.add_scatterer(scatterer)

        if n_skipped > 0:
            logger.debug(f"Skipped {n_skipped} atoms with unknown element types")
        logger.debug(f"Built xray_structure from hierarchy: {xrs.scatterers().size()} scatterers")
        return xrs

    def calculate_fcalc(self, cif_model, voxpoints: np.ndarray) -> np.ndarray:
        try:


            logger.debug("Building xray_structure with unified B-factor=15.0")
            xrs = self._build_xray_structure_from_hierarchy(
                cif_model.get_hierarchy(),
                cif_model.crystal_symmetry()
            )


            fcalc = xrs.structure_factors(d_min=self.resolution).f_calc()


            fft_map = fcalc.fft_map(resolution_factor=0.25)
            fft_map.apply_volume_scaling()
            real_map = fft_map.real_map_unpadded()


            uc = fft_map.crystal_symmetry().unit_cell()


            densities = []
            for point in voxpoints:

                frac = uc.fractionalize(tuple(point))


                frac = tuple(f % 1.0 for f in frac)

                density = real_map.value_at_closest_grid_point(frac)
                densities.append(density)


            densities = np.array(densities)
            densities = np.where(densities < 0, 0, densities)

            logger.debug(f"Calculated ED: mean={np.mean(densities):.3f}, "
                        f"max={np.max(densities):.3f}, nonzero={np.sum(densities > 0)}")

            return densities

        except Exception as e:
            logger.error(f"Failed to calculate electron density: {e}")
            logger.error(f"Exception type: {type(e).__name__}")
            logger.error(f"Traceback:\n{traceback.format_exc()}")
            raise

    def select_protein_only(self, cif_model):
        protein_sel = cif_model.selection("protein")
        protein_model = cif_model.select(protein_sel)
        return protein_model

    def select_ligand(self, cif_model, chain: str, resname: str, resnum: int):
        sel_string = f"chain {chain} and resname {resname} and resseq {resnum}"
        try:
            ligand_sel = cif_model.selection(sel_string)
            ligand_model = cif_model.select(ligand_sel)
            return ligand_model
        except Exception as e:
            logger.warning(f"Failed to select ligand with: {sel_string}, error: {e}")

            return self._select_ligand_manual(cif_model, chain, resname, resnum)

    def _select_ligand_manual(self, cif_model, chain: str, resname: str, resnum: int):
        from scitbx.array_family import flex

        hierarchy = cif_model.get_hierarchy()
        atom_selection = flex.bool(cif_model.get_number_of_atoms(), False)

        atom_idx = 0
        for model in hierarchy.models():
            for ch in model.chains():
                for rg in ch.residue_groups():
                    for conformer in rg.conformers():
                        for residue in conformer.residues():
                            is_target = (
                                ch.id.strip() == chain and
                                residue.resname.strip().upper() == resname.upper() and
                                rg.resseq_as_int() == resnum
                            )
                            for atom in residue.atoms():
                                atom_selection[atom_idx] = is_target
                                atom_idx += 1

        return cif_model.select(atom_selection)

    def select_pocket_residues(self, cif_model, ligand_center: np.ndarray, cutoff: float = 12.0):
        from scitbx.array_family import flex

        cif_model = select_single_conformer_model(cif_model)


        AMINO_ACIDS = {
            'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
            'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
            'MSE', 'SEC', 'PYL'
        }

        hierarchy = cif_model.get_hierarchy()
        n_atoms = cif_model.get_number_of_atoms()
        pocket_selection = flex.bool(n_atoms, False)

        for model in hierarchy.models():
            for chain in model.chains():
                for rg in chain.residue_groups():
                    for conformer in rg.conformers():
                        for residue in conformer.residues():
                            resname = residue.resname.strip().upper()


                            if resname not in AMINO_ACIDS:
                                continue


                            atoms = list(residue.atoms())
                            if not atoms:
                                continue

                            min_distance = float('inf')
                            for atom in atoms:
                                dist = np.linalg.norm(np.array(atom.xyz) - ligand_center)
                                min_distance = min(min_distance, dist)


                            if min_distance <= cutoff:
                                for atom in atoms:
                                    pocket_selection[atom.i_seq] = True

        pocket_model = cif_model.select(pocket_selection)
        logger.debug(f"Selected pocket: {pocket_model.get_number_of_atoms()} atoms within {cutoff} A")
        return pocket_model

    def select_environment(self, cif_model, ligand_center: np.ndarray) -> List:
        from scitbx.array_family import flex

        hierarchy = cif_model.get_hierarchy()
        selected_indices = []


        for model in hierarchy.models():
            for chain in model.chains():
                for rg in chain.residue_groups():
                    for conformer in rg.conformers():
                        for residue in conformer.residues():
                            resname = residue.resname.strip().upper()


                            coords = np.array([atom.xyz for atom in residue.atoms()])
                            if len(coords) == 0:
                                continue

                            res_center = np.mean(coords, axis=0)
                            distance = np.linalg.norm(res_center - ligand_center)


                            is_selected = False


                            if resname in self.water_residues and distance < self.water_cutoff:
                                is_selected = True


                            elif resname in self.key_metals and distance < self.metal_cutoff:
                                is_selected = True


                            if is_selected:
                                for atom in residue.atoms():
                                    selected_indices.append(atom.i_seq)

        return selected_indices

    def select_components(self, cif_model, ligand_info: Dict) -> Dict[str, Any]:
        from scitbx.array_family import flex

        chain = ligand_info['ligand_chain']
        resname = ligand_info['ligand_resname']
        resnum = ligand_info['ligand_resnum']
        ligand_center = ligand_info['ligand_center']


        protein_model = self.select_protein_only(cif_model)


        ligand_model = self.select_ligand(cif_model, chain, resname, resnum)


        env_indices = self.select_environment(cif_model, ligand_center)


        n_atoms = cif_model.get_number_of_atoms()
        complex_selection = flex.bool(n_atoms, False)


        protein_sel = cif_model.selection("protein")
        for i in range(n_atoms):
            if protein_sel[i]:
                complex_selection[i] = True


        ligand_sel_str = f"chain {chain} and resname {resname} and resseq {resnum}"
        try:
            ligand_sel = cif_model.selection(ligand_sel_str)
            for i in range(n_atoms):
                if ligand_sel[i]:
                    complex_selection[i] = True
        except:

            hierarchy = cif_model.get_hierarchy()
            atom_idx = 0
            for model in hierarchy.models():
                for ch in model.chains():
                    for rg in ch.residue_groups():
                        for conformer in rg.conformers():
                            for residue in conformer.residues():
                                is_target = (
                                    ch.id.strip() == chain and
                                    residue.resname.strip().upper() == resname.upper() and
                                    rg.resseq_as_int() == resnum
                                )
                                for atom in residue.atoms():
                                    if is_target:
                                        complex_selection[atom_idx] = True
                                    atom_idx += 1


        for idx in env_indices:
            complex_selection[idx] = True

        complex_model = cif_model.select(complex_selection)


        logger.debug(f"Creating compact artificial cells for all components (FFT optimization)")
        protein_model = create_artificial_cell(protein_model, padding=15.0)
        ligand_model = create_artificial_cell(ligand_model, padding=15.0)
        complex_model = create_artificial_cell(complex_model, padding=15.0)


        pocket_cutoff = 15.0
        pocket_residues_model = self.select_pocket_residues(cif_model, ligand_center, cutoff=pocket_cutoff)


        n_atoms = cif_model.get_number_of_atoms()
        complex_local_selection = flex.bool(n_atoms, False)


        pocket_hierarchy = pocket_residues_model.get_hierarchy()
        pocket_atom_labels = set()
        for atom in pocket_hierarchy.atoms():

            chain_id = atom.parent().parent().parent().id
            resseq = atom.parent().parent().resseq
            atom_name = atom.name
            label = f"{chain_id}_{resseq}_{atom_name}"
            pocket_atom_labels.add(label)


        hierarchy = cif_model.get_hierarchy()
        atom_idx = 0
        for atom in hierarchy.atoms():
            chain_id = atom.parent().parent().parent().id
            resseq = atom.parent().parent().resseq
            atom_name = atom.name
            label = f"{chain_id}_{resseq}_{atom_name}"
            if label in pocket_atom_labels:
                complex_local_selection[atom_idx] = True
            atom_idx += 1


        try:
            ligand_sel = cif_model.selection(ligand_sel_str)
            for i in range(n_atoms):
                if ligand_sel[i]:
                    complex_local_selection[i] = True
        except:
            atom_idx = 0
            for model in hierarchy.models():
                for ch in model.chains():
                    for rg in ch.residue_groups():
                        for conformer in rg.conformers():
                            for residue in conformer.residues():
                                is_target = (
                                    ch.id.strip() == chain and
                                    residue.resname.strip().upper() == resname.upper() and
                                    rg.resseq_as_int() == resnum
                                )
                                for atom in residue.atoms():
                                    if is_target:
                                        complex_local_selection[atom_idx] = True
                                    atom_idx += 1


        for idx in env_indices:
            complex_local_selection[idx] = True

        complex_local_model = cif_model.select(complex_local_selection)


        complex_local_model, complex_local_shift = create_artificial_cell(complex_local_model, padding=15.0, return_shift=True)

        return {
            'protein_only': protein_model,
            'ligand_only': ligand_model,
            'complex': complex_model,
            'complex_local': complex_local_model,
            'complex_local_shift': complex_local_shift
        }

    def assess_pocket_quality(self, cif_model, ligand_center: np.ndarray,
                             ligand_atoms: List = None,
                             cutoff: float = 12.0) -> Dict[str, Any]:

        check_points = [ligand_center]

        if ligand_atoms and len(ligand_atoms) > 3:

            ligand_coords = np.array([atom.xyz for atom in ligand_atoms])


            distances = np.linalg.norm(ligand_coords - ligand_center, axis=1)
            farthest_indices = np.argsort(distances)[-2:]

            for idx in farthest_indices:
                check_points.append(ligand_coords[idx])


        best_burial_score = 0.0
        best_coverage = 0.0
        best_n_residues = 0
        best_reason = ''

        for i, check_point in enumerate(check_points):

            pocket_model = self.select_pocket_residues(cif_model, check_point, cutoff)

            if pocket_model.get_number_of_atoms() == 0:
                continue


            close_cutoff = 5.0
            close_model = self.select_pocket_residues(cif_model, check_point, close_cutoff)
            n_close_residues = len(set(
                (ch.id, rg.resseq_as_int())
                for model in close_model.get_hierarchy().models()
                for ch in model.chains()
                for rg in ch.residue_groups()
            ))


            hierarchy = pocket_model.get_hierarchy()
            residue_positions = []

            for model in hierarchy.models():
                for ch in model.chains():
                    for rg in ch.residue_groups():

                        coords = []
                        for conformer in rg.conformers():
                            for residue in conformer.residues():
                                for atom in residue.atoms():
                                    coords.append(atom.xyz)
                        if coords:
                            res_center = np.mean(coords, axis=0)
                            residue_positions.append(res_center)

            if len(residue_positions) < self.min_pocket_residues:
                continue


            relative_positions = np.array(residue_positions) - check_point


            octants = np.zeros(8, dtype=int)
            for pos in relative_positions:
                idx = 0
                if pos[0] > 0: idx += 1
                if pos[1] > 0: idx += 2
                if pos[2] > 0: idx += 4
                octants[idx] += 1


            directional_coverage = np.sum(octants > 0) / 8.0


            burial_score = (
                0.4 * min(n_close_residues / 15.0, 1.0) +
                0.6 * directional_coverage
            )


            if burial_score > best_burial_score:
                best_burial_score = burial_score
                best_coverage = directional_coverage
                best_n_residues = n_close_residues


        if best_burial_score == 0.0:
            return {
                'is_valid_pocket': False,
                'burial_score': 0.0,
                'n_contact_residues': 0,
                'directional_coverage': 0.0,
                'reason': 'No protein residues within 12 A (RNA/DNA environment)'
            }


        is_valid = best_burial_score >= self.min_burial_score


        if best_n_residues >= 12 and best_coverage >= 0.375:
            is_valid = True

        reason = ''
        if not is_valid:
            if best_coverage < 0.375:
                reason = f'Ligand on surface (directional_coverage={best_coverage:.2f} < 0.375)'
            elif best_n_residues < self.min_pocket_residues:
                reason = f'Too few contact residues ({best_n_residues} < {self.min_pocket_residues})'
            else:
                reason = f'Low burial score ({best_burial_score:.2f} < {self.min_burial_score})'

        return {
            'is_valid_pocket': bool(is_valid),
            'burial_score': float(best_burial_score),
            'n_contact_residues': int(best_n_residues),
            'directional_coverage': float(best_coverage),
            'reason': reason if not is_valid else 'Valid pocket'
        }

    def process_sample(self, sample_info: Dict, output_dir: str) -> Dict[str, Any]:
        cif_model = select_single_conformer_model(sample_info['cif_model'])
        ligand_center = sample_info['ligand_center']

        logger.info(f"Processing sample: {sample_info['pdb_id']}/pocket_{sample_info['pocket_id']}")
        logger.debug(f"  cif_model crystal_symmetry: {cif_model.crystal_symmetry()}")


        voxpoints = self.generate_grid(ligand_center)


        try:
            from scitbx.array_family import flex


            pocket_cutoff = self.grid_size + 3.0


            AMINO_ACIDS = {
                'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
                'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
                'MSE', 'SEC', 'PYL'
            }


            hierarchy = cif_model.get_hierarchy()
            n_atoms = cif_model.get_number_of_atoms()
            local_selection = flex.bool(n_atoms, False)

            ligand_chain = sample_info['ligand_chain']
            ligand_resname = sample_info['ligand_resname']
            ligand_resnum = sample_info['ligand_resnum']


            ligand_coords_original = []
            ligand_elements_original = []
            pocket_coords_original = []

            for atom in hierarchy.atoms():
                coord = np.array(atom.xyz)
                dist = np.linalg.norm(coord - ligand_center)

                resname = atom.parent().resname.strip().upper()
                chain_id = atom.parent().parent().parent().id.strip()
                resseq = atom.parent().parent().resseq_as_int()


                if chain_id == ligand_chain and resname == ligand_resname.upper() and resseq == ligand_resnum:
                    local_selection[atom.i_seq] = True
                    el_sym = atom.element.strip().upper()
                    if el_sym not in ('H', 'D'):
                        ligand_coords_original.append(coord)
                        ligand_elements_original.append(el_sym)

                elif resname in AMINO_ACIDS and dist <= pocket_cutoff:
                    local_selection[atom.i_seq] = True
                    pocket_coords_original.append(coord)

            ligand_coords_original = np.array(ligand_coords_original)
            pocket_coords_original = np.array(pocket_coords_original)

            local_model = cif_model.select(local_selection)
            logger.debug(f"  Built local model: {local_model.get_number_of_atoms()} atoms")


            local_model, shift = create_artificial_cell(local_model, padding=15.0, return_shift=True)


            voxpoints_shifted = voxpoints + shift
            logger.debug(f"  Shift: {shift}, voxpoints_shifted range: [{voxpoints_shifted.min():.1f}, {voxpoints_shifted.max():.1f}]")


            hierarchy = local_model.get_hierarchy()
            n_atoms = local_model.get_number_of_atoms()

            pocket_selection = flex.bool(n_atoms, False)
            ligand_selection = flex.bool(n_atoms, False)

            for atom in hierarchy.atoms():
                resname = atom.parent().resname.strip().upper()
                chain_id = atom.parent().parent().parent().id.strip()
                resseq = atom.parent().parent().resseq_as_int()

                if chain_id == ligand_chain and resname == ligand_resname.upper() and resseq == ligand_resnum:
                    ligand_selection[atom.i_seq] = True
                elif resname in AMINO_ACIDS:
                    pocket_selection[atom.i_seq] = True

            pocket_model = local_model.select(pocket_selection)


            ligand_model_for_ed = local_model.select(ligand_selection)


            logger.debug(f"  Selected: pocket={pocket_model.get_number_of_atoms()} atoms, ligand={ligand_model_for_ed.get_number_of_atoms()} atoms")


            pocket_ED = self.calculate_fcalc(pocket_model, voxpoints_shifted)
            ligand_ED = self.calculate_fcalc(ligand_model_for_ed, voxpoints_shifted)

        except Exception as e:
            logger.error(f"ED calculation failed: {e}")
            logger.error(f"Exception type: {type(e).__name__}")
            logger.error(f"Traceback:\n{traceback.format_exc()}")
            raise


        n = int(self.grid_size * 2 / self.spacing)
        pocket_ED = pocket_ED.reshape((n, n, n))
        ligand_ED = ligand_ED.reshape((n, n, n))


        if self.mask_radius > 0:

            ligand_coords_box = (ligand_coords_original - ligand_center + self.grid_size) / self.spacing


            D, H, W = n, n, n
            Z_idx, Y_idx, X_idx = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing='ij')
            grid_indices = np.stack([Z_idx, Y_idx, X_idx], axis=-1)

            mask_radius_grids = self.mask_radius / self.spacing
            ligand_mask = np.zeros((D, H, W), dtype=bool)
            for atom_coord in ligand_coords_box:
                dist = np.linalg.norm(grid_indices - atom_coord, axis=-1)
                ligand_mask |= (dist <= mask_radius_grids)


            ligand_ED[~ligand_mask] = 0.0


            pocket_coords_box = (pocket_coords_original - ligand_center + self.grid_size) / self.spacing

            pocket_mask = np.zeros((D, H, W), dtype=bool)
            for atom_coord in pocket_coords_box:
                dist = np.linalg.norm(grid_indices - atom_coord, axis=-1)
                pocket_mask |= (dist <= mask_radius_grids)


            pocket_ED[~pocket_mask] = 0.0

            logger.debug(f"Applied {self.mask_radius} A atom mask: "
                        f"ligand_mask coverage={ligand_mask.sum()/ligand_mask.size*100:.1f}%, "
                        f"pocket_mask coverage={pocket_mask.sum()/pocket_mask.size*100:.1f}%")


        complex_ED = pocket_ED + ligand_ED


        ATOM_TYPE_MAP = {
            'H': 0,
            'C': 1,
            'N': 2,
            'O': 3,
            'S': 4,
            'P': 5,
            'F': 6,
        }


        atom_types_list = []
        for element in ligand_elements_original:
            if element in ATOM_TYPE_MAP:
                atom_type = ATOM_TYPE_MAP[element]
            else:
                atom_type = 7
            atom_types_list.append(atom_type)

        ligand_coords_abs = ligand_coords_original.astype(np.float32)
        ligand_atom_types = np.array(atom_types_list, dtype=np.int64)


        box_center = 24.0
        ligand_coords_relative = ligand_coords_abs - ligand_center + box_center


        ligand_coords_relative = ligand_coords_relative.astype(np.float16)

        logger.debug(f"Extracted {len(ligand_coords_relative)} ligand atoms with coords and types")


        result = {
            'pocket_ED': pocket_ED,
            'ligand_ED': ligand_ED,
            'complex_ED': complex_ED,
            'grid_coords': voxpoints,
            'ligand_coords': ligand_coords_relative,
            'ligand_atom_types': ligand_atom_types,
            'metadata': {
                'pdb_id': sample_info['pdb_id'],
                'pocket_id': sample_info['pocket_id'],
                'ligand_resname': sample_info['ligand_resname'],
                'ligand_chain': sample_info['ligand_chain'],
                'ligand_resnum': sample_info['ligand_resnum'],
                'ligand_center': sample_info['ligand_center'].tolist(),
                'n_heavy_atoms': sample_info.get('n_heavy_atoms', int(np.sum(ligand_atom_types > 0))),
                'grid_size': self.grid_size,
                'spacing': self.spacing,
                'resolution': self.resolution,
                'occupancy': self.occupancy,
                'mask_radius': self.mask_radius
            }
        }

        logger.info(f"Sample processed successfully: "
                   f"pocket_ED max={pocket_ED.max():.3f}, "
                   f"ligand_ED max={ligand_ED.max():.3f}")

        return result


def calculate_fcalc_from_file(cif_file: str, voxpoints: np.ndarray,
                              resolution: float = 2.0) -> np.ndarray:
    from iotbx.pdb import input as pdb_input
    from mmtbx.model import manager

    pdb_inp = pdb_input(file_name=cif_file)
    cif_model = manager(model_input=pdb_inp)

    config = {'resolution': resolution}
    calculator = EDCalculator(config)

    return calculator.calculate_fcalc(cif_model, voxpoints)
