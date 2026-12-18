#!/usr/bin/env python3

import numpy as np
import subprocess
import tempfile
import logging
from pathlib import Path
from typing import Dict, Tuple, Optional
from Bio import PDB

logger = logging.getLogger(__name__)


UNITED_ATOM_CHARGES = {

    ('*', 'N'): -0.15,
    ('*', 'CA'): 0.10,
    ('*', 'C'): 0.60,
    ('*', 'O'): -0.57,


    ('LYS', 'NZ'): 1.0,
    ('ARG', 'NH1'): 0.33,
    ('ARG', 'NH2'): 0.33,
    ('ARG', 'NE'): 0.33,
    ('ARG', 'CZ'): 0.64,

    ('ASP', 'OD1'): -0.5,
    ('ASP', 'OD2'): -0.5,
    ('ASP', 'CG'): 0.75,

    ('GLU', 'OE1'): -0.5,
    ('GLU', 'OE2'): -0.5,
    ('GLU', 'CD'): 0.75,


    ('SER', 'OG'): -0.55,
    ('THR', 'OG1'): -0.55,
    ('TYR', 'OH'): -0.54,
    ('CYS', 'SG'): -0.23,

    ('ASN', 'OD1'): -0.51,
    ('ASN', 'ND2'): -0.62,
    ('GLN', 'OE1'): -0.51,
    ('GLN', 'NE2'): -0.62,


    ('HIS', 'ND1'): 0.10,
    ('HIS', 'NE2'): 0.10,
    ('HIS', 'CE1'): 0.25,
    ('HIS', 'CD2'): 0.10,


    ('TRP', 'NE1'): -0.31,


    ('MET', 'SD'): -0.27,


    ('*', 'CB'): 0.0,
    ('*', 'CG'): 0.0,
    ('*', 'CG1'): 0.0,
    ('*', 'CG2'): 0.0,
    ('*', 'CD'): 0.0,
    ('*', 'CD1'): 0.0,
    ('*', 'CD2'): 0.0,
    ('*', 'CE'): 0.0,
    ('*', 'CE1'): 0.0,
    ('*', 'CE2'): 0.0,
    ('*', 'CZ'): 0.0,
}


class ESPCalculator:

    def __init__(self, config: Dict):
        self.config = config
        self.method = config.get('method', 'reduce')


        self.ke = config['coulomb']['ke']
        self.dielectric = config['coulomb']['dielectric']
        self.cutoff = config['coulomb']['cutoff']


        self.norm_method = config['normalization']['method']
        self.scale_factor = config['normalization'].get('scale_factor', 5.0)
        self.clip_range = config['normalization'].get('clip_range', [-10, 10])


        if self.method == 'reduce':
            self.reduce_cmd = config['reduce']['command']
            self.reduce_flags = config['reduce']['flags']

    def calculate(self, pocket_cif: str, grid_coords: np.ndarray,
                  metadata: Dict) -> np.ndarray:

        if self.method == 'reduce':
            coords, charges = self._load_structure_with_reduce(pocket_cif)
        elif self.method == 'united_atom':
            coords, charges = self._load_structure_united_atom(pocket_cif)
        else:
            raise ValueError(f"Unknown ESP method: {self.method}")

        logger.info(f"Loaded {len(coords)} atoms with charges")


        esp_grid = self._calculate_esp_grid(coords, charges, grid_coords)


        if self.norm_method != 'none':
            esp_grid = self._normalize(esp_grid)

        return esp_grid

    def _load_structure_with_reduce(self, cif_file: str) -> Tuple[np.ndarray, np.ndarray]:

        try:
            subprocess.run([self.reduce_cmd, '-Version'],
                          capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            logger.warning("reduce not found, falling back to united_atom method")
            return self._load_structure_united_atom(cif_file)


        with tempfile.NamedTemporaryFile(mode='w', suffix='.pdb', delete=False) as tmp_pdb:
            tmp_pdb_path = tmp_pdb.name
            self._convert_cif_to_pdb(cif_file, tmp_pdb_path)

        try:

            result = subprocess.run(
                f"{self.reduce_cmd} {self.reduce_flags} {tmp_pdb_path}",
                shell=True,
                capture_output=True,
                text=True,
                check=True
            )

            hydrogenated_pdb = result.stdout


            coords, charges = self._parse_pdb_with_charges(hydrogenated_pdb)

            return coords, charges

        finally:
            Path(tmp_pdb_path).unlink(missing_ok=True)

    def _load_structure_united_atom(self, cif_file: str) -> Tuple[np.ndarray, np.ndarray]:
        parser = PDB.MMCIFParser(QUIET=True)
        structure = parser.get_structure('pocket', cif_file)

        coords_list = []
        charges_list = []

        for model in structure:
            for chain in model:
                for residue in chain:
                    resname = residue.get_resname()

                    for atom in residue:
                        atom_name = atom.get_name()
                        coord = atom.get_coord()


                        charge = self._get_united_atom_charge(resname, atom_name)

                        coords_list.append(coord)
                        charges_list.append(charge)

        coords = np.array(coords_list)
        charges = np.array(charges_list)

        return coords, charges

    def _get_united_atom_charge(self, resname: str, atom_name: str) -> float:

        charge = UNITED_ATOM_CHARGES.get((resname, atom_name))
        if charge is not None:
            return charge


        charge = UNITED_ATOM_CHARGES.get(('*', atom_name))
        if charge is not None:
            return charge


        return 0.0

    def _calculate_esp_grid(self, coords: np.ndarray, charges: np.ndarray,
                           grid_coords: np.ndarray) -> np.ndarray:
        grid_shape = grid_coords.shape[:3]
        grid_flat = grid_coords.reshape(-1, 3)
        coords = np.asarray(coords)
        charges = np.asarray(charges)
        esp_flat = np.empty(
            grid_flat.shape[0],
            dtype=np.result_type(grid_flat, coords, charges, np.float64),
        )
        # Preserve the original Coulomb formula and cutoff while bounding memory.
        chunk_size = 4096
        for start in range(0, grid_flat.shape[0], chunk_size):
            stop = min(start + chunk_size, grid_flat.shape[0])
            diff = grid_flat[start:stop, np.newaxis, :] - coords[np.newaxis, :, :]
            distances = np.linalg.norm(diff, axis=2)
            distances = np.maximum(distances, 0.5)
            distances = np.where(distances <= self.cutoff, distances, np.inf)
            esp_flat[start:stop] = np.sum(
                self.ke * charges[np.newaxis, :] / (self.dielectric * distances), axis=1
            )
        return esp_flat.reshape(grid_shape)

    def _normalize(self, esp_grid: np.ndarray) -> np.ndarray:
        if self.norm_method == 'tanh':
            return np.tanh(esp_grid / self.scale_factor)

        elif self.norm_method == 'clip':
            vmin, vmax = self.clip_range
            return np.clip(esp_grid, vmin, vmax)

        else:

            return esp_grid

    def _convert_cif_to_pdb(self, cif_file: str, pdb_file: str) -> None:
        parser = PDB.MMCIFParser(QUIET=True)
        structure = parser.get_structure('pocket', cif_file)

        io = PDB.PDBIO()
        io.set_structure(structure)
        io.save(pdb_file)

    def _parse_pdb_with_charges(self, pdb_content: str) -> Tuple[np.ndarray, np.ndarray]:


        raise NotImplementedError(
            "Amber charge assignment not yet implemented. "
            "Please use 'united_atom' method instead."
        )
