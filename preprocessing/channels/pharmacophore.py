#!/usr/bin/env python3

import numpy as np
import logging
from scipy import ndimage
from Bio import PDB
from typing import Dict, List, Tuple, Set

logger = logging.getLogger(__name__)


class HydrophobicityCalculator:

    def __init__(self, config: Dict):
        self.config = config
        self.sigma = config['sigma']


        self.hydrophobic_atoms = set(config['hydrophobic_atoms'])


        self.exclude_polar_carbons = config.get('exclude_polar_carbons', {})

    def calculate(self, pocket_cif: str, grid_coords: np.ndarray,
                  spacing: float = 0.5) -> np.ndarray:

        coords = self._extract_hydrophobic_atoms(pocket_cif)

        logger.info("Found %d hydrophobic atoms", len(coords))


        hydro_grid = self._smear_atoms(coords, grid_coords, spacing)

        return hydro_grid

    def _extract_hydrophobic_atoms(self, cif_file: str) -> np.ndarray:
        parser = PDB.MMCIFParser(QUIET=True)
        structure = parser.get_structure('pocket', cif_file)

        coords_list = []

        for model in structure:
            for chain in model:
                for residue in chain:
                    resname = residue.get_resname()


                    exclude_atoms = self.exclude_polar_carbons.get(resname, [])

                    for atom in residue:
                        atom_name = atom.get_name()


                        if atom_name in self.hydrophobic_atoms:

                            if atom_name not in exclude_atoms:
                                coords_list.append(atom.get_coord())

        return np.array(coords_list) if coords_list else np.empty((0, 3))

    def _smear_atoms(self, atom_coords: np.ndarray, grid_coords: np.ndarray,
                    spacing: float) -> np.ndarray:
        if len(atom_coords) == 0:
            return np.zeros(grid_coords.shape[:3])

        grid_shape = grid_coords.shape[:3]
        grid_flat = grid_coords.reshape(-1, 3)
        atom_coords = np.asarray(atom_coords)
        value_dtype = np.result_type(grid_flat.dtype, atom_coords.dtype)
        if not np.issubdtype(value_dtype, np.floating):
            value_dtype = np.dtype(np.float64)
        grid_flat_values = np.empty(grid_flat.shape[0], dtype=value_dtype)
        for start in range(0, grid_flat.shape[0], 4096):
            stop = min(start + 4096, grid_flat.shape[0])
            diff = grid_flat[start:stop, np.newaxis, :] - atom_coords[np.newaxis, :, :]
            distances = np.linalg.norm(diff, axis=2)
            grid_flat_values[start:stop] = np.sum(
                np.exp(-distances**2 / (2 * self.sigma**2)), axis=1
            )
        return grid_flat_values.reshape(grid_shape)


class HBondDonorCalculator:

    def __init__(self, config: Dict):
        self.config = config
        self.sigma = config['sigma']


        self.donor_atoms = set(config['donor_atoms'])

    def calculate(self, pocket_cif: str, grid_coords: np.ndarray,
                  spacing: float = 0.5) -> np.ndarray:
        coords = self._extract_donor_atoms(pocket_cif)

        logger.info("Found %d hydrogen bond donor atoms", len(coords))

        donor_grid = self._smear_atoms(coords, grid_coords, spacing)

        return donor_grid

    def _extract_donor_atoms(self, cif_file: str) -> np.ndarray:
        parser = PDB.MMCIFParser(QUIET=True)
        structure = parser.get_structure('pocket', cif_file)

        coords_list = []

        for model in structure:
            for chain in model:
                for residue in chain:
                    for atom in residue:
                        atom_name = atom.get_name()

                        if atom_name in self.donor_atoms:
                            coords_list.append(atom.get_coord())

        return np.array(coords_list) if coords_list else np.empty((0, 3))

    def _smear_atoms(self, atom_coords: np.ndarray, grid_coords: np.ndarray,
                    spacing: float) -> np.ndarray:
        if len(atom_coords) == 0:
            return np.zeros(grid_coords.shape[:3])

        grid_shape = grid_coords.shape[:3]
        grid_flat = grid_coords.reshape(-1, 3)
        atom_coords = np.asarray(atom_coords)
        value_dtype = np.result_type(grid_flat.dtype, atom_coords.dtype)
        if not np.issubdtype(value_dtype, np.floating):
            value_dtype = np.dtype(np.float64)
        grid_flat_values = np.empty(grid_flat.shape[0], dtype=value_dtype)
        for start in range(0, grid_flat.shape[0], 4096):
            stop = min(start + 4096, grid_flat.shape[0])
            diff = grid_flat[start:stop, np.newaxis, :] - atom_coords[np.newaxis, :, :]
            distances = np.linalg.norm(diff, axis=2)
            grid_flat_values[start:stop] = np.sum(
                np.exp(-distances**2 / (2 * self.sigma**2)), axis=1
            )
        return grid_flat_values.reshape(grid_shape)


class HBondAcceptorCalculator:

    def __init__(self, config: Dict):
        self.config = config
        self.sigma = config['sigma']


        self.acceptor_atoms = set(config['acceptor_atoms'])

    def calculate(self, pocket_cif: str, grid_coords: np.ndarray,
                  spacing: float = 0.5) -> np.ndarray:
        coords = self._extract_acceptor_atoms(pocket_cif)

        logger.info("Found %d hydrogen bond acceptor atoms", len(coords))

        acceptor_grid = self._smear_atoms(coords, grid_coords, spacing)

        return acceptor_grid

    def _extract_acceptor_atoms(self, cif_file: str) -> np.ndarray:
        parser = PDB.MMCIFParser(QUIET=True)
        structure = parser.get_structure('pocket', cif_file)

        coords_list = []

        for model in structure:
            for chain in model:
                for residue in chain:
                    for atom in residue:
                        atom_name = atom.get_name()

                        if atom_name in self.acceptor_atoms:
                            coords_list.append(atom.get_coord())

        return np.array(coords_list) if coords_list else np.empty((0, 3))

    def _smear_atoms(self, atom_coords: np.ndarray, grid_coords: np.ndarray,
                    spacing: float) -> np.ndarray:
        if len(atom_coords) == 0:
            return np.zeros(grid_coords.shape[:3])

        grid_shape = grid_coords.shape[:3]
        grid_flat = grid_coords.reshape(-1, 3)
        atom_coords = np.asarray(atom_coords)
        value_dtype = np.result_type(grid_flat.dtype, atom_coords.dtype)
        if not np.issubdtype(value_dtype, np.floating):
            value_dtype = np.dtype(np.float64)
        grid_flat_values = np.empty(grid_flat.shape[0], dtype=value_dtype)
        for start in range(0, grid_flat.shape[0], 4096):
            stop = min(start + 4096, grid_flat.shape[0])
            diff = grid_flat[start:stop, np.newaxis, :] - atom_coords[np.newaxis, :, :]
            distances = np.linalg.norm(diff, axis=2)
            grid_flat_values[start:stop] = np.sum(
                np.exp(-distances**2 / (2 * self.sigma**2)), axis=1
            )
        return grid_flat_values.reshape(grid_shape)
