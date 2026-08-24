#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

RELEASE_ROOT = Path(__file__).resolve().parents[2]
PREPROCESSING_ED = RELEASE_ROOT / "preprocessing" / "ed"
if str(PREPROCESSING_ED) not in sys.path:
    sys.path.insert(0, str(PREPROCESSING_ED))

from ed_calculator import EDCalculator, create_artificial_cell
from iotbx.pdb import input as pdb_input
from mmtbx.model import manager


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a ligand-only ED grid from a single 3D SDF.")
    parser.add_argument("--input-sdf", type=Path, required=True, help="Input ligand SDF with a 3D conformer.")
    parser.add_argument("--output-dir", type=Path, help="Output directory. Defaults to <input_stem>_ligand_ed.")
    parser.add_argument("--grid-size", type=float, default=12.0, help="Half box size in angstrom.")
    parser.add_argument("--spacing", type=float, default=0.5, help="Grid spacing in angstrom.")
    parser.add_argument("--resolution", type=float, default=2.0, help="Fcalc d_min in angstrom.")
    parser.add_argument("--mask-radius", type=float, default=2.5, help="Atom mask radius in angstrom.")
    parser.add_argument("--visual-threshold", type=float, default=0.1, help="Density threshold for ligand_ED.pdb.")
    return parser.parse_args()


def load_single_mol(path: Path) -> Chem.Mol:
    supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
    mol = supplier[0] if supplier is not None and len(supplier) > 0 else None
    if mol is None:
        raise ValueError(f"Failed to load SDF: {path}")
    if mol.GetNumConformers() == 0:
        raise ValueError(f"SDF has no conformer: {path}")
    return mol


def build_cctbx_model_from_rdkit(mol: Chem.Mol):
    pdb_block = Chem.MolToPDBBlock(mol)
    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False, encoding="utf-8") as handle:
        handle.write(pdb_block)
        pdb_path = handle.name
    try:
        return manager(model_input=pdb_input(file_name=str(pdb_path)))
    finally:
        Path(pdb_path).unlink(missing_ok=True)


def write_rdkit_sdf(mol: Chem.Mol, output_path: Path) -> None:
    writer = Chem.SDWriter(str(output_path))
    try:
        writer.write(Chem.Mol(mol))
    finally:
        writer.close()


def save_arrays(output_dir: Path, arrays: dict[str, np.ndarray]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, value in arrays.items():
        if value.dtype in (np.float32, np.float64):
            value = value.astype(np.float16)
        np.save(output_dir / f"{name}.npy", value)


def apply_atom_mask(ed: np.ndarray, coords: np.ndarray, center: np.ndarray, grid_size: float, spacing: float, mask_radius: float) -> np.ndarray:
    if mask_radius <= 0:
        return ed
    n = ed.shape[0]
    coords_box = (coords - center + grid_size) / spacing
    z_idx, y_idx, x_idx = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    grid_indices = np.stack([z_idx, y_idx, x_idx], axis=-1)
    mask = np.zeros_like(ed, dtype=bool)
    mask_radius_grids = float(mask_radius) / float(spacing)
    for atom_coord in coords_box:
        dist = np.linalg.norm(grid_indices - atom_coord, axis=-1)
        mask |= dist <= mask_radius_grids
    masked = ed.copy()
    masked[~mask] = 0.0
    return masked


def write_ed_pseudoatom_pdb(ed: np.ndarray, grid_coords: np.ndarray, output_path: Path, threshold: float) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    values = ed.reshape(-1)
    coords = grid_coords.reshape(-1, 3)
    selected = np.where(values > threshold)[0]
    with open(output_path, "w", encoding="utf-8") as handle:
        for serial, index in enumerate(selected, 1):
            x, y, z = coords[index]
            bfactor = min(float(values[index]), 999.99)
            handle.write(f"HETATM{serial:5d}  C   ED  A   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00{bfactor:6.2f}           C\n")
        handle.write("END\n")


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    args = parse_args()
    input_sdf = args.input_sdf.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else input_sdf.with_name(f"{input_sdf.stem}_ligand_ed")
    structures_dir = output_dir / "structures"
    ed_arrays_dir = output_dir / "ed_arrays"
    ed_visual_dir = output_dir / "ed_visual"
    structures_dir.mkdir(parents=True, exist_ok=True)
    ed_arrays_dir.mkdir(parents=True, exist_ok=True)
    ed_visual_dir.mkdir(parents=True, exist_ok=True)

    mol = load_single_mol(input_sdf)
    mol_noh = Chem.RemoveAllHs(Chem.Mol(mol), sanitize=True)
    if mol_noh.GetNumAtoms() == 0:
        raise ValueError(f"No heavy atoms remained after removing hydrogens: {input_sdf}")

    conf = mol_noh.GetConformer()
    coords = np.asarray(conf.GetPositions(), dtype=np.float32)
    ligand_center = coords.mean(axis=0).astype(np.float32)
    ligand_model_for_cif = build_cctbx_model_from_rdkit(mol_noh)
    ligand_model_for_ed = build_cctbx_model_from_rdkit(mol_noh)
    ligand_model_for_ed, shift = create_artificial_cell(ligand_model_for_ed, padding=15.0, return_shift=True)

    calc = EDCalculator(
        {
            "grid_size": float(args.grid_size),
            "spacing": float(args.spacing),
            "resolution": float(args.resolution),
            "mask_radius": float(args.mask_radius),
        }
    )
    grid_coords = calc.generate_grid(ligand_center).astype(np.float32)
    n_voxels = int(round((2.0 * float(args.grid_size)) / float(args.spacing)))
    ligand_ed = calc.calculate_fcalc(ligand_model_for_ed, grid_coords.astype(np.float64) + shift).reshape(n_voxels, n_voxels, n_voxels)
    ligand_ed = apply_atom_mask(ligand_ed, coords, ligand_center, float(args.grid_size), float(args.spacing), float(args.mask_radius)).astype(np.float32)

    save_arrays(ed_arrays_dir, {"ligand_ED": ligand_ed, "grid_coords": grid_coords})
    ligand_model_for_cif.get_hierarchy().write_mmcif_file(str(structures_dir / "ligand.cif"))
    write_rdkit_sdf(mol_noh, structures_dir / "ligand.sdf")
    write_ed_pseudoatom_pdb(ligand_ed, grid_coords, ed_visual_dir / "ligand_ED.pdb", threshold=float(args.visual_threshold))

    metadata = {
        "source_sdf": str(input_sdf),
        "output_dir": str(output_dir),
        "ligand_center": ligand_center.tolist(),
        "grid_size": float(args.grid_size),
        "spacing": float(args.spacing),
        "resolution": float(args.resolution),
        "mask_radius": float(args.mask_radius),
        "original_atom_count": int(mol.GetNumAtoms()),
        "heavy_atom_count": int(mol_noh.GetNumAtoms()),
        "removed_h_count": int(mol.GetNumAtoms() - mol_noh.GetNumAtoms()),
        "ligand_ed_stats": {
            "shape": list(ligand_ed.shape),
            "mean": float(np.mean(ligand_ed)),
            "std": float(np.std(ligand_ed)),
            "max": float(np.max(ligand_ed)),
            "min": float(np.min(ligand_ed)),
            "nonzero_points": int(np.count_nonzero(ligand_ed > 0)),
        },
    }
    with open(output_dir / "metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
