#!/usr/bin/env python3
import argparse
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import yaml
from rdkit import Chem

from ed_calculator import EDCalculator, create_artificial_cell


logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare a protein pocket for Stage2 generation.")
    parser.add_argument("--protein", required=True, help="Protein structure file in PDB or mmCIF format.")
    parser.add_argument("--output", required=True, help="Processed output root.")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yml")), help="ED configuration file.")
    parser.add_argument("--sample-id", default=None, help="Output sample id. Defaults to the protein file stem.")
    parser.add_argument("--pocket-id", type=int, default=0)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--center", nargs=3, type=float, metavar=("X", "Y", "Z"), help="Pocket center in protein coordinates.")
    group.add_argument("--ligand-sdf", help="Reference ligand SDF used only to derive the pocket center.")
    parser.add_argument("--pocket-cutoff", type=float, default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def sanitize_id(value):
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())
    text = text.strip("._-")
    return text.lower() or "sample"


def load_model(structure_file):
    from iotbx.pdb import input as pdb_input
    from mmtbx.model import manager

    pdb_inp = pdb_input(file_name=str(structure_file))
    try:
        return manager(model_input=pdb_inp)
    except Exception:
        hierarchy = pdb_inp.construct_hierarchy()
        return manager(pdb_hierarchy=hierarchy, crystal_symmetry=pdb_inp.crystal_symmetry())


def center_from_sdf(path):
    supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)
    mol = next((candidate for candidate in supplier if candidate is not None), None)
    if mol is None:
        raise ValueError(f"Could not read ligand SDF: {path}")
    if mol.GetNumConformers() == 0:
        raise ValueError(f"Ligand SDF has no 3D conformer: {path}")
    conformer = mol.GetConformer()
    coords = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        pos = conformer.GetAtomPosition(atom.GetIdx())
        coords.append([pos.x, pos.y, pos.z])
    if not coords:
        for atom in mol.GetAtoms():
            pos = conformer.GetAtomPosition(atom.GetIdx())
            coords.append([pos.x, pos.y, pos.z])
    if not coords:
        raise ValueError(f"Ligand SDF has no atoms: {path}")
    return np.asarray(coords, dtype=np.float64).mean(axis=0)


def write_arrays(output_dir, result):
    ed_arrays_dir = output_dir / "ed_arrays"
    ed_arrays_dir.mkdir(parents=True, exist_ok=True)
    for name, value in result.items():
        if isinstance(value, np.ndarray) and value.dtype in (np.float32, np.float64):
            value = value.astype(np.float16)
        np.save(ed_arrays_dir / f"{name}.npy", value)


def calculate_pocket_ed(calculator, cif_model, center, pocket_cutoff):
    pocket_model = calculator.select_pocket_residues(cif_model, center, cutoff=float(pocket_cutoff))
    if pocket_model.get_number_of_atoms() <= 0:
        raise ValueError("No protein pocket atoms found around the requested center.")
    pocket_coords = np.asarray([atom.xyz for atom in pocket_model.get_hierarchy().atoms()], dtype=np.float64)
    voxpoints = calculator.generate_grid(center)
    local_model, shift = create_artificial_cell(pocket_model, padding=15.0, return_shift=True)
    n = int(calculator.grid_size * 2 / calculator.spacing)
    pocket_ed = calculator.calculate_fcalc(local_model, voxpoints + shift).reshape((n, n, n))
    if float(calculator.mask_radius) > 0.0:
        coords_box = (pocket_coords - center + calculator.grid_size) / calculator.spacing
        x_idx, y_idx, z_idx = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
        grid_indices = np.stack([x_idx, y_idx, z_idx], axis=-1)
        mask = np.zeros((n, n, n), dtype=bool)
        radius = float(calculator.mask_radius) / float(calculator.spacing)
        for coord in coords_box:
            mask |= np.linalg.norm(grid_indices - coord, axis=-1) <= radius
        pocket_ed[~mask] = 0.0
    return pocket_model, voxpoints, pocket_ed.astype(np.float32)


def grid_stats(array):
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "nonzero_ratio": float(np.count_nonzero(array > 0.0) / array.size),
    }


def main():
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s: %(message)s")
    protein = Path(args.protein).resolve()
    if not protein.is_file():
        raise FileNotFoundError(f"Protein file not found: {protein}")
    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    calculator = EDCalculator(config.get("ed_calculation", {}))
    sample_id = sanitize_id(args.sample_id or protein.stem)
    output_dir = Path(args.output).resolve() / sample_id / f"pocket_{int(args.pocket_id)}"
    output_dir.mkdir(parents=True, exist_ok=True)
    center_source = "xyz"
    if args.center is not None:
        center = np.asarray(args.center, dtype=np.float64)
    else:
        center = center_from_sdf(Path(args.ligand_sdf).resolve())
        center_source = "ligand_sdf"
    pocket_cutoff = float(args.pocket_cutoff if args.pocket_cutoff is not None else calculator.grid_size + 3.0)
    cif_model = load_model(protein)
    pocket_model, grid_coords, pocket_ed = calculate_pocket_ed(calculator, cif_model, center, pocket_cutoff)
    structures_dir = output_dir / "structures"
    structures_dir.mkdir(parents=True, exist_ok=True)
    pocket_h = pocket_model.get_hierarchy().deep_copy()
    for m in pocket_h.models():
        for ch in m.chains():
            for rg in ch.residue_groups():
                for ag in rg.atom_groups():
                    ag.altloc = ""
                    for atom in ag.atoms():
                        atom.occ = 1.0
    pocket_h.write_mmcif_file(str(structures_dir / "pocket.cif"))
    write_arrays(
        output_dir,
        {
            "pocket_ED": pocket_ed,
            "grid_coords": grid_coords,
            "complex_ED": pocket_ed.copy(),
        },
    )
    metadata = {
        "pdb_id": sample_id,
        "pocket_id": int(args.pocket_id),
        "source_protein": str(protein),
        "center_source": center_source,
        "ligand_sdf": str(Path(args.ligand_sdf).resolve()) if args.ligand_sdf else None,
        "pocket_center": [float(x) for x in center.tolist()],
        "ligand_center": [float(x) for x in center.tolist()],
        "pocket_cutoff": float(pocket_cutoff),
        "pocket_atoms": int(pocket_model.get_number_of_atoms()),
        "grid_size": float(calculator.grid_size),
        "spacing": float(calculator.spacing),
        "resolution": float(calculator.resolution),
        "occupancy": float(calculator.occupancy),
        "mask_radius": float(calculator.mask_radius),
        "ed_stats": {"pocket_ED": grid_stats(pocket_ed)},
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    summary = {"sample_id": sample_id, "pocket_id": int(args.pocket_id), "sample_dir": str(output_dir), "metadata": metadata}
    (output_dir / "protein_pocket_inputs.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"sample_dir": str(output_dir), "pocket_ED": str(output_dir / "ed_arrays" / "pocket_ED.npy")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
