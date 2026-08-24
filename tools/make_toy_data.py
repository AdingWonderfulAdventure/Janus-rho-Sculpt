#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml
from rdkit import Chem, RDLogger


GRID_SHAPE = (48, 48, 48)
GRID_SPACING = (0.5, 0.5, 0.5)
GRID_ORIGIN = (-11.75, -11.75, -11.75)
ATOM_MAP = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
ATOM_WEIGHTS = {
    "C": 6.0,
    "N": 7.0,
    "O": 8.0,
    "F": 9.0,
    "P": 15.0,
    "S": 16.0,
    "Cl": 17.0,
    "Br": 35.0,
    "I": 53.0,
}
STAGE2_REQUIRED_ARRAYS = [
    "pocket_ED.npy",
    "pocket_ESP.npy",
    "pocket_Hydro.npy",
    "pocket_HBondDonor.npy",
    "pocket_HBondAcceptor.npy",
    "ligand_ED.npy",
]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def relpath(path: Path, start: Path) -> str:
    resolved = path.resolve()
    start_resolved = start.resolve()
    if resolved.is_relative_to(start_resolved):
        return resolved.relative_to(start_resolved).as_posix()
    return str(resolved)


def relpath_with_parent(path: Path, start: Path) -> str:
    return Path(os.path.relpath(path.resolve(), start.resolve())).as_posix()


def grid_coordinates() -> np.ndarray:
    axes = [
        GRID_ORIGIN[i] + np.arange(GRID_SHAPE[i], dtype=np.float32) * GRID_SPACING[i]
        for i in range(3)
    ]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def density_from_atoms(coords: np.ndarray, symbols: list[str], sigma: float = 0.55) -> np.ndarray:
    grid = grid_coordinates()
    density = np.zeros(GRID_SHAPE, dtype=np.float32)
    for coord, symbol in zip(coords, symbols):
        diff = grid - coord.reshape(1, 1, 1, 3)
        r2 = np.sum(diff * diff, axis=-1)
        weight = ATOM_WEIGHTS.get(symbol, 6.0)
        density += weight * np.exp(-0.5 * r2 / (sigma * sigma)).astype(np.float32)
    return density.astype(np.float32)


def iter_chembl_sdfs(source_dir: Path):
    yield from sorted(source_dir.glob("CHEMBL*/ligand.sdf"))
    yield from sorted(source_dir.glob("CHEMBL*/structures/ligand.sdf"))


def load_valid_source_mol(sdf_path: Path) -> Chem.Mol | None:
    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=True)
    mol = supplier[0] if supplier is not None and len(supplier) else None
    if mol is None or mol.GetNumConformers() == 0 or mol.GetNumAtoms() == 0:
        return None
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    if any(symbol not in ATOM_MAP for symbol in symbols):
        return None
    if mol.GetNumBonds() == 0:
        return None
    return mol


def write_source_sdfs(sdf_dir: Path, source_dir: Path, n_samples: int) -> list[Path]:
    if not source_dir.is_absolute():
        source_dir = (repo_root() / source_dir).resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"SDF source directory not found: {source_dir}")
    sdf_dir.mkdir(parents=True, exist_ok=True)
    sdf_paths = []
    seen = set()
    for sdf_path in iter_chembl_sdfs(source_dir):
        source_id = sdf_path.parents[1].name if sdf_path.parent.name == "structures" else sdf_path.parent.name
        if source_id in seen:
            continue
        mol = load_valid_source_mol(sdf_path)
        if mol is None:
            continue
        seen.add(source_id)
        idx = len(sdf_paths)
        mol = Chem.Mol(mol)
        for prop in list(mol.GetPropNames(includePrivate=True, includeComputed=True)):
            mol.ClearProp(prop)
        mol.SetProp("_Name", f"toy_{idx:03d}")
        mol.SetProp("source_id", source_id)
        mol.SetProp("smiles", Chem.MolToSmiles(mol))
        sdf_path = sdf_dir / f"toy_{idx:03d}.sdf"
        writer = Chem.SDWriter(str(sdf_path))
        try:
            writer.write(mol)
        finally:
            writer.close()
        sdf_paths.append(sdf_path)
        if len(sdf_paths) >= n_samples:
            break
    if len(sdf_paths) < n_samples:
        raise FileNotFoundError(f"Found only {len(sdf_paths)} valid SDF molecules under {source_dir}")
    return sdf_paths


def load_sdf_record(sdf_path: Path) -> dict:
    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=True)
    mol = supplier[0] if supplier is not None and len(supplier) else None
    if mol is None or mol.GetNumConformers() == 0:
        raise ValueError(f"Failed to load 3D SDF: {sdf_path}")
    conf = mol.GetConformer()
    coords = np.asarray(conf.GetPositions(), dtype=np.float32)
    coords = coords - coords.mean(axis=0, keepdims=True)
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    atom_type_idx = np.asarray([ATOM_MAP.index(symbol) for symbol in symbols], dtype=np.int64)
    charges = np.asarray(
        [max(-1, min(1, int(atom.GetFormalCharge()))) for atom in mol.GetAtoms()],
        dtype=np.int64,
    )
    bond_pairs = []
    bond_types = []
    for bond in mol.GetBonds():
        bond_pairs.append([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])
        btype = bond.GetBondType()
        if btype == Chem.BondType.DOUBLE:
            label = 2
        elif btype == Chem.BondType.TRIPLE:
            label = 3
        else:
            label = 1
        bond_types.append(label)
    if not bond_pairs:
        raise ValueError(f"Toy molecule has no bonds: {sdf_path}")
    return {
        "sample_id": sdf_path.stem,
        "sdf_path": sdf_path,
        "smiles": mol.GetProp("smiles") if mol.HasProp("smiles") else Chem.MolToSmiles(mol),
        "coords": coords.astype(np.float32),
        "symbols": symbols,
        "atom_type_idx": atom_type_idx,
        "charges": charges,
        "bond_idxs": np.asarray(bond_pairs, dtype=np.int64),
        "bond_types": np.asarray(bond_types, dtype=np.int64),
    }


def write_stage1_sample(sample_dir: Path, density: np.ndarray, coords: np.ndarray, atom_type_idx: np.ndarray, sdf_path: Path) -> None:
    ed_dir = sample_dir / "ed_arrays"
    structures_dir = sample_dir / "structures"
    ed_dir.mkdir(parents=True, exist_ok=True)
    structures_dir.mkdir(parents=True, exist_ok=True)
    np.save(ed_dir / "cctbx_ED.npy", density)
    np.save(ed_dir / "ligand_coords.npy", coords + np.array([24.0, 24.0, 24.0], dtype=np.float32))
    np.save(ed_dir / "ligand_atom_types.npy", atom_type_idx.astype(np.int64))
    shutil.copy2(sdf_path, structures_dir / "ligand.sdf")


def build_stage3_split(records: list[dict], split_name: str, processed_dir: Path, stage3_root: Path) -> None:
    positions = []
    atom_types = []
    atom_charges = []
    bond_types = []
    bond_idxs = []
    node_ranges = []
    edge_ranges = []
    smiles = []
    ed_paths = []

    node_cursor = 0
    edge_cursor = 0
    for record in records:
        coords = record["coords"]
        atom_idx = record["atom_type_idx"]
        n_atoms = int(coords.shape[0])
        one_hot = np.zeros((n_atoms, len(ATOM_MAP)), dtype=np.float32)
        one_hot[np.arange(n_atoms), atom_idx] = 1.0

        positions.append(torch.from_numpy(coords))
        atom_types.append(torch.from_numpy(one_hot))
        atom_charges.append(torch.from_numpy(record["charges"]))
        bond_idxs.append(torch.from_numpy(record["bond_idxs"]))
        bond_types.append(torch.from_numpy(record["bond_types"]))
        node_ranges.append([node_cursor, node_cursor + n_atoms])
        edge_ranges.append([edge_cursor, edge_cursor + int(record["bond_idxs"].shape[0])])
        node_cursor += n_atoms
        edge_cursor += int(record["bond_idxs"].shape[0])
        smiles.append(record["smiles"])
        ed_paths.append(relpath_with_parent(record["stage3_ed_path"], stage3_root))

    data = {
        "smiles": smiles,
        "positions": torch.cat(positions, dim=0),
        "atom_types": torch.cat(atom_types, dim=0),
        "atom_charges": torch.cat(atom_charges, dim=0),
        "bond_types": torch.cat(bond_types, dim=0),
        "bond_idxs": torch.cat(bond_idxs, dim=0),
        "node_idx_array": torch.tensor(node_ranges, dtype=torch.long),
        "edge_idx_array": torch.tensor(edge_ranges, dtype=torch.long),
    }
    torch.save(data, processed_dir / f"{split_name}_data_processed.pt")
    (processed_dir / f"{split_name}_data_ed_paths.txt").write_text("\n".join(ed_paths) + "\n", encoding="utf-8")


def write_stage3_grid_meta(processed_dir: Path) -> None:
    grid_meta = {
        "grid_shape": list(GRID_SHAPE),
        "grid_spacing_xyz": list(GRID_SPACING),
        "grid_origin_local_xyz": list(GRID_ORIGIN),
        "coordinate_frame": "heavy_atom_world_coords_minus_ligand_center_world_xyz",
    }
    (processed_dir / "grid_meta.json").write_text(json.dumps(grid_meta, indent=2) + "\n", encoding="utf-8")


def has_stage2_arrays(sample_dir: Path) -> bool:
    ed_dir = sample_dir / "ed_arrays"
    return all((ed_dir / name).is_file() for name in STAGE2_REQUIRED_ARRAYS)


def collect_stage2_samples(source_dir: Path, n_samples: int, seed: int) -> list[Path]:
    samples = []
    for ed_dir in sorted(source_dir.glob("*/pocket_*/ed_arrays")):
        sample_dir = ed_dir.parent
        if has_stage2_arrays(sample_dir):
            samples.append(sample_dir)
    if len(samples) < n_samples:
        raise FileNotFoundError(f"Found {len(samples)} Stage2 samples with required arrays under {source_dir}")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(samples), size=n_samples, replace=False)
    return [samples[int(idx)] for idx in chosen]


def copy_stage2_toy(output_dir: Path, source_dir: Path, n_samples: int, seed: int) -> dict | None:
    if not source_dir.is_absolute():
        source_dir = (repo_root() / source_dir).resolve()
    if not source_dir.is_dir():
        return None
    samples = collect_stage2_samples(source_dir, n_samples, seed)
    stage2_dir = output_dir / "stage2"
    sample_root = stage2_dir / "samples"
    train_lines = []
    val_lines = []
    copied = []
    split_idx = min(max(1, int(round(n_samples * 0.8))), n_samples - 1)
    for idx, source_sample in enumerate(samples):
        sample_id = f"sample_{idx:03d}"
        target_sample = sample_root / sample_id
        target_ed = target_sample / "ed_arrays"
        target_ed.mkdir(parents=True, exist_ok=True)
        for name in STAGE2_REQUIRED_ARRAYS:
            shutil.copy2(source_sample / "ed_arrays" / name, target_ed / name)
        line = f"samples/{sample_id}"
        if idx < split_idx:
            train_lines.append(line)
        else:
            val_lines.append(line)
        copied.append({"sample_id": sample_id, "source_case": "/".join(source_sample.parts[-2:])})
    (stage2_dir / "train_paths.txt").write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    (stage2_dir / "val_paths.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")
    return {
        "sample_count": len(samples),
        "train_samples": len(train_lines),
        "val_samples": len(val_lines),
        "samples": copied,
    }


def write_configs(
    output_dir: Path,
    stage1_train_list: Path,
    stage1_val_list: Path,
    stage3_processed: Path,
    stage2_available: bool,
) -> None:
    root = repo_root()
    stage1_root = root / "stage1"
    stage2_root = root / "stage2"
    stage3_root = root / "stage3"

    with (stage1_root / "configs" / "stage1.yml").open("r", encoding="utf-8") as handle:
        stage1_cfg = yaml.safe_load(handle)
    stage1_cfg["data"].update(
        {
            "edbench_list": relpath_with_parent(stage1_train_list, stage1_root),
            "val_list": relpath_with_parent(stage1_val_list, stage1_root),
            "batch_size": 2,
            "num_workers": 0,
            "val_split": 0.0,
            "use_aux": False,
        }
    )
    stage1_cfg["training"].update(
        {
            "output_dir": "runs/toy_stage1",
            "exp_name": "toy",
            "epochs": 1,
            "device": "cpu",
            "so3_aug_prob": 0.0,
        }
    )
    stage1_cfg["mcmc"].update({"buffer_size": 16, "num_steps": 1})
    stage1_config_dir = output_dir / "stage1" / "configs"
    stage1_config_dir.mkdir(parents=True, exist_ok=True)
    with (stage1_config_dir / "stage1_toy.yml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(stage1_cfg, handle, sort_keys=False)

    if stage2_available:
        with (stage2_root / "configs" / "stage2.yml").open("r", encoding="utf-8") as handle:
            stage2_cfg = yaml.safe_load(handle)
        stage2_cfg["data"].update({"data_dir": relpath_with_parent(output_dir / "stage2", stage2_root), "batch_size": 2, "num_workers": 0})
        stage2_cfg["training"].update(
            {
                "save_dir": "runs/toy_stage2",
                "exp_name": "toy",
                "batch_size": 2,
                "epochs": 1,
                "num_workers": 0,
                "so3_aug_prob": 0.0,
                "ema_decay": 0.0,
                "warmup_steps": 0,
            }
        )
        stage2_cfg["model"].update(
            {
                "use_ema": False,
                "pocket_feat_channels": 32,
                "dim": 64,
                "depth": 1,
                "heads": 4,
                "time_emb_dim": 32,
                "pocket_emb_dim": 64,
                "cond_emb_dim": 64,
                "cross_attn_layers": 1,
                "rel_pos_num_rbf": 8,
            }
        )
        stage2_config_dir = output_dir / "stage2" / "configs"
        stage2_config_dir.mkdir(parents=True, exist_ok=True)
        with (stage2_config_dir / "stage2_toy.yml").open("w", encoding="utf-8") as handle:
            yaml.safe_dump(stage2_cfg, handle, sort_keys=False)

    with (stage3_root / "configs" / "models" / "local.yml").open("r", encoding="utf-8") as handle:
        stage3_cfg = yaml.safe_load(handle)
    stage3_cfg["dataset"].update(
        {
            "dataset_name": "jrs_stage3",
            "processed_data_dir": relpath_with_parent(stage3_processed, stage3_root),
            "cube_rotation_augmentation": False,
        }
    )
    stage3_cfg["mol_fm"].update(
        {
            "distort_p": 0.0,
            "fake_atom_p": 0.0,
            "support_08_loss_weight": 0.0,
            "use_global_ed": False,
        }
    )
    stage3_cfg["mol_fm"].pop("frozen_ed_backbone_ckpt", None)
    stage3_cfg["training"].update(
        {
            "batch_size": 2,
            "ema_decay": 0.0,
            "max_num_edges": None,
            "num_workers": 0,
            "output_dir": "runs/toy_stage3",
            "pin_memory": False,
            "prefetch_factor": None,
            "run_name": "toy_local",
            "train_num_workers": 0,
            "val_num_workers": 0,
        }
    )
    stage3_cfg["training"]["trainer_args"].update(
        {
            "accelerator": "cpu",
            "devices": 1,
            "limit_train_batches": 1,
            "limit_val_batches": 1,
            "max_epochs": 1,
            "num_nodes": 1,
            "precision": "32-true",
            "strategy": "auto",
        }
    )
    stage3_cfg["checkpointing"].update({"save_top_k": 1, "every_n_epochs": 1, "save_last": True})
    stage3_config_dir = output_dir / "stage3" / "configs"
    stage3_config_dir.mkdir(parents=True, exist_ok=True)
    with (stage3_config_dir / "stage3_toy.yml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(stage3_cfg, handle, sort_keys=False)


def write_readme(output_dir: Path, stage2_available: bool) -> None:
    stage2_block = ""
    if stage2_available:
        stage2_block = """
## Stage2

```bash
cd stage2
python train_stage2.py --config ../examples/toy_data/stage2/configs/stage2_toy.yml --device cpu
```
"""
    text = f"""# Toy Training Data

This directory contains 10 training-format examples for Stage1, Stage2, and Stage3.

- `input_sdfs/`: ChEMBL-derived 3D SDF molecules.
- `stage1/`: ligand ED arrays, coordinate arrays, atom-type arrays, and path lists.
- `stage2/`: processed pocket channels and ligand ED targets.
- `stage3/`: molecule tensors, ligand ED grids, path lists, and grid metadata.

## Rebuild

```bash
python tools/make_toy_data.py \\
  --output examples/toy_data \\
  --n 10 \\
  --sdf-source path/to/chembl \\
  --stage2-source path/to/protein_new_processed
```

## Stage1

```bash
cd stage1
python train_stage1.py --config ../examples/toy_data/stage1/configs/stage1_toy.yml
```
{stage2_block}
## Stage3

```bash
cd stage3
python train.py --config ../examples/toy_data/stage3/configs/stage3_toy.yml
```
"""
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build SDF-driven Stage1/Stage3 toy data and optional Stage2 toy data.")
    parser.add_argument("--output", type=Path, default=Path("examples/toy_data"))
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260625)
    parser.add_argument("--sdf-source", type=Path, default=Path("../data/chembl"))
    parser.add_argument("--stage2-source", type=Path, default=Path("../data/protein_new_processed"))
    parser.add_argument("--skip-stage2", action="store_true")
    return parser.parse_args()


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    args = parse_args()
    root = repo_root()
    output_dir = args.output if args.output.is_absolute() else root / args.output
    if args.n < 4:
        raise ValueError("--n must be at least 4 so both train and val splits are populated.")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sdf_dir = output_dir / "input_sdfs"
    stage1_samples = output_dir / "stage1" / "samples"
    stage3_ed_root = output_dir / "stage3" / "ed_grids"
    stage3_processed = output_dir / "stage3" / "processed" / "jrs_stage3"
    stage3_processed.mkdir(parents=True, exist_ok=True)

    records = []
    for sdf_path in write_source_sdfs(sdf_dir, args.sdf_source, args.n):
        record = load_sdf_record(sdf_path)
        density = density_from_atoms(record["coords"], record["symbols"])

        stage1_dir = stage1_samples / record["sample_id"]
        write_stage1_sample(stage1_dir, density, record["coords"], record["atom_type_idx"], sdf_path)

        stage3_ed_dir = stage3_ed_root / record["sample_id"]
        stage3_ed_dir.mkdir(parents=True, exist_ok=True)
        stage3_ed_path = stage3_ed_dir / "ligand_ED.npy"
        np.save(stage3_ed_path, density)

        record["stage1_dir"] = stage1_dir
        record["stage3_ed_path"] = stage3_ed_path
        records.append(record)

    split_idx = max(1, int(round(args.n * 0.8)))
    split_idx = min(split_idx, args.n - 1)
    train_records = records[:split_idx]
    val_records = records[split_idx:]

    stage1_root = root / "stage1"
    stage1_train_list = output_dir / "stage1" / "train_paths.txt"
    stage1_val_list = output_dir / "stage1" / "val_paths.txt"
    stage1_train_list.write_text(
        "\n".join(relpath_with_parent(record["stage1_dir"], stage1_root) for record in train_records) + "\n",
        encoding="utf-8",
    )
    stage1_val_list.write_text(
        "\n".join(relpath_with_parent(record["stage1_dir"], stage1_root) for record in val_records) + "\n",
        encoding="utf-8",
    )

    stage3_root = root / "stage3"
    build_stage3_split(train_records, "train", stage3_processed, stage3_root)
    build_stage3_split(val_records, "val", stage3_processed, stage3_root)
    write_stage3_grid_meta(stage3_processed)

    stage2_manifest = None
    if not args.skip_stage2:
        stage2_manifest = copy_stage2_toy(output_dir, args.stage2_source, args.n, args.seed)
    stage2_available = stage2_manifest is not None

    write_configs(output_dir, stage1_train_list, stage1_val_list, stage3_processed, stage2_available)
    write_readme(output_dir, stage2_available)

    manifest = {
        "n_samples": args.n,
        "train_samples": len(train_records),
        "val_samples": len(val_records),
        "grid_shape": list(GRID_SHAPE),
        "sdf_dir": relpath(sdf_dir, root),
        "sdf_source": "chembl",
        "stage1_train_list": relpath(stage1_train_list, root),
        "stage1_val_list": relpath(stage1_val_list, root),
        "stage3_processed_dir": relpath(stage3_processed, root),
        "stage2": stage2_manifest,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
