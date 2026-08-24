#!/usr/bin/env python3
import argparse
import json
import logging
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

from ed_calculator import EDCalculator

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Calculate ED arrays for identified ligand samples.")
    parser.add_argument("--samples", required=True, help="JSON list of identified ligand samples.")
    parser.add_argument("--output", required=True, help="Output dataset directory.")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yml")), help="ED configuration file.")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes.")
    parser.add_argument("--limit", type=int, help="Optional sample limit for quick checks.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args()


def load_samples(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    samples = payload.get("samples", payload) if isinstance(payload, dict) else payload
    if not isinstance(samples, list):
        raise ValueError("Sample JSON must be a list or an object with a samples list")
    return samples


def load_model(cif_file: str):
    from iotbx.pdb import input as pdb_input
    from mmtbx.model import manager

    pdb_inp = pdb_input(file_name=str(cif_file))
    try:
        return manager(model_input=pdb_inp)
    except Exception:
        hierarchy = pdb_inp.construct_hierarchy()
        return manager(pdb_hierarchy=hierarchy, crystal_symmetry=pdb_inp.crystal_symmetry())


def ligand_center_from_model(calculator: EDCalculator, cif_model, sample: Dict[str, Any]) -> np.ndarray:
    if "ligand_center" in sample and sample["ligand_center"] is not None:
        return np.array(sample["ligand_center"], dtype=np.float64)
    ligand_model = calculator.select_ligand(
        cif_model,
        str(sample["ligand_chain"]),
        str(sample["ligand_resname"]),
        int(sample["ligand_resnum"]),
    )
    atoms = list(ligand_model.get_hierarchy().atoms())
    if not atoms:
        raise ValueError("Ligand not found in CIF model")
    return np.mean([atom.xyz for atom in atoms], axis=0)


def count_heavy_atoms(calculator: EDCalculator, cif_model, sample: Dict[str, Any]) -> int:
    if sample.get("n_heavy_atoms") is not None:
        return int(sample["n_heavy_atoms"])
    ligand_model = calculator.select_ligand(
        cif_model,
        str(sample["ligand_chain"]),
        str(sample["ligand_resname"]),
        int(sample["ligand_resnum"]),
    )
    return sum(1 for atom in ligand_model.get_hierarchy().atoms() if atom.element.strip().upper() != "H")


def write_numpy_arrays(output_dir: Path, result: Dict[str, Any]) -> None:
    ed_arrays_dir = output_dir / "ed_arrays"
    ed_arrays_dir.mkdir(parents=True, exist_ok=True)
    for name in ("pocket_ED", "ligand_ED", "complex_ED", "grid_coords", "ligand_coords", "ligand_atom_types"):
        value = result[name]
        if isinstance(value, np.ndarray) and value.dtype in (np.float32, np.float64):
            value = value.astype(np.float16)
        np.save(ed_arrays_dir / f"{name}.npy", value)


def write_structures(calculator: EDCalculator, cif_model, ligand_center: np.ndarray, sample: Dict[str, Any], output_dir: Path) -> Dict[str, int]:
    structures_dir = output_dir / "structures"
    structures_dir.mkdir(parents=True, exist_ok=True)
    pocket_model = calculator.select_pocket_residues(cif_model, ligand_center, cutoff=float(sample.get("pocket_cutoff", 12.0)))
    ligand_model = calculator.select_ligand(
        cif_model,
        str(sample["ligand_chain"]),
        str(sample["ligand_resname"]),
        int(sample["ligand_resnum"]),
    )
    if pocket_model.get_number_of_atoms() > 0:
        pocket_model.get_hierarchy().write_mmcif_file(str(structures_dir / "pocket.cif"))
    if ligand_model.get_number_of_atoms() > 0:
        ligand_model.get_hierarchy().write_mmcif_file(str(structures_dir / "ligand.cif"))
    return {"pocket_atoms": int(pocket_model.get_number_of_atoms()), "ligand_atoms": int(ligand_model.get_number_of_atoms())}


def ed_stats(array: np.ndarray) -> Dict[str, float]:
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "nonzero_ratio": float(np.sum(array > 0) / array.size),
    }


def process_one(args):
    sample, output_root, config = args
    pdb_id = str(sample["pdb_id"]).lower()
    pocket_id = int(sample.get("pocket_id", 0))
    output_dir = Path(output_root) / pdb_id / f"pocket_{pocket_id}"
    try:
        calculator = EDCalculator(config.get("ed_calculation", {}))
        cif_model = load_model(sample["cif_file"])
        ligand_center = ligand_center_from_model(calculator, cif_model, sample)
        n_heavy_atoms = count_heavy_atoms(calculator, cif_model, sample)
        sample_info = dict(sample)
        sample_info.update(
            {
                "pdb_id": pdb_id,
                "pocket_id": pocket_id,
                "cif_model": cif_model,
                "ligand_center": ligand_center,
                "ligand_chain": str(sample["ligand_chain"]),
                "ligand_resname": str(sample["ligand_resname"]).upper(),
                "ligand_resnum": int(sample["ligand_resnum"]),
                "n_heavy_atoms": n_heavy_atoms,
            }
        )
        result = calculator.process_sample(sample_info, str(output_dir))
        structure_stats = write_structures(calculator, cif_model, ligand_center, sample_info, output_dir)
        write_numpy_arrays(output_dir, result)
        metadata = dict(result["metadata"])
        metadata["structure_stats"] = structure_stats
        metadata["ed_stats"] = {
            "pocket_ED": ed_stats(result["pocket_ED"]),
            "ligand_ED": ed_stats(result["ligand_ED"]),
            "complex_ED": ed_stats(result["complex_ED"]),
        }
        with open(output_dir / "metadata.json", "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
        return {"pdb_id": pdb_id, "pocket_id": pocket_id, "status": "success", "error": None}
    except Exception as exc:
        logger.error("Failed to process %s/pocket_%s: %s", pdb_id, pocket_id, exc)
        return {"pdb_id": pdb_id, "pocket_id": pocket_id, "status": "failed", "error": str(exc)}


def main():
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s: %(message)s")
    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    samples = load_samples(args.samples)
    if args.limit is not None:
        samples = samples[: args.limit]
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)
    process_args = [(sample, str(output_root), config) for sample in samples]
    if args.workers <= 1:
        results = [process_one(item) for item in process_args]
    else:
        with Pool(processes=args.workers) as pool:
            results = list(pool.imap(process_one, process_args))
    success_count = sum(1 for result in results if result["status"] == "success")
    failed = [result for result in results if result["status"] != "success"]
    with open(output_root / "ed_results.json", "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    if failed:
        with open(output_root / "failed_samples.json", "w", encoding="utf-8") as handle:
            json.dump(failed, handle, indent=2)
    total = len(results)
    success_rate = success_count / total * 100.0 if total else 0.0
    print(f"processed={total} success={success_count} failed={len(failed)} success_rate={success_rate:.1f}%")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
