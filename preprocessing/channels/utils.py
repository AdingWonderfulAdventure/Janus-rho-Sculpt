import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def load_sample_data(sample_dir: str) -> Dict[str, Any]:
    sample_path = Path(sample_dir)
    if not sample_path.exists():
        raise FileNotFoundError(f"Sample directory not found: {sample_dir}")

    metadata_file = sample_path / "metadata.json"
    if not metadata_file.exists():
        raise FileNotFoundError(f"metadata.json not found in {sample_dir}")

    with open(metadata_file, "r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    ed_arrays_dir = sample_path / "ed_arrays"
    structures_dir = sample_path / "structures"
    required_arrays = {
        "pocket_ED": ed_arrays_dir / "pocket_ED.npy",
        "grid_coords": ed_arrays_dir / "grid_coords.npy",
    }
    data: Dict[str, Any] = {"metadata": metadata}

    for name, path in required_arrays.items():
        if not path.exists():
            raise FileNotFoundError(f"{path.name} not found in {ed_arrays_dir}")
        data[name] = np.load(path)

    complex_ed_file = ed_arrays_dir / "complex_ED.npy"
    data["complex_ED"] = np.load(complex_ed_file) if complex_ed_file.exists() else None

    data["pocket_cif"] = str(structures_dir / "pocket.cif")
    data["ligand_cif"] = str(structures_dir / "ligand.cif")
    data["complex_cif"] = str(structures_dir / "complex.cif")
    if not Path(data["pocket_cif"]).exists():
        raise FileNotFoundError(f"pocket.cif not found in {structures_dir}")

    return data


def save_channel(sample_dir: str, channel_name: str, data: np.ndarray, dtype: str = "float32") -> None:
    ed_arrays_dir = Path(sample_dir) / "ed_arrays"
    ed_arrays_dir.mkdir(parents=True, exist_ok=True)
    output_file = ed_arrays_dir / f"pocket_{channel_name}.npy"
    np.save(output_file, data.astype(_numpy_dtype(dtype)))
    logger.debug("Saved %s to %s", channel_name, output_file)


def save_combined_channels(sample_dir: str, channels: np.ndarray, dtype: str = "float32") -> None:
    ed_arrays_dir = Path(sample_dir) / "ed_arrays"
    ed_arrays_dir.mkdir(parents=True, exist_ok=True)
    output_file = ed_arrays_dir / "pocket_channels.npy"
    np.save(output_file, channels.astype(_numpy_dtype(dtype)))
    logger.debug("Saved combined channels to %s", output_file)


def update_metadata(sample_dir: str, channel_stats: Dict[str, Dict[str, float]]) -> None:
    metadata_file = Path(sample_dir) / "metadata.json"
    with open(metadata_file, "r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    metadata.setdefault("channel_stats", {}).update(channel_stats)
    with open(metadata_file, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def calculate_grid_statistics(grid: np.ndarray) -> Dict[str, float]:
    nonzero = np.abs(grid) > 1e-6
    return {
        "mean": float(np.mean(grid)),
        "std": float(np.std(grid)),
        "min": float(np.min(grid)),
        "max": float(np.max(grid)),
        "nonzero_ratio": float(np.sum(nonzero) / grid.size),
    }


def coord_to_index(coord: np.ndarray, grid_origin: np.ndarray, spacing: float) -> Tuple[int, int, int]:
    idx = ((coord - grid_origin) / spacing).astype(int)
    return tuple(idx)


def get_original_cif_path(pdb_id: str, original_data_dir: str) -> Optional[str]:
    original_path = Path(original_data_dir)
    for candidate in (original_path / pdb_id / f"{pdb_id}.cif", original_path / f"{pdb_id}.cif"):
        if candidate.exists():
            return str(candidate)
    return None


def _numpy_dtype(dtype: str) -> np.dtype:
    if dtype not in {"float16", "float32", "float64"}:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return np.dtype(dtype)
