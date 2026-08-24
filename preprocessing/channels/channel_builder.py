import logging
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

from esp_calculator import ESPCalculator
from pharmacophore import HBondAcceptorCalculator, HBondDonorCalculator, HydrophobicityCalculator
from utils import calculate_grid_statistics, load_sample_data, save_channel, save_combined_channels, update_metadata

logger = logging.getLogger(__name__)

CHANNEL_ORDER = ["ED", "ESP", "Hydro", "HBondDonor", "HBondAcceptor"]
_WORKER_BUILDER = None


class ChannelBuilder:
    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = Path(__file__).with_name("channel_config.yml")
        self.config_path = str(config_path)
        with open(config_path, "r", encoding="utf-8") as handle:
            self.config = yaml.safe_load(handle)
        self.output_format = self.config["output"].get("format", "separate")
        self.output_dtype = self.config["output"].get("dtype", "float32")
        self.update_metadata_flag = bool(self.config["output"].get("update_metadata", True))
        self.esp_calc = ESPCalculator(self.config["esp"]) if self.config["esp"].get("enabled", True) else None
        self.hydro_calc = HydrophobicityCalculator(self.config["hydrophobicity"]) if self.config["hydrophobicity"].get("enabled", True) else None
        self.donor_calc = HBondDonorCalculator(self.config["hbond_donors"]) if self.config["hbond_donors"].get("enabled", True) else None
        self.acceptor_calc = HBondAcceptorCalculator(self.config["hbond_acceptors"]) if self.config["hbond_acceptors"].get("enabled", True) else None

    def build_channels(self, sample_dir: str) -> Dict[str, np.ndarray]:
        data = load_sample_data(sample_dir)
        metadata = data["metadata"]
        spacing = float(metadata.get("spacing", self.config.get("global", {}).get("spacing", 0.5)))
        grid_coords = data["grid_coords"]
        if grid_coords.ndim == 2:
            n_voxels = int(self.config.get("global", {}).get("n_voxels", 48))
            grid_coords = grid_coords.reshape(n_voxels, n_voxels, n_voxels, 3)

        channels: Dict[str, np.ndarray] = {"ED": data["pocket_ED"]}
        zero = np.zeros_like(data["pocket_ED"])

        channels["ESP"] = self.esp_calc.calculate(data["pocket_cif"], grid_coords, metadata) if self.esp_calc else zero.copy()
        channels["Hydro"] = self.hydro_calc.calculate(data["pocket_cif"], grid_coords, spacing) if self.hydro_calc else zero.copy()
        channels["HBondDonor"] = self.donor_calc.calculate(data["pocket_cif"], grid_coords, spacing) if self.donor_calc else zero.copy()
        channels["HBondAcceptor"] = self.acceptor_calc.calculate(data["pocket_cif"], grid_coords, spacing) if self.acceptor_calc else zero.copy()
        return channels

    def save_channels(self, sample_dir: str, channels: Dict[str, np.ndarray]) -> None:
        if self.output_format == "separate":
            for channel_name in CHANNEL_ORDER:
                if channel_name != "ED":
                    save_channel(sample_dir, channel_name, channels[channel_name], dtype=self.output_dtype)
        elif self.output_format == "combined":
            channel_array = np.stack([channels[name] for name in CHANNEL_ORDER], axis=0)
            save_combined_channels(sample_dir, channel_array, dtype=self.output_dtype)
        else:
            raise ValueError(f"Unsupported output format: {self.output_format}")

        if self.update_metadata_flag:
            stats = {name: calculate_grid_statistics(channels[name]) for name in CHANNEL_ORDER if name != "ED"}
            update_metadata(sample_dir, stats)

    def process_single_sample(self, sample_dir: str) -> bool:
        try:
            channels = self.build_channels(sample_dir)
            self.save_channels(sample_dir, channels)
            return True
        except Exception as exc:
            logger.error("Failed to process %s: %s", sample_dir, exc)
            return False

    def find_sample_dirs(self, input_dir: str, pdb_filter: Optional[List[str]] = None, limit: Optional[int] = None) -> List[str]:
        input_path = Path(input_dir)
        pdb_filter_set = set(pdb_filter) if pdb_filter is not None else None
        sample_dirs: List[str] = []
        for pdb_dir in sorted(input_path.iterdir()):
            if not pdb_dir.is_dir() or pdb_dir.name in {"temp", "duplicates"}:
                continue
            if pdb_filter_set is not None and pdb_dir.name not in pdb_filter_set:
                continue
            for pocket_dir in sorted(pdb_dir.iterdir()):
                if pocket_dir.is_dir() and pocket_dir.name.startswith("pocket_"):
                    sample_dirs.append(str(pocket_dir))
                    if limit is not None and len(sample_dirs) >= limit:
                        return sample_dirs
        return sample_dirs

    def process_batch(self, input_dir: str, n_workers: int = 1, pdb_filter: Optional[List[str]] = None, limit: Optional[int] = None) -> Tuple[int, int]:
        sample_dirs = self.find_sample_dirs(input_dir, pdb_filter=pdb_filter, limit=limit)
        logger.info("Found %d samples", len(sample_dirs))
        if n_workers <= 1:
            results = [self.process_single_sample(sample_dir) for sample_dir in sample_dirs]
        else:
            with Pool(processes=n_workers, initializer=_init_worker, initargs=(self.config_path,)) as pool:
                results = list(pool.imap(_process_worker, sample_dirs))
        success_count = sum(1 for item in results if item)
        fail_count = len(results) - success_count
        return success_count, fail_count


def _init_worker(config_path: str) -> None:
    global _WORKER_BUILDER
    _WORKER_BUILDER = ChannelBuilder(config_path)


def _process_worker(sample_dir: str) -> bool:
    return _WORKER_BUILDER.process_single_sample(sample_dir)
