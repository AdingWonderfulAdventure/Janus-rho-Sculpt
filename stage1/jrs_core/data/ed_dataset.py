



from pathlib import Path

from typing import Dict, List, Optional



import numpy as np

import torch

from torch.utils.data import Dataset





def collate_fn(batch):

    

    result = {}

    for key in batch[0].keys():

        values = [item[key] for item in batch]

        if key in ["coords", "atom_types"]:

            result[key] = values

        elif key in ["dataset_type", "sample_path", "sample_id"]:

            result[key] = values

        elif all(value is not None for value in values):

            result[key] = torch.stack(values, dim=0)

        else:

            result[key] = values

    return result





def _load_ed_array(path: Path) -> torch.Tensor:

    ed = torch.from_numpy(np.load(path)).float()

    ed = torch.nan_to_num(ed, nan=0.0, posinf=0.0, neginf=0.0)

    if ed.ndim == 3:

        ed = ed.unsqueeze(0)

    return torch.log1p(ed.clamp_min(0))





class EDDataset(Dataset):

    



    def __init__(

        self,

        data_dir: str = None,

        dataset_type: str = "edbench",

        load_coords: bool = True,

        transform=None,

        box_size: float = 48.0,

        max_samples: Optional[int] = None,

        sample_list_file: Optional[str] = None,

    ):

        self.data_dir = Path(data_dir) if data_dir else None

        self.dataset_type = dataset_type

        self.load_coords = load_coords

        self.transform = transform

        self.box_size = box_size

        self.sample_list_file = sample_list_file



        if sample_list_file is not None:

            self.samples = self._load_from_list_file(sample_list_file)

        elif data_dir is not None:

            self.samples = self._scan_samples()

        else:

            raise ValueError("Provide data_dir or sample_list_file.")



        if max_samples is not None:

            self.samples = self.samples[:max_samples]



        print(f"[{dataset_type.upper()}] loaded {len(self.samples)} samples")



    def _scan_samples(self) -> List[Path]:

        samples = []

        if self.dataset_type == "edbench":

            for sample_dir in self.data_dir.iterdir():

                if (sample_dir / "ed_arrays" / "cctbx_ED.npy").exists():

                    samples.append(sample_dir)

        elif self.dataset_type == "protein":

            for pdb_dir in self.data_dir.iterdir():

                if not pdb_dir.is_dir():

                    continue

                for pocket_dir in pdb_dir.iterdir():

                    if (pocket_dir / "ed_arrays" / "ligand_ED.npy").exists():

                        samples.append(pocket_dir)

        else:

            raise ValueError(f"Unknown dataset_type: {self.dataset_type}")

        return sorted(samples)



    def _load_from_list_file(self, list_file: str) -> List[Path]:

        list_path = Path(list_file)

        if not list_path.exists():

            raise FileNotFoundError(f"Sample list not found: {list_file}")



        samples = []

        with list_path.open("r") as handle:

            for line in handle:

                line = line.strip()

                if line and not line.startswith("#"):

                    samples.append(Path(line.split("\t")[0]))

        return samples



    def __len__(self) -> int:

        return len(self.samples)



    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:

        sample_dir = self.samples[idx]

        ed_arrays_dir = sample_dir / "ed_arrays"



        try:

            cctbx_ed_path = ed_arrays_dir / "cctbx_ED.npy"

            ligand_ed_path = ed_arrays_dir / "ligand_ED.npy"

            if cctbx_ed_path.exists():

                ligand_ed = _load_ed_array(cctbx_ed_path)

            elif ligand_ed_path.exists():

                ligand_ed = _load_ed_array(ligand_ed_path)

            else:

                raise FileNotFoundError(f"No ligand ED file under {ed_arrays_dir}")

        except (ValueError, OSError, IOError) as exc:

            import random

            import warnings



            warnings.warn(f"Skipping bad sample {sample_dir}: {exc}")

            new_idx = random.randint(0, len(self.samples) - 1)

            if new_idx == idx:

                new_idx = (idx + 1) % len(self.samples)

            return self.__getitem__(new_idx)



        result = {

            "ligand_ed": ligand_ed,

            "sample_path": str(sample_dir),

            "sample_id": sample_dir.name,

        }



        if self.load_coords:

            coords_file = ed_arrays_dir / "ligand_coords.npy"

            atom_types_file = ed_arrays_dir / "ligand_atom_types.npy"

            if coords_file.exists() and atom_types_file.exists():

                result["coords"] = torch.from_numpy(np.load(coords_file)).float()

                result["atom_types"] = torch.from_numpy(np.load(atom_types_file)).long()



        if self.transform is not None:

            coords = result.get("coords")

            ligand_ed, _, coords = self.transform(ligand_ed, ligand_ed, coords)

            result["ligand_ed"] = ligand_ed

            if coords is not None:

                result["coords"] = coords



        return result





class MixedDataset(Dataset):

    



    def __init__(

        self,

        edbench_dir: Optional[str] = None,

        edbench_list: Optional[str] = None,

        protein_dir: Optional[str] = None,

        load_coords: bool = True,

        transform=None,

        box_size: float = 48.0,

        max_edbench_samples: Optional[int] = None,

        max_protein_samples: Optional[int] = None,

    ):

        self.datasets = []

        self.dataset_types = []

        self.cumulative_sizes = [0]



        if edbench_list is not None or edbench_dir is not None:

            edbench_dataset = EDDataset(

                data_dir=edbench_dir,

                sample_list_file=edbench_list,

                dataset_type="edbench",

                load_coords=load_coords,

                transform=transform,

                box_size=box_size,

                max_samples=max_edbench_samples,

            )

            self.datasets.append(edbench_dataset)

            self.dataset_types.append("edbench")

            self.cumulative_sizes.append(self.cumulative_sizes[-1] + len(edbench_dataset))



        if protein_dir is not None:

            protein_dataset = EDDataset(

                data_dir=protein_dir,

                dataset_type="protein",

                load_coords=load_coords,

                transform=transform,

                box_size=box_size,

                max_samples=max_protein_samples,

            )

            self.datasets.append(protein_dataset)

            self.dataset_types.append("protein")

            self.cumulative_sizes.append(self.cumulative_sizes[-1] + len(protein_dataset))



        if not self.datasets:

            raise ValueError("Provide at least one Stage 1 dataset source.")



        print("\nMixed dataset:")

        for name, dataset in zip(self.dataset_types, self.datasets):

            print(f"  {name}: {len(dataset)}")

        print(f"  total: {self.cumulative_sizes[-1]}")



    def __len__(self) -> int:

        return self.cumulative_sizes[-1]



    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:

        dataset_idx = 0

        for i in range(len(self.cumulative_sizes) - 1):

            if idx < self.cumulative_sizes[i + 1]:

                dataset_idx = i

                break

        local_idx = idx - self.cumulative_sizes[dataset_idx]

        sample = self.datasets[dataset_idx][local_idx]

        sample["dataset_type"] = self.dataset_types[dataset_idx]

        return sample

