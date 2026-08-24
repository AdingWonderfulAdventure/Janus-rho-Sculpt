# Stage1

Stage1 trains the ligand electron-density representation model used by Stage2 and Stage3.

## Components

- Model: `JRSDensityHybrid`
- Config: `configs/stage1.yml`
- Checkpoint: `checkpoints/stage1.pt`
- Training entry point: `train_stage1.py`
- Sampler: `jrs_core/samplers/qbm_mcmc.py`

## Training

```bash
python train_stage1.py \
  --config configs/stage1.yml \
  --data-dir path/to/stage1_data \
  --output-dir runs/stage1
```

## Data Format

Stage1 uses ChEMBL-derived ligand ED samples. Each sample directory contains one ligand ED array and optional coordinate metadata:

```text
sample_id/
  ed_arrays/
    cctbx_ED.npy
    ligand_coords.npy
    ligand_atom_types.npy
```

or:

```text
sample_id/
  ed_arrays/
    ligand_ED.npy
    ligand_coords.npy
    ligand_atom_types.npy
```

A path-list file may be passed with `--edbench-list`, one processed sample directory per line.

## Toy Data

```bash
python train_stage1.py --config ../examples/toy_data/stage1/configs/stage1_toy.yml
```
