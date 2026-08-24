# Stage3

Stage3 generates 3D molecules from ligand electron-density grids.

## Components

- Package: `stage3/`
- Single-ED inference: `sample_single_ed.py`
- Training entry point: `train.py`
- Configs: `configs/global.yml`, `configs/local.yml`
- Model configs: `configs/models/global.yml`, `configs/models/local.yml`
- Checkpoints: `checkpoints/global.ckpt`, `checkpoints/local.ckpt`
- Grid metadata: `data/processed/jrs_stage3/grid_meta.json`
- SDF-to-ED helper: `tools/sdf_to_ligand_ed.py`

The outer directory is the Stage3 component; the inner `stage3/` directory is the importable Python package.

## Generation

SBDD from a predicted ligand ED:

```bash
python sample_single_ed.py \
  --sample-config configs/local.yml \
  --ed-input path/to/ligand_ED.npy \
  --output-dir outputs/local
```

Global model:

```bash
python sample_single_ed.py \
  --sample-config configs/global.yml \
  --ed-input path/to/ligand_ED.npy \
  --output-dir outputs/global
```

LBDD from a reference ligand SDF:

```bash
python tools/sdf_to_ligand_ed.py \
  --input-sdf ../examples/real_cases/1uyg_dud/reference_ligand.sdf \
  --output-dir outputs/1uyg_lbdd_ed

python sample_single_ed.py \
  --sample-config configs/local.yml \
  --design-mode lbdd \
  --ed-input outputs/1uyg_lbdd_ed/ed_arrays/ligand_ED.npy \
  --gt-sdf ../examples/real_cases/1uyg_dud/reference_ligand.sdf \
  --output-dir outputs/1uyg_lbdd
```

Output: `samples.sdf` and `inputs.json`

## Training

```bash
python train.py --config configs/models/local.yml
```

```bash
python train.py --config configs/models/global.yml
```

Toy training-format data:

```bash
python train.py --config ../examples/toy_data/stage3/configs/stage3_toy.yml
```

## Training Data

Stage3 uses a filtered ChEMBL ligand split paired with ligand ED grids. The repository includes the grid metadata file:

```text
data/processed/jrs_stage3/
  grid_meta.json
```

Training requires the processed molecule tensors and ED path lists in the same directory:

```text
data/processed/jrs_stage3/
  train_data_processed.pt
  val_data_processed.pt
  train_data_ed_paths.txt
  val_data_ed_paths.txt
```

Each processed `.pt` file contains:

```text
smiles
positions
atom_types
atom_charges
bond_types
bond_idxs
node_idx_array
edge_idx_array
```

Each `*_data_ed_paths.txt` file contains one ligand ED `.npy` path per processed molecule.

Grid definition:

```text
shape: 48 x 48 x 48
spacing: 0.5 A
local origin: [-11.75, -11.75, -11.75]
coordinate frame: heavy atom coordinates minus ligand center
```

Export settings:

```text
source: filtered ChEMBL ligand split
bond mode: kekulized
center mode: ligand center
atom vocabulary: C, N, O, F, P, S, Cl, Br, I
formal charge range: -2 to 3
model charge vocabulary: -1, 0, 1
```
