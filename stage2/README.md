# Stage2

Stage2 generates ligand electron-density maps from protein pocket channels.

## Components

- Model: `Stage2DiffusionMuDiTZeroModel`
- Backbone: `DiffusionDiTZero`
- Config: `configs/stage2.yml`
- Checkpoint: `checkpoints/stage2.pt`
- Stage1 checkpoint: `../stage1/checkpoints/stage1.pt`
- Inference sampler: DDIM

## Generation

Single pocket:

```bash
python generate_stage2.py \
  --config configs/stage2.yml \
  --pocket-dir path/to/sample_or_ed_arrays \
  --output-dir outputs/example
```

Dataset split:

```bash
python generate_stage2.py \
  --config configs/stage2.yml \
  --data-dir path/to/stage2_data \
  --split val \
  --output-dir outputs/val
```

Output: `ligand_ED_pred.npy`

## Training

```bash
python train_stage2.py \
  --config configs/stage2.yml \
  --data-dir path/to/stage2_data \
  --save-dir runs/stage2
```

Toy training data:

```bash
python train_stage2.py --config ../examples/toy_data/stage2/configs/stage2_toy.yml --device cpu
```

## Data Format

Each pocket directory contains:

```text
ed_arrays/pocket_ED.npy
pocket_ESP.npy
pocket_Hydro.npy
pocket_HBondDonor.npy
pocket_HBondAcceptor.npy
ligand_ED.npy
```
