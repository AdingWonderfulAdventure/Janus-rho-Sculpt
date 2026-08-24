# Toy Training Data

This directory contains 10 training-format examples for Stage1, Stage2, and Stage3.

- `input_sdfs/`: ChEMBL-derived 3D SDF molecules.
- `stage1/`: ligand ED arrays, coordinate arrays, atom-type arrays, and path lists.
- `stage2/`: processed pocket channels and ligand ED targets.
- `stage3/`: molecule tensors, ligand ED grids, path lists, and grid metadata.

## Pipeline

Stage1 and Stage3 toy data are built from the same 10 SDF molecules:

```text
input_sdfs/*.sdf
  -> RDKit coordinates, atom types, charges, and bonds
  -> ligand ED grids on the JRS 48 x 48 x 48 grid
  -> stage1/samples/*/ed_arrays/cctbx_ED.npy
  -> stage3/ed_grids/*/ligand_ED.npy
  -> stage3/processed/jrs_stage3/{train,val}_data_processed.pt
  -> stage3/processed/jrs_stage3/{train,val}_data_ed_paths.txt
```

Stage2 toy data starts from processed pocket samples:

```text
stage2/samples/*/ed_arrays/
  pocket_ED.npy
  pocket_ESP.npy
  pocket_Hydro.npy
  pocket_HBondDonor.npy
  pocket_HBondAcceptor.npy
  ligand_ED.npy
  -> stage2/train_paths.txt and stage2/val_paths.txt
  -> stage2/configs/stage2_toy.yml
```

## Rebuild

Run from the repository root:

```bash
python tools/make_toy_data.py \
  --output examples/toy_data \
  --n 10 \
  --sdf-source path/to/chembl \
  --stage2-source path/to/protein_new_processed
```

## Stage1

Run from the repository root:

```bash
cd stage1
python train_stage1.py --config ../examples/toy_data/stage1/configs/stage1_toy.yml
```

## Stage2

Run from the repository root:

```bash
cd stage2
python train_stage2.py --config ../examples/toy_data/stage2/configs/stage2_toy.yml --device cpu
```

## Stage3

Run from the repository root:

```bash
cd stage3
python train.py --config ../examples/toy_data/stage3/configs/stage3_toy.yml
```
