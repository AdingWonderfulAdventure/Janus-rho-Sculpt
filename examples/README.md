# Examples

Example receptor-ligand inputs for end-to-end generation.

## Cases

| case | receptor protein | reference ligand |
| --- | --- | --- |
| `1uyg_dud` | `real_cases/1uyg_dud/protein.pdb` | `real_cases/1uyg_dud/reference_ligand.sdf` |
| `3biz_dud` | `real_cases/3biz_dud/protein.pdb` | `real_cases/3biz_dud/reference_ligand.sdf` |

## Batch Run

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/generate_batch.py \
  --cases examples/cases.tsv \
  --output-dir outputs/examples_batch \
  --device cuda:0 \
  --stage2-ddim-steps 100 \
  --repeats 3 \
  --n-timesteps 250 \
  --seed 20260625
```

Output: `outputs/examples_batch/<sample_id>/samples.sdf`

## Single Run

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/generate_from_protein.py \
  --protein examples/real_cases/1uyg_dud/protein.pdb \
  --ligand-sdf examples/real_cases/1uyg_dud/reference_ligand.sdf \
  --sample-id 1uyg_dud \
  --output-dir outputs/1uyg_dud \
  --device cuda:0 \
  --stage2-ddim-steps 100 \
  --repeats 3 \
  --n-timesteps 250 \
  --seed 20260625
```

Output: `outputs/1uyg_dud/samples.sdf`

## Toy Training Data

The `toy_data/` directory contains 10 training-format examples.

```bash
python tools/make_toy_data.py \
  --output examples/toy_data \
  --n 10 \
  --sdf-source path/to/chembl \
  --stage2-source path/to/protein_new_processed
```

The toy bundle contains ChEMBL SDF-derived Stage1/Stage3 data and a 10-sample Stage2 training subset.
