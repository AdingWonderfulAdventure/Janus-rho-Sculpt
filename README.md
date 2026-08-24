# Physically informed starting distributions for three-dimensional molecular generation

## Janus-ρ Sculpt (JRS)

JRS is a three-stage structure-based molecular generation pipeline:

- `stage1/`: ligand electron-density representation model.
- `stage2/`: protein-pocket channels to ligand electron density.
- `stage3/`: ligand electron density to 3D molecules.
- `preprocessing/`: receptor pocket ED and Stage2 channel construction.
- `scripts/`: single-case and batch generation entry points.
- `examples/`: receptor-ligand inputs for a full pipeline run.

## Installation

Tested stack: Python 3.10, CUDA 12.4, PyTorch 2.6.0, DGL 2.4.0, and CCTBX 2025.10.

Create the environment:

```bash
conda create -n jrs python=3.10 -y
conda activate jrs
```

Install the crystallographic ED dependency used by preprocessing and SDF-to-ED conversion:

```bash
conda install -c conda-forge cctbx-base -y
```

Install the CUDA PyTorch stack:

```bash
pip install torch==2.6.0 --extra-index-url https://download.pytorch.org/whl/cu124
pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
pip install dgl==2.4.0+cu124 -f https://data.dgl.ai/wheels/torch-2.4/cu124/repo.html
```

Install the remaining Python packages from the repository root:

```bash
pip install -r requirements.txt
```

Check the installation:

```bash
python - <<'PY'
import torch
import dgl
import torch_scatter
import iotbx
from rdkit import Chem
print("torch", torch.__version__)
print("dgl", dgl.__version__)
print("torch_scatter", torch_scatter.__version__)
print("cctbx/iotbx ok")
print("rdkit ok")
PY
```

## Zenodo Archives

Download the release archives from the Zenodo record.

- Record: https://zenodo.org/records/21966300
- DOI: https://doi.org/10.5281/zenodo.21966300

| archive | contents | size |
| --- | --- | --- |
| `jrs_weights_v1.tar.gz` | Stage1, Stage2, and Stage3 weights | 486M |
| `jrs_stage2_training_minimal_v1.tar.zst` | Stage2 training subset | 39G |
| `jrs_benchmark_data_v1.tar.zst` | processed DUD and ASB benchmark inputs | 263M |
| `jrs_stage2_predicted_ed_206_v1.tar.zst` | Stage2-predicted ligand ED grids for 206 benchmark pockets | 2.5M |
| `jrs_sbdd_generated_sdfs_v1.tar.zst` | JRS SBDD generated molecules and ablations | 338M |
| `jrs_external_sbdd_baseline_generated_sdfs_v1.tar.zst` | external SBDD baseline molecules | 83M |

Verify each archive:

```bash
sha256sum -c <archive>.sha256
```

Extract model weights from the repository root:

```bash
tar -xzf ../jrs_weights_v1.tar.gz -C .
```

The weight archive restores:

```text
stage1/checkpoints/stage1.pt
stage2/checkpoints/stage2.pt
stage2/data/latent_stats.pt
stage3/checkpoints/global.ckpt
stage3/checkpoints/local.ckpt
```

Extract data and result archives into a data directory:

```bash
mkdir -p data/zenodo
tar --zstd -xf ../jrs_stage2_training_minimal_v1.tar.zst -C data/zenodo
tar --zstd -xf ../jrs_benchmark_data_v1.tar.zst -C data/zenodo
tar --zstd -xf ../jrs_stage2_predicted_ed_206_v1.tar.zst -C data/zenodo
tar --zstd -xf ../jrs_sbdd_generated_sdfs_v1.tar.zst -C data/zenodo
tar --zstd -xf ../jrs_external_sbdd_baseline_generated_sdfs_v1.tar.zst -C data/zenodo
```

Weight archive SHA256:

```text
df9a700071e7c2d608e319564ef17a0eb8daad39b91c2e354a54e330dc6f6a71  jrs_weights_v1.tar.gz
```

## Generation

From a receptor and reference ligand center:

```bash
python scripts/generate_from_protein.py \
  --protein path/to/protein.cif \
  --ligand-sdf path/to/reference_ligand.sdf \
  --output-dir outputs/example
```

From a receptor and explicit center:

```bash
python scripts/generate_from_protein.py \
  --protein path/to/protein.pdb \
  --center 12.3 45.6 7.8 \
  --output-dir outputs/example
```

Batch generation:

```bash
python scripts/generate_batch.py \
  --cases examples/cases.tsv \
  --output-dir outputs/examples_batch
```

The batch TSV uses `sample_id`, `protein`, and either `ligand_sdf` or `center_x/center_y/center_z` columns.

## Training Data

- Stage1 uses ChEMBL-derived ligand ED samples.
- Stage2 uses protein-pocket channels and ligand ED targets.
- Stage3 uses a filtered ChEMBL ligand split paired with ligand ED grids.

See each stage README for the expected processed format.

The repository includes 10 toy examples under `examples/toy_data/`. Rebuild them with:

```bash
python tools/make_toy_data.py \
  --output examples/toy_data \
  --n 10 \
  --sdf-source path/to/chembl \
  --stage2-source path/to/protein_new_processed
```

The toy builder converts 10 ChEMBL SDF molecules into ligand ED grids and processed Stage1/Stage3 training files. Stage2 toy data uses 10 processed pocket samples with protein-pocket channels and ligand ED targets.

## License

Janus-ρ Sculpt (JRS) Research Use License. Non-commercial academic research and educational use are permitted. Commercial use requires prior written permission.
