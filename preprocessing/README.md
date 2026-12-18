# Preprocessing

Preprocessing builds ligand ED arrays, receptor pocket ED arrays, and Stage2 conditioning channels.

ED calculation uses a uniform atomic occupancy of `1.0` for both receptor pockets and ligands. Set `ed_calculation.occupancy` in `ed/config.yml` to change this uniform value. Generated `metadata.json` records the occupancy used for ED calculation. Regenerate existing ED arrays and their conditioning channels to apply this setting to previously processed samples.

## ED Arrays

From a ligand sample list:

```bash
python ed/calculate_ed.py \
  --samples samples.json \
  --output processed_dataset \
  --workers 1
```

Sample entries include `pdb_id`, `cif_file`, `ligand_chain`, `ligand_resname`, and `ligand_resnum`.

Outputs:

```text
metadata.json
ed_arrays/pocket_ED.npy
ed_arrays/ligand_ED.npy
ed_arrays/complex_ED.npy
ed_arrays/grid_coords.npy
ed_arrays/ligand_coords.npy
ed_arrays/ligand_atom_types.npy
structures/pocket.cif
structures/ligand.cif
```

## Protein Pocket For Generation

Pocket center from a reference ligand SDF:

```bash
python ed/protein_pocket.py \
  --protein protein.cif \
  --ligand-sdf reference_ligand.sdf \
  --output processed_dataset
```

Pocket center from coordinates:

```bash
python ed/protein_pocket.py \
  --protein protein.pdb \
  --center 12.3 45.6 7.8 \
  --output processed_dataset
```

Outputs are written under `sample_id/pocket_0/`.

## Stage2 Channels

```bash
python channels/add_channels.py \
  --input processed_dataset \
  --workers 1
```

Channel files:

```text
pocket_ESP.npy
pocket_Hydro.npy
pocket_HBondDonor.npy
pocket_HBondAcceptor.npy
```

Stage2 input order: `ED`, `ESP`, `Hydro`, `HBondDonor`, `HBondAcceptor`.
