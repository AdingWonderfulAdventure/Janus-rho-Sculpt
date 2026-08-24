from __future__ import annotations



import argparse

from copy import deepcopy

import json

from pathlib import Path, PosixPath



import numpy as np

import torch

from pytorch_lightning import seed_everything

from rdkit import Chem

import yaml



from denovo_atom_count_from_ed import predict_atom_count_from_ed

from stage3.model_utils.load import model_from_config, read_config_file





DEFAULT_CONFIG = Path("configs/models/local.yml")

DEFAULT_CHECKPOINT = Path("checkpoints/local.ckpt")

VALID_DESIGN_MODES = {"sbdd", "lbdd"}

VALID_MODEL_VARIANTS = {"global", "local"}



DEFAULT_OPTIONS = {

    "design_mode": "sbdd",

    "model_variant": "local",

    "ed_input": None,

    "output_dir": "outputs/single_ed_sample",

    "model_config": str(DEFAULT_CONFIG),

    "checkpoint": str(DEFAULT_CHECKPOINT),

    "device": "cuda:0",

    "seed": 20260623,

    "repeats": 10,

    "n_timesteps": 250,

    "stochasticity": None,

    "high_confidence_threshold": None,

    "gt_sdf": None,

    "n_atoms": None,

    "count_min": 4,

    "count_max": 35,

    "final_chem_correction": {

        "enabled": False,

        "last_steps": 20,

    },

}





def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(description="Generate molecules from a single ligand ED grid.")

    parser.add_argument("--sample-config", type=Path, default=None, help="Optional YAML/JSON sampling config.")

    parser.add_argument("--design-mode", choices=sorted(VALID_DESIGN_MODES), default=None, help="sbdd: predicted ED/count; lbdd: GT ED/count.")

    parser.add_argument("--ed-input", type=Path, default=None, help="Path to a 48x48x48 ligand ED .npy file.")

    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory.")

    parser.add_argument("--config", dest="model_config", type=Path, default=None, help="Stage3 model config.")

    parser.add_argument("--checkpoint", type=Path, default=None)

    parser.add_argument("--device", type=str, default=None)

    parser.add_argument("--seed", type=int, default=None)

    parser.add_argument("--repeats", type=int, default=None, help="Number of molecules to sample from the same ED grid.")

    parser.add_argument("--n-timesteps", type=int, default=None)

    parser.add_argument("--stochasticity", type=float, default=None)

    parser.add_argument("--high-confidence-threshold", type=float, default=None)

    parser.add_argument("--gt-sdf", type=Path, default=None, help="Ground-truth ligand SDF used to derive atom count in lbdd mode.")

    parser.add_argument("--n-atoms", type=int, default=None, help="Override heavy atom count.")

    parser.add_argument("--count-min", type=int, default=None)

    parser.add_argument("--count-max", type=int, default=None)

    parser.add_argument(

        "--final-chem-correction",

        action=argparse.BooleanOptionalAction,

        default=None,

        help="Enable/disable endpoint chemical correction.",

    )

    parser.add_argument("--final-chem-last-steps", type=int, default=None)

    return parser.parse_args()





def load_sample_config(path: Path | None) -> dict:

    if path is None:

        return {}

    with path.open("r", encoding="utf-8") as handle:

        if path.suffix.lower() == ".json":

            data = json.load(handle)

        else:

            data = yaml.safe_load(handle)

    return data or {}





def recursive_update(base: dict, updates: dict) -> dict:

    for key, value in updates.items():

        if value is None:

            continue

        if isinstance(value, dict) and isinstance(base.get(key), dict):

            recursive_update(base[key], value)

        else:

            base[key] = value

    return base





def resolve_options(args: argparse.Namespace) -> dict:

    options = deepcopy(DEFAULT_OPTIONS)

    recursive_update(options, load_sample_config(args.sample_config))



    cli_values = {

        "design_mode": args.design_mode,

        "ed_input": args.ed_input,

        "output_dir": args.output_dir,

        "model_config": args.model_config,

        "checkpoint": args.checkpoint,

        "device": args.device,

        "seed": args.seed,

        "repeats": args.repeats,

        "n_timesteps": args.n_timesteps,

        "stochasticity": args.stochasticity,

        "high_confidence_threshold": args.high_confidence_threshold,

        "gt_sdf": args.gt_sdf,

        "n_atoms": args.n_atoms,

        "count_min": args.count_min,

        "count_max": args.count_max,

    }

    recursive_update(options, cli_values)

    if args.final_chem_correction is not None:

        options.setdefault("final_chem_correction", {})["enabled"] = bool(args.final_chem_correction)

    if args.final_chem_last_steps is not None:

        options.setdefault("final_chem_correction", {})["last_steps"] = int(args.final_chem_last_steps)



    options["design_mode"] = str(options["design_mode"]).lower()

    options["model_variant"] = str(options["model_variant"]).lower()

    if options["design_mode"] not in VALID_DESIGN_MODES:

        raise ValueError(f"design_mode must be one of {sorted(VALID_DESIGN_MODES)}, got {options['design_mode']!r}")

    if options["model_variant"] not in VALID_MODEL_VARIANTS:

        raise ValueError(f"model_variant must be one of {sorted(VALID_MODEL_VARIANTS)}, got {options['model_variant']!r}")

    if options.get("ed_input") is None:

        raise ValueError("Missing ed_input. Provide --ed-input or set ed_input in --sample-config.")

    return options





def as_path(value, *, name: str, required: bool = True) -> Path | None:

    if value is None:

        if required:

            raise ValueError(f"Missing required path option: {name}")

        return None

    path = value if isinstance(value, Path) else Path(str(value))

    return path





def heavy_atom_count_from_sdf(path: Path) -> int:

    supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)

    mol = next((candidate for candidate in supplier if candidate is not None), None)

    if mol is None:

        raise ValueError(f"Could not read a molecule from GT SDF: {path}")

    return int(sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1))





def validate_model_variant_config(config: dict, model_variant: str) -> None:

    use_global_ed = bool(config.get("mol_fm", {}).get("use_global_ed", False))

    use_local_ed_stats = bool(config.get("vector_field", {}).get("use_local_ed_stats", False))

    if model_variant == "global" and use_local_ed_stats:

        raise ValueError("Global sample config is paired with a local-ED model config. Use configs/local.yml instead.")

    if model_variant == "local" and not use_local_ed_stats:

        raise ValueError("Local sample config requires a model config with vector_field.use_local_ed_stats: true.")

    if not use_global_ed and not use_local_ed_stats:

        raise ValueError("Stage3 single-ED inference requires a model config that uses ED conditioning.")





def write_sdf(path: Path, molecules: list[Chem.Mol | None]) -> int:

    writer = Chem.SDWriter(str(path))

    writer.SetKekulize(False)

    written = 0

    try:

        for idx, mol in enumerate(molecules):

            if mol is None:

                continue

            out = Chem.Mol(mol)

            out.SetProp("sample_index", str(idx))

            writer.write(out)

            written += 1

    finally:

        writer.close()

    return written





def main() -> None:

    args = parse_args()

    options = resolve_options(args)

    seed_everything(int(options["seed"]))

    torch.serialization.add_safe_globals([PosixPath])



    ed_input = as_path(options["ed_input"], name="ed_input").resolve()

    output_dir = as_path(options["output_dir"], name="output_dir").resolve()

    output_dir.mkdir(parents=True, exist_ok=True)

    model_config_path = as_path(options["model_config"], name="model_config")

    checkpoint_path = as_path(options["checkpoint"], name="checkpoint")

    gt_sdf = as_path(options.get("gt_sdf"), name="gt_sdf", required=False)



    ed_array = np.asarray(np.load(ed_input), dtype=np.float32)

    if ed_array.shape != (48, 48, 48):

        raise ValueError(f"Expected ED shape (48, 48, 48), got {tuple(ed_array.shape)} for {ed_input}")



    count_prediction = predict_atom_count_from_ed(

        ed_array,

        count_min=int(options["count_min"]),

        count_max=int(options["count_max"]),

        include_features=False,

    )

    count_source = "predicted_from_ed"

    if options.get("n_atoms") is not None:

        base_n_atoms = int(options["n_atoms"])

        count_source = "override"

    elif options["design_mode"] == "lbdd":

        if gt_sdf is None:

            raise ValueError("lbdd mode requires GT atom count. Provide --n-atoms or --gt-sdf.")

        base_n_atoms = heavy_atom_count_from_sdf(gt_sdf)

        count_source = "gt_sdf"

    else:

        base_n_atoms = int(count_prediction["pred_count"])



    config = read_config_file(model_config_path)

    validate_model_variant_config(config, options["model_variant"])

    model = model_from_config(config, seed_ckpt=checkpoint_path)

    device = torch.device(str(options["device"]) if torch.cuda.is_available() else "cpu")

    model = model.to(device)

    model.eval()



    n_samples = int(options["repeats"])

    n_atoms = torch.full((n_samples,), int(base_n_atoms), dtype=torch.long, device=device)



    ed_grid = torch.from_numpy(ed_array).contiguous().unsqueeze(0).unsqueeze(0).repeat(n_samples, 1, 1, 1, 1)

    seed_offsets = torch.arange(n_samples, dtype=torch.long, device=device)

    final_chem_correction_config = deepcopy(options.get("final_chem_correction") or {})

    if not bool(final_chem_correction_config.get("enabled", False)):

        final_chem_correction_config = None



    with torch.no_grad():

        sampled_molecules = model.sample(

            n_atoms=n_atoms,

            device=device,

            ed_grid=ed_grid.to(device),

            n_timesteps=int(options["n_timesteps"]),

            stochasticity=options["stochasticity"],

            high_confidence_threshold=options["high_confidence_threshold"],

            ed_gmm_seed_offsets=seed_offsets,

            final_chem_correction_config=final_chem_correction_config,

        )



    rdkit_mols = [mol.rdkit_mol for mol in sampled_molecules]

    samples_sdf = output_dir / "samples.sdf"

    n_written = write_sdf(samples_sdf, rdkit_mols)



    inputs = {

        "design_mode": options["design_mode"],

        "model_variant": options["model_variant"],

        "ed_source": "ground_truth" if options["design_mode"] == "lbdd" else "predicted",

        "ed_input": str(ed_input),

        "output_dir": str(output_dir),

        "model_config": str(model_config_path),

        "checkpoint": str(checkpoint_path),

        "device": str(device),

        "seed": int(options["seed"]),

        "repeats": n_samples,

        "n_timesteps": int(options["n_timesteps"]),

        "stochasticity": options["stochasticity"],

        "high_confidence_threshold": options["high_confidence_threshold"],

        "effective_use_global_ed": bool(config.get("mol_fm", {}).get("use_global_ed", False)),

        "effective_use_local_ed_stats": bool(config.get("vector_field", {}).get("use_local_ed_stats", False)),

        "gt_sdf": str(gt_sdf.resolve()) if gt_sdf is not None else None,

        "n_atoms_override": options.get("n_atoms"),

        "count_source": count_source,

        "base_n_atoms": int(base_n_atoms),

        "used_n_atoms": [int(x) for x in n_atoms.detach().cpu().tolist()],

        "count_min": int(options["count_min"]),

        "count_max": int(options["count_max"]),

        "count_prediction": count_prediction,

        "final_chem_correction": final_chem_correction_config or {"enabled": False},

        "final_chem_correction_stats": getattr(model, "last_final_chem_correction_stats", {}),

        "samples_sdf": str(samples_sdf),

        "n_sdf_written": int(n_written),

    }

    (output_dir / "inputs.json").write_text(json.dumps(inputs, ensure_ascii=False, indent=2), encoding="utf-8")



    print(json.dumps({"samples_sdf": str(samples_sdf), "n_sdf_written": int(n_written)}, ensure_ascii=False))





if __name__ == "__main__":

    main()

