#!/usr/bin/env python3
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path


UPLOAD_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Generate molecules from a protein pocket.")
    parser.add_argument("--protein", required=True, help="Protein structure file in PDB or mmCIF format.")
    center_group = parser.add_mutually_exclusive_group(required=True)
    center_group.add_argument("--center", nargs=3, type=float, metavar=("X", "Y", "Z"), help="Pocket center in protein coordinates.")
    center_group.add_argument("--ligand-sdf", help="Reference ligand SDF used only to derive the pocket center.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sample-id", default=None)
    parser.add_argument("--pocket-id", type=int, default=0)
    parser.add_argument("--pocket-cutoff", type=float, default=None)
    parser.add_argument("--ed-config", default="preprocessing/ed/config.yml")
    parser.add_argument("--channel-config", default="preprocessing/channels/channel_config.yml")
    parser.add_argument("--stage2-config", default="stage2/configs/stage2.yml")
    parser.add_argument("--stage3-config", default="configs/local.yml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stage2-ddim-steps", type=int, default=None)
    parser.add_argument("--stage2-cfg-scale", type=float, default=None)
    parser.add_argument("--stage2-ddim-eta", type=float, default=None)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--n-timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--final-chem-correction", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--final-chem-last-steps", type=int, default=None)
    return parser.parse_args()


def sanitize_id(value):
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())
    text = text.strip("._-")
    return text.lower() or "sample"


def upload_path(value):
    path = Path(value)
    if path.is_absolute():
        return path
    return (UPLOAD_ROOT / path).resolve()


def stage3_config_arg(value):
    stage3_root = UPLOAD_ROOT / "stage3"
    path = Path(value)
    if path.is_absolute():
        return str(path)
    if (stage3_root / path).exists():
        return str(path)
    return str((UPLOAD_ROOT / path).resolve())


def stage2_device_arg(device):
    text = str(device)
    if text == "auto":
        return "auto"
    if text.startswith("cuda"):
        return "cuda"
    return "cpu"


def run_command(cmd, cwd):
    print(" ".join(str(part) for part in cmd), flush=True)
    subprocess.run([str(part) for part in cmd], cwd=str(cwd), check=True)


def main():
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_id = sanitize_id(args.sample_id or Path(args.protein).stem)
    preprocessed_root = output_dir / "preprocessed"
    sample_dir = preprocessed_root / sample_id / f"pocket_{int(args.pocket_id)}"
    stage2_out = output_dir / "stage2"
    stage3_out = output_dir / "stage3"

    protein_cmd = [
        sys.executable,
        UPLOAD_ROOT / "preprocessing" / "ed" / "protein_pocket.py",
        "--protein",
        Path(args.protein).resolve(),
        "--output",
        preprocessed_root,
        "--config",
        upload_path(args.ed_config),
        "--sample-id",
        sample_id,
        "--pocket-id",
        str(int(args.pocket_id)),
    ]
    if args.center is not None:
        protein_cmd.extend(["--center", *[str(float(x)) for x in args.center]])
    else:
        protein_cmd.extend(["--ligand-sdf", str(Path(args.ligand_sdf).resolve())])
    if args.pocket_cutoff is not None:
        protein_cmd.extend(["--pocket-cutoff", str(float(args.pocket_cutoff))])
    run_command(protein_cmd, UPLOAD_ROOT)

    channel_cmd = [
        sys.executable,
        UPLOAD_ROOT / "preprocessing" / "channels" / "add_channels.py",
        "--input",
        preprocessed_root,
        "--config",
        upload_path(args.channel_config),
        "--workers",
        str(int(args.workers)),
    ]
    run_command(channel_cmd, UPLOAD_ROOT)

    stage2_cmd = [
        sys.executable,
        UPLOAD_ROOT / "stage2" / "generate_stage2.py",
        "--config",
        upload_path(args.stage2_config),
        "--pocket-dir",
        sample_dir,
        "--output-dir",
        stage2_out,
        "--device",
        stage2_device_arg(args.device),
    ]
    if args.stage2_ddim_steps is not None:
        stage2_cmd.extend(["--ddim-steps", str(int(args.stage2_ddim_steps))])
    if args.stage2_cfg_scale is not None:
        stage2_cmd.extend(["--cfg-scale", str(float(args.stage2_cfg_scale))])
    if args.stage2_ddim_eta is not None:
        stage2_cmd.extend(["--ddim-eta", str(float(args.stage2_ddim_eta))])
    if args.seed is not None:
        stage2_cmd.extend(["--seed", str(int(args.seed))])
    run_command(stage2_cmd, UPLOAD_ROOT / "stage2")

    ligand_ed = stage2_out / "ligand_ED_pred.npy"
    stage3_cmd = [
        sys.executable,
        "sample_single_ed.py",
        "--sample-config",
        stage3_config_arg(args.stage3_config),
        "--ed-input",
        ligand_ed,
        "--output-dir",
        stage3_out,
        "--device",
        str(args.device),
    ]
    if args.repeats is not None:
        stage3_cmd.extend(["--repeats", str(int(args.repeats))])
    if args.n_timesteps is not None:
        stage3_cmd.extend(["--n-timesteps", str(int(args.n_timesteps))])
    if args.seed is not None:
        stage3_cmd.extend(["--seed", str(int(args.seed))])
    if args.final_chem_correction is not None:
        stage3_cmd.append("--final-chem-correction" if args.final_chem_correction else "--no-final-chem-correction")
    if args.final_chem_last_steps is not None:
        stage3_cmd.extend(["--final-chem-last-steps", str(int(args.final_chem_last_steps))])
    run_command(stage3_cmd, UPLOAD_ROOT / "stage3")

    stage3_sdf = stage3_out / "samples.sdf"
    final_sdf = output_dir / "samples.sdf"
    if not stage3_sdf.is_file():
        raise FileNotFoundError(f"Stage3 output missing: {stage3_sdf}")
    shutil.copyfile(stage3_sdf, final_sdf)
    summary = {
        "protein": str(Path(args.protein).resolve()),
        "ligand_sdf": str(Path(args.ligand_sdf).resolve()) if args.ligand_sdf else None,
        "center": [float(x) for x in args.center] if args.center is not None else None,
        "sample_id": sample_id,
        "pocket_id": int(args.pocket_id),
        "sample_dir": str(sample_dir),
        "stage2_ligand_ed": str(ligand_ed),
        "stage3_output_dir": str(stage3_out),
        "samples_sdf": str(final_sdf),
    }
    (output_dir / "inputs.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"samples_sdf": str(final_sdf)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
