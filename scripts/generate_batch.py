#!/usr/bin/env python3
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


UPLOAD_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Run receptor-based generation for a table of cases.")
    parser.add_argument("--cases", required=True, help="TSV file with sample_id, protein, and either ligand_sdf or center_x/center_y/center_z.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stage2-ddim-steps", type=int, default=None)
    parser.add_argument("--stage2-cfg-scale", type=float, default=None)
    parser.add_argument("--stage2-ddim-eta", type=float, default=None)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--n-timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--stage3-config", default="configs/local.yml")
    parser.add_argument("--pocket-cutoff", type=float, default=None)
    parser.add_argument("--continue-on-error", action="store_true")
    return parser.parse_args()


def resolve_path(value, base):
    path = Path(value)
    if path.is_absolute():
        return path
    return (base / path).resolve()


def read_cases(path):
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise ValueError(f"No cases found in {path}")
    required = {"sample_id", "protein"}
    missing = required - set(rows[0].keys())
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")
    return path, rows


def case_center(row):
    keys = ("center_x", "center_y", "center_z")
    values = [str(row.get(key, "")).strip() for key in keys]
    if all(values):
        return values
    if any(values):
        raise ValueError(f"Case {row.get('sample_id')} must provide all center_x, center_y, and center_z values.")
    return None


def add_optional(cmd, flag, value, cast=str):
    if value is not None:
        cmd.extend([flag, cast(value)])


def run_case(args, cases_path, row):
    sample_id = str(row["sample_id"]).strip()
    if not sample_id:
        raise ValueError("sample_id cannot be empty")

    protein = resolve_path(row["protein"], cases_path.parent)
    output_dir = Path(args.output_dir).resolve() / sample_id
    cmd = [
        sys.executable,
        str(UPLOAD_ROOT / "scripts" / "generate_from_protein.py"),
        "--protein",
        str(protein),
        "--sample-id",
        sample_id,
        "--output-dir",
        str(output_dir),
        "--device",
        str(args.device),
        "--workers",
        str(int(args.workers)),
        "--stage3-config",
        str(args.stage3_config),
    ]

    center = case_center(row)
    ligand_sdf = str(row.get("ligand_sdf", "")).strip()
    if center is not None:
        cmd.extend(["--center", *center])
    elif ligand_sdf:
        cmd.extend(["--ligand-sdf", str(resolve_path(ligand_sdf, cases_path.parent))])
    else:
        raise ValueError(f"Case {sample_id} must provide ligand_sdf or center_x/center_y/center_z.")

    add_optional(cmd, "--pocket-cutoff", args.pocket_cutoff, str)
    add_optional(cmd, "--stage2-ddim-steps", args.stage2_ddim_steps, str)
    add_optional(cmd, "--stage2-cfg-scale", args.stage2_cfg_scale, str)
    add_optional(cmd, "--stage2-ddim-eta", args.stage2_ddim_eta, str)
    add_optional(cmd, "--repeats", args.repeats, str)
    add_optional(cmd, "--n-timesteps", args.n_timesteps, str)
    add_optional(cmd, "--seed", args.seed, str)

    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(UPLOAD_ROOT), check=True)
    return {
        "sample_id": sample_id,
        "status": "ok",
        "output_dir": str(output_dir),
        "samples_sdf": str(output_dir / "samples.sdf"),
    }


def main():
    args = parse_args()
    cases_path, rows = read_cases(args.cases)
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    results = []
    for row in rows:
        sample_id = str(row.get("sample_id", "")).strip() or "unknown"
        try:
            result = run_case(args, cases_path, row)
        except Exception as exc:
            result = {"sample_id": sample_id, "status": "failed", "error": str(exc)}
            if not args.continue_on_error:
                results.append(result)
                (output_root / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
                raise
        results.append(result)
        (output_root / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(json.dumps({"summary": str(output_root / "summary.json"), "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
