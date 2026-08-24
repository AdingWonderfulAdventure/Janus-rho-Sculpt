from __future__ import annotations



import argparse

import json

import math

from pathlib import Path

from typing import Any



import numpy as np











REL_THRESHOLDS = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)

ABS_THRESHOLDS = (0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 3.00, 5.00)

COUNT_FEATURE_NAMES = (

    "rel_count_0.02",

    "rel_count_0.05",

    "rel_count_0.1",

    "rel_count_0.15",

    "rel_count_0.2",

    "rel_count_0.3",

    "rel_count_0.5",

    "abs_count_0.25",

    "abs_count_0.5",

    "abs_count_0.75",

    "abs_count_1",

    "abs_count_1.25",

    "abs_count_1.5",

    "abs_count_2",

    "abs_count_3",

    "abs_count_5",

    "vmax",

    "sum_pos",

    "sum_abs_gt1",

    "sum_rel_gt_0.1",

    "mean_pos",

    "p95_pos",

    "p99_pos",

)

COUNT_REGRESSION_INTERCEPT = 10.2304499716058

COUNT_REGRESSION_COEFS = (

    -0.007114204344536043,

    0.0021565198021838527,

    0.004557195766669706,

    0.0013045563502453977,

    -0.00424959271772332,

    0.005624044961248895,

    0.001404950727041712,

    0.02295517644483288,

    0.029237772103816274,

    0.014820707515230331,

    0.007056651122599841,

    0.017952872916327325,

    0.016339625445683598,

    -0.007293342348766273,

    0.08208912831135301,

    -0.035502816187942286,

    1.117773719499091,

    -0.030662817156582572,

    -0.0027037519119761594,

    -0.009768576918398476,

    -70.76726990554849,

    10.294018450898452,

    0.3705371144289873,

)





def compute_ed_count_features(ed: np.ndarray) -> dict[str, float]:

    ed = np.asarray(ed, dtype=np.float32)

    vmax = float(np.max(ed)) if ed.size else 0.0

    pos = ed[ed > 0.0]



    features: dict[str, float] = {}

    for threshold in REL_THRESHOLDS:

        key = f"rel_count_{threshold:g}"

        features[key] = (

            float(np.count_nonzero(ed > (threshold * vmax)))

            if math.isfinite(vmax) and vmax > 0.0

            else 0.0

        )

    for threshold in ABS_THRESHOLDS:

        features[f"abs_count_{threshold:g}"] = float(np.count_nonzero(ed > threshold))



    features["vmax"] = vmax if math.isfinite(vmax) else 0.0

    if pos.size:

        features["sum_pos"] = float(np.sum(pos, dtype=np.float64))

        features["sum_abs_gt1"] = float(np.sum(ed[ed > 1.0], dtype=np.float64))

        features["sum_rel_gt_0.1"] = (

            float(np.sum(ed[ed > (0.1 * vmax)], dtype=np.float64))

            if math.isfinite(vmax) and vmax > 0.0

            else 0.0

        )

        features["mean_pos"] = float(np.mean(pos))

        features["p95_pos"] = float(np.percentile(pos, 95))

        features["p99_pos"] = float(np.percentile(pos, 99))

    else:

        features["sum_pos"] = 0.0

        features["sum_abs_gt1"] = 0.0

        features["sum_rel_gt_0.1"] = 0.0

        features["mean_pos"] = 0.0

        features["p95_pos"] = 0.0

        features["p99_pos"] = 0.0

    return features





def predict_atom_count_from_features(

    features: dict[str, float],

    *,

    count_min: int = 4,

    count_max: int = 35,

) -> dict[str, Any]:

    raw = float(COUNT_REGRESSION_INTERCEPT)

    for name, coef in zip(COUNT_FEATURE_NAMES, COUNT_REGRESSION_COEFS, strict=True):

        raw += float(coef) * float(features.get(name, 0.0))

    rounded = int(round(float(raw)))

    clipped = int(min(max(rounded, int(count_min)), int(count_max)))

    return {

        "pred_count": clipped,

        "pred_count_unclipped": rounded,

        "pred_count_raw": float(raw),

        "count_min": int(count_min),

        "count_max": int(count_max),

    }





def predict_atom_count_from_ed(

    ed: np.ndarray,

    *,

    count_min: int = 4,

    count_max: int = 35,

    include_features: bool = False,

) -> dict[str, Any]:

    features = compute_ed_count_features(ed)

    result = predict_atom_count_from_features(features, count_min=count_min, count_max=count_max)

    if include_features:

        result["features"] = features

    return result





def iter_ed_inputs(path: Path, *, pred_file_name: str = "ligand_ED_pred.npy") -> list[Path]:

    path = path.resolve()

    if path.is_file():

        return [path]

    if not path.is_dir():

        raise FileNotFoundError(path)

    direct = path / pred_file_name

    if direct.is_file():

        return [direct]

    return sorted(path.glob(f"*/{pred_file_name}"))





def main() -> None:

    parser = argparse.ArgumentParser(description="Predict heavy atom count from a ligand ED .npy file.")

    parser.add_argument("input", type=Path, help="ED .npy file, sample directory, or root containing sample_id/ED files")

    parser.add_argument("--pred-file-name", type=str, default="ligand_ED_pred.npy")

    parser.add_argument("--count-min", type=int, default=4)

    parser.add_argument("--count-max", type=int, default=35)

    parser.add_argument("--no-features", action="store_true")

    args = parser.parse_args()



    outputs = []

    for ed_path in iter_ed_inputs(args.input, pred_file_name=args.pred_file_name):

        ed = np.load(ed_path)

        result = predict_atom_count_from_ed(

            ed,

            count_min=int(args.count_min),

            count_max=int(args.count_max),

            include_features=not bool(args.no_features),

        )

        result["ed_path"] = str(ed_path.resolve())

        result["sample_id"] = ed_path.parent.name

        outputs.append(result)



    if len(outputs) == 1:

        print(json.dumps(outputs[0], ensure_ascii=False, indent=2))

    else:

        for item in outputs:

            print(json.dumps(item, ensure_ascii=False))





if __name__ == "__main__":

    main()

