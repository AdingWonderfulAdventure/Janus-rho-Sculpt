#!/usr/bin/env python





import argparse

import json

import sys

import time

from pathlib import Path



import numpy as np

from scipy import ndimage

import torch

import yaml

from torch.utils.data import DataLoader, Dataset





STAGE2_ROOT = Path(__file__).resolve().parent

UPLOAD_ROOT = STAGE2_ROOT.parent

sys.path.insert(0, str(STAGE2_ROOT))



from jrs_core.models.stage2_diffusion import Stage2DiffusionMuDiTZeroModel  

from jrs_core.utils.stage1_adapter import load_stage1_model  





POCKET_CHANNEL_FILES = [

    ("ED", "pocket_ED.npy"),

    ("ESP", "pocket_ESP.npy"),

    ("Hydro", "pocket_Hydro.npy"),

    ("HBondDonor", "pocket_HBondDonor.npy"),

    ("HBondAcceptor", "pocket_HBondAcceptor.npy"),

]





def load_yaml(path):

    if path is None:

        return {}

    with open(path, "r", encoding="utf-8") as handle:

        return yaml.safe_load(handle) or {}





def resolve_path(value, base=STAGE2_ROOT):

    path = Path(value)

    if path.is_absolute():

        return path

    return (base / path).resolve()





def pick(value, cfg, default=None):

    return default if value is None and cfg is None else (cfg if value is None else value)





def resolve_device(arg):

    if arg == "auto":

        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return torch.device(arg)





def set_seed(seed):

    if seed is None:

        return

    seed = int(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)





def transform_pocket_input(x):

    if x.ndim == 3:

        return torch.log1p(torch.clamp(x, min=0.0))

    x = x.clone()

    x[0] = torch.log1p(torch.clamp(x[0], min=0.0))

    return x





def inverse_transform(x_log):

    return torch.clamp(torch.expm1(x_log), min=0.0)





def normalize_cfg_dict(obj):

    if obj is None:

        return {}

    if isinstance(obj, dict):

        return dict(obj)

    if hasattr(obj, "__dict__"):

        return dict(vars(obj))

    return {}





def infer_model_type(state_dict):

    if any(k.startswith("diffusion_dit.") for k in state_dict):

        if "latent_mean" in state_dict and "latent_std" in state_dict:

            return "diffusion_mu_dit_zero"

    raise ValueError("The Stage2 checkpoint is not a diffusion_mu_dit_zero checkpoint.")





def inference_state_dict(checkpoint, use_ema=True):

    state_dict = dict(checkpoint.get("raw_model_state_dict", checkpoint["model_state_dict"]))

    ema_state = checkpoint.get("ema_state_dict")

    if use_ema and isinstance(ema_state, dict) and isinstance(ema_state.get("shadow"), dict):

        state_dict.update(ema_state["shadow"])

    return state_dict





def build_model(stage1_ckpt_path, stage2_ckpt_path, device, config_model):

    stage1_model, _ = load_stage1_model(stage1_ckpt_path, device)

    stage2_ckpt = torch.load(stage2_ckpt_path, map_location="cpu", weights_only=False)

    stage2_state_dict = inference_state_dict(stage2_ckpt, use_ema=config_model.get("use_ema", True))

    ckpt_cfg = normalize_cfg_dict(stage2_ckpt.get("config", stage2_ckpt.get("args")))

    model_type = infer_model_type(stage2_state_dict)

    if config_model.get("type", model_type) != model_type:

        raise ValueError(f"Config requests {config_model.get('type')}, but checkpoint is {model_type}.")



    cfg = {**config_model, **ckpt_cfg}

    stem_weight = stage2_state_dict.get("pocket_encoder.stem.0.weight")

    if stem_weight is not None:

        cfg["pocket_in_channels"] = int(stem_weight.shape[1])

    down3_weight = stage2_state_dict.get("pocket_encoder.down3.weight")

    if down3_weight is not None:

        cfg["pocket_feat_channels"] = int(down3_weight.shape[0])

    input_proj_weight = stage2_state_dict.get("diffusion_dit.input_proj.weight")

    if input_proj_weight is not None:

        cfg["dim"] = int(input_proj_weight.shape[0])



    model = Stage2DiffusionMuDiTZeroModel(

        vae_decoder=stage1_model.decoder,

        stage1_latent_modulator=stage1_model.latent_modulator,

        latent_channels=stage1_model.decoder.latent_dim,

        pocket_in_channels=cfg.get("pocket_in_channels", 5),

        pocket_feat_channels=cfg.get("pocket_feat_channels", 192),

        dim=cfg.get("dim", 768),

        depth=cfg.get("depth", 12),

        heads=cfg.get("heads", 12),

        timesteps=cfg.get("timesteps", 1000),

        beta_start=cfg.get("beta_start", 0.0001),

        beta_end=cfg.get("beta_end", 0.02),

        time_emb_dim=cfg.get("time_emb_dim", 128),

        pocket_emb_dim=cfg.get("pocket_emb_dim", 512),

        cond_emb_dim=cfg.get("cond_emb_dim", 256),

        cross_attn_layers=cfg.get("cross_attn_layers", 4),

        use_global_pocket_adaln=cfg.get("use_global_pocket_adaln", not cfg.get("disable_global_pocket_adaln", False)),

        use_relative_distance_bias=cfg.get("use_relative_distance_bias", not cfg.get("disable_relative_distance_bias", False)),

        rel_pos_num_rbf=cfg.get("rel_pos_num_rbf", 32),

        rel_pos_max_dist=cfg.get("rel_pos_max_dist", 9.0),

        lambda_diff=cfg.get("lambda_diff", 10.0),

        lambda_decode=cfg.get("lambda_decode", 1.0),

        cond_drop_prob=cfg.get("cond_drop_prob", 0.1),

        use_decode_checkpoint=False,

        decode_fg_weight=cfg.get("decode_fg_weight", 25.0),

        decode_fg_threshold=cfg.get("decode_fg_threshold", 0.05),

        decode_t_threshold=cfg.get("decode_t_threshold", 0.25),

        latent_mean=stage2_state_dict.get("latent_mean"),

        latent_std=stage2_state_dict.get("latent_std"),

    ).to(device)

    missing, unexpected = model.load_state_dict(stage2_state_dict, strict=False)

    if unexpected:

        raise RuntimeError(f"Unexpected Stage2 checkpoint keys: {unexpected[:10]}")

    model.eval()

    for param in model.parameters():

        param.requires_grad = False

    cfg["model_type"] = model_type

    cfg["missing_keys"] = missing

    return model, cfg





def load_pocket_input(path, pocket_in_channels):

    root = Path(path)

    ed_dir = root / "ed_arrays" if (root / "ed_arrays").is_dir() else root

    if pocket_in_channels == 1:

        pocket_ed = np.load(ed_dir / "pocket_ED.npy")

        if pocket_ed.ndim == 3:

            pocket_ed = pocket_ed[np.newaxis]

        return pocket_ed



    channels = []

    for _, filename in POCKET_CHANNEL_FILES[:pocket_in_channels]:

        arr = np.load(ed_dir / filename)

        if arr.ndim != 3:

            raise ValueError(f"Expected 3D array in {ed_dir / filename}, got {arr.shape}")

        channels.append(arr)

    return np.stack(channels, axis=0)





class Stage2GenerateDataset(Dataset):

    def __init__(self, data_dir, split="val", pocket_in_channels=5):

        self.data_dir = Path(data_dir)

        self.pocket_in_channels = int(pocket_in_channels)

        path_file = self.data_dir / f"{split}_paths.txt"

        if path_file.exists():

            with open(path_file, "r", encoding="utf-8") as handle:

                self.paths = [self.resolve_sample_path(line.strip()) for line in handle if line.strip()]

        else:

            self.paths = sorted((self.data_dir / split).glob("*"))

        if not self.paths:

            raise FileNotFoundError(f"No samples found for split={split} under {self.data_dir}")



    def __len__(self):

        return len(self.paths)



    def resolve_sample_path(self, value):

        path = Path(value)

        return path if path.is_absolute() else self.data_dir / path



    def __getitem__(self, idx):

        root = Path(self.paths[idx])

        pocket_input = load_pocket_input(root, self.pocket_in_channels)

        return {

            "sample_path": str(root),

            "sample_id": f"{root.parent.name}__{root.name}",

            "pocket_input": transform_pocket_input(torch.from_numpy(pocket_input).float()),

        }





def collate_samples(batch):

    return {

        "sample_path": [item["sample_path"] for item in batch],

        "sample_id": [item["sample_id"] for item in batch],

        "pocket_input": torch.stack([item["pocket_input"] for item in batch], dim=0),

    }





@torch.no_grad()

def generate_ligand_ed(model, pocket_input, args, stage2_cfg):

    outputs = model.generate(

        pocket_input,

        num_steps=int(stage2_cfg.get("timesteps", 1000)),

        ddim_steps=args.ddim_steps,

        cfg_scale=args.cfg_scale,

        ddim_eta=args.ddim_eta,

    )

    return outputs[0] if isinstance(outputs, (tuple, list)) else outputs





def save_prediction(path, pred_raw):

    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)

    np.save(path, pred_raw)

    return str(path)





def load_pocket_ed_for_postprocess(sample_root, pocket_file_name):

    root = Path(sample_root)

    candidates = [root / "ed_arrays" / pocket_file_name, root / pocket_file_name]

    for path in candidates:

        if path.is_file():

            return np.load(path)

    return None





def largest_component(mask):

    labeled, num = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=np.int8))

    if int(num) <= 0:

        return np.zeros_like(mask, dtype=bool), 0, 0

    labels = np.arange(1, int(num) + 1)

    sizes = np.asarray(ndimage.sum(mask, labeled, index=labels), dtype=np.float64)

    largest_label = int(labels[int(np.argmax(sizes))])

    return labeled == largest_label, int(num), int(sizes.max())





def bbox_mask(component, margin):

    coords = np.argwhere(component)

    if coords.size == 0:

        return np.zeros_like(component, dtype=bool), None

    lo = np.maximum(coords.min(axis=0) - int(margin), 0)

    hi = np.minimum(coords.max(axis=0) + int(margin) + 1, np.asarray(component.shape, dtype=np.int64))

    mask = np.zeros_like(component, dtype=bool)

    mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True

    return mask, [[int(lo[i]), int(hi[i])] for i in range(3)]





def dilate_mask(component, radius):

    if int(radius) <= 0:

        return component.astype(bool, copy=True)

    structure = ndimage.generate_binary_structure(3, 1)

    return ndimage.binary_dilation(component, structure=structure, iterations=int(radius))





def shell_scale_from_distance(distance, inner_a, outer_a, min_scale, mode):

    inner_a = max(float(inner_a), 0.0)

    outer_a = max(float(outer_a), inner_a + 1e-6)

    min_scale = float(np.clip(min_scale, 0.0, 1.0))

    t = np.clip((distance - inner_a) / (outer_a - inner_a), 0.0, 1.0)

    if mode == "smoothstep":

        t = t * t * (3.0 - 2.0 * t)

    elif mode != "linear":

        raise ValueError(f"Unsupported shell attenuation mode: {mode}")

    return min_scale + (1.0 - min_scale) * t





def postprocess_ligand_ed(raw, pocket_ed, args):

    if not bool(args.postprocess_ed):

        return raw, {"enabled": False}

    raw_f = np.asarray(raw, dtype=np.float32)

    clean = raw_f.copy()

    if bool(args.remove_nonfinite):

        clean[(~np.isfinite(clean)) | (clean < 0.0)] = 0.0



    pocket_core = np.zeros_like(clean, dtype=bool)

    if pocket_ed is not None:

        pocket_arr = np.asarray(pocket_ed, dtype=np.float32)

        if pocket_arr.shape != clean.shape:

            raise ValueError(f"Pocket ED shape mismatch: pocket={pocket_arr.shape}, ligand={clean.shape}")

        pocket_core = pocket_arr > float(args.pocket_threshold)

        if int(args.pocket_core_dilate_vox) > 0:

            pocket_core = ndimage.binary_dilation(

                pocket_core,

                structure=np.ones((3, 3, 3), dtype=bool),

                iterations=int(args.pocket_core_dilate_vox),

            )

        if args.pocket_core_action == "zero":

            clean[pocket_core] = 0.0



    shell_changed = np.zeros_like(clean, dtype=bool)

    if args.pocket_shell_attenuation_mode != "none" and np.any(pocket_core):

        distance = ndimage.distance_transform_edt(~pocket_core).astype(np.float32) * float(args.grid_spacing_a)

        shell_mask = (distance > 0.0) & (distance < float(args.pocket_shell_outer_a)) & (clean > 0.0)

        if np.any(shell_mask):

            before_shell = clean.copy()

            scale = shell_scale_from_distance(

                distance,

                args.pocket_shell_inner_a,

                args.pocket_shell_outer_a,

                args.pocket_shell_min_scale,

                args.pocket_shell_attenuation_mode,

            )

            clean[shell_mask] = clean[shell_mask] * scale[shell_mask]

            shell_changed = shell_mask & (clean < before_shell)



    if float(args.low_value_threshold) > 0.0:

        clean[(clean > 0.0) & (clean < float(args.low_value_threshold))] = 0.0



    strong_mask = clean >= float(args.strong_threshold)

    main_component, num_components, largest_size = largest_component(strong_mask)

    spatial_mask = np.ones_like(clean, dtype=bool)

    bbox = None

    if int(largest_size) > 0:

        if args.spatial_mode == "bbox":

            spatial_mask, bbox = bbox_mask(main_component, int(args.bbox_margin_vox))

        elif args.spatial_mode == "dilate":

            spatial_mask = dilate_mask(main_component, int(args.dilate_margin_vox))

    if args.spatial_mode != "none":

        clean[(clean > 0.0) & (~spatial_mask)] = 0.0



    stats = {

        "enabled": True,

        "input_dtype": str(raw.dtype),

        "shape": [int(x) for x in raw_f.shape],

        "raw_sum": float(np.clip(raw_f, 0.0, None).sum()),

        "clean_sum": float(clean.sum()),

        "clean_max": float(clean.max()) if clean.size else 0.0,

        "has_pocket_ed": bool(pocket_ed is not None),

        "pocket_core_voxels": int(np.count_nonzero(pocket_core)),

        "pocket_shell_changed_voxels": int(np.count_nonzero(shell_changed)),

        "strong_num_components": int(num_components),

        "strong_largest_component_voxels": int(largest_size),

        "main_component_bbox_zyx": bbox,

    }

    return cast_output(clean, raw.dtype, args.save_dtype), stats





def cast_output(clean, raw_dtype, save_dtype):

    if save_dtype == "float16":

        return clean.astype(np.float16)

    if save_dtype == "float32":

        return clean.astype(np.float32)

    return clean.astype(raw_dtype, copy=False)





def postprocess_config(args):

    return {

        "enabled": bool(args.postprocess_ed),

        "low_value_threshold": float(args.low_value_threshold),

        "strong_threshold": float(args.strong_threshold),

        "spatial_mode": str(args.spatial_mode),

        "bbox_margin_vox": int(args.bbox_margin_vox),

        "dilate_margin_vox": int(args.dilate_margin_vox),

        "remove_nonfinite": bool(args.remove_nonfinite),

        "pocket_ed_file_name": str(args.pocket_ed_file_name),

        "pocket_threshold": float(args.pocket_threshold),

        "pocket_core_dilate_vox": int(args.pocket_core_dilate_vox),

        "pocket_core_action": str(args.pocket_core_action),

        "grid_spacing_a": float(args.grid_spacing_a),

        "pocket_shell_attenuation_mode": str(args.pocket_shell_attenuation_mode),

        "pocket_shell_inner_a": float(args.pocket_shell_inner_a),

        "pocket_shell_outer_a": float(args.pocket_shell_outer_a),

        "pocket_shell_min_scale": float(args.pocket_shell_min_scale),

        "soft_cavity_bg_epsilon": 0.0,

        "save_dtype": str(args.save_dtype),

    }





def parse_args():

    parser = argparse.ArgumentParser(description="Generate Stage2 ligand ED predictions")

    parser.add_argument("--config", type=str, default="configs/stage2.yml")

    parser.add_argument("--pocket-dir", type=str, default=None, help="Single sample root or ed_arrays directory")

    parser.add_argument("--data-dir", type=str, default=None, help="Dataset root containing split_paths.txt or split/ samples")

    parser.add_argument("--split", type=str, default=None)

    parser.add_argument("--output-dir", type=str, default=None)

    parser.add_argument("--pred-file-name", type=str, default=None)

    parser.add_argument("--stage1-ckpt", type=str, default=None)

    parser.add_argument("--stage2-ckpt", type=str, default=None)

    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])

    parser.add_argument("--batch-size", type=int, default=None)

    parser.add_argument("--num-workers", type=int, default=None)

    parser.add_argument("--max-samples", type=int, default=None)

    parser.add_argument("--ddim-steps", type=int, default=None)

    parser.add_argument("--cfg-scale", type=float, default=None)

    parser.add_argument("--ddim-eta", type=float, default=None)

    parser.add_argument("--seed", type=int, default=None)

    parser.add_argument("--save-json", type=str, default=None)

    parser.add_argument("--postprocess-ed", action=argparse.BooleanOptionalAction, default=None)

    parser.add_argument("--low-value-threshold", type=float, default=None)

    parser.add_argument("--strong-threshold", type=float, default=None)

    parser.add_argument("--spatial-mode", choices=["none", "bbox", "dilate"], default=None)

    parser.add_argument("--bbox-margin-vox", type=int, default=None)

    parser.add_argument("--dilate-margin-vox", type=int, default=None)

    parser.add_argument("--remove-nonfinite", action=argparse.BooleanOptionalAction, default=None)

    parser.add_argument("--pocket-ed-file-name", type=str, default=None)

    parser.add_argument("--pocket-threshold", type=float, default=None)

    parser.add_argument("--pocket-core-dilate-vox", type=int, default=None)

    parser.add_argument("--pocket-core-action", choices=["none", "zero"], default=None)

    parser.add_argument("--grid-spacing-a", type=float, default=None)

    parser.add_argument("--pocket-shell-attenuation-mode", choices=["none", "linear", "smoothstep"], default=None)

    parser.add_argument("--pocket-shell-inner-a", type=float, default=None)

    parser.add_argument("--pocket-shell-outer-a", type=float, default=None)

    parser.add_argument("--pocket-shell-min-scale", type=float, default=None)

    parser.add_argument("--save-dtype", choices=["same", "float16", "float32"], default=None)

    return parser.parse_args()





def materialize_args(args, cfg):

    model_cfg = cfg.get("model", {})

    sampling_cfg = cfg.get("sampling", {})

    data_cfg = cfg.get("data", {})

    output_cfg = cfg.get("output", {})

    post_cfg = cfg.get("postprocess", {})



    args.stage1_ckpt = resolve_path(pick(args.stage1_ckpt, model_cfg.get("stage1_checkpoint")))

    args.stage2_ckpt = resolve_path(pick(args.stage2_ckpt, model_cfg.get("stage2_checkpoint")))

    args.data_dir = None if args.data_dir is None and data_cfg.get("data_dir") is None else resolve_path(pick(args.data_dir, data_cfg.get("data_dir")))

    args.output_dir = resolve_path(pick(args.output_dir, output_cfg.get("output_dir", "outputs/stage2")))

    args.split = pick(args.split, data_cfg.get("split", "val"))

    args.pred_file_name = pick(args.pred_file_name, output_cfg.get("pred_file_name", "ligand_ED_pred.npy"))

    args.batch_size = int(pick(args.batch_size, data_cfg.get("batch_size", 8)))

    args.num_workers = int(pick(args.num_workers, data_cfg.get("num_workers", 4)))

    args.max_samples = int(pick(args.max_samples, data_cfg.get("max_samples", 0)))

    args.ddim_steps = int(pick(args.ddim_steps, sampling_cfg.get("ddim_steps", 100)))

    args.cfg_scale = float(pick(args.cfg_scale, sampling_cfg.get("cfg_scale", 1.5)))

    args.ddim_eta = float(pick(args.ddim_eta, sampling_cfg.get("ddim_eta", 0.0)))

    args.seed = pick(args.seed, sampling_cfg.get("seed"))

    args.postprocess_ed = bool(pick(args.postprocess_ed, post_cfg.get("enabled", True)))

    args.low_value_threshold = float(pick(args.low_value_threshold, post_cfg.get("low_value_threshold", 0.003)))

    args.strong_threshold = float(pick(args.strong_threshold, post_cfg.get("strong_threshold", 0.05)))

    args.spatial_mode = pick(args.spatial_mode, post_cfg.get("spatial_mode", "bbox"))

    args.bbox_margin_vox = int(pick(args.bbox_margin_vox, post_cfg.get("bbox_margin_vox", 5)))

    args.dilate_margin_vox = int(pick(args.dilate_margin_vox, post_cfg.get("dilate_margin_vox", 5)))

    args.remove_nonfinite = bool(pick(args.remove_nonfinite, post_cfg.get("remove_nonfinite", True)))

    args.pocket_ed_file_name = pick(args.pocket_ed_file_name, post_cfg.get("pocket_ed_file_name", "pocket_ED.npy"))

    args.pocket_threshold = float(pick(args.pocket_threshold, post_cfg.get("pocket_threshold", 0.15)))

    args.pocket_core_dilate_vox = int(pick(args.pocket_core_dilate_vox, post_cfg.get("pocket_core_dilate_vox", 0)))

    args.pocket_core_action = pick(args.pocket_core_action, post_cfg.get("pocket_core_action", "zero"))

    args.grid_spacing_a = float(pick(args.grid_spacing_a, post_cfg.get("grid_spacing_a", 0.5)))

    args.pocket_shell_attenuation_mode = pick(args.pocket_shell_attenuation_mode, post_cfg.get("pocket_shell_attenuation_mode", "smoothstep"))

    args.pocket_shell_inner_a = float(pick(args.pocket_shell_inner_a, post_cfg.get("pocket_shell_inner_a", 1.0)))

    args.pocket_shell_outer_a = float(pick(args.pocket_shell_outer_a, post_cfg.get("pocket_shell_outer_a", 2.25)))

    args.pocket_shell_min_scale = float(pick(args.pocket_shell_min_scale, post_cfg.get("pocket_shell_min_scale", 0.02)))

    args.save_dtype = pick(args.save_dtype, post_cfg.get("save_dtype", "same"))

    return args





def generate_single(args, model, stage2_cfg, pocket_in_channels, device):

    pocket_input = load_pocket_input(args.pocket_dir, pocket_in_channels)

    pocket_input = transform_pocket_input(torch.from_numpy(pocket_input).float()).unsqueeze(0).to(device)

    if device.type == "cuda":

        torch.cuda.synchronize(device)

    t0 = time.perf_counter()

    pred_log = generate_ligand_ed(model, pocket_input, args, stage2_cfg)

    if device.type == "cuda":

        torch.cuda.synchronize(device)

    runtime_sec = time.perf_counter() - t0

    pred_raw = inverse_transform(pred_log).squeeze(0).squeeze(0).detach().cpu().numpy()

    pocket_ed = load_pocket_ed_for_postprocess(args.pocket_dir, args.pocket_ed_file_name)

    pred_raw, post_row = postprocess_ligand_ed(pred_raw, pocket_ed, args)

    pred_path = save_prediction(args.output_dir / args.pred_file_name, pred_raw)

    post_row.update({"sample_id": Path(args.pocket_dir).name, "output_path": pred_path})

    return {"mode": "single", "num_samples": 1, "runtime_sec": runtime_sec, "predictions": [pred_path], "postprocess_rows": [post_row]}





def generate_dataset(args, model, stage2_cfg, pocket_in_channels, device):

    if args.data_dir is None:

        raise ValueError("Either --pocket-dir or --data-dir must be provided.")

    dataset = Stage2GenerateDataset(args.data_dir, split=args.split, pocket_in_channels=pocket_in_channels)

    loader = DataLoader(

        dataset,

        batch_size=args.batch_size,

        shuffle=False,

        num_workers=args.num_workers,

        pin_memory=(device.type == "cuda"),

        persistent_workers=(args.num_workers > 0),

        collate_fn=collate_samples,

    )



    runtime_sec = 0.0

    n_samples = 0

    predictions = []

    postprocess_rows = []

    for batch in loader:

        if args.max_samples > 0 and n_samples >= args.max_samples:

            break

        batch_size = batch["pocket_input"].shape[0]

        if args.max_samples > 0 and n_samples + batch_size > args.max_samples:

            keep = args.max_samples - n_samples

            batch["sample_id"] = batch["sample_id"][:keep]

            batch["sample_path"] = batch["sample_path"][:keep]

            batch["pocket_input"] = batch["pocket_input"][:keep]

            batch_size = keep



        pocket_input = batch["pocket_input"].to(device, non_blocking=True)

        if device.type == "cuda":

            torch.cuda.synchronize(device)

        t0 = time.perf_counter()

        pred_log = generate_ligand_ed(model, pocket_input, args, stage2_cfg)

        if device.type == "cuda":

            torch.cuda.synchronize(device)

        runtime_sec += time.perf_counter() - t0

        pred_raw = inverse_transform(pred_log).squeeze(1).detach().cpu().numpy()



        for sample_id, sample_path, pred in zip(batch["sample_id"], batch["sample_path"], pred_raw):

            pocket_ed = load_pocket_ed_for_postprocess(sample_path, args.pocket_ed_file_name)

            pred, post_row = postprocess_ligand_ed(pred, pocket_ed, args)

            path = args.output_dir / sample_id / args.pred_file_name

            predictions.append(save_prediction(path, pred))

            post_row.update({"sample_id": sample_id, "sample_path": sample_path, "output_path": str(path)})

            postprocess_rows.append(post_row)

        n_samples += batch_size



    return {"mode": "dataset", "num_samples": n_samples, "runtime_sec": runtime_sec, "predictions": predictions, "postprocess_rows": postprocess_rows}





def main():

    args = parse_args()

    config_path = resolve_path(args.config)

    cfg = load_yaml(config_path)

    args = materialize_args(args, cfg)

    set_seed(args.seed)



    device = resolve_device(args.device)

    model, stage2_cfg = build_model(args.stage1_ckpt, args.stage2_ckpt, device, cfg.get("model", {}))

    pocket_in_channels = int(stage2_cfg.get("pocket_in_channels", cfg.get("model", {}).get("pocket_in_channels", 5)))

    args.output_dir.mkdir(parents=True, exist_ok=True)



    if args.pocket_dir:

        summary = generate_single(args, model, stage2_cfg, pocket_in_channels, device)

    else:

        summary = generate_dataset(args, model, stage2_cfg, pocket_in_channels, device)



    summary.update({

        "config": str(config_path),

        "stage1_checkpoint": str(args.stage1_ckpt),

        "stage2_checkpoint": str(args.stage2_ckpt),

        "sampler": "ddim",

        "ddim_steps": args.ddim_steps,

        "cfg_scale": args.cfg_scale,

        "device": str(device),

        "postprocess": postprocess_config(args),

    })

    postprocess_rows = summary.pop("postprocess_rows", [])

    if postprocess_rows:

        with open(args.output_dir / "postprocess_rows.json", "w", encoding="utf-8") as handle:

            json.dump(postprocess_rows, handle, indent=2)

    inputs_path = args.output_dir / "inputs.json"

    with open(inputs_path, "w", encoding="utf-8") as handle:

        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))



    if args.save_json:

        save_json = resolve_path(args.save_json)

        save_json.parent.mkdir(parents=True, exist_ok=True)

        with open(save_json, "w", encoding="utf-8") as handle:

            json.dump(summary, handle, indent=2)





if __name__ == "__main__":

    main()
