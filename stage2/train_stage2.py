#!/usr/bin/env python





import argparse

import hashlib

import json

import math

import sys

from contextlib import nullcontext

from datetime import datetime

from pathlib import Path



import numpy as np

import torch

import torch.nn.functional as F

import yaml

from torch.optim import AdamW

from torch.optim.lr_scheduler import LambdaLR

from torch.utils.data import DataLoader, Dataset





STAGE2_ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(STAGE2_ROOT))



torch.set_float32_matmul_precision("high")

torch.backends.cudnn.benchmark = True



from jrs_core.models.stage2_diffusion import Stage2DiffusionMuDiTZeroModel  

from jrs_core.utils.stage1_adapter import (  

    extract_stage1_latent_target,

    extract_stage1_mu_zfinal_target,

    load_stage1_model,

)





POCKET_CHANNEL_FILES = [

    ("ED", "pocket_ED.npy"),

    ("ESP", "pocket_ESP.npy"),

    ("Hydro", "pocket_Hydro.npy"),

    ("HBondDonor", "pocket_HBondDonor.npy"),

    ("HBondAcceptor", "pocket_HBondAcceptor.npy"),

]





def load_yaml(path):

    with open(path, "r", encoding="utf-8") as handle:

        return yaml.safe_load(handle) or {}





def resolve_path(value, base=STAGE2_ROOT):

    if value is None:

        return None

    path = Path(value)

    if path.is_absolute():

        return path

    return (base / path).resolve()





def pick(value, cfg, default=None):

    return default if value is None and cfg is None else (cfg if value is None else value)





def normalize_optional_path(value):

    if value is None:

        return None

    if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:

        return None

    return value





def set_seed(seed):

    seed = int(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)





def resolve_device(arg):

    if arg == "auto":

        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return torch.device(arg)





class ModelEMA:

    _exclude_prefixes = ("vae_decoder.", "stage1_latent_modulator.")



    def __init__(self, model, decay=0.999):

        self.decay = float(decay)

        self.shadow = {}

        for name, tensor in model.state_dict().items():

            if self._should_track(name, tensor):

                self.shadow[name] = tensor.detach().clone()



    def _should_track(self, name, tensor):

        return (

            not any(name.startswith(prefix) for prefix in self._exclude_prefixes)

            and torch.is_tensor(tensor)

            and torch.is_floating_point(tensor)

        )



    @torch.no_grad()

    def update(self, model):

        state = model.state_dict()

        for name, shadow in self.shadow.items():

            shadow.mul_(self.decay).add_(state[name].detach(), alpha=1.0 - self.decay)



    def state_dict(self):

        return {"decay": self.decay, "shadow": {k: v.clone() for k, v in self.shadow.items()}}



    def load_state_dict(self, state):

        self.decay = state.get("decay", self.decay)

        loaded = state.get("shadow", {})

        self.shadow = {k: v.detach().clone() for k, v in loaded.items()}



    def store(self, model):

        state = model.state_dict()

        return {name: state[name].detach().clone() for name in self.shadow}



    @torch.no_grad()

    def copy_to(self, model):

        state = model.state_dict()

        for name, shadow in self.shadow.items():

            state[name].copy_(shadow.to(state[name].device))



    @torch.no_grad()

    def restore(self, model, backup):

        state = model.state_dict()

        for name, tensor in backup.items():

            state[name].copy_(tensor)





class SO3RandomRotation(torch.nn.Module):

    def __init__(self, prob=1.0, align_corners=True, tensor_axis_order="xyz"):

        super().__init__()

        self.prob = float(prob)

        self.align_corners = align_corners

        if tensor_axis_order not in {"zyx", "xyz"}:

            raise ValueError("tensor_axis_order must be 'zyx' or 'xyz'")

        self.tensor_axis_order = tensor_axis_order

        self._grid_cache = {}



    def forward(self, rho_p, rho_l):

        if rho_l.ndim != 5:

            raise ValueError(f"Expected rho_l [B,C,D,H,W], got {tuple(rho_l.shape)}")

        bsz, _, depth, height, width = rho_l.shape

        device = rho_l.device

        dtype = rho_l.dtype

        apply_mask = torch.rand(bsz, device=device) < self.prob

        rot = self._random_rotation_matrices(bsz, device=device, dtype=dtype)

        eye = torch.eye(3, device=device, dtype=dtype).expand(bsz, 3, 3)

        rot = torch.where(apply_mask.view(bsz, 1, 1), rot, eye)

        grid = self._build_rotation_grid(rot, depth, height, width, device, dtype)

        rho_l = F.grid_sample(rho_l, grid, mode="bilinear", padding_mode="zeros", align_corners=self.align_corners)

        rho_p = F.grid_sample(rho_p, grid, mode="bilinear", padding_mode="zeros", align_corners=self.align_corners)

        return rho_p, rho_l



    def _base_world_grid(self, depth, height, width, device, dtype):

        key = (depth, height, width, device.type, device.index, dtype, self.tensor_axis_order)

        cached = self._grid_cache.get(key)

        if cached is not None:

            return cached

        d = torch.linspace(-1, 1, depth, device=device, dtype=dtype)

        h = torch.linspace(-1, 1, height, device=device, dtype=dtype)

        w = torch.linspace(-1, 1, width, device=device, dtype=dtype)

        grid_d, grid_h, grid_w = torch.meshgrid(d, h, w, indexing="ij")

        axis_to_index = {"x": 0, "y": 1, "z": 2}

        dim_grids = (grid_d, grid_h, grid_w)

        grid_world = torch.empty(depth, height, width, 3, device=device, dtype=dtype)

        for dim_idx, axis_name in enumerate(self.tensor_axis_order):

            grid_world[..., axis_to_index[axis_name]] = dim_grids[dim_idx]

        grid_world = grid_world.reshape(-1, 3)

        self._grid_cache[key] = grid_world

        return grid_world



    def _build_rotation_grid(self, rotation_matrices, depth, height, width, device, dtype):

        bsz = rotation_matrices.size(0)

        axis_to_index = {"x": 0, "y": 1, "z": 2}

        base_world = self._base_world_grid(depth, height, width, device, dtype)

        src_world = torch.matmul(base_world.unsqueeze(0), rotation_matrices)

        src_dim = [src_world[..., axis_to_index[axis_name]] for axis_name in self.tensor_axis_order]

        return torch.stack([src_dim[2], src_dim[1], src_dim[0]], dim=-1).reshape(bsz, depth, height, width, 3)



    @staticmethod

    def _random_rotation_matrices(bsz, device, dtype):

        u1 = torch.rand(bsz, device=device, dtype=dtype)

        u2 = torch.rand(bsz, device=device, dtype=dtype)

        u3 = torch.rand(bsz, device=device, dtype=dtype)

        sqrt_1_u1 = torch.sqrt((1.0 - u1).clamp_min(0))

        sqrt_u1 = torch.sqrt(u1.clamp_min(0))

        two_pi = 2.0 * torch.pi

        qx = sqrt_1_u1 * torch.sin(two_pi * u2)

        qy = sqrt_1_u1 * torch.cos(two_pi * u2)

        qz = sqrt_u1 * torch.sin(two_pi * u3)

        qw = sqrt_u1 * torch.cos(two_pi * u3)

        xx, yy, zz = qx * qx, qy * qy, qz * qz

        xy, xz, yz = qx * qy, qx * qz, qy * qz

        wx, wy, wz = qw * qx, qw * qy, qw * qz

        rot = torch.empty(bsz, 3, 3, device=device, dtype=dtype)

        rot[:, 0, 0] = 1.0 - 2.0 * (yy + zz)

        rot[:, 0, 1] = 2.0 * (xy - wz)

        rot[:, 0, 2] = 2.0 * (xz + wy)

        rot[:, 1, 0] = 2.0 * (xy + wz)

        rot[:, 1, 1] = 1.0 - 2.0 * (xx + zz)

        rot[:, 1, 2] = 2.0 * (yz - wx)

        rot[:, 2, 0] = 2.0 * (xz - wy)

        rot[:, 2, 1] = 2.0 * (yz + wx)

        rot[:, 2, 2] = 1.0 - 2.0 * (xx + yy)

        return rot





class Stage2Dataset(Dataset):

    def __init__(self, data_dir, split="train", pocket_in_channels=5, target_cache_dir=None):

        self.data_dir = Path(data_dir)

        self.split = split

        self.pocket_in_channels = int(pocket_in_channels)

        self.target_cache_dir = Path(target_cache_dir) if target_cache_dir else None

        self.target_cache_index = self._load_target_cache_index()

        path_file = self.data_dir / f"{split}_paths.txt"

        if path_file.exists():

            with open(path_file, "r", encoding="utf-8") as handle:

                self.paths = [self.resolve_sample_path(line.strip()) for line in handle if line.strip()]

        else:

            split_dir = self.data_dir / split

            self.paths = sorted(split_dir.glob("*.pt")) or sorted(split_dir.glob("*.npz")) or sorted(split_dir.glob("*"))

        if not self.paths:

            raise FileNotFoundError(f"No {split} samples found under {self.data_dir}")



    def resolve_sample_path(self, value):

        path = Path(value)

        return path if path.is_absolute() else self.data_dir / path



    @staticmethod

    def _transform_ligand_ed(x):

        return torch.log1p(torch.clamp(x, min=0.0))



    @staticmethod

    def _transform_pocket(x):

        if x.ndim == 3:

            return torch.log1p(torch.clamp(x, min=0.0))

        x = x.clone()

        x[0] = torch.log1p(torch.clamp(x[0], min=0.0))

        return x



    def _load_pocket_channels_from_dir(self, ed_dir):

        channels = []

        for _, filename in POCKET_CHANNEL_FILES[: self.pocket_in_channels]:

            channel = np.load(ed_dir / filename)

            if channel.ndim != 3:

                raise ValueError(f"Expected 3D pocket channel in {ed_dir / filename}, got {channel.shape}")

            channels.append(channel)

        return np.stack(channels, axis=0)



    def _load_target_cache_index(self):

        if self.target_cache_dir is None:

            return {}

        manifest_path = self.target_cache_dir / f"{self.split}_manifest.json"

        if not manifest_path.exists():

            return {}

        with open(manifest_path, "r", encoding="utf-8") as handle:

            entries = json.load(handle)

        return {str(e["sample_path"]): Path(e["cache_path"]) for e in entries if "sample_path" in e and "cache_path" in e}



    def __len__(self):

        return len(self.paths)



    def _cache_path_for(self, path):

        if self.target_cache_dir is None:

            return None

        indexed = self.target_cache_index.get(str(path))

        if indexed is not None and indexed.exists():

            return indexed

        digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()

        split_path = self.target_cache_dir / self.split / f"{digest}.pt"

        if split_path.exists():

            return split_path

        return self.target_cache_dir / f"{digest}.pt"



    def __getitem__(self, idx):

        path = Path(self.paths[idx])

        if path.is_dir():

            ed_dir = path / "ed_arrays"

            pocket = self._load_pocket_channels_from_dir(ed_dir)

            ligand = np.load(ed_dir / "ligand_ED.npy")

            if ligand.ndim == 3:

                ligand = ligand[np.newaxis]

            item = {

                "pocket_ed": self._transform_pocket(torch.from_numpy(pocket).float()),

                "ligand_ed": self._transform_ligand_ed(torch.from_numpy(ligand).float()),

                "sample_path": str(path),

            }

        elif path.suffix == ".pt":

            data = torch.load(path, map_location="cpu", weights_only=False)

            item = {

                "pocket_ed": self._transform_pocket(data["pocket_ed"].float()),

                "ligand_ed": self._transform_ligand_ed(data["ligand_ed"].float()),

                "sample_path": str(path),

            }

        else:

            data = np.load(path)

            item = {

                "pocket_ed": self._transform_pocket(torch.from_numpy(data["pocket_ed"]).float()),

                "ligand_ed": self._transform_ligand_ed(torch.from_numpy(data["ligand_ed"]).float()),

                "sample_path": str(path),

            }

        cache_path = self._cache_path_for(path)

        if cache_path is not None and cache_path.exists():

            cached = torch.load(cache_path, map_location="cpu", weights_only=False)

            item["z_final_gt"] = cached["z_final_gt"].float()

        return item





def extract_stage1_target(stage1_model, ligand_ed, target_mode):

    if target_mode == "sample":

        return extract_stage1_latent_target(stage1_model, ligand_ed)

    return extract_stage1_mu_zfinal_target(stage1_model, ligand_ed)





def prepare_target(batch, stage1_model, ligand_ed, args, device, training):

    can_use_cache = args.stage1_target_mode == "mu" and "z_final_gt" in batch and (not training or args.so3_aug_prob <= 0)

    if can_use_cache:

        return batch["z_final_gt"].to(device, non_blocking=True)

    z_final_gt, _ = extract_stage1_target(stage1_model, ligand_ed, args.stage1_target_mode)

    return z_final_gt





def build_model(args, stage1_model, latent_stats, device):

    return Stage2DiffusionMuDiTZeroModel(

        vae_decoder=stage1_model.decoder,

        stage1_latent_modulator=stage1_model.latent_modulator,

        latent_channels=stage1_model.decoder.latent_dim,

        pocket_in_channels=args.pocket_in_channels,

        pocket_feat_channels=args.pocket_feat_channels,

        dim=args.dim,

        depth=args.depth,

        heads=args.heads,

        timesteps=args.timesteps,

        beta_start=args.beta_start,

        beta_end=args.beta_end,

        time_emb_dim=args.time_emb_dim,

        pocket_emb_dim=args.pocket_emb_dim,

        cond_emb_dim=args.cond_emb_dim,

        cross_attn_layers=args.cross_attn_layers,

        use_global_pocket_adaln=args.use_global_pocket_adaln,

        use_relative_distance_bias=args.use_relative_distance_bias,

        rel_pos_num_rbf=args.rel_pos_num_rbf,

        rel_pos_max_dist=args.rel_pos_max_dist,

        lambda_diff=args.lambda_diff,

        lambda_decode=args.lambda_decode,

        cond_drop_prob=args.cond_drop_prob,

        use_decode_checkpoint=True,

        decode_fg_weight=args.decode_fg_weight,

        decode_fg_threshold=args.decode_fg_threshold,

        decode_t_threshold=args.decode_t_threshold,

        latent_mean=None if latent_stats is None else latent_stats["channel_mean"],

        latent_std=None if latent_stats is None else latent_stats["channel_std"],

    ).to(device)





def train_one_epoch(model, stage1_model, loader, optimizer, scheduler, so3_aug, device, global_step, args, ema):

    model.train()

    stage1_model.eval()

    sums = {}

    for batch in loader:

        pocket_ed = batch["pocket_ed"].to(device, non_blocking=True)

        ligand_ed = batch["ligand_ed"].to(device, non_blocking=True)

        with torch.no_grad():

            if args.so3_aug_prob > 0:

                pocket_ed, ligand_ed = so3_aug(pocket_ed, ligand_ed)

            z_final_gt = prepare_target(batch, stage1_model, ligand_ed, args, device, training=True)



        amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()

        with amp_ctx:

            losses = model(pocket_ed, z_final_gt=z_final_gt, ligand_ed_gt=ligand_ed)

            loss = losses["loss"]



        optimizer.zero_grad(set_to_none=True)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        optimizer.step()

        scheduler.step()

        if ema is not None:

            ema.update(model)

        global_step += 1



        metrics = {k: v.item() for k, v in losses.items()}

        for key, value in metrics.items():

            sums[key] = sums.get(key, 0.0) + value

    return {k: v / max(len(loader), 1) for k, v in sums.items()}, global_step





@torch.no_grad()

def validate(model, stage1_model, loader, device, args):

    model.eval()

    stage1_model.eval()

    sums = {}

    for batch in loader:

        pocket_ed = batch["pocket_ed"].to(device, non_blocking=True)

        ligand_ed = batch["ligand_ed"].to(device, non_blocking=True)

        z_final_gt = prepare_target(batch, stage1_model, ligand_ed, args, device, training=False)

        losses = model(pocket_ed, z_final_gt=z_final_gt, ligand_ed_gt=ligand_ed)

        for key, value in losses.items():

            sums[key] = sums.get(key, 0.0) + value.item()

    return {k: v / max(len(loader), 1) for k, v in sums.items()}





def save_checkpoint(path, model, optimizer, scheduler, epoch, global_step, best_loss, val_metrics, args, ema):

    data = {

        "epoch": epoch,

        "global_step": global_step,

        "model_state_dict": model.state_dict(),

        "raw_model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "best_loss": best_loss,

        "val_metrics": val_metrics,

        "config": vars(args),

    }

    if ema is not None:

        data["ema_state_dict"] = ema.state_dict()

    torch.save(data, path)





def parse_args():

    parser = argparse.ArgumentParser(description="Train Stage2 diffusion_mu_dit_zero")

    parser.add_argument("--config", type=str, default="configs/stage2.yml")

    parser.add_argument("--data-dir", type=str, default=None)

    parser.add_argument("--stage1-ckpt", type=str, default=None)

    parser.add_argument("--latent-stats-path", type=str, default=None)

    parser.add_argument("--target-cache-dir", type=str, default=None)

    parser.add_argument("--stage1-target-mode", type=str, default=None, choices=["mu", "sample"])

    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])

    parser.add_argument("--save-dir", type=str, default=None)

    parser.add_argument("--exp-name", type=str, default=None)

    parser.add_argument("--resume", type=str, default=None)

    parser.add_argument("--batch-size", type=int, default=None)

    parser.add_argument("--epochs", type=int, default=None)

    parser.add_argument("--lr", type=float, default=None)

    parser.add_argument("--warmup-steps", type=int, default=None)

    parser.add_argument("--min-lr-ratio", type=float, default=None)

    parser.add_argument("--weight-decay", type=float, default=None)

    parser.add_argument("--num-workers", type=int, default=None)

    parser.add_argument("--grad-clip", type=float, default=None)

    parser.add_argument("--so3-aug-prob", type=float, default=None)

    parser.add_argument("--so3-tensor-axis-order", type=str, default=None, choices=["zyx", "xyz"])

    parser.add_argument("--val-freq", type=int, default=None)

    parser.add_argument("--seed", type=int, default=None)

    parser.add_argument("--ema-decay", type=float, default=None)

    return parser.parse_args()





def materialize_args(args, cfg):

    model_cfg = cfg.get("model", {})

    data_cfg = cfg.get("data", {})

    train_cfg = cfg.get("training", {})

    args.data_dir = resolve_path(pick(args.data_dir, data_cfg.get("data_dir", "data/stage2")))

    args.stage1_ckpt = resolve_path(pick(args.stage1_ckpt, model_cfg.get("stage1_checkpoint")))

    args.latent_stats_path = resolve_path(normalize_optional_path(pick(args.latent_stats_path, model_cfg.get("latent_stats_path"))))

    args.target_cache_dir = resolve_path(normalize_optional_path(pick(args.target_cache_dir, train_cfg.get("target_cache_dir"))))

    args.stage1_target_mode = pick(args.stage1_target_mode, train_cfg.get("stage1_target_mode", "mu"))

    args.save_dir = resolve_path(pick(args.save_dir, train_cfg.get("save_dir", "runs/stage2")))

    args.exp_name = pick(args.exp_name, train_cfg.get("exp_name")) or datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    args.batch_size = int(pick(args.batch_size, train_cfg.get("batch_size", 128)))

    args.epochs = int(pick(args.epochs, train_cfg.get("epochs", 200)))

    args.lr = float(pick(args.lr, train_cfg.get("lr", 1e-4)))

    args.warmup_steps = int(pick(args.warmup_steps, train_cfg.get("warmup_steps", 1000)))

    args.min_lr_ratio = float(pick(args.min_lr_ratio, train_cfg.get("min_lr_ratio", 0.01)))

    args.weight_decay = float(pick(args.weight_decay, train_cfg.get("weight_decay", 1e-4)))

    args.num_workers = int(pick(args.num_workers, train_cfg.get("num_workers", 8)))

    args.grad_clip = float(pick(args.grad_clip, train_cfg.get("grad_clip", 1.0)))

    args.so3_aug_prob = float(pick(args.so3_aug_prob, train_cfg.get("so3_aug_prob", 0.5)))

    args.so3_tensor_axis_order = pick(args.so3_tensor_axis_order, train_cfg.get("so3_tensor_axis_order", "xyz"))

    args.val_freq = int(pick(args.val_freq, train_cfg.get("val_freq", 1)))

    args.seed = int(pick(args.seed, train_cfg.get("seed", 42)))

    args.ema_decay = float(pick(args.ema_decay, train_cfg.get("ema_decay", 0.999)))

    args.pocket_in_channels = int(model_cfg.get("pocket_in_channels", 5))

    args.pocket_feat_channels = int(model_cfg.get("pocket_feat_channels", 192))

    args.dim = int(model_cfg.get("dim", 768))

    args.depth = int(model_cfg.get("depth", 12))

    args.heads = int(model_cfg.get("heads", 12))

    args.timesteps = int(model_cfg.get("timesteps", 1000))

    args.beta_start = float(model_cfg.get("beta_start", 0.0001))

    args.beta_end = float(model_cfg.get("beta_end", 0.02))

    args.time_emb_dim = int(model_cfg.get("time_emb_dim", 128))

    args.pocket_emb_dim = int(model_cfg.get("pocket_emb_dim", 512))

    args.cond_emb_dim = int(model_cfg.get("cond_emb_dim", 256))

    args.cross_attn_layers = int(model_cfg.get("cross_attn_layers", 4))

    args.use_global_pocket_adaln = bool(model_cfg.get("use_global_pocket_adaln", True))

    args.use_relative_distance_bias = bool(model_cfg.get("use_relative_distance_bias", True))

    args.rel_pos_num_rbf = int(model_cfg.get("rel_pos_num_rbf", 32))

    args.rel_pos_max_dist = float(model_cfg.get("rel_pos_max_dist", 9.0))

    args.lambda_diff = float(model_cfg.get("lambda_diff", 10.0))

    args.lambda_decode = float(model_cfg.get("lambda_decode", 1.0))

    args.decode_fg_weight = float(model_cfg.get("decode_fg_weight", 25.0))

    args.decode_fg_threshold = float(model_cfg.get("decode_fg_threshold", 0.05))

    args.decode_t_threshold = float(model_cfg.get("decode_t_threshold", 0.25))

    args.cond_drop_prob = float(model_cfg.get("cond_drop_prob", 0.1))

    return args





def main():

    args = parse_args()

    cfg = load_yaml(resolve_path(args.config))

    args = materialize_args(args, cfg)

    set_seed(args.seed)

    device = resolve_device(args.device)



    exp_dir = args.save_dir / args.exp_name

    checkpoint_dir = exp_dir / "checkpoints"

    log_dir = exp_dir / "logs"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    log_dir.mkdir(parents=True, exist_ok=True)

    with open(exp_dir / "config.json", "w", encoding="utf-8") as handle:

        json.dump({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, handle, indent=2)



    stage1_model, _ = load_stage1_model(args.stage1_ckpt, device)

    latent_stats = torch.load(args.latent_stats_path, map_location="cpu", weights_only=False) if args.latent_stats_path and args.latent_stats_path.exists() else None

    model = build_model(args, stage1_model, latent_stats, device)

    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None



    train_dataset = Stage2Dataset(args.data_dir, split="train", pocket_in_channels=args.pocket_in_channels, target_cache_dir=args.target_cache_dir)

    val_dataset = Stage2Dataset(args.data_dir, split="val", pocket_in_channels=args.pocket_in_channels, target_cache_dir=args.target_cache_dir)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    so3_aug = SO3RandomRotation(prob=args.so3_aug_prob, tensor_axis_order=args.so3_tensor_axis_order).to(device)



    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    total_steps = max(args.epochs * len(train_loader), 1)

    warmup_steps = min(max(args.warmup_steps, 0), max(total_steps - 1, 0))



    def lr_lambda(step):

        if warmup_steps > 0 and step < warmup_steps:

            return float(step + 1) / float(warmup_steps)

        progress = (step - warmup_steps) / float(max(total_steps - warmup_steps, 1))

        progress = min(max(progress, 0.0), 1.0)

        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))

        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine



    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

    start_epoch = 0

    global_step = 0

    best_loss = float("inf")

    if args.resume:

        ckpt = torch.load(resolve_path(args.resume), map_location="cpu", weights_only=False)

        model.load_state_dict(ckpt.get("raw_model_state_dict", ckpt.get("model_state_dict")), strict=False)

        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

        if ema is not None and "ema_state_dict" in ckpt:

            ema.load_state_dict(ckpt["ema_state_dict"])

        start_epoch = int(ckpt.get("epoch", -1)) + 1

        global_step = int(ckpt.get("global_step", 0))

        best_loss = float(ckpt.get("best_loss", best_loss))



    with open(log_dir / "train_log.jsonl", "a", encoding="utf-8") as log_file:

        for epoch in range(start_epoch, args.epochs):

            train_metrics, global_step = train_one_epoch(model, stage1_model, train_loader, optimizer, scheduler, so3_aug, device, global_step, args, ema)

            val_metrics = None

            if (epoch + 1) % args.val_freq == 0:

                if ema is not None:

                    backup = ema.store(model)

                    ema.copy_to(model)

                val_metrics = validate(model, stage1_model, val_loader, device, args)

                if ema is not None:

                    ema.restore(model, backup)

                best_loss = min(best_loss, float(val_metrics.get("loss", best_loss)))



            record = {"epoch": epoch + 1, "global_step": global_step, "train": train_metrics, "val": val_metrics, "best_loss": best_loss}

            val_loss = None if val_metrics is None else val_metrics.get("loss")

            print(

                f"epoch={epoch + 1} step={global_step} "

                f"train_loss={train_metrics.get('loss', float('nan')):.6f} "

                f"val_loss={val_loss if val_loss is not None else 'NA'} "

                f"best={best_loss:.6f}"

            )

            log_file.write(json.dumps(record) + "\n")

            log_file.flush()



            save_checkpoint(checkpoint_dir / "latest.pt", model, optimizer, scheduler, epoch, global_step, best_loss, val_metrics, args, ema)

            if val_metrics is not None and float(val_metrics.get("loss", float("inf"))) <= best_loss:

                save_checkpoint(checkpoint_dir / "best.pt", model, optimizer, scheduler, epoch, global_step, best_loss, val_metrics, args, ema)





if __name__ == "__main__":

    main()
