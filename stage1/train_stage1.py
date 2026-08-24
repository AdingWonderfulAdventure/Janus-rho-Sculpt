#!/usr/bin/env python





from __future__ import annotations



import argparse

import json

import math

import random

import sys

from contextlib import nullcontext

from datetime import datetime

from pathlib import Path



import numpy as np

import torch

import torch.nn as nn

import torch.nn.functional as F

import torch.optim as optim

import yaml

from torch.optim.lr_scheduler import LambdaLR

from torch.utils.data import DataLoader, WeightedRandomSampler, random_split





STAGE1_ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(STAGE1_ROOT))



torch.set_float32_matmul_precision("high")

torch.backends.cudnn.benchmark = True



from jrs_core.data.ed_dataset import EDDataset, MixedDataset, collate_fn  

from jrs_core.models import JRSDensityHybrid  

from jrs_core.samplers import QBMMCMCSampler  

from jrs_core.utils.label_generator import AuxiliaryLabelGenerator  





def load_yaml(path: Path) -> dict:

    with open(path, "r", encoding="utf-8") as handle:

        return yaml.safe_load(handle) or {}





def resolve_path(value, base=STAGE1_ROOT):

    if value is None:

        return None

    path = Path(value)

    if path.is_absolute():

        return path

    return (base / path).resolve()





def pick(cli_value, cfg_value, default=None):

    if cli_value is not None:

        return cli_value

    if cfg_value is not None:

        return cfg_value

    return default





def set_seed(seed: int):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)





def resolve_device(value: str):

    if value == "auto":

        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if value == "cuda" and not torch.cuda.is_available():

        return torch.device("cpu")

    return torch.device(value)





def to_jsonable(value):

    if isinstance(value, Path):

        return str(value)

    if isinstance(value, torch.device):

        return str(value)

    return value





class SO3RandomRotation(nn.Module):

    



    def __init__(self, prob=1.0, align_corners=True, box_size=48.0, tensor_axis_order="xyz"):

        super().__init__()

        self.prob = float(prob)

        self.align_corners = bool(align_corners)

        self.box_size = float(box_size)

        if tensor_axis_order not in {"zyx", "xyz"}:

            raise ValueError("tensor_axis_order must be 'zyx' or 'xyz'")

        self.tensor_axis_order = tensor_axis_order

        self._grid_cache = {}



    def forward(self, rho_p, rho_l, coords=None):

        if rho_l.ndim != 5:

            raise ValueError(f"Expected rho_l [B,C,D,H,W], got {tuple(rho_l.shape)}")

        batch, _, depth, height, width = rho_l.shape

        device = rho_l.device

        dtype = rho_l.dtype

        apply_mask = torch.rand(batch, device=device) < self.prob

        rot_mats = self._random_rotation_matrices(batch, device=device, dtype=dtype)

        eye = torch.eye(3, device=device, dtype=dtype).expand(batch, 3, 3)

        rot_mats = torch.where(apply_mask.view(batch, 1, 1), rot_mats, eye)

        grid = self._build_rotation_grid(rot_mats, depth, height, width, device, dtype)

        rho_l_out = F.grid_sample(

            rho_l,

            grid,

            mode="bilinear",

            padding_mode="zeros",

            align_corners=self.align_corners,

        )

        rho_p_out = None

        if rho_p is not None:

            rho_p_out = F.grid_sample(

                rho_p,

                grid,

                mode="bilinear",

                padding_mode="zeros",

                align_corners=self.align_corners,

            )

        coords_out = self._rotate_coords_batch(coords, rot_mats) if coords is not None else None

        return rho_p_out, rho_l_out, coords_out



    def _base_world_grid(self, depth, height, width, device, dtype):

        key = (depth, height, width, device.type, device.index, dtype, self.tensor_axis_order)

        cached = self._grid_cache.get(key)

        if cached is not None:

            return cached

        d_coords = torch.linspace(-1, 1, depth, device=device, dtype=dtype)

        h_coords = torch.linspace(-1, 1, height, device=device, dtype=dtype)

        w_coords = torch.linspace(-1, 1, width, device=device, dtype=dtype)

        grid_d, grid_h, grid_w = torch.meshgrid(d_coords, h_coords, w_coords, indexing="ij")

        axis_to_index = {"x": 0, "y": 1, "z": 2}

        dim_grids = (grid_d, grid_h, grid_w)

        grid_world = torch.empty(depth, height, width, 3, device=device, dtype=dtype)

        for dim_idx, axis_name in enumerate(self.tensor_axis_order):

            grid_world[..., axis_to_index[axis_name]] = dim_grids[dim_idx]

        grid_world = grid_world.reshape(-1, 3)

        self._grid_cache[key] = grid_world

        return grid_world



    def _build_rotation_grid(self, rotation_matrices, depth, height, width, device, dtype):

        batch = rotation_matrices.size(0)

        axis_to_index = {"x": 0, "y": 1, "z": 2}

        base_world = self._base_world_grid(depth, height, width, device, dtype)

        src_world = torch.matmul(base_world.unsqueeze(0), rotation_matrices)

        src_dim = [src_world[..., axis_to_index[axis_name]] for axis_name in self.tensor_axis_order]

        return torch.stack([src_dim[2], src_dim[1], src_dim[0]], dim=-1).reshape(batch, depth, height, width, 3)



    @staticmethod

    def _random_rotation_matrices(batch, device, dtype):

        u1 = torch.rand(batch, device=device, dtype=dtype)

        u2 = torch.rand(batch, device=device, dtype=dtype)

        u3 = torch.rand(batch, device=device, dtype=dtype)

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

        rot = torch.empty(batch, 3, 3, device=device, dtype=dtype)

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



    def _rotate_coords_batch(self, coords, rotation_matrices):

        if isinstance(coords, list):

            return [

                self._rotate_coords(c, rotation_matrices[i]) if c is not None and len(c) > 0 else c

                for i, c in enumerate(coords)

            ]

        return torch.stack([self._rotate_coords(coords[i], rotation_matrices[i]) for i in range(coords.size(0))])



    def _rotate_coords(self, coords, rotation_matrix):

        if coords is None or len(coords) == 0:

            return coords

        center = torch.tensor([(self.box_size - 1) / 2.0] * 3, device=coords.device, dtype=coords.dtype)

        coords_centered = coords - center

        coords_rotated = torch.matmul(coords_centered, rotation_matrix.to(coords.device).T) + center

        return torch.clamp(coords_rotated, 0.0, self.box_size)





def make_dataset(data_cfg):

    use_mixed = data_cfg.get("edbench_dir") or data_cfg.get("edbench_list")

    use_mixed = bool(use_mixed and data_cfg.get("protein_dir"))

    if use_mixed:

        return MixedDataset(

            edbench_dir=data_cfg.get("edbench_dir"),

            edbench_list=data_cfg.get("edbench_list"),

            protein_dir=data_cfg.get("protein_dir"),

            load_coords=True,

            transform=None,

            box_size=48.0,

        )

    if data_cfg.get("edbench_list") or data_cfg.get("edbench_dir"):

        return EDDataset(

            data_dir=data_cfg.get("edbench_dir"),

            dataset_type="edbench",

            load_coords=True,

            transform=None,

            sample_list_file=data_cfg.get("edbench_list"),

            box_size=48.0,

        )

    if data_cfg.get("protein_dir"):

        return EDDataset(

            data_dir=data_cfg.get("protein_dir"),

            dataset_type="protein",

            load_coords=True,

            transform=None,

            box_size=48.0,

        )

    if data_cfg.get("data_dir"):

        data_dir = Path(data_cfg["data_dir"])

        sample_dirs = [d for d in data_dir.iterdir() if d.is_dir()]

        if not sample_dirs:

            raise ValueError(f"No sample directories found in {data_dir}")

        first = sample_dirs[0]

        if (first / "ed_arrays" / "cctbx_ED.npy").exists():

            dataset_type = "edbench"

        elif (first / "ed_arrays" / "ligand_ED.npy").exists():

            dataset_type = "protein"

        else:

            pocket_dirs = [d for d in first.iterdir() if d.is_dir() and d.name.startswith("pocket_")]

            dataset_type = "protein" if pocket_dirs else "edbench"

        return EDDataset(

            data_dir=str(data_dir),

            dataset_type=dataset_type,

            load_coords=True,

            transform=None,

            box_size=48.0,

        )

    raise ValueError("Provide data.data_dir, data.edbench_dir/list, or data.protein_dir.")





def create_dataloaders(args):

    dataset = make_dataset(args.data)

    val_dataset = None

    if args.data.get("val_list"):

        val_dataset = EDDataset(

            data_dir=None,

            dataset_type="edbench",

            load_coords=True,

            sample_list_file=args.data["val_list"],

            box_size=48.0,

        )

    elif args.data.get("val_dir"):

        val_dataset = EDDataset(

            data_dir=args.data["val_dir"],

            dataset_type="edbench",

            load_coords=True,

            box_size=48.0,

        )

    elif float(args.data.get("val_split", 0.0)) > 0:

        val_size = int(len(dataset) * float(args.data["val_split"]))

        if val_size > 0:

            train_size = len(dataset) - val_size

            dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(args.seed))



    sampler = None

    shuffle = True

    if args.data.get("use_weighted_sampling") and hasattr(dataset, "datasets") and len(dataset.datasets) == 2:

        n_a = len(dataset.datasets[0])

        n_b = len(dataset.datasets[1])

        weights = [1.0] * n_a + [float(args.data.get("protein_weight", 1.0))] * n_b

        sampler = WeightedRandomSampler(weights=weights, num_samples=n_a + n_b, replacement=True)

        shuffle = False



    train_loader = DataLoader(

        dataset,

        batch_size=int(args.data["batch_size"]),

        shuffle=shuffle,

        sampler=sampler,

        num_workers=int(args.data["num_workers"]),

        pin_memory=args.device.type == "cuda",

        drop_last=True,

        collate_fn=collate_fn,

        persistent_workers=False,

        prefetch_factor=2 if int(args.data["num_workers"]) > 0 else None,

    )

    val_loader = None

    if val_dataset is not None:

        val_loader = DataLoader(

            val_dataset,

            batch_size=int(args.data["batch_size"]),

            shuffle=False,

            num_workers=int(args.data["num_workers"]),

            pin_memory=args.device.type == "cuda",

            drop_last=False,

            collate_fn=collate_fn,

            persistent_workers=False,

            prefetch_factor=2 if int(args.data["num_workers"]) > 0 else None,

        )

    return train_loader, val_loader





def build_model_config(cfg):

    merged = {}

    merged.update(cfg.get("model", {}))

    merged.update(cfg.get("loss", {}))

    return merged





def optimizer_groups(model, args):

    vae_params = []

    prior_j_params = []

    prior_h_params = []

    for name, param in model.named_parameters():

        if "hybrid_prior.h" in name:

            prior_h_params.append(param)

        elif "hybrid_prior" in name:

            prior_j_params.append(param)

        else:

            vae_params.append(param)

    lr = float(args.training["lr"])

    prior_lr = lr * float(args.training.get("qbm_prior_lr_multiplier", 1.0))

    prior_wd = float(args.training.get("qbm_prior_weight_decay", 1e-3))

    return [

        {"params": vae_params, "lr": lr, "weight_decay": 0.0},

        {"params": prior_j_params, "lr": prior_lr, "weight_decay": prior_wd},

        {"params": prior_h_params, "lr": prior_lr, "weight_decay": prior_wd},

    ]





def make_scheduler(optimizer, args, steps_per_epoch):

    epochs = int(args.training["epochs"])

    total_steps = max(steps_per_epoch * epochs, 1)

    warmup_steps = int(args.training.get("lr_warmup_steps", 1000))

    decay_steps = int(args.training.get("lr_decay_steps", 0)) or total_steps

    lr = float(args.training["lr"])

    lr_min = float(args.training.get("lr_min", 1e-6))



    def lr_lambda(step):

        if step < warmup_steps:

            return 0.1 + 0.9 * float(step) / float(max(warmup_steps, 1))

        if step < decay_steps:

            progress = float(step - warmup_steps) / float(max(decay_steps - warmup_steps, 1))

            return max(lr_min / lr, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return lr_min / lr



    return LambdaLR(optimizer, lr_lambda)





def prepare_batch(batch, device, rotation):

    ligand_ed = batch["ligand_ed"].to(device, non_blocking=True)

    coords = batch.get("coords")

    atom_types = batch.get("atom_types")

    if isinstance(coords, list):

        coords = [c.to(device, non_blocking=True) if c is not None else None for c in coords]

        atom_types = [a.to(device, non_blocking=True) if a is not None else None for a in atom_types]

    elif coords is not None:

        coords = coords.to(device, non_blocking=True)

        atom_types = atom_types.to(device, non_blocking=True)



    with torch.no_grad():

        _, ligand_ed, coords = rotation(None, ligand_ed, coords)

    return ligand_ed, coords, atom_types





def build_aux_labels(label_gen, coords, atom_types, device, enabled):

    if not enabled or coords is None:

        return None, None

    if not isinstance(coords, list):

        coords = [coords]

        atom_types = [atom_types]

    labels, weights = label_gen.generate_atom_type_labels_regression_12x12x12(

        coords,

        atom_types,

        sigma_label=4.0,

        sigma_weight=4.0,

        base_weight=2.0,

        max_weight=25.0,

    )

    return labels.to(device), weights.to(device)





def tensor_scalar(value):

    if not torch.is_tensor(value):

        return float(value)

    if value.dim() > 0:

        value = value.mean()

    return float(value.detach().cpu().item())





def train_one_epoch(model, loader, optimizer, scheduler, qbm_sampler, label_gen, rotation, args, epoch, global_step):

    model.train()

    sums = {}

    device = args.device

    use_aux = bool(args.data.get("use_aux", False))

    amp_ctx = (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)) if device.type == "cuda" else nullcontext

    for batch in loader:

        ligand_ed, coords, atom_types = prepare_batch(batch, device, rotation)

        atom_labels, atom_weights = build_aux_labels(label_gen, coords, atom_types, device, use_aux)

        model.global_step = global_step

        with amp_ctx():

            output = model(

                ligand_ed,

                coords_list=coords if isinstance(coords, list) else None,

                atom_types_list=atom_types if isinstance(atom_types, list) else None,

                atom_labels_6x6x6=atom_labels,

                atom_weights_6x6x6=atom_weights,

                qbm_sampler=qbm_sampler,

                return_details=False,

            )

            loss = output["loss"]

            if loss.dim() > 0:

                loss = loss.mean()



        optimizer.zero_grad(set_to_none=True)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.training["grad_clip"]))

        optimizer.step()

        scheduler.step()

        with torch.no_grad():

            model.hybrid_prior.J.mul_(1.0 - float(args.loss.get("j_weight_decay", 0.01)) * float(args.training["lr"]))



        global_step += 1

        model.global_step = global_step

        for key in ("loss", "loss_recon", "loss_kl_content", "loss_entropy_term", "loss_contrastive", "loss_mask", "loss_aux", "loss_grad"):

            if key in output:

                sums[key] = sums.get(key, 0.0) + tensor_scalar(output[key])

    denom = max(len(loader), 1)

    return {k: v / denom for k, v in sums.items()}, global_step





@torch.no_grad()

def validate(model, loader, label_gen, rotation, args):

    model.eval()

    sums = {}

    device = args.device

    use_aux = bool(args.data.get("use_aux", False))

    for batch in loader:

        ligand_ed, coords, atom_types = prepare_batch(batch, device, rotation)

        atom_labels, atom_weights = build_aux_labels(label_gen, coords, atom_types, device, use_aux)

        output = model(

            ligand_ed,

            coords_list=coords if isinstance(coords, list) else None,

            atom_types_list=atom_types if isinstance(atom_types, list) else None,

            atom_labels_6x6x6=atom_labels,

            atom_weights_6x6x6=atom_weights,

            qbm_sampler=None,

            return_details=False,

            compute_kl_metrics=False,

        )

        for key in ("loss", "loss_recon", "loss_kl_content", "loss_mask", "loss_aux", "loss_grad"):

            if key in output:

                sums[key] = sums.get(key, 0.0) + tensor_scalar(output[key])

    denom = max(len(loader), 1)

    return {k: v / denom for k, v in sums.items()}





def save_checkpoint(path, model, optimizer, scheduler, epoch, global_step, best_loss, cfg, sampler_stats):

    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(

        {

            "epoch": epoch,

            "global_step": global_step,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "scheduler_state_dict": scheduler.state_dict(),

            "best_loss": best_loss,

            "config": cfg,

            "sampler": sampler_stats,

        },

        path,

    )





def parse_args():

    parser = argparse.ArgumentParser(description="Train Stage1 with MCMC-only QBM sampling")

    parser.add_argument("--config", type=str, default="configs/stage1.yml")

    parser.add_argument("--data-dir", type=str, default=None)

    parser.add_argument("--edbench-dir", type=str, default=None)

    parser.add_argument("--edbench-list", type=str, default=None)

    parser.add_argument("--protein-dir", type=str, default=None)

    parser.add_argument("--val-dir", type=str, default=None)

    parser.add_argument("--val-list", type=str, default=None)

    parser.add_argument("--output-dir", type=str, default=None)

    parser.add_argument("--exp-name", type=str, default=None)

    parser.add_argument("--resume", type=str, default=None)

    parser.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda"])

    parser.add_argument("--batch-size", type=int, default=None)

    parser.add_argument("--epochs", type=int, default=None)

    parser.add_argument("--num-workers", type=int, default=None)

    parser.add_argument("--mcmc-steps", type=int, default=None)

    parser.add_argument("--mcmc-buffer-size", type=int, default=None)

    parser.add_argument("--seed", type=int, default=None)

    return parser.parse_args()





def materialize_args(cli, cfg):

    class Args:

        pass



    args = Args()

    args.config = resolve_path(cli.config)

    args.model = dict(cfg.get("model", {}))

    args.loss = dict(cfg.get("loss", {}))

    args.mcmc = dict(cfg.get("mcmc", {}))

    args.data = dict(cfg.get("data", {}))

    args.training = dict(cfg.get("training", {}))



    for key, attr in [

        ("data_dir", "data_dir"),

        ("edbench_dir", "edbench_dir"),

        ("edbench_list", "edbench_list"),

        ("protein_dir", "protein_dir"),

        ("val_dir", "val_dir"),

        ("val_list", "val_list"),

    ]:

        value = pick(getattr(cli, attr), args.data.get(key))

        args.data[key] = str(resolve_path(value)) if value else None

    if cli.batch_size is not None:

        args.data["batch_size"] = cli.batch_size

    if cli.num_workers is not None:

        args.data["num_workers"] = cli.num_workers

    if cli.epochs is not None:

        args.training["epochs"] = cli.epochs

    if cli.output_dir is not None:

        args.training["output_dir"] = cli.output_dir

    if cli.exp_name is not None:

        args.training["exp_name"] = cli.exp_name

    if cli.device is not None:

        args.training["device"] = cli.device

    if cli.seed is not None:

        args.training["seed"] = cli.seed

    if cli.mcmc_steps is not None:

        args.mcmc["num_steps"] = cli.mcmc_steps

    if cli.mcmc_buffer_size is not None:

        args.mcmc["buffer_size"] = cli.mcmc_buffer_size

    args.resume = resolve_path(cli.resume) if cli.resume else None

    args.seed = int(args.training.get("seed", 42))

    args.device = resolve_device(str(args.training.get("device", "auto")))

    args.output_dir = resolve_path(args.training.get("output_dir", "runs/stage1"))

    args.exp_name = args.training.get("exp_name") or datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    return args





def main():

    cli = parse_args()

    cfg = load_yaml(resolve_path(cli.config))

    args = materialize_args(cli, cfg)

    set_seed(args.seed)



    exp_dir = args.output_dir / args.exp_name

    ckpt_dir = exp_dir / "checkpoints"

    log_dir = exp_dir / "logs"

    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log_dir.mkdir(parents=True, exist_ok=True)



    model_cfg = build_model_config({"model": args.model, "loss": args.loss})

    model_cfg["training_script"] = "train_stage1.py"

    model = JRSDensityHybrid(model_cfg).to(args.device)

    optimizer = optim.AdamW(optimizer_groups(model, args))



    train_loader, val_loader = create_dataloaders(args)

    scheduler = make_scheduler(optimizer, args, len(train_loader))



    start_epoch = 0

    global_step = 0

    best_loss = float("inf")

    if args.resume:

        ckpt = torch.load(args.resume, map_location=args.device, weights_only=False)

        model.load_state_dict(ckpt["model_state_dict"])

        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

        if "scheduler_state_dict" in ckpt:

            scheduler.load_state_dict(ckpt["scheduler_state_dict"])

        start_epoch = int(ckpt.get("epoch", -1)) + 1

        global_step = int(ckpt.get("global_step", 0))

        best_loss = float(ckpt.get("best_loss", best_loss))



    qbm_sampler = QBMMCMCSampler(

        model.hybrid_prior,

        device=args.device,

        buffer_size=int(args.mcmc.get("buffer_size", 1024)),

        mcmc_num_steps=int(args.mcmc.get("num_steps", 2)),

    )

    qbm_sampler.set_steps_per_epoch(len(train_loader))

    rotation = SO3RandomRotation(prob=float(args.training.get("so3_aug_prob", 0.99)), box_size=48.0).to(args.device)

    label_gen = AuxiliaryLabelGenerator(grid_size=int(args.model.get("grid_size", 6)), box_size=48.0, num_atom_types=int(args.model.get("num_atom_types", 4)))



    run_config = {

        "model": args.model,

        "loss": args.loss,

        "mcmc": args.mcmc,

        "data": args.data,

        "training": args.training,

        "device": str(args.device),

        "config": str(args.config),

    }

    with open(exp_dir / "config.json", "w", encoding="utf-8") as handle:

        json.dump(run_config, handle, indent=2, default=to_jsonable)



    print(f"Stage1 MCMC-only training: {exp_dir}")

    print(f"device={args.device} batch_size={args.data['batch_size']} mcmc_steps={args.mcmc.get('num_steps', 2)}")



    log_path = log_dir / "metrics.jsonl"

    epochs = int(args.training["epochs"])

    val_freq = int(args.training.get("val_freq", 1))

    with open(log_path, "a", encoding="utf-8") as log_file:

        for epoch in range(start_epoch, epochs):

            qbm_sampler.reset_epoch_counter()

            train_metrics, global_step = train_one_epoch(

                model, train_loader, optimizer, scheduler, qbm_sampler, label_gen, rotation, args, epoch, global_step

            )

            val_metrics = None

            improved = False

            if val_loader is not None and (epoch + 1) % val_freq == 0:

                val_metrics = validate(model, val_loader, label_gen, rotation, args)

                val_loss_value = float(val_metrics.get("loss", best_loss))

                improved = val_loss_value <= best_loss

                best_loss = min(best_loss, val_loss_value)

            record = {

                "epoch": epoch + 1,

                "global_step": global_step,

                "train": train_metrics,

                "val": val_metrics,

                "best_loss": best_loss,

                "sampler": qbm_sampler.get_statistics(),

                "lr": scheduler.get_last_lr()[0],

            }

            val_loss = None if val_metrics is None else val_metrics.get("loss")

            print(

                f"epoch={epoch + 1} step={global_step} "

                f"train_loss={train_metrics.get('loss', float('nan')):.6f} "

                f"val_loss={val_loss if val_loss is not None else 'NA'} "

                f"best={best_loss:.6f}"

            )

            log_file.write(json.dumps(record) + "\n")

            log_file.flush()



            save_checkpoint(ckpt_dir / "latest.pt", model, optimizer, scheduler, epoch, global_step, best_loss, run_config, qbm_sampler.get_statistics())

            if improved:

                save_checkpoint(ckpt_dir / "best.pt", model, optimizer, scheduler, epoch, global_step, best_loss, run_config, qbm_sampler.get_statistics())





if __name__ == "__main__":

    main()

