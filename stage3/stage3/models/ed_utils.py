from __future__ import annotations



import sys

from pathlib import Path



import torch

import torch.nn as nn

import torch.nn.functional as F



_UPLOAD_ROOT = Path(__file__).resolve().parents[3]

_STAGE3_ROOT = Path(__file__).resolve().parents[2]

_STAGE1_ROOT = _UPLOAD_ROOT / "stage1"

for path in (_UPLOAD_ROOT, _STAGE1_ROOT):

    if str(path) not in sys.path:

        sys.path.append(str(path))



DEFAULT_FROZEN_ED_BACKBONE_CKPT = _STAGE1_ROOT / "checkpoints" / "stage1.pt"





def _resolve_checkpoint_path(ckpt_path: str | Path) -> Path:

    raw_path = Path(ckpt_path)

    candidates = [raw_path] if raw_path.is_absolute() else [

        Path.cwd() / raw_path,

        _STAGE3_ROOT / raw_path,

        _UPLOAD_ROOT / raw_path,

    ]

    for candidate in candidates:

        resolved = candidate.resolve()

        if resolved.exists():

            return resolved

    return candidates[0].resolve()





def _load_dual_scale_shared_backbone_class():

    try:

        from jrs_core.modules.hybrid_encoder import DualScaleSharedBackbone

    except ImportError as exc:

        raise ImportError(

            "Stage3 global ED backbone requires the Stage1/JRS package. "

            "Place the jrs_core package on PYTHONPATH or disable mol_fm.use_global_ed."

        ) from exc

    return DualScaleSharedBackbone





class FrozenFused24Backbone(nn.Module):

    def __init__(self, ckpt_path: str | Path) -> None:

        super().__init__()

        path = _resolve_checkpoint_path(ckpt_path)

        if not path.exists():

            raise FileNotFoundError(f"Frozen ED backbone checkpoint not found: {path}")



        backbone = _load_dual_scale_shared_backbone_class()()

        payload = torch.load(path, map_location="cpu", weights_only=False)

        state_dict = payload.get("model_state_dict") or payload.get("model") or payload.get("state_dict") or payload

        prefix = "encoder.shared_backbone."

        shared_state = {str(k)[len(prefix):]: v for k, v in state_dict.items() if str(k).startswith(prefix)}

        if not shared_state:

            raise KeyError(f"Checkpoint does not contain shared_backbone weights: {path}")

        backbone.load_state_dict(shared_state, strict=True)



        self.global_stem = backbone.global_stem

        self.global_norm = backbone.global_norm

        self.global_down1 = backbone.global_down1

        self.global_res1 = backbone.global_res1

        self.global_se1 = backbone.global_se1

        self.focus_stem = backbone.focus_stem

        self.focus_norm = backbone.focus_norm

        self.focus_down1 = backbone.focus_down1

        self.focus_res1 = backbone.focus_res1

        self.focus_se1 = backbone.focus_se1

        self.fuse_se = backbone.fuse_se

        self.fuse_conv = backbone.fuse_conv



        for param in self.parameters():

            param.requires_grad = False

        self.eval()



    def forward(self, x: torch.Tensor) -> torch.Tensor:

        with torch.no_grad():

            g = self.global_stem(x)

            g = F.silu(self.global_norm(g))

            g = self.global_down1(g)

            g = self.global_res1(g)

            g = self.global_se1(g)



            x_center = x[:, :, 12:36, 12:36, 12:36]

            f = self.focus_stem(x_center)

            f = F.silu(self.focus_norm(f))

            f = self.focus_down1(f)

            f = self.focus_res1(f)

            f = self.focus_se1(f)

            f_pad = F.pad(f, (6, 6, 6, 6, 6, 6))



            h = torch.cat([g, f_pad], dim=1)

            h = self.fuse_se(h)

            h = self.fuse_conv(h)

        return h

