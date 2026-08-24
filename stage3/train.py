import argparse
from pathlib import Path
from pathlib import PosixPath
from uuid import uuid4

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import TQDMProgressBar
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.utilities import rank_zero_only

from stage3.data_processing.data_module import MoleculeDataModule
from stage3.model_utils.load import data_module_from_config, model_from_config, read_config_file
from stage3.models.stage3 import Stage3

try:
    from stage3.utils.ema import ExponentialMovingAverage
except ImportError:
    ExponentialMovingAverage = None


torch.serialization.add_safe_globals([PosixPath])


def parse_args():
    parser = argparse.ArgumentParser(description="Stage3 training")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seed-model", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    if args.config is not None and args.resume is not None:
        raise ValueError("Specify --config or --resume, not both.")
    if args.config is None and args.resume is None:
        raise ValueError("Specify --config for a new run or --resume for an existing run.")
    return args


def resolve_run(args):
    if args.resume is None:
        return args.config, None, None
    if args.resume.is_dir():
        run_dir = args.resume
        ckpt_file = run_dir / "checkpoints" / "last.ckpt"
    elif args.resume.is_file():
        run_dir = args.resume.parent.parent
        ckpt_file = args.resume
    else:
        raise ValueError("--resume must be a run directory or checkpoint file.")
    return run_dir / "config.yaml", str(ckpt_file), run_dir


if __name__ == "__main__":
    args = parse_args()

    if args.seed is not None:
        pl.seed_everything(args.seed)

    config_file, ckpt_file, run_dir = resolve_run(args)
    config = read_config_file(config_file)

    matmul_precision = config["training"].get("matmul_precision")
    if matmul_precision:
        torch.set_float32_matmul_precision(str(matmul_precision))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    output_dir = Path(config["training"].get("output_dir", "runs/stage3"))
    output_dir.mkdir(parents=True, exist_ok=True)

    if run_dir is None:
        run_id = uuid4().hex[:8]
        run_name = config["training"].get("run_name", Path(config_file).stem)
        run_dir = output_dir / f"{run_name}_{run_id}"
        if rank_zero_only.rank == 0:
            run_dir.mkdir(parents=True, exist_ok=True)
            config["resume"] = {"run_id": run_id, "run_name": run_name}
            with open(run_dir / "config.yaml", "w") as handle:
                yaml.safe_dump(config, handle, sort_keys=False)
            print("Results are being written to:", run_dir)
    else:
        run_name = config.get("resume", {}).get("run_name", run_dir.name)

    logger = CSVLogger(save_dir=str(output_dir), name=run_name)

    checkpoint_config = config["checkpointing"]
    checkpoint_config["dirpath"] = str(run_dir / "checkpoints")
    checkpoint_callback = pl.callbacks.ModelCheckpoint(**checkpoint_config)

    data_module: MoleculeDataModule = data_module_from_config(config)
    model: Stage3 = model_from_config(config, seed_ckpt=args.seed_model)

    trainer_config = config["training"]["trainer_args"]
    trainer_config["val_check_interval"] = config["training"]["evaluation"]["val_loss_interval"]
    trainer_config["check_val_every_n_epoch"] = 1
    trainer_config["use_distributed_sampler"] = True

    if args.debug:
        trainer_config["limit_train_batches"] = 100
        refresh_rate = 1
    else:
        refresh_rate = 20

    callbacks = [checkpoint_callback, TQDMProgressBar(refresh_rate=refresh_rate)]
    if config["training"].get("ema_decay", 0) > 0:
        if ExponentialMovingAverage is None:
            raise ImportError("EMA requested but the EMA callback is unavailable.")
        callbacks.append(ExponentialMovingAverage(decay=config["training"]["ema_decay"]))

    trainer = pl.Trainer(logger=logger, **trainer_config, callbacks=callbacks)
    trainer.fit(model, datamodule=data_module, ckpt_path=ckpt_file)
