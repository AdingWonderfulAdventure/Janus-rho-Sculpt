from __future__ import annotations



from typing import Iterable



import torch

from pytorch_lightning import LightningModule, Trainer

from pytorch_lightning.callbacks import Callback

from pytorch_lightning.utilities.rank_zero import rank_zero_warn



try:

    from torch_ema import ExponentialMovingAverage as TorchEMA

except Exception:  

    TorchEMA = None





class _FallbackEMA:

    def __init__(self, parameters: Iterable[torch.nn.Parameter], decay: float):

        self.decay = float(decay)

        self._params = [param for param in parameters if param.requires_grad]

        self._shadow_params = [param.detach().clone() for param in self._params]

        self._collected_params: list[torch.Tensor] | None = None



    @torch.no_grad()

    def update(self):

        one_minus = 1.0 - self.decay

        for shadow, param in zip(self._shadow_params, self._params):

            value = param.detach()

            if shadow.device != value.device or shadow.dtype != value.dtype:

                shadow.data = shadow.to(device=value.device, dtype=value.dtype)

            if torch.is_floating_point(shadow):

                shadow.mul_(self.decay).add_(value, alpha=one_minus)

            else:

                shadow.copy_(value)



    @torch.no_grad()

    def store(self):

        self._collected_params = [param.detach().clone() for param in self._params]



    @torch.no_grad()

    def copy_to(self):

        for shadow, param in zip(self._shadow_params, self._params):

            param.data.copy_(shadow.data)



    @torch.no_grad()

    def restore(self):

        if self._collected_params is None:

            return

        for collected, param in zip(self._collected_params, self._params):

            param.data.copy_(collected.data)

        self._collected_params = None



    def load_state_dict(self, state_dict):

        shadow_params = state_dict.get("shadow_params")

        if shadow_params is None:

            return

        if len(shadow_params) != len(self._shadow_params):

            raise ValueError(

                f"EMA state mismatch: got {len(shadow_params)} params, expected {len(self._shadow_params)}"

            )

        for dst, src in zip(self._shadow_params, shadow_params):

            dst.data.copy_(src.data.to(device=dst.device, dtype=dst.dtype))



    def state_dict(self):

        return {

            "decay": self.decay,

            "shadow_params": [param.detach().clone() for param in self._shadow_params],

        }





class ExponentialMovingAverage(Callback):

    



    def __init__(self, decay: float, *args, **kwargs):

        self.decay = float(decay)

        self.ema = None

        self._to_load = None



    def _build_ema(self, pl_module: LightningModule):

        if TorchEMA is not None:

            return TorchEMA(pl_module.parameters(), decay=self.decay)

        return _FallbackEMA(pl_module.parameters(), decay=self.decay)



    def on_fit_start(self, trainer, pl_module: LightningModule):

        if self.ema is None:

            self.ema = self._build_ema(pl_module)

        if self._to_load is not None:

            try:

                self.ema.load_state_dict(self._to_load)

            except (KeyError, ValueError, AssertionError) as exc:

                rank_zero_warn(

                    f"Skipping incompatible EMA state from checkpoint and reinitializing EMA: {exc}"

                )

            self._to_load = None



        self.ema.store()

        self.ema.copy_to()



    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:

        self.ema.restore()



    def on_train_batch_end(self, trainer, pl_module, *args, **kwargs):

        self.ema.update()



    def on_validation_epoch_start(self, trainer, pl_module: LightningModule, *args, **kwargs):

        self.ema.store()

        self.ema.copy_to()



    def load_state_dict(self, state_dict):

        if "exponential_moving_average" in state_dict:

            ema_state = state_dict["exponential_moving_average"]

            if isinstance(ema_state, dict) and (

                "num_updates" not in ema_state or "collected_params" not in ema_state

            ):

                ema_state = dict(ema_state)

                ema_state.setdefault("num_updates", None)

                ema_state.setdefault("collected_params", None)

            if self.ema is None:

                self._to_load = ema_state

            else:

                self.ema.load_state_dict(ema_state)



    def state_dict(self):

        return {"exponential_moving_average": self.ema.state_dict()}

