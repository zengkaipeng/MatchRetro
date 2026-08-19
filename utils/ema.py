import math
from contextlib import contextmanager
from typing import Callable, Dict, Optional

import torch
import torch.nn as nn


def build_ema_scheduler_from_config(
    config: Optional[Dict]
) -> Optional[Callable[[int], float]]:
    if config is None:
        return None

    schedule = config.get("schedule", "cosine_ramp")
    min_scale = float(config.get("min_scale", 0.0))
    max_scale = float(config.get("max_scale", 1.0))

    if not (0.0 <= min_scale <= max_scale):
        raise ValueError(
            "EMA scheduler requires 0 <= min_scale <= max_scale, got "
            f"{min_scale} and {max_scale}"
        )

    def _constant(_step: int) -> float:
        return max_scale

    if schedule in {"constant", "const"}:
        return _constant

    if "step_upper" not in config:
        return None

    step_start = int(config.get("step_start", 0))
    step_upper = int(config["step_upper"])
    if step_upper <= step_start:
        raise ValueError(
            f"EMA scheduler requires step_upper > step_start, got "
            f"{step_upper} <= {step_start}"
        )

    def _linear(step: int) -> float:
        if step < step_start:
            return min_scale
        if step >= step_upper:
            return max_scale
        alpha = (step - step_start) / (step_upper - step_start)
        return min_scale + (max_scale - min_scale) * alpha

    def _cosine(step: int) -> float:
        if step < step_start:
            return min_scale
        if step >= step_upper:
            return max_scale
        alpha = (step - step_start) / (step_upper - step_start)
        return min_scale + 0.5 * (max_scale - min_scale) * (
            1 - math.cos(math.pi * alpha)
        )

    if schedule in {"linear", "linear_ramp"}:
        return _linear
    if schedule in {"cosine", "cosine_ramp"}:
        return _cosine
    raise ValueError(f"Unsupported EMA schedule '{schedule}'")


class EMAWrapper:
    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
        lambda_scheduler: Optional[Callable[[int], float]] = None,
    ):
        self.model = model
        self.decay = float(decay)
        self.lambda_scheduler = lambda_scheduler
        self.backup: Dict[str, torch.Tensor] = {}
        self.shadow_params: Dict[str, torch.Tensor] = {}
        self.shadow_buffers: Dict[str, torch.Tensor] = {}
        self.update_counts = 0

        self.param_items = [
            (name, param)
            for name, param in self.model.named_parameters()
            if param.is_floating_point() or param.is_complex()
        ]
        self.buffer_items = [
            (name, buff)
            for name, buff in self.model.named_buffers()
            if buff.is_floating_point() or buff.is_complex()
        ]
        self.required_para_names = {name for name, _ in self.param_items}
        self.required_buffer_names = {name for name, _ in self.buffer_items}

    def as_state_dict(self) -> Dict[str, torch.Tensor]:
        state_dict = {}
        for name, param in self.shadow_params.items():
            state_dict[name] = param.clone()
        for name, buff in self.shadow_buffers.items():
            state_dict[name] = buff.clone()
        return state_dict

    def from_state_dict(
        self, state_dict: Dict[str, torch.Tensor], step: int
    ) -> None:
        incoming_names = set(state_dict)
        required_names = self.required_para_names | self.required_buffer_names
        unknown_names = incoming_names - required_names
        missing_names = required_names - incoming_names
        expected_shapes = {
            name: value.shape
            for name, value in self.param_items + self.buffer_items
        }
        mismatched_shapes = {
            name for name in incoming_names & required_names
            if state_dict[name].shape != expected_shapes[name]
        }
        if unknown_names or mismatched_shapes or (state_dict and missing_names):
            details = []
            if unknown_names:
                details.append(
                    "unexpected keys: " + ", ".join(sorted(unknown_names))
                )
            if missing_names:
                details.append(
                    "missing keys: " + ", ".join(sorted(missing_names))
                )
            if mismatched_shapes:
                details.append(
                    "incompatible tensor shapes: "
                    + ", ".join(sorted(mismatched_shapes))
                )
            raise ValueError(
                "EMA state is incompatible with the current model ("
                + "; ".join(details)
                + ")"
            )

        self.shadow_params = {}
        self.shadow_buffers = {}
        for k, v in state_dict.items():
            if k in self.required_para_names:
                self.shadow_params[k] = v.clone()
            if k in self.required_buffer_names:
                self.shadow_buffers[k] = v.clone()
        self.update_counts = step

    @torch.no_grad()
    def direct_copy_from_online(self) -> None:
        for name, param in self.param_items:
            if name not in self.shadow_params:
                self.shadow_params[name] = param.detach().clone()
            else:
                self.shadow_params[name].copy_(param.detach())
        for name, buff in self.buffer_items:
            if name not in self.shadow_buffers:
                self.shadow_buffers[name] = buff.detach().clone()
            else:
                self.shadow_buffers[name].copy_(buff.detach())

    @torch.no_grad()
    def lerp_with_online(self, decay: float) -> None:
        if not self.shadow_params and not self.shadow_buffers:
            self.direct_copy_from_online()
            return

        for name, param in self.param_items:
            if name in self.shadow_params:
                self.shadow_params[name].lerp_(param.detach(), 1 - decay)
        for name, buff in self.buffer_items:
            if name in self.shadow_buffers:
                self.shadow_buffers[name].lerp_(buff.detach(), 1 - decay)

    @torch.no_grad()
    def update(self) -> None:
        self.update_counts += 1
        if not self.shadow_params and not self.shadow_buffers:
            self.direct_copy_from_online()
            return

        scale = 1.0
        if self.lambda_scheduler is not None:
            scale = float(self.lambda_scheduler(self.update_counts))
        this_decay = scale * self.decay
        if this_decay <= 0:
            self.direct_copy_from_online()
        else:
            self.lerp_with_online(this_decay)

    @torch.no_grad()
    def switch_ema_to_online(self) -> None:
        if not self.shadow_params and not self.shadow_buffers:
            raise RuntimeError(
                "EMA weights are not initialized. Call update() first."
            )
        if self.backup:
            raise RuntimeError(
                "Backup weights already exist. Call recover_online() first."
            )

        for name, param in self.model.named_parameters():
            self.backup[name] = param.detach().clone()
        for name, buff in self.model.named_buffers():
            self.backup[name] = buff.detach().clone()

        for name, param in self.model.named_parameters():
            if name in self.shadow_params:
                param.data.copy_(self.shadow_params[name])
        for name, buff in self.model.named_buffers():
            if name in self.shadow_buffers:
                buff.data.copy_(self.shadow_buffers[name])

    @torch.no_grad()
    def recover_online(self) -> None:
        if not self.backup:
            raise RuntimeError(
                "No backup weights found. Call switch_ema_to_online() first."
            )
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        for name, buff in self.model.named_buffers():
            if name in self.backup:
                buff.data.copy_(self.backup[name])
        self.backup = {}

    @contextmanager
    def apply_ema_weights(self):
        self.switch_ema_to_online()
        try:
            yield
        finally:
            self.recover_online()


def create_ema_wrapper(model: nn.Module, config: Dict) -> EMAWrapper:
    if "decay" not in config:
        raise ValueError("EMA config requires 'decay'")
    scheduler = build_ema_scheduler_from_config(config)
    return EMAWrapper(
        model=model,
        decay=float(config["decay"]),
        lambda_scheduler=scheduler,
    )
