"""Device/runtime routing and shared dataclass-CLI helpers."""

from __future__ import annotations

import argparse
from dataclasses import MISSING, fields
from typing import Any, Callable, Dict, Literal, Sequence, Set, Type, TypeVar

Device = Literal["cpu", "cuda", "mps"]
DevicePreference = Literal["auto", "cpu", "cuda", "mps"]
InferenceMode = Literal["auto", "full", "body"]
_T = TypeVar("_T")


def resolve_device(
    preference: DevicePreference = "auto",
    cuda_available_fn: Callable[[], bool] | None = None,
    mps_available_fn: Callable[[], bool] | None = None,
) -> Device:
    """Resolve execution device (``cuda`` > ``mps`` > ``cpu`` for ``auto``)."""
    if preference not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError(
            f"Invalid device preference '{preference}'. Expected: auto, cpu, cuda, mps."
        )
    if preference == "cpu":
        return "cpu"
    torch = None
    if cuda_available_fn is None or mps_available_fn is None:
        try:
            import torch as _torch

            torch = _torch
        except ImportError:
            pass
    cuda_ok = (
        bool(cuda_available_fn())
        if cuda_available_fn
        else bool(torch and torch.cuda.is_available())
    )
    mps_ok = (
        bool(mps_available_fn())
        if mps_available_fn
        else bool(torch and torch.backends.mps.is_available())
    )
    if preference == "cuda":
        if not cuda_ok:
            raise RuntimeError("CUDA requested but no CUDA device is available.")
        return "cuda"
    if preference == "mps":
        if not mps_ok:
            raise RuntimeError("MPS requested but no MPS device is available.")
        return "mps"
    return "cuda" if cuda_ok else ("mps" if mps_ok else "cpu")


def resolve_inference_mode(
    device: Device, requested_mode: InferenceMode = "auto"
) -> str:
    """Resolve model inference mode; non-CUDA falls back to ``body``."""
    if requested_mode not in {"auto", "full", "body"}:
        raise ValueError(
            f"Invalid inference mode '{requested_mode}'. Expected: auto, full, body."
        )
    if requested_mode == "auto":
        return "full" if device == "cuda" else "body"
    return "body" if requested_mode == "full" and device != "cuda" else requested_mode


def add_dataclass_cli_args(
    parser: argparse.ArgumentParser,
    cls: Type[Any],
    *,
    choices: Dict[str, Sequence[str]] | None = None,
    bool_opt: Set[str] | None = None,
    int_opt: Set[str] | None = None,
    defaults: Dict[str, Any] | None = None,
    required: Set[str] | None = None,
) -> None:
    """Populate an ``ArgumentParser`` from a config dataclass's fields."""
    ch, bo, io = choices or {}, bool_opt or set(), int_opt or set()
    ov, req = defaults or {}, required or set()
    for f in fields(cls):
        flag = "--" + f.name.replace("_", "-")
        is_req = f.name in req or (f.default is MISSING and f.name not in ov)
        default = (
            ov[f.name]
            if f.name in ov
            else (None if f.default is MISSING else f.default)
        )
        if f.name in bo:
            parser.add_argument(
                flag, action=argparse.BooleanOptionalAction, default=default
            )
        elif isinstance(default, bool):
            parser.add_argument(flag, action="store_true", default=default)
        elif f.name in ch:
            parser.add_argument(flag, default=default, choices=ch[f.name])
        elif is_req:
            parser.add_argument(flag, required=True, type=str)
        elif f.name in io or isinstance(default, int):
            parser.add_argument(flag, default=default, type=int)
        elif isinstance(default, float):
            parser.add_argument(flag, default=default, type=float)
        else:
            parser.add_argument(flag, default=default, type=str)


def dataclass_from_args(cls: Type[_T], args: argparse.Namespace) -> _T:
    """Construct a config dataclass from parsed CLI arguments."""
    valid = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in vars(args).items() if k in valid})
