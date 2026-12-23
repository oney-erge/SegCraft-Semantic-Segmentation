"""Choose where the model runs, and say clearly why when the choice is not possible."""

from __future__ import annotations

import sys
from typing import Any

from segcraft.errors import DeviceError


def choose_device(requested: str = "auto") -> Any:
    import torch

    requested = (requested or "auto").strip().lower()
    available = torch.cuda.is_available()
    if requested == "auto":
        requested = "cuda" if available else "cpu"
    if requested == "gpu":
        requested = "cuda"
    if requested.startswith("cuda") and not available:
        built_for = getattr(torch.version, "cuda", None)
        reason = (
            f"PyTorch {torch.__version__} was built for CUDA {built_for} but finds no NVIDIA GPU"
            if built_for
            else f"PyTorch {torch.__version__} in this environment was built without CUDA"
        )
        raise DeviceError(
            f"No GPU can be used: {reason} (Python: {sys.executable}).",
            hint="Use --device auto to run on the CPU, or install a CUDA build from https://pytorch.org/get-started/locally/.",
        )
    try:
        device = torch.device(requested)
    except RuntimeError as exc:
        raise DeviceError(f"Unknown device '{requested}'.", hint="Use auto, cpu, cuda or cuda:N.") from exc
    if device.type == "cuda" and (device.index or 0) >= torch.cuda.device_count():
        raise DeviceError(f"There is no GPU number {device.index}.", hint=f"This computer has {torch.cuda.device_count()}.")
    return device
