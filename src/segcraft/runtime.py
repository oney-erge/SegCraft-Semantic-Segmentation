"""What `segcraft doctor` reports about this computer."""

from __future__ import annotations

import importlib
import platform
import sys
from importlib import metadata
from typing import Any

PACKAGES = ("segcraft", "torch", "torchvision", "transformers", "numpy", "opencv-python", "imageio-ffmpeg")
OPTIONAL = ("fastapi", "uvicorn", "segmentation-models-pytorch")


def collect() -> dict[str, Any]:
    """Versions, whether the native packages really load, and what PyTorch sees of the GPU."""
    problems = {}
    for module in ("numpy", "cv2", "torch"):
        try:
            importlib.import_module(module)
        except Exception as exc:  # a broken native package can fail with almost any error
            problems[module] = f"{type(exc).__name__}: {exc}"
    report: dict[str, Any] = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "packages": {name: _version(name) for name in PACKAGES + OPTIONAL},
        "problems": problems,
        "gpu": {"available": False, "built_for_cuda": None, "devices": []},
    }
    if "torch" not in problems:
        import torch

        available = torch.cuda.is_available()
        report["gpu"] = {
            "available": available,
            "built_for_cuda": torch.version.cuda,
            "devices": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())] if available else [],
        }
    return report


def describe(report: dict[str, Any]) -> str:
    lines = [f"Python {report['python']} at {report['executable']}"]
    for name, version in report["packages"].items():
        lines.append(f"  {name}: {version or ('not installed (optional)' if name in OPTIONAL else 'MISSING')}")
    for name, problem in report["problems"].items():
        lines.append(f"Problem: {name} does not load ({problem}). Install SegCraft again in a new environment.")
    gpu = report["gpu"]
    if gpu["available"]:
        lines.append(f"GPU: {', '.join(gpu['devices'])} (CUDA {gpu['built_for_cuda']})")
    elif gpu["built_for_cuda"]:
        lines.append(f"GPU: none found. PyTorch supports CUDA {gpu['built_for_cuda']}; check the NVIDIA driver. SegCraft uses the CPU.")
    else:
        lines.append("GPU: not used, because this PyTorch was built without CUDA. For an NVIDIA GPU, install a CUDA build from https://pytorch.org/get-started/locally/.")
    return "\n".join(lines)


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None
