"""SegCraft: from a folder of images to a segmentation model you own."""

from importlib.metadata import PackageNotFoundError, version as _version

from segcraft.api import check_data, compare, evaluate, export, predict, train
from segcraft.config import Config, load_config
from segcraft.errors import SegCraftError

try:
    __version__ = _version("segcraft")
except PackageNotFoundError:  # running from a source folder that was never installed
    __version__ = "unknown"

__all__ = [
    "Config",
    "SegCraftError",
    "__version__",
    "check_data",
    "compare",
    "evaluate",
    "export",
    "list_models",
    "load_config",
    "load_model",
    "predict",
    "train",
]


def __getattr__(name: str):
    if name in {"list_models", "load_model"}:  # these import PyTorch, which takes seconds, so they load on first use
        from segcraft import models

        return getattr(models, name)
    raise AttributeError(f"module 'segcraft' has no attribute '{name}'")
