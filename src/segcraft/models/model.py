"""One kind of model for everything: a network plus what is needed to use it correctly.

A saved model is a single file that works offline. It holds the weights, the class names, how images are prepared, the
license of the starting weights and how it was trained. Predicting, scoring, comparing and exporting all start here.
"""

from __future__ import annotations

import difflib
import os
import tempfile
from dataclasses import asdict, dataclass, field, replace
from math import sqrt
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch import nn

from segcraft.errors import ModelError
from segcraft.models import networks, prompted
from segcraft.models.catalog import catalog, default_model, license_of
from segcraft.models.names import background_of, label_name

FORMAT = 1
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ModelInfo:
    name: str
    network: dict[str, Any]  # enough to rebuild the network without downloading anything
    classes: list[str]
    image_size: tuple[int, int]
    multiple: int = 32  # height and width have to be multiples of this
    pad_to_size: bool = False  # the network only accepts exactly image_size
    mean: tuple[float, ...] = IMAGENET_MEAN
    std: tuple[float, ...] = IMAGENET_STD
    weights: str = ""  # where the weights came from before any training here
    license: dict[str, Any] = field(default_factory=dict)
    training: dict[str, Any] = field(default_factory=dict)

    @property
    def background(self) -> int | None:
        return background_of(self.classes)

    def working_size(self, height: int, width: int) -> tuple[int, int]:
        """The size an image is resized to. Its shape is kept, so nothing gets stretched."""
        high, wide = self.image_size
        scale = min(high / height, wide / width) if self.pad_to_size else sqrt(high * wide / (height * width))
        sides = (max(round(side * scale / self.multiple), 1) * self.multiple for side in (height, width))
        return tuple(min(side, limit) if self.pad_to_size else side for side, limit in zip(sides, self.image_size))

    def summary(self) -> dict[str, Any]:
        return {"name": self.name, "classes": len(self.classes), "weights": self.weights, **self.license}


class Model:
    """A network and its ModelInfo. Use `load_model` to get one."""

    def __init__(self, info: ModelInfo, network: nn.Module, untrained: Iterable[str] = ()) -> None:
        self.info = info
        self.network = network
        self.untrained = tuple(untrained)

    def to(self, device: Any) -> "Model":
        self.network.to(device)
        return self

    def require_trained(self) -> None:
        if self.untrained:
            raise ModelError(
                f"'{self.info.name}' has not been trained for these classes, so its output would be noise.",
                hint="Train it first with `segcraft train`, or pick a trained model from `segcraft models`.",
            )

    def predict(self, image: np.ndarray) -> np.ndarray:
        """Return one class id per pixel for an RGB image (height, width, 3)."""
        from segcraft.engine import segment

        return next(segment(self, [image])).masks[0].cpu().numpy()

    def save(self, path: str | Path, training_state: dict[str, Any] | None = None) -> Path:
        """Write the model file. An existing file is only replaced once the new one is complete."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"segcraft_model": FORMAT, "info": asdict(self.info), "weights": self.network.state_dict()}
        if training_state is not None:
            payload["training_state"] = training_state
        descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        os.close(descriptor)
        pending = Path(name)
        try:
            torch.save(payload, pending)
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)
        return path


def load_model(
    name: str | Path | None = None,
    *,
    classes: Sequence[str] = (),
    encoder: str | None = None,
    pretrained: bool = True,
    image_size: tuple[int, int] | None = None,
) -> Model:
    """Load a trained model by name, a saved model file, a Hugging Face id, or an architecture to train.

    `classes` are the classes you want to train. A model that already knows exactly these keeps everything it learned;
    otherwise it gets a new last layer and keeps the rest.
    """
    name = str(name or default_model())
    if Path(name).is_file():
        model = _with_classes(_read(Path(name))[0], classes)
    elif name.endswith((".pt", ".pth", ".ckpt")):
        raise ModelError(f"Model file not found: {name}")
    else:
        model = _from_source(name, classes, encoder, pretrained)
    if image_size is not None:
        model.info = replace(model.info, image_size=_fit_size(model.info, image_size))
    return model


def takes_class_names(name: str) -> bool:
    """True for a model that looks for the classes it is given, instead of knowing its own."""
    if Path(name).is_file():
        return False
    return networks.describe(catalog().get(name, {}).get("weights", name), None)["library"] == "prompted"


def read_training_state(path: str | Path) -> tuple[Model, dict[str, Any]]:
    """Open a last.pt file to continue its training."""
    if not Path(path).is_file():
        raise ModelError(f"Model file not found: {path}")
    model, state = _read(Path(path))
    if state is None:
        raise ModelError(
            f"{path} is a finished model without the state needed to resume.",
            hint="Resume from last.pt, or pass this file as the model to start a new training from it.",
        )
    return model, state


def _read(path: Path) -> tuple[Model, dict[str, Any] | None]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # torch raises several unrelated types for a file it cannot read safely
        raise ModelError(f"{path} is not a SegCraft model file.", hint="Use a file written by `segcraft train`.") from exc
    if not isinstance(payload, dict) or "segcraft_model" not in payload:
        raise ModelError(
            f"{path} was not saved by this version of SegCraft.",
            hint="Files from SegCraft 0.1 cannot be opened; train again to get a file that also holds its classes.",
        )
    if payload["segcraft_model"] > FORMAT:
        raise ModelError(f"{path} was saved by a newer SegCraft.", hint="Update SegCraft and try again.")
    saved = payload["info"]
    info = ModelInfo(**{**saved, "image_size": tuple(saved["image_size"])})
    network = networks.build(info.network, info.classes)
    network.load_state_dict(payload["weights"])
    return Model(info, network), payload.get("training_state")


def _with_classes(model: Model, classes: Sequence[str]) -> Model:
    wanted = [label_name(item) for item in classes]
    if not wanted or wanted == [label_name(item) for item in model.info.classes]:
        return model
    network = networks.build(model.info.network, list(classes))
    untrained = networks.copy_matching(network, model.network.state_dict())
    return Model(replace(model.info, classes=list(classes)), network, {*model.untrained, *untrained})


def _from_source(name: str, classes: Sequence[str], encoder: str | None, pretrained: bool) -> Model:
    entry = catalog().get(name, {})
    weights = entry.get("weights", name)
    try:
        spec = networks.describe(weights, encoder)
    except ModelError as exc:
        close = difflib.get_close_matches(name, catalog(), n=1)
        if close and "/" not in name:
            exc.hint = f"Did you mean '{close[0]}'? {exc.hint}"
        raise
    size, multiple, mean, std = _preparation(weights, spec)

    if pretrained:
        network, names = networks.pretrained(weights, spec, classes)
        untrained = [] if names else [part for part in network.state_dict() if not part.startswith("inner.encoder.")]
        if not names and not classes:
            raise ModelError(
                f"'{name}' has a trained encoder but no classes yet.",
                hint="Train it with `segcraft train`, or pick a trained model from `segcraft models`.",
            )
        origin = license_of(weights)
    else:
        network = networks.build(spec, list(classes) or ["background", "object"])
        names, untrained = list(classes) or ["background", "object"], list(network.state_dict())
        origin = {"license": "none: trained from scratch", "commercial": True, "trained_on": None}

    info = ModelInfo(
        name=name,
        network=spec,
        classes=names or ["background", "object"],
        image_size=tuple(entry.get("image_size", size)),
        multiple=multiple,
        mean=mean,
        std=std,
        weights=weights if pretrained else "",
        license=origin,
    )
    info = replace(info, pad_to_size=not networks.takes_any_size(network, multiple))
    return _with_classes(Model(info, network, untrained), classes)


def _preparation(weights: str, spec: dict[str, Any]) -> tuple[tuple[int, int], int, tuple, tuple]:
    """Image size, size multiple, mean and standard deviation the published weights expect."""
    if spec["library"] == "prompted":
        return (prompted.SIZE, prompted.SIZE), 32, IMAGENET_MEAN, IMAGENET_STD
    if spec["library"] == "torchvision":
        return (520, 520), 8, IMAGENET_MEAN, IMAGENET_STD
    if spec["library"] == "smp":
        return (512, 512), 32, IMAGENET_MEAN, IMAGENET_STD

    from transformers import AutoImageProcessor

    try:
        processor = AutoImageProcessor.from_pretrained(weights)
    except (OSError, ValueError):  # a few models publish no preparation settings
        return (512, 512), 32, IMAGENET_MEAN, IMAGENET_STD
    size = dict(getattr(processor, "size", None) or {})
    high = size.get("height") or size.get("shortest_edge") or 512
    wide = size.get("width") or size.get("shortest_edge") or high
    multiple = spec["config"].get("patch_size", 32)
    multiple = multiple if isinstance(multiple, int) and multiple >= 8 else 32
    normalize = getattr(processor, "do_normalize", True)
    mean = tuple(processor.image_mean) if normalize and processor.image_mean else (0.0, 0.0, 0.0)
    std = tuple(processor.image_std) if normalize and processor.image_std else (1.0, 1.0, 1.0)
    return (high, wide), multiple, mean, std


def _fit_size(info: ModelInfo, size: tuple[int, int]) -> tuple[int, int]:
    if info.pad_to_size and tuple(size) != tuple(info.image_size):
        raise ModelError(
            f"'{info.name}' only works at {info.image_size[0]}x{info.image_size[1]}.",
            hint="Leave the image size out, or choose another model.",
        )
    return tuple(max(round(side / info.multiple), 1) * info.multiple for side in size)
