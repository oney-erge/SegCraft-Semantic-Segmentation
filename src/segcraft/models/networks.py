"""Build a network from a short description, and give every library's network the same input and output.

`forward` takes normalized images (B, 3, H, W) and returns scores (B, classes, h, w). The highest score is the class, and
softmax turns the scores into probabilities. `loss` takes the same images and a mask of class ids (B, H, W).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from segcraft.data.dataset import IGNORE
from segcraft.errors import MissingPackage, ModelError
from segcraft.models import prompted
from segcraft.models.names import label_name


class PixelNetwork(nn.Module):
    """A network that scores every class at every pixel."""

    learning_rate = 0.001  # used unless the settings say otherwise; how it was measured is in docs/ARCHITECTURE.md

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        output = self.inner(images)
        if isinstance(output, torch.Tensor):
            return output.float()
        return (output["out"] if "out" in output else output["logits"]).float()

    def loss(self, images: torch.Tensor, target: torch.Tensor, kind: str) -> torch.Tensor:
        scores = F.interpolate(self(images), size=target.shape[-2:], mode="bilinear", align_corners=False)
        loss = F.cross_entropy(scores, target, ignore_index=IGNORE)
        return loss + _dice_loss(scores, target) if kind == "cross_entropy_dice" else loss


class RegionNetwork(nn.Module):
    """A network that proposes regions and names each one (EoMT, Mask2Former, MaskFormer)."""

    learning_rate = 0.0001  # what these networks were published with

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        output = self.inner(pixel_values=images)
        names = output["class_queries_logits"].float().softmax(-1)[..., :-1]  # the last class means "no object"
        regions = output["masks_queries_logits"].float().sigmoid()
        return torch.einsum("bqc,bqhw->bchw", names, regions).clamp_min(1e-6).log()

    def loss(self, images: torch.Tensor, target: torch.Tensor, kind: str) -> torch.Tensor:
        present = [ids[ids != IGNORE] for ids in (mask.unique() for mask in target)]
        regions = [(mask[None] == ids[:, None, None]).float() for mask, ids in zip(target, present)]
        return self.inner(pixel_values=images, mask_labels=regions, class_labels=present).loss.squeeze()


def _dice_loss(scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Overlap loss, averaged over the classes that appear in the batch."""
    valid = (target != IGNORE)[:, None]
    wanted = F.one_hot(target.masked_fill(target == IGNORE, 0), scores.shape[1]).permute(0, 3, 1, 2) * valid
    given = scores.softmax(1) * valid
    overlap = (given * wanted).sum((0, 2, 3))
    size = given.sum((0, 2, 3)) + wanted.sum((0, 2, 3))
    dice = 1 - (2 * overlap + 1) / (size + 1)
    present = wanted.sum((0, 2, 3)) > 0
    return dice[present].mean() if present.any() else dice.sum() * 0


def build(spec: Mapping[str, Any], classes: list[str]) -> nn.Module:
    """Create the network with untrained weights and one output per class."""
    if spec["library"] == "prompted":
        raise prompted.not_trainable()
    if spec["library"] == "torchvision":
        from torchvision.models import get_model

        return PixelNetwork(get_model(spec["name"], weights=None, weights_backbone=None, num_classes=len(classes), aux_loss=None))
    if spec["library"] == "smp":
        return PixelNetwork(
            _smp().create_model(spec["name"], encoder_name=spec["encoder"], encoder_weights=None, classes=len(classes))
        )

    from transformers import AutoConfig

    settings = dict(spec["config"])
    settings.pop("num_labels", None)
    settings["id2label"] = dict(enumerate(classes))
    settings["label2id"] = {name: index for index, name in enumerate(classes)}
    config = AutoConfig.for_model(settings.pop("model_type"), **settings)
    return _wrap(_transformers_class(config).from_config(config))


def describe(name: str, encoder: str | None) -> dict[str, Any]:
    """Find which library offers a network called `name`."""
    from torchvision import models

    if "/" in name:
        from transformers import AutoConfig

        try:
            config = AutoConfig.from_pretrained(name)
            library = "prompted" if config.model_type in prompted.DETECTORS else "transformers"
            return {"library": library, "config": config.to_diff_dict()}
        except (OSError, ValueError) as exc:
            raise ModelError(
                f"Could not load '{name}' from Hugging Face.",
                hint="Check the name, your connection, and whether the model needs a Hugging Face sign-in.",
            ) from exc
    if name in models.list_models(module=models.segmentation):
        return {"library": "torchvision", "name": name}
    if name.lower() in _smp().MODEL_ARCHITECTURES_MAPPING:
        return {"library": "smp", "name": name.lower(), "encoder": encoder or "resnet34"}
    raise ModelError(
        f"Unknown model '{name}'.",
        hint="Run `segcraft models` for the trained models, or give a saved model file or a Hugging Face id.",
    )


def pretrained(name: str, spec: Mapping[str, Any], classes: Sequence[str] = ()) -> tuple[nn.Module, list[str]]:
    """Return the published network and its class names. No names means that only its encoder is trained."""
    if spec["library"] == "prompted":
        return prompted.load(name, classes), list(classes)
    if spec["library"] == "torchvision":
        from torchvision.models import get_model, get_model_weights

        weights = get_model_weights(name).DEFAULT
        inner = get_model(name, weights=weights)
        if hasattr(inner, "aux_classifier"):
            inner.aux_classifier = None  # a second output that is only used while training from scratch
        return PixelNetwork(inner), [label_name(label) for label in weights.meta["categories"]]
    if spec["library"] == "smp":
        return PixelNetwork(_smp().create_model(spec["name"], encoder_name=spec["encoder"], encoder_weights="imagenet")), []

    from transformers import AutoConfig
    from transformers.utils import logging

    logging.disable_progress_bar()
    config = AutoConfig.from_pretrained(name)
    inner = _transformers_class(config).from_pretrained(name, dtype=torch.float32)
    labels = [label_name(config.id2label[index]) for index in range(config.num_labels)]
    return _wrap(inner), [] if all(label.startswith("label_") for label in labels) else labels


def copy_matching(target: nn.Module, source: Mapping[str, torch.Tensor]) -> list[str]:
    """Copy every weight that fits, and return the names of the ones that stay untrained."""
    own = target.state_dict()
    fits = {name: value for name, value in source.items() if name in own and own[name].shape == value.shape}
    target.load_state_dict(fits, strict=False)
    return [name for name in own if name not in fits]


def takes_any_size(network: nn.Module, multiple: int) -> bool:
    """Try a shape the network was not built for, without computing anything."""
    import copy

    try:
        with torch.no_grad():
            copy.deepcopy(network).to("meta").eval()(torch.zeros(1, 3, 3 * multiple, 5 * multiple, device="meta"))
        return True
    except (RuntimeError, ValueError):
        return False


def _transformers_class(config: Any) -> Any:
    from transformers import AutoModelForSemanticSegmentation, AutoModelForUniversalSegmentation

    for family in (AutoModelForSemanticSegmentation, AutoModelForUniversalSegmentation):
        if type(config) in family._model_mapping:
            return family
    raise ModelError(f"'{config.model_type}' models do not label pixels.", hint="Choose a semantic segmentation model.")


def _wrap(inner: nn.Module) -> nn.Module:
    from transformers.models.auto.modeling_auto import MODEL_FOR_SEMANTIC_SEGMENTATION_MAPPING_NAMES as PIXEL_MODELS

    return PixelNetwork(inner) if inner.config.model_type in PIXEL_MODELS else RegionNetwork(inner)


def _smp() -> Any:
    try:
        import segmentation_models_pytorch
    except ModuleNotFoundError as exc:
        raise MissingPackage(
            "Architectures such as unet and fpn need one more package.", hint='Run: pip install "segcraft[smp]"'
        ) from exc
    return segmentation_models_pytorch
