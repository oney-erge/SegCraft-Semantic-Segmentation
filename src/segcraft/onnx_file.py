"""Write a model as one ONNX file that programs without PyTorch can run.

The image preparation is part of the file: it takes RGB pixels and gives class ids, so there is nothing to get wrong
around it. Every export is run once and compared with the original before it counts as done.
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from segcraft.errors import MissingPackage, ModelError
from segcraft.models import Model

SAME = 0.999  # share of pixels that must get the same class; the rest are ties that rounding decides


class PixelsToClasses(nn.Module):
    """RGB pixels (batch, height, width, 3) to the class id and the confidence of every pixel."""

    def __init__(self, model: Model) -> None:
        super().__init__()
        self.network = model.network
        self.register_buffer("mean", torch.tensor(model.info.mean)[:, None, None] * 255)
        self.register_buffer("std", torch.tensor(model.info.std)[:, None, None] * 255)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = images.permute(0, 3, 1, 2).float()
        scores = self.network((inputs - self.mean) / self.std)
        scores = F.interpolate(scores, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
        confidence, ids = scores.softmax(1).max(1)
        return ids.to(torch.uint8), confidence


def export_onnx(model: Model, path: Path) -> dict[str, Any]:
    """Write `path`, check it, and describe what goes in and what comes out."""
    try:
        import onnxruntime
        import onnxscript  # noqa: F401  (PyTorch needs it for the export)
    except ModuleNotFoundError as exc:
        raise MissingPackage("Exporting needs a few more packages.", hint='Run: pip install "segcraft[export]"') from exc

    model.require_trained()
    info = model.info
    height, width = info.image_size
    module = PixelsToClasses(model.to("cpu")).eval()
    picture = _test_picture(height, width)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.tmp")
    try:
        with warnings.catch_warnings(), torch.no_grad(), _choices_as_numbers(model.network):
            warnings.simplefilter("ignore")  # notes for the authors of the networks
            logging.getLogger("torch.onnx").setLevel(logging.ERROR)
            try:
                program = torch.onnx.export(
                    module, (picture,), dynamo=True, input_names=["images"], output_names=["classes", "confidence"], verbose=False
                )
            except Exception as exc:  # the exporter raises its own types for operations that ONNX does not have
                raise ModelError(f"'{info.name}' cannot be written as ONNX.", hint=str(exc).strip().splitlines()[0]) from exc
        details = {
            "class_names": json.dumps(info.classes),
            "license": str(info.license.get("license") or "not stated"),
            "trained_on": str(info.license.get("trained_on") or "not stated"),
            "keep_shape": "scale to fit, pad right and bottom with black" if info.pad_to_size else "resize",
        }
        program.model.metadata_props.update(details)
        program.save(pending, external_data=False)
        with torch.inference_mode():
            expected = module(picture)[0].numpy()
        session = onnxruntime.InferenceSession(str(pending), providers=["CPUExecutionProvider"])
        same = float((session.run(["classes"], {"images": picture.numpy()})[0] == expected).mean())
        del session  # Windows cannot rename a file that is open
        if same < SAME:
            raise ModelError(f"The exported model gave a different class for {1 - same:.1%} of the pixels, so it was not kept.")
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)
    return {
        "input": {"name": "images", "type": "uint8", "shape": [1, height, width, 3], "meaning": "RGB pixels"},
        "outputs": {"classes": "uint8 class id per pixel", "confidence": "float32 per pixel"},
        "resize": details["keep_shape"],
        "same_pixels": round(same, 5),
        "megabytes": round(path.stat().st_size / 1e6, 1),
    }


@contextmanager
def _choices_as_numbers(network: nn.Module) -> Iterator[None]:
    """Let the exporter follow EoMT, which chooses its path with an `if` on a stored tensor.

    Temporary: transformers keeps this setting (`attn_mask_probs`) as a buffer, and PyTorch cannot export a decision that
    reads one. Remove this when the export of the tiny EoMT in tests/test_onnx_file.py passes without it.
    """
    found = [(part, part.attn_mask_probs) for part in network.modules() if "attn_mask_probs" in part._buffers]
    for part, values in found:
        del part.attn_mask_probs
        part.attn_mask_probs = values.tolist()
    try:
        yield
    finally:
        for part, values in found:
            del part.attn_mask_probs
            part.register_buffer("attn_mask_probs", values)


def _test_picture(height: int, width: int) -> torch.Tensor:
    """Colored areas with some noise, which gives a network something to tell apart."""
    chance = np.random.default_rng(0)
    coarse = torch.from_numpy(chance.integers(0, 256, (1, 3, 6, 6)).astype(np.float32))
    smooth = F.interpolate(coarse, size=(height, width), mode="bilinear", align_corners=False)
    noise = torch.from_numpy(chance.normal(0, 6, (1, 3, height, width)).astype(np.float32))
    return (smooth + noise).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()
