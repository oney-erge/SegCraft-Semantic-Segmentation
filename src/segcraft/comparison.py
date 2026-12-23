"""Score several models on the same labeled images, and show what each one makes of a few of them."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch
from PIL import Image

from segcraft.data import Dataset
from segcraft.data.dataset import IGNORE
from segcraft.engine import segment
from segcraft.models import Model, background_of
from segcraft.progress import Progress, StopCallback
from segcraft.render import draw_sheet, paint, palette
from segcraft.scoring import match_classes, score

EXAMPLES = 4
HEIGHT = 240  # of one picture in the sheet


def compare_models(
    names: Iterable[str],
    load: Callable[[str], Model],
    dataset: Dataset,
    sheet: Path,
    *,
    device: str,
    batch_size: int | None,
    threads: int,
    progress: Progress,
    should_stop: StopCallback | None,
) -> list[dict[str, Any]]:
    """Return one row per model, the best score first, and write the pictures to `sheet`."""
    step = max(len(dataset.pairs) // EXAMPLES, 1)
    examples = [dataset.read(pair) for pair in dataset.pairs[::step][:EXAMPLES]]
    columns = {"image": [_small(image) for image, _ in examples], "labels": [_view(*example, dataset) for example in examples]}
    rows = []
    for name in names:
        progress("loading model", model=name)
        model = load(name)
        scores = score(
            model,
            dataset,
            device=device,
            batch_size=batch_size,
            threads=threads,
            progress=lambda stage, done, total, name=name: progress(stage, done, total, model=name),
            should_stop=should_stop,
        )
        ids = match_classes(model.info.classes, dataset.classes)
        batches = segment(model, [image for image, _ in examples], device=device, batch_size=1, should_stop=should_stop)
        predicted = [ids[batch.masks[0].cpu().numpy()] for batch in batches]
        columns[name] = [_view(image, mask, dataset) for (image, _), mask in zip(examples, predicted)]
        size = sum(value.numel() * value.element_size() for value in model.network.state_dict().values())
        rows.append({**model.info.summary(), "name": name, "classes_known": len(model.info.classes), "megabytes": round(size / 1e6, 1), **scores})
        del model, batches
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # the next model needs the room
    draw_sheet(columns, sheet)
    return sorted(rows, key=lambda row: -(row["miou"] or 0))


def _view(image: np.ndarray, mask: np.ndarray, dataset: Dataset) -> np.ndarray:
    """Paint one mask. Pixels without a class of their own stay as they are."""
    colors = np.zeros((IGNORE + 1, 3), dtype=np.uint8)
    colors[: len(dataset.classes)] = palette(dataset.classes)
    plain = (mask == IGNORE) | (mask == len(dataset.classes))
    painted = paint(torch.from_numpy(image)[None], torch.from_numpy(mask)[None], colors, 0.55, background_of(dataset.classes))
    return _small(np.where(plain[..., None], image, painted[0].numpy()))


def _small(image: np.ndarray) -> np.ndarray:
    width = max(round(image.shape[1] * HEIGHT / image.shape[0]), 1)
    return np.asarray(Image.fromarray(image).resize((width, HEIGHT), Image.Resampling.LANCZOS))
