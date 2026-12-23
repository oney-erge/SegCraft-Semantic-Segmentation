"""Score a model against labeled images. Training and `evaluate` both use this, and it predicts exactly like `predict`."""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Iterator, Sequence

import numpy as np
import torch

from segcraft.data import Dataset, run_ahead
from segcraft.data.dataset import IGNORE
from segcraft.engine import segment
from segcraft.errors import ModelError
from segcraft.models import Model, background_of, label_name
from segcraft.progress import Progress, StopCallback


def score(
    model: Model,
    dataset: Dataset,
    *,
    device: str = "auto",
    batch_size: int | None = None,
    threads: int = 4,
    progress: Progress | None = None,
    should_stop: StopCallback | None = None,
) -> dict[str, Any]:
    """Compare predictions with the masks at the full size of every image.

    The labels decide which classes are scored. A model with other classes, or the same ones in another order, is matched
    by name. `per_second` counts images from the second batch on and includes reading them.
    """
    count = len(dataset.classes)
    ids_of_labels = torch.from_numpy(match_classes(model.info.classes, dataset.classes))
    labels: deque[np.ndarray] = deque()
    done = warm = 0
    started = 0.0

    def images() -> Iterator[np.ndarray]:
        for image, ids in run_ahead(dataset.read, dataset.pairs, threads):
            labels.append(ids)
            yield image

    confusion = torch.zeros((count, count + 1), dtype=torch.int64)  # the last column is "a class that is not labeled here"
    for batch in segment(model, images(), device=device, batch_size=batch_size, should_stop=should_stop):
        for mask in ids_of_labels.to(batch.masks.device)[batch.masks.long()]:
            truth = torch.from_numpy(labels.popleft()).to(mask.device)
            known = truth != IGNORE
            pairs = truth[known].long() * (count + 1) + mask[known]
            confusion += torch.bincount(pairs, minlength=confusion.numel()).view_as(confusion).cpu()
            done += 1
        if not started:
            started, warm = time.perf_counter(), done
        if progress:
            progress("scoring", done, len(dataset.pairs))
    speed = round((done - warm) / (time.perf_counter() - started), 2) if done > warm else None
    return {**scores_from(confusion.numpy(), dataset.classes), "per_second": speed}


def match_classes(known: Sequence[str], labeled: Sequence[str]) -> np.ndarray:
    """For each class of a model, the id it has in the labels.

    A class that is not labeled counts as background. Without a background class it counts as wrong (the id after the last).
    """
    ids = {label_name(name): index for index, name in enumerate(labeled)}
    background = background_of(labeled)
    if not any(ids.get(label_name(name), background) != background for name in known):
        raise ModelError(
            f"This model knows none of the labeled classes: {', '.join(labeled[:8])}.",
            hint="Use the class names of the model, or train a model on your classes.",
        )
    other = len(labeled) if background is None else background
    return np.array([ids.get(label_name(name), other) for name in known], dtype=np.int64)


def scores_from(confusion: np.ndarray, classes: list[str]) -> dict[str, Any]:
    """Turn counts (rows: labeled class, columns: predicted class, then any other prediction) into scores.

    A class that is neither labeled nor predicted anywhere has no score, so it does not pull the average down.
    """
    right = np.diag(confusion).astype(float)
    labeled, predicted = confusion.sum(1), confusion.sum(0)[: len(classes)]
    union = labeled + predicted - right
    rows = [
        {
            "name": classes[index],
            "iou": _ratio(right[index], union[index]),
            "precision": _ratio(right[index], predicted[index]),
            "recall": _ratio(right[index], labeled[index]),
            "labeled_pixels": int(labeled[index]),
        }
        for index in range(len(classes))
        if union[index] > 0
    ]
    return {
        "miou": round(float(np.mean([right[i] / union[i] for i in range(len(classes)) if union[i] > 0])), 4) if rows else None,
        "pixel_accuracy": _ratio(right.sum(), confusion.sum()),
        "classes": rows,
    }


def _ratio(part: float, whole: float) -> float | None:
    return round(float(part / whole), 4) if whole else None
