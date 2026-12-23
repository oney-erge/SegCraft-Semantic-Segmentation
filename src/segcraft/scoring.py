"""Score a model against labeled images. Training and `evaluate` both use this, and it predicts exactly like `predict`."""

from __future__ import annotations

from collections import deque
from typing import Any, Iterator

import numpy as np
import torch

from segcraft.data import Dataset, run_ahead
from segcraft.data.dataset import IGNORE
from segcraft.engine import segment
from segcraft.models import Model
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
    """Compare predictions with the masks at the full size of every image."""
    count = len(model.info.classes)
    labels: deque[np.ndarray] = deque()
    done = 0

    def images() -> Iterator[np.ndarray]:
        for image, ids in run_ahead(dataset.read, dataset.pairs, threads):
            labels.append(ids)
            yield image

    confusion = torch.zeros((count, count), dtype=torch.int64)
    for batch in segment(model, images(), device=device, batch_size=batch_size, should_stop=should_stop):
        for mask in batch.masks:
            truth = torch.from_numpy(labels.popleft()).to(mask.device)
            known = truth != IGNORE
            pairs = truth[known].long() * count + mask[known]
            confusion += torch.bincount(pairs, minlength=count * count).view(count, count).cpu()
            done += 1
        if progress:
            progress("scoring", done, len(dataset.pairs))
    return scores_from(confusion.numpy(), model.info.classes)


def scores_from(confusion: np.ndarray, classes: list[str]) -> dict[str, Any]:
    """Turn counts (rows: labeled class, columns: predicted class) into scores.

    A class that is neither labeled nor predicted anywhere has no score, so it does not pull the average down.
    """
    right = np.diag(confusion).astype(float)
    labeled, predicted = confusion.sum(1), confusion.sum(0)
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
