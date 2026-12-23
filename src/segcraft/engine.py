"""Run a model over a stream of images. Prediction, scoring, comparing and the web app all use this one loop.

Pixels stay on the device from resizing until the mask is ready, frames of equal size run together, and reading happens
in the background, so the model is never waiting for a file.
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, TypeVar

import numpy as np
import torch
import torch.nn.functional as F

from segcraft.device import choose_device
from segcraft.errors import Canceled, DeviceError
from segcraft.models import Model

Item = TypeVar("Item")
MAX_BATCH = 16


@dataclass(frozen=True)
class Batch:
    """Results for a few images of the same size. Tensors stay on the model's device."""

    images: torch.Tensor  # (B, H, W, 3) uint8 RGB
    masks: torch.Tensor  # (B, H, W) uint8 class ids at the size of the original image
    pixels: np.ndarray  # (B, classes) pixels per class
    confidence: np.ndarray  # (B, classes) mean probability where the class was chosen, 0 where it was not


def segment(
    model: Model,
    images: Iterable[np.ndarray],
    *,
    device: str = "auto",
    batch_size: int | None = None,
    half_precision: bool = True,
    should_stop: Callable[[], bool] | None = None,
) -> Iterator[Batch]:
    """Yield one Batch after another, in the order of `images`."""
    model.require_trained()
    target = choose_device(device)
    model.to(target).network.eval()
    limit = batch_size or (1 if target.type == "cpu" else None)  # None: decided after measuring the first image
    for group in _same_size_groups(images, lambda: limit or 1):
        if should_stop and should_stop():
            raise Canceled("Stopped before it finished.")
        if limit is None:
            before = torch.cuda.memory_allocated(target)
            torch.cuda.reset_peak_memory_stats(target)
            yield _run(model, group, target, half_precision)
            limit = _batch_that_fits(target, torch.cuda.max_memory_allocated(target) - before)
            continue
        while group:
            try:
                yield _run(model, group[:limit], target, half_precision)
                group = group[limit:]
            except torch.cuda.OutOfMemoryError as exc:
                if limit == 1:
                    raise DeviceError(
                        "The GPU ran out of memory on a single image.",
                        hint="Close other programs that use the GPU, choose a smaller --size, or use --device cpu.",
                    ) from exc
                torch.cuda.empty_cache()
                limit = max(limit // 2, 1)


@torch.inference_mode()
def _run(model: Model, group: list[np.ndarray], device: torch.device, half_precision: bool) -> Batch:
    info = model.info
    images = torch.from_numpy(np.stack(group)).to(device, non_blocking=True)
    height, width = images.shape[1:3]
    size = info.working_size(height, width)
    inputs = prepare(images, size, model)
    with torch.autocast(device.type, torch.float16, enabled=half_precision and device.type == "cuda"):
        scores = model.network(inputs)
    scores = crop_padding(scores.float(), size, inputs.shape[-2:])

    count = len(info.classes)
    best, chosen = scores.softmax(1).max(1)
    masks = torch.stack([_full_size(image, (height, width)) for image in scores])
    offset = torch.arange(len(group), device=device)[:, None, None] * count
    pixels = torch.bincount((masks + offset).flatten(), minlength=len(group) * count).view(-1, count)
    small = torch.bincount((chosen + offset).flatten(), minlength=len(group) * count).view(-1, count)
    total = torch.bincount((chosen + offset).flatten(), best.flatten(), minlength=len(group) * count).view(-1, count)
    return Batch(images, masks.to(torch.uint8), pixels.cpu().numpy(), (total / small.clamp_min(1)).cpu().numpy())


def prepare(images: torch.Tensor, size: tuple[int, int], model: Model) -> torch.Tensor:
    """Resize, pad and normalize uint8 images (B, H, W, 3) the way the model was trained."""
    info = model.info
    inputs = images.permute(0, 3, 1, 2).float() / 255
    if inputs.shape[-2:] != size:
        inputs = F.interpolate(inputs, size=size, mode="bilinear", align_corners=False, antialias=True)
    if info.pad_to_size:
        inputs = F.pad(inputs, (0, info.image_size[1] - size[1], 0, info.image_size[0] - size[0]))
    mean, std = (inputs.new_tensor(values)[:, None, None] for values in (info.mean, info.std))
    return (inputs - mean) / std


def crop_padding(scores: torch.Tensor, size: tuple[int, int], padded: tuple[int, int]) -> torch.Tensor:
    """Drop the part of the scores that covers padding."""
    rows, columns = (max(round(have * used / whole), 1) for have, used, whole in zip(scores.shape[-2:], size, padded))
    return scores[..., :rows, :columns]


def _full_size(scores: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Choose the class of every original pixel. Only classes that win somewhere are enlarged, which saves most of the memory."""
    winners = scores.argmax(0).unique()
    if len(winners) == 1:
        return winners.expand(size)
    large = F.interpolate(scores[winners][None], size=size, mode="bilinear", align_corners=False)
    return winners[large[0].argmax(0)]


def _batch_that_fits(device: torch.device, used_by_one: int) -> int:
    """Use up to 70% of the memory that is free now. Windows gets very slow, instead of failing, when a GPU is overfull."""
    free, _ = torch.cuda.mem_get_info(device)
    free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    fits = int(0.7 * free / max(used_by_one, 1))
    return next(size for size in (MAX_BATCH, 8, 4, 2, 1) if size <= max(fits, 1))


def _same_size_groups(images: Iterable[np.ndarray], limit: Callable[[], int]) -> Iterator[list[np.ndarray]]:
    group: list[np.ndarray] = []
    for image in images:
        if group and (image.shape != group[0].shape or len(group) >= limit()):
            yield group
            group = []
        group.append(image)
        if len(group) >= limit():
            yield group
            group = []
    if group:
        yield group


def in_background(items: Iterable[Item], ahead: int = 32) -> Iterator[Item]:
    """Produce items in another thread. An error in that thread is raised here."""
    ready: queue.Queue = queue.Queue(ahead)
    closed = threading.Event()
    end = object()

    def put(item: Any) -> bool:
        while not closed.is_set():
            try:
                ready.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def produce() -> None:
        try:
            for item in items:
                if not put((item, None)):
                    return
            put((end, None))
        except BaseException as exc:  # handed to the consumer, which raises it
            put((end, exc))

    worker = threading.Thread(target=produce, daemon=True)
    worker.start()
    try:
        while True:
            item, error = ready.get()
            if error is not None:
                raise error
            if item is end:
                return
            yield item
    finally:
        closed.set()
        worker.join()
