"""Read image and mask files, and run slow file work ahead of the model."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, Iterator, TypeVar

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from segcraft.errors import DataError, InputError

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")

Item = TypeVar("Item")
Result = TypeVar("Result")


def read_image(path: str | Path) -> np.ndarray:
    """Return RGB pixels, turned the way a phone or camera says the photo should be shown."""
    try:
        with Image.open(path) as image:
            return np.array(ImageOps.exif_transpose(image).convert("RGB"))
    except (UnidentifiedImageError, OSError) as exc:
        raise InputError(f"Could not read the image {path}: {exc}") from exc


def read_mask(path: str | Path) -> np.ndarray:
    """Return one class id per pixel.

    A palette image (PASCAL VOC and SegCraft's own masks) already stores ids; its colors are only for viewing.
    """
    try:
        with Image.open(path) as image:
            pixels = np.array(image)
    except (UnidentifiedImageError, OSError) as exc:
        raise DataError(f"Could not read the mask {path}: {exc}") from exc
    if pixels.ndim == 3:
        channels = pixels[..., : 1 if pixels.shape[2] == 2 else 3]
        if (channels != channels[..., :1]).any():
            raise DataError(
                f"{path} is a color picture, not a class mask.",
                hint="A mask needs one class id per pixel (0, 1, 2, ...). Export it as an indexed or grayscale PNG.",
            )
        pixels = channels[..., 0]
    return pixels.astype(np.int32)


def run_ahead(work: Callable[[Item], Result], items: Iterable[Item], threads: int = 4) -> Iterator[Result]:
    """Run `work` on a few items in advance and yield the results in order."""
    waiting: deque = deque()
    pool = ThreadPoolExecutor(threads)
    try:
        for item in items:
            waiting.append(pool.submit(work, item))
            if len(waiting) > 2 * threads:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
