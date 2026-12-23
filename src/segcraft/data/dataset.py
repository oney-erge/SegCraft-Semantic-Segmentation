"""Pair images with masks, and find the mistakes that would otherwise train a wrong model without any warning."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

from segcraft.data.files import IMAGE_SUFFIXES, read_image, read_mask, run_ahead
from segcraft.errors import DataError, InputError

IGNORE = 255  # inside SegCraft, a pixel that no score or loss counts
MAX_CLASSES = 255


@dataclass(frozen=True)
class Pair:
    name: str
    image: Path
    mask: Path


@dataclass(frozen=True)
class Dataset:
    """Checked image and mask pairs. `read` returns pixels and ids that are safe to train on."""

    pairs: list[Pair]
    classes: list[str]
    ignore_index: int = IGNORE
    black_and_white: bool = False  # the masks show the object in white instead of storing its id
    pixels: dict[int, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def read(self, pair: Pair) -> tuple[np.ndarray, np.ndarray]:
        return read_image(pair.image), self.read_mask(pair)

    def read_mask(self, pair: Pair) -> np.ndarray:
        ids = read_mask(pair.mask)
        if self.black_and_white:
            return (ids > 127).astype(np.uint8)
        return np.where(ids == self.ignore_index, IGNORE, ids).astype(np.uint8)

    def split(self, fraction: float, seed: int) -> tuple["Dataset", "Dataset | None"]:
        """Hold out a fixed part of the pairs. At least one pair stays on each side."""
        if fraction == 0:
            return self, None
        if len(self.pairs) < 2:
            raise DataError(
                "One labeled image cannot be split into training and validation.",
                hint="Add images, or set data.val_fraction to 0 to train without a score.",
            )
        order = random.Random(seed).sample(self.pairs, len(self.pairs))
        held_out = min(max(round(len(order) * fraction), 1), len(order) - 1)
        by_name = sorted(order[:held_out], key=lambda pair: pair.name), sorted(order[held_out:], key=lambda pair: pair.name)
        return replace(self, pairs=by_name[1]), replace(self, pairs=by_name[0])

    def summary(self) -> dict[str, Any]:
        total = max(sum(self.pixels.values()), 1)
        return {
            "pairs": len(self.pairs),
            "mask_values": "black and white (white is class 1)" if self.black_and_white else "class ids",
            "classes": [
                {"id": index, "name": name, "percent": round(100 * self.pixels.get(index, 0) / total, 3)}
                for index, name in enumerate(self.classes)
            ],
            "warnings": self.warnings,
        }


def find_images(root: str | Path) -> list[Path]:
    """List the images in a folder and its subfolders, or return a single image file."""
    root = Path(root)
    if root.is_file():
        if root.suffix.lower() not in IMAGE_SUFFIXES:
            raise InputError(f"{root} is not an image type SegCraft reads.", hint=f"Use {', '.join(IMAGE_SUFFIXES)}.")
        return [root]
    if not root.is_dir():
        raise InputError(f"Folder not found: {root}")
    images = sorted(path for path in root.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file())
    if not images:
        raise InputError(f"No images found in {root}.", hint=f"SegCraft reads {', '.join(IMAGE_SUFFIXES)}.")
    return images


def pair_files(images: str | Path, masks: str | Path, *, mask_suffix: str = "") -> list[Pair]:
    """Match files by their path inside each folder, without the extension."""
    image_files = _by_name(images)
    mask_files = _by_name(masks, mask_suffix)
    unlabeled = sorted(image_files.keys() - mask_files.keys())
    orphans = sorted(mask_files.keys() - image_files.keys())
    if unlabeled or orphans:
        parts = []
        if unlabeled:
            parts.append(f"{len(unlabeled)} of {len(image_files)} images have no mask (first: {unlabeled[0]})")
        if orphans:
            parts.append(f"{len(orphans)} masks have no image (first: {orphans[0]})")
        raise DataError(
            "Images and masks do not match: " + "; ".join(parts) + ".",
            hint="cat_1.jpg needs cat_1.png. For cat_1_mask.png set the mask suffix to _mask.",
        )
    return [Pair(name, image_files[name], mask_files[name]) for name in sorted(image_files)]


def read_dataset(
    images: str | Path,
    masks: str | Path,
    *,
    classes: Sequence[str] = (),
    mask_suffix: str = "",
    ignore_index: int = IGNORE,
    threads: int = 4,
    on_progress: Callable[[int, int], None] | None = None,
) -> Dataset:
    """Pair the files, read every mask once, and stop on anything that would spoil training or a score."""
    pairs = pair_files(images, masks, mask_suffix=mask_suffix)
    pixels: Counter[int] = Counter()
    wrong_size: list[str] = []
    for done, (pair, ids, counts, same_size) in enumerate(run_ahead(_scan, pairs, threads), 1):
        pixels.update(dict(zip(ids.tolist(), counts.tolist())))
        if not same_size:
            wrong_size.append(pair.name)
        if on_progress:
            on_progress(done, len(pairs))
    if wrong_size:
        raise DataError(
            f"{len(wrong_size)} masks have a different size than their image (first: {wrong_size[0]}).",
            hint="Export each mask at the full size of its image.",
        )

    found = {value for value in pixels if value != ignore_index}
    black_and_white = ignore_index == IGNORE and len(classes) in (0, 2) and _is_black_and_white(pixels)
    if black_and_white:
        white = sum(count for value, count in pixels.items() if value > 127)
        pixels = Counter({0: sum(pixels.values()) - white, 1: white})
        found = {value for value, count in pixels.items() if count}
    if not found:
        raise DataError("Every mask pixel is marked as ignored, so there is nothing to learn or score.")

    names = list(classes) or _default_names(max(found), black_and_white)
    outside = sorted(value for value in found if not 0 <= value < len(names))
    if outside:
        raise DataError(
            f"The masks contain the ids {', '.join(map(str, outside[:8]))}, but there are only {len(names)} classes "
            f"(ids 0 to {len(names) - 1}).",
            hint="Add the missing class names, or save the masks as PNG: JPEG changes ids near edges.",
        )
    if len(names) > MAX_CLASSES:
        raise DataError(f"The masks need {len(names)} classes; SegCraft supports up to {MAX_CLASSES}.")

    dataset = Dataset(pairs, names, ignore_index, black_and_white, {key: pixels[key] for key in sorted(found)})
    return replace(dataset, warnings=_warnings(dataset, named=bool(classes)))


def _is_black_and_white(pixels: Counter[int]) -> bool:
    """Tell a drawing in black and white from class ids where 255 means "ignore". JPEG files add noise to both tones."""
    if set(pixels) <= {0, 1, 255}:
        return 1 not in pixels and 255 in pixels
    near_white = any(223 <= value < 255 for value in pixels)
    clear = sum(count for value, count in pixels.items() if value <= 32 or value >= 223)
    return near_white and clear > 0.99 * sum(pixels.values())


def _default_names(highest: int, black_and_white: bool) -> list[str]:
    if black_and_white:
        return ["background", "object"]
    return [f"class_{index}" for index in range(highest + 1)]


def _warnings(dataset: Dataset, *, named: bool) -> list[str]:
    warnings = []
    total = sum(dataset.pixels.values())
    absent = [name for index, name in enumerate(dataset.classes) if index not in dataset.pixels]
    rare = [dataset.classes[index] for index, count in dataset.pixels.items() if count < 0.001 * total]
    if absent:
        warnings.append(f"No mask contains: {', '.join(absent[:8])}. The model cannot learn or be scored on them.")
    if rare:
        warnings.append(f"Under 0.1% of pixels: {', '.join(rare[:8])}. Expect a low score unless you label more.")
    if not named and not dataset.black_and_white:
        warnings.append("No class names were given, so classes are called class_0, class_1 and so on.")
    if len(dataset.pairs) < 20:
        warnings.append(f"Only {len(dataset.pairs)} labeled images. Scores on so few images can change a lot between runs.")
    return warnings


def _scan(pair: Pair) -> tuple[Pair, np.ndarray, np.ndarray, bool]:
    mask = read_mask(pair.mask)
    ids, counts = np.unique(mask, return_counts=True)
    return pair, ids, counts, _shown_size(pair.image) == mask.shape


def _shown_size(path: Path) -> tuple[int, int]:
    """Height and width after the camera's rotation, without decoding the pixels."""
    with Image.open(path) as image:
        width, height = image.size
        turned = image.getexif().get(0x0112, 1) in (5, 6, 7, 8)
    return (width, height) if turned else (height, width)


def _by_name(root: str | Path, suffix: str = "") -> dict[str, Path]:
    root = Path(root)
    named: dict[str, Path] = {}
    for path in find_images(root):
        relative = path.relative_to(root) if root.is_dir() else Path(path.name)
        name = relative.with_suffix("").as_posix().removesuffix(suffix)
        if name in named:
            raise DataError(f"Two files share the name '{name}': {named[name].name} and {path.name}.", hint="Keep one of them.")
        named[name] = path
    return named
