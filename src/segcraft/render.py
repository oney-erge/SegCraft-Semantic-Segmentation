"""Paint masks over images and draw the panel that names the classes."""

from __future__ import annotations

import colorsys
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from segcraft.config import DisplayConfig

# Colors people expect for common classes. Every other class gets its own color from its number.
FAMILIAR = {
    "road": (128, 84, 160), "sidewalk": (240, 110, 180), "pavement": (240, 110, 180), "building": (150, 140, 130),
    "sky": (90, 170, 240), "tree": (70, 160, 70), "vegetation": (70, 160, 70), "grass": (140, 200, 80),
    "water": (40, 120, 200), "sea": (40, 120, 200), "river": (40, 120, 200), "person": (235, 60, 60),
    "car": (30, 100, 255), "truck": (0, 190, 200), "bus": (0, 220, 150), "bicycle": (230, 200, 40),
    "motorcycle": (255, 140, 0), "traffic_light": (255, 220, 0), "traffic_sign": (255, 190, 60),
    "background": (0, 0, 0), "object": (0, 200, 235),
}  # fmt: skip


def palette(classes: Sequence[str]) -> np.ndarray:
    """One RGB color per class, always the same for the same list of classes."""
    colors = []
    for index, name in enumerate(classes):
        hue = (0.07 + index * 0.618034) % 1  # steps of the golden ratio keep neighboring numbers apart
        shade = colorsys.hsv_to_rgb(hue, 0.55 + 0.4 * (index % 3) / 2, 0.95 - 0.3 * (index % 4) / 3)
        colors.append(FAMILIAR.get(name, tuple(round(255 * part) for part in shade)))
    return np.array(colors, dtype=np.uint8)


def paint(images: torch.Tensor, masks: torch.Tensor, colors: np.ndarray, alpha: float, background: int | None) -> torch.Tensor:
    """Blend class colors into uint8 images (B, H, W, 3) and draw the borders between classes solid. Stays on the device."""
    lookup = torch.from_numpy(colors).to(images.device)
    ids = masks.long()
    border = torch.zeros_like(masks, dtype=torch.bool)
    border[:, 1:] |= masks[:, 1:] != masks[:, :-1]
    border[:, :, 1:] |= masks[:, :, 1:] != masks[:, :, :-1]
    strength = torch.full(masks.shape, alpha, device=images.device).masked_fill(border, min(alpha + 0.4, 1.0))
    if background is not None:
        strength = strength.masked_fill(ids == background, 0)
    return torch.lerp(images.float(), lookup[ids].float(), strength[..., None]).round().to(torch.uint8)


def draw_sheet(columns: dict[str, Sequence[np.ndarray]], path: Path) -> None:
    """Put pictures side by side, one titled column per entry. Pictures in the same row have the same size."""
    from PIL import Image, ImageDraw

    gap, title = 6, 26
    rows = list(zip(*columns.values()))
    widths = [max(picture.shape[1] for picture in column) for column in columns.values()]
    heights = [row[0].shape[0] for row in rows]
    size = (sum(widths) + gap * (len(widths) + 1), title + sum(heights) + gap * (len(heights) + 1))
    sheet = Image.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    left = gap
    for index, (name, width) in enumerate(zip(columns, widths)):
        font = _font(15)
        while font.getlength(name) > width and len(name) > 4:  # a long path keeps its end, which tells models apart
            name = "..." + name.removeprefix("...")[1:]
        draw.text((left, gap), name, fill=(20, 20, 20), font=font)
        top = title + gap
        for row, height in zip(rows, heights):
            sheet.paste(Image.fromarray(row[index]), (left, top))
            top += height + gap
        left += width + gap
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=92)


def draw_panel(image: np.ndarray, rows: Sequence[dict[str, Any]], colors: np.ndarray, display: DisplayConfig) -> None:
    """Draw class names with their share of the image onto `image`, in place."""
    from PIL import Image, ImageDraw

    rows = rows[: display.max_classes]
    height, width = image.shape[:2]
    unit = max(round(min(height, width) / 45), 9)
    if not rows or height < 6 * unit or width < 16 * unit:
        return
    font = _font(unit)
    names = [row["name"].replace("_", " ") for row in rows]
    values = [f"{row['percent']:.1f}%" for row in rows]
    wide = min(int(max(map(font.getlength, names)) + font.getlength("100.0%") + 4 * unit), width)
    high = min(int((1.5 * len(rows) + 1) * unit), height)
    top = 0 if display.position.startswith("top") else height - high
    left = 0 if display.position.endswith("left") else width - wide
    area = image[top : top + high, left : left + wide]
    panel = Image.fromarray((area * 0.3).astype(np.uint8))
    draw = ImageDraw.Draw(panel)
    for index, (row, name, value) in enumerate(zip(rows, names, values)):
        y = int((0.6 + 1.5 * index) * unit)
        draw.rectangle((unit * 0.7, y + unit * 0.15, unit * 1.5, y + unit * 0.95), fill=tuple(int(part) for part in colors[row["id"]]))
        draw.text((unit * 2, y), name, fill=(245, 245, 245), font=font)
        draw.text((wide - unit * 0.7, y), value, fill=(215, 215, 215), font=font, anchor="ra")
    image[top : top + high, left : left + wide] = np.asarray(panel)


@lru_cache(maxsize=8)
def _font(size: int) -> Any:
    from PIL import ImageFont

    return ImageFont.load_default(size)
