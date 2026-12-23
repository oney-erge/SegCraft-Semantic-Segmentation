"""Label every pixel of an image, a folder of images, or a video, and write results people can look at and use."""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from PIL import Image

from segcraft import video
from segcraft.config import Config
from segcraft.data import VIDEO_SUFFIXES, find_images, read_image, run_ahead
from segcraft.engine import Batch, in_background, segment
from segcraft.models import Model, ModelInfo
from segcraft.progress import Progress, StopCallback, write_json
from segcraft.render import draw_panel, paint, palette


def predict_images(
    model: Model, source: Path, output: Path, config: Config, progress: Progress, should_stop: StopCallback | None
) -> dict[str, Any]:
    paths = find_images(source)
    root = source if source.is_dir() else source.parent
    colors = palette(model.info.classes)
    totals = ClassTotals(model.info)
    keep_masks = config.predict.save_masks is not False

    def results() -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
        names = iter(_result_names([path.relative_to(root) for path in paths]))
        for batch in _segment(model, run_ahead(read_image, paths, config.runtime.workers), config, should_stop):
            totals.add(batch)
            painted = _paint(batch, model.info, colors, config).cpu().numpy()
            for index, mask in enumerate(batch.masks.cpu().numpy()):
                if config.display.panel:
                    draw_panel(painted[index], class_rows(model.info, batch.pixels[index]), colors, config.display)
                yield next(names), painted[index], mask

    def save(result: tuple[str, np.ndarray, np.ndarray]) -> None:
        name, painted, mask = result
        _save(Image.fromarray(painted), output / "overlays" / f"{name}.jpg", quality=92)
        if keep_masks:
            save_mask(mask, output / "masks" / f"{name}.png", colors)

    start = time.perf_counter()
    for done, _ in enumerate(run_ahead(save, results(), config.runtime.workers), 1):
        progress("predicting", done, len(paths))
    files = {"overlays": str(output / "overlays")} | ({"masks": str(output / "masks")} if keep_masks else {})
    return _summarize(model, "images", source, output, len(paths), time.perf_counter() - start, totals, files, config)


def predict_video(
    model: Model, source: Path, output: Path, config: Config, progress: Progress, should_stop: StopCallback | None
) -> dict[str, Any]:
    info = video.read_info(source)
    every = config.predict.every
    fps = info.fps / every
    limit = max(round(config.predict.max_seconds * fps), 1) if config.predict.max_seconds else None
    expected = min(filter(None, (limit, -(-info.frames // every))), default=0)
    colors = palette(model.info.classes)
    totals = ClassTotals(model.info)
    keep_masks = bool(config.predict.save_masks)

    def results() -> Iterator[tuple[np.ndarray, np.ndarray | None]]:
        frames = in_background(video.read_frames(source, every=every, max_frames=limit))
        for batch in _segment(model, frames, config, should_stop):
            totals.add(batch)
            pairs = torch.cat([batch.images, _paint(batch, model.info, colors, config)], dim=2).cpu().numpy()
            if config.display.panel:
                for pair, pixels in zip(pairs, batch.pixels):
                    draw_panel(pair[:, info.width :], class_rows(model.info, pixels), colors, config.display)
            yield pairs, batch.masks.cpu().numpy() if keep_masks else None

    files = {"overlay": output / "overlay.mp4", "comparison": output / "comparison.mp4"}
    views = {files["overlay"]: (info.width, info.width), files["comparison"]: (0, 2 * info.width)}
    done = 0
    start = time.perf_counter()
    with video.VideoWriter(views, info.height, fps, sound_from=source if info.audio else None) as writer:
        for pairs, masks in in_background(results(), ahead=2):
            for index, pair in enumerate(pairs):
                writer.write(pair)
                if masks is not None:
                    save_mask(masks[index], output / "masks" / f"{done:06d}.png", colors)
                done += 1
            progress("predicting", done, expected)
    if keep_masks:
        files["masks"] = output / "masks"
    seconds = time.perf_counter() - start
    summary = _summarize(model, "video", source, output, done, seconds, totals, {k: str(v) for k, v in files.items()}, config)
    summary["video"] = {**info.to_dict(), "output_fps": round(fps, 3)}
    return summary


def is_video(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_SUFFIXES


class ClassTotals:
    """Pixels and average confidence of every class over a whole run."""

    def __init__(self, info: ModelInfo) -> None:
        self.info = info
        self.pixels = np.zeros(len(info.classes), dtype=np.int64)
        self.weighted = np.zeros(len(info.classes))

    def add(self, batch: Batch) -> None:
        self.pixels += batch.pixels.sum(0)
        self.weighted += (batch.pixels * batch.confidence).sum(0)

    def rows(self) -> list[dict[str, Any]]:
        rows = class_rows(self.info, self.pixels, with_background=True)
        colors = palette(self.info.classes)
        for row in rows:
            row["color"] = "#" + colors[row["id"]].tobytes().hex()
            row["confidence"] = round(float(self.weighted[row["id"]] / self.pixels[row["id"]]), 3)
        return rows


def class_rows(info: ModelInfo, pixels: np.ndarray, *, with_background: bool = False) -> list[dict[str, Any]]:
    """Classes that were found, largest first."""
    total = max(int(pixels.sum()), 1)
    order = [int(index) for index in np.argsort(-pixels, kind="stable") if pixels[index] > 0]
    return [
        {"id": index, "name": info.classes[index], "percent": round(100 * int(pixels[index]) / total, 3)}
        for index in order
        if with_background or index != info.background
    ]


def save_mask(mask: np.ndarray, path: Path, colors: np.ndarray) -> None:
    """Save class ids as a PNG that also looks right in an image viewer."""
    image = Image.fromarray(mask).convert("P") if mask.dtype != np.uint8 else Image.frombytes("P", mask.shape[::-1], mask.tobytes())
    image.putpalette(colors.tobytes())
    _save(image, path, compress_level=1)


def _result_names(paths: list[Path]) -> list[str]:
    """Names without the ending, except where a.jpg and a.png would become the same result."""
    names = [path.with_suffix("").as_posix() for path in paths]
    seen = Counter(name.lower() for name in names)
    return [name if seen[name.lower()] == 1 else path.as_posix() for name, path in zip(names, paths)]


def _save(image: Image.Image, path: Path, **options: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, **options)


def _segment(model: Model, images: Any, config: Config, should_stop: StopCallback | None) -> Iterator[Batch]:
    return segment(
        model, images, device=config.runtime.device, batch_size=config.runtime.batch_size, should_stop=should_stop
    )


def _paint(batch: Batch, info: ModelInfo, colors: np.ndarray, config: Config) -> torch.Tensor:
    return paint(batch.images, batch.masks, colors, config.predict.overlay_alpha, info.background)


def _summarize(
    model: Model,
    kind: str,
    source: Path,
    output: Path,
    count: int,
    seconds: float,
    totals: ClassTotals,
    files: dict[str, str],
    config: Config,
) -> dict[str, Any]:
    summary = {
        "status": "completed",
        "kind": kind,
        "source": str(source),
        "frames" if kind == "video" else "images": count,
        "seconds": round(seconds, 2),
        "per_second": round(count / seconds, 2) if seconds else None,
        "device": str(next(model.network.parameters()).device),
        "model": model.info.summary(),
        "classes": totals.rows(),
        "files": files | {"summary": str(output / "summary.json")},
    }
    return summary


def finish(output: Path, summary: dict[str, Any]) -> dict[str, Any]:
    write_json(output / "summary.json", summary)
    return summary
