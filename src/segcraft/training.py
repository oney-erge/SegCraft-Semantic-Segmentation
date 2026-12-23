"""Train a model on labeled images and keep the version that scores best on images it has not seen."""

from __future__ import annotations

import math
import random
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

from segcraft.config import Config
from segcraft.data import Dataset, Pair, run_ahead
from segcraft.data.dataset import IGNORE
from segcraft.device import choose_device
from segcraft.errors import Canceled, DeviceError, ModelError
from segcraft.models import Model, ModelInfo
from segcraft.progress import Progress, StopCallback
from segcraft.scoring import score

NEW_LAYER_SPEEDUP = 10  # layers without trained weights learn faster than the ones that already know something


def train_model(
    model: Model,
    training: Dataset,
    validation: Dataset | None,
    output: Path,
    config: Config,
    *,
    progress: Progress,
    should_stop: StopCallback | None = None,
    resume: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train and write model.pt (the best epoch) and last.pt (for resuming). Returns the history and the best scores."""
    settings = config.train
    device = choose_device(config.runtime.device)
    use_half = settings.half_precision and device.type == "cuda"
    model.to(device)

    steps = math.ceil(len(training.pairs) / settings.batch_size)
    new_layers = set(resume["new_layers"] if resume else model.untrained)
    learning_rate = settings.learning_rate or model.network.learning_rate
    optimizer = _optimizer(model, new_layers, learning_rate)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, _warm_up_then_cosine(steps * settings.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_half)
    history: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    stale = 0
    if resume:
        optimizer.load_state_dict(resume["optimizer"])
        schedule.load_state_dict(resume["schedule"])
        if resume["scaler"]:  # empty when the training so far ran without half precision
            scaler.load_state_dict(resume["scaler"])
        history, best, stale = resume["history"], resume["best"], resume["stale"]
    origin = model.info
    model.untrained = ()  # from here on the model learns these classes, so its own scores are allowed

    for epoch in range(len(history) + 1, settings.epochs + 1):
        start = time.perf_counter()
        torch.manual_seed(settings.seed * 100_003 + epoch)  # a resumed run draws the same numbers as an uninterrupted one
        model.network.train()
        losses = []
        for step, (images, target) in enumerate(_batches(training, model.info, config, epoch), 1):
            if should_stop and should_stop():
                raise Canceled("Training was stopped.", hint=_resume_hint(output, history))
            optimizer.zero_grad(set_to_none=True)
            try:
                with torch.autocast(device.type, torch.float16, enabled=use_half):
                    inputs = _normalize(images.to(device), model.info, augment=settings.augment)
                    loss = model.network.loss(inputs, target.to(device), settings.loss)
                scaler.scale(loss).backward()
            except torch.cuda.OutOfMemoryError as exc:
                raise DeviceError(
                    f"The GPU ran out of memory with {settings.batch_size} images per step.",
                    hint="Use a smaller --batch-size or --size, or close other programs that use the GPU.",
                ) from exc
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.network.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            losses.append(loss.detach())
            progress("training", (epoch - 1) * steps + step, steps * settings.epochs, epoch=epoch, epochs=settings.epochs)

        row: dict[str, Any] = {"epoch": epoch, "loss": round(float(torch.stack(losses).mean()), 4)}
        if not math.isfinite(row["loss"]):
            raise ModelError("Training became unstable (the loss is not a number).", hint="Try a lower --learning-rate.")
        if validation is not None:
            scores = score(model, validation, device=str(device), threads=config.runtime.workers, should_stop=should_stop)
            row |= {"miou": scores["miou"], "pixel_accuracy": scores["pixel_accuracy"]}
        else:
            scores = {"miou": None}
        row["seconds"] = round(time.perf_counter() - start, 1)
        history.append(row)

        improved = validation is None or best is None or scores["miou"] > best["miou"]
        stale = 0 if improved else stale + 1
        model.info = replace(origin, training=_describe(origin, training, validation, epoch, scores, learning_rate))
        if improved:
            best = {"epoch": epoch, **scores}
            model.save(output / "model.pt")
        state = {"optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(), "scaler": scaler.state_dict()}
        state |= {"new_layers": sorted(new_layers), "history": history, "best": best, "stale": stale}
        model.save(output / "last.pt", state)
        progress("epoch", epoch, settings.epochs, **row, best=improved)
        if settings.patience and stale >= settings.patience:
            break
    return {"history": history, "best": best, "device": str(device)}


def _describe(
    info: ModelInfo, training: Dataset, validation: Dataset | None, epoch: int, scores: dict[str, Any], learning_rate: float
) -> dict[str, Any]:
    from segcraft import __version__

    return {
        "started_from": info.name,
        "images": len(training.pairs),
        "validation_images": len(validation.pairs) if validation else 0,
        "epoch": epoch,
        "learning_rate": learning_rate,
        "miou": scores["miou"],
        "segcraft": __version__,
        "date": datetime.now(timezone.utc).date().isoformat(),
    }


def _resume_hint(output: Path, history: list[dict[str, Any]]) -> str:
    return f"Continue later with --resume {output / 'last.pt'}." if history else ""


def _optimizer(model: Model, new_layers: set[str], learning_rate: float) -> torch.optim.Optimizer:
    groups: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
    for name, parameter in model.network.named_parameters():
        if parameter.requires_grad:
            speed = NEW_LAYER_SPEEDUP if name in new_layers else 1
            decay = 0.01 if parameter.ndim > 1 else 0.0  # biases and normalization layers are not pulled toward zero
            groups.setdefault((learning_rate * speed, decay), []).append(parameter)
    return torch.optim.AdamW([{"params": part, "lr": rate, "weight_decay": decay} for (rate, decay), part in groups.items()])


def _warm_up_then_cosine(total: int) -> Any:
    warm_up = max(round(0.05 * total), 1)

    def factor(step: int) -> float:
        if step < warm_up:
            return (step + 1) / warm_up
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min((step - warm_up) / max(total - warm_up, 1), 1)))

    return factor


def _batches(dataset: Dataset, info: ModelInfo, config: Config, epoch: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Shuffle, and fill the last batch from the start of the list so that every step has the same size."""
    size = config.train.batch_size
    order = random.Random(config.train.seed * 100_003 + epoch).sample(dataset.pairs, len(dataset.pairs))
    while len(order) % size:
        order += order[: size - len(order) % size]
    numbered = [(pair, f"{config.train.seed}/{epoch}/{index}") for index, pair in enumerate(order)]
    samples = run_ahead(lambda item: _sample(dataset, info, *item, config.train.augment), numbered, config.runtime.workers)
    images, targets = [], []
    for image, target in samples:
        images.append(image)
        targets.append(target)
        if len(images) == size:
            yield torch.from_numpy(np.stack(images)), torch.from_numpy(np.stack(targets)).long()
            images, targets = [], []


def _sample(dataset: Dataset, info: ModelInfo, pair: Pair, seed: str, augment: bool) -> tuple[np.ndarray, np.ndarray]:
    """Resize like prediction does, then vary the scale, cut a random window of the training size and maybe mirror it."""
    import cv2

    chance = random.Random(seed)
    image, target = dataset.read(pair)
    scale = math.exp(chance.uniform(math.log(0.6), math.log(1.7))) if augment else 1.0
    height, width = (max(round(side * scale), 1) for side in info.working_size(*target.shape))
    method = cv2.INTER_AREA if height < target.shape[0] else cv2.INTER_LINEAR
    image = cv2.resize(image, (width, height), interpolation=method)
    target = cv2.resize(target, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)

    high, wide = info.image_size
    top, left = chance.randint(0, max(height - high, 0)), chance.randint(0, max(width - wide, 0))
    image, target = image[top : top + high, left : left + wide], target[top : top + high, left : left + wide]
    missing = high - image.shape[0], wide - image.shape[1]
    image = np.pad(image, ((0, missing[0]), (0, missing[1]), (0, 0)))
    target = np.pad(target, ((0, missing[0]), (0, missing[1])), constant_values=IGNORE)
    if augment and chance.random() < 0.5:
        image, target = image[:, ::-1], target[:, ::-1]
    return image.copy(), target.copy()


def _normalize(images: torch.Tensor, info: ModelInfo, *, augment: bool) -> torch.Tensor:
    inputs = images.permute(0, 3, 1, 2).float() / 255
    if augment:  # brightness, contrast and color strength, different for every image
        change = 1 + 0.5 * (torch.rand(3, len(inputs), 1, 1, 1, device=inputs.device) - 0.5)
        inputs = (inputs * change[0]).clamp(0, 1)
        inputs = torch.lerp(inputs.mean((1, 2, 3), keepdim=True), inputs, change[1]).clamp(0, 1)
        inputs = torch.lerp(inputs.mean(1, keepdim=True), inputs, change[2]).clamp(0, 1)
    mean, std = (inputs.new_tensor(values)[:, None, None] for values in (info.mean, info.std))
    return (inputs - mean) / std
