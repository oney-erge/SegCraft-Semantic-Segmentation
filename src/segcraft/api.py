"""Everything SegCraft can do, as plain functions.

The command line, the web app and the MCP server call these functions and nothing below them, so all of them give the
same results and the same errors. Every function takes the common settings by name; any other setting goes through
`config`, which is a YAML file, a mapping, or a Config. Each returns a summary that is also saved as summary.json.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from segcraft.config import Config, load_config
from segcraft.errors import DataError, InputError
from segcraft.progress import Progress, ProgressCallback, StopCallback, write_json

Settings = str | Path | Mapping[str, Any] | Config | None


def predict(
    source: str | Path,
    *,
    model: str | Path | None = None,
    classes: Sequence[str] | None = None,
    output: str | Path | None = None,
    device: str | None = None,
    image_size: tuple[int, int] | None = None,
    max_seconds: float | None = None,
    every: int | None = None,
    save_masks: bool | None = None,
    config: Settings = None,
    on_progress: ProgressCallback | None = None,
    should_stop: StopCallback | None = None,
) -> dict[str, Any]:
    """Label every pixel of an image, a folder of images, a video file, or a video link.

    `classes` is only for a model that looks for what you name, such as `any-class`. Other models know their own.
    """
    from segcraft import prediction, video

    settings = load_config(config).with_values(
        {
            "model.name": _text(model),
            "model.image_size": image_size,
            "runtime.device": device,
            "predict.max_seconds": max_seconds,
            "predict.every": every,
            "predict.save_masks": save_masks,
        }
    )
    progress = Progress(on_progress)
    text = str(source)
    if video.is_url(text):
        progress("downloading")
        path = video.download(text, Path(settings.runtime.output) / "downloads", should_stop=should_stop)
    else:
        path = Path(source)
        if not path.exists():
            raise InputError(f"Not found: {path}", hint="Give an image, a folder of images, a video, or a link.")
    folder = Path(output) if output else Path(settings.runtime.output) / path.stem
    progress("loading model")
    loaded = _load(settings, classes or ())
    run = prediction.predict_video if prediction.is_video(path) else prediction.predict_images
    return prediction.finish(folder, run(loaded, path, folder, settings, progress, should_stop))


def train(
    images: str | Path | None = None,
    masks: str | Path | None = None,
    *,
    classes: Sequence[str] | None = None,
    model: str | Path | None = None,
    output: str | Path | None = None,
    val_images: str | Path | None = None,
    val_masks: str | Path | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    image_size: tuple[int, int] | None = None,
    device: str | None = None,
    resume: str | Path | None = None,
    config: Settings = None,
    on_progress: ProgressCallback | None = None,
    should_stop: StopCallback | None = None,
) -> dict[str, Any]:
    """Train on your images and masks. The result is a model file that `predict` accepts."""
    import torch
    import yaml

    from segcraft.models.model import read_training_state
    from segcraft.training import train_model

    settings = load_config(config).with_values(
        {
            "data.images": _text(images),
            "data.masks": _text(masks),
            "data.classes": list(classes) if classes else None,
            "data.val_images": _text(val_images),
            "data.val_masks": _text(val_masks),
            "model.name": _text(model),
            "model.image_size": image_size,
            "train.epochs": epochs,
            "train.batch_size": batch_size,
            "train.learning_rate": learning_rate,
            "train.resume": _text(resume),
            "runtime.device": device,
        }
    )
    progress = Progress(on_progress)
    saved = read_training_state(settings.train.resume) if settings.train.resume else None
    names = saved[0].info.classes if saved else settings.data.classes
    training = _dataset(settings, settings.data.images, settings.data.masks, names, progress)
    if settings.data.val_images or settings.data.val_masks:
        validation = _dataset(settings, settings.data.val_images, settings.data.val_masks, training.classes, progress)
    else:
        training, validation = training.split(settings.data.val_fraction, settings.train.seed)

    if output:
        folder = Path(output)
    else:
        folder = Path(settings.train.resume).parent if settings.train.resume else Path(settings.runtime.output) / "train"
    progress("loading model")
    torch.manual_seed(settings.train.seed)  # layers for new classes start from random numbers
    loaded, state = saved or (_load(settings, training.classes), None)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(settings.to_dict(), sort_keys=False), encoding="utf-8")
    result = train_model(
        loaded, training, validation, folder, settings, progress=progress, should_stop=should_stop, resume=state
    )
    summary = {
        "status": "completed",
        "model": {**loaded.info.summary(), "name": str(folder / "model.pt")},
        "best": result["best"],
        "epochs": len(result["history"]),
        "seconds": round(sum(row["seconds"] for row in result["history"]), 1),
        "device": result["device"],
        "data": {**training.summary(), "validation_pairs": len(validation.pairs) if validation else 0},
        "history": result["history"],
        "files": {
            "model": str(folder / "model.pt"),
            "last": str(folder / "last.pt"),
            "config": str(folder / "config.yaml"),
            "summary": str(folder / "summary.json"),
        },
    }
    write_json(folder / "summary.json", summary)
    return summary


def evaluate(
    images: str | Path | None = None,
    masks: str | Path | None = None,
    *,
    model: str | Path | None = None,
    classes: Sequence[str] | None = None,
    output: str | Path | None = None,
    image_size: tuple[int, int] | None = None,
    device: str | None = None,
    config: Settings = None,
    on_progress: ProgressCallback | None = None,
    should_stop: StopCallback | None = None,
) -> dict[str, Any]:
    """Score a trained model against labeled images.

    `classes` names the ids in the masks when they are not the classes of the model, which are then matched by name.
    """
    from segcraft.scoring import score

    settings = load_config(config).with_values(
        {
            "data.images": _text(images),
            "data.masks": _text(masks),
            "data.classes": list(classes) if classes else None,
            "model.name": _text(model),
            "model.image_size": image_size,
            "runtime.device": device,
        }
    )
    progress = Progress(on_progress)
    progress("loading model")
    loaded = _load_known(settings, settings.data.classes)
    names = settings.data.classes or loaded.info.classes
    dataset = _dataset(settings, settings.data.images, settings.data.masks, names, progress)
    scores = score(
        loaded,
        dataset,
        device=settings.runtime.device,
        batch_size=settings.runtime.batch_size,
        threads=settings.runtime.workers,
        progress=progress,
        should_stop=should_stop,
    )
    folder = Path(output) if output else Path(settings.runtime.output) / "evaluate"
    summary = {
        "status": "completed",
        "model": loaded.info.summary(),
        "images": len(dataset.pairs),
        **scores,
        "files": {"summary": str(folder / "summary.json")},
    }
    write_json(folder / "summary.json", summary)
    return summary


def compare(
    models: Sequence[str | Path],
    images: str | Path | None = None,
    masks: str | Path | None = None,
    *,
    classes: Sequence[str] | None = None,
    output: str | Path | None = None,
    device: str | None = None,
    config: Settings = None,
    on_progress: ProgressCallback | None = None,
    should_stop: StopCallback | None = None,
) -> dict[str, Any]:
    """Score several models on the same labeled images. Each one works at its own image size.

    `classes` names the ids in the masks. Without it, the first model says what they mean.
    """
    from segcraft.comparison import compare_models

    names = list(dict.fromkeys(str(model) for model in models))
    if not names:
        raise InputError("Name at least one model to score.", hint="Use `segcraft models` or a file from `segcraft train`.")
    settings = load_config(config).with_values(
        {
            "data.images": _text(images),
            "data.masks": _text(masks),
            "data.classes": list(classes) if classes else None,
            "runtime.device": device,
        }
    )
    progress = Progress(on_progress)
    wanted = settings.data.classes

    def load(name: str) -> Any:
        return _load_known(settings.with_values({"model.name": name}), wanted)

    labeled = wanted or load(names[0]).info.classes
    dataset = _dataset(settings, settings.data.images, settings.data.masks, labeled, progress)
    folder = Path(output) if output else Path(settings.runtime.output) / "compare"
    rows = compare_models(
        names,
        load,
        dataset,
        folder / "sheet.jpg",
        device=settings.runtime.device,
        batch_size=settings.runtime.batch_size,
        threads=settings.runtime.workers,
        progress=progress,
        should_stop=should_stop,
    )
    summary = {
        "status": "completed",
        "images": len(dataset.pairs),
        "classes": dataset.classes,
        "models": rows,
        "files": {"sheet": str(folder / "sheet.jpg"), "summary": str(folder / "summary.json")},
    }
    write_json(folder / "summary.json", summary)
    return summary


def export(
    model: str | Path | None = None,
    *,
    output: str | Path | None = None,
    image_size: tuple[int, int] | None = None,
    config: Settings = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Write a trained model as an ONNX file, next to a model file or under its name in the output folder."""
    from segcraft.onnx_file import export_onnx

    settings = load_config(config).with_values({"model.name": _text(model), "model.image_size": image_size})
    progress = Progress(on_progress)
    progress("loading model")
    loaded = _load(settings)
    source = Path(settings.model.name)
    beside = source.with_suffix(".onnx") if source.is_file() else Path(settings.runtime.output) / f"{source.name}.onnx"
    path = Path(output) if output else beside
    progress("exporting")
    details = export_onnx(loaded, path)
    return {"status": "completed", "model": loaded.info.summary(), **details, "files": {"onnx": str(path)}}


def check_data(
    images: str | Path,
    masks: str | Path,
    *,
    classes: Sequence[str] | None = None,
    config: Settings = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Look for mistakes in a labeled dataset without training anything."""
    settings = load_config(config).with_values({"data.classes": list(classes) if classes else None})
    dataset = _dataset(settings, str(images), str(masks), settings.data.classes, Progress(on_progress))
    return {"status": "completed", **dataset.summary()}


def _load(settings: Config, classes: Sequence[str] = ()) -> Any:
    from segcraft.models import load_model

    chosen = settings.model
    return load_model(
        chosen.name, classes=classes, encoder=chosen.encoder, pretrained=chosen.pretrained, image_size=chosen.image_size
    )


def _load_known(settings: Config, classes: Sequence[str]) -> Any:
    """Load a model to score it. `classes` only go to a model that has none of its own."""
    from segcraft.models import takes_class_names

    model = _load(settings, classes if classes and takes_class_names(settings.model.name) else ())
    model.require_trained()
    return model


def _dataset(settings: Config, images: str | None, masks: str | None, classes: Sequence[str], progress: Progress) -> Any:
    from segcraft.data import read_dataset

    if not images or not masks:
        raise DataError("Both an image folder and a mask folder are needed.", hint="Use --images and --masks.")
    return read_dataset(
        images,
        masks,
        classes=classes,
        mask_suffix=settings.data.mask_suffix,
        ignore_index=settings.data.ignore_index,
        threads=settings.runtime.workers,
        on_progress=lambda done, total: progress("checking data", done, total),
    )


def _text(value: str | Path | None) -> str | None:
    return None if value is None else str(value)
