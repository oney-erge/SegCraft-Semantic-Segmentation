"""Every setting, with its type, its limits and its default. This file is the only place that holds them.

A YAML file or a command-line flag changes a setting; anything it does not mention keeps the default below.
"""

from __future__ import annotations

import difflib
import math
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from types import UnionType
from typing import Annotated, Any, Literal, Mapping, Union, get_args, get_origin, get_type_hints

from segcraft.errors import ConfigError


@dataclass(frozen=True)
class Limits:
    low: float | None = None
    high: float | None = None
    above: float | None = None


Count = Annotated[int, Limits(low=1)]
Fraction = Annotated[float, Limits(low=0, high=1)]
Positive = Annotated[float, Limits(above=0)]
Size = tuple[Count, Count]


@dataclass(frozen=True)
class ModelConfig:
    name: str = "everyday"  # from `segcraft models`, a saved model file, a Hugging Face id, or an architecture
    encoder: str | None = None  # only for segmentation-models-pytorch architectures
    pretrained: bool = True
    image_size: Size | None = None  # [height, width] the model works at; None uses the model's own


@dataclass(frozen=True)
class DataConfig:
    images: str | None = None
    masks: str | None = None
    val_images: str | None = None  # without these, val_fraction of the training images is held out
    val_masks: str | None = None
    val_fraction: Annotated[float, Limits(low=0, high=0.9)] = 0.2
    classes: list[str] = field(default_factory=list)  # class 0 first; empty reads the ids from the masks
    mask_suffix: str = ""  # "_mask" when photo_1.jpg is labeled by photo_1_mask.png
    ignore_index: Annotated[int, Limits(low=0, high=255)] = 255


@dataclass(frozen=True)
class TrainConfig:
    epochs: Count = 30
    batch_size: Count = 4
    learning_rate: Positive | None = None  # None uses the rate that suits the kind of network
    loss: Literal["cross_entropy_dice", "cross_entropy"] = "cross_entropy_dice"
    augment: bool = True
    half_precision: bool = True  # on a GPU only
    patience: Count | None = None  # stop after this many epochs without a better score
    seed: int = 42
    resume: str | None = None  # a last.pt file


@dataclass(frozen=True)
class PredictConfig:
    max_seconds: Positive | None = None
    every: Count = 1  # use every Nth video frame
    save_masks: bool | None = None  # None saves masks for images and skips them for video
    overlay_alpha: Fraction = 0.45


@dataclass(frozen=True)
class DisplayConfig:
    panel: bool = True
    max_classes: Count = 8  # rows in the panel; the summary always lists every class
    position: Literal["top_left", "top_right", "bottom_left", "bottom_right"] = "bottom_left"


@dataclass(frozen=True)
class RuntimeConfig:
    device: str = "auto"  # auto, cpu, cuda or cuda:N
    output: str = "outputs"  # each run gets its own folder in here unless a folder is given
    batch_size: Count | None = None  # frames per batch when predicting; None fits it to free memory
    workers: Count = 4  # threads that read and write files


@dataclass(frozen=True)
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    predict: PredictConfig = field(default_factory=PredictConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def to_dict(self) -> dict[str, Any]:
        return _plain(asdict(self))

    def with_values(self, values: Mapping[str, Any]) -> "Config":
        """Return a copy with {"train.epochs": 5, ...} applied. None means "not given" and changes nothing."""
        nested: dict[str, dict[str, Any]] = {}
        for key, value in values.items():
            if value is None:
                continue
            section, _, name = key.partition(".")
            nested.setdefault(section, {})[name] = value
        return _merge(self, nested, "")


def load_config(source: str | Path | Mapping[str, Any] | Config | None = None) -> Config:
    """Read a YAML file or a mapping over the defaults."""
    if isinstance(source, Config):
        return source
    if source is None:
        return Config()
    if isinstance(source, Mapping):
        return _merge(Config(), source, "")

    import yaml

    path = Path(source)
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"Settings file not found: {path}") from exc
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"{path} cannot be read: {exc.strerror}") from exc
    if loaded is None:
        return Config()
    if not isinstance(loaded, Mapping):
        raise ConfigError(f"{path} must contain sections such as `model:` and `train:`.")
    return _merge(Config(), loaded, "")


def parse_assignment(text: str) -> tuple[str, Any]:
    """Turn `train.epochs=5` into ("train.epochs", 5)."""
    import yaml

    key, separator, value = text.partition("=")
    if not separator or "." not in key:
        raise ConfigError(f"Cannot read '{text}'.", hint="Write it as section.name=value, for example train.epochs=5.")
    try:
        return key.strip(), yaml.safe_load(value)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Cannot read the value in '{text}'.", hint="Lists look like [512, 512].") from exc


def describe_settings() -> list[tuple[str, str, Any]]:
    """List (name, type, default) for documentation and for checking the guide against the code."""
    rows = []
    for section in fields(Config):
        cls = section.default_factory  # type: ignore[union-attr]
        for name, hint in get_type_hints(cls).items():
            rows.append((f"{section.name}.{name}", _type_name(hint), _plain(getattr(cls(), name))))
    return rows


def _merge(current: Any, values: Any, where: str) -> Any:
    if not isinstance(values, Mapping):
        raise ConfigError(f"'{where}' must be a section with named settings.")
    hints = get_type_hints(type(current), include_extras=True)
    changes = {}
    for key, value in values.items():
        name = f"{where}.{key}" if where else str(key)
        if key not in hints:
            raise ConfigError(f"Unknown setting '{name}'.", hint=_suggest(str(key), hints, where))
        existing = getattr(current, key)
        if is_dataclass(existing):
            changes[key] = _merge(existing, {} if value is None else value, name)
        else:
            changes[key] = _read(value, hints[key], name)
    return replace(current, **changes)


def _suggest(key: str, known: Mapping[str, Any], where: str) -> str:
    match = difflib.get_close_matches(key, known, n=1)
    if match:
        return f"Did you mean '{where + '.' if where else ''}{match[0]}'?"
    return f"Known here: {', '.join(known)}."


def _read(value: Any, hint: Any, name: str) -> Any:
    limits = None
    if get_origin(hint) is Annotated:
        hint, limits = get_args(hint)[:2]
    origin = get_origin(hint)

    if origin in (Union, UnionType):
        if value is None and type(None) in get_args(hint):
            return None
        inner = next(item for item in get_args(hint) if item is not type(None))
        return _read(value, inner, name)
    if origin is Literal:
        if value not in get_args(hint):
            raise ConfigError(f"{name} must be one of: {', '.join(get_args(hint))}.")
        return value
    if origin is tuple:
        items = get_args(hint)
        if not isinstance(value, (list, tuple)) or len(value) != len(items):
            raise ConfigError(f"{name} must be a list of {len(items)} numbers, for example [512, 512].")
        return tuple(_read(item, kind, name) for item, kind in zip(value, items))
    if origin is list:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{name} must be a list.")
        return [_read(item, get_args(hint)[0], name) for item in value]

    if hint is float and isinstance(value, (int, float, str)) and not isinstance(value, bool):
        value = _number(value)  # YAML reads 1e-4 as text
    if hint is str and isinstance(value, Path):
        value = str(value)
    if not isinstance(value, hint) or (hint is not bool and isinstance(value, bool)):
        raise ConfigError(f"{name} must be {_type_name(hint)}, not {value!r}.")
    if limits is not None:
        _check_limits(value, limits, name)
    return value


def _number(value: float | str) -> float | str:
    """The finite number that was written, or the text of whatever it was instead."""
    try:
        number = float(value)
    except ValueError:
        return str(value)
    return number if math.isfinite(number) else str(value)


def _check_limits(value: float, limits: Limits, name: str) -> None:
    if limits.low is not None and value < limits.low:
        raise ConfigError(f"{name} must be at least {limits.low:g}, not {value}.")
    if limits.high is not None and value > limits.high:
        raise ConfigError(f"{name} must be at most {limits.high:g}, not {value}.")
    if limits.above is not None and value <= limits.above:
        raise ConfigError(f"{name} must be more than {limits.above:g}, not {value}.")


def _type_name(hint: Any) -> str:
    if get_origin(hint) is Annotated:
        hint = get_args(hint)[0]
    origin, args = get_origin(hint), get_args(hint)
    if origin in (Union, UnionType):
        return " or ".join("nothing" if item is type(None) else _type_name(item) for item in args)
    if origin is Literal:
        return " or ".join(args)
    if origin is tuple:
        return "[height, width]"
    if origin is list:
        return "a list"
    return {bool: "true or false", int: "a whole number", float: "a number", str: "text"}[hint]


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return None if value is MISSING else value
