"""Rules for class names that every library and every dataset share."""

from __future__ import annotations

from typing import Any, Sequence

BACKGROUND_NAMES = {"background", "bg", "void", "unlabeled"}


def background_of(classes: Sequence[str]) -> int | None:
    """The class that means "nothing here". It is not painted, and it includes everything that has no class of its own."""
    return 0 if classes[0].lower() in BACKGROUND_NAMES else None


def label_name(label: Any) -> str:
    """Use the first of several synonyms and one spelling for every library: 'traffic light' becomes traffic_light."""
    first = str(label).split(",")[0].strip().lower().strip("_")
    return first.removesuffix("-merged").removesuffix("-other").replace(" ", "_").replace("-", "_")
