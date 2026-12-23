"""The trained models SegCraft offers by name, and who may use their weights for what."""

from __future__ import annotations

from functools import cache
from importlib.resources import files
from typing import Any

import yaml

# Licenses on Hugging Face model pages that allow commercial use without asking anyone.
OPEN_LICENSES = {"mit", "apache-2.0", "bsd", "bsd-2-clause", "bsd-3-clause", "cc0-1.0", "cc-by-4.0", "unlicense"}


@cache
def catalog() -> dict[str, dict[str, Any]]:
    return yaml.safe_load(files("segcraft.models").joinpath("catalog.yaml").read_text(encoding="utf-8"))


def list_models() -> list[dict[str, Any]]:
    """Describe every trained model that can be used by name."""
    return [{"name": name, **entry} for name, entry in catalog().items()]


def default_model() -> str:
    return next(iter(catalog()))


def license_of(weights: str) -> dict[str, Any]:
    """Say what the publisher of these weights allows. `commercial` is None when that is not known."""
    for entry in catalog().values():
        if entry["weights"] == weights:
            return {key: entry[key] for key in ("license", "commercial", "trained_on")}
    if "/" not in weights:
        return {"license": "not stated", "commercial": None, "trained_on": None}
    try:
        from huggingface_hub import model_info

        card = model_info(weights, timeout=10).card_data
        stated = str((card.to_dict() if card else {}).get("license") or "not stated")
    except Exception:  # offline, private or removed: the license stays unknown, which is what the summary then says
        stated = "not stated"
    lowered = stated.lower()
    commercial = True if lowered in OPEN_LICENSES else False if "-nc" in lowered else None
    return {"license": stated, "commercial": commercial, "trained_on": None}
