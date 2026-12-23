import json

import numpy as np
import pytest
from conftest import CLASSES
from PIL import Image

import segcraft
from segcraft.errors import InputError, ModelError
from segcraft.scoring import match_classes

CPU = {"runtime": {"device": "cpu"}}


def test_models_are_scored_like_evaluate_and_ranked(tiny_model, scenes, tmp_path):
    images, masks = scenes(5)
    paths = [str(tiny_model(family).save(tmp_path / f"{family}.pt")) for family in ("pixels", "regions")]
    summary = segcraft.compare([*paths, paths[0]], images, masks, output=tmp_path / "out", config=CPU)
    assert [row["name"] for row in summary["models"]] != [] and len(summary["models"]) == 2
    for row in summary["models"]:
        alone = segcraft.evaluate(images, masks, model=row["name"], output=tmp_path / "alone", config=CPU)
        assert row["miou"] == alone["miou"] and row["classes"] == alone["classes"]
        assert row["megabytes"] > 0 and row["per_second"] > 0
    scores = [row["miou"] for row in summary["models"]]
    assert scores == sorted(scores, reverse=True)
    assert json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8")) == summary
    with Image.open(tmp_path / "out" / "sheet.jpg") as sheet:
        assert sheet.width > 4 * 240 and sheet.height > 4 * 240  # image, labels and two models; four examples


def test_classes_are_matched_by_name():
    assert match_classes(["disk", "background", "Square"], CLASSES).tolist() == [2, 0, 1]
    assert match_classes(["sky", "person"], ["background", "person"]).tolist() == [0, 1]
    assert match_classes(["sky", "road"], ["road", "car"]).tolist() == [2, 0], "without a background, other classes are wrong"
    with pytest.raises(ModelError, match="knows none of the labeled classes: background, polyp"):
        match_classes(["sky", "road"], ["background", "polyp"])


def test_a_model_with_more_classes_in_another_order_can_be_scored(tiny_model, scenes, tmp_path):
    """The same network scores the same when its classes only have other numbers."""
    from segcraft.models import load_model

    images, masks = scenes(4)
    model = tiny_model()
    model.save(tmp_path / "a.pt")
    order = [2, 0, 1]
    shuffled = load_model(tmp_path / "a.pt", classes=[CLASSES[index] for index in order])
    weights = model.network.state_dict()
    last = [name for name, value in weights.items() if name.endswith(("classifier.weight", "classifier.bias")) and len(value) == 3]
    shuffled.network.load_state_dict({**weights, **{name: weights[name][order] for name in last}})
    shuffled.save(tmp_path / "b.pt")
    scores = [
        segcraft.evaluate(images, masks, model=tmp_path / name, classes=CLASSES, output=tmp_path / "out", config=CPU)
        for name in ("a.pt", "b.pt")
    ]
    assert scores[0]["classes"] == scores[1]["classes"] and scores[0]["miou"] == scores[1]["miou"]


def test_comparing_nothing_is_explained():
    with pytest.raises(InputError, match="at least one model"):
        segcraft.compare([])


def test_unlabeled_pixels_stay_visible_in_the_pictures():
    from segcraft.comparison import _view
    from segcraft.data import Dataset

    image = np.full((240, 240, 3), 200, dtype=np.uint8)
    mask = np.full((240, 240), 255, dtype=np.uint8)
    mask[:, :100] = 1
    view = _view(image, mask, Dataset([], CLASSES))
    assert (view[:, 120:] == 200).all() and not (view[:, :90] == 200).all()
