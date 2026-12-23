import numpy as np
import pytest
import torch
from conftest import CLASSES

import segcraft
from segcraft.data import read_mask
from segcraft.errors import Canceled, DataError
from segcraft.models import load_model
from segcraft.scoring import scores_from

FAST = {"runtime": {"device": "cpu"}, "train": {"learning_rate": 0.003, "batch_size": 4}}


def start_from(model, tmp_path):
    return model.save(tmp_path / "start.pt")


@pytest.mark.parametrize("family", ["pixels", "regions"])
def test_training_scoring_and_predicting_agree(tiny_model, scenes, tmp_path, family):
    """The point of the shared model file. In version 0.1, training reported 0.98 and `predict` then scored 0.18 to 0.40."""
    images, masks = scenes(8, "train")
    val_images, val_masks = scenes(4, "val", sizes=((72, 96), (100, 60)))
    trained = segcraft.train(
        images,
        masks,
        val_images=val_images,
        val_masks=val_masks,
        classes=CLASSES,
        model=start_from(tiny_model(family), tmp_path),
        output=tmp_path / "run",
        epochs=3,
        config=FAST,
    )
    best = trained["best"]["miou"]

    scored = segcraft.evaluate(val_images, val_masks, model=trained["files"]["model"], output=tmp_path / "eval", config=FAST)
    assert scored["miou"] == pytest.approx(best, abs=1e-3)

    predicted = segcraft.predict(val_images, model=trained["files"]["model"], output=tmp_path / "out", config=FAST)
    confusion = np.zeros((3, 3), dtype=np.int64)
    for path in val_masks.iterdir():
        truth, guess = read_mask(path), read_mask(tmp_path / "out" / "masks" / path.name)
        np.add.at(confusion, (truth, guess), 1)
    assert scores_from(confusion, CLASSES)["miou"] == pytest.approx(best, abs=1e-3)
    assert predicted["model"]["classes"] == 3


def test_training_learns_an_easy_task(tiny_model, scenes, tmp_path):
    images, masks = scenes(16)
    trained = segcraft.train(
        images, masks, classes=CLASSES, model=start_from(tiny_model(), tmp_path), output=tmp_path / "run", epochs=20, config=FAST
    )
    assert trained["best"]["miou"] > 0.6
    assert trained["history"][-1]["loss"] < trained["history"][0]["loss"]


def test_the_model_file_remembers_how_it_was_made(tiny_model, scenes, tmp_path):
    images, masks = scenes(6)
    trained = segcraft.train(
        images, masks, classes=["background", "nut", "bolt"], model=start_from(tiny_model(), tmp_path), output=tmp_path / "run",
        epochs=1, config=FAST,
    )  # fmt: skip
    info = load_model(trained["files"]["model"]).info
    assert info.classes == ["background", "nut", "bolt"]
    assert info.training["images"] == 5 and info.training["validation_images"] == 1
    assert info.training["miou"] == trained["best"]["miou"]
    assert segcraft.load_config(trained["files"]["config"]).train.epochs == 1


def test_a_stopped_run_continues_where_it_was(tiny_model, scenes, tmp_path):
    images, masks = scenes(6)
    start = start_from(tiny_model(classes=["other", "things"]), tmp_path)  # so that some layers are new
    whole = segcraft.train(images, masks, classes=CLASSES, model=start, output=tmp_path / "whole", epochs=3, config=FAST)

    seen = []

    def after_first_epoch():
        return bool(seen)

    with pytest.raises(Canceled, match="--resume"):
        segcraft.train(
            images, masks, classes=CLASSES, model=start, output=tmp_path / "parts", epochs=3, config=FAST,
            on_progress=lambda event: seen.append(1) if event["stage"] == "epoch" else None, should_stop=after_first_epoch,
        )  # fmt: skip
    parts = segcraft.train(images, masks, resume=tmp_path / "parts" / "last.pt", epochs=3, config=FAST)
    assert [row["epoch"] for row in parts["history"]] == [1, 2, 3]
    assert parts["files"]["model"].startswith(str(tmp_path / "parts"))
    for one, other in zip(whole["history"], parts["history"]):
        assert one["loss"] == pytest.approx(other["loss"], abs=5e-3)


def test_training_stops_when_the_score_stops_improving(tiny_model, scenes, tmp_path, monkeypatch):
    images, masks = scenes(6)
    monkeypatch.setattr("segcraft.training.score", lambda *args, **options: {"miou": 0.5, "pixel_accuracy": 0.5, "classes": []})
    trained = segcraft.train(
        images, masks, classes=CLASSES, model=start_from(tiny_model(), tmp_path), output=tmp_path / "run", epochs=9,
        config={**FAST, "train": {**FAST["train"], "patience": 2}},
    )  # fmt: skip
    assert trained["epochs"] == 3 and trained["best"]["epoch"] == 1


def test_bad_labels_stop_before_any_model_is_loaded(scenes, tmp_path, monkeypatch):
    images, masks = scenes(3)
    monkeypatch.setattr("segcraft.api._load", lambda *args: pytest.fail("a model was loaded"))
    with pytest.raises(DataError, match="there are only 2 classes"):
        segcraft.train(images, masks, classes=["background", "square"], output=tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_new_layers_learn_faster_than_trained_ones(tiny_model, tmp_path):
    from segcraft.training import _optimizer

    tiny_model().save(tmp_path / "model.pt")
    model = load_model(tmp_path / "model.pt", classes=["a", "b"])
    groups = _optimizer(model, set(model.untrained), 0.001).param_groups
    assert {round(group["lr"], 4) for group in groups} == {0.001, 0.01}
    assert all(group["weight_decay"] == 0 for group in groups if group["params"][0].ndim == 1)


@pytest.mark.parametrize("family, suited", [("pixels", 0.001), ("regions", 0.0001)])
def test_the_learning_rate_suits_the_network_unless_it_is_given(tiny_model, scenes, tmp_path, family, suited):
    images, masks = scenes(4)
    common = {"classes": CLASSES, "model": start_from(tiny_model(family), tmp_path), "epochs": 1, "device": "cpu"}
    for given, used in ((None, suited), (0.002, 0.002)):
        trained = segcraft.train(images, masks, learning_rate=given, output=tmp_path / str(given), **common)
        assert load_model(trained["files"]["model"]).info.training["learning_rate"] == used


def test_samples_have_one_size_and_keep_labels_aligned(tiny_model, scenes):
    from segcraft.config import load_config
    from segcraft.data import read_dataset
    from segcraft.training import _batches

    data = read_dataset(*scenes(5, sizes=((72, 96), (50, 50), (130, 40))), classes=CLASSES)
    config = load_config({"train": {"batch_size": 4}})
    batches = list(_batches(data, tiny_model().info, config, epoch=1))
    assert [tuple(images.shape) for images, _ in batches] == [(4, 64, 64, 3)] * 2
    again = list(_batches(data, tiny_model().info, config, epoch=1))
    assert all(torch.equal(one[0], two[0]) and torch.equal(one[1], two[1]) for one, two in zip(batches, again))
    red = torch.cat([images[target == 1] for images, target in batches]).float().mean(0)
    green = torch.cat([images[target == 2] for images, target in batches]).float().mean(0)
    assert red[0] > red[1] + 80 and green[1] > green[0] + 80
