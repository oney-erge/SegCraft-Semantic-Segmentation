import numpy as np
import pytest

from segcraft.scoring import scores_from


def test_classes_that_never_appear_do_not_lower_the_score():
    """Version 0.1 gave a perfect prediction with 2 of 21 classes present a score of 0.095."""
    confusion = np.zeros((21, 21), dtype=np.int64)
    confusion[0, 0], confusion[5, 5] = 900, 100
    scores = scores_from(confusion, [f"class_{index}" for index in range(21)])
    assert scores["miou"] == 1.0 and [row["name"] for row in scores["classes"]] == ["class_0", "class_5"]


def test_a_wrongly_predicted_class_counts_as_zero():
    confusion = np.array([[8, 0, 2], [0, 10, 0], [0, 0, 0]])
    scores = scores_from(confusion, ["a", "b", "c"])
    assert scores["miou"] == pytest.approx((0.8 + 1 + 0) / 3, abs=1e-4)
    assert scores["pixel_accuracy"] == 0.9
    assert scores["classes"][2] == {"name": "c", "iou": 0.0, "precision": 0.0, "recall": None, "labeled_pixels": 0}


def test_nothing_labeled_has_no_score():
    assert scores_from(np.zeros((2, 2), dtype=np.int64), ["a", "b"])["miou"] is None
