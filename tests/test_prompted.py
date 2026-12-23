"""The model that looks for class names, with stand-ins for the two downloaded networks."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import draw_scene
from torch import nn

from segcraft.errors import ModelError
from segcraft.models import Model, ModelInfo, prompted


class Detector(nn.Module):
    """Reports fixed boxes (center and size, 0 to 1) with a score for each word."""

    def __init__(self, boxes, scores):
        super().__init__()
        self.boxes, self.scores = torch.tensor(boxes), torch.tensor(scores)

    def forward(self, pixel_values, **text):
        count = len(pixel_values)
        return SimpleNamespace(logits=self.scores.logit().expand(count, -1, -1), pred_boxes=self.boxes.expand(count, -1, -1))


class Segmenter(nn.Module):
    """Fills every box completely."""

    def forward(self, pixel_values, input_boxes, multimask_output):
        steps = (torch.arange(256) + 0.5) * 4
        left, top, right, bottom = input_boxes[0].T[..., None]
        inside = ((steps > top) & (steps < bottom))[:, :, None] & ((steps > left) & (steps < right))[:, None]
        return SimpleNamespace(pred_masks=(inside * 20.0 - 10)[None, :, None])


def build(boxes, scores):
    # words: start, "red", "square", dot, "disk", dot, end
    network = prompted.PromptedNetwork(Detector(boxes, scores), Segmenter(), words=range(7), spans=[(1, 3), (4, 5)])
    network.anchor = nn.Parameter(torch.zeros(1))
    info = ModelInfo("any-class", {"library": "prompted"}, ["background", "red square", "disk"], (1024, 1024), pad_to_size=True)
    return Model(info, network)


LOW = 0.01


def test_every_box_becomes_a_region_of_its_class():
    left, right = [0.25, 0.5, 0.3, 0.5], [0.75, 0.5, 0.3, 0.5]
    model = build([left, right], [[LOW, 0.2, 0.8, LOW, LOW, LOW, LOW], [LOW, LOW, LOW, LOW, 0.6, LOW, LOW]])
    mask = model.predict(np.zeros((512, 512, 3), dtype=np.uint8))
    assert mask[256, 128] == 1 and mask[256, 384] == 2 and mask[10, 10] == 0 and mask[256, 256] == 0
    assert (mask == 1).mean() == pytest.approx(0.15, abs=0.01)


def test_the_surest_box_wins_where_boxes_overlap():
    both = [[0.5, 0.5, 0.8, 0.8], [0.5, 0.5, 0.4, 0.4]]
    model = build(both, [[LOW, 0.5, LOW, LOW, LOW, LOW, LOW], [LOW, LOW, LOW, LOW, 0.9, LOW, LOW]])
    mask = model.predict(np.zeros((512, 512, 3), dtype=np.uint8))
    assert mask[256, 256] == 2 and mask[256, 70] == 1


def test_a_box_around_the_whole_picture_gives_way_to_one_that_shows_where():
    whole, part = [0.5, 0.25, 1.0, 0.5], [0.5, 0.25, 0.2, 0.2]  # the picture is wide, so its lower half is padding
    picture = draw_scene(1, size=(256, 512))[0]
    model = build([whole, part], [[LOW, 0.8, LOW, LOW, LOW, LOW, LOW], [LOW, 0.4, LOW, LOW, LOW, LOW, LOW]])
    assert 0.05 < (model.predict(picture) == 1).mean() < 0.15
    alone = build([whole], [[LOW, 0.8, LOW, LOW, LOW, LOW, LOW]])
    assert (alone.predict(picture) == 1).mean() > 0.95, "it is kept when nothing better is known"


def test_nothing_found_is_background():
    model = build([[0.5, 0.5, 0.5, 0.5]], [[0.29] * 7])
    assert not model.predict(draw_scene(1)[0]).any()


@pytest.mark.parametrize("classes", [[], ["background"], ["crack", "pothole"]])
def test_it_asks_for_names_with_the_background_first(classes):
    with pytest.raises(ModelError, match="looks for the classes you name"):
        prompted.load("any", classes)


def test_it_cannot_be_trained():
    with pytest.raises(ModelError, match="used as it is") as error:
        build([[0.5] * 4], [[LOW] * 7]).network.loss(torch.zeros(1), torch.zeros(1), "cross_entropy")
    assert "draft masks" in error.value.hint
