import numpy as np
import pytest
import torch
from conftest import draw_scene

from segcraft.engine import in_background, segment
from segcraft.errors import Canceled, DeviceError


@pytest.mark.parametrize("family", ["pixels", "regions"])
def test_batches_do_not_change_the_result(tiny_model, family):
    model = tiny_model(family)
    images = [draw_scene(index)[0] for index in range(5)]
    one = np.concatenate([batch.masks.numpy() for batch in segment(model, images, batch_size=1)])
    four = np.concatenate([batch.masks.numpy() for batch in segment(model, images, batch_size=4)])
    assert (one == four).mean() > 0.999


def test_images_of_different_sizes_come_back_in_order(tiny_model):
    sizes = [(40, 60), (40, 60), (90, 50), (40, 60)]
    images = [np.zeros((*size, 3), np.uint8) for size in sizes]
    batches = list(segment(tiny_model(), images, batch_size=8))
    assert [tuple(batch.masks.shape) for batch in batches] == [(2, 40, 60), (1, 90, 50), (1, 40, 60)]


def test_statistics_match_the_masks(tiny_model):
    batch = next(segment(tiny_model(), [draw_scene(3)[0]]))
    counted = np.bincount(batch.masks[0].numpy().ravel(), minlength=3)
    assert batch.pixels[0].tolist() == counted.tolist()
    assert ((batch.confidence[0] > 0) <= (counted > 0)).all() and batch.confidence.max() <= 1


class Greedy(torch.nn.Module):
    """Needs too much memory for more than two images."""

    def __init__(self, most):
        super().__init__()
        self.most, self.sizes, self.weight = most, [], torch.nn.Parameter(torch.zeros(1))

    def forward(self, images):
        self.sizes.append(len(images))
        if len(images) > self.most:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return torch.zeros(len(images), 3, 8, 8)


def test_a_full_gpu_gets_smaller_batches(tiny_model):
    model = tiny_model()
    model.network = Greedy(most=2)
    images = [np.zeros((16, 16, 3), np.uint8)] * 8
    assert sum(len(batch.masks) for batch in segment(model, images, batch_size=8)) == 8
    assert model.network.sizes == [8, 4, 2, 2, 2, 2]


def test_one_image_that_does_not_fit_is_explained(tiny_model):
    model = tiny_model()
    model.network = Greedy(most=0)
    with pytest.raises(DeviceError, match="out of memory on a single image"):
        list(segment(model, [np.zeros((16, 16, 3), np.uint8)], batch_size=4))


def test_stopping_ends_the_run(tiny_model):
    with pytest.raises(Canceled):
        list(segment(tiny_model(), [draw_scene(1)[0]], should_stop=lambda: True))


def test_background_work_keeps_order_passes_errors_and_ends_early():
    assert list(in_background(range(100), ahead=3)) == list(range(100))

    def broken():
        yield 1
        raise RuntimeError("disk gone")

    with pytest.raises(RuntimeError, match="disk gone"):
        list(in_background(broken()))

    seen = []

    def endless():
        while True:
            seen.append(1)
            yield 1

    items = in_background(endless(), ahead=2)
    next(items)
    items.close()  # returns only once the thread has ended
    count = len(seen)
    assert len(seen) == count <= 5


def test_a_missing_gpu_is_explained(monkeypatch):
    from segcraft.device import choose_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert choose_device("auto").type == "cpu"
    with pytest.raises(DeviceError, match="No GPU can be used"):
        choose_device("cuda")
    with pytest.raises(DeviceError, match="Unknown device"):
        choose_device("banana")
