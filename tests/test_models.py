import numpy as np
import pytest
import torch
from conftest import CLASSES, draw_scene

from segcraft.errors import ModelError
from segcraft.models import Model, label_name, list_models, load_model, networks
from segcraft.models.catalog import catalog, default_model
from segcraft.models.model import read_training_state


def test_every_offered_model_says_who_may_use_it():
    for entry in list_models():
        assert entry["license"] and entry["trained_on"] and isinstance(entry["commercial"], bool), entry["name"]
        assert ("research" in entry["name"]) is (not entry["commercial"]), entry["name"]
    assert catalog()[default_model()]["commercial"], "the default must not surprise a business"


@pytest.mark.parametrize("family", ["pixels", "regions"])
def test_a_saved_model_gives_the_same_masks_without_a_network(tiny_model, tmp_path, family):
    model = tiny_model(family)
    image, _ = draw_scene(1)
    model.save(tmp_path / "model.pt")
    reopened = load_model(tmp_path / "model.pt")
    assert reopened.info == model.info
    assert np.array_equal(reopened.predict(image), model.predict(image))


def test_an_untrained_model_refuses_to_predict(tiny_model):
    with pytest.raises(ModelError, match="has not been trained"):
        tiny_model(trained=False).predict(draw_scene(1)[0])


@pytest.mark.parametrize("family", ["pixels", "regions"])
def test_new_classes_replace_only_the_last_layer(tiny_model, tmp_path, family):
    model = tiny_model(family)
    model.save(tmp_path / "model.pt")
    changed = load_model(tmp_path / "model.pt", classes=["background", "crack"])
    assert changed.info.classes == ["background", "crack"]
    assert changed.untrained and len(changed.untrained) <= 3
    for name, value in changed.network.state_dict().items():
        assert name in changed.untrained or torch.equal(value, model.network.state_dict()[name]), name


def test_the_same_classes_keep_everything(tiny_model, tmp_path):
    tiny_model().save(tmp_path / "model.pt")
    assert not load_model(tmp_path / "model.pt", classes=[name.upper() for name in CLASSES]).untrained


def test_only_real_model_files_are_opened(tmp_path):
    (tmp_path / "text.pt").write_text("hello", encoding="utf-8")
    torch.save({"model_state_dict": {}}, tmp_path / "old.pt")
    with pytest.raises(ModelError, match="not a SegCraft model file"):
        load_model(tmp_path / "text.pt")
    with pytest.raises(ModelError, match="Files from SegCraft 0.1 cannot be opened"):
        load_model(tmp_path / "old.pt")
    with pytest.raises(ModelError, match="not found"):
        load_model(tmp_path / "nope.pt")


def test_a_model_file_cannot_run_code(tmp_path):
    class Surprise:
        def __reduce__(self):
            return (open, (str(tmp_path / "ran"), "w"))

    torch.save({"segcraft_model": 1, "info": Surprise()}, tmp_path / "bad.pt")
    with pytest.raises(ModelError):
        load_model(tmp_path / "bad.pt")
    assert not (tmp_path / "ran").exists()


def test_a_finished_model_is_not_a_checkpoint(tiny_model, tmp_path):
    tiny_model().save(tmp_path / "model.pt")
    with pytest.raises(ModelError, match="last.pt"):
        read_training_state(tmp_path / "model.pt")


def test_a_failed_save_keeps_the_previous_file(tiny_model, tmp_path, monkeypatch):
    model = tiny_model()
    model.save(tmp_path / "model.pt")
    before = (tmp_path / "model.pt").read_bytes()

    def full_disk(payload, path):
        path.write_bytes(b"half")
        raise OSError("disk full")

    monkeypatch.setattr("segcraft.models.model.torch.save", full_disk)
    with pytest.raises(OSError, match="disk full"):
        model.save(tmp_path / "model.pt")
    assert (tmp_path / "model.pt").read_bytes() == before
    assert [path.name for path in tmp_path.iterdir()] == ["model.pt"]


def test_a_misspelled_name_gets_a_suggestion():
    with pytest.raises(ModelError, match="Did you mean 'everyday'"):
        load_model("evryday")


def test_an_architecture_without_classes_cannot_predict():
    with pytest.raises(ModelError, match="has not been trained|no classes yet"):
        load_model("unet", pretrained=False).require_trained()


@pytest.mark.parametrize("name", ["lraspp_mobilenet_v3_large", "unet"])
def test_architectures_get_one_output_per_class(name):
    model = load_model(name, pretrained=False, classes=CLASSES)
    model.network.eval()
    assert model.network(torch.zeros(1, 3, 64, 64)).shape[1] == 3
    assert set(model.untrained) == set(model.network.state_dict())


def test_images_keep_their_shape(tiny_model):
    free, fixed = tiny_model("pixels", size=(512, 512)).info, tiny_model("regions").info
    assert free.working_size(720, 1280) == (384, 672)
    assert free.working_size(1280, 720) == (672, 384)
    assert fixed.working_size(720, 1280) == (32, 64)
    assert fixed.working_size(10, 1000) == (16, 64)


def test_networks_with_a_fixed_size_are_recognized(tiny_model):
    assert networks.takes_any_size(tiny_model("pixels").network, 32)
    assert not networks.takes_any_size(tiny_model("regions").network, 16)


def test_a_fixed_size_cannot_be_changed(tiny_model, tmp_path):
    tiny_model("regions").save(tmp_path / "model.pt")
    with pytest.raises(ModelError, match="only works at 64x64"):
        load_model(tmp_path / "model.pt", image_size=(128, 128))


@pytest.mark.parametrize(
    ("label", "name"),
    [("traffic light", "traffic_light"), ("__background__", "background"), ("building, edifice", "building"), ("wall-other-merged", "wall")],
)
def test_labels_are_spelled_one_way(label, name):
    assert label_name(label) == name


def test_the_loss_ignores_unlabeled_pixels(tiny_model):
    images = torch.rand(2, 3, 64, 64)
    target = torch.zeros(2, 64, 64, dtype=torch.long)
    target[0, :8] = 1
    target[1] = 255
    for family in ("pixels", "regions"):
        loss = tiny_model(family).network.loss(images, target, "cross_entropy_dice")
        loss.backward()
        assert torch.isfinite(loss) and loss.ndim == 0


def test_model_files_are_plain_data(tiny_model, tmp_path):
    path = tiny_model().save(tmp_path / "sub" / "model.pt")
    payload = torch.load(path, weights_only=True)
    assert payload["info"]["classes"] == CLASSES and isinstance(Model, type)
