import json

import numpy as np
import pytest
from conftest import CLASSES, draw_scene

import segcraft
from segcraft.errors import ModelError

onnxruntime = pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")


@pytest.mark.parametrize("family", ["pixels", "regions"])
def test_the_file_gives_the_same_classes_and_explains_itself(tiny_model, tmp_path, family):
    model = tiny_model(family)
    model.save(tmp_path / "model.pt")
    summary = segcraft.export(tmp_path / "model.pt")
    assert summary["files"]["onnx"] == str(tmp_path / "model.onnx") and summary["same_pixels"] == 1.0
    session = onnxruntime.InferenceSession(summary["files"]["onnx"], providers=["CPUExecutionProvider"])
    image = draw_scene(3, size=(64, 64))[0]
    classes, confidence = session.run(None, {"images": image[None]})
    assert (classes[0] == model.predict(image)).mean() > 0.999
    assert classes.dtype == np.uint8 and confidence.shape == (1, 64, 64) and 0 < confidence.min() <= confidence.max() <= 1
    details = session.get_modelmeta().custom_metadata_map
    assert json.loads(details["class_names"]) == CLASSES and details["license"]


def test_exporting_leaves_the_model_as_it_was(tiny_model, tmp_path):
    from segcraft.onnx_file import export_onnx

    model = tiny_model("regions")
    before = {name: value.clone() for name, value in model.network.state_dict().items()}
    export_onnx(model, tmp_path / "a.onnx")
    after = model.network.state_dict()
    assert before.keys() == after.keys() and all((before[name] == after[name]).all() for name in before)


def test_a_file_that_differs_from_the_model_is_not_kept(tiny_model, tmp_path, monkeypatch):
    model = tiny_model().save(tmp_path / "model.pt")
    monkeypatch.setattr("segcraft.onnx_file.SAME", 1.1)
    with pytest.raises(ModelError, match="was not kept"):
        segcraft.export(model)
    assert [path.name for path in tmp_path.iterdir()] == ["model.pt"]


def test_an_untrained_model_is_not_exported(tiny_model, tmp_path):
    from segcraft.onnx_file import export_onnx

    with pytest.raises(ModelError, match="has not been trained"):
        export_onnx(tiny_model(trained=False), tmp_path / "a.onnx")
