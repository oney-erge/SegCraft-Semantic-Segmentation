import ast
import inspect
import json
import re
import shlex
from pathlib import Path

import pytest
import yaml
from conftest import CLASSES, draw_scene
from PIL import Image

import segcraft
from segcraft import __version__
from segcraft.cli.main import COMMANDS, build_parser, main
from segcraft.config import Config

ROOT = Path(__file__).resolve().parent.parent


def test_predict_works_with_only_a_file_and_a_model(tiny_model, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    tiny_model().save(tmp_path / "model.pt")
    Image.fromarray(draw_scene(1)[0]).save(tmp_path / "photo.png")
    assert main(["predict", "photo.png", "--model", "model.pt", "--device", "cpu"]) == 0
    assert "1 images in" in capsys.readouterr().out
    assert (tmp_path / "outputs" / "photo" / "masks" / "photo.png").is_file()


def test_train_then_evaluate_from_the_command_line(tiny_model, scenes, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    images, masks = scenes(6)
    tiny_model().save(tmp_path / "start.pt")
    shared = ["--images", str(images), "--masks", str(masks), "--device", "cpu"]
    assert main(["train", *shared, "--classes", ",".join(CLASSES), "--model", "start.pt", "--epochs", "1"]) == 0
    printed = capsys.readouterr()
    assert "Best score" in printed.out and "Epoch 1/1" in printed.err
    assert main(["evaluate", *shared, "--model", "outputs/train/model.pt", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["images"] == 6


def test_compare_and_export_from_the_command_line(tiny_model, scenes, tmp_path, monkeypatch, capsys):
    pytest.importorskip("onnxruntime")
    monkeypatch.chdir(tmp_path)
    images, masks = scenes(3)
    for name in ("one.pt", "two.pt"):
        tiny_model().save(tmp_path / name)
    assert main(["compare", "one.pt", "two.pt", "--images", str(images), "--masks", str(masks), "--device", "cpu"]) == 0
    printed = capsys.readouterr().out
    assert "one.pt" in printed and "two.pt" in printed and "sheet:" in printed
    assert main(["export", "one.pt"]) == 0
    assert "Checked against the original: 100" in capsys.readouterr().out and (tmp_path / "one.onnx").is_file()


def test_failures_have_an_exit_code_a_reason_and_a_next_step(capsys):
    assert main(["predict", "nope.jpg"]) == 2
    printed = capsys.readouterr()
    assert printed.out == "" and "Not found: nope.jpg" in printed.err and "Give an image" in printed.err


def test_failures_are_json_for_programs(capsys):
    assert main(["predict", "nope.jpg", "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == {
        "status": "failed",
        "code": "invalid_input",
        "message": "Not found: nope.jpg",
        "hint": "Give an image, a folder of images, a video, or a link.",
    }


@pytest.mark.parametrize("command", ["train", "evaluate", "check"])
def test_missing_folders_are_named(command, capsys, monkeypatch):
    monkeypatch.setattr("segcraft.api._load", lambda *args: type("M", (), {"require_trained": lambda self: None, "info": type("I", (), {"classes": []})})())
    assert main([command]) == 2
    assert "--images and --masks" in capsys.readouterr().err


def test_check_reports_without_a_model(scenes, capsys):
    images, masks = scenes(3)
    assert main(["check", "--images", str(images), "--masks", str(masks), "--classes", ",".join(CLASSES)]) == 0
    printed = capsys.readouterr().out
    assert "3 image and mask pairs" in printed and "square" in printed and "Ready to train" in printed


def test_class_names_can_come_from_a_file(scenes, tmp_path, capsys):
    images, masks = scenes(3)
    (tmp_path / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    assert main(["check", "--images", str(images), "--masks", str(masks), "--classes", str(tmp_path / "classes.txt"), "--json"]) == 0
    assert [row["name"] for row in json.loads(capsys.readouterr().out)["classes"]] == CLASSES


def test_settings_are_shown_and_changed(capsys):
    assert main(["config"]) == 0
    assert yaml.safe_load(capsys.readouterr().out) == Config().to_dict()
    assert main(["config", "--set", "train.epochs=5", "--set", "model.image_size=[64, 96]", "--json"]) == 0
    changed = json.loads(capsys.readouterr().out)
    assert changed["train"]["epochs"] == 5 and changed["model"]["image_size"] == [64, 96]
    assert main(["config", "--set", "train.epoch=5"]) == 2


def test_listing_models_and_checking_the_computer(capsys):
    assert main(["models"]) == 0
    assert "everyday (default)" in capsys.readouterr().out
    assert main(["doctor", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["packages"]["torch"] and not report["problems"]


def test_a_broken_package_is_reported(monkeypatch):
    from segcraft import runtime

    def broken(name):
        raise ImportError(f"DLL load failed while importing {name}")

    monkeypatch.setattr(runtime.importlib, "import_module", broken)
    text = runtime.describe(runtime.collect())
    assert "Problem: cv2 does not load" in text and "GPU" in text


def test_version(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0 and __version__ in capsys.readouterr().out


def documented_commands():
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        for block in re.findall(r"```(?:bash|sh|shell|text)?\n(.*?)```", path.read_text(encoding="utf-8"), re.DOTALL):
            for line in block.replace("\\\n", " ").splitlines():
                if line.startswith("segcraft "):
                    yield pytest.param(line.split(" #")[0], id=f"{path.name}: {line[:60]}")


@pytest.mark.parametrize("line", list(documented_commands()))
def test_every_command_in_the_docs_is_valid(line):
    arguments = shlex.split(line)[1:]
    if arguments[0] == "web":
        from segcraft.webapp import build_parser as web_parser

        web_parser().parse_args(arguments[1:])
    else:
        build_parser().parse_args(arguments)


def python_examples():
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        for number, block in enumerate(re.findall(r"```python\n(.*?)```", path.read_text(encoding="utf-8"), re.DOTALL), 1):
            yield pytest.param(block, id=f"{path.name} {number}")
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        cells = ["".join(cell["source"]) for cell in json.loads(path.read_text(encoding="utf-8"))["cells"] if cell["cell_type"] == "code"]
        yield pytest.param("\n".join(cell for cell in cells if not cell.startswith("%")), id=path.name)


@pytest.mark.parametrize("source", list(python_examples()))
def test_every_python_example_calls_functions_that_exist(source):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and ast.unparse(node.func.value) == "segcraft":
            function = getattr(segcraft, node.func.attr)
            inspect.signature(function).bind(*node.args, **{word.arg: word.value for word in node.keywords})


def test_the_readme_has_no_links_that_only_work_on_github():
    """PyPI shows the same text, and there a link to docs/GUIDE.md leads nowhere."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert not re.findall(r'\]\((?!https:|#)[^)]*\)|(?:href|src)="(?!https:|#)[^"]*"', readme)


def test_every_command_is_documented():
    guide = (ROOT / "docs" / "GUIDE.md").read_text(encoding="utf-8")
    assert not [name for name in [*COMMANDS, "web"] if f"segcraft {name}" not in guide]


def test_every_setting_is_documented():
    from segcraft.config import describe_settings

    guide = (ROOT / "docs" / "GUIDE.md").read_text(encoding="utf-8")
    assert not [name for name, _, _ in describe_settings() if f"`{name}`" not in guide]
