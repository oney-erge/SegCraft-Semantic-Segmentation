import pytest

from segcraft.config import Config, describe_settings, load_config, parse_assignment
from segcraft.errors import ConfigError


def test_a_file_changes_only_what_it_mentions(tmp_path):
    path = tmp_path / "project.yaml"
    path.write_text("train:\n  epochs: 5\nmodel:\n  image_size: [256, 320]\n", encoding="utf-8")
    config = load_config(path)
    assert config.train.epochs == 5
    assert config.model.image_size == (256, 320)
    assert config.train.batch_size == Config().train.batch_size


def test_saved_settings_can_be_loaded_again(tmp_path):
    import yaml

    config = load_config({"data": {"classes": ["a", "b"]}, "model": {"image_size": [64, 64]}, "predict": {"max_seconds": 2}})
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config.to_dict()), encoding="utf-8")
    assert load_config(path) == config


def test_files_next_to_the_command_are_never_picked_up(tmp_path, monkeypatch):
    """Version 0.1 replaced its defaults with any configs/base.yaml it found in the current folder."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "base.yaml").write_text("experiment: someone else's project\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert load_config() == Config()


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"train": {"epoch": 5}}, "Did you mean 'train.epochs'"),
        ({"trian": {}}, "Did you mean 'train'"),
        ({"train": {"epochs": 0}}, "train.epochs must be at least 1"),
        ({"train": {"epochs": True}}, "train.epochs must be a whole number"),
        ({"train": {"epochs": "5"}}, "train.epochs must be a whole number"),
        ({"train": {"learning_rate": 0}}, "train.learning_rate must be more than 0"),
        ({"train": {"learning_rate": "fast"}}, "train.learning_rate must be a number, not 'fast'"),
        ({"train": {"learning_rate": float("nan")}}, "train.learning_rate must be"),
        ({"train": {"loss": "bce"}},"train.loss must be one of: cross_entropy_dice, cross_entropy"),
        ({"model": {"image_size": [64]}}, "model.image_size must be a list of 2 numbers"),
        ({"model": {"image_size": [64, -1]}}, "model.image_size must be at least 1"),
        ({"data": {"classes": "cat"}}, "data.classes must be a list"),
        ({"predict": {"overlay_alpha": 1.5}}, "predict.overlay_alpha must be at most 1"),
        ({"train": 5}, "'train' must be a section"),
    ],
)
def test_mistakes_name_the_setting_and_the_fix(values, message):
    with pytest.raises(ConfigError) as error:
        load_config(values)
    assert message in str(error.value)


def test_flags_win_and_missing_flags_change_nothing():
    config = load_config({"train": {"epochs": 5}}).with_values({"train.epochs": 7, "train.batch_size": None})
    assert (config.train.epochs, config.train.batch_size) == (7, Config().train.batch_size)


def test_assignments_are_read_like_yaml():
    assert parse_assignment("model.image_size=[64, 96]") == ("model.image_size", [64, 96])
    with pytest.raises(ConfigError, match="section.name=value"):
        parse_assignment("epochs 5")
    with pytest.raises(ConfigError, match="Cannot read the value"):
        parse_assignment("model.image_size=[64")


def test_small_numbers_can_be_written_the_usual_way(tmp_path):
    """YAML reads 1e-4 as text, but nobody means text here."""
    (tmp_path / "project.yaml").write_text("train:\n  learning_rate: 1e-4\n", encoding="utf-8")
    assert load_config(tmp_path / "project.yaml").train.learning_rate == 0.0001


def test_a_broken_or_missing_file_says_so(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")
    (tmp_path / "bad.yaml").write_text("train: [", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(tmp_path / "bad.yaml")


def test_every_setting_can_be_described():
    names = [name for name, _, _ in describe_settings()]
    assert "train.epochs" in names and len(names) == len(set(names))
