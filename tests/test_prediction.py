import json
import subprocess

import numpy as np
import pytest
from conftest import CLASSES, draw_scene
from PIL import Image

import segcraft
from segcraft import video
from segcraft.data import read_mask
from segcraft.errors import Canceled, InputError
from segcraft.render import palette

CPU = {"runtime": {"device": "cpu"}}


@pytest.fixture
def model(tiny_model, tmp_path):
    return tiny_model().save(tmp_path / "model.pt")


def test_images_with_the_same_name_do_not_overwrite_each_other(model, tmp_path):
    for folder in ("day", "night"):
        (tmp_path / "in" / folder).mkdir(parents=True)
        Image.fromarray(draw_scene(len(folder))[0]).save(tmp_path / "in" / folder / "1.png")
    summary = segcraft.predict(tmp_path / "in", model=model, output=tmp_path / "out", config=CPU)
    assert summary["images"] == 2
    for folder in ("day", "night"):
        assert (tmp_path / "out" / "masks" / folder / "1.png").is_file()
        assert (tmp_path / "out" / "overlays" / folder / "1.jpg").is_file()


def test_images_that_differ_only_in_their_ending_get_their_own_results(model, tmp_path):
    (tmp_path / "in").mkdir()
    for name in ("photo.png", "photo.jpg", "other.png"):
        Image.fromarray(draw_scene(len(name))[0]).save(tmp_path / "in" / name)
    segcraft.predict(tmp_path / "in", model=model, output=tmp_path / "out", config=CPU)
    masks = sorted(path.name for path in (tmp_path / "out" / "masks").iterdir())
    assert masks == ["other.png", "photo.jpg.png", "photo.png.png"]


def test_saved_masks_hold_the_predicted_ids(model, tmp_path):
    image, _ = draw_scene(5)
    Image.fromarray(image).save(tmp_path / "photo.png")
    segcraft.predict(tmp_path / "photo.png", model=model, output=tmp_path / "out", config=CPU)
    assert np.array_equal(read_mask(tmp_path / "out" / "masks" / "photo.png"), segcraft.load_model(model).predict(image))


def test_the_summary_does_not_depend_on_what_is_drawn(model, tmp_path):
    """Version 0.1 counted only the classes that fit in the panel."""
    Image.fromarray(draw_scene(5)[0]).save(tmp_path / "photo.png")
    results = [
        segcraft.predict(tmp_path / "photo.png", model=model, output=tmp_path / name, config={**CPU, "display": display})
        for name, display in {"one": {"max_classes": 1}, "none": {"panel": False}}.items()
    ]
    assert results[0]["classes"] == results[1]["classes"]
    assert sum(row["percent"] for row in results[0]["classes"]) == pytest.approx(100, abs=0.01)
    saved = json.loads((tmp_path / "one" / "summary.json").read_text(encoding="utf-8"))
    assert saved == results[0]


def streams(path):
    listing = subprocess.run([video.ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    return [line.split(": ", 1)[1] for line in listing.splitlines() if "Stream #" in line]


@pytest.mark.parametrize("sound", [True, False])
def test_videos_play_in_a_browser_and_keep_their_sound(model, clip, tmp_path, sound):
    summary = segcraft.predict(clip(sound=sound), model=model, output=tmp_path / "out", config=CPU)
    assert summary["frames"] == 10
    for name, width in (("overlay", 96), ("comparison", 192)):
        described = " ".join(streams(summary["files"][name]))
        assert "h264" in described and "yuv420p" in described and f"{width}x72" in described
        assert ("aac" in described) is sound
        info = video.read_info(summary["files"][name])
        assert (info.width, info.height, info.audio) == (width, 72, sound)
        assert len(list(video.read_frames(summary["files"][name]))) == 10


def test_a_part_of_a_video_can_be_used(model, clip, tmp_path):
    summary = segcraft.predict(clip(seconds=2), model=model, output=tmp_path / "out", every=2, max_seconds=1, config=CPU)
    assert summary["frames"] == 5 and summary["video"]["output_fps"] == 5
    assert video.read_info(summary["files"]["overlay"]).fps == pytest.approx(5)


def test_masks_of_video_frames_are_optional(model, clip, tmp_path):
    source = clip(seconds=0.3, sound=False)
    assert "masks" not in segcraft.predict(source, model=model, output=tmp_path / "a", config=CPU)["files"]
    segcraft.predict(source, model=model, output=tmp_path / "b", save_masks=True, config=CPU)
    assert [path.name for path in sorted((tmp_path / "b" / "masks").iterdir())] == ["000000.png", "000001.png", "000002.png"]


def test_odd_sizes_can_be_written(tmp_path):
    path = tmp_path / "odd.mp4"
    with video.VideoWriter({path: (0, 95)}, 71, 10) as writer:
        for _ in range(3):
            writer.write(np.zeros((71, 95, 3), np.uint8))
    info = video.read_info(path)
    assert (info.width, info.height) == (94, 70)


def test_stopping_leaves_no_half_written_video(model, clip, tmp_path):
    with pytest.raises(Canceled):
        segcraft.predict(clip(), model=model, output=tmp_path / "out", config=CPU, should_stop=lambda: True)
    assert not list((tmp_path / "out").glob("*.mp4"))


def test_a_problem_while_writing_is_reported_with_its_reason(tmp_path):
    (tmp_path / "folder.mp4").mkdir()
    with pytest.raises(InputError, match="could not be written"):
        with video.VideoWriter({tmp_path / "folder.mp4": (0, 64)}, 64, 10) as writer:
            for _ in range(200):
                writer.write(np.zeros((64, 64, 3), np.uint8))


def test_unreadable_inputs_are_explained(model, tmp_path):
    (tmp_path / "broken.mp4").write_bytes(b"not a video")
    with pytest.raises(InputError, match="broken.mp4"):
        segcraft.predict(tmp_path / "broken.mp4", model=model, output=tmp_path / "out")
    with pytest.raises(InputError, match="Not found"):
        segcraft.predict(tmp_path / "nope.jpg", model=model)


@pytest.mark.parametrize("url", ["--version", "file:///etc/passwd", "https://", "ftp://example.com/a.mp4", "javascript:alert(1)"])
def test_only_web_addresses_are_downloaded(url, tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **options: pytest.fail("the downloader was started"))
    with pytest.raises(InputError, match="https://"):
        video.download(url, tmp_path)


class Downloader:
    """Stands in for the yt-dlp process."""

    def __init__(self, output="", errors="", code=0, wait=0.0):
        self.output, self.errors, self.returncode, self.wait, self.killed = output, errors, code, wait, False

    def __call__(self, command, **options):
        self.command = command
        return self

    def communicate(self):
        import time

        end = time.monotonic() + self.wait
        while time.monotonic() < end and not self.killed:
            time.sleep(0.02)
        return self.output, self.errors

    def kill(self):
        self.killed = True


def test_the_address_is_never_read_as_an_option(tmp_path, monkeypatch):
    process = Downloader(output=f"{tmp_path / 'x.mp4'}\n")
    monkeypatch.setattr(subprocess, "Popen", process)
    assert video.download(" https://example.com/-x ", tmp_path) == tmp_path / "x.mp4"
    assert process.command[-2:] == ["--", "https://example.com/-x"]


def test_a_failed_download_gives_the_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", Downloader(errors="WARNING: x\nERROR: Video unavailable\n", code=1))
    with pytest.raises(InputError, match="could not be downloaded: Video unavailable"):
        video.download("https://example.com/v", tmp_path)


def test_a_download_can_be_stopped(tmp_path, monkeypatch):
    process = Downloader(wait=30)
    monkeypatch.setattr(subprocess, "Popen", process)
    with pytest.raises(Canceled):
        video.download("https://example.com/v", tmp_path, should_stop=lambda: True)
    assert process.killed


def test_every_class_has_its_own_steady_color():
    names = [f"class_{index}" for index in range(150)]
    colors = palette(names)
    assert len({tuple(color) for color in colors.tolist()}) == 150
    assert np.array_equal(colors, palette(names))
    assert palette(CLASSES)[0].tolist() == [0, 0, 0]
