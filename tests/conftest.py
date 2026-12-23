"""Shared test setup. Nothing here downloads a model: the networks are tiny and start with random weights."""

import os

import numpy as np
import pytest
from PIL import Image

CLASSES = ["background", "square", "disk"]
TINY = {
    "pixels": {
        "model_type": "segformer",
        "hidden_sizes": [8, 16, 24, 32],
        "depths": [1, 1, 1, 1],
        "num_attention_heads": [1, 1, 2, 2],
        "decoder_hidden_size": 32,
        "hidden_dropout_prob": 0.0,
        "classifier_dropout_prob": 0.0,
        "drop_path_rate": 0.0,
    },
    "regions": {
        "model_type": "eomt",
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "image_size": 64,
        "patch_size": 16,
        "num_blocks": 1,
        "num_queries": 8,
        "num_upscale_blocks": 2,
        "num_register_tokens": 0,
    },
}


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session):
    """With every extra installed, a skipped test means a dependency went missing, not that all is well."""
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if os.environ.get("SEGCRAFT_FULL_TESTS") == "1" and reporter.stats.get("skipped"):
        reporter.write_line("SEGCRAFT_FULL_TESTS=1: skipped tests count as a failure.", red=True)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """A test that reaches for the internet is a mistake, and should say so instead of passing on one computer only."""
    import socket

    real = socket.socket.connect

    def connect(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6) and address[0] not in {"127.0.0.1", "::1", "localhost"}:
            raise AssertionError(f"a test tried to connect to {address}")
        return real(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)


@pytest.fixture
def tiny_model():
    """Build an untrained model of either family: `tiny_model("pixels")` or `tiny_model("regions")`."""
    import torch

    from segcraft.models import Model, ModelInfo
    from segcraft.models import networks

    def make(family="pixels", classes=CLASSES, trained=True, size=(64, 64)):
        torch.manual_seed(0)
        spec = {"library": "transformers", "config": TINY[family]}
        network = networks.build(spec, list(classes))
        fixed = family == "regions"
        info = ModelInfo("tiny", spec, list(classes), size, multiple=16 if fixed else 32, pad_to_size=fixed)
        return Model(info, network, () if trained else list(network.state_dict()))

    return make


def draw_scene(seed, size=(72, 96)):
    """A noisy gray image with a red square and a green disk, and the matching class ids."""
    chance = np.random.default_rng(seed)
    height, width = size
    image = chance.integers(90, 140, (height, width, 3), dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)
    side = int(0.6 * min(height, width // 2))  # the square stays in the left half and the disk in the right half
    top, left = chance.integers(0, height - side), chance.integers(0, width // 2 - side)
    image[top : top + side, left : left + side] = (220, 40, 40)
    mask[top : top + side, left : left + side] = 1
    radius = side // 2
    y, x = chance.integers(radius, height - radius), chance.integers(width // 2 + radius, width - radius)
    rows, columns = np.ogrid[:height, :width]
    disk = (rows - y) ** 2 + (columns - x) ** 2 < radius**2
    image[disk], mask[disk] = (40, 200, 60), 2
    return image, mask


@pytest.fixture
def scenes(tmp_path):
    """Write `count` labeled images and return the image folder and the mask folder."""

    def write(count=8, folder="data", sizes=((72, 96),)):
        images, masks = tmp_path / folder / "images", tmp_path / folder / "masks"
        images.mkdir(parents=True)
        masks.mkdir(parents=True)
        for index in range(count):
            image, mask = draw_scene(index, sizes[index % len(sizes)])
            Image.fromarray(image).save(images / f"scene_{index:02d}.png")
            Image.fromarray(mask).save(masks / f"scene_{index:02d}.png")
        return images, masks

    return write


@pytest.fixture
def clip(tmp_path):
    """Write a short video, with sound when asked."""
    import subprocess

    from segcraft.video import ffmpeg

    def write(name="clip.mp4", size="96x72", seconds=1.0, fps=10, sound=True):
        path = tmp_path / name
        command = [ffmpeg(), "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc=size={size}:rate={fps}:duration={seconds}"]
        if sound:
            command += ["-f", "lavfi", "-i", f"sine=duration={seconds}", "-c:a", "aac"]
        subprocess.run([*command, "-pix_fmt", "yuv444p" if "x7" not in size[2:] else "yuv420p", str(path)], check=True)
        return path

    return write
