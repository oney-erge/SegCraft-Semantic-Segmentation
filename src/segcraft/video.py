"""Read and write video, and download one from a link."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit

import numpy as np

from segcraft.errors import Canceled, InputError


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int  # 0 when the file does not say
    audio: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_url(text: str) -> bool:
    return "://" in text


def check_url(url: str) -> str:
    """Return a clean http(s) address, or raise an InputError that says what is wrong."""
    url = url.strip()
    try:
        parts = urlsplit(url)
        valid = parts.scheme.lower() in {"http", "https"} and bool(parts.hostname)
    except ValueError:
        valid = False
    if not valid:
        raise InputError("Enter a full video address that starts with https:// or http://.")
    return url


def ffmpeg() -> str:
    """Path of the ffmpeg program that comes with the imageio-ffmpeg package."""
    from imageio_ffmpeg import get_ffmpeg_exe

    return get_ffmpeg_exe()


def read_info(path: str | Path) -> VideoInfo:
    import cv2

    capture = _open(path)
    try:
        frame_ok, frame = capture.read()  # the first frame has the size after rotation, which the header may not
        if not frame_ok:
            raise InputError(f"No frames could be read from {path}.")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        capture.release()
    listing = subprocess.run([ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True, errors="replace")
    return VideoInfo(frame.shape[1], frame.shape[0], fps if 0 < fps <= 1000 else 30.0, max(frames, 0), " Audio: " in listing.stderr)


def read_frames(path: str | Path, *, every: int = 1, max_frames: int | None = None) -> Iterator[np.ndarray]:
    """Yield RGB frames. Skipped frames are not decoded into pixels."""
    import cv2

    capture = _open(path)
    index = given = 0
    try:
        while (max_frames is None or given < max_frames) and capture.grab():
            if index % every == 0:
                frame_ok, frame = capture.retrieve()
                if not frame_ok:
                    break
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                given += 1
            index += 1
    finally:
        capture.release()


class VideoWriter:
    """Write H.264 videos that play in browsers and phones, with the sound of the source.

    Each frame passed to `write` can be wider than one video. `views` says which part of it belongs in which file, so
    several files are encoded in one pass by one program.
    """

    def __init__(self, views: dict[Path, tuple[int, int]], height: int, fps: float, *, sound_from: Path | None = None) -> None:
        self.paths = list(views)
        width = max(left + wide for left, wide in views.values())
        self.shape = (height, width, 3)
        names = [f"v{index}" for index in range(len(views))]
        cuts = [f"[0:v]split={len(views)}" + "".join(f"[s{name}]" for name in names)]
        for name, (left, wide) in zip(names, views.values()):  # H.264 needs even sides
            cuts.append(f"[s{name}]crop={wide - wide % 2}:{height - height % 2}:{left}:0[{name}]")
        command = [ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
        command += ["-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "pipe:0"]
        if sound_from is not None:
            command += ["-i", str(sound_from)]
        command += ["-filter_complex", ";".join(cuts)]
        for name, path in zip(names, views):
            path.parent.mkdir(parents=True, exist_ok=True)
            command += ["-map", f"[{name}]"]
            if sound_from is not None:
                command += ["-map", "1:a:0", "-c:a", "aac", "-shortest"]
            command += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p"]
            command += ["-movflags", "+faststart", str(path)]
        self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self._errors: list[bytes] = []
        self._reader = threading.Thread(target=lambda: self._errors.append(self._process.stderr.read()), daemon=True)
        self._reader.start()

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != self.shape:
            raise ValueError(f"expected a frame of {self.shape}, got {frame.shape}")
        try:
            self._process.stdin.write(memoryview(np.ascontiguousarray(frame)))
        except OSError:
            self._finish()

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, kind: Any, error: Any, trace: Any) -> None:
        if kind is None:
            self._finish()
            return
        self._process.kill()
        self._process.wait()
        for path in self.paths:  # a stopped or failed run leaves no half-written video behind
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass  # open in another program, which is often why writing failed; the first error says so

    def _finish(self) -> None:
        try:
            self._process.stdin.close()
        except OSError:
            pass  # ffmpeg already stopped; its exit code and message follow
        code = self._process.wait()
        self._reader.join()
        if code != 0:
            message = b"".join(self._errors).decode(errors="replace").strip()
            raise InputError(f"The video could not be written: {message or f'ffmpeg stopped with code {code}'}")


def download(url: str, folder: str | Path, *, should_stop: Callable[[], bool] | None = None) -> Path:
    """Download the video at a link (YouTube and the other sites yt-dlp supports) and return the file."""
    url = check_url(url)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "yt_dlp", "--no-playlist", "--no-progress", "--ffmpeg-location", ffmpeg()]
    command += ["-f", "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]/b", "--merge-output-format", "mp4"]
    command += ["--print", "after_move:filepath", "-o", str(folder / "%(id)s.%(ext)s")]
    command += ["--", url]  # everything after "--" is an address, never an option
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    result: list[tuple[str, str]] = []
    reader = threading.Thread(target=lambda: result.append(process.communicate()), daemon=True)
    reader.start()
    while reader.is_alive():
        if should_stop and should_stop():
            process.kill()
            reader.join()
            raise Canceled("Stopped while downloading.")
        time.sleep(0.2)
    output, errors = result[0]
    if process.returncode != 0 or not output.strip():
        reason = next((line for line in reversed(errors.splitlines()) if line.startswith("ERROR")), "no video was found")
        raise InputError(f"The video could not be downloaded: {reason.removeprefix('ERROR: ')}")
    return Path(output.strip().splitlines()[-1])


def _open(path: str | Path) -> Any:
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise InputError(f"Could not open the video {path}.")
    return capture
