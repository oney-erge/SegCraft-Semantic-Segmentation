"""The browser app: drop in pictures or a video, watch the progress, compare before and after, download the result."""

import argparse
import os
import shutil
import socket
import tempfile
import threading
import time
import urllib.request
import webbrowser
import zipfile
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from segcraft import __version__, api
from segcraft.data.files import IMAGE_SUFFIXES, VIDEO_SUFFIXES
from segcraft.errors import InputError, MissingPackage, SegCraftError
from segcraft.jobs import Busy, Jobs
from segcraft.models.catalog import list_models
from segcraft.video import check_url

OUTPUTS = Path("outputs")
MEDIA = {".mp4": "video/mp4", ".jpg": "image/jpeg", ".png": "image/png", ".json": "application/json"}


def create_app(outputs: Path = OUTPUTS) -> Any:
    try:
        from fastapi import FastAPI, File, Form, Request, UploadFile
        from fastapi.exceptions import RequestValidationError
        from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
        from starlette.background import BackgroundTask
    except ModuleNotFoundError as exc:
        raise MissingPackage("The browser app needs a few more packages.", hint='Run: pip install "segcraft[web]"') from exc

    app = FastAPI(title="SegCraft", version=__version__)
    jobs = app.state.jobs = Jobs(outputs / "web")
    local_only = _is_local(os.getenv("SEGCRAFT_HOST", "127.0.0.1"))

    @app.middleware("http")
    async def only_this_site(request: Request, call_next: Any) -> Any:
        """The app has no sign-in, so another website open in the same browser must not be able to use it."""
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        if local_only and not _is_local(urlsplit(f"//{host}").hostname or ""):
            return JSONResponse(_problem("forbidden", "Open SegCraft at http://127.0.0.1 or http://localhost."), 403)
        if origin is not None and urlsplit(origin).netloc != host:
            return JSONResponse(_problem("forbidden", "Requests from other websites are not accepted."), 403)
        return await call_next(request)

    @app.exception_handler(SegCraftError)
    async def explain(request: Request, error: SegCraftError) -> Any:
        return JSONResponse(error.to_dict(), 409 if isinstance(error, Busy) else 400)

    @app.exception_handler(RequestValidationError)
    async def unreadable(request: Request, error: RequestValidationError) -> Any:
        first = error.errors()[0]
        return JSONResponse(_problem("invalid_input", f"{first['loc'][-1]}: {first['msg']}."), 400)

    @app.exception_handler(KeyError)
    async def unknown(request: Request, error: KeyError) -> Any:
        return JSONResponse(_problem("not_found", "This job or file does not exist."), 404)

    @app.get("/health")
    def health() -> dict[str, str]:
        # "service" lets a launcher tell SegCraft from another local program on the same port.
        return {"status": "ok", "service": "segcraft", "version": __version__}

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return files("segcraft").joinpath("web", "index.html").read_text(encoding="utf-8")

    @app.get("/api/computer")
    def computer() -> dict[str, Any]:
        from segcraft.runtime import collect

        return collect()

    @app.get("/api/models")
    def models() -> list[dict[str, Any]]:
        return _offered_models(outputs)

    @app.get("/api/jobs")
    def recent() -> list[dict[str, Any]]:
        return jobs.recent()

    @app.post("/api/jobs")
    def start(
        uploads: list[UploadFile] = File(default=[]),
        link: str = Form(default=""),
        model: str = Form(default=""),
        classes: str = Form(default=""),
        max_seconds: float | None = Form(default=None),
        every: int | None = Form(default=None),
    ) -> dict[str, str]:
        chosen = [upload for upload in uploads if upload.filename]
        names = _check_uploads([Path(upload.filename).name for upload in chosen])
        if bool(names) == bool(link.strip()):
            raise InputError("Choose pictures or a video, or paste a link.")
        address = check_url(link) if link.strip() else None
        if model and model not in {entry["name"] for entry in _offered_models(outputs)}:
            raise InputError(f"Unknown model '{model}'.", hint="Choose one from the list.")
        settings = {"runtime": {"output": str(outputs)}}

        title = address or (names[0] if len(names) == 1 else f"{len(names)} pictures")
        job_id = jobs.open(title)
        folder = jobs.folder(job_id) / "input"
        try:
            for name, upload in zip(names, chosen):
                with (folder / name).open("wb") as handle:
                    shutil.copyfileobj(upload.file, handle)
        except OSError as exc:
            reason = InputError(f"The upload could not be saved: {exc}")
            jobs.run(job_id, lambda *hooks: _raise(reason))
            raise reason from exc

        def work(output: Path, on_progress: Any, should_stop: Any) -> dict[str, Any]:
            return api.predict(
                address or (folder / names[0] if len(names) == 1 else folder),
                model=model or None,
                classes=[name.strip() for name in classes.split(",") if name.strip()],
                output=output,
                max_seconds=max_seconds,
                every=every,
                config=settings,
                on_progress=on_progress,
                should_stop=should_stop,
            )

        jobs.start(job_id, work)
        return {"id": job_id}

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str) -> dict[str, Any]:
        found = jobs.get(job_id)
        found["inputs"] = sorted(path.name for path in (jobs.folder(job_id) / "input").glob("*"))
        return found

    @app.post("/api/jobs/{job_id}/stop")
    def stop(job_id: str) -> dict[str, str]:
        return {"status": jobs.stop(job_id)}

    @app.delete("/api/jobs/{job_id}")
    def delete(job_id: str) -> dict[str, str]:
        jobs.delete(job_id)
        return {"status": "deleted"}

    @app.get("/api/jobs/{job_id}/files/{name:path}")
    def result(job_id: str, name: str, download: bool = False) -> Any:
        path = jobs.file(job_id, name)
        kind = "attachment" if download else "inline"
        return FileResponse(path, media_type=MEDIA.get(path.suffix), filename=path.name, content_disposition_type=kind)

    @app.get("/api/jobs/{job_id}/inputs/{name}")
    def original(job_id: str, name: str) -> Any:
        """The uploaded picture, for the before-and-after view."""
        found = {path.name: path for path in (jobs.folder(job_id) / "input").glob("*")}[name]
        if found.suffix.lower() not in IMAGE_SUFFIXES:
            raise KeyError(name)
        return FileResponse(found)

    @app.get("/api/jobs/{job_id}/results.zip")
    def everything(job_id: str) -> Any:
        names = jobs.get(job_id)["files"]
        if not names:
            raise KeyError(job_id)
        descriptor, path = tempfile.mkstemp(suffix=".zip")
        with os.fdopen(descriptor, "wb") as handle, zipfile.ZipFile(handle, "w") as archive:  # already compressed files
            for name in names:
                archive.write(jobs.file(job_id, name), name)
        return FileResponse(path, media_type="application/zip", filename="segcraft-results.zip", background=BackgroundTask(os.unlink, path))

    return app


def _offered_models(outputs: Path) -> list[dict[str, Any]]:
    """The trained models by name, and the ones this computer trained."""
    own = [
        {"name": str(path), "about": f"Your model from {path.parent.name}", "license": None, "commercial": None, "yours": True}
        for path in sorted(outputs.glob("*/model.pt"), key=lambda path: path.stat().st_mtime, reverse=True)
    ]
    return list_models() + own


def _check_uploads(names: list[str]) -> list[str]:
    kinds = {Path(name).suffix.lower() for name in names}
    strange = sorted(kinds - {*IMAGE_SUFFIXES, *VIDEO_SUFFIXES})
    if strange:
        raise InputError(f"SegCraft cannot read {', '.join(strange) or 'this'} files.", hint="Use pictures or a video.")
    if len(names) > 1 and kinds & set(VIDEO_SUFFIXES):
        raise InputError("Upload one video at a time, or several pictures.")
    if len({name.lower() for name in names}) < len(names):  # one file on Windows and macOS
        raise InputError("Two of these files have the same name.", hint="Rename one of them.")
    return names


def _raise(error: Exception) -> dict[str, Any]:
    raise error


def _problem(code: str, message: str) -> dict[str, str]:
    return {"status": "failed", "code": code, "message": message, "hint": ""}


def _is_local(host: str) -> bool:
    return host.lower() in {"127.0.0.1", "localhost", "::1"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="segcraft web",
        description="Open SegCraft in the browser.",
        epilog="Defaults come from SEGCRAFT_HOST (127.0.0.1) and SEGCRAFT_PORT (8000).",
    )
    parser.add_argument("--host", default=None, help="address to listen on (default: 127.0.0.1, this computer only)")
    parser.add_argument("--port", type=int, default=None, help="port to listen on (default: 8000, or the next free one)")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    return parser


def port_in_use(host: str, port: int) -> bool:
    """True when something already accepts connections there."""
    address = "127.0.0.1" if host in {"0.0.0.0", ""} else "::1" if host == "::" else host
    try:
        with socket.create_connection((address, port), timeout=0.3):
            return True
    except OSError:
        return False


def choose_port(host: str, port: int, *, explicit: bool, attempts: int = 10) -> int:
    """Return a free port. A port that was asked for is never changed silently."""
    if not port_in_use(host, port):
        return port
    if explicit:
        raise InputError(f"Port {port} is already in use.", hint=f"Pick another, for example: segcraft web --port {port + 1}")
    for candidate in range(port + 1, port + attempts + 1):
        if not port_in_use(host, candidate):
            print(f"Port {port} is already in use; using {candidate} instead.")
            return candidate
    raise InputError(f"Ports {port} to {port + attempts} are all in use.", hint="Pick one with --port.")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import uvicorn
    except ModuleNotFoundError as exc:
        raise MissingPackage("The browser app needs a few more packages.", hint='Run: pip install "segcraft[web]"') from exc

    host = args.host or os.getenv("SEGCRAFT_HOST", "127.0.0.1")
    os.environ["SEGCRAFT_HOST"] = host  # create_app runs inside the server and needs the address that is really used
    explicit = args.port is not None or "SEGCRAFT_PORT" in os.environ
    port = choose_port(host, args.port or int(os.getenv("SEGCRAFT_PORT", "8000")), explicit=explicit)
    url = f"http://{'127.0.0.1' if host in {'0.0.0.0', '::'} else host}:{port}"
    if not args.no_browser and os.getenv("SEGCRAFT_OPEN_BROWSER", "1").lower() not in {"0", "false", "no"}:
        threading.Thread(target=_open_when_ready, args=(url,), daemon=True).start()
    print(f"SegCraft is starting at {url} (press Ctrl+C to stop)")
    uvicorn.run("segcraft.webapp:create_app", factory=True, host=host, port=port, log_level="warning")
    return 0


def _open_when_ready(url: str) -> None:
    for _ in range(120):
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1) as response:
                if response.status == 200:
                    webbrowser.open(url)
                    return
        except OSError:
            time.sleep(0.5)
