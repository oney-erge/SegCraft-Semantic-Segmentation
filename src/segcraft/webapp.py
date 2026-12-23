"""Minimal FastAPI app for running SegCraft video prediction jobs."""

import argparse
import copy
from html import escape
import json
import os
import re
import shutil
import socket
import tempfile
import threading
import time
import urllib.request
import uuid
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from segcraft import __version__
from segcraft.config.loader import list_available_presets, load_and_validate_config
from segcraft.cli.main import resolve_config_path
from segcraft.prediction import PredictionCancelled, run_prediction
from segcraft.runtime import INSTALL_HINTS, collect_runtime_diagnostics
from segcraft.video import DownloadCancelled, download_youtube, validate_video_url, verify_video


JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.RLock()
RECOVERED_ROOTS: set[str] = set()
DEFAULT_WORK_DIR = Path("outputs/web")
DEFAULT_DOWNLOAD_CACHE_DIR = DEFAULT_WORK_DIR / "download_cache"
DOWNLOADABLE_FILES = ("comparison.mp4", "overlay.mp4", "original.mp4", "summary.json")


def create_app():
    try:
        from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
        from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"The web app requires optional dependencies. {INSTALL_HINTS['app']}"
        ) from exc

    _recover_jobs()
    app = FastAPI(title="SegCraft")
    local_only = _is_loopback(os.getenv("SEGCRAFT_HOST", "127.0.0.1"))

    @app.middleware("http")
    async def only_this_site(request: Request, call_next):
        """The app has no sign-in, so another website open in the same browser must not be able to drive it."""
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        if local_only and not _is_loopback(urlsplit(f"//{host}").hostname or ""):
            return JSONResponse({"detail": "Open SegCraft at http://127.0.0.1 or http://localhost."}, status_code=403)
        if origin is not None and urlsplit(origin).netloc != host:
            return JSONResponse({"detail": "Requests from other websites are not accepted."}, status_code=403)
        return await call_next(request)

    @app.get("/health")
    def health() -> dict[str, str]:
        # "service" lets a launcher tell SegCraft from another local tool that also uses port 8000.
        return {"status": "ok", "service": "segcraft"}

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _index_html()

    @app.get("/runtime")
    def runtime() -> dict[str, Any]:
        return collect_runtime_diagnostics()

    @app.post("/jobs")
    async def create_job(
        background_tasks: BackgroundTasks,
        video_file: UploadFile | None = File(default=None),
        youtube_url: str = Form(default=""),
        config_path: str = Form(default=""),
        preset_name: str = Form(default="pascal_video"),
        preset_path: str = Form(default=""),
        device: str = Form(default="auto"),
        image_height: int = Form(default=360),
        image_width: int = Form(default=640),
        max_seconds: float = Form(default=30.0),
        frame_stride: int = Form(default=2),
        preserve_audio: bool = Form(default=True),
    ) -> dict[str, str]:
        if video_file is None and not youtube_url.strip():
            raise HTTPException(status_code=400, detail="Upload a video or provide a YouTube URL.")
        if youtube_url.strip():
            try:
                youtube_url = validate_video_url(youtube_url)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        job_id = uuid.uuid4().hex[:12]
        job_dir = DEFAULT_WORK_DIR / "jobs" / job_id
        input_dir = job_dir / "input"
        output_dir = job_dir / "output"
        # Admission and reservation are one decision. This web app owns one
        # resource-heavy job in a single server process; other submissions get
        # a clear busy response instead of starting another model concurrently.
        with JOBS_LOCK:
            if any(job.get("status") in {"queued", "running", "canceling"} for job in JOBS.values()):
                raise HTTPException(status_code=409, detail="Another prediction is running. Wait or stop it first.")
            input_dir.mkdir(parents=True, exist_ok=True)
            output_dir.mkdir(parents=True, exist_ok=True)
            _set_job(
                job_id, id=job_id, status="queued", cancel_requested=False,
                progress={"stage": "queued", "completed": 0, "total": None, "percent": 0, "message": "Queued"},
                output_dir=str(output_dir), downloads={}, _persistent=True,
            )

        input_path = None
        try:
            if video_file is not None and video_file.filename:
                safe_name = Path(video_file.filename).name
                input_path = input_dir / safe_name
                with input_path.open("wb") as handle:
                    shutil.copyfileobj(video_file.file, handle)
        except Exception as exc:
            _set_job(job_id, status="failed", error=str(exc), progress={"stage": "failed", "message": str(exc)})
            raise

        params = {
            "job_id": job_id,
            "job_dir": str(job_dir),
            "input_path": str(input_path) if input_path else None,
            "youtube_url": youtube_url.strip() or None,
            "download_path": str(input_dir / "youtube.mp4"),
            "output_dir": str(output_dir),
            "config_path": config_path.strip() or None,
            "preset_name": preset_name.strip() or None,
            "preset_path": preset_path.strip() or None,
            "device": device,
            "image_size": [max(int(image_height), 1), max(int(image_width), 1)],
            "max_seconds": max(float(max_seconds), 0.1),
            "frame_stride": max(int(frame_stride), 1),
            "preserve_audio": bool(preserve_audio),
        }
        background_tasks.add_task(_run_job, params)
        return {"job_id": job_id}

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = _get_job(job_id)
        job["downloads"] = _download_links(job_id)
        return job

    @app.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        return {"job_id": job_id, "status": _request_cancel(job_id)}

    @app.get("/jobs/{job_id}/download/{filename}")
    def download(job_id: str, filename: str):
        if filename not in DOWNLOADABLE_FILES:
            raise HTTPException(status_code=404, detail="Unknown artifact")
        job = _get_job(job_id)
        output_dir = Path(job["output_dir"])
        path = output_dir / filename
        if job.get("status") != "completed" or not _artifact_is_current(job, filename, path):
            raise HTTPException(status_code=404, detail="Artifact not ready")
        return FileResponse(path, filename=filename)

    return app


def _is_loopback(host: str) -> bool:
    return host.lower() in {"127.0.0.1", "localhost", "::1"}


def _run_job(params: dict[str, Any]) -> None:
    job_id = params["job_id"]
    try:
        with JOBS_LOCK:
            _raise_if_job_cancelled(job_id)
            _set_job(job_id, status="running")
        input_path = params.get("input_path")
        if params.get("youtube_url"):
            _update_job_progress(
                job_id,
                {
                    "stage": "downloading",
                    "completed": 0,
                    "total": None,
                    "percent": 0,
                    "message": "Downloading source video",
                },
            )
            input_path = str(
                download_youtube(
                    params["youtube_url"],
                    params["download_path"],
                    cache_dir=DEFAULT_DOWNLOAD_CACHE_DIR,
                    should_stop=lambda: _job_cancel_requested(job_id),
                )
            )
        _raise_if_job_cancelled(job_id)

        cfg = _job_config(params, input_path)
        summary = run_prediction(
            cfg,
            progress_callback=lambda event: _update_job_progress(job_id, event),
            should_stop=lambda: _job_cancel_requested(job_id),
        )
        _finish_job(job_id, summary)
    except (DownloadCancelled, PredictionCancelled, _JobCancelled) as exc:
        _record_terminal_failure(job_id, "canceled", str(exc))
    except Exception as exc:  # pragma: no cover - exercised by real app failures
        _record_terminal_failure(job_id, "failed", str(exc))


def _job_config(params: dict[str, Any], input_path: str | None) -> dict[str, Any]:
    if input_path is None:
        raise ValueError("No input video was provided")

    config_path = params.get("config_path")
    with resolve_config_path(Path(config_path) if config_path else None) as base_config:
        cfg = load_and_validate_config(
            base_config,
            preset_path=_resolve_preset(params),
            local_path=None,
        )

    cfg = copy.deepcopy(cfg)
    cfg.setdefault("data", {})["image_size"] = params["image_size"]
    cfg.setdefault("predict", {}).update(
        {
            "input_path": input_path,
            "output_path": params["output_dir"],
            "video_max_seconds": params["max_seconds"],
            "video_frame_stride": params["frame_stride"],
            "preserve_audio": params["preserve_audio"],
            "save_video": True,
        }
    )
    cfg.setdefault("runtime", {})["device"] = params["device"]
    return cfg


def _resolve_preset(params: dict[str, Any]) -> str | None:
    return params.get("preset_path") or params.get("preset_name")


def _set_job(job_id: str, **updates: Any) -> None:
    with JOBS_LOCK:
        previous = JOBS.get(job_id)
        job = {**(previous or {"id": job_id}), **updates}
        if job.get("_persistent"):
            _write_job_manifest(job_id, job)
        JOBS[job_id] = job


def _record_terminal_failure(job_id: str, status: str, error: str) -> None:
    try:
        with JOBS_LOCK:
            # Cancellation and the terminal failure share the same decision
            # boundary, so an accepted stop cannot be overwritten by a stale read.
            if JOBS.get(job_id, {}).get("cancel_requested"):
                status = "canceled"
            progress = {
                "stage": status, "completed": 0, "total": None, "percent": None,
                "message": "Job canceled" if status == "canceled" else error,
            }
            _set_job(job_id, status=status, cancel_requested=False, error=error, progress=progress)
    except OSError as exc:
        # The durable nonterminal state will reconcile as interrupted on restart.
        with JOBS_LOCK:
            current = JOBS.get(job_id, {"id": job_id})
            final_status = "canceled" if status == "canceled" or current.get("cancel_requested") else "failed"
            JOBS[job_id] = {
                **current, "status": final_status,
                "cancel_requested": False,
                "error": f"Could not save job state ({type(exc).__name__}); the saved record may be stale.",
                "progress": {
                    "stage": final_status, "percent": None,
                    "message": "Job canceled, but final state could not be saved." if final_status == "canceled"
                    else "Could not save job state.",
                },
            }


def _write_job_manifest(job_id: str, job: dict[str, Any]) -> None:
    directory = DEFAULT_WORK_DIR / "jobs" / job_id
    descriptor, name = tempfile.mkstemp(prefix=".job-", suffix=".tmp", dir=directory)
    pending = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(job, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(pending, directory / "job.json")
    finally:
        pending.unlink(missing_ok=True)


def _recover_jobs() -> None:
    """Reconcile saved jobs once at startup; never restart their work."""
    with JOBS_LOCK:
        root = str(DEFAULT_WORK_DIR.resolve())
        if root in RECOVERED_ROOTS:
            return
        for path in (DEFAULT_WORK_DIR / "jobs").glob("*/job.json"):
            _load_saved_job(path.parent.name)
        RECOVERED_ROOTS.add(root)


def _load_saved_job(job_id: str) -> dict[str, Any] | None:
    if not re.fullmatch(r"[0-9a-f]{12}", job_id):
        return None
    if job_id in JOBS:
        return JOBS[job_id]
    directory = DEFAULT_WORK_DIR / "jobs" / job_id
    try:
        job = json.loads((directory / "job.json").read_text(encoding="utf-8"))
        if not isinstance(job, dict) or job.get("id") != job_id:
            return None
        if Path(job["output_dir"]).resolve() != (directory / "output").resolve():
            return None
        if job.get("status") not in {"queued", "running", "canceling", "completed", "failed", "canceled", "interrupted"}:
            return None
        job["_persistent"] = True
        if job["status"] in {"queued", "running", "canceling"}:
            job.update(
                status="interrupted", cancel_requested=False,
                progress={"stage": "interrupted", "percent": None,
                          "message": "The server stopped before this job finished. Start a new job to retry."},
            )
            _write_job_manifest(job_id, job)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    JOBS[job_id] = job
    return job


def _request_cancel(job_id: str) -> str:
    """Accept cancellation atomically against the terminal completion decision."""
    with JOBS_LOCK:
        job = _get_job(job_id)
        if job.get("status") in {"completed", "failed", "canceled", "canceling", "interrupted"}:
            return job["status"]
        _set_job(
            job_id,
            status="canceling",
            cancel_requested=True,
            progress={
                "stage": "canceling", "completed": 0, "total": None,
                "percent": None, "message": "Stopping job",
            },
        )
        return "canceling"


def _update_job_progress(job_id: str, progress: dict[str, Any]) -> None:
    with JOBS_LOCK:
        job = _get_job(job_id)
        if not job.get("cancel_requested") and job.get("status") == "running":
            _set_job(job_id, progress=progress)


def _finish_job(job_id: str, summary: dict[str, Any]) -> None:
    """A prior accepted cancel wins; a later cancel observes completed."""
    artifacts = _verify_artifacts(Path(_get_job(job_id)["output_dir"]))
    with JOBS_LOCK:
        _raise_if_job_cancelled(job_id)
        count = summary.get("frames_processed", summary.get("images_processed", 1))
        _set_job(
            job_id,
            status="completed",
            cancel_requested=False,
            summary=summary,
            artifacts=artifacts,
            progress={
                "stage": "completed", "completed": count, "total": count,
                "percent": 100, "message": "Prediction complete",
            },
        )


def _job_cancel_requested(job_id: str) -> bool:
    with JOBS_LOCK:
        return bool(JOBS.get(job_id, {}).get("cancel_requested"))


class _JobCancelled(RuntimeError):
    pass


def _raise_if_job_cancelled(job_id: str) -> None:
    if _job_cancel_requested(job_id):
        raise _JobCancelled("Job was canceled.")


def _get_job(job_id: str) -> dict[str, Any]:
    with JOBS_LOCK:
        if job_id not in JOBS and _load_saved_job(job_id) is None:
            try:
                from fastapi import HTTPException
            except ModuleNotFoundError:
                raise KeyError(job_id)
            raise HTTPException(status_code=404, detail="Unknown job")
        return copy.deepcopy(JOBS[job_id])


def _download_links(job_id: str) -> dict[str, str]:
    job = _get_job(job_id)
    if job.get("status") != "completed":
        return {}
    output_dir = Path(job["output_dir"])
    links = {}
    for filename in DOWNLOADABLE_FILES:
        if _artifact_is_current(job, filename, output_dir / filename):
            links[filename] = f"/jobs/{job_id}/download/{filename}"
    return links


def _verify_artifacts(output_dir: Path) -> dict[str, dict[str, int]]:
    """Verify closed outputs before recording the list offered to clients."""
    artifacts = {}
    for filename in DOWNLOADABLE_FILES:
        path = output_dir / filename
        if not path.is_file():
            continue
        if filename.endswith(".json"):
            json.loads(path.read_text(encoding="utf-8"))
        else:
            verify_video(path)
        stat = path.stat()
        artifacts[filename] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return artifacts


def _artifact_is_current(job: dict[str, Any], filename: str, path: Path) -> bool:
    expected = (job.get("artifacts") or {}).get(filename)
    if not isinstance(expected, dict):
        return False
    try:
        stat = path.stat()
        return path.is_file() and stat.st_size == expected.get("size") and stat.st_mtime_ns == expected.get("mtime_ns")
    except OSError:
        return False


def _index_html() -> str:
    html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SegCraft</title>
  <style>
    :root { color-scheme: light; font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    body { margin: 0; background: #f7f7f4; color: #181a1f; }
    main { max-width: 1040px; margin: 0 auto; padding: 28px 20px 44px; }
    h1 { font-size: 32px; line-height: 1.1; margin: 0 0 6px; letter-spacing: 0; }
    h2 { font-size: 16px; margin: 0 0 12px; letter-spacing: 0; }
    p { color: #5a5f68; line-height: 1.5; }
    form, .panel { background: #fff; border: 1px solid #d9ded6; border-radius: 8px; padding: 18px; box-shadow: 0 1px 2px rgba(20,24,20,.04); }
    label { display: grid; gap: 6px; color: #333945; font-size: 14px; font-weight: 600; }
    input, select { border: 1px solid #c7cec6; border-radius: 6px; padding: 10px 11px; font: inherit; min-width: 0; background: #fff; }
    .grid { display: grid; gap: 14px; grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .source-grid { display: grid; gap: 14px; grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .source-box { border: 1px solid #d9ded6; border-radius: 8px; padding: 14px; background: #fbfbf8; }
    .full { grid-column: 1 / -1; }
    .hint { color: #6d736c; font-size: 13px; font-weight: 500; }
    .runtime { margin: 0 0 16px; font-size: 14px; }
    button { border: 0; border-radius: 6px; background: #176a5f; color: white; padding: 11px 14px; font: inherit; font-weight: 700; cursor: pointer; }
    button.secondary { background: #7a322d; }
    button:disabled { background: #8a9a95; cursor: wait; }
    .bar { height: 12px; background: #e7eae4; border-radius: 999px; overflow: hidden; }
    .fill { width: 0%; height: 100%; background: #cf8a28; transition: width .25s ease; }
    .row { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
    .downloads { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
    .downloads a { color: #176a5f; border: 1px solid #bad5cb; border-radius: 6px; padding: 8px 10px; text-decoration: none; font-weight: 600; }
    @media (max-width: 720px) { .grid, .source-grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <main>
    <h1>SegCraft Video</h1>
    <p id="runtime" class="runtime">Checking runtime...</p>
    <form id="job-form" class="grid">
      <section class="full">
        <h2>Source</h2>
        <div class="source-grid">
          <label class="source-box">Upload video <input name="video_file" type="file" accept="video/*"><span class="hint">Use this for a local MP4, MOV, AVI, or similar file.</span></label>
          <label class="source-box">YouTube URL <input name="youtube_url" type="url" placeholder="https://www.youtube.com/watch?v=..."><span class="hint">Use this instead of a file upload.</span></label>
        </div>
      </section>
      <label>Preset <select name="preset_name">__PRESET_OPTIONS__</select></label>
      <label>Custom preset <input name="preset_path" type="text" placeholder="cityscapes_video or configs/presets/quality.yaml"></label>
      <label>Device <select name="device"><option>auto</option><option>cpu</option><option>cuda</option></select></label>
      <label>Max seconds <input name="max_seconds" type="number" min="1" step="1" value="30"></label>
      <label>Frame stride <input name="frame_stride" type="number" min="1" step="1" value="2"></label>
      <label>Image height <input name="image_height" type="number" min="32" step="1" value="360"></label>
      <label>Image width <input name="image_width" type="number" min="32" step="1" value="640"></label>
      <label>Config path <input name="config_path" type="text" placeholder="configs/base.yaml or leave blank"></label>
      <label><span>Preserve audio</span><select name="preserve_audio"><option value="true">true</option><option value="false">false</option></select></label>
      <div class="full row"><button id="submit" type="submit">Start job</button><button id="cancel" class="secondary" type="button" disabled>Stop</button></div>
    </form>
    <section class="panel" style="margin-top:16px">
      <div class="row"><strong id="status">Idle</strong><span id="percent">0%</span></div>
      <div class="bar" style="margin-top:12px"><div id="fill" class="fill"></div></div>
      <p id="message">No job running.</p>
      <div id="downloads" class="downloads"></div>
    </section>
  </main>
  <script>
    const form = document.getElementById('job-form');
    const submit = document.getElementById('submit');
    const cancel = document.getElementById('cancel');
    const statusEl = document.getElementById('status');
    const percentEl = document.getElementById('percent');
    const fillEl = document.getElementById('fill');
    const messageEl = document.getElementById('message');
    const downloadsEl = document.getElementById('downloads');
    const runtimeEl = document.getElementById('runtime');
    let timer = null;
    let currentJobId = null;

    function rememberJob(id) {
      try {
        if (id) sessionStorage.setItem('segcraft-job-id', id);
        else sessionStorage.removeItem('segcraft-job-id');
      } catch (_) { /* Storage can be unavailable in private browser sessions. */ }
    }

    function savedJob() {
      try { return sessionStorage.getItem('segcraft-job-id'); }
      catch (_) { return null; }
    }

    loadRuntime();
    const previousJob = savedJob();
    if (previousJob) {
      currentJobId = previousJob;
      submit.disabled = true;
      poll(previousJob);
    }

    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      submit.disabled = true;
      downloadsEl.innerHTML = '';
      try {
        const response = await fetch('/jobs', { method: 'POST', body: new FormData(form) });
        if (!response.ok) throw new Error(await response.text());
        const payload = await response.json();
        currentJobId = payload.job_id;
        rememberJob(currentJobId);
        cancel.disabled = false;
        poll(currentJobId);
      } catch (error) {
        messageEl.textContent = `Could not start job: ${error.message || error}`;
        submit.disabled = false;
      }
    });

    cancel.addEventListener('click', async () => {
      if (!currentJobId) return;
      cancel.disabled = true;
      try {
        const response = await fetch(`/jobs/${currentJobId}/cancel`, { method: 'POST' });
        if (!response.ok) throw new Error(await response.text());
        messageEl.textContent = 'Stopping job...';
      } catch (error) {
        messageEl.textContent = `Could not request stop: ${error.message || error}`;
        cancel.disabled = false;
      }
    });

    async function poll(jobId) {
      if (!jobId || jobId !== currentJobId) return;
      let job;
      try {
        const response = await fetch(`/jobs/${jobId}`);
        if (response.status === 404) {
          rememberJob(null);
          currentJobId = null;
          submit.disabled = false;
          cancel.disabled = true;
          messageEl.textContent = 'This job is no longer available.';
          return;
        }
        if (!response.ok) throw new Error(await response.text());
        job = await response.json();
      } catch (_) {
        if (jobId === currentJobId) {
          messageEl.textContent = 'Connection lost; reconnecting to the last observed job...';
          timer = setTimeout(() => poll(jobId), 2000);
        }
        return;
      }
      if (jobId !== currentJobId) return;
      const progress = job.progress || {};
      const percent = progress.percent ?? 0;
      statusEl.textContent = job.status || 'unknown';
      percentEl.textContent = progress.percent == null ? '—' : `${Math.round(percent)}%`;
      fillEl.style.width = `${percent}%`;
      messageEl.textContent = progress.message || '';
      downloadsEl.innerHTML = '';
      Object.entries(job.downloads || {}).forEach(([name, url]) => {
        const link = document.createElement('a');
        link.href = url;
        link.textContent = `Download ${name}`;
        downloadsEl.appendChild(link);
      });
      if (['completed', 'failed', 'canceled', 'interrupted'].includes(job.status)) {
        clearTimeout(timer);
        submit.disabled = false;
        cancel.disabled = true;
        currentJobId = null;
      } else {
        cancel.disabled = job.status === 'canceling';
        timer = setTimeout(() => poll(jobId), 1000);
      }
    }

    async function loadRuntime() {
      try {
        const response = await fetch('/runtime');
        const runtime = await response.json();
        const torch = runtime.torch || {};
        if (!torch.installed) {
          runtimeEl.textContent = 'Torch is not installed in this Python environment. Install segcraft[web] before running jobs.';
          return;
        }
        const deviceNames = torch.device_names || [];
        if (torch.cuda_available) {
          runtimeEl.textContent = `Torch ${torch.torch_version}; CUDA ${torch.cuda_version}; ${deviceNames.join(', ') || 'CUDA device ready'}`;
          return;
        }
        const cudaBuild = torch.cuda_version ? `CUDA build ${torch.cuda_version}` : 'CPU-only Torch build';
        runtimeEl.textContent = `Torch ${torch.torch_version}; ${cudaBuild}; CUDA unavailable in ${runtime.python_executable}`;
      } catch (error) {
        runtimeEl.textContent = 'Runtime status unavailable.';
      }
    }
  </script>
</body>
</html>"""
    return html.replace("__PRESET_OPTIONS__", _preset_options_html())


def _preset_options_html() -> str:
    names = list_available_presets()
    preferred = "pascal_video" if "pascal_video" in names else (names[0] if names else "")
    options = ['<option value="">base only</option>']
    for name in names:
        selected = " selected" if name == preferred else ""
        options.append(f'<option value="{escape(name)}"{selected}>{escape(name)}</option>')
    return "\n".join(options)


def build_web_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="segcraft-web",
        description="Start the SegCraft web app for video prediction.",
        epilog=(
            "Defaults come from SEGCRAFT_HOST (127.0.0.1) and SEGCRAFT_PORT (8000). "
            "When no port is given and 8000 is busy, the next free port is used."
        ),
    )
    parser.add_argument("--host", default=None, help="Address to listen on (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=None, help="Port to listen on (default: 8000).")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the app in a browser.")
    parser.add_argument("--version", action="version", version=f"segcraft {__version__}")
    return parser


def port_in_use(host: str, port: int) -> bool:
    """True when something already accepts connections on host:port."""
    probe_host = "127.0.0.1" if host in {"0.0.0.0", ""} else "::1" if host == "::" else host
    try:
        with socket.create_connection((probe_host, port), timeout=0.3):
            return True
    except OSError:
        return False


def choose_port(host: str, port: int, *, explicit: bool, attempts: int = 10) -> int:
    """Return a port to serve on, or exit with a clear message.

    An explicitly requested port is never changed silently. The default port may be
    taken by another local tool (LocalDeploy also defaults to 8000), so then the next
    free port is used and reported.
    """
    if not port_in_use(host, port):
        return port
    if explicit:
        raise SystemExit(
            f"Port {port} is already in use. Pick another with --port, for example: segcraft-web --port {port + 1}"
        )
    for candidate in range(port + 1, port + attempts + 1):
        if not port_in_use(host, candidate):
            print(f"Port {port} is already in use; using {candidate} instead.")
            return candidate
    raise SystemExit(f"Ports {port}-{port + attempts} are all in use. Pick one with --port.")


def main(argv: list[str] | None = None) -> None:
    args = build_web_parser().parse_args(argv)
    try:
        import uvicorn
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"The web app requires optional dependencies. {INSTALL_HINTS['app']}"
        ) from exc

    host = args.host or os.getenv("SEGCRAFT_HOST", "127.0.0.1")
    os.environ["SEGCRAFT_HOST"] = host  # create_app runs in the server and needs the address actually used
    explicit_port = args.port is not None or "SEGCRAFT_PORT" in os.environ
    port = args.port if args.port is not None else int(os.getenv("SEGCRAFT_PORT", "8000"))
    port = choose_port(host, port, explicit=explicit_port)
    browse_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    url = f"http://{browse_host}:{port}"

    open_browser = not args.no_browser and os.getenv("SEGCRAFT_OPEN_BROWSER", "1").lower() not in {"0", "false", "no"}
    if open_browser:
        def open_when_ready() -> None:
            for _ in range(60):
                try:
                    with urllib.request.urlopen(f"{url}/health", timeout=1) as response:
                        if response.status == 200:
                            webbrowser.open(url)
                            return
                except OSError:
                    time.sleep(0.5)

        threading.Thread(target=open_when_ready, daemon=True).start()

    print(f"SegCraft web app: {url}")
    uvicorn.run("segcraft.webapp:create_app", factory=True, host=host, port=port)


if __name__ == "__main__":
    main()
