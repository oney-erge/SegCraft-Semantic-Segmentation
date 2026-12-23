"""Long-running work that can be watched, stopped, and found again after a restart.

Rules this class keeps (docs/ARCHITECTURE.md explains why):

* One job runs at a time, because a model fills the GPU.
* A stop that is accepted before a job ends always wins. A stop that comes later sees how the job ended.
* Every change of status is saved before it is shown. A job that was running when the program ended is reported as
  interrupted and never started again by itself.
* Result files are only offered once the job has completed, and only while they are unchanged.
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from segcraft.errors import Canceled, SegCraftError
from segcraft.progress import ProgressCallback, StopCallback

ACTIVE = {"queued", "running", "canceling"}
ENDED = {"completed", "failed", "canceled", "interrupted"}
Work = Callable[[Path, ProgressCallback, StopCallback], dict[str, Any]]


class Busy(SegCraftError):
    code = "busy"


class Jobs:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        for path in root.glob("*/job.json"):
            self._load(path)

    def open(self, title: str) -> str:
        """Reserve the one running slot and create the job's folder."""
        with self._lock:
            if any(job["status"] in ACTIVE for job in self._jobs.values()):
                raise Busy("Another job is running.", hint="Wait for it or stop it first.")
            job_id = uuid.uuid4().hex[:12]
            (self.folder(job_id) / "input").mkdir(parents=True)
            created = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self._save(job_id, {"id": job_id, "title": title, "created": created, "status": "queued"})
            return job_id

    def start(self, job_id: str, work: Work) -> None:
        """Do the work in the background."""
        threading.Thread(target=self.run, args=(job_id, work), daemon=True).start()

    def run(self, job_id: str, work: Work) -> None:
        """Do the work and record how it ended. Never raises."""
        output = self.folder(job_id) / "output"
        try:
            with self._lock:
                self._stop_if_asked(job_id)
                self._change(job_id, status="running")
            summary = work(output, lambda event: self._progress(job_id, event), lambda: self._asked_to_stop(job_id))
            files = {path.relative_to(output).as_posix(): _stamp(path) for path in sorted(output.rglob("*")) if path.is_file()}
            with self._lock:
                self._stop_if_asked(job_id)
                self._change(job_id, status="completed", summary=summary, files=files, progress=None)
        except SegCraftError as error:
            self._end(job_id, "canceled" if isinstance(error, Canceled) else "failed", error.to_dict())
        except Exception as error:  # a bug or a full disk must end the job, not leave it running forever
            self._end(job_id, "failed", {"code": "error", "message": f"{type(error).__name__}: {error}", "hint": ""})

    def stop(self, job_id: str) -> str:
        """Ask a job to stop and return its status. A job that has ended stays as it is."""
        with self._lock:
            job = self._get(job_id)
            if job["status"] in {"queued", "running"}:
                self._change(job_id, status="canceling")
            return self._get(job_id)["status"]

    def get(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = copy.deepcopy(self._get(job_id))
        job["files"] = [name for name in job.get("files", {}) if self._unchanged(job, name)] if job["status"] == "completed" else []
        return job

    def recent(self) -> list[dict[str, Any]]:
        """Newest first, without the long parts."""
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda job: job["created"], reverse=True)
            return [{key: job[key] for key in ("id", "title", "created", "status")} for job in jobs]

    def file(self, job_id: str, name: str) -> Path:
        """Path of a finished result file. Raises KeyError for anything else."""
        with self._lock:
            job = copy.deepcopy(self._get(job_id))
        if job["status"] != "completed" or name not in job.get("files", {}) or not self._unchanged(job, name):
            raise KeyError(name)
        return self.folder(job_id) / "output" / name

    def delete(self, job_id: str) -> None:
        """Remove an ended job and its files."""
        with self._lock:
            if self._get(job_id)["status"] in ACTIVE:
                raise Busy("This job is still running.", hint="Stop it first.")
            try:
                shutil.rmtree(self.folder(job_id))
            except OSError as exc:
                raise Busy("Some files of this job are open in another program.", hint="Close it and delete again.") from exc
            del self._jobs[job_id]

    def folder(self, job_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{12}", job_id):
            raise KeyError(job_id)
        return self.root / job_id

    def _get(self, job_id: str) -> dict[str, Any]:
        return self._jobs[job_id]

    def _change(self, job_id: str, **changes: Any) -> None:
        self._save(job_id, {**self._get(job_id), **changes})

    def _save(self, job_id: str, job: dict[str, Any]) -> None:
        """Write the record, then show it. An error while writing leaves the previous state in place."""
        self._write(self.folder(job_id), job)
        self._jobs[job_id] = job

    def _write(self, folder: Path, job: dict[str, Any]) -> None:
        descriptor, name = tempfile.mkstemp(prefix=".job-", suffix=".tmp", dir=folder)
        pending = Path(name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(job, handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(pending, folder / "job.json")
        finally:
            pending.unlink(missing_ok=True)

    def _load(self, path: Path) -> None:
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
            job_id = path.parent.name
            if job["id"] != job_id or job["status"] not in ACTIVE | ENDED or not job["created"]:
                return
            self.folder(job_id)
            if job["status"] in ACTIVE:
                error = {"code": "interrupted", "message": "SegCraft was closed before this job ended.", "hint": "Start it again."}
                self._save(job_id, {**job, "status": "interrupted", "error": error, "progress": None})
            else:
                self._jobs[job_id] = job
        except (OSError, ValueError, KeyError, TypeError):
            return  # not a job of this version; its files stay where they are

    def _progress(self, job_id: str, event: dict[str, Any]) -> None:
        """Progress is only kept in memory: it changes many times per second and is worthless after a restart."""
        with self._lock:
            job = self._get(job_id)
            if job["status"] == "running":
                self._jobs[job_id] = {**job, "progress": event}

    def _asked_to_stop(self, job_id: str) -> bool:
        with self._lock:
            return self._get(job_id)["status"] == "canceling"

    def _stop_if_asked(self, job_id: str) -> None:
        if self._asked_to_stop(job_id):
            raise Canceled("Stopped.")

    def _end(self, job_id: str, status: str, error: dict[str, Any]) -> None:
        with self._lock:
            if self._asked_to_stop(job_id):
                status = "canceled"
            final = {**self._get(job_id), "status": status, "error": error, "progress": None}
            try:
                self._save(job_id, final)
            except OSError:
                # The saved record still says "running", so a restart will call this job interrupted.
                message = "The job ended, but its state could not be saved. Check the free disk space."
                self._jobs[job_id] = {**final, "error": {**error, "message": f"{message} ({error['message']})"}}

    def _unchanged(self, job: dict[str, Any], name: str) -> bool:
        try:
            return _stamp(self.folder(job["id"]) / "output" / name) == job["files"][name]
        except OSError:
            return False


def _stamp(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]
