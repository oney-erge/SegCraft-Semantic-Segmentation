"""How a running operation tells its caller what it is doing. The command line, the web app and MCP all listen to this."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

ProgressCallback = Callable[[dict[str, Any]], None]
StopCallback = Callable[[], bool]


class Progress:
    def __init__(self, callback: ProgressCallback | None) -> None:
        self._callback = callback

    def __call__(self, stage: str, done: int = 0, total: int = 0, **details: Any) -> None:
        """Report `done` of `total` steps. A total of 0 means that the length is not known."""
        if self._callback:
            percent = round(100 * min(done / total, 1), 1) if total else None
            self._callback({"stage": stage, "done": done, "total": total or None, "percent": percent, **details})


def write_json(path: Path, content: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
