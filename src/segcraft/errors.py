"""Problems a person or an agent can act on.

Every interface (command line, Python, web, MCP) reports the same three things: a `code` that never changes,
a message that says what happened, and a hint that says what to do next.
"""

from __future__ import annotations

from typing import Any


class SegCraftError(Exception):
    code = "error"

    def __init__(self, message: str, *, hint: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def to_dict(self) -> dict[str, Any]:
        return {"status": "failed", "code": self.code, "message": self.message, "hint": self.hint}

    def __str__(self) -> str:
        return f"{self.message} {self.hint}".strip()


class ConfigError(SegCraftError, ValueError):
    code = "invalid_setting"


class InputError(SegCraftError, ValueError):
    code = "invalid_input"


class DataError(SegCraftError, ValueError):
    code = "invalid_dataset"


class ModelError(SegCraftError, ValueError):
    code = "unusable_model"


class DeviceError(SegCraftError, RuntimeError):
    code = "device_unavailable"


class MissingPackage(SegCraftError, ModuleNotFoundError):
    code = "missing_package"


class Canceled(SegCraftError):
    code = "canceled"

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "status": "canceled"}
