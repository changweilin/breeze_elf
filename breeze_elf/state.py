"""Thread-safe background job progress trackers shared by HTTP polling endpoints."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any


@dataclass
class _BaseJobProgress:
    """Shared lock-guarded progress fields for background executor jobs."""

    status: str = "idle"
    progress: float = 0.0
    stage: str = ""
    error: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def report(self, fraction: float, stage: str) -> None:
        with self.lock:
            self.progress = max(0.0, min(1.0, float(fraction)))
            self.stage = stage

    def _base_snapshot(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "progress": round(self.progress, 3),
            "stage": self.stage,
            "error": self.error,
        }


@dataclass
class VoiceLoadState(_BaseJobProgress):
    """One-shot voice-model loading state (idle | loading | ready | error)."""

    def begin(self) -> bool:
        with self.lock:
            if self.status in {"loading", "ready"}:
                return False
            self.status = "loading"
            self.progress = 0.0
            self.stage = "準備中"
            self.error = None
            return True

    def finish(self) -> None:
        with self.lock:
            self.status = "ready"
            self.progress = 1.0
            self.stage = "完成"
            self.error = None

    def fail(self, message: str) -> None:
        with self.lock:
            self.status = "error"
            self.error = message

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return self._base_snapshot()


@dataclass
class AnalyzeState(_BaseJobProgress):
    """Re-runnable offline pitch re-analysis state (idle | running | done | error)."""

    result: dict[str, Any] | None = None

    def begin(self) -> bool:
        with self.lock:
            if self.status == "running":
                return False
            self.status = "running"
            self.progress = 0.0
            self.stage = "準備中"
            self.error = None
            self.result = None
            return True

    def finish(self, result: dict[str, Any]) -> None:
        with self.lock:
            self.status = "done"
            self.progress = 1.0
            self.stage = "完成"
            self.error = None
            self.result = result

    def fail(self, message: str) -> None:
        with self.lock:
            self.status = "error"
            self.error = message
            self.result = None

    def snapshot(self, *, include_result: bool = False) -> dict[str, Any]:
        with self.lock:
            data = self._base_snapshot()
            if include_result and self.status == "done":
                data["result"] = self.result
            return data


@dataclass
class ASRSwitchState(_BaseJobProgress):
    """Re-runnable live ASR model hot-swap state (idle | loading | ready | error)."""

    target_id: str = ""

    def begin(self, target_id: str) -> bool:
        with self.lock:
            if self.status == "loading":
                return False
            self.status = "loading"
            self.progress = 0.0
            self.stage = "準備中"
            self.error = None
            self.target_id = target_id
            return True

    def finish(self) -> None:
        with self.lock:
            self.status = "ready"
            self.progress = 1.0
            self.stage = "完成"
            self.error = None

    def fail(self, message: str) -> None:
        with self.lock:
            self.status = "error"
            self.error = message

    @property
    def is_loading(self) -> bool:
        with self.lock:
            return self.status == "loading"

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            data = self._base_snapshot()
            data["targetId"] = self.target_id
            return data
