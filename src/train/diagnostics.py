"""Low-overhead, opt-in JSONL step diagnostics."""

import json
from pathlib import Path


class DiagnosticLogger:
    def __init__(self, enabled=False, path=None):
        self.enabled = bool(enabled)
        self.path = Path(path) if path else None
        self._handle = None
        if self.enabled:
            if self.path is None:
                raise ValueError("diagnostic path is required when enabled")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.path.open("w", encoding="utf-8")

    def log(self, record):
        if not self.enabled:
            return
        self._handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._handle.flush()

    def close(self):
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
