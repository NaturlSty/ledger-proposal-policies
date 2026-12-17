"""Versioned run-manifest creation for revision experiments."""

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from src.metrics import METRIC_VERSION


CODE_VERSION = "phase7"


def current_git_commit(cwd=None):
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_manifest(config, seed, n, episodes, steps, output_path,
                   controller_version, controller_success_signal, cwd=None,
                   code_version=None):
    return {
        "git_commit": current_git_commit(cwd),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "seed": int(seed),
        "n": int(n),
        "episodes": int(episodes),
        "steps": int(steps),
        "metric_version": METRIC_VERSION,
        "controller_version": controller_version,
        "controller_success_signal": controller_success_signal,
        "code_version": code_version or CODE_VERSION,
        "output_path": str(output_path),
    }


def write_manifest(path, **kwargs):
    path = Path(path)
    if "results_revision" not in path.parts:
        raise ValueError("v2 manifests must be written under results_revision/")
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(**kwargs)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
