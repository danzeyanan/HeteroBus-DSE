"""Reproducible RunManifest & SHA-256 provenance utilities."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_info(cwd: Path) -> tuple[str, bool]:
    extra_kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        extra_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            text=True,
            encoding="utf-8",
            errors="replace",
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            **extra_kwargs,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=str(cwd),
                text=True,
                encoding="utf-8",
                errors="replace",
                stderr=subprocess.DEVNULL,
                timeout=5.0,
                **extra_kwargs,
            ).strip()
        )
        return sha, dirty
    except (OSError, subprocess.SubprocessError):
        return "unknown", True


@dataclass(frozen=True)
class RunManifest:
    git_sha: str
    dirty: bool
    worker_sha256: str
    schema_version: int
    config_sha256: str
    workload: str
    seed: int
    algo: str
    algo_params: dict[str, Any]
    started_at: str
    wall_s: float
    sim_wall_s: float
    llm_mode: Literal["none", "live", "replay"]
    llm_model: str | None
    llm_session: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_run_manifest(
    project_root: Path,
    worker_path: Path,
    config_obj: Any,
    workload: str,
    seed: int,
    algo: str,
    algo_params: dict[str, Any],
    wall_s: float,
    sim_wall_s: float,
    llm_mode: Literal["none", "live", "replay"],
    llm_model: str | None = None,
    llm_session: str | None = None,
) -> RunManifest:
    git_sha, dirty = _git_info(project_root)
    cfg_bytes = json.dumps(config_obj, sort_keys=True, default=str).encode("utf-8")
    return RunManifest(
        git_sha=git_sha,
        dirty=dirty,
        worker_sha256=_sha256_file(worker_path),
        schema_version=2,
        config_sha256=hashlib.sha256(cfg_bytes).hexdigest(),
        workload=workload,
        seed=seed,
        algo=algo,
        algo_params=algo_params,
        started_at=datetime.now(timezone.utc).isoformat(),
        wall_s=round(wall_s, 4),
        sim_wall_s=round(sim_wall_s, 4),
        llm_mode=llm_mode,
        llm_model=llm_model,
        llm_session=llm_session,
    )
