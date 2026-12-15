"""Persistent multi-process C++ SystemC Worker Pool (NDJSON-over-Pipe)."""

from __future__ import annotations

import json
import os
import queue
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from heterobus.schemas.mapping import SimulationRequest
from heterobus.schemas.result import SimulationResult


def find_worker_binary(project_root: Path | None = None) -> Path:
    env_override = os.environ.get("HETEROBUS_WORKER_BIN")
    if env_override:
        p = Path(env_override)
        if p.is_file():
            return p

    root = project_root or Path(__file__).resolve().parents[3]
    names = ["heterobus_sc_worker.exe", "heterobus_sc_worker"] if os.name == "nt" else ["heterobus_sc_worker"]
    search_dirs = [
        root / "bin",
        root / "build_release",
        root / "build_release" / "Release",
        root / "build",
        root / "build" / "Release",
    ]
    candidates = [d / name for d in search_dirs for name in names]
    for c in candidates:
        if c.is_file() and (os.name == "nt" or os.access(c, os.X_OK)):
            return c
    raise FileNotFoundError(
        f"heterobus_sc_worker binary not found in {[str(c) for c in candidates]}"
    )


class _WorkerHandle:
    def __init__(self, binary_path: Path) -> None:
        env = os.environ.copy()
        env["SYSTEMC_DISABLE_COPYRIGHT_MESSAGE"] = "1"
        self.proc = subprocess.Popen(
            [str(binary_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )

    def run_json(self, payload_line: str) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(payload_line + "\n")
        self.proc.stdin.flush()
        resp_line = self.proc.stdout.readline()
        if not resp_line:
            stderr_txt = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"heterobus_sc_worker terminated unexpectedly: {stderr_txt}")
        return dict(json.loads(resp_line))

    def close(self) -> None:
        if self.proc.poll() is None:
            if self.proc.stdin:
                self.proc.stdin.close()
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


class PersistentSystemCPool:
    """Thread-safe pool of fork-isolated persistent heterobus_sc_worker processes."""

    def __init__(
        self,
        num_workers: int | None = None,
        binary_path: Path | None = None,
    ) -> None:
        self.binary_path = binary_path or find_worker_binary()
        self.num_workers = max(1, num_workers or (os.cpu_count() or 2))
        self._pool: queue.Queue[_WorkerHandle] = queue.Queue()
        self._handles: list[_WorkerHandle] = []
        for _ in range(self.num_workers):
            h = _WorkerHandle(self.binary_path)
            self._handles.append(h)
            self._pool.put(h)

    def run(self, req: SimulationRequest) -> SimulationResult:
        payload = req.model_dump_json()
        handle = self._pool.get()
        try:
            raw = handle.run_json(payload)
            return SimulationResult.model_validate(raw)
        finally:
            self._pool.put(handle)

    def run_batch(self, requests: list[SimulationRequest]) -> list[SimulationResult]:
        if len(requests) <= 1:
            return [self.run(r) for r in requests]
        with ThreadPoolExecutor(max_workers=self.num_workers) as ex:
            return list(ex.map(self.run, requests))

    def close(self) -> None:
        for h in self._handles:
            h.close()
        self._handles.clear()

    def __enter__(self) -> PersistentSystemCPool:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
