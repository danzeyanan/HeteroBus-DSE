"""Persistent multi-process C++ SystemC Worker Pool (NDJSON-over-Pipe with timeouts & stderr drain)."""

from __future__ import annotations

import collections
import json
import math
import os
import queue
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from heterobus.schemas.mapping import SimulationRequest
from heterobus.schemas.result import SimulationResult


class SimulationTimeout(RuntimeError):
    """Raised when a C++ SystemC worker simulation exceeds timeout_s."""


class ProtocolDesyncError(RuntimeError):
    """Raised when worker response request_id mismatches the dispatched request."""


def default_worker_count(cap: int = 4) -> int:
    """Resolve default SystemC worker count from HETEROBUS_WORKERS or capped CPU count."""
    env_workers = os.environ.get("HETEROBUS_WORKERS", "").strip()
    if env_workers.isdigit() and int(env_workers) > 0:
        return int(env_workers)
    return max(1, min(cap, os.cpu_count() or 2))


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
    def __init__(self, binary_path: Path, timeout_s: float = 30.0) -> None:
        self.binary_path = binary_path
        self.timeout_s = timeout_s
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=200)
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self.proc: subprocess.Popen[str]
        self._start_process()

    def _start_process(self) -> None:
        env = os.environ.copy()
        env["SYSTEMC_DISABLE_COPYRIGHT_MESSAGE"] = "1"
        self._stderr_tail.clear()
        self._stdout_queue = queue.Queue()
        self.proc = subprocess.Popen(
            [str(self.binary_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        threading.Thread(target=self._drain_stderr, args=(self.proc,), daemon=True).start()
        threading.Thread(target=self._pump_stdout, args=(self.proc, self._stdout_queue), daemon=True).start()

        # Protocol & schema handshake
        try:
            hello_line = self._stdout_queue.get(timeout=10.0)
        except queue.Empty as exc:
            self.close()
            raise RuntimeError(
                f"Worker handshake timed out; stderr={list(self._stderr_tail)}"
            ) from exc
        if hello_line is None:
            self.close()
            raise RuntimeError(
                f"Worker exited before handshake; stderr={list(self._stderr_tail)}"
            )
        hello_obj = json.loads(hello_line)
        hello = hello_obj.get("hello")
        if not isinstance(hello, dict) or int(hello.get("schema_version", 0)) != 2:
            self.close()
            raise ProtocolDesyncError(f"Unexpected worker handshake: {hello_obj}")

    def _drain_stderr(self, proc: subprocess.Popen[str]) -> None:
        if proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                self._stderr_tail.append(line.rstrip("\r\n"))
        except Exception:
            pass

    def _pump_stdout(
        self,
        proc: subprocess.Popen[str],
        out_q: queue.Queue[str | None],
    ) -> None:
        if proc.stdout is None:
            out_q.put(None)
            return
        try:
            for line in proc.stdout:
                out_q.put(line)
        except Exception:
            pass
        finally:
            out_q.put(None)

    def restart(self) -> None:
        self.close()
        self._start_process()

    def run_request(
        self,
        request_obj: dict[str, Any],
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        eff_timeout = self.timeout_s if timeout_s is None else timeout_s
        if self.proc.poll() is not None:
            self.restart()
        assert self.proc.stdin is not None
        rid = uuid.uuid4().hex
        envelope = {
            "request_id": rid,
            "timeout_s": max(1, int(math.ceil(eff_timeout))),
            "request": request_obj,
        }
        try:
            self.proc.stdin.write(json.dumps(envelope) + "\n")
            self.proc.stdin.flush()
        except BrokenPipeError as exc:
            self.restart()
            raise RuntimeError(f"Broken pipe writing to worker (rid={rid})") from exc

        try:
            resp_line = self._stdout_queue.get(timeout=eff_timeout)
        except queue.Empty as exc:
            tail = list(self._stderr_tail)
            self.restart()
            raise SimulationTimeout(
                f"Worker timed out after {eff_timeout:.1f}s (rid={rid}); stderr_tail={tail[-10:]}"
            ) from exc

        if resp_line is None:
            tail = list(self._stderr_tail)
            self.restart()
            raise RuntimeError(
                f"heterobus_sc_worker terminated unexpectedly (rid={rid}); stderr_tail={tail[-10:]}"
            )

        resp = json.loads(resp_line)
        if resp.get("request_id") != rid:
            self.restart()
            raise ProtocolDesyncError(
                f"Protocol desync: expected request_id={rid}, got {resp.get('request_id')}"
            )
        result_obj = resp.get("result")
        if not isinstance(result_obj, dict):
            raise ProtocolDesyncError(f"Invalid worker result payload: {resp}")
        return dict(result_obj)

    def close(self) -> None:
        if self.proc.poll() is None:
            if self.proc.stdin:
                try:
                    self.proc.stdin.close()
                except Exception:
                    pass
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
        timeout_s: float = 30.0,
    ) -> None:
        self.binary_path = binary_path or find_worker_binary()
        self.num_workers = max(1, num_workers) if num_workers is not None else default_worker_count()
        self.timeout_s = timeout_s
        self._pool: queue.Queue[_WorkerHandle] = queue.Queue()
        self._handles: list[_WorkerHandle] = []
        self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=self.num_workers)
        self._time_lock = threading.Lock()
        self.total_sim_wall_s: float = 0.0
        self.total_runs: int = 0
        for _ in range(self.num_workers):
            h = _WorkerHandle(self.binary_path, timeout_s=timeout_s)
            self._handles.append(h)
            self._pool.put(h)

    def reset_stats(self) -> None:
        with self._time_lock:
            self.total_sim_wall_s = 0.0
            self.total_runs = 0

    def run_raw(
        self,
        raw_request: dict[str, Any],
        timeout_s: float | None = None,
    ) -> SimulationResult:
        t0 = time.perf_counter()
        handle = self._pool.get()
        try:
            raw = handle.run_request(raw_request, timeout_s=timeout_s)
            res = SimulationResult.model_validate(raw)
        finally:
            self._pool.put(handle)
        dt = time.perf_counter() - t0
        with self._time_lock:
            self.total_sim_wall_s += dt
            self.total_runs += 1
        return res

    def run(
        self,
        req: SimulationRequest,
        timeout_s: float | None = None,
    ) -> SimulationResult:
        return self.run_raw(req.model_dump(), timeout_s=timeout_s)

    def run_batch(self, requests: list[SimulationRequest]) -> list[SimulationResult]:
        if len(requests) <= 1:
            return [self.run(r) for r in requests]
        if self._executor is None:
            raise RuntimeError("PersistentSystemCPool is closed")
        return list(self._executor.map(self.run, requests))

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        for h in self._handles:
            h.close()
        self._handles.clear()

    def __enter__(self) -> PersistentSystemCPool:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
