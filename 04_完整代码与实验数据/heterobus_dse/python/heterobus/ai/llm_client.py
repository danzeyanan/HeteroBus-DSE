"""Honest LLM Protocol Client (OpenAI-compatible / DeepSeek API) with Live-Only SHA-256 Verified Replay."""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class ReplayEntry(BaseModel):
    """Strictly validated live-recorded replay entry (synthetic entries are rejected)."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["live"]
    api_model_id: str
    recorded_at: str
    request_sha256: str
    raw_response: dict[str, Any]
    usage: dict[str, Any]
    latency_ms: float


class LLMClient:
    """Unified LLM adapter supporting live OpenAI-compatible APIs, verified live replay, and offline mode."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        offline_mode: bool | None = None,
        replay_cache_path: Path | None = None,
        session_log_path: Path | None = None,
    ) -> None:
        self.base_url = (base_url if base_url is not None else os.environ.get("HETEROBUS_LLM_BASE_URL", "")).strip()
        self.api_key = (api_key if api_key is not None else os.environ.get("HETEROBUS_LLM_API_KEY", "")).strip()
        self.model = (model if model is not None else os.environ.get("HETEROBUS_LLM_MODEL", "")).strip()
        self.replay_cache_path = replay_cache_path
        self.session_log_path = session_log_path
        self._replay_map: dict[str, ReplayEntry] = {}

        # Telemetry ledger (measured from API or verified live replay)
        self.total_calls: int = 0
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_latency_ms: float = 0.0
        self.api_models_seen: list[str] = []
        self.call_log: list[dict[str, Any]] = []

        if replay_cache_path is not None and replay_cache_path.exists():
            raw = json.loads(replay_cache_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError(f"Replay cache must be a JSON object: {replay_cache_path}")
            for k, v in raw.items():
                entry = ReplayEntry.model_validate(v)
                self._replay_map[str(k)] = entry

        env_mode = os.environ.get("HETEROBUS_LLM_MODE", "").strip().lower()
        if offline_mode is not None:
            self.offline_mode = offline_mode
        elif env_mode == "replay":
            self.offline_mode = True
        else:
            self.offline_mode = not (bool(self.base_url) and bool(self.api_key) and bool(self.model))

    @property
    def mode(self) -> str:
        """Return honest execution mode: 'live', 'replay', or 'offline'."""
        if not self.offline_mode:
            return "live"
        if self._replay_map:
            return "replay"
        return "offline"

    @property
    def can_query(self) -> bool:
        """Whether live API or verified live replay cache is available."""
        return (not self.offline_mode) or bool(self._replay_map)

    def telemetry_summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "configured_model": self.model,
            "api_models_seen": sorted(set(self.api_models_seen)),
            "total_calls": self.total_calls,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
            "total_latency_ms": round(self.total_latency_ms, 2),
        }

    @staticmethod
    def full_sha256(system_prompt: str, user_prompt: str) -> str:
        return hashlib.sha256(f"{system_prompt}\n---\n{user_prompt}".encode("utf-8")).hexdigest()

    @staticmethod
    def prompt_key(system_prompt: str, user_prompt: str) -> str:
        return LLMClient.full_sha256(system_prompt, user_prompt)[:16]

    def _append_session_log(self, record: dict[str, Any]) -> None:
        if self.session_log_path is None:
            return
        self.session_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.session_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        timeout_s: float = 45.0,
        replay_key: str | None = None,
    ) -> dict[str, Any]:
        """Request a structured JSON response from live remote LLM or verified live replay cache."""
        full_hash = self.full_sha256(system_prompt, user_prompt)
        key = replay_key or full_hash[:16]

        if self.offline_mode:
            if key not in self._replay_map:
                raise RuntimeError(
                    f"LLMClient is in offline/replay mode and key '{key}' was not found in verified cache."
                )
            entry = self._replay_map[key]
            if entry.request_sha256 != full_hash:
                raise ValueError(
                    f"Replay prompt SHA-256 mismatch for key '{key}': "
                    f"cached={entry.request_sha256} != current={full_hash}"
                )
            p_tok = int(entry.usage.get("prompt_tokens", 0))
            c_tok = int(entry.usage.get("completion_tokens", 0))
            lat_ms = float(entry.latency_ms)
            self.total_calls += 1
            self.total_prompt_tokens += p_tok
            self.total_completion_tokens += c_tok
            self.total_latency_ms += lat_ms
            self.api_models_seen.append(entry.api_model_id)
            self.call_log.append(
                {
                    "key": key,
                    "mode": "replay",
                    "api_model_id": entry.api_model_id,
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "latency_ms": round(lat_ms, 2),
                }
            )
            return dict(entry.raw_response)

        # Live API execution
        if not self.base_url or not self.api_key or not self.model:
            raise RuntimeError("Live LLMClient requires base_url, api_key, and model.")

        url = self.base_url.rstrip("/") + "/chat/completions"
        req_payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }
        payload_bytes = json.dumps(req_payload).encode("utf-8")

        last_err: Exception | None = None
        body: dict[str, Any] | None = None
        lat_ms = 0.0
        for attempt in range(3):
            t0 = time.perf_counter()
            req = urllib.request.Request(
                url,
                data=payload_bytes,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                    "User-Agent": "HeteroBus-DSE/2.0",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                lat_ms = (time.perf_counter() - t0) * 1000.0
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as ex:
                last_err = ex
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                else:
                    raise RuntimeError(f"Live LLM API request failed after 3 attempts: {ex}") from ex

        if body is None:
            raise RuntimeError(f"Empty response from LLM API: {last_err}")

        api_model_id = str(body.get("model") or self.model)
        content = str(body["choices"][0]["message"]["content"]).strip()
        # Strip optional markdown code fences if a provider wraps JSON
        if content.startswith("```"):
            lines = content.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines).strip()
        parsed = dict(json.loads(content))
        usage = dict(body.get("usage", {}))
        p_tok = int(usage.get("prompt_tokens", 0))
        c_tok = int(usage.get("completion_tokens", 0))

        self.total_calls += 1
        self.total_prompt_tokens += p_tok
        self.total_completion_tokens += c_tok
        self.total_latency_ms += lat_ms
        self.api_models_seen.append(api_model_id)
        self.call_log.append(
            {
                "key": key,
                "mode": "live",
                "api_model_id": api_model_id,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "latency_ms": round(lat_ms, 2),
            }
        )

        entry = ReplayEntry(
            source="live",
            api_model_id=api_model_id,
            recorded_at=datetime.now(timezone.utc).isoformat(),
            request_sha256=full_hash,
            raw_response=parsed,
            usage=usage,
            latency_ms=round(lat_ms, 2),
        )
        self._append_session_log(
            {
                "key": key,
                "request_sha256": full_hash,
                "api_model_id": api_model_id,
                "recorded_at": entry.recorded_at,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "raw_response": parsed,
                "usage": usage,
                "latency_ms": round(lat_ms, 2),
            }
        )

        if self.replay_cache_path is not None:
            self._replay_map[key] = entry
            self.replay_cache_path.parent.mkdir(parents=True, exist_ok=True)
            serialized = {k: v.model_dump() for k, v in self._replay_map.items()}
            self.replay_cache_path.write_text(
                json.dumps(serialized, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return parsed
