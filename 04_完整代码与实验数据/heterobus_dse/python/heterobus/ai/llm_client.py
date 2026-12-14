"""LLM Protocol Client (OpenAI-compatible / Gemini / DeepSeek API) + Deterministic Trace Replay Cache."""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any


class LLMClient:
    """Unified LLM adapter supporting live OpenAI-compatible APIs, replay cache, and offline mode."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        offline_mode: bool | None = None,
        replay_cache_path: Path | None = None,
    ) -> None:
        self.base_url = base_url or os.environ.get("HETEROBUS_LLM_BASE_URL", "")
        self.api_key = api_key or os.environ.get("HETEROBUS_LLM_API_KEY", "")
        self.model = model or os.environ.get("HETEROBUS_LLM_MODEL", "gemini-replay-v2")
        self.replay_cache_path = replay_cache_path
        self._replay_map: dict[str, dict[str, Any]] = {}

        # Telemetry ledger (tokens & latency)
        self.total_calls: int = 0
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_latency_ms: float = 0.0
        self.call_log: list[dict[str, Any]] = []

        if replay_cache_path is not None and replay_cache_path.exists():
            raw = json.loads(replay_cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._replay_map = {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}

        env_mode = os.environ.get("HETEROBUS_LLM_MODE", "").strip().lower()
        if offline_mode is not None:
            self.offline_mode = offline_mode
        elif env_mode == "replay":
            self.offline_mode = True
        else:
            self.offline_mode = not (bool(self.base_url) and bool(self.api_key))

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
        """Whether live API or replay cache is available for structured JSON proposals."""
        return (not self.offline_mode) or bool(self._replay_map)

    def telemetry_summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "model": self.model,
            "total_calls": self.total_calls,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
            "total_latency_ms": round(self.total_latency_ms, 2),
        }

    @staticmethod
    def prompt_key(system_prompt: str, user_prompt: str) -> str:
        digest = hashlib.sha256(f"{system_prompt}\n---\n{user_prompt}".encode("utf-8")).hexdigest()
        return digest[:16]

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        timeout_s: float = 30.0,
        replay_key: str | None = None,
    ) -> dict[str, Any]:
        """Request a structured JSON response from replay cache or live remote LLM."""
        t0 = time.perf_counter()
        key = replay_key or self.prompt_key(system_prompt, user_prompt)
        if key in self._replay_map:
            entry = dict(self._replay_map[key])
            # Unwrap envelope if replay entry stores telemetry metadata
            if "_response" in entry and isinstance(entry["_response"], dict):
                parsed = dict(entry["_response"])
                p_tok = int(entry.get("prompt_tokens", len(system_prompt + user_prompt) // 4))
                c_tok = int(entry.get("completion_tokens", len(json.dumps(parsed)) // 4))
                lat_ms = float(entry.get("recorded_latency_ms", (time.perf_counter() - t0) * 1000.0))
            else:
                parsed = entry
                p_tok = max(1, len(system_prompt + user_prompt) // 4)
                c_tok = max(1, len(json.dumps(parsed)) // 4)
                lat_ms = (time.perf_counter() - t0) * 1000.0
            self.total_calls += 1
            self.total_prompt_tokens += p_tok
            self.total_completion_tokens += c_tok
            self.total_latency_ms += lat_ms
            self.call_log.append(
                {
                    "key": key,
                    "mode": "replay",
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "latency_ms": round(lat_ms, 2),
                }
            )
            return parsed

        if self.offline_mode:
            raise RuntimeError(
                f"LLMClient is in offline mode and replay key '{key}' was not found in cache."
            )

        url = self.base_url.rstrip("/") + "/chat/completions"
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "HeteroBus-DSE/2.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        lat_ms = (time.perf_counter() - t0) * 1000.0
        content = body["choices"][0]["message"]["content"]
        parsed = dict(json.loads(content))
        usage = body.get("usage", {})
        p_tok = int(usage.get("prompt_tokens", len(system_prompt + user_prompt) // 4))
        c_tok = int(usage.get("completion_tokens", len(content) // 4))

        self.total_calls += 1
        self.total_prompt_tokens += p_tok
        self.total_completion_tokens += c_tok
        self.total_latency_ms += lat_ms
        self.call_log.append(
            {
                "key": key,
                "mode": "live",
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "latency_ms": round(lat_ms, 2),
            }
        )

        # Persist to replay cache if configured so future offline runs remain reproducible
        if self.replay_cache_path is not None:
            self._replay_map[key] = {
                "model": self.model,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "recorded_latency_ms": round(lat_ms, 2),
                "_response": parsed,
            }
            self.replay_cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.replay_cache_path.write_text(
                json.dumps(self._replay_map, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return parsed
