"""LLM Protocol Client (OpenAI-compatible / DeepSeek API) with SHA-256 Verified Replay."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

_REPLAY_CACHE_LOCK = threading.Lock()


def _validate_llm_url(base_url: str) -> str:
    """Validate LLM endpoint URL to prevent file:// or malformed SSRF schemes."""
    cleaned = base_url.strip()
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise ValueError(f"Invalid characters in LLM base_url: {cleaned!r}")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"LLM base_url must use http:// or https:// with a valid host, got: {cleaned!r}"
        )
    return cleaned


def _parse_retry_after_s(headers: Any) -> float | None:
    if headers is None:
        return None
    raw = headers.get("Retry-After")
    if raw is None:
        return None
    try:
        val = float(str(raw).strip())
    except (ValueError, TypeError):
        return None
    return max(0.5, min(30.0, val))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(data)
            tmp.flush()
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


class ReplayEntry(BaseModel):
    """Validated live-recorded replay entry (synthetic entries are rejected)."""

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
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        self.base_url = (base_url if base_url is not None else os.environ.get("HETEROBUS_LLM_BASE_URL", "")).strip()
        if self.base_url:
            self.base_url = _validate_llm_url(self.base_url)
        self.api_key = (api_key if api_key is not None else os.environ.get("HETEROBUS_LLM_API_KEY", "")).strip()
        self.model = (model if model is not None else os.environ.get("HETEROBUS_LLM_MODEL", "")).strip()
        if max_tokens is not None:
            self.max_tokens: int | None = max_tokens if max_tokens > 0 else None
        else:
            env_max = os.environ.get("HETEROBUS_LLM_MAX_TOKENS", "").strip()
            self.max_tokens = int(env_max) if env_max.isdigit() and int(env_max) > 0 else None
        raw_effort = (
            reasoning_effort
            if reasoning_effort is not None
            else os.environ.get("HETEROBUS_LLM_REASONING_EFFORT", "")
        ).strip()
        self.reasoning_effort: str | None = raw_effort or None
        self.replay_cache_path = replay_cache_path
        self.session_log_path = session_log_path
        self._state_lock = threading.Lock()
        self._replay_map: dict[str, ReplayEntry] = {}

        # Telemetry ledger (measured from API or verified live replay)
        self.total_calls: int = 0
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_cached_prompt_tokens: int = 0
        self.total_reasoning_tokens: int = 0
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

    @staticmethod
    def merge_replay_cache(cache_path: Path, new_entries: dict[str, dict[str, Any]]) -> None:
        """Thread-safely validate and atomically merge new live replay entries into cache_path."""
        if not new_entries:
            return
        validated = {
            str(k): ReplayEntry.model_validate(v).model_dump()
            for k, v in new_entries.items()
        }
        with _REPLAY_CACHE_LOCK:
            existing: dict[str, Any] = {}
            if cache_path.exists():
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raise ValueError(f"Replay cache must be a JSON object: {cache_path}")
                existing = raw
            existing.update(validated)
            _atomic_write_json(cache_path, existing)

    @staticmethod
    def session_jsonl_to_replay_entries(session_path: Path) -> dict[str, dict[str, Any]]:
        """Extract live replay cache entries from a session JSONL log file."""
        entries: dict[str, dict[str, Any]] = {}
        if not session_path.exists():
            return entries
        for line in session_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            entries[str(row["key"])] = {
                "source": "live",
                "api_model_id": row["api_model_id"],
                "recorded_at": row["recorded_at"],
                "request_sha256": row["request_sha256"],
                "raw_response": row["raw_response"],
                "usage": row["usage"],
                "latency_ms": row["latency_ms"],
            }
        return entries

    @property
    def mode(self) -> str:
        """Return execution mode: 'live', 'replay', or 'offline'."""
        if not self.offline_mode:
            return "live"
        if self._replay_map:
            return "replay"
        return "offline"

    @property
    def can_query(self) -> bool:
        """Whether live API or verified live replay cache is available."""
        return (not self.offline_mode) or bool(self._replay_map)

    @staticmethod
    def _extract_usage_extras(usage: dict[str, Any]) -> tuple[int, int]:
        raw_cached = usage.get("prompt_cache_hit_tokens")
        if raw_cached is None:
            p_details = usage.get("prompt_tokens_details")
            if isinstance(p_details, dict):
                raw_cached = p_details.get("cached_tokens", 0)
            else:
                raw_cached = 0
        cached = int(raw_cached or 0)

        reason = 0
        c_details = usage.get("completion_tokens_details")
        if isinstance(c_details, dict):
            reason = int(c_details.get("reasoning_tokens", 0) or 0)
        return cached, reason

    def telemetry_summary(self) -> dict[str, Any]:
        with self._state_lock:
            calls = self.total_calls
            p_tok = self.total_prompt_tokens
            c_tok = self.total_completion_tokens
            cached_tok = self.total_cached_prompt_tokens
            reason_tok = self.total_reasoning_tokens
            lat_ms = self.total_latency_ms
            models = sorted(set(self.api_models_seen))
        hit_rate = round(cached_tok / p_tok, 4) if p_tok > 0 else 0.0
        return {
            "mode": self.mode,
            "configured_model": self.model,
            "api_models_seen": models,
            "total_calls": calls,
            "total_prompt_tokens": p_tok,
            "total_completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
            "total_cached_prompt_tokens": cached_tok,
            "prompt_cache_hit_rate": hit_rate,
            "total_reasoning_tokens": reason_tok,
            "total_latency_ms": round(lat_ms, 2),
        }

    @staticmethod
    def full_sha256(system_prompt: str, user_prompt: str) -> str:
        return hashlib.sha256(f"{system_prompt}\n---\n{user_prompt}".encode("utf-8")).hexdigest()

    @staticmethod
    def prompt_key(system_prompt: str, user_prompt: str) -> str:
        return LLMClient.full_sha256(system_prompt, user_prompt)[:16]

    @staticmethod
    def messages_sha256(messages: list[dict[str, str]]) -> str:
        canonical = json.dumps(
            messages,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def messages_key(messages: list[dict[str, str]]) -> str:
        return LLMClient.messages_sha256(messages)[:16]

    def _append_session_log(self, record: dict[str, Any]) -> None:
        if self.session_log_path is None:
            return
        self.session_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.session_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _execute_messages_request(
        self,
        messages: list[dict[str, str]],
        full_hash: str,
        key: str,
        timeout_s: float,
        max_tokens: int | None,
        log_system_prompt: str,
        log_user_prompt: str,
    ) -> dict[str, Any]:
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
            cached_tok, reason_tok = self._extract_usage_extras(entry.usage)
            lat_ms = float(entry.latency_ms)
            with self._state_lock:
                self.total_calls += 1
                self.total_prompt_tokens += p_tok
                self.total_completion_tokens += c_tok
                self.total_cached_prompt_tokens += cached_tok
                self.total_reasoning_tokens += reason_tok
                self.total_latency_ms += lat_ms
                self.api_models_seen.append(entry.api_model_id)
                self.call_log.append(
                    {
                        "key": key,
                        "mode": "replay",
                        "api_model_id": entry.api_model_id,
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok,
                        "cached_prompt_tokens": cached_tok,
                        "reasoning_tokens": reason_tok,
                        "latency_ms": round(lat_ms, 2),
                    }
                )
            return dict(entry.raw_response)

        # Live API execution
        if not self.base_url or not self.api_key or not self.model:
            raise RuntimeError("Live LLMClient requires base_url, api_key, and model.")

        safe_base = _validate_llm_url(self.base_url)
        url = safe_base.rstrip("/") + "/chat/completions"
        req_payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }
        eff_max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        if eff_max_tokens is not None:
            req_payload["max_tokens"] = eff_max_tokens
        if self.reasoning_effort is not None:
            req_payload["reasoning_effort"] = self.reasoning_effort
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
            except urllib.error.HTTPError as ex:
                last_err = ex
                retryable = ex.code in (408, 429) or ex.code >= 500
                if not retryable:
                    detail = ""
                    try:
                        detail = ex.read().decode("utf-8", errors="replace")[:300]
                    except OSError:
                        detail = str(ex)
                    raise RuntimeError(
                        f"Live LLM API non-retryable HTTP {ex.code}: {detail}"
                    ) from ex
                if attempt < 2:
                    delay = _parse_retry_after_s(ex.headers)
                    time.sleep(delay if delay is not None else 1.5 * (2**attempt))
                else:
                    raise RuntimeError(
                        f"Live LLM API request failed after 3 attempts: {ex}"
                    ) from ex
            except (urllib.error.URLError, TimeoutError) as ex:
                last_err = ex
                if attempt < 2:
                    time.sleep(1.5 * (2**attempt))
                else:
                    raise RuntimeError(
                        f"Live LLM API request failed after 3 attempts: {ex}"
                    ) from ex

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
        parsed_raw = json.loads(content)
        if not isinstance(parsed_raw, dict):
            raise RuntimeError(f"Expected JSON object from LLM API, got {type(parsed_raw).__name__}")
        parsed = dict(parsed_raw)
        usage = dict(body.get("usage", {}))
        p_tok = int(usage.get("prompt_tokens", 0))
        c_tok = int(usage.get("completion_tokens", 0))
        cached_tok, reason_tok = self._extract_usage_extras(usage)

        entry = ReplayEntry(
            source="live",
            api_model_id=api_model_id,
            recorded_at=datetime.now(timezone.utc).isoformat(),
            request_sha256=full_hash,
            raw_response=parsed,
            usage=usage,
            latency_ms=round(lat_ms, 2),
        )
        with self._state_lock:
            self.total_calls += 1
            self.total_prompt_tokens += p_tok
            self.total_completion_tokens += c_tok
            self.total_cached_prompt_tokens += cached_tok
            self.total_reasoning_tokens += reason_tok
            self.total_latency_ms += lat_ms
            self.api_models_seen.append(api_model_id)
            self.call_log.append(
                {
                    "key": key,
                    "mode": "live",
                    "api_model_id": api_model_id,
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "cached_prompt_tokens": cached_tok,
                    "reasoning_tokens": reason_tok,
                    "latency_ms": round(lat_ms, 2),
                }
            )
            self._append_session_log(
                {
                    "key": key,
                    "request_sha256": full_hash,
                    "api_model_id": api_model_id,
                    "recorded_at": entry.recorded_at,
                    "system_prompt": log_system_prompt,
                    "user_prompt": log_user_prompt,
                    "messages": messages,
                    "raw_response": parsed,
                    "usage": usage,
                    "latency_ms": round(lat_ms, 2),
                }
            )

        if self.replay_cache_path is not None:
            with _REPLAY_CACHE_LOCK:
                self._replay_map[key] = entry
                existing: dict[str, Any] = {}
                if self.replay_cache_path.exists():
                    raw = json.loads(self.replay_cache_path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        existing = raw
                for k_map, v_map in self._replay_map.items():
                    existing[k_map] = v_map.model_dump()
                _atomic_write_json(self.replay_cache_path, existing)
        return parsed

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        timeout_s: float = 45.0,
        replay_key: str | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Request a structured JSON response from live remote LLM or verified live replay cache."""
        full_hash = self.full_sha256(system_prompt, user_prompt)
        key = replay_key or full_hash[:16]
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return self._execute_messages_request(
            messages=messages,
            full_hash=full_hash,
            key=key,
            timeout_s=timeout_s,
            max_tokens=max_tokens,
            log_system_prompt=system_prompt,
            log_user_prompt=user_prompt,
        )

    def chat_messages_json(
        self,
        messages: list[dict[str, str]],
        timeout_s: float = 45.0,
        replay_key: str | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Request a structured JSON response for multi-turn messages (prefix-cache friendly)."""
        if type(self).chat_json is not LLMClient.chat_json:
            sys_p = next((m.get("content", "") for m in messages if m.get("role") == "system"), "")
            user_msgs = [m.get("content", "") for m in messages if m.get("role") == "user"]
            usr_p = (
                user_msgs[-1]
                if user_msgs
                else "\n\n".join(m.get("content", "") for m in messages if m.get("role") != "system")
            )
            return self.chat_json(sys_p, usr_p, timeout_s=timeout_s, replay_key=replay_key)

        full_hash = self.messages_sha256(messages)
        key = replay_key or full_hash[:16]
        sys_p = next((m.get("content", "") for m in messages if m.get("role") == "system"), "")
        usr_p = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
        return self._execute_messages_request(
            messages=messages,
            full_hash=full_hash,
            key=key,
            timeout_s=timeout_s,
            max_tokens=max_tokens,
            log_system_prompt=sys_p,
            log_user_prompt=usr_p,
        )
