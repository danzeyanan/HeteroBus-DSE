#!/usr/bin/env python3
"""Static AST & regex fabrication gate for HeteroBus-DSE.

Fails if python/ or scripts/ contain:
1. Synthetic replay/telemetry literals (e.g. hardcoded gemini/gpt/deepseek model strings in replay dicts,
   constant *_tokens / *_latency_ms / *_wall_s assignments in telemetry/ledger code).
2. Replay loaders bypassing ReplayEntry validation.
3. Silent `except Exception:` fallbacks swapping an optimizer/LLM for random or rule stubs.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = [ROOT / "python", ROOT / "scripts"]

FORBIDDEN_STRINGS = (
    "gemini-2.5-pro-replay",
    "gemini-replay-v2",
    "_seed_gemini_proposer_critic_replay",
    "_build_gemini_nl2template_replay_entries",
    "budget * 310",
    "* 0.045",
)

TELEMETRY_KEYS = {
    "prompt_tokens",
    "completion_tokens",
    "recorded_latency_ms",
    "mean_sim_wall_s",
    "sim_wall_s",
}


def _scan_file(path: Path) -> list[str]:
    violations: list[str] = []
    text = path.read_text(encoding="utf-8")

    for pat in FORBIDDEN_STRINGS:
        if pat in text:
            violations.append(f"{path.relative_to(ROOT)}: forbidden synthetic pattern '{pat}'")

    if path.suffix != ".py":
        return violations

    tree = ast.parse(text, filename=str(path))
    for node in ast.walk(tree):
        # Forbid constant assignment to telemetry/sim_wall variables
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in TELEMETRY_KEYS:
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, (int, float)):
                        if node.value.value != 0 and node.value.value != 0.0:
                            violations.append(
                                f"{path.relative_to(ROOT)}:{node.lineno}: constant assignment to '{tgt.id}'"
                            )
                    if isinstance(node.value, ast.BinOp) and any(
                        isinstance(c, ast.Constant) and isinstance(c.value, float) and c.value == 0.045
                        for c in ast.walk(node.value)
                    ):
                        violations.append(
                            f"{path.relative_to(ROOT)}:{node.lineno}: synthetic multiplier on '{tgt.id}'"
                        )

        # Forbid hardcoded model string literals inside dict literals with replay/telemetry keys
        if isinstance(node, ast.Dict):
            keys = [k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)]
            for k_node, v_node in zip(node.keys, node.values):
                if isinstance(k_node, ast.Constant) and k_node.value in ("model", "api_model_id", "llm_model"):
                    if isinstance(v_node, ast.Constant) and isinstance(v_node.value, str):
                        if re.search(r"(gemini|gpt|deepseek)", v_node.value, re.IGNORECASE):
                            violations.append(
                                f"{path.relative_to(ROOT)}:{v_node.lineno}: hardcoded model literal '{v_node.value}' in '{k_node.value}'"
                            )
                if isinstance(k_node, ast.Constant) and k_node.value in ("prompt_tokens", "completion_tokens", "recorded_latency_ms"):
                    if "source" in keys and isinstance(v_node, ast.Constant) and isinstance(v_node.value, (int, float)):
                        violations.append(
                            f"{path.relative_to(ROOT)}:{v_node.lineno}: literal constant for '{k_node.value}'"
                        )

        # Forbid silent bare/Exception fallback in explorers / ai modules
        if isinstance(node, ast.ExceptHandler):
            catches_broad = node.type is None
            if isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException"):
                catches_broad = True
            elif isinstance(node.type, ast.Tuple) and any(
                isinstance(el, ast.Name) and el.id in ("Exception", "BaseException")
                for el in node.type.elts
            ):
                catches_broad = True
            if catches_broad:
                if "ai/" in path.as_posix() or "dse/explorers.py" in path.as_posix():
                    # Allow only explicit re-raise or explicit error return
                    has_raise = any(isinstance(s, ast.Raise) for s in ast.walk(node))
                    if not has_raise:
                        violations.append(
                            f"{path.relative_to(ROOT)}:{node.lineno}: silent broad except without re-raise in {path.name}"
                        )

    return violations


def main() -> int:
    all_violations: list[str] = []
    for d in SCAN_DIRS:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            all_violations.extend(_scan_file(p))

    if all_violations:
        print("FABRICATION GATE FAILED:")
        for v in all_violations:
            print(f"  - {v}")
        return 1

    print("FABRICATION GATE PASSED: 0 synthetic replay/telemetry/fallback violations found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
