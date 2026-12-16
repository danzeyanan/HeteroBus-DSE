"""NL2TemplateCompiler: Natural Language -> 3-Layer Verified Architecture + Workload Template."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import ValidationError

from heterobus.engine_client.systemc_pool import PersistentSystemCPool
from heterobus.schemas.architecture import (
    ArchitectureSpec,
    CimMacroConfig,
    MasterConfig,
    SlaveConfig,
)
from heterobus.schemas.mapping import SimulationRequest
from heterobus.schemas.workload import TaskNode, WorkloadSpec

from .llm_client import LLMClient

NL2TEMPLATE_SYSTEM_PROMPT = (
    "You are an expert SoC interconnect architect. Compile the user's natural-language heterogeneous SoC "
    "scenario into a valid HeteroBus-DSE v2 SimulationRequest JSON object (extra fields are forbidden!).\n"
    "Required JSON structure:\n"
    "{\n"
    '  "schema_version": 2,\n'
    '  "architecture": {\n'
    '    "topology": "shared_bus" | "crossbar" | "hierarchical_bus",\n'
    '    "tlm_mode": "TLM_AT",\n'
    '    "bus_width_bits": 32 | 64 | 128 | 256 | 512,\n'
    '    "bus_freq_mhz": number in [50, 3000],\n'
    '    "split_rw_channels": boolean,\n'
    '    "arbiter": "FP" | "RR" | "WRR" | "DRR" | "TDMA" | "AXI4_QOS",\n'
    '    "ingress_fifo_depth": integer in [1, 128],\n'
    '    "max_burst_beats": integer in [1, 256],\n'
    '    "bridge": {"local_width_bits": 32|64|128|256|512, "local_freq_mhz": number in [50, 3000], '
    '"cdc_sync_cycles": 1..16, "store_and_forward": boolean, "fifo_depth": 1..64, '
    '"local_masters": [master_id...], "local_slaves": [slave_id...]},\n'
    '    "masters": [{"id": str, "kind": "CPU"|"VPU"|"CIM", "priority": 0..15, "weight": 1..64, '
    '"qos": 0..15, "max_outstanding": 1..64, "cim_macro": {"num_macros": 1..64}}] (min 1 item),\n'
    '    "slaves": [{"id": str, "kind": "SimpleSRAM"|"BankedDRAM", "base_addr": int>=0, '
    '"size_bytes": int>=4096, "page_policy": "open_page"|"closed_page"}] (min 1 item)\n'
    "  },\n"
    '  "workload": {\n'
    '    "name": str,\n'
    '    "tasks": [{"id": str, "master_id": str, "slave_id": str, "op": "READ"|"WRITE", '
    '"base_addr": int>=0, "total_bytes": int>=1, "compute_time_ns": float>=0, "qos": 0..15, '
    '"deps": [str], "tag": "normal"|"cim_weight_reload"|"cim_activation"|"vpu_stream"|"cpu_ctrl"}] (min 1 item)\n'
    "  }\n"
    "}\n"
    "Invariants enforced (extra keys strictly forbidden):\n"
    "1. masters, slaves, and workload.tasks each have min 1 item; unique master/slave/task IDs.\n"
    "2. Non-overlapping slave address ranges; every task [base_addr, base_addr+total_bytes) inside its slave's range.\n"
    "3. Acyclic task deps and topological order per master.\n"
    '4. When topology=="hierarchical_bus", EVERY id in bridge.local_masters MUST exist in masters '
    'and EVERY id in bridge.local_slaves MUST exist in slaves (default local_masters is ["CPU"], '
    'so ALWAYS set bridge.local_masters to valid master IDs if no master has id=="CPU").\n'
    "Return ONLY valid compact JSON."
)

NL2TEMPLATE_REPAIR_SYSTEM_PROMPT = (
    "You are an expert SoC architect repairing an invalid HeteroBus-DSE v2 SimulationRequest JSON. "
    "Fix ALL Pydantic ValidationError invariant violations while preserving the user's valid constraints. "
    "Return ONLY the corrected JSON object."
)


def _format_compact_validation_errors(err: ValidationError) -> str:
    """Format Pydantic ValidationError without full input echoes or doc URLs."""
    errs = err.errors()
    lines = [f"Pydantic ValidationError ({len(errs)} errors):"]
    for e in errs:
        loc = ".".join(str(x) for x in e.get("loc", ())) or "<root>"
        etype = str(e.get("type", ""))
        msg = str(e.get("msg", ""))
        lines.append(f"- {loc}: [{etype}] {msg}")
    return "\n".join(lines)


@dataclass(frozen=True)
class NLCompileResult:
    request: SimulationRequest | None
    repair_rounds: int
    guardrail_log: list[str]
    smoke_sim_ok: bool | None
    source: Literal["llm", "llm_repaired", "rule_parser", "failed"] = "failed"
    validation_passed: bool = False


def _deterministic_nl_parse(prompt: str) -> dict[str, Any]:
    """Deterministic offline NL parser extracting intent ONLY when explicitly requested offline."""
    text = prompt.lower()
    topology = "shared_bus"
    if "crossbar" in text or "交叉开关" in text:
        topology = "crossbar"
    elif "hierarchical" in text or "分层" in text or "bridge" in text:
        topology = "hierarchical_bus"

    arbiter = "RR"
    if "qos" in text or "实时" in text or "real-time" in text:
        arbiter = "AXI4_QOS"
    elif "drr" in text or "公平" in text or "deficit" in text:
        arbiter = "DRR"
    elif "tdma" in text:
        arbiter = "TDMA"
    elif "priority" in text or "优先级" in text:
        arbiter = "FP"

    width = 128
    for w in (512, 256, 128, 64, 32):
        if f"{w}-bit" in text or f"{w}bit" in text or f"{w}位" in text:
            width = w
            break

    freq_match = re.search(r"(\d+(?:\.\d+)?)\s*mhz", text)
    freq = float(freq_match.group(1)) if freq_match else 1000.0
    freq = max(50.0, min(3000.0, freq))

    is_llm = any(k in text for k in ("llm", "transformer", "decode", "大模型"))
    is_vision = any(k in text for k in ("resnet", "vision", "cnn", "isp", "视觉"))

    masters = [
        MasterConfig(id="CPU", kind="CPU", priority=14, weight=2, qos=15, max_outstanding=4),
        MasterConfig(id="VPU", kind="VPU", priority=8, weight=4, qos=8, max_outstanding=8),
        MasterConfig(
            id="CIM",
            kind="CIM",
            priority=4,
            weight=8,
            qos=6,
            max_outstanding=8,
            cim_macro=CimMacroConfig(num_macros=8 if is_llm else 4),
        ),
    ]
    slaves = [
        SlaveConfig(id="SRAM", kind="SimpleSRAM", base_addr=0, size_bytes=33554432),
        SlaveConfig(id="DRAM", kind="BankedDRAM", base_addr=33554432, size_bytes=134217728),
    ]
    arch = ArchitectureSpec(
        topology=topology,  # type: ignore[arg-type]
        arbiter=arbiter,  # type: ignore[arg-type]
        bus_width_bits=width,  # type: ignore[arg-type]
        bus_freq_mhz=freq,
        masters=masters,
        slaves=slaves,
    )

    if is_llm:
        tasks = [
            TaskNode(id="cpu_tok", master_id="CPU", slave_id="SRAM", op="READ", base_addr=0, total_bytes=64, compute_time_ns=20.0, qos=15, tag="cpu_ctrl"),
            TaskNode(id="vpu_norm", master_id="VPU", slave_id="SRAM", op="READ", base_addr=1024, total_bytes=4096, compute_time_ns=40.0, qos=8, deps=["cpu_tok"], tag="vpu_stream"),
            TaskNode(id="cim_qkv_w", master_id="CIM", slave_id="DRAM", op="READ", base_addr=33554432, total_bytes=32768, compute_time_ns=80.0, qos=6, deps=["vpu_norm"], tag="cim_weight_reload"),
            TaskNode(id="cim_qkv_o", master_id="CIM", slave_id="SRAM", op="WRITE", base_addr=8192, total_bytes=4096, compute_time_ns=0.0, qos=6, deps=["cim_qkv_w"], tag="cim_activation"),
        ]
        wl_name = "nl_edge_llm_decode"
    elif is_vision:
        tasks = [
            TaskNode(id="isp_rd", master_id="VPU", slave_id="SRAM", op="READ", base_addr=0, total_bytes=8192, compute_time_ns=50.0, qos=8, tag="vpu_stream"),
            TaskNode(id="conv_w", master_id="CIM", slave_id="DRAM", op="READ", base_addr=33554432, total_bytes=16384, compute_time_ns=90.0, qos=6, deps=["isp_rd"], tag="cim_weight_reload"),
            TaskNode(id="cpu_post", master_id="CPU", slave_id="SRAM", op="WRITE", base_addr=16384, total_bytes=256, compute_time_ns=20.0, qos=15, deps=["conv_w"], tag="cpu_ctrl"),
        ]
        wl_name = "nl_edge_vision_cnn"
    else:
        tasks = [
            TaskNode(id="cpu_ctrl", master_id="CPU", slave_id="SRAM", op="READ", base_addr=0, total_bytes=64, compute_time_ns=25.0, qos=15, tag="cpu_ctrl"),
            TaskNode(id="vpu_vec", master_id="VPU", slave_id="DRAM", op="READ", base_addr=33554432, total_bytes=4096, compute_time_ns=45.0, qos=8, tag="vpu_stream"),
            TaskNode(id="cim_mac", master_id="CIM", slave_id="DRAM", op="READ", base_addr=33562624, total_bytes=8192, compute_time_ns=60.0, qos=6, tag="cim_weight_reload"),
        ]
        wl_name = "nl_hetero_soc_template"

    wl = WorkloadSpec(name=wl_name, description=prompt[:120], tasks=tasks)
    return SimulationRequest(architecture=arch, workload=wl).model_dump()


class NL2TemplateCompiler:
    """Compiles natural-language SoC scenario into a 3-layer verified SimulationRequest."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm = llm_client or LLMClient()

    def compile(
        self,
        prompt: str,
        pool: PersistentSystemCPool | None = None,
        max_repairs: int = 2,
        allow_rule_fallback: bool = False,
    ) -> NLCompileResult:
        log: list[str] = []
        used_rule_parser = False
        raw_dict: dict[str, Any]

        messages: list[dict[str, str]] = [
            {"role": "system", "content": NL2TEMPLATE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        if self.llm.can_query:
            raw_dict = self.llm.chat_messages_json(messages)
            log.append(f"Layer 0: Compiled via LLMClient (mode={self.llm.mode}).")
        elif allow_rule_fallback:
            raw_dict = _deterministic_nl_parse(prompt)
            used_rule_parser = True
            log.append("Layer 0: Compiled via explicit deterministic offline rule parser.")
        else:
            raise RuntimeError(
                "NL2TemplateCompiler has no active LLMClient and allow_rule_fallback=False."
            )

        req: SimulationRequest | None = None
        repairs = 0
        for attempt in range(max_repairs + 1):
            try:
                req = SimulationRequest.model_validate(raw_dict)
                log.append(f"Layer 1-2: Schema & connectivity invariants passed (attempt {attempt + 1}).")
                break
            except ValidationError as err:
                compact_err = _format_compact_validation_errors(err)
                log.append(
                    f"Layer 1-2 validation failure #{attempt + 1}: caught {len(err.errors())} Pydantic invariant errors."
                )
                if attempt < max_repairs and self.llm.can_query:
                    repairs += 1
                    messages.append(
                        {
                            "role": "assistant",
                            "content": json.dumps(raw_dict, separators=(",", ":"), ensure_ascii=False),
                        }
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"{compact_err}\n"
                                "Fix ALL listed errors while preserving valid user constraints. "
                                "Return ONLY the corrected JSON object."
                            ),
                        }
                    )
                    raw_dict = self.llm.chat_messages_json(messages)
                    log.append(f"Layer 1-2 repair #{repairs}: LLM self-repair response received.")
                else:
                    if allow_rule_fallback and not used_rule_parser:
                        raw_dict = _deterministic_nl_parse(prompt)
                        used_rule_parser = True
                        try:
                            req = SimulationRequest.model_validate(raw_dict)
                            log.append("Layer 1-2: Explicit rule parser fallback passed validation.")
                        except ValidationError:
                            req = None
                    break

        if req is None:
            return NLCompileResult(
                request=None,
                repair_rounds=repairs,
                guardrail_log=log,
                smoke_sim_ok=False if pool is not None else None,
                source="failed",
                validation_passed=False,
            )

        smoke_ok: bool | None = None
        if pool is not None:
            res = pool.run(req)
            smoke_ok = res.status == "ok" and res.total_transactions > 0
            log.append(
                f"Layer 3: SystemC AT smoke test {'PASSED' if smoke_ok else 'FAILED'} "
                f"({res.total_transactions} bursts, {res.system_throughput_gbps:.2f} GB/s)."
            )

        src: Literal["llm", "llm_repaired", "rule_parser", "failed"]
        if used_rule_parser:
            src = "rule_parser"
        elif repairs > 0:
            src = "llm_repaired"
        else:
            src = "llm"

        return NLCompileResult(
            request=req,
            repair_rounds=repairs,
            guardrail_log=log,
            smoke_sim_ok=smoke_ok,
            source=src,
            validation_passed=True,
        )
