"""NL2TemplateCompiler: Natural Language -> 3-Layer Verified Architecture + Workload Template."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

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
    "You are an expert SoC architect. Compile the user's natural-language heterogeneous SoC "
    "scenario into a valid HeteroBus-DSE v2 SimulationRequest JSON object containing "
    "'architecture' (topology, arbiter, bus_width_bits, bus_freq_mhz, masters, slaves) and "
    "'workload' (name, description, tasks with acyclic deps and valid master_id/slave_id). "
    "Return ONLY valid JSON."
)

NL2TEMPLATE_REPAIR_SYSTEM_PROMPT = (
    "You are an expert SoC architect repairing an invalid HeteroBus-DSE v2 SimulationRequest JSON. "
    "Fix ALL Pydantic ValidationError invariant violations (overlapping slave addresses, duplicate "
    "IDs, DAG cycles, invalid master/slave references, out-of-range parameters) while preserving "
    "the user's original intent. Return ONLY the corrected JSON object."
)


@dataclass(frozen=True)
class NLCompileResult:
    request: SimulationRequest
    repair_rounds: int
    guardrail_log: list[str]
    smoke_sim_ok: bool


def _deterministic_nl_parse(prompt: str) -> dict[str, Any]:
    """Deterministic offline NL parser extracting intent for offline CI & reproducible demos."""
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
        max_repairs: int = 3,
    ) -> NLCompileResult:
        log: list[str] = []
        raw_dict: dict[str, Any]
        if self.llm.can_query:
            try:
                raw_dict = self.llm.chat_json(NL2TEMPLATE_SYSTEM_PROMPT, prompt)
                log.append(f"Layer 0: Compiled via LLMClient (mode={self.llm.mode}).")
            except Exception as ex:
                raw_dict = _deterministic_nl_parse(prompt)
                log.append(f"Layer 0: LLM fallback ({ex}); used deterministic offline parser.")
        else:
            raw_dict = _deterministic_nl_parse(prompt)
            log.append("Layer 0: Compiled via deterministic offline NL parser (no API key).")

        req: SimulationRequest | None = None
        repairs = 0
        for attempt in range(max_repairs + 1):
            try:
                # Layer 1 & 2: Pydantic v2 Schema + DAG cycle + address/connectivity validation
                req = SimulationRequest.model_validate(raw_dict)
                log.append(f"Layer 1-2: Schema & connectivity invariants passed (attempt {attempt + 1}).")
                break
            except ValidationError as err:
                repairs += 1
                err_summary = err.json(indent=2)
                log.append(
                    f"Layer 1-2 repair #{repairs}: caught {len(err.errors())} Pydantic invariant errors."
                )
                if attempt < max_repairs and self.llm.can_query:
                    # Genuine self-repair: feed exact Pydantic ValidationError stack back to LLMClient
                    repair_prompt = (
                        f"Original user prompt:\n{prompt}\n\n"
                        f"Invalid JSON candidate:\n{json.dumps(raw_dict, ensure_ascii=False)}\n\n"
                        f"Pydantic ValidationError trace:\n{err_summary}\n\n"
                        "Return the corrected SimulationRequest JSON."
                    )
                    try:
                        raw_dict = self.llm.chat_json(NL2TEMPLATE_REPAIR_SYSTEM_PROMPT, repair_prompt)
                        log.append(f"Layer 1-2 repair #{repairs}: LLM self-repair response received.")
                        continue
                    except Exception as ex:
                        log.append(f"Layer 1-2 repair #{repairs}: LLM repair failed ({ex}); falling back.")
                raw_dict = _deterministic_nl_parse(prompt)

        assert req is not None
        smoke_ok = True
        if pool is not None:
            # Layer 3: Deadlock-free SystemC AT smoke simulation
            res = pool.run(req)
            smoke_ok = res.status == "ok" and res.total_transactions > 0
            log.append(
                f"Layer 3: SystemC AT smoke test {'PASSED' if smoke_ok else 'FAILED'} "
                f"({res.total_transactions} bursts, {res.system_throughput_gbps:.2f} GB/s)."
            )
        return NLCompileResult(
            request=req,
            repair_rounds=repairs,
            guardrail_log=log,
            smoke_sim_ok=smoke_ok,
        )
