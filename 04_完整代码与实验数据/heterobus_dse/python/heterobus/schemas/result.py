"""Pydantic v2 simulation result schema matching C++ heterobus_sc_worker JSON output."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ResultStatus = Literal["ok", "error", "deadlock", "timeout", "crashed"]


class TxDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    master_id: str
    slave_id: str
    op: str
    addr: int
    bytes: int
    beats: int
    issue_ps: int
    complete_ps: int
    latency_ps: int
    contention_ps: int
    target_ps: int
    bridge_ps: int
    mem_queue_ps: int = 0
    resp_wait_ps: int = 0


class MasterMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    master_id: str
    kind: str
    transactions: int
    total_bytes: int
    throughput_gbps: float
    avg_latency_ns: float
    p50_latency_ns: float
    p95_latency_ns: float
    p99_latency_ns: float
    max_latency_ns: float
    compute_time_ps: int
    transfer_time_ps: int
    contention_time_ps: int
    outstanding_stall_ps: int
    arb_wait_time_ps: int = 0
    bus_xfer_time_ps: int = 0
    memory_time_ps: int = 0
    resp_wait_time_ps: int = 0
    active_window_ps: int = 0
    idle_time_ps: int = 0
    rho_compute: float
    rho_transfer: float
    rho_contention: float
    rho_outstanding_stall: float
    rho_arb_wait: float = 0.0
    rho_bus_xfer: float = 0.0
    rho_memory: float = 0.0
    rho_resp_wait: float = 0.0


class SimulationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 2
    status: ResultStatus = "ok"
    error_message: str = ""
    tlm_mode: str = "TLM_AT"
    total_sim_time_ps: int = 0
    wall_time_ms: float = 0.0
    total_transactions: int = 0
    total_bytes: int = 0
    system_throughput_gbps: float = 0.0
    bus_utilization: float = 0.0
    bridge_pack_cycles: int = 0
    tdma_wasted_cycles: int = 0
    dram_row_hits: int = 0
    dram_row_conflicts: int = 0
    address_errors: int = 0
    cim_weight_reload_bytes: int = 0
    cim_weight_reload_ratio: float = 0.0
    jains_fairness_index: float = 1.0
    masters: dict[str, MasterMetrics] = Field(default_factory=dict)
    tx_records: list[TxDetail] = Field(default_factory=list)
