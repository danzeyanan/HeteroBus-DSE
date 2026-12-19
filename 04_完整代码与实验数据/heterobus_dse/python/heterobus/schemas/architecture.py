"""Pydantic v2 hardware architecture schema with physical invariant guards."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

TopologyKind = Literal["shared_bus", "crossbar", "hierarchical_bus"]
TlmModeKind = Literal["TLM_AT", "TLM_LT"]
ArbiterKind = Literal["FP", "RR", "WRR", "DRR", "TDMA", "AXI4_QOS"]
MasterKind = Literal["CPU", "VPU", "CIM"]
SlaveKind = Literal["SimpleSRAM", "BankedDRAM"]
PagePolicyKind = Literal["open_page", "closed_page"]


class CimMacroConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    array_rows: Annotated[int, Field(ge=32, le=4096)] = 256
    array_cols: Annotated[int, Field(ge=32, le=4096)] = 256
    weight_bits: Literal[1, 2, 4, 8] = 8
    act_bits: Literal[4, 8, 16] = 8
    adc_cycles_per_step: Annotated[int, Field(ge=1, le=32)] = 2
    num_macros: Annotated[int, Field(ge=1, le=64)] = 4
    macro_freq_mhz: Annotated[float, Field(gt=10.0, le=2000.0)] = 500.0

    @property
    def total_weight_capacity_bytes(self) -> int:
        return (self.array_rows * self.array_cols * self.weight_bits * self.num_macros) // 8

    @property
    def peak_ops_per_sec(self) -> float:
        # 2 ops (MAC) per cell per bit-serial step cycle
        macs = self.array_rows * self.array_cols * self.num_macros
        cycles_per_mac_pass = self.act_bits * self.adc_cycles_per_step
        return (2.0 * macs * self.macro_freq_mhz * 1e6) / float(cycles_per_mac_pass)


class MasterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    kind: MasterKind
    priority: Annotated[int, Field(ge=0, le=15)] = 1
    weight: Annotated[int, Field(ge=1, le=64)] = 1
    qos: Annotated[int, Field(ge=0, le=15)] = 4
    tdma_slot_cycles: Annotated[int, Field(ge=1, le=1024)] = 8
    max_outstanding: Annotated[int, Field(ge=1, le=64)] = 4
    prefetch_depth: Annotated[int, Field(ge=0, le=8)] = 0
    cim_macro: CimMacroConfig | None = None

    @model_validator(mode="after")
    def _ensure_cim_macro(self) -> MasterConfig:
        if self.kind == "CIM" and self.cim_macro is None:
            self.cim_macro = CimMacroConfig()
        return self


class SlaveConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    kind: SlaveKind = "SimpleSRAM"
    base_addr: Annotated[int, Field(ge=0)] = 0
    size_bytes: Annotated[int, Field(ge=4096)] = 64 * 1024 * 1024
    read_latency_ns: Annotated[float, Field(ge=0.0, le=10000.0)] = 10.0
    write_latency_ns: Annotated[float, Field(ge=0.0, le=10000.0)] = 10.0
    num_banks: Annotated[int, Field(ge=1, le=64)] = 8
    row_size_bytes: Annotated[int, Field(ge=256, le=65536)] = 4096
    page_policy: PagePolicyKind = "open_page"
    t_rp_ns: Annotated[float, Field(ge=0.0, le=200.0)] = 14.0
    t_rcd_ns: Annotated[float, Field(ge=0.0, le=200.0)] = 14.0
    t_cas_ns: Annotated[float, Field(ge=0.0, le=200.0)] = 14.0
    port_width_bits: Annotated[int, Field(ge=32, le=1024)] = 128
    mem_freq_mhz: Annotated[float, Field(ge=50.0, le=3000.0)] = 1000.0
    num_ports: Annotated[int, Field(ge=1, le=4)] = 1

    @model_validator(mode="after")
    def _validate_port_width(self) -> SlaveConfig:
        if self.port_width_bits % 8 != 0:
            raise ValueError(f"port_width_bits must be a multiple of 8, got {self.port_width_bits}")
        return self


class BridgeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    local_width_bits: Literal[32, 64, 128, 256, 512] = 64
    local_freq_mhz: Annotated[float, Field(ge=50.0, le=3000.0)] = 400.0
    cdc_sync_cycles: Annotated[int, Field(ge=1, le=16)] = 2
    store_and_forward: bool = True
    fifo_depth: Annotated[int, Field(ge=1, le=64)] = 8
    local_masters: list[str] = Field(default_factory=lambda: ["CPU"])
    local_slaves: list[str] = Field(default_factory=list)


class ArchitectureSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 2
    topology: TopologyKind = "shared_bus"
    tlm_mode: TlmModeKind = "TLM_AT"
    bus_width_bits: Literal[32, 64, 128, 256, 512] = 128
    bus_freq_mhz: Annotated[float, Field(ge=50.0, le=3000.0)] = 1000.0
    split_rw_channels: bool = True
    arbiter: ArbiterKind = "RR"
    arbiter_quantum_bytes: Annotated[int, Field(ge=16, le=8192)] = 256
    arbiter_aging_cycles: Annotated[int, Field(ge=1, le=4096)] = 32
    ingress_fifo_depth: Annotated[int, Field(ge=1, le=128)] = 8
    c_arb_cycles: Annotated[int, Field(ge=0, le=16)] = 1
    c_addr_cycles: Annotated[int, Field(ge=1, le=16)] = 1
    c_bresp_cycles: Annotated[int, Field(ge=1, le=16)] = 1
    max_burst_beats: Annotated[int, Field(ge=1, le=256)] = 16
    bridge: BridgeConfig = Field(default_factory=BridgeConfig)
    masters: list[MasterConfig] = Field(min_length=1)
    slaves: list[SlaveConfig] = Field(min_length=1)

    @property
    def clk_period_ps(self) -> int:
        return round(1_000_000.0 / self.bus_freq_mhz)

    @property
    def beat_bytes(self) -> int:
        return self.bus_width_bits // 8

    @property
    def peak_bw_gbps(self) -> float:
        # GB/s = beat_bytes * freq_mhz / 1000
        return (self.beat_bytes * self.bus_freq_mhz) / 1000.0

    @model_validator(mode="after")
    def _validate_invariants(self) -> ArchitectureSpec:
        if self.schema_version != 2:
            raise ValueError(f"Unsupported architecture schema_version={self.schema_version}; expected 2.")
        m_ids = [m.id for m in self.masters]
        if len(m_ids) != len(set(m_ids)):
            raise ValueError("Duplicate master IDs detected in ArchitectureSpec.")
        s_ids = [s.id for s in self.slaves]
        if len(s_ids) != len(set(s_ids)):
            raise ValueError("Duplicate slave IDs detected in ArchitectureSpec.")
        # Check non-overlapping slave address ranges
        ranges = sorted((s.base_addr, s.base_addr + s.size_bytes, s.id) for s in self.slaves)
        for i in range(len(ranges) - 1):
            if ranges[i][1] > ranges[i + 1][0]:
                raise ValueError(
                    f"Overlapping slave address maps: {ranges[i][2]} and {ranges[i + 1][2]}"
                )
        if self.topology == "hierarchical_bus":
            unknown = [m for m in self.bridge.local_masters if m not in m_ids]
            if unknown:
                raise ValueError(f"Bridge local_masters not in masters list: {unknown}")
            unknown_s = [s for s in self.bridge.local_slaves if s not in s_ids]
            if unknown_s:
                raise ValueError(f"Bridge local_slaves not in slaves list: {unknown_s}")
            if not self.bridge.local_masters and self.bridge.local_slaves:
                raise ValueError("hierarchical_bus defines local_slaves without local_masters.")
        return self
