"""Pydantic v2 mapping and simulation request/options schema."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .architecture import ArchitectureSpec
from .workload import WorkloadSpec


def _validate_output_path(value: str, required_ext: str, label: str) -> str:
    if not value:
        return value
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise ValueError(f"{label} contains invalid control characters.")
    p = Path(value)
    if ".." in p.parts:
        raise ValueError(f"{label} must not contain '..' traversal segments.")
    if p.suffix.lower() != required_ext:
        raise ValueError(f"{label} must end with '{required_ext}'.")
    if p.is_symlink():
        raise ValueError(f"{label} must not target a symlink.")
    return value


class MappingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    master_overrides: dict[str, str] = Field(default_factory=dict)
    slave_overrides: dict[str, str] = Field(default_factory=dict)


class SimulationOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_json_path: str = ""
    vcd_path: str = ""
    quantum_ns: Annotated[float, Field(gt=0.0, le=100000.0)] = 50.0
    record_tx_details: bool = False
    max_tx_details: Annotated[int, Field(ge=0, le=10000)] = 256

    @field_validator("trace_json_path")
    @classmethod
    def _check_trace_path(cls, value: str) -> str:
        return _validate_output_path(value, ".json", "trace_json_path")

    @field_validator("vcd_path")
    @classmethod
    def _check_vcd_path(cls, value: str) -> str:
        return _validate_output_path(value, ".vcd", "vcd_path")


class SimulationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 2
    architecture: ArchitectureSpec
    workload: WorkloadSpec
    mapping: MappingSpec = Field(default_factory=MappingSpec)
    options: SimulationOptions = Field(default_factory=SimulationOptions)

    @model_validator(mode="after")
    def _validate_connectivity(self) -> SimulationRequest:
        if self.schema_version != 2:
            raise ValueError(f"Unsupported schema_version={self.schema_version}; expected 2.")
        m_ids = {m.id for m in self.architecture.masters}
        s_map = {s.id: s for s in self.architecture.slaves}
        seen_by_master: dict[str, set[str]] = {}
        task_master: dict[str, str] = {}
        local_masters = set(self.architecture.bridge.local_masters)
        local_slaves = set(self.architecture.bridge.local_slaves)
        for src_m, dst_m in self.mapping.master_overrides.items():
            if dst_m not in m_ids:
                raise ValueError(f"master_overrides maps '{src_m}' to unknown master '{dst_m}'.")
        for src_s, dst_s in self.mapping.slave_overrides.items():
            if dst_s not in s_map:
                raise ValueError(f"slave_overrides maps '{src_s}' to unknown slave '{dst_s}'.")
        for t in self.workload.tasks:
            eff_m = self.mapping.master_overrides.get(t.master_id, t.master_id)
            eff_s = self.mapping.slave_overrides.get(t.slave_id, t.slave_id)
            if eff_m not in m_ids:
                raise ValueError(f"Task '{t.id}' references unknown master '{eff_m}'.")
            if eff_s not in s_map:
                raise ValueError(f"Task '{t.id}' references unknown slave '{eff_s}'.")
            if (
                self.architecture.topology == "hierarchical_bus"
                and local_masters
                and eff_m not in local_masters
                and eff_s in local_slaves
            ):
                raise ValueError(
                    f"Backbone master '{eff_m}' cannot target local slave '{eff_s}' "
                    "without a reverse bridge path."
                )
            slave = s_map[eff_s]
            eff_base = t.base_addr
            if t.slave_id in self.mapping.slave_overrides and t.slave_id in s_map:
                orig_slave = s_map[t.slave_id]
                if orig_slave.base_addr <= t.base_addr < orig_slave.base_addr + orig_slave.size_bytes:
                    offset = t.base_addr - orig_slave.base_addr
                    if offset < slave.size_bytes:
                        eff_base = slave.base_addr + offset
            end_addr = eff_base + t.total_bytes
            if eff_base < slave.base_addr or end_addr > slave.base_addr + slave.size_bytes:
                raise ValueError(
                    f"Task '{t.id}' range [{eff_base}, {end_addr}) exceeds slave '{eff_s}' "
                    f"[{slave.base_addr}, {slave.base_addr + slave.size_bytes})."
                )
            task_master[t.id] = eff_m
            seen_by_master.setdefault(eff_m, set()).add(t.id)

        # Prevent silent intra-master reverse dependency deadlock at schema level
        idx_pos = {t.id: idx for idx, t in enumerate(self.workload.tasks)}
        for t in self.workload.tasks:
            eff_m = task_master[t.id]
            for dep in t.deps:
                if task_master.get(dep) == eff_m and idx_pos[dep] > idx_pos[t.id]:
                    raise ValueError(
                        f"Task '{t.id}' on master '{eff_m}' depends on later task '{dep}' on the same master."
                    )
        return self
