"""Pydantic v2 mapping and simulation request/options schema."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field, model_validator

from .architecture import ArchitectureSpec
from .workload import WorkloadSpec


class MappingSpec(BaseModel):
    master_overrides: dict[str, str] = Field(default_factory=dict)
    slave_overrides: dict[str, str] = Field(default_factory=dict)


class SimulationOptions(BaseModel):
    trace_json_path: str = ""
    vcd_path: str = ""
    quantum_ns: Annotated[float, Field(gt=0.0, le=100000.0)] = 50.0
    record_tx_details: bool = False
    max_tx_details: Annotated[int, Field(ge=0, le=10000)] = 256


class SimulationRequest(BaseModel):
    architecture: ArchitectureSpec
    workload: WorkloadSpec
    mapping: MappingSpec = Field(default_factory=MappingSpec)
    options: SimulationOptions = Field(default_factory=SimulationOptions)

    @model_validator(mode="after")
    def _validate_connectivity(self) -> SimulationRequest:
        m_ids = {m.id for m in self.architecture.masters}
        s_map = {s.id: s for s in self.architecture.slaves}
        for t in self.workload.tasks:
            eff_m = self.mapping.master_overrides.get(t.master_id, t.master_id)
            eff_s = self.mapping.slave_overrides.get(t.slave_id, t.slave_id)
            if eff_m not in m_ids:
                raise ValueError(f"Task '{t.id}' references unknown master '{eff_m}'.")
            if eff_s not in s_map:
                raise ValueError(f"Task '{t.id}' references unknown slave '{eff_s}'.")
            slave = s_map[eff_s]
            end_addr = t.base_addr + t.total_bytes
            if t.base_addr < slave.base_addr or end_addr > slave.base_addr + slave.size_bytes:
                raise ValueError(
                    f"Task '{t.id}' range [{t.base_addr}, {end_addr}) exceeds slave '{eff_s}' "
                    f"[{slave.base_addr}, {slave.base_addr + slave.size_bytes})."
                )
        return self
