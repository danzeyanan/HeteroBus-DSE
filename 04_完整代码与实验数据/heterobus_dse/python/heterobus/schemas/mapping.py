"""Pydantic v2 mapping and simulation request/options schema."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .architecture import ArchitectureSpec
from .workload import WorkloadSpec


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
