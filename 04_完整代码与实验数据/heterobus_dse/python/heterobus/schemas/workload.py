"""Pydantic v2 workload DAG and transaction specification."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

OpKind = Literal["READ", "WRITE"]
TaskTagKind = Literal["normal", "cim_weight_reload", "cim_activation", "vpu_stream", "cpu_ctrl"]


class TaskNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    master_id: str = Field(min_length=1)
    slave_id: str = Field(min_length=1)
    op: OpKind = "READ"
    base_addr: Annotated[int, Field(ge=0)] = 0
    total_bytes: Annotated[int, Field(ge=1, le=64 * 1024 * 1024)] = 256
    compute_time_ns: Annotated[float, Field(ge=0.0, le=1e8)] = 0.0
    qos: Annotated[int, Field(ge=0, le=15)] | None = None
    deps: list[str] = Field(default_factory=list)
    tag: TaskTagKind = "normal"


class WorkloadSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str = ""
    tasks: list[TaskNode] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_dag(self) -> WorkloadSpec:
        ids = {t.id for t in self.tasks}
        if len(ids) != len(self.tasks):
            raise ValueError("Duplicate task IDs in WorkloadSpec.")
        adj: dict[str, list[str]] = {}
        for t in self.tasks:
            for d in t.deps:
                if d not in ids:
                    raise ValueError(f"Task '{t.id}' depends on unknown task '{d}'.")
            adj[t.id] = list(t.deps)

        # Cycle detection via 3-color DFS
        state: dict[str, int] = {}

        def dfs(node: str) -> None:
            state[node] = 1
            for nxt in adj[node]:
                st = state.get(nxt, 0)
                if st == 1:
                    raise ValueError(f"Cycle detected in WorkloadSpec DAG involving '{nxt}'.")
                if st == 0:
                    dfs(nxt)
            state[node] = 2

        for tid in ids:
            if state.get(tid, 0) == 0:
                dfs(tid)
        return self
