"""Pydantic v2 workload DAG and transaction specification."""

from __future__ import annotations

from collections import deque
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
        # Iterative Kahn topological sort avoids RecursionError on deep DAGs.
        indegree: dict[str, int] = {tid: 0 for tid in ids}
        dependents: dict[str, list[str]] = {tid: [] for tid in ids}
        for t in self.tasks:
            for d in t.deps:
                if d not in ids:
                    raise ValueError(f"Task '{t.id}' depends on unknown task '{d}'.")
                indegree[t.id] += 1
                dependents[d].append(t.id)
        ready = deque(tid for tid, deg in indegree.items() if deg == 0)
        visited = 0
        while ready:
            cur = ready.popleft()
            visited += 1
            for nxt in dependents[cur]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    ready.append(nxt)
        if visited != len(ids):
            cycle_nodes = sorted(tid for tid, deg in indegree.items() if deg > 0)
            raise ValueError(f"Cycle detected in WorkloadSpec DAG involving {cycle_nodes[:5]}.")
        return self
