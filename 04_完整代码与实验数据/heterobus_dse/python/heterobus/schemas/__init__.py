"""Schema package exports and JSON Schema export utility."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from .architecture import ArchitectureSpec, BridgeConfig, CimMacroConfig, MasterConfig, SlaveConfig
from .mapping import MappingSpec, SimulationOptions, SimulationRequest
from .result import MasterMetrics, SimulationResult, TxDetail
from .workload import TaskNode, WorkloadSpec


def export_json_schemas(output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    models: dict[str, type[BaseModel]] = {
        "architecture.schema.json": ArchitectureSpec,
        "workload.schema.json": WorkloadSpec,
        "mapping.schema.json": MappingSpec,
        "sim_result.schema.json": SimulationResult,
    }
    written: list[Path] = []
    for filename, model_cls in models.items():
        path = output_dir / filename
        path.write_text(
            json.dumps(model_cls.model_json_schema(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written.append(path)
    return written


__all__ = [
    "ArchitectureSpec",
    "BridgeConfig",
    "CimMacroConfig",
    "MasterConfig",
    "SlaveConfig",
    "MappingSpec",
    "SimulationOptions",
    "SimulationRequest",
    "MasterMetrics",
    "SimulationResult",
    "TxDetail",
    "TaskNode",
    "WorkloadSpec",
    "export_json_schemas",
]
