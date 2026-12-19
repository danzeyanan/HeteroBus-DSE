"""Normalized Hardware Cost Proxy (dimensionless unless calibrated via YAML)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import yaml

from heterobus.schemas.architecture import ArchitectureSpec


@dataclass(frozen=True)
class CostWeights:
    topology_shared: float = 1.0
    topology_hierarchical: float = 1.45
    topology_crossbar: float = 2.60
    width_ref_bits: float = 128.0
    freq_ref_mhz: float = 1000.0
    freq_exponent: float = 1.4
    fifo_kbit_weight: float = 0.015
    split_rw_multiplier: float = 1.25
    cim_mb_weight: float = 1.2
    unit_label: str = "Normalized Hardware Cost Proxy"


def load_cost_weights(yaml_path: Path | None = None) -> CostWeights:
    if yaml_path is None or not yaml_path.exists():
        return CostWeights()
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    weights = CostWeights(
        topology_shared=float(raw.get("topology_shared", 1.0)),
        topology_hierarchical=float(raw.get("topology_hierarchical", 1.45)),
        topology_crossbar=float(raw.get("topology_crossbar", 2.60)),
        width_ref_bits=float(raw.get("width_ref_bits", 128.0)),
        freq_ref_mhz=float(raw.get("freq_ref_mhz", 1000.0)),
        freq_exponent=float(raw.get("freq_exponent", 1.4)),
        fifo_kbit_weight=float(raw.get("fifo_kbit_weight", 0.015)),
        split_rw_multiplier=float(raw.get("split_rw_multiplier", 1.25)),
        cim_mb_weight=float(raw.get("cim_mb_weight", 1.2)),
        unit_label=str(raw.get("unit_label", "Normalized Hardware Cost Proxy")),
    )
    if not math.isfinite(weights.width_ref_bits) or weights.width_ref_bits <= 0.0:
        raise ValueError("cost_weights.width_ref_bits must be finite and > 0")
    if not math.isfinite(weights.freq_ref_mhz) or weights.freq_ref_mhz <= 0.0:
        raise ValueError("cost_weights.freq_ref_mhz must be finite and > 0")
    if not math.isfinite(weights.freq_exponent) or weights.freq_exponent < 0.0:
        raise ValueError("cost_weights.freq_exponent must be finite and >= 0")
    return weights


def compute_normalized_cost(
    arch: ArchitectureSpec,
    weights: CostWeights | None = None,
) -> tuple[float, dict[str, float]]:
    """Compute dimensionless Normalized Hardware Cost Proxy and component breakdown."""
    w = weights or CostWeights()
    n_m = len(arch.masters)
    n_s = len(arch.slaves)

    if arch.topology == "shared_bus":
        topo_factor = w.topology_shared * (n_m + n_s) / 4.0
    elif arch.topology == "hierarchical_bus":
        topo_factor = w.topology_hierarchical * (n_m + n_s + 1.0) / 4.0
    else:
        topo_factor = w.topology_crossbar * (n_m * n_s) / 4.0

    width_scale = arch.bus_width_bits / w.width_ref_bits
    rw_scale = w.split_rw_multiplier if arch.split_rw_channels else 1.0
    freq_scale = (arch.bus_freq_mhz / w.freq_ref_mhz) ** w.freq_exponent

    wiring_cost = topo_factor * width_scale * rw_scale * freq_scale

    # Ingress FIFO + bridge buffer SRAM bits
    fifo_bits = n_m * arch.ingress_fifo_depth * arch.bus_width_bits * (2 if arch.split_rw_channels else 1)
    if arch.topology == "hierarchical_bus":
        fifo_bits += 16 * max(arch.bus_width_bits, arch.bridge.local_width_bits)
    fifo_cost = (fifo_bits / 1024.0) * w.fifo_kbit_weight

    # CIM macro array capacity cost
    cim_bytes = sum(
        m.cim_macro.total_weight_capacity_bytes
        for m in arch.masters
        if m.kind == "CIM" and m.cim_macro is not None
    )
    cim_cost = (cim_bytes / (1024.0 * 1024.0)) * w.cim_mb_weight

    total = round(wiring_cost + fifo_cost + cim_cost, 4)
    return total, {
        "wiring_and_logic": round(wiring_cost, 4),
        "fifo_sram": round(fifo_cost, 4),
        "cim_array": round(cim_cost, 4),
        "total": total,
    }
