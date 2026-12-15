"""Minimal SimPy Shared-Bus Reference Oracle facade delegating to the aligned SimPy reference bus."""

from __future__ import annotations

from heterobus.oracles.simpy_reference_bus import run_aligned_simpy_bus
from heterobus.schemas.mapping import SimulationRequest
from heterobus.schemas.result import SimulationResult


def run_minimal_simpy_bus(req: SimulationRequest) -> SimulationResult:
    """Semantically aligned SimPy shared-bus reference oracle."""
    return run_aligned_simpy_bus(req)
