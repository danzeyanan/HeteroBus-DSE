"""Analytical package exports."""

from .axi_formulas import (
    Axi4Burst,
    analytical_feasibility_upper_bound,
    clk_period_ps,
    littles_law_min_outstanding,
    slave_zero_contention_latency_ps,
    split_axi4_bursts,
    zero_contention_burst_latency_ps,
    zero_contention_transfer_latency_ps,
)
from .cost_proxy import CostWeights, compute_normalized_cost, load_cost_weights
from .roofline_gables import GablesPoint, compute_gables_ridge

__all__ = [
    "Axi4Burst",
    "analytical_feasibility_upper_bound",
    "clk_period_ps",
    "littles_law_min_outstanding",
    "slave_zero_contention_latency_ps",
    "split_axi4_bursts",
    "zero_contention_burst_latency_ps",
    "zero_contention_transfer_latency_ps",
    "CostWeights",
    "compute_normalized_cost",
    "load_cost_weights",
    "GablesPoint",
    "compute_gables_ridge",
]
