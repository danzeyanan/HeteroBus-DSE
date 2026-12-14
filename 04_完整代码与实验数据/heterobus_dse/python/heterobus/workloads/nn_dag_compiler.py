"""Real Neural Network Layer Table -> Heterogeneous AXI4 DAG Compiler with CIM Weight Tiling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import yaml

from heterobus.schemas.architecture import ArchitectureSpec, CimMacroConfig
from heterobus.schemas.workload import TaskNode, TaskTagKind, WorkloadSpec


@dataclass(frozen=True)
class NNLayerEntry:
    name: str
    op_type: str  # "conv2d" | "linear" | "rmsnorm" | "softmax" | "pool" | "ctrl"
    target_kind: str  # "CIM" | "VPU" | "CPU"
    weight_bytes: int
    input_bytes: int
    output_bytes: int
    macs: int
    slave_weight: str = "DRAM"
    slave_act: str = "SRAM"
    reuse_steps: int = 8


def load_nn_layers(yaml_path: Path) -> tuple[str, list[NNLayerEntry]]:
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    name = str(raw["name"])
    default_reuse = int(raw.get("reuse_steps", 8))
    layers: list[NNLayerEntry] = []
    for item in raw["layers"]:
        layers.append(
            NNLayerEntry(
                name=str(item["name"]),
                op_type=str(item["op_type"]),
                target_kind=str(item["target_kind"]),
                weight_bytes=int(item.get("weight_bytes", 0)),
                input_bytes=int(item.get("input_bytes", 0)),
                output_bytes=int(item.get("output_bytes", 0)),
                macs=int(item.get("macs", 0)),
                slave_weight=str(item.get("slave_weight", "DRAM")),
                slave_act=str(item.get("slave_act", "SRAM")),
                reuse_steps=int(item.get("reuse_steps", default_reuse)),
            )
        )
    return name, layers


def compile_nn_layers_to_dag(
    name: str,
    layers: list[NNLayerEntry],
    arch: ArchitectureSpec,
    compute_scale: float = 1.0,
    max_layers: int | None = None,
    reuse_steps: int | None = None,
) -> tuple[WorkloadSpec, dict[str, float]]:
    """Compile NN layers into an AXI4 task DAG with physically faithful Weight-Stationary CIM Tiling.

    Weight-Stationary reuse semantics over ``steps`` reuse windows (e.g., batched tokens / windows):
    - When ``layer.weight_bytes <= cim_cap_bytes`` (fits on-chip): weights are loaded from DRAM
      **once** (cold-start load) and remain stationary on-chip across all ``steps`` reuse steps;
      subsequent steps stream only activations (input read + output write).
    - When ``layer.weight_bytes > cim_cap_bytes`` (capacity overflow, ``num_tiles > 1``): weights
      cannot stay resident simultaneously, so every reuse step must sweep all ``num_tiles`` weight
      chunks from DRAM (reloading ``tile_weight`` per tile per step), while each tile reads the
      corresponding input activation slice and writes back partial sums (``output_bytes``).
    """
    master_by_kind = {m.kind: m for m in arch.masters}
    slave_by_id = {s.id: s for s in arch.slaves}
    default_slave = arch.slaves[0]
    dram_slave = next((s for s in arch.slaves if s.kind == "BankedDRAM"), default_slave)
    sram_slave = next((s for s in arch.slaves if s.kind == "SimpleSRAM"), default_slave)

    cim_master = master_by_kind.get("CIM")
    cim_cfg: CimMacroConfig = (
        cim_master.cim_macro if (cim_master and cim_master.cim_macro) else CimMacroConfig()
    )
    cim_cap_bytes = cim_cfg.total_weight_capacity_bytes
    cim_ops_per_ns = cim_cfg.peak_ops_per_sec / 1e9

    tasks: list[TaskNode] = []
    prev_layer_done: list[str] = []
    total_weight_reload_bytes = 0
    total_workload_bytes = 0
    total_macs = 0
    total_tiles = 0

    selected = layers[:max_layers] if max_layers is not None else layers
    dram_cursor = dram_slave.base_addr
    sram_cursor = sram_slave.base_addr

    def _alloc(slave_id: str, size: int) -> tuple[str, int]:
        nonlocal dram_cursor, sram_cursor
        if slave_id in slave_by_id:
            sl = slave_by_id[slave_id]
        elif slave_id.upper() == "DRAM":
            sl = dram_slave
        else:
            sl = sram_slave
        if sl.id == dram_slave.id:
            if dram_cursor + size > sl.base_addr + sl.size_bytes:
                dram_cursor = sl.base_addr
            addr = dram_cursor
            dram_cursor += ((size + 63) // 64) * 64
            return sl.id, addr
        if sram_cursor + size > sl.base_addr + sl.size_bytes:
            sram_cursor = sl.base_addr
        addr = sram_cursor
        sram_cursor += ((size + 63) // 64) * 64
        return sl.id, addr

    for idx, layer in enumerate(selected):
        steps = max(1, reuse_steps if reuse_steps is not None else layer.reuse_steps)
        total_macs += layer.macs * steps
        eff_kind = layer.target_kind if layer.target_kind in master_by_kind else arch.masters[0].kind
        master = master_by_kind[eff_kind]

        if eff_kind == "CIM" and layer.weight_bytes > 0:
            # Capacity-constrained Weight-Stationary Tiling
            num_tiles = max(1, math.ceil(layer.weight_bytes / float(cim_cap_bytes)))
            total_tiles += num_tiles
            tile_compute_ns = max(
                10.0,
                (2.0 * (layer.macs / num_tiles) * steps / max(cim_ops_per_ns, 1e-6)) * compute_scale,
            )

            if num_tiles == 1:
                # Weight-Stationary HIT: load weights ONCE (cold-start), reuse across all `steps`
                # without off-chip weight reloading.
                w_bytes = layer.weight_bytes
                w_sid, w_addr = _alloc(layer.slave_weight, w_bytes)
                w_tid = f"L{idx}_{layer.name}_t0_wload_once"
                tasks.append(
                    TaskNode(
                        id=w_tid,
                        master_id=master.id,
                        slave_id=w_sid,
                        op="READ",
                        base_addr=w_addr,
                        total_bytes=w_bytes,
                        compute_time_ns=0.0,
                        qos=master.qos,
                        deps=list(prev_layer_done),
                        tag="cim_weight_reload",
                    )
                )
                total_weight_reload_bytes += w_bytes
                total_workload_bytes += w_bytes

                act_in_bytes = max(64, layer.input_bytes * steps)
                a_sid, a_addr = _alloc(layer.slave_act, act_in_bytes)
                a_tid = f"L{idx}_{layer.name}_t0_act_rd"
                tasks.append(
                    TaskNode(
                        id=a_tid,
                        master_id=master.id,
                        slave_id=a_sid,
                        op="READ",
                        base_addr=a_addr,
                        total_bytes=act_in_bytes,
                        compute_time_ns=round(tile_compute_ns, 2),
                        qos=master.qos,
                        deps=[w_tid],
                        tag="cim_activation",
                    )
                )
                total_workload_bytes += act_in_bytes

                act_out_bytes = max(64, layer.output_bytes * steps)
                o_sid, o_addr = _alloc(layer.slave_act, act_out_bytes)
                o_tid = f"L{idx}_{layer.name}_t0_out_wr"
                tasks.append(
                    TaskNode(
                        id=o_tid,
                        master_id=master.id,
                        slave_id=o_sid,
                        op="WRITE",
                        base_addr=o_addr,
                        total_bytes=act_out_bytes,
                        compute_time_ns=0.0,
                        qos=master.qos,
                        deps=[a_tid],
                        tag="cim_activation",
                    )
                )
                total_workload_bytes += act_out_bytes
                prev_layer_done = [o_tid]
            else:
                # Weight-Stationary CAPACITY OVERFLOW (Partial-Stationarity Pinning):
                # Up to `cim_cap_bytes` remains pinned on-chip (loaded once); the overflowing
                # weight portion `max(0, weight_bytes - cim_cap_bytes)` is evicted and reloaded
                # from DRAM on every reuse step (`steps` times), distributed across `num_tiles`.
                resident_w = min(layer.weight_bytes, cim_cap_bytes)
                overflow_w = max(0, layer.weight_bytes - cim_cap_bytes)
                layer_total_w_reload = resident_w + steps * overflow_w
                tile_w_reload_bytes = max(64, math.ceil(layer_total_w_reload / num_tiles))
                # Output-channel tiling: each tile reads input activation slice & writes its output slice
                tile_in_bytes = max(64, math.ceil((layer.input_bytes * steps) / num_tiles))
                tile_out_bytes = max(64, math.ceil((layer.output_bytes * steps) / num_tiles))
                layer_tail: list[str] = []
                prev_tile_id: list[str] = list(prev_layer_done)
                for t_idx in range(num_tiles):
                    w_sid, w_addr = _alloc(layer.slave_weight, tile_w_reload_bytes)
                    w_tid = f"L{idx}_{layer.name}_t{t_idx}_wload"
                    tasks.append(
                        TaskNode(
                            id=w_tid,
                            master_id=master.id,
                            slave_id=w_sid,
                            op="READ",
                            base_addr=w_addr,
                            total_bytes=tile_w_reload_bytes,
                            compute_time_ns=0.0,
                            qos=master.qos,
                            deps=prev_tile_id,
                            tag="cim_weight_reload",
                        )
                    )
                    total_weight_reload_bytes += tile_w_reload_bytes
                    total_workload_bytes += tile_w_reload_bytes

                    a_sid, a_addr = _alloc(layer.slave_act, tile_in_bytes)
                    a_tid = f"L{idx}_{layer.name}_t{t_idx}_act_rd"
                    tasks.append(
                        TaskNode(
                            id=a_tid,
                            master_id=master.id,
                            slave_id=a_sid,
                            op="READ",
                            base_addr=a_addr,
                            total_bytes=tile_in_bytes,
                            compute_time_ns=round(tile_compute_ns, 2),
                            qos=master.qos,
                            deps=[w_tid],
                            tag="cim_activation",
                        )
                    )
                    total_workload_bytes += tile_in_bytes

                    o_sid, o_addr = _alloc(layer.slave_act, tile_out_bytes)
                    o_tid = f"L{idx}_{layer.name}_t{t_idx}_out_wr"
                    tasks.append(
                        TaskNode(
                            id=o_tid,
                            master_id=master.id,
                            slave_id=o_sid,
                            op="WRITE",
                            base_addr=o_addr,
                            total_bytes=tile_out_bytes,
                            compute_time_ns=0.0,
                            qos=master.qos,
                            deps=[a_tid],
                            tag="cim_activation",
                        )
                    )
                    total_workload_bytes += tile_out_bytes
                    prev_tile_id = [o_tid]
                    layer_tail = [o_tid]
                prev_layer_done = layer_tail
        else:
            # VPU or CPU task scaled over the same `steps` reuse window
            in_bytes = max(64, layer.input_bytes * steps)
            out_bytes = max(64, layer.output_bytes * steps)
            vpu_ops_per_ns = max(1.0, (32.0 * arch.bus_freq_mhz) / 1000.0)
            comp_ns = (
                max(5.0, (2.0 * layer.macs * steps / vpu_ops_per_ns) * compute_scale)
                if layer.macs > 0
                else 20.0 * steps * compute_scale
            )
            tag: TaskTagKind = "vpu_stream" if eff_kind == "VPU" else "cpu_ctrl"
            r_sid, r_addr = _alloc(layer.slave_act, in_bytes)
            r_tid = f"L{idx}_{layer.name}_rd"
            tasks.append(
                TaskNode(
                    id=r_tid,
                    master_id=master.id,
                    slave_id=r_sid,
                    op="READ",
                    base_addr=r_addr,
                    total_bytes=in_bytes,
                    compute_time_ns=round(comp_ns, 2),
                    qos=master.qos,
                    deps=list(prev_layer_done),
                    tag=tag,
                )
            )
            total_workload_bytes += in_bytes

            w_sid, w_addr = _alloc(layer.slave_act, out_bytes)
            w_tid = f"L{idx}_{layer.name}_wr"
            tasks.append(
                TaskNode(
                    id=w_tid,
                    master_id=master.id,
                    slave_id=w_sid,
                    op="WRITE",
                    base_addr=w_addr,
                    total_bytes=out_bytes,
                    compute_time_ns=0.0,
                    qos=master.qos,
                    deps=[r_tid],
                    tag=tag,
                )
            )
            total_workload_bytes += out_bytes
            prev_layer_done = [w_tid]

    # Add concurrent CPU control/interrupt traffic if CPU is present
    if "CPU" in master_by_kind and not any(t.master_id == master_by_kind["CPU"].id for t in tasks):
        cpu_m = master_by_kind["CPU"]
        for c_idx in range(min(12, max(4, len(selected)))):
            c_sid, c_addr = _alloc(sram_slave.id, 64)
            tasks.append(
                TaskNode(
                    id=f"cpu_irq_{c_idx}",
                    master_id=cpu_m.id,
                    slave_id=c_sid,
                    op="READ" if c_idx % 2 == 0 else "WRITE",
                    base_addr=c_addr,
                    total_bytes=64,
                    compute_time_ns=40.0 * compute_scale,
                    qos=15,
                    deps=[f"cpu_irq_{c_idx - 1}"] if c_idx > 0 else [],
                    tag="cpu_ctrl",
                )
            )
            total_workload_bytes += 64

    summary = {
        "cim_capacity_bytes": float(cim_cap_bytes),
        "total_tiles": float(total_tiles),
        "total_weight_reload_bytes": float(total_weight_reload_bytes),
        "total_workload_bytes": float(total_workload_bytes),
        "weight_reload_ratio": float(total_weight_reload_bytes) / max(float(total_workload_bytes), 1.0),
        "total_ops": float(2 * total_macs),
    }
    return WorkloadSpec(name=name, description=f"Compiled NN DAG ({name})", tasks=tasks), summary
