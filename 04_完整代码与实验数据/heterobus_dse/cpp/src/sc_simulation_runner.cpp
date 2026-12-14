#include "heterobus/engine/sc_simulation_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <systemc>

#include "heterobus/initiators/hetero_initiator.hpp"
#include "heterobus/targets/memory_target.hpp"
#include "heterobus/tlm/axi4_extension.hpp"
#include "heterobus/topologies/interconnect.hpp"
#include "heterobus/trace/perfetto_exporter.hpp"

namespace heterobus {

namespace {

double percentile_ns(const std::vector<uint64_t>& sorted_ps, double q) {
    if (sorted_ps.empty()) return 0.0;
    size_t idx = static_cast<size_t>(q * static_cast<double>(sorted_ps.size() - 1));
    idx = std::min(idx, sorted_ps.size() - 1);
    return static_cast<double>(sorted_ps[idx]) / 1000.0;
}

}  // namespace

nlohmann::json run_systemc_simulation(const SimulationRequest& req) {
    auto wall_start = std::chrono::steady_clock::now();

    AxiPayloadPool pool;
    PerfettoExporter trace_exporter;
    PerfettoExporter* trace_ptr = req.options.trace_json_path.empty() ? nullptr : &trace_exporter;

    SharedDagState dag_state;
    dag_state.record_tx_details = req.options.record_tx_details;
    dag_state.max_tx_details = static_cast<size_t>(std::max(0, req.options.max_tx_details));

    std::vector<std::unique_ptr<sc_core::sc_event>> event_storage;
    event_storage.reserve(req.workload.tasks.size());
    for (const auto& t : req.workload.tasks) {
        dag_state.task_done[t.id] = false;
        auto ev = std::make_unique<sc_core::sc_event>();
        dag_state.task_events[t.id] = ev.get();
        event_storage.push_back(std::move(ev));
    }

    // Partition tasks per master (applying mapping overrides)
    std::unordered_map<std::string, std::vector<TaskNodeSpec>> master_tasks;
    for (const auto& t : req.workload.tasks) {
        TaskNodeSpec eff = t;
        auto mit = req.mapping.master_overrides.find(t.master_id);
        if (mit != req.mapping.master_overrides.end()) {
            eff.master_id = mit->second;
        }
        auto sit = req.mapping.slave_overrides.find(t.slave_id);
        if (sit != req.mapping.slave_overrides.end()) {
            eff.slave_id = sit->second;
        }
        master_tasks[eff.master_id].push_back(std::move(eff));
    }

    // Instantiate interconnect
    InterconnectSC bus("interconnect", req.architecture, trace_ptr);

    // Instantiate memory targets
    std::vector<std::unique_ptr<MemoryTargetSC>> targets;
    for (size_t j = 0; j < req.architecture.slaves.size(); ++j) {
        auto tgt = std::make_unique<MemoryTargetSC>(
            ("target_" + std::to_string(j)).c_str(), req.architecture.slaves[j]);
        (*bus.init_sockets[j]).bind(tgt->socket);
        targets.push_back(std::move(tgt));
    }

    // Instantiate initiators
    std::vector<std::unique_ptr<HeteroInitiatorSC>> initiators;
    for (size_t i = 0; i < req.architecture.masters.size(); ++i) {
        const auto& m = req.architecture.masters[i];
        auto init = std::make_unique<HeteroInitiatorSC>(
            ("init_" + std::to_string(i)).c_str(),
            static_cast<int>(i),
            m,
            req.architecture,
            master_tasks[m.id],
            &dag_state,
            &pool,
            trace_ptr,
            req.options.quantum_ns);
        init->socket.bind(*bus.target_sockets[i]);
        initiators.push_back(std::move(init));
    }

    // Optional SystemC VCD trace
    sc_core::sc_trace_file* vcd = nullptr;
    if (!req.options.vcd_path.empty()) {
        std::string vcd_base = req.options.vcd_path;
        if (vcd_base.size() > 4 && vcd_base.substr(vcd_base.size() - 4) == ".vcd") {
            vcd_base = vcd_base.substr(0, vcd_base.size() - 4);
        }
        vcd = sc_core::sc_create_vcd_trace_file(vcd_base.c_str());
        if (vcd != nullptr) {
            vcd->set_time_unit(1, sc_core::SC_PS);
            sc_core::sc_trace(vcd, bus.active_master_sig, "bus.active_master");
            sc_core::sc_trace(vcd, bus.pending_reqs_sig, "bus.pending_reqs");
        }
    }

    // Run discrete-event simulation until all tasks finish
    sc_core::sc_start();

    if (vcd != nullptr) {
        sc_core::sc_close_vcd_trace_file(vcd);
    }
    if (trace_ptr != nullptr) {
        trace_exporter.write_json(req.options.trace_json_path);
    }

    uint64_t total_sim_ps =
        static_cast<uint64_t>(sc_core::sc_time_stamp().to_seconds() * 1e12 + 0.5);
    double wall_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - wall_start)
                         .count();

    uint64_t total_tx = 0;
    uint64_t total_bytes = 0;
    uint64_t cim_reload_bytes = 0;
    uint64_t dram_hits = 0;
    uint64_t dram_conflicts = 0;
    for (const auto& tgt : targets) {
        dram_hits += tgt->row_hits();
        dram_conflicts += tgt->row_conflicts();
    }

    nlohmann::json masters_json = nlohmann::json::object();
    std::vector<double> master_norm_bw;

    for (const auto& init : initiators) {
        std::vector<uint64_t> lats = init->latencies_ps();
        std::sort(lats.begin(), lats.end());
        uint64_t m_tx = lats.size();
        uint64_t m_bytes = init->total_bytes();
        total_tx += m_tx;
        total_bytes += m_bytes;
        cim_reload_bytes += init->cim_weight_reload_bytes();

        double avg_ns = 0.0;
        if (!lats.empty()) {
            double sum_ps = 0.0;
            for (uint64_t v : lats) sum_ps += static_cast<double>(v);
            avg_ns = (sum_ps / static_cast<double>(lats.size())) / 1000.0;
        }

        QuadrantWallPs qw = init->compute_orthogonal_quadrants();
        uint64_t c_ps = qw.compute_ps;
        uint64_t tr_ps = qw.transfer_ps;
        uint64_t ct_ps = qw.contention_ps;
        uint64_t os_ps = qw.stall_ps;

        double m_tp = (total_sim_ps > 0)
                          ? (static_cast<double>(m_bytes) / (static_cast<double>(total_sim_ps) / 1e12)) / 1e9
                          : 0.0;
        if (m_bytes > 0) {
            // Active-bus effective bandwidth (bytes / (transfer + contention)) captures
            // true per-master service rate and starvation under arbitration contention.
            uint64_t active_bus_ps = std::max<uint64_t>(1, tr_ps + ct_ps);
            double eff_bw = (static_cast<double>(m_bytes) / (static_cast<double>(active_bus_ps) / 1e12)) / 1e9;
            master_norm_bw.push_back(eff_bw / static_cast<double>(std::max(1, init->spec().weight)));
        }
        double denom = static_cast<double>(std::max<uint64_t>(1, c_ps + tr_ps + ct_ps + os_ps));

        masters_json[init->spec().id] = {
            {"master_id", init->spec().id},
            {"kind", init->spec().kind},
            {"transactions", m_tx},
            {"total_bytes", m_bytes},
            {"throughput_gbps", m_tp},
            {"avg_latency_ns", avg_ns},
            {"p50_latency_ns", percentile_ns(lats, 0.50)},
            {"p95_latency_ns", percentile_ns(lats, 0.95)},
            {"p99_latency_ns", percentile_ns(lats, 0.99)},
            {"max_latency_ns", lats.empty() ? 0.0 : static_cast<double>(lats.back()) / 1000.0},
            {"compute_time_ps", c_ps},
            {"transfer_time_ps", tr_ps},
            {"contention_time_ps", ct_ps},
            {"outstanding_stall_ps", os_ps},
            {"rho_compute", static_cast<double>(c_ps) / denom},
            {"rho_transfer", static_cast<double>(tr_ps) / denom},
            {"rho_contention", static_cast<double>(ct_ps) / denom},
            {"rho_outstanding_stall", static_cast<double>(os_ps) / denom},
        };
    }

    // Jain's Fairness Index across active masters (weight-normalized throughput)
    double jains = 1.0;
    if (master_norm_bw.size() > 1) {
        double sum = 0.0;
        double sum_sq = 0.0;
        for (double x : master_norm_bw) {
            sum += x;
            sum_sq += x * x;
        }
        if (sum_sq > 0.0) {
            jains = (sum * sum) / (static_cast<double>(master_norm_bw.size()) * sum_sq);
        }
    }

    double sys_tp = (total_sim_ps > 0)
                        ? (static_cast<double>(total_bytes) / (static_cast<double>(total_sim_ps) / 1e12)) / 1e9
                        : 0.0;
    // True busy-time bus utilization: total_busy_ps / (total_sim_time_ps * num_channels)
    double util_denom = static_cast<double>(total_sim_ps) *
                        static_cast<double>(std::max<size_t>(1, bus.num_channels()));
    double util = (util_denom > 0.0)
                      ? std::min(1.0, static_cast<double>(bus.total_busy_ps()) / util_denom)
                      : 0.0;

    nlohmann::json tx_arr = nlohmann::json::array();
    for (const auto& r : dag_state.tx_records) {
        tx_arr.push_back({
            {"task_id", r.task_id},
            {"master_id", r.master_id},
            {"slave_id", r.slave_id},
            {"op", r.op},
            {"addr", r.addr},
            {"bytes", r.bytes},
            {"beats", r.beats},
            {"issue_ps", r.issue_ps},
            {"complete_ps", r.complete_ps},
            {"latency_ps", r.latency_ps},
            {"contention_ps", r.contention_ps},
            {"target_ps", r.target_ps},
            {"bridge_ps", r.bridge_ps},
        });
    }

    return {
        {"status", "ok"},
        {"error_message", ""},
        {"tlm_mode", req.architecture.tlm_mode},
        {"total_sim_time_ps", total_sim_ps},
        {"wall_time_ms", wall_ms},
        {"total_transactions", total_tx},
        {"total_bytes", total_bytes},
        {"system_throughput_gbps", sys_tp},
        {"bus_utilization", util},
        {"bridge_pack_cycles", bus.bridge_pack_cycles()},
        {"tdma_wasted_cycles", bus.tdma_wasted_cycles()},
        {"dram_row_hits", dram_hits},
        {"dram_row_conflicts", dram_conflicts},
        {"cim_weight_reload_bytes", cim_reload_bytes},
        {"cim_weight_reload_ratio",
         static_cast<double>(cim_reload_bytes) / static_cast<double>(std::max<uint64_t>(1, total_bytes))},
        {"jains_fairness_index", jains},
        {"masters", masters_json},
        {"tx_records", tx_arr},
    };
}

}  // namespace heterobus
