#include "heterobus/engine/sc_simulation_runner.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <systemc>

#include "heterobus/initiators/hetero_initiator.hpp"
#include "heterobus/targets/memory_target.hpp"
#include "heterobus/tlm/axi4_extension.hpp"
#include "heterobus/topologies/bridge.hpp"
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

std::string join_strings(const std::vector<std::string>& items, const std::string& sep) {
    std::string out;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0) out += sep;
        out += items[i];
    }
    return out;
}

std::string strip_vcd_extension(const std::string& path) {
    if (path.size() > 4) {
        std::string tail = path.substr(path.size() - 4);
        std::transform(tail.begin(), tail.end(), tail.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (tail == ".vcd") {
            return path.substr(0, path.size() - 4);
        }
    }
    return path;
}

#ifdef _WIN32
bool wstring_to_ascii_if_pure(const std::wstring& ws, std::string& out) {
    std::string tmp;
    tmp.reserve(ws.size());
    for (wchar_t ch : ws) {
        if (ch == L'\0' || ch >= 0x80) {
            return false;
        }
        tmp.push_back(static_cast<char>(ch));
    }
    out = std::move(tmp);
    return true;
}

bool try_short_path_ascii_win32(const std::wstring& ws, std::string& out) {
    DWORD needed = GetShortPathNameW(ws.c_str(), nullptr, 0);
    if (needed == 0) {
        return false;
    }
    std::wstring buf(static_cast<size_t>(needed), L'\0');
    DWORD len = GetShortPathNameW(ws.c_str(), buf.data(), needed);
    if (len == 0 || len >= needed) {
        return false;
    }
    buf.resize(static_cast<size_t>(len));
    return wstring_to_ascii_if_pure(buf, out);
}

std::string make_ascii_vcd_staging_base_win32(const std::filesystem::path& target_path) {
    static std::atomic<uint64_t> seq{0};
    const std::string stem =
        "hb_vcd_" + std::to_string(GetCurrentProcessId()) + "_" + std::to_string(++seq);

    // 1. Prefer system temp directory if pure ASCII or convertible to 8.3 short path.
    std::vector<wchar_t> tmp_buf(MAX_PATH + 1, L'\0');
    DWORD tmp_len = GetTempPathW(static_cast<DWORD>(tmp_buf.size()), tmp_buf.data());
    if (tmp_len >= tmp_buf.size()) {
        tmp_buf.resize(static_cast<size_t>(tmp_len) + 1, L'\0');
        tmp_len = GetTempPathW(static_cast<DWORD>(tmp_buf.size()), tmp_buf.data());
    }
    if (tmp_len > 0 && tmp_len < tmp_buf.size()) {
        std::wstring tmp_ws(tmp_buf.data(), tmp_len);
        std::string tmp_ascii;
        if (wstring_to_ascii_if_pure(tmp_ws, tmp_ascii) ||
            try_short_path_ascii_win32(tmp_ws, tmp_ascii)) {
            if (!tmp_ascii.empty() && tmp_ascii.back() != '\\' && tmp_ascii.back() != '/') {
                tmp_ascii.push_back('\\');
            }
            return tmp_ascii + stem;
        }
    }

    // 2. Fallback to target parent directory 8.3 short path.
    if (!target_path.parent_path().empty()) {
        std::string parent_ascii;
        if (try_short_path_ascii_win32(target_path.parent_path().wstring(), parent_ascii)) {
            if (!parent_ascii.empty() && parent_ascii.back() != '\\' && parent_ascii.back() != '/') {
                parent_ascii.push_back('\\');
            }
            return parent_ascii + stem;
        }
    }

    // 3. Final fallback: relative filename in current working directory.
    return stem;
}

struct VcdStagingGuard {
    std::filesystem::path staging_vcd_path;
    std::filesystem::path target_vcd_path;
    bool active = false;

    ~VcdStagingGuard() {
        if (active) {
            std::error_code ec;
            std::filesystem::remove(staging_vcd_path, ec);
        }
    }
};
#endif

}  // namespace

nlohmann::json run_systemc_simulation(const SimulationRequest& req) {
    auto wall_start = std::chrono::steady_clock::now();

    AxiPayloadPool pool;
    PerfettoExporter trace_exporter;
    PerfettoExporter* trace_ptr = req.options.trace_json_path.empty() ? nullptr : &trace_exporter;

    SharedDagState dag_state;
    dag_state.record_tx_details = req.options.record_tx_details;
    dag_state.max_tx_details = static_cast<size_t>(std::max(0, req.options.max_tx_details));

    std::unordered_map<std::string, const MasterSpec*> master_map;
    for (const auto& m : req.architecture.masters) {
        master_map[m.id] = &m;
    }
    std::unordered_map<std::string, const SlaveSpec*> slave_map;
    for (const auto& s : req.architecture.slaves) {
        slave_map[s.id] = &s;
    }

    // Validate task IDs, dependencies, and effective master/slave mappings up front.
    std::unordered_set<std::string> task_ids;
    for (const auto& t : req.workload.tasks) {
        if (t.id.empty() || !task_ids.insert(t.id).second) {
            throw std::invalid_argument("Task ID must be non-empty and unique: " + t.id);
        }
    }
    for (const auto& t : req.workload.tasks) {
        for (const auto& dep_id : t.deps) {
            if (!task_ids.count(dep_id)) {
                throw std::invalid_argument("Task '" + t.id + "' references unknown dep: " + dep_id);
            }
        }
    }

    std::vector<std::unique_ptr<sc_core::sc_event>> event_storage;
    event_storage.reserve(req.workload.tasks.size());
    for (const auto& t : req.workload.tasks) {
        dag_state.task_done[t.id] = false;
        auto ev = std::make_unique<sc_core::sc_event>();
        dag_state.task_events[t.id] = ev.get();
        event_storage.push_back(std::move(ev));
    }

    std::unordered_map<std::string, std::vector<TaskNodeSpec>> master_tasks;
    std::vector<TaskNodeSpec> effective_tasks;
    effective_tasks.reserve(req.workload.tasks.size());
    for (const auto& t : req.workload.tasks) {
        TaskNodeSpec eff = t;
        auto mit = req.mapping.master_overrides.find(t.master_id);
        if (mit != req.mapping.master_overrides.end()) {
            eff.master_id = mit->second;
        }
        if (!master_map.count(eff.master_id)) {
            throw std::invalid_argument("Task '" + t.id + "' maps to unknown master: " + eff.master_id);
        }
        auto sit = req.mapping.slave_overrides.find(t.slave_id);
        if (sit != req.mapping.slave_overrides.end()) {
            const std::string orig_slave_id = eff.slave_id;
            eff.slave_id = sit->second;
            if (!slave_map.count(eff.slave_id)) {
                throw std::invalid_argument("Task '" + t.id + "' maps to unknown slave: " + eff.slave_id);
            }
            auto orig_it = slave_map.find(orig_slave_id);
            if (orig_it != slave_map.end()) {
                const auto& orig_s = *orig_it->second;
                const auto& new_s = *slave_map.at(eff.slave_id);
                if (eff.base_addr >= orig_s.base_addr &&
                    (eff.base_addr - orig_s.base_addr) < orig_s.size_bytes) {
                    uint64_t offset = eff.base_addr - orig_s.base_addr;
                    if (offset < new_s.size_bytes) {
                        eff.base_addr = new_s.base_addr + offset;
                    }
                }
            }
        } else if (!slave_map.count(eff.slave_id)) {
            throw std::invalid_argument("Task '" + t.id + "' references unknown slave: " + eff.slave_id);
        }
        effective_tasks.push_back(eff);
        master_tasks[eff.master_id].push_back(std::move(eff));
    }

    std::vector<std::unique_ptr<MemoryTargetSC>> targets;
    std::vector<std::unique_ptr<HeteroInitiatorSC>> initiators;
    std::unique_ptr<InterconnectSC> local_bus;
    std::unique_ptr<InterconnectSC> backbone_bus;
    std::unique_ptr<BridgeSC> bridge;

    std::unordered_set<std::string> local_master_ids(
        req.architecture.bridge.local_masters.begin(),
        req.architecture.bridge.local_masters.end());
    std::unordered_set<std::string> local_slave_ids(
        req.architecture.bridge.local_slaves.begin(),
        req.architecture.bridge.local_slaves.end());

    const bool is_hier_topo = (req.architecture.topology == "hierarchical_bus");
    if (is_hier_topo) {
        for (const auto& mid : local_master_ids) {
            if (!master_map.count(mid)) {
                throw std::invalid_argument("bridge.local_masters references unknown master: " + mid);
            }
        }
        for (const auto& sid : local_slave_ids) {
            if (!slave_map.count(sid)) {
                throw std::invalid_argument("bridge.local_slaves references unknown slave: " + sid);
            }
        }
        if (local_master_ids.empty() && !local_slave_ids.empty()) {
            throw std::invalid_argument("hierarchical_bus defines local_slaves without local_masters");
        }
        if (!local_master_ids.empty()) {
            for (const auto& eff : effective_tasks) {
                if (!local_master_ids.count(eff.master_id) && local_slave_ids.count(eff.slave_id)) {
                    throw std::invalid_argument(
                        "Backbone master '" + eff.master_id + "' cannot target local slave '" +
                        eff.slave_id + "' without a reverse bridge path");
                }
            }
        }
    }

    const bool use_hierarchical = (is_hier_topo && !local_master_ids.empty());

    if (!use_hierarchical) {
        // Single flat domain: shared_bus or crossbar
        ArchitectureSpec bus_arch = req.architecture;
        if (bus_arch.topology == "hierarchical_bus") {
            bus_arch.topology = "shared_bus";
        }
        backbone_bus = std::make_unique<InterconnectSC>("backbone_bus", bus_arch);

        for (size_t j = 0; j < req.architecture.slaves.size(); ++j) {
            auto tgt = std::make_unique<MemoryTargetSC>(
                ("target_" + std::to_string(j)).c_str(), req.architecture.slaves[j]);
            (*backbone_bus->init_sockets[j]).bind(tgt->socket);
            targets.push_back(std::move(tgt));
        }

        for (size_t i = 0; i < req.architecture.masters.size(); ++i) {
            const auto& m = req.architecture.masters[i];
            auto init = std::make_unique<HeteroInitiatorSC>(
                ("init_" + std::to_string(i)).c_str(),
                static_cast<int>(i),
                m,
                bus_arch,
                master_tasks[m.id],
                &dag_state,
                &pool,
                trace_ptr,
                req.options.quantum_ns);
            init->socket.bind(*backbone_bus->target_sockets[i]);
            initiators.push_back(std::move(init));
        }
    } else {
        // Two-level hierarchical_bus: Local InterconnectSC <-> BridgeSC <-> Backbone InterconnectSC
        std::vector<MasterSpec> local_masters;
        std::vector<MasterSpec> bb_masters;
        for (const auto& m : req.architecture.masters) {
            if (local_master_ids.count(m.id)) {
                local_masters.push_back(m);
            } else {
                bb_masters.push_back(m);
            }
        }

        std::vector<SlaveSpec> local_slaves;
        std::vector<SlaveSpec> bb_slaves;
        for (const auto& s : req.architecture.slaves) {
            if (local_slave_ids.count(s.id)) {
                local_slaves.push_back(s);
            } else {
                bb_slaves.push_back(s);
            }
        }

        // Local domain architecture
        ArchitectureSpec local_arch = req.architecture;
        local_arch.topology = "shared_bus";
        local_arch.bus_width_bits = req.architecture.bridge.local_width_bits;
        local_arch.bus_freq_mhz = req.architecture.bridge.local_freq_mhz;
        local_arch.masters = local_masters;
        local_arch.slaves = local_slaves;

        std::vector<std::vector<PortAddressRange>> local_port_ranges;
        for (const auto& ls : local_slaves) {
            local_port_ranges.push_back({PortAddressRange{ls.base_addr, ls.size_bytes}});
        }
        // Extra bridge port on local bus covers all backbone slave ranges
        if (!bb_slaves.empty()) {
            std::vector<PortAddressRange> bb_ranges;
            for (const auto& bs : bb_slaves) {
                bb_ranges.push_back(PortAddressRange{bs.base_addr, bs.size_bytes});
            }
            local_port_ranges.push_back(std::move(bb_ranges));
        }

        local_bus = std::make_unique<InterconnectSC>(
            "local_bus", local_arch, std::move(local_port_ranges));

        // Instantiate local targets
        for (size_t k = 0; k < local_slaves.size(); ++k) {
            auto tgt = std::make_unique<MemoryTargetSC>(
                ("local_target_" + std::to_string(k)).c_str(), local_slaves[k]);
            (*local_bus->init_sockets[k]).bind(tgt->socket);
            targets.push_back(std::move(tgt));
        }

        // Instantiate local initiators
        for (size_t i = 0; i < local_masters.size(); ++i) {
            const auto& m = local_masters[i];
            auto init = std::make_unique<HeteroInitiatorSC>(
                ("local_init_" + std::to_string(i)).c_str(),
                static_cast<int>(i),
                m,
                local_arch,
                master_tasks[m.id],
                &dag_state,
                &pool,
                trace_ptr,
                req.options.quantum_ns);
            init->socket.bind(*local_bus->target_sockets[i]);
            initiators.push_back(std::move(init));
        }

        // Backbone domain architecture (backbone masters + optional bridge upstream port)
        if (!bb_slaves.empty()) {
            ArchitectureSpec bb_arch = req.architecture;
            bb_arch.topology = "shared_bus";
            MasterSpec bridge_master = local_masters.front();
            bridge_master.id = "__bridge_port__";
            for (const auto& lm : local_masters) {
                bridge_master.priority = std::max(bridge_master.priority, lm.priority);
                bridge_master.qos = std::max(bridge_master.qos, lm.qos);
                bridge_master.weight = std::max(bridge_master.weight, lm.weight);
            }
            bb_arch.masters = bb_masters;
            bb_arch.masters.push_back(bridge_master);
            bb_arch.slaves = bb_slaves;

            backbone_bus = std::make_unique<InterconnectSC>("backbone_bus", bb_arch);

            // Bind backbone targets
            for (size_t j = 0; j < bb_slaves.size(); ++j) {
                auto tgt = std::make_unique<MemoryTargetSC>(
                    ("bb_target_" + std::to_string(j)).c_str(), bb_slaves[j]);
                (*backbone_bus->init_sockets[j]).bind(tgt->socket);
                targets.push_back(std::move(tgt));
            }

            // Bind backbone initiators
            for (size_t i = 0; i < bb_masters.size(); ++i) {
                const auto& m = bb_masters[i];
                auto init = std::make_unique<HeteroInitiatorSC>(
                    ("bb_init_" + std::to_string(i)).c_str(),
                    static_cast<int>(local_masters.size() + i),
                    m,
                    bb_arch,
                    master_tasks[m.id],
                    &dag_state,
                    &pool,
                    trace_ptr,
                    req.options.quantum_ns);
                init->socket.bind(*backbone_bus->target_sockets[i]);
                initiators.push_back(std::move(init));
            }

            // Instantiate & bind BridgeSC between local_bus[bridge_port] and backbone_bus[bb_masters.size()]
            bridge = std::make_unique<BridgeSC>(
                "bus_bridge",
                req.architecture.bridge,
                req.architecture.bus_width_bits,
                req.architecture.bus_freq_mhz);
            size_t bridge_out_port = local_slaves.size();
            size_t bb_bridge_in_port = bb_masters.size();
            (*local_bus->init_sockets[bridge_out_port]).bind(bridge->target_socket);
            bridge->init_socket.bind(*backbone_bus->target_sockets[bb_bridge_in_port]);
        } else if (!bb_masters.empty()) {
            throw std::invalid_argument("hierarchical_bus has backbone masters but no backbone slaves");
        }
    }

    // Optional SystemC VCD trace (RAII guarded against exceptions inside sc_start).
    // Declared before vcd so sc_close_vcd_trace_file runs before staging cleanup.
#ifdef _WIN32
    VcdStagingGuard vcd_staging;
#endif
    auto vcd_deleter = [](sc_core::sc_trace_file* tf) {
        if (tf != nullptr) {
            sc_core::sc_close_vcd_trace_file(tf);
        }
    };
    std::unique_ptr<sc_core::sc_trace_file, decltype(vcd_deleter)> vcd(nullptr, vcd_deleter);
    if (!req.options.vcd_path.empty()) {
#ifdef _WIN32
        if (!is_ascii_string(req.options.vcd_path)) {
            std::filesystem::path target = utf8_to_path(req.options.vcd_path);
            if (!target.parent_path().empty()) {
                std::error_code ec;
                if (!std::filesystem::exists(target.parent_path(), ec)) {
                    throw std::runtime_error(
                        "VCD parent directory does not exist: " + req.options.vcd_path);
                }
            }
            std::string staging_base = make_ascii_vcd_staging_base_win32(target);
            vcd_staging.staging_vcd_path = std::filesystem::path(staging_base + ".vcd");
            vcd_staging.target_vcd_path = std::move(target);
            vcd_staging.active = true;
            vcd.reset(sc_core::sc_create_vcd_trace_file(staging_base.c_str()));
        } else {
            std::string vcd_base = strip_vcd_extension(req.options.vcd_path);
            vcd.reset(sc_core::sc_create_vcd_trace_file(vcd_base.c_str()));
        }
#else
        std::string vcd_base = strip_vcd_extension(req.options.vcd_path);
        vcd.reset(sc_core::sc_create_vcd_trace_file(vcd_base.c_str()));
#endif
        if (!vcd) {
            throw std::runtime_error("Failed to create VCD trace file: " + req.options.vcd_path);
        }
        InterconnectSC* traced_bus = backbone_bus ? backbone_bus.get() : local_bus.get();
        if (traced_bus != nullptr) {
            vcd->set_time_unit(1, sc_core::SC_PS);
            sc_core::sc_trace(vcd.get(), traced_bus->active_master_sig, "bus.active_master");
            sc_core::sc_trace(vcd.get(), traced_bus->pending_reqs_sig, "bus.pending_reqs");
        }
    }

    sc_core::sc_start();
    vcd.reset();
#ifdef _WIN32
    if (vcd_staging.active) {
        if (!MoveFileExW(
                vcd_staging.staging_vcd_path.c_str(),
                vcd_staging.target_vcd_path.c_str(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_COPY_ALLOWED)) {
            throw std::runtime_error("Failed to write VCD output path: " + req.options.vcd_path);
        }
        vcd_staging.active = false;
    }
#endif
    if (trace_ptr != nullptr) {
        trace_exporter.write_json(req.options.trace_json_path);
    }

    uint64_t total_sim_ps = sc_time_to_ps(sc_core::sc_time_stamp());
    double wall_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - wall_start)
                         .count();

    // Verify all tasks completed; report deadlock explicitly if any remain pending
    std::vector<std::string> undone;
    for (const auto& t : req.workload.tasks) {
        if (!dag_state.task_done[t.id]) {
            undone.push_back(t.id);
        }
    }
    if (!undone.empty()) {
        return {
            {"schema_version", 2},
            {"status", "deadlock"},
            {"error_message", "unfinished tasks: " + join_strings(undone, ",")},
            {"tlm_mode", req.architecture.tlm_mode},
            {"total_sim_time_ps", total_sim_ps},
            {"wall_time_ms", wall_ms},
        };
    }

    // Single-source address error count from interconnects to avoid double-counting.
    uint64_t addr_errors = 0;
    if (local_bus) addr_errors += local_bus->address_errors();
    if (backbone_bus) addr_errors += backbone_bus->address_errors();

    if (addr_errors > 0) {
        return {
            {"schema_version", 2},
            {"status", "error"},
            {"error_message", "unmapped address decode error"},
            {"tlm_mode", req.architecture.tlm_mode},
            {"total_sim_time_ps", total_sim_ps},
            {"wall_time_ms", wall_ms},
            {"address_errors", addr_errors},
        };
    }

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
        uint64_t os_ps = qw.stall_ps;
        uint64_t aw_ps = qw.arb_wait_ps;
        uint64_t bx_ps = qw.bus_xfer_ps;
        uint64_t mem_ps = qw.memory_ps;
        uint64_t rw_ps = qw.resp_wait_ps;
        uint64_t active_ps = qw.active_window_ps;
        uint64_t idle_ps = (total_sim_ps >= active_ps) ? (total_sim_ps - active_ps) : 0;

        // Backward-compatible 4-quadrant projection
        uint64_t tr_ps = bx_ps + mem_ps;
        uint64_t ct_ps = aw_ps + rw_ps;

        double m_tp = (total_sim_ps > 0)
                          ? (static_cast<double>(m_bytes) / (static_cast<double>(total_sim_ps) / 1e12)) / 1e9
                          : 0.0;
        if (m_bytes > 0 && (tr_ps + ct_ps) > 0) {
            uint64_t active_bus_ps = tr_ps + ct_ps;
            double eff_bw = (static_cast<double>(m_bytes) / (static_cast<double>(active_bus_ps) / 1e12)) / 1e9;
            master_norm_bw.push_back(eff_bw / static_cast<double>(std::max(1, init->spec().weight)));
        }
        double denom = static_cast<double>(std::max<uint64_t>(1, active_ps));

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
            {"arb_wait_time_ps", aw_ps},
            {"bus_xfer_time_ps", bx_ps},
            {"memory_time_ps", mem_ps},
            {"resp_wait_time_ps", rw_ps},
            {"active_window_ps", active_ps},
            {"idle_time_ps", idle_ps},
            {"rho_compute", static_cast<double>(c_ps) / denom},
            {"rho_transfer", static_cast<double>(tr_ps) / denom},
            {"rho_contention", static_cast<double>(ct_ps) / denom},
            {"rho_outstanding_stall", static_cast<double>(os_ps) / denom},
            {"rho_arb_wait", static_cast<double>(aw_ps) / denom},
            {"rho_bus_xfer", static_cast<double>(bx_ps) / denom},
            {"rho_memory", static_cast<double>(mem_ps) / denom},
            {"rho_resp_wait", static_cast<double>(rw_ps) / denom},
        };
    }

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

    uint64_t busy_ps = (backbone_bus ? backbone_bus->total_busy_ps() : 0) +
                       (local_bus ? local_bus->total_busy_ps() : 0);
    size_t ch_cnt = (backbone_bus ? backbone_bus->num_channels() : 0) +
                    (local_bus ? local_bus->num_channels() : 0);
    double util_denom = static_cast<double>(total_sim_ps) * static_cast<double>(std::max<size_t>(1, ch_cnt));
    double util = (util_denom > 0.0) ? std::min(1.0, static_cast<double>(busy_ps) / util_denom) : 0.0;

    uint64_t wasted_cycles = (backbone_bus ? backbone_bus->tdma_wasted_cycles() : 0) +
                             (local_bus ? local_bus->tdma_wasted_cycles() : 0);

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
            {"mem_queue_ps", r.mem_queue_ps},
            {"resp_wait_ps", r.resp_wait_ps},
        });
    }

    return {
        {"schema_version", 2},
        {"status", "ok"},
        {"error_message", ""},
        {"tlm_mode", req.architecture.tlm_mode},
        {"total_sim_time_ps", total_sim_ps},
        {"wall_time_ms", wall_ms},
        {"total_transactions", total_tx},
        {"total_bytes", total_bytes},
        {"system_throughput_gbps", sys_tp},
        {"bus_utilization", util},
        {"bridge_pack_cycles", bridge ? bridge->pack_cycles() : 0},
        {"tdma_wasted_cycles", wasted_cycles},
        {"dram_row_hits", dram_hits},
        {"dram_row_conflicts", dram_conflicts},
        {"address_errors", addr_errors},
        {"cim_weight_reload_bytes", cim_reload_bytes},
        {"cim_weight_reload_ratio",
         static_cast<double>(cim_reload_bytes) / static_cast<double>(std::max<uint64_t>(1, total_bytes))},
        {"jains_fairness_index", jains},
        {"masters", masters_json},
        {"tx_records", tx_arr},
    };
}

}  // namespace heterobus
