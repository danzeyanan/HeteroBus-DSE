#include "heterobus/config/spec_types.hpp"

#include <algorithm>
#include <stdexcept>

namespace heterobus {

std::vector<Axi4BurstChunk> split_axi4_bursts(
    uint64_t base_addr,
    uint64_t total_bytes,
    uint64_t beat_bytes,
    uint64_t max_burst_beats) {
    if (total_bytes == 0 || beat_bytes == 0 || max_burst_beats == 0) {
        throw std::invalid_argument("total_bytes, beat_bytes, and max_burst_beats must be > 0");
    }
    const uint64_t max_burst_bytes = max_burst_beats * beat_bytes;
    std::vector<Axi4BurstChunk> bursts;
    uint64_t addr = base_addr;
    uint64_t remaining = total_bytes;
    while (remaining > 0) {
        const uint64_t bytes_to_4k = 4096ULL - (addr % 4096ULL);
        const uint64_t chunk = std::min({remaining, bytes_to_4k, max_burst_bytes});
        const uint64_t n_beats = (chunk + beat_bytes - 1ULL) / beat_bytes;
        bursts.push_back(Axi4BurstChunk{addr, chunk, n_beats});
        addr += chunk;
        remaining -= chunk;
    }
    return bursts;
}

SimulationRequest parse_simulation_request(const nlohmann::json& j) {
    SimulationRequest req;
    const auto& ja = j.at("architecture");
    auto& a = req.architecture;
    a.topology = ja.value("topology", "shared_bus");
    a.tlm_mode = ja.value("tlm_mode", "TLM_AT");
    a.bus_width_bits = ja.value("bus_width_bits", 128);
    a.bus_freq_mhz = ja.value("bus_freq_mhz", 1000.0);
    a.split_rw_channels = ja.value("split_rw_channels", true);
    a.arbiter = ja.value("arbiter", "RR");
    a.arbiter_quantum_bytes = ja.value("arbiter_quantum_bytes", 256);
    a.arbiter_aging_cycles = ja.value("arbiter_aging_cycles", 32);
    a.ingress_fifo_depth = ja.value("ingress_fifo_depth", 8);
    a.c_arb_cycles = ja.value("c_arb_cycles", 1);
    a.c_addr_cycles = ja.value("c_addr_cycles", 1);
    a.c_bresp_cycles = ja.value("c_bresp_cycles", 1);
    a.max_burst_beats = ja.value("max_burst_beats", 16);

    if (ja.contains("bridge") && ja.at("bridge").is_object()) {
        const auto& jb = ja.at("bridge");
        a.bridge.local_width_bits = jb.value("local_width_bits", 64);
        a.bridge.local_freq_mhz = jb.value("local_freq_mhz", 400.0);
        a.bridge.cdc_sync_cycles = jb.value("cdc_sync_cycles", 2);
        a.bridge.store_and_forward = jb.value("store_and_forward", true);
        if (jb.contains("local_masters")) {
            a.bridge.local_masters = jb.at("local_masters").get<std::vector<std::string>>();
        }
    }

    for (const auto& jm : ja.at("masters")) {
        MasterSpec m;
        m.id = jm.at("id").get<std::string>();
        m.kind = jm.value("kind", "CPU");
        m.priority = jm.value("priority", 1);
        m.weight = jm.value("weight", 1);
        m.qos = jm.value("qos", 4);
        m.tdma_slot_cycles = jm.value("tdma_slot_cycles", 8);
        m.max_outstanding = jm.value("max_outstanding", 4);
        if (jm.contains("cim_macro") && jm.at("cim_macro").is_object()) {
            const auto& jc = jm.at("cim_macro");
            m.cim_macro.array_rows = jc.value("array_rows", 256);
            m.cim_macro.array_cols = jc.value("array_cols", 256);
            m.cim_macro.weight_bits = jc.value("weight_bits", 8);
            m.cim_macro.act_bits = jc.value("act_bits", 8);
            m.cim_macro.adc_cycles_per_step = jc.value("adc_cycles_per_step", 2);
            m.cim_macro.num_macros = jc.value("num_macros", 4);
            m.cim_macro.macro_freq_mhz = jc.value("macro_freq_mhz", 500.0);
        }
        a.masters.push_back(std::move(m));
    }

    for (const auto& js : ja.at("slaves")) {
        SlaveSpec s;
        s.id = js.at("id").get<std::string>();
        s.kind = js.value("kind", "SimpleSRAM");
        s.base_addr = js.value("base_addr", 0ULL);
        s.size_bytes = js.value("size_bytes", 64ULL * 1024ULL * 1024ULL);
        s.read_latency_ns = js.value("read_latency_ns", 10.0);
        s.write_latency_ns = js.value("write_latency_ns", 10.0);
        s.num_banks = js.value("num_banks", 8);
        s.row_size_bytes = js.value("row_size_bytes", 4096ULL);
        s.page_policy = js.value("page_policy", "open_page");
        s.t_rp_ns = js.value("t_rp_ns", 14.0);
        s.t_rcd_ns = js.value("t_rcd_ns", 14.0);
        s.t_cas_ns = js.value("t_cas_ns", 14.0);
        a.slaves.push_back(std::move(s));
    }

    const auto& jw = j.at("workload");
    req.workload.name = jw.value("name", "unnamed");
    for (const auto& jt : jw.at("tasks")) {
        TaskNodeSpec t;
        t.id = jt.at("id").get<std::string>();
        t.master_id = jt.at("master_id").get<std::string>();
        t.slave_id = jt.at("slave_id").get<std::string>();
        t.op = jt.value("op", "READ");
        t.base_addr = jt.value("base_addr", 0ULL);
        t.total_bytes = jt.value("total_bytes", 256ULL);
        t.compute_time_ns = jt.value("compute_time_ns", 0.0);
        if (jt.contains("qos") && !jt.at("qos").is_null()) {
            t.qos = jt.at("qos").get<int>();
        }
        if (jt.contains("deps")) {
            t.deps = jt.at("deps").get<std::vector<std::string>>();
        }
        t.tag = jt.value("tag", "normal");
        req.workload.tasks.push_back(std::move(t));
    }

    if (j.contains("mapping") && j.at("mapping").is_object()) {
        const auto& jm = j.at("mapping");
        if (jm.contains("master_overrides")) {
            req.mapping.master_overrides =
                jm.at("master_overrides").get<std::unordered_map<std::string, std::string>>();
        }
        if (jm.contains("slave_overrides")) {
            req.mapping.slave_overrides =
                jm.at("slave_overrides").get<std::unordered_map<std::string, std::string>>();
        }
    }

    if (j.contains("options") && j.at("options").is_object()) {
        const auto& jo = j.at("options");
        req.options.trace_json_path = jo.value("trace_json_path", "");
        req.options.vcd_path = jo.value("vcd_path", "");
        req.options.quantum_ns = jo.value("quantum_ns", 50.0);
        req.options.record_tx_details = jo.value("record_tx_details", false);
        req.options.max_tx_details = jo.value("max_tx_details", 256);
    }
    return req;
}

}  // namespace heterobus
