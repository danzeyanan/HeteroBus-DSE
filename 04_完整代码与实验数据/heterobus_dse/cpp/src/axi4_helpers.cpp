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
    req.schema_version = j.value("schema_version", 2);
    if (req.schema_version != 2) {
        throw std::invalid_argument("Unsupported request schema_version (expected 2)");
    }

    const auto& ja = j.at("architecture");
    auto& a = req.architecture;
    a.schema_version = ja.value("schema_version", 2);
    if (a.schema_version != 2) {
        throw std::invalid_argument("Unsupported architecture schema_version (expected 2)");
    }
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
        a.bridge.fifo_depth = jb.value("fifo_depth", 8);
        if (jb.contains("local_masters")) {
            a.bridge.local_masters = jb.at("local_masters").get<std::vector<std::string>>();
        }
        if (jb.contains("local_slaves")) {
            a.bridge.local_slaves = jb.at("local_slaves").get<std::vector<std::string>>();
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
        m.prefetch_depth = jm.value("prefetch_depth", 0);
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
        s.port_width_bits = js.value("port_width_bits", 128);
        s.mem_freq_mhz = js.value("mem_freq_mhz", 1000.0);
        s.num_ports = js.value("num_ports", 1);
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

nlohmann::json serialize_simulation_request(const SimulationRequest& req) {
    const auto& a = req.architecture;
    nlohmann::json ja = {
        {"schema_version", a.schema_version},
        {"topology", a.topology},
        {"tlm_mode", a.tlm_mode},
        {"bus_width_bits", a.bus_width_bits},
        {"bus_freq_mhz", a.bus_freq_mhz},
        {"split_rw_channels", a.split_rw_channels},
        {"arbiter", a.arbiter},
        {"arbiter_quantum_bytes", a.arbiter_quantum_bytes},
        {"arbiter_aging_cycles", a.arbiter_aging_cycles},
        {"ingress_fifo_depth", a.ingress_fifo_depth},
        {"c_arb_cycles", a.c_arb_cycles},
        {"c_addr_cycles", a.c_addr_cycles},
        {"c_bresp_cycles", a.c_bresp_cycles},
        {"max_burst_beats", a.max_burst_beats},
        {"bridge",
         {
             {"local_width_bits", a.bridge.local_width_bits},
             {"local_freq_mhz", a.bridge.local_freq_mhz},
             {"cdc_sync_cycles", a.bridge.cdc_sync_cycles},
             {"store_and_forward", a.bridge.store_and_forward},
             {"fifo_depth", a.bridge.fifo_depth},
             {"local_masters", a.bridge.local_masters},
             {"local_slaves", a.bridge.local_slaves},
         }},
        {"masters", nlohmann::json::array()},
        {"slaves", nlohmann::json::array()},
    };
    for (const auto& m : a.masters) {
        ja["masters"].push_back({
            {"id", m.id},
            {"kind", m.kind},
            {"priority", m.priority},
            {"weight", m.weight},
            {"qos", m.qos},
            {"tdma_slot_cycles", m.tdma_slot_cycles},
            {"max_outstanding", m.max_outstanding},
            {"prefetch_depth", m.prefetch_depth},
            {"cim_macro",
             {
                 {"array_rows", m.cim_macro.array_rows},
                 {"array_cols", m.cim_macro.array_cols},
                 {"weight_bits", m.cim_macro.weight_bits},
                 {"act_bits", m.cim_macro.act_bits},
                 {"adc_cycles_per_step", m.cim_macro.adc_cycles_per_step},
                 {"num_macros", m.cim_macro.num_macros},
                 {"macro_freq_mhz", m.cim_macro.macro_freq_mhz},
             }},
        });
    }
    for (const auto& s : a.slaves) {
        ja["slaves"].push_back({
            {"id", s.id},
            {"kind", s.kind},
            {"base_addr", s.base_addr},
            {"size_bytes", s.size_bytes},
            {"read_latency_ns", s.read_latency_ns},
            {"write_latency_ns", s.write_latency_ns},
            {"num_banks", s.num_banks},
            {"row_size_bytes", s.row_size_bytes},
            {"page_policy", s.page_policy},
            {"t_rp_ns", s.t_rp_ns},
            {"t_rcd_ns", s.t_rcd_ns},
            {"t_cas_ns", s.t_cas_ns},
            {"port_width_bits", s.port_width_bits},
            {"mem_freq_mhz", s.mem_freq_mhz},
            {"num_ports", s.num_ports},
        });
    }

    nlohmann::json jtasks = nlohmann::json::array();
    for (const auto& t : req.workload.tasks) {
        nlohmann::json jt = {
            {"id", t.id},
            {"master_id", t.master_id},
            {"slave_id", t.slave_id},
            {"op", t.op},
            {"base_addr", t.base_addr},
            {"total_bytes", t.total_bytes},
            {"compute_time_ns", t.compute_time_ns},
            {"deps", t.deps},
            {"tag", t.tag},
        };
        if (t.qos >= 0) {
            jt["qos"] = t.qos;
        }
        jtasks.push_back(std::move(jt));
    }

    return nlohmann::json{
        {"schema_version", req.schema_version},
        {"architecture", std::move(ja)},
        {"workload", {{"name", req.workload.name}, {"tasks", std::move(jtasks)}}},
        {"mapping",
         {
             {"master_overrides", req.mapping.master_overrides},
             {"slave_overrides", req.mapping.slave_overrides},
         }},
        {"options",
         {
             {"trace_json_path", req.options.trace_json_path},
             {"vcd_path", req.options.vcd_path},
             {"quantum_ns", req.options.quantum_ns},
             {"record_tx_details", req.options.record_tx_details},
             {"max_tx_details", req.options.max_tx_details},
         }},
    };
}

}  // namespace heterobus
