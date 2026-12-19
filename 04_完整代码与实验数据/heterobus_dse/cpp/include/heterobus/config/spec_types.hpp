#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

namespace heterobus {

struct CimMacroSpec {
    int array_rows = 256;
    int array_cols = 256;
    int weight_bits = 8;
    int act_bits = 8;
    int adc_cycles_per_step = 2;
    int num_macros = 4;
    double macro_freq_mhz = 500.0;
};

struct MasterSpec {
    std::string id;
    std::string kind;  // "CPU" | "VPU" | "CIM"
    int priority = 1;
    int weight = 1;
    int qos = 4;
    int tdma_slot_cycles = 8;
    int max_outstanding = 4;
    int prefetch_depth = 0;
    bool has_cim_macro = false;
    CimMacroSpec cim_macro;
};

struct SlaveSpec {
    std::string id;
    std::string kind = "SimpleSRAM";  // "SimpleSRAM" | "BankedDRAM"
    uint64_t base_addr = 0;
    uint64_t size_bytes = 64ULL * 1024ULL * 1024ULL;
    double read_latency_ns = 10.0;
    double write_latency_ns = 10.0;
    int num_banks = 8;
    uint64_t row_size_bytes = 4096;
    std::string page_policy = "open_page";
    double t_rp_ns = 14.0;
    double t_rcd_ns = 14.0;
    double t_cas_ns = 14.0;
    int port_width_bits = 128;
    double mem_freq_mhz = 1000.0;
    int num_ports = 1;

    uint64_t mem_clk_period_ps() const {
        if (!std::isfinite(mem_freq_mhz) || mem_freq_mhz <= 0.0) {
            throw std::invalid_argument("mem_freq_mhz must be finite and > 0");
        }
        return std::max<uint64_t>(1, static_cast<uint64_t>(std::llround(1000000.0 / mem_freq_mhz)));
    }
    uint64_t port_beat_bytes() const {
        return static_cast<uint64_t>(std::max(1, port_width_bits / 8));
    }
};

struct BridgeSpec {
    int local_width_bits = 64;
    double local_freq_mhz = 400.0;
    int cdc_sync_cycles = 2;
    bool store_and_forward = true;
    int fifo_depth = 8;
    std::vector<std::string> local_masters;
    std::vector<std::string> local_slaves;
};

struct ArchitectureSpec {
    int schema_version = 2;
    std::string topology = "shared_bus";  // "shared_bus" | "crossbar" | "hierarchical_bus"
    std::string tlm_mode = "TLM_AT";      // "TLM_AT" | "TLM_LT"
    int bus_width_bits = 128;
    double bus_freq_mhz = 1000.0;
    bool split_rw_channels = true;
    std::string arbiter = "RR";  // "FP" | "RR" | "WRR" | "DRR" | "TDMA" | "AXI4_QOS"
    int arbiter_quantum_bytes = 256;
    int arbiter_aging_cycles = 32;
    int ingress_fifo_depth = 8;
    int c_arb_cycles = 1;
    int c_addr_cycles = 1;
    int c_bresp_cycles = 1;
    int max_burst_beats = 16;
    BridgeSpec bridge;
    std::vector<MasterSpec> masters;
    std::vector<SlaveSpec> slaves;

    uint64_t clk_period_ps() const {
        if (!std::isfinite(bus_freq_mhz) || bus_freq_mhz <= 0.0) {
            throw std::invalid_argument("bus_freq_mhz must be finite and > 0");
        }
        return std::max<uint64_t>(1, static_cast<uint64_t>(std::llround(1000000.0 / bus_freq_mhz)));
    }
    uint64_t beat_bytes() const {
        return static_cast<uint64_t>(std::max(1, bus_width_bits / 8));
    }
};

struct TaskNodeSpec {
    std::string id;
    std::string master_id;
    std::string slave_id;
    std::string op = "READ";  // "READ" | "WRITE"
    uint64_t base_addr = 0;
    uint64_t total_bytes = 256;
    double compute_time_ns = 0.0;
    int qos = -1;
    std::vector<std::string> deps;
    std::string tag = "normal";
};

struct WorkloadSpec {
    std::string name;
    std::string description;
    std::vector<TaskNodeSpec> tasks;
};

struct MappingSpec {
    std::unordered_map<std::string, std::string> master_overrides;
    std::unordered_map<std::string, std::string> slave_overrides;
};

struct SimOptionsSpec {
    std::string trace_json_path;
    std::string vcd_path;
    double quantum_ns = 50.0;
    bool record_tx_details = false;
    int max_tx_details = 256;
};

struct SimulationRequest {
    int schema_version = 2;
    ArchitectureSpec architecture;
    WorkloadSpec workload;
    MappingSpec mapping;
    SimOptionsSpec options;
};

struct Axi4BurstChunk {
    uint64_t addr = 0;
    uint64_t size_bytes = 0;
    uint64_t n_beats = 0;
};

std::vector<Axi4BurstChunk> split_axi4_bursts(
    uint64_t base_addr,
    uint64_t total_bytes,
    uint64_t beat_bytes,
    uint64_t max_burst_beats);

bool is_ascii_string(const std::string& s);
std::filesystem::path utf8_to_path(const std::string& utf8_path);

SimulationRequest parse_simulation_request(const nlohmann::json& j);
nlohmann::json serialize_simulation_request(const SimulationRequest& req);

}  // namespace heterobus
