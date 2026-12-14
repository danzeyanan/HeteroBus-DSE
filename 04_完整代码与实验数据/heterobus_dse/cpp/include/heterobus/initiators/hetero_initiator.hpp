#pragma once

#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <systemc>
#include <tlm>
#include <tlm_utils/simple_initiator_socket.h>
#include <tlm_utils/tlm_quantumkeeper.h>

#include "heterobus/config/spec_types.hpp"
#include "heterobus/tlm/axi4_extension.hpp"
#include "heterobus/trace/perfetto_exporter.hpp"

namespace heterobus {

struct TxRecord {
    std::string task_id;
    std::string master_id;
    std::string slave_id;
    std::string op;
    uint64_t addr = 0;
    uint64_t bytes = 0;
    uint64_t beats = 0;
    uint64_t issue_ps = 0;
    uint64_t complete_ps = 0;
    uint64_t latency_ps = 0;
    uint64_t contention_ps = 0;
    uint64_t target_ps = 0;
    uint64_t bridge_ps = 0;
};

struct QuadrantWallPs {
    uint64_t compute_ps = 0;
    uint64_t stall_ps = 0;
    uint64_t contention_ps = 0;
    uint64_t transfer_ps = 0;
};

struct SharedDagState {
    std::unordered_map<std::string, bool> task_done;
    std::unordered_map<std::string, sc_core::sc_event*> task_events;
    uint64_t next_tx_id = 1;
    std::vector<TxRecord> tx_records;
    bool record_tx_details = false;
    size_t max_tx_details = 256;
};

class HeteroInitiatorSC : public sc_core::sc_module {
public:
    SC_HAS_PROCESS(HeteroInitiatorSC);

    tlm_utils::simple_initiator_socket<HeteroInitiatorSC> socket;

    HeteroInitiatorSC(
        sc_core::sc_module_name name,
        int master_idx,
        const MasterSpec& spec,
        const ArchitectureSpec& arch,
        std::vector<TaskNodeSpec> tasks,
        SharedDagState* dag_state,
        AxiPayloadPool* pool,
        PerfettoExporter* trace_exporter,
        double quantum_ns);

    const MasterSpec& spec() const { return spec_; }
    const std::vector<uint64_t>& latencies_ps() const { return latencies_ps_; }
    uint64_t total_bytes() const { return total_bytes_; }
    uint64_t cim_weight_reload_bytes() const { return cim_weight_reload_bytes_; }

    // Orthogonal non-overlapping wall-clock 4-quadrant attribution via sweep-line interval union
    // with strict residency priority: Compute > OutstandingStall > Contention > Transfer.
    QuadrantWallPs compute_orthogonal_quadrants() const;

private:
    void run_thread();
    tlm::tlm_sync_enum nb_transport_bw(
        tlm::tlm_generic_payload& gp,
        tlm::tlm_phase& phase,
        sc_core::sc_time& delay);

    int master_idx_ = 0;
    MasterSpec spec_;
    ArchitectureSpec arch_;
    std::vector<TaskNodeSpec> tasks_;
    SharedDagState* dag_state_ = nullptr;
    AxiPayloadPool* pool_ = nullptr;
    PerfettoExporter* trace_exporter_ = nullptr;
    double quantum_ns_ = 50.0;

    int inflight_count_ = 0;
    bool waiting_end_req_ = false;
    sc_core::sc_event end_req_event_;
    sc_core::sc_event resp_done_event_;

    std::vector<uint64_t> latencies_ps_;
    uint64_t total_bytes_ = 0;
    uint64_t cim_weight_reload_bytes_ = 0;

    // Physical wall-clock intervals [start_ps, end_ps) for exact interval-union attribution
    std::vector<std::pair<uint64_t, uint64_t>> compute_intervals_;
    std::vector<std::pair<uint64_t, uint64_t>> stall_intervals_;
    std::vector<std::pair<uint64_t, uint64_t>> contention_intervals_;
    std::vector<std::pair<uint64_t, uint64_t>> transfer_intervals_;
};

}  // namespace heterobus
