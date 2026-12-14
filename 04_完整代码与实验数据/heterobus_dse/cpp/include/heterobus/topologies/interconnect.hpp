#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <systemc>
#include <tlm>
#include <tlm_utils/peq_with_cb_and_phase.h>
#include <tlm_utils/simple_initiator_socket.h>
#include <tlm_utils/simple_target_socket.h>

#include "heterobus/arbiters/arbiter_base.hpp"
#include "heterobus/config/spec_types.hpp"
#include "heterobus/tlm/axi4_extension.hpp"
#include "heterobus/trace/perfetto_exporter.hpp"

namespace heterobus {

class InterconnectSC : public sc_core::sc_module {
public:
    SC_HAS_PROCESS(InterconnectSC);

    std::vector<std::unique_ptr<tlm_utils::simple_target_socket_tagged<InterconnectSC>>> target_sockets;
    std::vector<std::unique_ptr<tlm_utils::simple_initiator_socket_tagged<InterconnectSC>>> init_sockets;

    int active_master_sig = -1;
    int pending_reqs_sig = 0;

    InterconnectSC(
        sc_core::sc_module_name name,
        const ArchitectureSpec& arch,
        PerfettoExporter* trace_exporter);

    uint64_t total_busy_ps() const { return total_busy_ps_; }
    size_t num_channels() const { return channels_.size(); }
    uint64_t bridge_pack_cycles() const { return bridge_pack_cycles_; }
    uint64_t tdma_wasted_cycles() const;

private:
    struct PendingReq {
        tlm::tlm_generic_payload* gp = nullptr;
        int master_idx = 0;
        int slave_idx = 0;
        uint64_t enqueue_ps = 0;
        bool is_write = false;
        bool end_req_sent = false;
    };

    struct ChannelState {
        std::unique_ptr<IArbiter> arbiter;
        std::deque<PendingReq> queue;
        sc_core::sc_event kick_event;
        // Physical half-duplex mutex shared by request & response threads when split_rw_channels == false
        bool data_bus_busy = false;
        sc_core::sc_event data_bus_free_event;
    };

    int decode_slave(uint64_t addr) const;
    size_t channel_id_for(int slave_idx, bool is_write) const;
    uint64_t compute_bridge_overhead_ps(const Axi4Extension& ext, uint64_t& pack_cycles_out) const;

    tlm::tlm_sync_enum nb_transport_fw(
        int master_idx,
        tlm::tlm_generic_payload& gp,
        tlm::tlm_phase& phase,
        sc_core::sc_time& delay);

    tlm::tlm_sync_enum nb_transport_bw(
        int slave_idx,
        tlm::tlm_generic_payload& gp,
        tlm::tlm_phase& phase,
        sc_core::sc_time& delay);

    void b_transport(
        int master_idx,
        tlm::tlm_generic_payload& gp,
        sc_core::sc_time& delay);

    void resp_peq_cb(tlm::tlm_generic_payload& gp, const tlm::tlm_phase& phase);
    void channel_scheduler_thread(size_t ch_idx);
    void resp_dispatch_thread(size_t ch_idx);

    ArchitectureSpec arch_;
    PerfettoExporter* trace_exporter_ = nullptr;
    uint64_t t_clk_ps_ = 1000;
    std::unordered_set<int> local_master_indices_;
    std::vector<std::unique_ptr<ChannelState>> channels_;
    std::vector<std::deque<tlm::tlm_generic_payload*>> resp_queues_;
    std::vector<std::unique_ptr<sc_core::sc_event>> resp_events_;
    std::vector<int> master_fifo_occ_;
    std::vector<std::deque<tlm::tlm_generic_payload*>> deferred_end_req_;
    std::unordered_map<tlm::tlm_generic_payload*, int> inflight_master_;
    tlm_utils::peq_with_cb_and_phase<InterconnectSC> resp_peq_;

    uint64_t total_busy_ps_ = 0;
    uint64_t bridge_pack_cycles_ = 0;
    int total_pending_ = 0;
};

}  // namespace heterobus
