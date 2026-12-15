#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <unordered_map>
#include <utility>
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

struct PortAddressRange {
    uint64_t base_addr = 0;
    uint64_t size_bytes = 0;
};

// Generic AXI4 / TLM-2.0 Interconnect module (SharedBus or Crossbar) with:
// - Strictly bounded per-master ingress FIFO backpressure (M6)
// - Address-decode error handling via TLM_ADDRESS_ERROR_RESPONSE (M5)
// - Explicit arb_wait / bus_xfer / resp_wait tracking (M3)
// - No hardcoded topology hacks (BridgeSC composes separate InterconnectSC domains)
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
        PerfettoExporter* trace_exporter,
        std::vector<std::vector<PortAddressRange>> port_ranges = {});

    uint64_t total_busy_ps() const { return total_busy_ps_; }
    size_t num_channels() const { return channels_.size(); }
    uint64_t tdma_wasted_cycles() const;
    uint64_t address_errors() const { return address_errors_; }

private:
    struct PendingReq {
        tlm::tlm_generic_payload* gp = nullptr;
        int master_idx = 0;
        int slave_port = 0;
        uint64_t enqueue_ps = 0;
        bool is_write = false;
    };

    struct BlockedIngressReq {
        PendingReq req;
        size_t ch_idx = 0;
    };

    struct PendingResp {
        tlm::tlm_generic_payload* gp = nullptr;
        int slave_port = 0;
        uint64_t enqueue_ps = 0;
    };

    struct ChannelState {
        std::unique_ptr<IArbiter> arbiter;
        std::deque<PendingReq> queue;
        sc_core::sc_event kick_event;
        bool data_bus_busy = false;
        sc_core::sc_event data_bus_free_event;
    };

    int decode_slave_port(uint64_t addr) const;
    size_t channel_id_for(int slave_port, bool is_write) const;

    tlm::tlm_sync_enum nb_transport_fw(
        int master_idx,
        tlm::tlm_generic_payload& gp,
        tlm::tlm_phase& phase,
        sc_core::sc_time& delay);

    tlm::tlm_sync_enum nb_transport_bw(
        int slave_port,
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
    std::vector<std::vector<PortAddressRange>> port_ranges_;
    std::vector<std::unique_ptr<ChannelState>> channels_;
    std::vector<std::deque<PendingResp>> resp_queues_;
    std::vector<std::unique_ptr<sc_core::sc_event>> resp_events_;
    std::vector<int> master_fifo_occ_;
    std::vector<std::deque<BlockedIngressReq>> blocked_ingress_;
    std::unordered_map<tlm::tlm_generic_payload*, int> inflight_master_;
    std::unordered_map<tlm::tlm_generic_payload*, int> inflight_slave_port_;
    tlm_utils::peq_with_cb_and_phase<InterconnectSC> resp_peq_;

    uint64_t total_busy_ps_ = 0;
    uint64_t address_errors_ = 0;
    int total_pending_ = 0;
};

}  // namespace heterobus
