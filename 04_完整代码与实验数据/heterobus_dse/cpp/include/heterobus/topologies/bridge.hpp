#pragma once

#include <cstdint>
#include <deque>
#include <unordered_map>

#include <systemc>
#include <tlm>
#include <tlm_utils/peq_with_cb_and_phase.h>
#include <tlm_utils/simple_initiator_socket.h>
#include <tlm_utils/simple_target_socket.h>

#include "heterobus/config/spec_types.hpp"
#include "heterobus/tlm/axi4_extension.hpp"

namespace heterobus {

// True TLM-2.0 BridgeSC module connecting a local InterconnectSC domain to a backbone InterconnectSC domain.
// Implements CDC synchronization + store-and-forward upsizer/downsizer packing inside its own bounded CDC FIFO,
// WITHOUT occupying the backbone bus channel during local traffic or bridge packing.
class BridgeSC : public sc_core::sc_module {
public:
    SC_HAS_PROCESS(BridgeSC);

    tlm_utils::simple_target_socket<BridgeSC> target_socket;
    tlm_utils::simple_initiator_socket<BridgeSC> init_socket;

    BridgeSC(
        sc_core::sc_module_name name,
        const BridgeSpec& bridge_spec,
        int backbone_width_bits,
        double backbone_freq_mhz);

    uint64_t pack_cycles() const { return pack_cycles_; }

private:
    tlm::tlm_sync_enum nb_transport_fw(
        tlm::tlm_generic_payload& gp,
        tlm::tlm_phase& phase,
        sc_core::sc_time& delay);

    tlm::tlm_sync_enum nb_transport_bw(
        tlm::tlm_generic_payload& gp,
        tlm::tlm_phase& phase,
        sc_core::sc_time& delay);

    void b_transport(tlm::tlm_generic_payload& gp, sc_core::sc_time& delay);

    void fwd_thread();
    void resp_peq_cb(tlm::tlm_generic_payload& gp, const tlm::tlm_phase& phase);

    uint64_t compute_pack_delay_ps(
        uint64_t local_beat_bytes,
        uint64_t bb_beat_bytes,
        uint64_t local_beats,
        uint64_t& pack_cycles_out) const;

    BridgeSpec spec_;
    int backbone_width_bits_ = 128;
    uint64_t local_clk_ps_ = 2500;
    uint64_t backbone_clk_ps_ = 1000;
    uint64_t pack_cycles_ = 0;

    int inflight_ = 0;
    bool waiting_bb_end_req_ = false;
    std::deque<tlm::tlm_generic_payload*> fwd_queue_;
    std::deque<tlm::tlm_generic_payload*> deferred_end_req_;
    std::unordered_map<tlm::tlm_generic_payload*, uint64_t> saved_local_beats_;
    std::unordered_map<tlm::tlm_generic_payload*, uint64_t> enqueue_ps_;
    sc_core::sc_event fwd_event_;
    sc_core::sc_event bb_end_req_event_;
    tlm_utils::peq_with_cb_and_phase<BridgeSC> resp_peq_;
};

}  // namespace heterobus
