#include "heterobus/topologies/bridge.hpp"

#include <algorithm>
#include <cmath>

namespace heterobus {

BridgeSC::BridgeSC(
    sc_core::sc_module_name name,
    const BridgeSpec& bridge_spec,
    int backbone_width_bits,
    double backbone_freq_mhz)
    : sc_core::sc_module(name),
      target_socket("target_socket"),
      init_socket("init_socket"),
      spec_(bridge_spec),
      backbone_width_bits_(backbone_width_bits),
      local_clk_ps_(static_cast<uint64_t>(std::llround(1000000.0 / bridge_spec.local_freq_mhz))),
      backbone_clk_ps_(static_cast<uint64_t>(std::llround(1000000.0 / backbone_freq_mhz))),
      resp_peq_(this, &BridgeSC::resp_peq_cb) {
    target_socket.register_nb_transport_fw(this, &BridgeSC::nb_transport_fw);
    target_socket.register_b_transport(this, &BridgeSC::b_transport);
    init_socket.register_nb_transport_bw(this, &BridgeSC::nb_transport_bw);
    SC_THREAD(fwd_thread);
}

tlm::tlm_sync_enum BridgeSC::nb_transport_fw(
    tlm::tlm_generic_payload& gp,
    tlm::tlm_phase& phase,
    sc_core::sc_time& /*delay*/) {
    if (phase == tlm::BEGIN_REQ) {
        fwd_queue_.push_back(&gp);
        fwd_event_.notify(sc_core::SC_ZERO_TIME);
        if (inflight_ < spec_.fifo_depth) {
            inflight_++;
            phase = tlm::END_REQ;
            return tlm::TLM_UPDATED;
        }
        deferred_end_req_.push_back(&gp);
        return tlm::TLM_ACCEPTED;
    }
    if (phase == tlm::END_RESP) {
        return tlm::TLM_COMPLETED;
    }
    return tlm::TLM_ACCEPTED;
}

void BridgeSC::fwd_thread() {
    uint64_t local_beat_bytes = std::max<uint64_t>(1, static_cast<uint64_t>(spec_.local_width_bits / 8));
    uint64_t bb_beat_bytes = std::max<uint64_t>(1, static_cast<uint64_t>(backbone_width_bits_ / 8));

    while (true) {
        while (fwd_queue_.empty()) {
            wait(fwd_event_);
        }
        tlm::tlm_generic_payload* gp = fwd_queue_.front();
        fwd_queue_.pop_front();

        auto* ext = gp->get_extension<Axi4Extension>();
        uint64_t size_bytes = (ext != nullptr) ? ext->size_bytes : gp->get_data_length();
        uint64_t local_beats = (ext != nullptr) ? ext->burst_beats
                                                : ((size_bytes + local_beat_bytes - 1ULL) / local_beat_bytes);
        uint64_t bb_beats = (size_bytes + bb_beat_bytes - 1ULL) / bb_beat_bytes;
        saved_local_beats_[gp] = local_beats;

        // Forward CDC synchronization into backbone clock domain + Store-and-Forward packing
        uint64_t cdc_fwd_ps = static_cast<uint64_t>(spec_.cdc_sync_cycles) * backbone_clk_ps_;
        uint64_t pack_ps = 0;
        if (spec_.store_and_forward) {
            if (local_beat_bytes < bb_beat_bytes) {
                uint64_t ratio = (bb_beat_bytes + local_beat_bytes - 1ULL) / local_beat_bytes;
                uint64_t cyc = std::min(local_beats, ratio);
                pack_cycles_ += cyc;
                pack_ps = cyc * local_clk_ps_;
            } else if (local_beat_bytes > bb_beat_bytes) {
                uint64_t ratio = (local_beat_bytes + bb_beat_bytes - 1ULL) / bb_beat_bytes;
                pack_cycles_ += ratio;
                pack_ps = ratio * backbone_clk_ps_;
            }
        }
        uint64_t fwd_delay_ps = cdc_fwd_ps + pack_ps;
        if (fwd_delay_ps > 0) {
            wait(sc_core::sc_time(static_cast<double>(fwd_delay_ps), sc_core::SC_PS));
        }

        if (ext != nullptr) {
            ext->bridge_ps += fwd_delay_ps;
            ext->req_xfer_ps += fwd_delay_ps;
            ext->transfer_ps += fwd_delay_ps;
            ext->burst_beats = bb_beats;
        }

        tlm::tlm_phase fw_phase = tlm::BEGIN_REQ;
        sc_core::sc_time fw_delay = sc_core::SC_ZERO_TIME;
        init_socket->nb_transport_fw(*gp, fw_phase, fw_delay);
    }
}

tlm::tlm_sync_enum BridgeSC::nb_transport_bw(
    tlm::tlm_generic_payload& gp,
    tlm::tlm_phase& phase,
    sc_core::sc_time& delay) {
    if (phase == tlm::BEGIN_RESP) {
        // Return CDC synchronization into local clock domain
        uint64_t cdc_ret_ps = static_cast<uint64_t>(spec_.cdc_sync_cycles) * local_clk_ps_;
        sc_core::sc_time total_delay = delay + sc_core::sc_time(static_cast<double>(cdc_ret_ps), sc_core::SC_PS);
        resp_peq_.notify(gp, phase, total_delay);
        return tlm::TLM_ACCEPTED;
    }
    return tlm::TLM_ACCEPTED;
}

void BridgeSC::resp_peq_cb(tlm::tlm_generic_payload& gp, const tlm::tlm_phase& phase) {
    if (phase == tlm::BEGIN_RESP) {
        uint64_t cdc_ret_ps = static_cast<uint64_t>(spec_.cdc_sync_cycles) * local_clk_ps_;
        auto* ext = gp.get_extension<Axi4Extension>();
        if (ext != nullptr) {
            ext->bridge_ps += cdc_ret_ps;
            ext->resp_xfer_ps += cdc_ret_ps;
            ext->transfer_ps += cdc_ret_ps;
            auto it = saved_local_beats_.find(&gp);
            if (it != saved_local_beats_.end()) {
                ext->burst_beats = it->second;
                saved_local_beats_.erase(it);
            }
        }

        inflight_ = std::max(0, inflight_ - 1);
        if (!deferred_end_req_.empty() && inflight_ < spec_.fifo_depth) {
            auto* blocked_gp = deferred_end_req_.front();
            deferred_end_req_.pop_front();
            inflight_++;
            tlm::tlm_phase p = tlm::END_REQ;
            sc_core::sc_time z = sc_core::SC_ZERO_TIME;
            target_socket->nb_transport_bw(*blocked_gp, p, z);
        }

        tlm::tlm_phase bw_phase = tlm::BEGIN_RESP;
        sc_core::sc_time z = sc_core::SC_ZERO_TIME;
        target_socket->nb_transport_bw(gp, bw_phase, z);

        tlm::tlm_phase end_p = tlm::END_RESP;
        init_socket->nb_transport_fw(gp, end_p, z);
    }
}

void BridgeSC::b_transport(tlm::tlm_generic_payload& gp, sc_core::sc_time& delay) {
    auto* ext = gp.get_extension<Axi4Extension>();
    uint64_t local_beat_bytes = std::max<uint64_t>(1, static_cast<uint64_t>(spec_.local_width_bits / 8));
    uint64_t bb_beat_bytes = std::max<uint64_t>(1, static_cast<uint64_t>(backbone_width_bits_ / 8));
    uint64_t size_bytes = (ext != nullptr) ? ext->size_bytes : gp.get_data_length();
    uint64_t local_beats = (ext != nullptr) ? ext->burst_beats
                                            : ((size_bytes + local_beat_bytes - 1ULL) / local_beat_bytes);
    uint64_t bb_beats = (size_bytes + bb_beat_bytes - 1ULL) / bb_beat_bytes;

    uint64_t cdc_ps = static_cast<uint64_t>(spec_.cdc_sync_cycles) * (backbone_clk_ps_ + local_clk_ps_);
    uint64_t pack_ps = 0;
    if (spec_.store_and_forward) {
        if (local_beat_bytes < bb_beat_bytes) {
            uint64_t ratio = (bb_beat_bytes + local_beat_bytes - 1ULL) / local_beat_bytes;
            uint64_t cyc = std::min(local_beats, ratio);
            pack_cycles_ += cyc;
            pack_ps = cyc * local_clk_ps_;
        } else if (local_beat_bytes > bb_beat_bytes) {
            uint64_t ratio = (local_beat_bytes + bb_beat_bytes - 1ULL) / bb_beat_bytes;
            pack_cycles_ += ratio;
            pack_ps = ratio * backbone_clk_ps_;
        }
    }
    uint64_t bridge_total = cdc_ps + pack_ps;
    if (ext != nullptr) {
        ext->bridge_ps += bridge_total;
        ext->burst_beats = bb_beats;
    }
    delay += sc_core::sc_time(static_cast<double>(bridge_total), sc_core::SC_PS);
    init_socket->b_transport(gp, delay);
    if (ext != nullptr) {
        ext->burst_beats = local_beats;
    }
}

}  // namespace heterobus
