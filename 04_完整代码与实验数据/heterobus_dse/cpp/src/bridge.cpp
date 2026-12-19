#include "heterobus/topologies/bridge.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace heterobus {

namespace {

uint64_t safe_freq_to_clk_ps(double freq_mhz, const char* label) {
    if (!std::isfinite(freq_mhz) || freq_mhz <= 0.0) {
        throw std::invalid_argument(std::string(label) + " must be finite and > 0");
    }
    return std::max<uint64_t>(1, static_cast<uint64_t>(std::llround(1000000.0 / freq_mhz)));
}

}  // namespace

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
      local_clk_ps_(safe_freq_to_clk_ps(bridge_spec.local_freq_mhz, "bridge.local_freq_mhz")),
      backbone_clk_ps_(safe_freq_to_clk_ps(backbone_freq_mhz, "backbone_freq_mhz")),
      resp_peq_(this, &BridgeSC::resp_peq_cb) {
    target_socket.register_nb_transport_fw(this, &BridgeSC::nb_transport_fw);
    target_socket.register_b_transport(this, &BridgeSC::b_transport);
    init_socket.register_nb_transport_bw(this, &BridgeSC::nb_transport_bw);
    SC_THREAD(fwd_thread);
}

uint64_t BridgeSC::compute_pack_delay_ps(
    uint64_t local_beat_bytes,
    uint64_t bb_beat_bytes,
    uint64_t local_beats,
    uint64_t& pack_cycles_out) const {
    pack_cycles_out = 0;
    if (!spec_.store_and_forward) return 0;
    if (local_beat_bytes < bb_beat_bytes) {
        uint64_t ratio = (bb_beat_bytes + local_beat_bytes - 1ULL) / local_beat_bytes;
        pack_cycles_out = std::min(local_beats, ratio);
        return pack_cycles_out * local_clk_ps_;
    }
    if (local_beat_bytes > bb_beat_bytes) {
        uint64_t ratio = (local_beat_bytes + bb_beat_bytes - 1ULL) / bb_beat_bytes;
        pack_cycles_out = ratio;
        return ratio * backbone_clk_ps_;
    }
    return 0;
}

tlm::tlm_sync_enum BridgeSC::nb_transport_fw(
    tlm::tlm_generic_payload& gp,
    tlm::tlm_phase& phase,
    sc_core::sc_time& delay) {
    if (phase == tlm::BEGIN_REQ) {
        uint64_t arr_ps = sc_time_to_ps(sc_core::sc_time_stamp() + delay);
        enqueue_ps_[&gp] = arr_ps;
        if (inflight_ < spec_.fifo_depth) {
            inflight_++;
            fwd_queue_.push_back(&gp);
            fwd_event_.notify(delay);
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
    uint64_t local_beat_bytes = static_cast<uint64_t>(std::max(1, spec_.local_width_bits / 8));
    uint64_t bb_beat_bytes = static_cast<uint64_t>(std::max(1, backbone_width_bits_ / 8));

    while (true) {
        while (fwd_queue_.empty()) {
            wait(fwd_event_);
        }
        tlm::tlm_generic_payload* gp = fwd_queue_.front();
        fwd_queue_.pop_front();

        uint64_t now_ps = sc_time_to_ps(sc_core::sc_time_stamp());
        uint64_t queue_wait_ps = 0;
        auto it_enq = enqueue_ps_.find(gp);
        if (it_enq != enqueue_ps_.end()) {
            queue_wait_ps = (now_ps > it_enq->second) ? (now_ps - it_enq->second) : 0;
            enqueue_ps_.erase(it_enq);
        }

        auto* ext = gp->get_extension<Axi4Extension>();
        uint64_t size_bytes = (ext != nullptr) ? ext->size_bytes : gp->get_data_length();
        uint64_t local_beats = (ext != nullptr) ? ext->burst_beats
                                                : ((size_bytes + local_beat_bytes - 1ULL) / local_beat_bytes);
        uint64_t bb_beats = (size_bytes + bb_beat_bytes - 1ULL) / bb_beat_bytes;
        saved_local_beats_[gp] = local_beats;

        // Forward CDC synchronization into backbone clock domain + Store-and-Forward packing
        uint64_t cdc_fwd_ps = static_cast<uint64_t>(spec_.cdc_sync_cycles) * backbone_clk_ps_;
        uint64_t p_cyc = 0;
        uint64_t pack_ps = compute_pack_delay_ps(local_beat_bytes, bb_beat_bytes, local_beats, p_cyc);
        pack_cycles_ += p_cyc;
        uint64_t fwd_delay_ps = cdc_fwd_ps + pack_ps;
        if (fwd_delay_ps > 0) {
            wait(sc_core::sc_time(static_cast<double>(fwd_delay_ps), sc_core::SC_PS));
        }

        if (ext != nullptr) {
            ext->bridge_ps += queue_wait_ps + fwd_delay_ps;
            ext->arb_wait_ps += queue_wait_ps;
            ext->req_xfer_ps += fwd_delay_ps;
            ext->burst_beats = bb_beats;
        }

        tlm::tlm_phase fw_phase = tlm::BEGIN_REQ;
        sc_core::sc_time fw_delay = sc_core::SC_ZERO_TIME;
        tlm::tlm_sync_enum status = init_socket->nb_transport_fw(*gp, fw_phase, fw_delay);
        if (status == tlm::TLM_ACCEPTED) {
            waiting_bb_end_req_ = true;
            while (waiting_bb_end_req_) {
                wait(bb_end_req_event_);
            }
        }
    }
}

tlm::tlm_sync_enum BridgeSC::nb_transport_bw(
    tlm::tlm_generic_payload& gp,
    tlm::tlm_phase& phase,
    sc_core::sc_time& delay) {
    if (phase == tlm::END_REQ) {
        waiting_bb_end_req_ = false;
        bb_end_req_event_.notify(delay);
        return tlm::TLM_ACCEPTED;
    }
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
        auto it = saved_local_beats_.find(&gp);
        if (it != saved_local_beats_.end()) {
            if (ext != nullptr) {
                ext->burst_beats = it->second;
            }
            saved_local_beats_.erase(it);
        }
        if (ext != nullptr) {
            ext->bridge_ps += cdc_ret_ps;
        }

        inflight_ = std::max(0, inflight_ - 1);
        if (!deferred_end_req_.empty() && inflight_ < spec_.fifo_depth) {
            auto* blocked_gp = deferred_end_req_.front();
            deferred_end_req_.pop_front();
            inflight_++;
            fwd_queue_.push_back(blocked_gp);
            fwd_event_.notify(sc_core::SC_ZERO_TIME);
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
    uint64_t local_beat_bytes = static_cast<uint64_t>(std::max(1, spec_.local_width_bits / 8));
    uint64_t bb_beat_bytes = static_cast<uint64_t>(std::max(1, backbone_width_bits_ / 8));
    uint64_t size_bytes = (ext != nullptr) ? ext->size_bytes : gp.get_data_length();
    uint64_t local_beats = (ext != nullptr) ? ext->burst_beats
                                            : ((size_bytes + local_beat_bytes - 1ULL) / local_beat_bytes);
    uint64_t bb_beats = (size_bytes + bb_beat_bytes - 1ULL) / bb_beat_bytes;

    uint64_t cdc_ps = static_cast<uint64_t>(spec_.cdc_sync_cycles) * (backbone_clk_ps_ + local_clk_ps_);
    uint64_t p_cyc = 0;
    uint64_t pack_ps = compute_pack_delay_ps(local_beat_bytes, bb_beat_bytes, local_beats, p_cyc);
    pack_cycles_ += p_cyc;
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
