#include "heterobus/topologies/interconnect.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace heterobus {

InterconnectSC::InterconnectSC(
    sc_core::sc_module_name name,
    const ArchitectureSpec& arch,
    PerfettoExporter* trace_exporter)
    : sc_core::sc_module(name),
      active_master_sig(-1),
      pending_reqs_sig(0),
      arch_(arch),
      trace_exporter_(trace_exporter),
      t_clk_ps_(arch.clk_period_ps()),
      resp_peq_(this, &InterconnectSC::resp_peq_cb) {
    // Identify local masters behind BusBridgeAT in hierarchical topology
    if (arch_.topology == "hierarchical_bus") {
        for (size_t i = 0; i < arch_.masters.size(); ++i) {
            if (std::find(
                    arch_.bridge.local_masters.begin(),
                    arch_.bridge.local_masters.end(),
                    arch_.masters[i].id) != arch_.bridge.local_masters.end()) {
                local_master_indices_.insert(static_cast<int>(i));
            }
        }
    }

    // Create tagged target sockets (one per master)
    master_fifo_occ_.assign(arch_.masters.size(), 0);
    deferred_end_req_.resize(arch_.masters.size());
    for (size_t i = 0; i < arch_.masters.size(); ++i) {
        auto sock = std::make_unique<tlm_utils::simple_target_socket_tagged<InterconnectSC>>(
            ("tsock_" + std::to_string(i)).c_str());
        sock->register_nb_transport_fw(this, &InterconnectSC::nb_transport_fw, static_cast<int>(i));
        sock->register_b_transport(this, &InterconnectSC::b_transport, static_cast<int>(i));
        target_sockets.push_back(std::move(sock));
    }

    // Create tagged initiator sockets (one per slave)
    for (size_t j = 0; j < arch_.slaves.size(); ++j) {
        auto sock = std::make_unique<tlm_utils::simple_initiator_socket_tagged<InterconnectSC>>(
            ("isock_" + std::to_string(j)).c_str());
        sock->register_nb_transport_bw(this, &InterconnectSC::nb_transport_bw, static_cast<int>(j));
        init_sockets.push_back(std::move(sock));
    }

    // Number of independent arbitrated channels:
    // - shared_bus / hierarchical_bus: 1 (unified) or 2 (split R/W)
    // - crossbar: num_slaves (unified) or 2 * num_slaves (split R/W per slave port)
    size_t num_ports = (arch_.topology == "crossbar") ? arch_.slaves.size() : 1;
    size_t rw_mult = arch_.split_rw_channels ? 2 : 1;
    size_t num_channels = num_ports * rw_mult;

    for (size_t c = 0; c < num_channels; ++c) {
        auto ch = std::make_unique<ChannelState>();
        ch->arbiter = create_arbiter(
            arch_.arbiter,
            arch_.masters,
            arch_.arbiter_quantum_bytes,
            arch_.arbiter_aging_cycles);
        channels_.push_back(std::move(ch));
        resp_queues_.emplace_back();
        resp_events_.push_back(std::make_unique<sc_core::sc_event>());

        sc_core::sc_spawn(
            [this, c]() { channel_scheduler_thread(c); },
            ("ch_sched_" + std::to_string(c)).c_str());
        sc_core::sc_spawn(
            [this, c]() { resp_dispatch_thread(c); },
            ("resp_disp_" + std::to_string(c)).c_str());
    }
}

int InterconnectSC::decode_slave(uint64_t addr) const {
    for (size_t j = 0; j < arch_.slaves.size(); ++j) {
        const auto& s = arch_.slaves[j];
        if (addr >= s.base_addr && addr < s.base_addr + s.size_bytes) {
            return static_cast<int>(j);
        }
    }
    return 0;
}

size_t InterconnectSC::channel_id_for(int slave_idx, bool is_write) const {
    size_t port = (arch_.topology == "crossbar") ? static_cast<size_t>(slave_idx) : 0;
    if (arch_.split_rw_channels) {
        return port * 2 + (is_write ? 1 : 0);
    }
    return port;
}

uint64_t InterconnectSC::compute_bridge_overhead_ps(
    const Axi4Extension& ext,
    uint64_t& pack_cycles_out) const {
    pack_cycles_out = 0;
    if (arch_.topology != "hierarchical_bus") return 0;
    if (local_master_indices_.find(ext.master_idx) == local_master_indices_.end()) return 0;

    uint64_t local_clk_ps = static_cast<uint64_t>(std::llround(1000000.0 / arch_.bridge.local_freq_mhz));
    uint64_t local_beat_bytes = std::max<uint64_t>(1, static_cast<uint64_t>(arch_.bridge.local_width_bits / 8));
    uint64_t wide_beat_bytes = std::max<uint64_t>(1, arch_.beat_bytes());

    // CDC sync delay: forward (into backbone domain) + return (into local domain)
    uint64_t cdc_ps = static_cast<uint64_t>(arch_.bridge.cdc_sync_cycles) * (t_clk_ps_ + local_clk_ps);

    // Upsizer / Downsizer beat packing (Store-and-Forward)
    uint64_t local_beats = (ext.size_bytes + local_beat_bytes - 1ULL) / local_beat_bytes;
    uint64_t pack_ps = 0;
    if (arch_.bridge.store_and_forward) {
        if (local_beat_bytes < wide_beat_bytes) {
            // Upsizer: must accumulate ratio narrow beats to form 1 wide beat
            uint64_t ratio = (wide_beat_bytes + local_beat_bytes - 1ULL) / local_beat_bytes;
            pack_cycles_out = std::min(local_beats, ratio);
            pack_ps = pack_cycles_out * local_clk_ps;
        } else if (local_beat_bytes > wide_beat_bytes) {
            // Downsizer: splits wide beat into multiple narrow backbone beats
            uint64_t ratio = (local_beat_bytes + wide_beat_bytes - 1ULL) / wide_beat_bytes;
            pack_cycles_out = ratio;
            pack_ps = pack_cycles_out * t_clk_ps_;
        }
    }
    return cdc_ps + pack_ps;
}

uint64_t InterconnectSC::tdma_wasted_cycles() const {
    uint64_t sum = 0;
    for (const auto& ch : channels_) {
        sum += ch->arbiter->wasted_cycles();
    }
    return sum;
}

tlm::tlm_sync_enum InterconnectSC::nb_transport_fw(
    int master_idx,
    tlm::tlm_generic_payload& gp,
    tlm::tlm_phase& phase,
    sc_core::sc_time& delay) {
    if (phase == tlm::BEGIN_REQ) {
        auto* ext = gp.get_extension<Axi4Extension>();
        int slave_idx = decode_slave(gp.get_address());
        bool is_write = gp.is_write();
        if (ext != nullptr) {
            ext->master_idx = master_idx;
            ext->slave_idx = slave_idx;
            ext->slave_id = arch_.slaves[slave_idx].id;
            ext->is_write = is_write;
        }
        inflight_master_[&gp] = master_idx;

        size_t ch_idx = channel_id_for(slave_idx, is_write);
        uint64_t now_ps = static_cast<uint64_t>(
            (sc_core::sc_time_stamp() + delay).to_seconds() * 1e12 + 0.5);

        PendingReq pr;
        pr.gp = &gp;
        pr.master_idx = master_idx;
        pr.slave_idx = slave_idx;
        pr.enqueue_ps = now_ps;
        pr.is_write = is_write;

        bool has_fifo_space = (master_fifo_occ_[master_idx] < arch_.ingress_fifo_depth);
        master_fifo_occ_[master_idx]++;
        total_pending_++;
        pending_reqs_sig = total_pending_;

        if (has_fifo_space) {
            pr.end_req_sent = true;
            channels_[ch_idx]->queue.push_back(pr);
            channels_[ch_idx]->kick_event.notify(delay);
            phase = tlm::END_REQ;
            return tlm::TLM_UPDATED;
        } else {
            // Bounded ingress FIFO full -> delay END_REQ backpressure
            pr.end_req_sent = false;
            channels_[ch_idx]->queue.push_back(pr);
            deferred_end_req_[master_idx].push_back(&gp);
            channels_[ch_idx]->kick_event.notify(delay);
            return tlm::TLM_ACCEPTED;
        }
    }
    if (phase == tlm::END_RESP) {
        return tlm::TLM_COMPLETED;
    }
    return tlm::TLM_ACCEPTED;
}

tlm::tlm_sync_enum InterconnectSC::nb_transport_bw(
    int /*slave_idx*/,
    tlm::tlm_generic_payload& gp,
    tlm::tlm_phase& phase,
    sc_core::sc_time& delay) {
    if (phase == tlm::BEGIN_RESP) {
        resp_peq_.notify(gp, phase, delay);
        return tlm::TLM_ACCEPTED;
    }
    return tlm::TLM_ACCEPTED;
}

void InterconnectSC::resp_peq_cb(tlm::tlm_generic_payload& gp, const tlm::tlm_phase& phase) {
    if (phase == tlm::BEGIN_RESP) {
        auto* ext = gp.get_extension<Axi4Extension>();
        int slave_idx = (ext != nullptr) ? ext->slave_idx : 0;
        bool is_write = gp.is_write();
        size_t ch_idx = channel_id_for(slave_idx, is_write);
        resp_queues_[ch_idx].push_back(&gp);
        resp_events_[ch_idx]->notify(sc_core::SC_ZERO_TIME);
    }
}

void InterconnectSC::channel_scheduler_thread(size_t ch_idx) {
    auto& ch = *channels_[ch_idx];
    uint64_t last_idle_ps = UINT64_MAX;
    while (true) {
        while (ch.queue.empty()) {
            wait(ch.kick_event);
        }
        if (!arch_.split_rw_channels) {
            while (ch.data_bus_busy) {
                wait(ch.data_bus_free_event);
            }
        }
        uint64_t now_ps = static_cast<uint64_t>(sc_core::sc_time_stamp().to_seconds() * 1e12 + 0.5);

        std::vector<ArbRequest> cands;
        cands.reserve(ch.queue.size());
        for (size_t i = 0; i < ch.queue.size(); ++i) {
            const auto& pr = ch.queue[i];
            auto* ext = pr.gp->get_extension<Axi4Extension>();
            ArbRequest ar;
            ar.queue_index = i;
            ar.master_idx = pr.master_idx;
            ar.priority = (ext != nullptr) ? ext->priority : 0;
            ar.weight = (ext != nullptr) ? ext->weight : 1;
            ar.qos = (ext != nullptr) ? ext->qos : 0;
            ar.bytes = (ext != nullptr) ? ext->size_bytes : pr.gp->get_data_length();
            ar.enqueue_ps = pr.enqueue_ps;
            cands.push_back(ar);
        }

        int win = ch.arbiter->select(cands, now_ps, t_clk_ps_);
        if (win < 0) {
            // Non-work-conserving TDMA empty slot: sleep until slot end (or owner arrival)
            uint64_t wait_ps = ch.arbiter->next_slot_wait_ps(now_ps, t_clk_ps_);
            if (wait_ps == 0) wait_ps = t_clk_ps_;
            if (last_idle_ps == now_ps) {
                // Prevent zero-time livelock if another non-owner arrived in the same delta cycle
                wait(sc_core::sc_time(static_cast<double>(t_clk_ps_), sc_core::SC_PS));
            } else {
                last_idle_ps = now_ps;
                wait(sc_core::sc_time(static_cast<double>(wait_ps), sc_core::SC_PS), ch.kick_event);
            }
            uint64_t after_ps = static_cast<uint64_t>(sc_core::sc_time_stamp().to_seconds() * 1e12 + 0.5);
            if (after_ps > now_ps && t_clk_ps_ > 0) {
                uint64_t wasted = (after_ps - now_ps + t_clk_ps_ - 1ULL) / t_clk_ps_;
                ch.arbiter->add_wasted_cycles(wasted);
            }
            continue;
        }
        last_idle_ps = UINT64_MAX;

        PendingReq chosen = ch.queue[static_cast<size_t>(win)];
        ch.queue.erase(ch.queue.begin() + win);

        // Release ingress FIFO slot and unblock any backpressured END_REQ
        master_fifo_occ_[chosen.master_idx] = std::max(0, master_fifo_occ_[chosen.master_idx] - 1);
        total_pending_ = std::max(0, total_pending_ - 1);
        pending_reqs_sig = total_pending_;
        if (!deferred_end_req_[chosen.master_idx].empty() &&
            master_fifo_occ_[chosen.master_idx] < arch_.ingress_fifo_depth) {
            auto* blocked_gp = deferred_end_req_[chosen.master_idx].front();
            deferred_end_req_[chosen.master_idx].pop_front();
            tlm::tlm_phase p = tlm::END_REQ;
            sc_core::sc_time z = sc_core::SC_ZERO_TIME;
            (*target_sockets[chosen.master_idx])->nb_transport_bw(*blocked_gp, p, z);
        }

        auto* ext = chosen.gp->get_extension<Axi4Extension>();
        uint64_t n_beats = (ext != nullptr) ? ext->burst_beats : 1;
        uint64_t contention_ps = (now_ps > chosen.enqueue_ps) ? (now_ps - chosen.enqueue_ps) : 0;

        uint64_t pack_cycles = 0;
        uint64_t bridge_ps = (ext != nullptr) ? compute_bridge_overhead_ps(*ext, pack_cycles) : 0;
        bridge_pack_cycles_ += pack_cycles;

        // AXI4 asymmetric request-side channel occupancy:
        // READ:  (c_arb + c_addr) * t_clk
        // WRITE: (c_arb + c_addr + n_beats) * t_clk
        uint64_t req_cycles = static_cast<uint64_t>(arch_.c_arb_cycles + arch_.c_addr_cycles) +
                              (chosen.is_write ? n_beats : 0ULL);
        uint64_t req_ps = req_cycles * t_clk_ps_ + bridge_ps;

        if (ext != nullptr) {
            ext->grant_ps = now_ps;
            ext->contention_ps += contention_ps;
            ext->bridge_ps = bridge_ps;
            ext->transfer_ps += req_ps;
        }

        if (!arch_.split_rw_channels) {
            ch.data_bus_busy = true;
        }
        active_master_sig = chosen.master_idx;
        total_busy_ps_ += req_ps;
        wait(sc_core::sc_time(static_cast<double>(req_ps), sc_core::SC_PS));
        if (!arch_.split_rw_channels) {
            ch.data_bus_busy = false;
            ch.data_bus_free_event.notify(sc_core::SC_ZERO_TIME);
        }

        // Forward BEGIN_REQ to slave memory target
        tlm::tlm_phase fw_phase = tlm::BEGIN_REQ;
        sc_core::sc_time fw_delay = sc_core::SC_ZERO_TIME;
        (*init_sockets[chosen.slave_idx])->nb_transport_fw(*chosen.gp, fw_phase, fw_delay);

        // Yield 1 delta cycle when half-duplex bus has pending responses to prevent request starvation of responses
        if (!arch_.split_rw_channels && !resp_queues_[ch_idx].empty()) {
            wait(sc_core::SC_ZERO_TIME);
        }
        continue;
    }
}

void InterconnectSC::resp_dispatch_thread(size_t ch_idx) {
    auto& ch = *channels_[ch_idx];
    while (true) {
        while (resp_queues_[ch_idx].empty()) {
            wait(*resp_events_[ch_idx]);
        }
        if (!arch_.split_rw_channels) {
            while (ch.data_bus_busy) {
                wait(ch.data_bus_free_event);
            }
            ch.data_bus_busy = true;
        }
        tlm::tlm_generic_payload* gp = resp_queues_[ch_idx].front();
        resp_queues_[ch_idx].pop_front();

        auto* ext = gp->get_extension<Axi4Extension>();
        bool is_write = gp->is_write();
        uint64_t n_beats = (ext != nullptr) ? ext->burst_beats : 1;

        // AXI4 asymmetric response-side channel occupancy:
        // READ:  R data beats = n_beats * t_clk
        // WRITE: B response   = c_bresp * t_clk
        uint64_t resp_cycles = is_write ? static_cast<uint64_t>(arch_.c_bresp_cycles) : n_beats;
        uint64_t resp_ps = resp_cycles * t_clk_ps_;

        if (ext != nullptr) {
            ext->transfer_ps += resp_ps;
        }
        total_busy_ps_ += resp_ps;
        wait(sc_core::sc_time(static_cast<double>(resp_ps), sc_core::SC_PS));
        if (!arch_.split_rw_channels) {
            ch.data_bus_busy = false;
            ch.data_bus_free_event.notify(sc_core::SC_ZERO_TIME);
        }

        auto it = inflight_master_.find(gp);
        int master_idx = (it != inflight_master_.end()) ? it->second : 0;
        if (it != inflight_master_.end()) {
            inflight_master_.erase(it);
        }

        tlm::tlm_phase bw_phase = tlm::BEGIN_RESP;
        sc_core::sc_time bw_delay = sc_core::SC_ZERO_TIME;
        (*target_sockets[master_idx])->nb_transport_bw(*gp, bw_phase, bw_delay);

        // Send END_RESP to slave
        int slave_idx = (ext != nullptr) ? ext->slave_idx : 0;
        tlm::tlm_phase end_p = tlm::END_RESP;
        sc_core::sc_time z = sc_core::SC_ZERO_TIME;
        (*init_sockets[slave_idx])->nb_transport_fw(*gp, end_p, z);
    }
}

void InterconnectSC::b_transport(
    int master_idx,
    tlm::tlm_generic_payload& gp,
    sc_core::sc_time& delay) {
    // TLM-LT path: zero bus queuing contention, fast quantum-keeper baseline
    auto* ext = gp.get_extension<Axi4Extension>();
    int slave_idx = decode_slave(gp.get_address());
    bool is_write = gp.is_write();
    uint64_t n_beats = (ext != nullptr) ? ext->burst_beats : 1;
    uint64_t pack_cycles = 0;
    uint64_t bridge_ps = 0;
    if (ext != nullptr) {
        ext->master_idx = master_idx;
        ext->slave_idx = slave_idx;
        ext->slave_id = arch_.slaves[slave_idx].id;
        ext->is_write = is_write;
        bridge_ps = compute_bridge_overhead_ps(*ext, pack_cycles);
        ext->bridge_ps = bridge_ps;
    }
    bridge_pack_cycles_ += pack_cycles;

    uint64_t bus_cycles = static_cast<uint64_t>(arch_.c_arb_cycles + arch_.c_addr_cycles) +
                          n_beats + (is_write ? static_cast<uint64_t>(arch_.c_bresp_cycles) : 0ULL);
    uint64_t bus_ps = bus_cycles * t_clk_ps_ + bridge_ps;
    if (ext != nullptr) {
        ext->transfer_ps = bus_ps;
    }
    total_busy_ps_ += bus_ps;
    delay += sc_core::sc_time(static_cast<double>(bus_ps), sc_core::SC_PS);
    (*init_sockets[slave_idx])->b_transport(gp, delay);
}

}  // namespace heterobus
