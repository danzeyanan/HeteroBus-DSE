#include "heterobus/topologies/interconnect.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace heterobus {

InterconnectSC::InterconnectSC(
    sc_core::sc_module_name name,
    const ArchitectureSpec& arch,
    PerfettoExporter* trace_exporter,
    std::vector<std::vector<PortAddressRange>> port_ranges)
    : sc_core::sc_module(name),
      active_master_sig(-1),
      pending_reqs_sig(0),
      arch_(arch),
      trace_exporter_(trace_exporter),
      t_clk_ps_(arch.clk_period_ps()),
      port_ranges_(std::move(port_ranges)),
      resp_peq_(this, &InterconnectSC::resp_peq_cb) {
    if (port_ranges_.empty()) {
        for (const auto& s : arch_.slaves) {
            port_ranges_.push_back({PortAddressRange{s.base_addr, s.size_bytes}});
        }
    }

    master_fifo_occ_.assign(arch_.masters.size(), 0);
    blocked_ingress_.resize(arch_.masters.size());
    for (size_t i = 0; i < arch_.masters.size(); ++i) {
        auto sock = std::make_unique<tlm_utils::simple_target_socket_tagged<InterconnectSC>>(
            ("tsock_" + std::to_string(i)).c_str());
        sock->register_nb_transport_fw(this, &InterconnectSC::nb_transport_fw, static_cast<int>(i));
        sock->register_b_transport(this, &InterconnectSC::b_transport, static_cast<int>(i));
        target_sockets.push_back(std::move(sock));
    }

    size_t num_out_ports = port_ranges_.size();
    for (size_t j = 0; j < num_out_ports; ++j) {
        auto sock = std::make_unique<tlm_utils::simple_initiator_socket_tagged<InterconnectSC>>(
            ("isock_" + std::to_string(j)).c_str());
        sock->register_nb_transport_bw(this, &InterconnectSC::nb_transport_bw, static_cast<int>(j));
        init_sockets.push_back(std::move(sock));
    }

    // Independent arbitrated channels:
    // - shared_bus: 1 (unified) or 2 (split R/W)
    // - crossbar: num_out_ports (unified) or 2 * num_out_ports (split R/W)
    size_t num_ports = (arch_.topology == "crossbar") ? std::max<size_t>(1, num_out_ports) : 1;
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

int InterconnectSC::decode_slave_port(uint64_t addr) const {
    for (size_t p = 0; p < port_ranges_.size(); ++p) {
        for (const auto& r : port_ranges_[p]) {
            if (addr >= r.base_addr && addr < r.base_addr + r.size_bytes) {
                return static_cast<int>(p);
            }
        }
    }
    return -1;
}

size_t InterconnectSC::channel_id_for(int slave_port, bool is_write) const {
    size_t port = (arch_.topology == "crossbar") ? static_cast<size_t>(slave_port) : 0;
    if (arch_.split_rw_channels) {
        return port * 2 + (is_write ? 1 : 0);
    }
    return port;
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
        int slave_port = decode_slave_port(gp.get_address());
        bool is_write = gp.is_write();
        if (slave_port < 0) {
            // M5: Unmapped address decode error -> explicit TLM_ADDRESS_ERROR_RESPONSE
            address_errors_++;
            gp.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
            inflight_master_[&gp] = master_idx;
            inflight_slave_port_[&gp] = 0;
            tlm::tlm_phase bw_p = tlm::BEGIN_RESP;
            sc_core::sc_time bw_d = delay + sc_core::sc_time(static_cast<double>(t_clk_ps_), sc_core::SC_PS);
            resp_peq_.notify(gp, bw_p, bw_d);
            phase = tlm::END_REQ;
            return tlm::TLM_UPDATED;
        }

        if (ext != nullptr) {
            ext->master_idx = master_idx;
            ext->slave_idx = slave_port;
            if (static_cast<size_t>(slave_port) < arch_.slaves.size() && ext->slave_id.empty()) {
                ext->slave_id = arch_.slaves[slave_port].id;
            }
            ext->is_write = is_write;
        }
        inflight_master_[&gp] = master_idx;
        inflight_slave_port_[&gp] = slave_port;

        size_t ch_idx = channel_id_for(slave_port, is_write);
        uint64_t now_ps = static_cast<uint64_t>(
            (sc_core::sc_time_stamp() + delay).to_seconds() * 1e12 + 0.5);

        PendingReq pr;
        pr.gp = &gp;
        pr.master_idx = master_idx;
        pr.slave_port = slave_port;
        pr.enqueue_ps = now_ps;
        pr.is_write = is_write;

        total_pending_++;
        pending_reqs_sig = total_pending_;

        if (master_fifo_occ_[master_idx] < arch_.ingress_fifo_depth) {
            master_fifo_occ_[master_idx]++;
            channels_[ch_idx]->queue.push_back(pr);
            channels_[ch_idx]->kick_event.notify(delay);
            phase = tlm::END_REQ;
            return tlm::TLM_UPDATED;
        } else {
            // M6: Truly bounded ingress FIFO -> stage in blocked_ingress_, NOT arbiter queue
            blocked_ingress_[master_idx].push_back(BlockedIngressReq{pr, ch_idx});
            return tlm::TLM_ACCEPTED;
        }
    }
    if (phase == tlm::END_RESP) {
        return tlm::TLM_COMPLETED;
    }
    return tlm::TLM_ACCEPTED;
}

tlm::tlm_sync_enum InterconnectSC::nb_transport_bw(
    int slave_port,
    tlm::tlm_generic_payload& gp,
    tlm::tlm_phase& phase,
    sc_core::sc_time& delay) {
    if (phase == tlm::BEGIN_RESP) {
        inflight_slave_port_[&gp] = slave_port;
        resp_peq_.notify(gp, phase, delay);
        return tlm::TLM_ACCEPTED;
    }
    return tlm::TLM_ACCEPTED;
}

void InterconnectSC::resp_peq_cb(tlm::tlm_generic_payload& gp, const tlm::tlm_phase& phase) {
    if (phase == tlm::BEGIN_RESP) {
        auto it_sp = inflight_slave_port_.find(&gp);
        int slave_port = (it_sp != inflight_slave_port_.end()) ? it_sp->second : 0;
        bool is_write = gp.is_write();
        size_t ch_idx = channel_id_for(slave_port, is_write);
        uint64_t now_ps = static_cast<uint64_t>(sc_core::sc_time_stamp().to_seconds() * 1e12 + 0.5);
        resp_queues_[ch_idx].push_back(PendingResp{&gp, slave_port, now_ps});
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
            uint64_t wait_ps = ch.arbiter->next_slot_wait_ps(now_ps, t_clk_ps_);
            if (wait_ps == 0) wait_ps = t_clk_ps_;
            if (last_idle_ps == now_ps) {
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

        // Release ingress FIFO slot & admit one blocked request from same master (M6)
        master_fifo_occ_[chosen.master_idx] = std::max(0, master_fifo_occ_[chosen.master_idx] - 1);
        total_pending_ = std::max(0, total_pending_ - 1);
        pending_reqs_sig = total_pending_;
        if (!blocked_ingress_[chosen.master_idx].empty() &&
            master_fifo_occ_[chosen.master_idx] < arch_.ingress_fifo_depth) {
            auto blk = blocked_ingress_[chosen.master_idx].front();
            blocked_ingress_[chosen.master_idx].pop_front();
            master_fifo_occ_[chosen.master_idx]++;
            channels_[blk.ch_idx]->queue.push_back(blk.req);
            channels_[blk.ch_idx]->kick_event.notify(sc_core::SC_ZERO_TIME);
            tlm::tlm_phase p = tlm::END_REQ;
            sc_core::sc_time z = sc_core::SC_ZERO_TIME;
            (*target_sockets[chosen.master_idx])->nb_transport_bw(*blk.req.gp, p, z);
        }

        auto* ext = chosen.gp->get_extension<Axi4Extension>();
        uint64_t n_beats = (ext != nullptr) ? ext->burst_beats : 1;
        uint64_t contention_ps = (now_ps > chosen.enqueue_ps) ? (now_ps - chosen.enqueue_ps) : 0;

        // AXI4 asymmetric request-side channel occupancy:
        // READ:  (c_arb + c_addr) * t_clk
        // WRITE: (c_arb + c_addr + n_beats) * t_clk
        uint64_t req_cycles = static_cast<uint64_t>(arch_.c_arb_cycles + arch_.c_addr_cycles) +
                              (chosen.is_write ? n_beats : 0ULL);
        uint64_t req_ps = req_cycles * t_clk_ps_;

        if (ext != nullptr) {
            if (!ext->has_grant) {
                ext->grant_ps = now_ps;
                ext->has_grant = true;
            }
            ext->arb_wait_ps += contention_ps;
            ext->contention_ps += contention_ps;
            ext->req_xfer_ps += req_ps;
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

        if (ext != nullptr) {
            ext->req_done_ps = static_cast<uint64_t>(sc_core::sc_time_stamp().to_seconds() * 1e12 + 0.5);
        }

        tlm::tlm_phase fw_phase = tlm::BEGIN_REQ;
        sc_core::sc_time fw_delay = sc_core::SC_ZERO_TIME;
        (*init_sockets[chosen.slave_port])->nb_transport_fw(*chosen.gp, fw_phase, fw_delay);

        if (!arch_.split_rw_channels && !resp_queues_[ch_idx].empty()) {
            wait(sc_core::SC_ZERO_TIME);
        }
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
        PendingResp pr = resp_queues_[ch_idx].front();
        resp_queues_[ch_idx].pop_front();
        tlm::tlm_generic_payload* gp = pr.gp;

        uint64_t grant_ps = static_cast<uint64_t>(sc_core::sc_time_stamp().to_seconds() * 1e12 + 0.5);
        uint64_t rwait_ps = (grant_ps > pr.enqueue_ps) ? (grant_ps - pr.enqueue_ps) : 0;

        auto* ext = gp->get_extension<Axi4Extension>();
        bool is_write = gp->is_write();
        uint64_t n_beats = (ext != nullptr) ? ext->burst_beats : 1;

        uint64_t resp_cycles = (gp->get_response_status() == tlm::TLM_ADDRESS_ERROR_RESPONSE)
                                   ? 1ULL
                                   : (is_write ? static_cast<uint64_t>(arch_.c_bresp_cycles) : n_beats);
        uint64_t resp_ps = resp_cycles * t_clk_ps_;

        if (ext != nullptr) {
            ext->resp_wait_ps += rwait_ps;
            ext->resp_grant_ps = grant_ps;
            ext->resp_xfer_ps += resp_ps;
            ext->transfer_ps += resp_ps;
        }
        total_busy_ps_ += resp_ps;
        wait(sc_core::sc_time(static_cast<double>(resp_ps), sc_core::SC_PS));
        if (!arch_.split_rw_channels) {
            ch.data_bus_busy = false;
            ch.data_bus_free_event.notify(sc_core::SC_ZERO_TIME);
        }

        auto it_m = inflight_master_.find(gp);
        int master_idx = (it_m != inflight_master_.end()) ? it_m->second : 0;
        if (it_m != inflight_master_.end()) {
            inflight_master_.erase(it_m);
        }
        inflight_slave_port_.erase(gp);

        tlm::tlm_phase bw_phase = tlm::BEGIN_RESP;
        sc_core::sc_time bw_delay = sc_core::SC_ZERO_TIME;
        (*target_sockets[master_idx])->nb_transport_bw(*gp, bw_phase, bw_delay);

        if (gp->get_response_status() != tlm::TLM_ADDRESS_ERROR_RESPONSE) {
            tlm::tlm_phase end_p = tlm::END_RESP;
            sc_core::sc_time z = sc_core::SC_ZERO_TIME;
            (*init_sockets[pr.slave_port])->nb_transport_fw(*gp, end_p, z);
        }
    }
}

void InterconnectSC::b_transport(
    int master_idx,
    tlm::tlm_generic_payload& gp,
    sc_core::sc_time& delay) {
    auto* ext = gp.get_extension<Axi4Extension>();
    int slave_port = decode_slave_port(gp.get_address());
    if (slave_port < 0) {
        address_errors_++;
        gp.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }
    bool is_write = gp.is_write();
    uint64_t n_beats = (ext != nullptr) ? ext->burst_beats : 1;
    if (ext != nullptr) {
        ext->master_idx = master_idx;
        ext->slave_idx = slave_port;
        if (static_cast<size_t>(slave_port) < arch_.slaves.size() && ext->slave_id.empty()) {
            ext->slave_id = arch_.slaves[slave_port].id;
        }
        ext->is_write = is_write;
    }

    uint64_t bus_cycles = static_cast<uint64_t>(arch_.c_arb_cycles + arch_.c_addr_cycles) +
                          n_beats + (is_write ? static_cast<uint64_t>(arch_.c_bresp_cycles) : 0ULL);
    uint64_t bus_ps = bus_cycles * t_clk_ps_;
    if (ext != nullptr) {
        ext->transfer_ps += bus_ps;
        ext->req_xfer_ps += bus_ps;
    }
    total_busy_ps_ += bus_ps;
    delay += sc_core::sc_time(static_cast<double>(bus_ps), sc_core::SC_PS);
    (*init_sockets[slave_port])->b_transport(gp, delay);
}

}  // namespace heterobus
