#include "heterobus/initiators/hetero_initiator.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace heterobus {

namespace {

struct SweepEvent {
    uint64_t time_ps = 0;
    int state_id = 0;  // 0=Compute, 1=OutstandingStall, 2=Contention, 3=Transfer
    int delta = 0;     // +1 start, -1 end
};

}  // namespace

HeteroInitiatorSC::HeteroInitiatorSC(
    sc_core::sc_module_name name,
    int master_idx,
    const MasterSpec& spec,
    const ArchitectureSpec& arch,
    std::vector<TaskNodeSpec> tasks,
    SharedDagState* dag_state,
    AxiPayloadPool* pool,
    PerfettoExporter* trace_exporter,
    double quantum_ns)
    : sc_core::sc_module(name),
      socket("socket"),
      master_idx_(master_idx),
      spec_(spec),
      arch_(arch),
      tasks_(std::move(tasks)),
      dag_state_(dag_state),
      pool_(pool),
      trace_exporter_(trace_exporter),
      quantum_ns_(quantum_ns) {
    socket.register_nb_transport_bw(this, &HeteroInitiatorSC::nb_transport_bw);
    SC_THREAD(run_thread);
}

QuadrantWallPs HeteroInitiatorSC::compute_orthogonal_quadrants() const {
    std::vector<SweepEvent> events;
    events.reserve(
        2 * (compute_intervals_.size() + stall_intervals_.size() +
             contention_intervals_.size() + transfer_intervals_.size()));

    auto push_all = [&](const std::vector<std::pair<uint64_t, uint64_t>>& ivs, int sid) {
        for (const auto& iv : ivs) {
            if (iv.second > iv.first) {
                events.push_back({iv.first, sid, +1});
                events.push_back({iv.second, sid, -1});
            }
        }
    };
    push_all(compute_intervals_, 0);
    push_all(stall_intervals_, 1);
    push_all(contention_intervals_, 2);
    push_all(transfer_intervals_, 3);

    if (events.empty()) {
        return {};
    }

    std::sort(events.begin(), events.end(), [](const SweepEvent& a, const SweepEvent& b) {
        return a.time_ps < b.time_ps;
    });

    QuadrantWallPs out;
    int active[4] = {0, 0, 0, 0};
    size_t i = 0;
    uint64_t prev_t = events[0].time_ps;

    while (i < events.size()) {
        uint64_t cur_t = events[i].time_ps;
        if (cur_t > prev_t) {
            uint64_t dt = cur_t - prev_t;
            // Strict residency priority: Compute > Contention > Transfer > OutstandingStall
            // (active bus beats & arbitration contention take precedence over outstanding-ID wait)
            if (active[0] > 0) {
                out.compute_ps += dt;
            } else if (active[2] > 0) {
                out.contention_ps += dt;
            } else if (active[3] > 0) {
                out.transfer_ps += dt;
            } else if (active[1] > 0) {
                out.stall_ps += dt;
            }
            prev_t = cur_t;
        }
        while (i < events.size() && events[i].time_ps == cur_t) {
            active[events[i].state_id] += events[i].delta;
            ++i;
        }
    }
    return out;
}

tlm::tlm_sync_enum HeteroInitiatorSC::nb_transport_bw(
    tlm::tlm_generic_payload& gp,
    tlm::tlm_phase& phase,
    sc_core::sc_time& /*delay*/) {
    if (phase == tlm::END_REQ) {
        waiting_end_req_ = false;
        end_req_event_.notify(sc_core::SC_ZERO_TIME);
        return tlm::TLM_ACCEPTED;
    }
    if (phase == tlm::BEGIN_RESP) {
        auto* ext = gp.get_extension<Axi4Extension>();
        uint64_t now_ps = static_cast<uint64_t>(sc_core::sc_time_stamp().to_seconds() * 1e12 + 0.5);
        if (ext != nullptr) {
            ext->complete_ps = now_ps;
            uint64_t lat_ps = (now_ps >= ext->issue_ps) ? (now_ps - ext->issue_ps) : 0;
            latencies_ps_.push_back(lat_ps);
            total_bytes_ += ext->size_bytes;
            if (ext->tag == "cim_weight_reload") {
                cim_weight_reload_bytes_ += ext->size_bytes;
            }

            // Record exact non-overlapping intervals [issue_ps, grant_ps) and [grant_ps, complete_ps)
            uint64_t grant_t = (ext->grant_ps >= ext->issue_ps)
                                   ? std::min(ext->grant_ps, now_ps)
                                   : std::min(ext->issue_ps + ext->contention_ps, now_ps);
            if (grant_t > ext->issue_ps) {
                contention_intervals_.emplace_back(ext->issue_ps, grant_t);
            }
            uint64_t bus_tx_end = (ext->transfer_ps > 0)
                                      ? std::min(now_ps, grant_t + ext->transfer_ps)
                                      : now_ps;
            if (bus_tx_end > grant_t) {
                transfer_intervals_.emplace_back(grant_t, bus_tx_end);
            }

            if (trace_exporter_ != nullptr) {
                TraceEvent ev;
                ev.name = ext->task_id + (ext->is_write ? "_W" : "_R");
                ev.cat = ext->tag;
                ev.pid = 1;
                ev.tid = master_idx_ + 1;
                ev.ts_ps = ext->issue_ps;
                ev.dur_ps = lat_ps;
                ev.slave_id = ext->slave_id;
                ev.bytes = ext->size_bytes;
                ev.beats = ext->burst_beats;
                ev.contention_ps = ext->contention_ps;
                trace_exporter_->record(std::move(ev));
            }
            if (dag_state_->record_tx_details &&
                dag_state_->tx_records.size() < dag_state_->max_tx_details) {
                TxRecord rec;
                rec.task_id = ext->task_id;
                rec.master_id = ext->master_id;
                rec.slave_id = ext->slave_id;
                rec.op = ext->is_write ? "WRITE" : "READ";
                rec.addr = gp.get_address();
                rec.bytes = ext->size_bytes;
                rec.beats = ext->burst_beats;
                rec.issue_ps = ext->issue_ps;
                rec.complete_ps = now_ps;
                rec.latency_ps = lat_ps;
                rec.contention_ps = ext->contention_ps;
                rec.target_ps = ext->target_ps;
                rec.bridge_ps = ext->bridge_ps;
                dag_state_->tx_records.push_back(std::move(rec));
            }
        }

        // Phase 4: END_RESP
        tlm::tlm_phase end_p = tlm::END_RESP;
        sc_core::sc_time z = sc_core::SC_ZERO_TIME;
        socket->nb_transport_fw(gp, end_p, z);
        gp.release();

        inflight_count_ = std::max(0, inflight_count_ - 1);
        resp_done_event_.notify(sc_core::SC_ZERO_TIME);
        return tlm::TLM_COMPLETED;
    }
    return tlm::TLM_ACCEPTED;
}

void HeteroInitiatorSC::run_thread() {
    const bool is_lt = (arch_.tlm_mode == "TLM_LT");
    tlm_utils::tlm_quantumkeeper qk;
    if (is_lt) {
        qk.set_global_quantum(sc_core::sc_time(quantum_ns_, sc_core::SC_NS));
        qk.reset();
    }

    const uint64_t beat_bytes = arch_.beat_bytes();
    const uint64_t max_burst = static_cast<uint64_t>(arch_.max_burst_beats);

    for (const auto& task : tasks_) {
        // Wait for all upstream DAG dependencies
        for (const auto& dep_id : task.deps) {
            while (!dag_state_->task_done[dep_id]) {
                wait(*dag_state_->task_events[dep_id]);
            }
        }

        // AXI4 4KB boundary & max_burst_beats hardware splitting
        auto bursts = split_axi4_bursts(task.base_addr, task.total_bytes, beat_bytes, max_burst);
        bool is_write = (task.op == "WRITE");

        for (const auto& b : bursts) {
            if (is_lt) {
                tlm::tlm_generic_payload* gp = pool_->allocate();
                gp->set_command(is_write ? tlm::TLM_WRITE_COMMAND : tlm::TLM_READ_COMMAND);
                gp->set_address(b.addr);
                gp->set_data_length(static_cast<unsigned int>(b.size_bytes));
                auto* ext = gp->get_extension<Axi4Extension>();
                ext->tx_id = dag_state_->next_tx_id++;
                ext->master_idx = master_idx_;
                ext->task_id = task.id;
                ext->master_id = spec_.id;
                ext->tag = task.tag;
                ext->burst_beats = b.n_beats;
                ext->size_bytes = b.size_bytes;
                ext->qos = (task.qos >= 0) ? task.qos : spec_.qos;
                ext->priority = spec_.priority;
                ext->weight = spec_.weight;
                ext->is_write = is_write;
                ext->contention_ps = 0;

                sc_core::sc_time delay = qk.get_local_time();
                uint64_t issue_ps = static_cast<uint64_t>(
                    (sc_core::sc_time_stamp() + delay).to_seconds() * 1e12 + 0.5);
                ext->issue_ps = issue_ps;
                sc_core::sc_time before = delay;
                socket->b_transport(*gp, delay);
                sc_core::sc_time tx_dur = delay - before;
                uint64_t lat_ps = static_cast<uint64_t>(tx_dur.to_seconds() * 1e12 + 0.5);
                qk.set(delay);
                if (qk.need_sync()) {
                    qk.sync();
                }

                latencies_ps_.push_back(lat_ps);
                total_bytes_ += b.size_bytes;
                if (task.tag == "cim_weight_reload") {
                    cim_weight_reload_bytes_ += b.size_bytes;
                }
                if (lat_ps > 0) {
                    transfer_intervals_.emplace_back(issue_ps, issue_ps + lat_ps);
                }
                gp->release();
            } else {
                // TLM-2.0 4-Phase AT with Outstanding ID pool stall tracking
                if (inflight_count_ >= spec_.max_outstanding) {
                    uint64_t stall_start =
                        static_cast<uint64_t>(sc_core::sc_time_stamp().to_seconds() * 1e12 + 0.5);
                    while (inflight_count_ >= spec_.max_outstanding) {
                        wait(resp_done_event_);
                    }
                    uint64_t stall_end =
                        static_cast<uint64_t>(sc_core::sc_time_stamp().to_seconds() * 1e12 + 0.5);
                    if (stall_end > stall_start) {
                        stall_intervals_.emplace_back(stall_start, stall_end);
                    }
                }

                tlm::tlm_generic_payload* gp = pool_->allocate();
                gp->set_command(is_write ? tlm::TLM_WRITE_COMMAND : tlm::TLM_READ_COMMAND);
                gp->set_address(b.addr);
                gp->set_data_length(static_cast<unsigned int>(b.size_bytes));
                auto* ext = gp->get_extension<Axi4Extension>();
                ext->tx_id = dag_state_->next_tx_id++;
                ext->master_idx = master_idx_;
                ext->task_id = task.id;
                ext->master_id = spec_.id;
                ext->tag = task.tag;
                ext->burst_beats = b.n_beats;
                ext->size_bytes = b.size_bytes;
                ext->qos = (task.qos >= 0) ? task.qos : spec_.qos;
                ext->priority = spec_.priority;
                ext->weight = spec_.weight;
                ext->is_write = is_write;
                ext->issue_ps =
                    static_cast<uint64_t>(sc_core::sc_time_stamp().to_seconds() * 1e12 + 0.5);
                ext->grant_ps = ext->issue_ps;
                ext->contention_ps = 0;
                ext->target_ps = 0;
                ext->bridge_ps = 0;
                ext->transfer_ps = 0;

                inflight_count_++;
                tlm::tlm_phase phase = tlm::BEGIN_REQ;
                sc_core::sc_time delay = sc_core::SC_ZERO_TIME;
                tlm::tlm_sync_enum status = socket->nb_transport_fw(*gp, phase, delay);
                if (status == tlm::TLM_ACCEPTED) {
                    // Ingress FIFO backpressure: wait for END_REQ
                    waiting_end_req_ = true;
                    while (waiting_end_req_) {
                        wait(end_req_event_);
                    }
                }
            }
        }

        // Wait for all bursts of this task to complete before compute & signaling dependents
        if (!is_lt) {
            while (inflight_count_ > 0) {
                wait(resp_done_event_);
            }
        } else {
            qk.sync();
        }

        uint64_t comp_ps = static_cast<uint64_t>(std::llround(task.compute_time_ns * 1000.0));
        if (comp_ps > 0) {
            uint64_t c_start =
                static_cast<uint64_t>(sc_core::sc_time_stamp().to_seconds() * 1e12 + 0.5);
            wait(sc_core::sc_time(static_cast<double>(comp_ps), sc_core::SC_PS));
            uint64_t c_end =
                static_cast<uint64_t>(sc_core::sc_time_stamp().to_seconds() * 1e12 + 0.5);
            if (c_end > c_start) {
                compute_intervals_.emplace_back(c_start, c_end);
            }
        }

        dag_state_->task_done[task.id] = true;
        dag_state_->task_events[task.id]->notify(sc_core::SC_ZERO_TIME);
    }
}

}  // namespace heterobus
