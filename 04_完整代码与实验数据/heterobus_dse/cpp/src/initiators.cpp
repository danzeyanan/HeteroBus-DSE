#include "heterobus/initiators/hetero_initiator.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace heterobus {

namespace {

struct SweepEvent {
    uint64_t time_ps = 0;
    int state_id = 0;  // 0=Compute, 1=OutstandingStall, 2=ArbWait, 3=BusXfer, 4=Memory, 5=RespWait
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
      quantum_ns_(quantum_ns),
      task_bursts_issued_(tasks_.size(), false),
      task_inflight_(tasks_.size(), 0) {
    socket.register_nb_transport_bw(this, &HeteroInitiatorSC::nb_transport_bw);
    SC_THREAD(run_thread);
}

QuadrantWallPs HeteroInitiatorSC::compute_orthogonal_quadrants() const {
    std::vector<SweepEvent> events;
    events.reserve(
        2 * (compute_intervals_.size() + stall_intervals_.size() +
             arb_wait_intervals_.size() + bus_xfer_intervals_.size() +
             memory_intervals_.size() + resp_wait_intervals_.size()));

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
    push_all(arb_wait_intervals_, 2);
    push_all(bus_xfer_intervals_, 3);
    push_all(memory_intervals_, 4);
    push_all(resp_wait_intervals_, 5);

    if (events.empty()) {
        return {};
    }

    std::sort(events.begin(), events.end(), [](const SweepEvent& a, const SweepEvent& b) {
        return a.time_ps < b.time_ps;
    });

    QuadrantWallPs out;
    int active[6] = {0, 0, 0, 0, 0, 0};
    size_t i = 0;
    uint64_t prev_t = events[0].time_ps;

    while (i < events.size()) {
        uint64_t cur_t = events[i].time_ps;
        if (cur_t > prev_t) {
            uint64_t dt = cur_t - prev_t;
            // Strict mutually-exclusive priority:
            // Compute > ArbWait > BusXfer > OutstandingStall > Memory > RespWait
            bool any_active = true;
            if (active[0] > 0) {
                out.compute_ps += dt;
            } else if (active[2] > 0) {
                out.arb_wait_ps += dt;
            } else if (active[3] > 0) {
                out.bus_xfer_ps += dt;
            } else if (active[1] > 0) {
                out.stall_ps += dt;
            } else if (active[4] > 0) {
                out.memory_ps += dt;
            } else if (active[5] > 0) {
                out.resp_wait_ps += dt;
            } else {
                any_active = false;
            }
            if (any_active) {
                out.active_window_ps += dt;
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
        if (gp.get_response_status() == tlm::TLM_ADDRESS_ERROR_RESPONSE) {
            address_errors_++;
        }
        auto* ext = gp.get_extension<Axi4Extension>();
        uint64_t now_ps = sc_time_to_ps(sc_core::sc_time_stamp());
        if (ext != nullptr) {
            uint64_t lat_ps = (now_ps >= ext->issue_ps) ? (now_ps - ext->issue_ps) : 0;
            latencies_ps_.push_back(lat_ps);
            total_bytes_ += ext->size_bytes;
            if (ext->tag == "cim_weight_reload") {
                cim_weight_reload_bytes_ += ext->size_bytes;
            }

            // Exact partition of [issue_ps, complete_ps) into 6-state intervals:
            // arb_wait -> req_xfer -> memory (queue+access) -> resp_wait -> resp_xfer
            uint64_t t0 = ext->issue_ps;
            uint64_t t1 = std::min(now_ps, t0 + ext->arb_wait_ps);
            if (t1 > t0) {
                arb_wait_intervals_.emplace_back(t0, t1);
            }
            uint64_t t2 = std::min(now_ps, t1 + ext->req_xfer_ps);
            if (t2 > t1) {
                bus_xfer_intervals_.emplace_back(t1, t2);
            }
            uint64_t t3 = std::min(now_ps, t2 + ext->mem_queue_ps + ext->target_ps);
            if (t3 > t2) {
                memory_intervals_.emplace_back(t2, t3);
            }
            uint64_t t4 = std::min(now_ps, t3 + ext->resp_wait_ps);
            if (t4 > t3) {
                resp_wait_intervals_.emplace_back(t3, t4);
            }
            if (now_ps > t4) {
                bus_xfer_intervals_.emplace_back(t4, now_ps);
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
                ev.contention_ps = ext->arb_wait_ps;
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
                rec.contention_ps = ext->arb_wait_ps;
                rec.target_ps = ext->target_ps;
                rec.bridge_ps = ext->bridge_ps;
                rec.mem_queue_ps = ext->mem_queue_ps;
                rec.resp_wait_ps = ext->resp_wait_ps;
                dag_state_->tx_records.push_back(std::move(rec));
            }
        }

        auto it_ti = gp_task_idx_.find(&gp);
        if (it_ti != gp_task_idx_.end()) {
            size_t ti = it_ti->second;
            gp_task_idx_.erase(it_ti);
            if (ti < task_inflight_.size()) {
                task_inflight_[ti] = std::max(0, task_inflight_[ti] - 1);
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

void HeteroInitiatorSC::issue_task_bursts_at(
    size_t task_idx,
    bool is_lt,
    tlm_utils::tlm_quantumkeeper& qk) {
    if (task_bursts_issued_[task_idx]) return;
    task_bursts_issued_[task_idx] = true;

    const auto& task = tasks_[task_idx];
    const uint64_t beat_bytes = arch_.beat_bytes();
    const uint64_t max_burst = static_cast<uint64_t>(arch_.max_burst_beats);
    auto bursts = split_axi4_bursts(task.base_addr, task.total_bytes, beat_bytes, max_burst);
    bool is_write = (task.op == "WRITE");

    for (const auto& b : bursts) {
        if (is_lt) {
            tlm::tlm_generic_payload* gp = pool_->allocate();
            gp->set_command(is_write ? tlm::TLM_WRITE_COMMAND : tlm::TLM_READ_COMMAND);
            gp->set_address(b.addr);
            gp->set_data_length(static_cast<unsigned int>(b.size_bytes));
            auto* ext = gp->get_extension<Axi4Extension>();
            *ext = Axi4Extension{};
            ext->task_id = task.id;
            ext->master_id = spec_.id;
            ext->slave_id = task.slave_id;
            ext->tag = task.tag;
            ext->burst_beats = b.n_beats;
            ext->size_bytes = b.size_bytes;
            ext->qos = (task.qos >= 0) ? task.qos : spec_.qos;
            ext->priority = spec_.priority;
            ext->weight = spec_.weight;
            ext->is_write = is_write;

            sc_core::sc_time delay = qk.get_local_time();
            uint64_t issue_ps = sc_time_to_ps(sc_core::sc_time_stamp() + delay);
            ext->issue_ps = issue_ps;
            sc_core::sc_time before = delay;
            socket->b_transport(*gp, delay);
            if (gp->get_response_status() == tlm::TLM_ADDRESS_ERROR_RESPONSE) {
                address_errors_++;
            }
            sc_core::sc_time tx_dur = delay - before;
            uint64_t lat_ps = sc_time_to_ps(tx_dur);
            qk.set(delay);
            if (qk.need_sync()) {
                qk.sync();
            }

            latencies_ps_.push_back(lat_ps);
            total_bytes_ += b.size_bytes;
            if (task.tag == "cim_weight_reload") {
                cim_weight_reload_bytes_ += b.size_bytes;
            }
            if (ext->target_ps > 0 && lat_ps > ext->target_ps) {
                uint64_t bus_ps = lat_ps - ext->target_ps;
                uint64_t req_bus = bus_ps / 2;
                bus_xfer_intervals_.emplace_back(issue_ps, issue_ps + req_bus);
                memory_intervals_.emplace_back(issue_ps + req_bus, issue_ps + req_bus + ext->target_ps);
                bus_xfer_intervals_.emplace_back(issue_ps + req_bus + ext->target_ps, issue_ps + lat_ps);
            } else if (lat_ps > 0) {
                bus_xfer_intervals_.emplace_back(issue_ps, issue_ps + lat_ps);
            }
            if (trace_exporter_ != nullptr) {
                TraceEvent ev;
                ev.name = ext->task_id + (ext->is_write ? "_W" : "_R");
                ev.cat = ext->tag;
                ev.pid = 1;
                ev.tid = master_idx_ + 1;
                ev.ts_ps = issue_ps;
                ev.dur_ps = lat_ps;
                ev.slave_id = ext->slave_id;
                ev.bytes = b.size_bytes;
                ev.beats = b.n_beats;
                ev.contention_ps = 0;
                trace_exporter_->record(std::move(ev));
            }
            if (dag_state_->record_tx_details &&
                dag_state_->tx_records.size() < dag_state_->max_tx_details) {
                TxRecord rec;
                rec.task_id = ext->task_id;
                rec.master_id = ext->master_id;
                rec.slave_id = ext->slave_id;
                rec.op = ext->is_write ? "WRITE" : "READ";
                rec.addr = gp->get_address();
                rec.bytes = b.size_bytes;
                rec.beats = b.n_beats;
                rec.issue_ps = issue_ps;
                rec.complete_ps = issue_ps + lat_ps;
                rec.latency_ps = lat_ps;
                rec.contention_ps = 0;
                rec.target_ps = ext->target_ps;
                rec.bridge_ps = ext->bridge_ps;
                rec.mem_queue_ps = ext->mem_queue_ps;
                rec.resp_wait_ps = 0;
                dag_state_->tx_records.push_back(std::move(rec));
            }
            gp->release();
        } else {
            if (inflight_count_ >= spec_.max_outstanding) {
                uint64_t stall_start = sc_time_to_ps(sc_core::sc_time_stamp());
                while (inflight_count_ >= spec_.max_outstanding) {
                    wait(resp_done_event_);
                }
                uint64_t stall_end = sc_time_to_ps(sc_core::sc_time_stamp());
                if (stall_end > stall_start) {
                    stall_intervals_.emplace_back(stall_start, stall_end);
                }
            }

            tlm::tlm_generic_payload* gp = pool_->allocate();
            gp->set_command(is_write ? tlm::TLM_WRITE_COMMAND : tlm::TLM_READ_COMMAND);
            gp->set_address(b.addr);
            gp->set_data_length(static_cast<unsigned int>(b.size_bytes));
            auto* ext = gp->get_extension<Axi4Extension>();
            *ext = Axi4Extension{};
            ext->task_id = task.id;
            ext->master_id = spec_.id;
            ext->slave_id = task.slave_id;
            ext->tag = task.tag;
            ext->burst_beats = b.n_beats;
            ext->size_bytes = b.size_bytes;
            ext->qos = (task.qos >= 0) ? task.qos : spec_.qos;
            ext->priority = spec_.priority;
            ext->weight = spec_.weight;
            ext->is_write = is_write;
            ext->issue_ps = sc_time_to_ps(sc_core::sc_time_stamp());

            gp_task_idx_[gp] = task_idx;
            task_inflight_[task_idx]++;
            inflight_count_++;

            tlm::tlm_phase phase = tlm::BEGIN_REQ;
            sc_core::sc_time delay = sc_core::SC_ZERO_TIME;
            tlm::tlm_sync_enum status = socket->nb_transport_fw(*gp, phase, delay);
            if (status == tlm::TLM_ACCEPTED) {
                waiting_end_req_ = true;
                while (waiting_end_req_) {
                    wait(end_req_event_);
                }
            }
        }
    }
}

void HeteroInitiatorSC::run_thread() {
    const bool is_lt = (arch_.tlm_mode == "TLM_LT");
    tlm_utils::tlm_quantumkeeper qk;
    if (is_lt) {
        qk.set_global_quantum(sc_core::sc_time(quantum_ns_, sc_core::SC_NS));
        qk.reset();
    }

    for (size_t i = 0; i < tasks_.size(); ++i) {
        const auto& task = tasks_[i];
        for (const auto& dep_id : task.deps) {
            while (!dag_state_->task_done.at(dep_id)) {
                wait(*dag_state_->task_events.at(dep_id));
            }
        }

        issue_task_bursts_at(i, is_lt, qk);

        if (!is_lt) {
            while (task_inflight_[i] > 0) {
                wait(resp_done_event_);
            }
        } else {
            qk.sync();
        }

        uint64_t comp_ps = static_cast<uint64_t>(std::llround(task.compute_time_ns * 1000.0));
        if (comp_ps > 0) {
            uint64_t c_start = sc_time_to_ps(sc_core::sc_time_stamp());
            uint64_t target_end = c_start + comp_ps;

            // Optional RAW-safe prefetch lookahead during compute window
            if (!is_lt && spec_.prefetch_depth > 0) {
                size_t limit = std::min(tasks_.size(), i + 1 + static_cast<size_t>(spec_.prefetch_depth));
                for (size_t j = i + 1; j < limit; ++j) {
                    if (task_bursts_issued_[j] || tasks_[j].op != "READ") continue;
                    bool deps_ready = true;
                    for (const auto& d : tasks_[j].deps) {
                        if (!dag_state_->task_done.at(d)) {
                            deps_ready = false;
                            break;
                        }
                    }
                    // Prevent speculative READ from bypassing an earlier overlapping WRITE (RAW hazard).
                    bool raw_hazard = false;
                    uint64_t r_start = tasks_[j].base_addr;
                    uint64_t r_end = r_start + tasks_[j].total_bytes;
                    for (size_t k = i + 1; k < j; ++k) {
                        if (tasks_[k].op == "WRITE" && !dag_state_->task_done.at(tasks_[k].id)) {
                            uint64_t w_start = tasks_[k].base_addr;
                            uint64_t w_end = w_start + tasks_[k].total_bytes;
                            if (r_start < w_end && w_start < r_end) {
                                raw_hazard = true;
                                break;
                            }
                        }
                    }
                    if (deps_ready && !raw_hazard && inflight_count_ < spec_.max_outstanding) {
                        issue_task_bursts_at(j, false, qk);
                    }
                }
            }

            uint64_t cur_ps = sc_time_to_ps(sc_core::sc_time_stamp());
            if (target_end > cur_ps) {
                wait(sc_core::sc_time(static_cast<double>(target_end - cur_ps), sc_core::SC_PS));
            }
            uint64_t c_end = sc_time_to_ps(sc_core::sc_time_stamp());
            uint64_t recorded_end = std::min(c_end, target_end);
            if (recorded_end > c_start) {
                compute_intervals_.emplace_back(c_start, recorded_end);
            }
        }

        dag_state_->task_done[task.id] = true;
        dag_state_->task_events[task.id]->notify(sc_core::SC_ZERO_TIME);
    }
}

}  // namespace heterobus
