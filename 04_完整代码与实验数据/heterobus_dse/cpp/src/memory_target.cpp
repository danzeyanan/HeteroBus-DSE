#include "heterobus/targets/memory_target.hpp"

#include <algorithm>
#include <cmath>

namespace heterobus {

MemoryTargetSC::MemoryTargetSC(sc_core::sc_module_name name, const SlaveSpec& spec)
    : sc_core::sc_module(name),
      socket("socket"),
      spec_(spec),
      open_row_per_bank_(std::max(1, spec.num_banks), -1),
      bank_busy_until_ps_(std::max(1, spec.num_banks), 0),
      port_busy_until_ps_(std::max(1, spec.num_ports), 0),
      peq_(this, &MemoryTargetSC::peq_cb) {
    socket.register_nb_transport_fw(this, &MemoryTargetSC::nb_transport_fw);
    socket.register_b_transport(this, &MemoryTargetSC::b_transport);
}

uint64_t MemoryTargetSC::compute_access_latency_ps(uint64_t addr, bool is_write, int& bank_out) {
    total_accesses_++;
    if (spec_.kind == "SimpleSRAM") {
        bank_out = 0;
        double lat_ns = is_write ? spec_.write_latency_ns : spec_.read_latency_ns;
        return static_cast<uint64_t>(std::llround(lat_ns * 1000.0));
    }

    // BankedDRAM Open/Closed-Page Row-Buffer timing model
    uint64_t rel_addr = (addr >= spec_.base_addr) ? (addr - spec_.base_addr) : addr;
    uint64_t row_size = std::max<uint64_t>(256, spec_.row_size_bytes);
    int n_banks = std::max(1, spec_.num_banks);
    uint64_t row_global = rel_addr / row_size;
    int bank_id = static_cast<int>(row_global % static_cast<uint64_t>(n_banks));
    int64_t row_id = static_cast<int64_t>(row_global / static_cast<uint64_t>(n_banks));
    bank_out = bank_id;

    double lat_ns = 0.0;
    if (spec_.page_policy == "closed_page") {
        lat_ns = spec_.t_rcd_ns + spec_.t_cas_ns + spec_.t_rp_ns;
        row_conflicts_++;
    } else {
        if (open_row_per_bank_[bank_id] == row_id) {
            lat_ns = spec_.t_cas_ns;
            row_hits_++;
        } else if (open_row_per_bank_[bank_id] < 0) {
            lat_ns = spec_.t_rcd_ns + spec_.t_cas_ns;
            open_row_per_bank_[bank_id] = row_id;
        } else {
            lat_ns = spec_.t_rp_ns + spec_.t_rcd_ns + spec_.t_cas_ns;
            open_row_per_bank_[bank_id] = row_id;
            row_conflicts_++;
        }
    }
    return static_cast<uint64_t>(std::llround(lat_ns * 1000.0));
}

tlm::tlm_sync_enum MemoryTargetSC::nb_transport_fw(
    tlm::tlm_generic_payload& gp,
    tlm::tlm_phase& phase,
    sc_core::sc_time& delay) {
    if (phase == tlm::BEGIN_REQ) {
        peq_.notify(gp, phase, delay);
        phase = tlm::END_REQ;
        return tlm::TLM_UPDATED;
    }
    if (phase == tlm::END_RESP) {
        return tlm::TLM_COMPLETED;
    }
    return tlm::TLM_ACCEPTED;
}

void MemoryTargetSC::peq_cb(tlm::tlm_generic_payload& gp, const tlm::tlm_phase& phase) {
    if (phase == tlm::BEGIN_REQ) {
        auto* ext = gp.get_extension<Axi4Extension>();
        bool is_write = gp.is_write();
        int bank_id = 0;
        uint64_t now_ps = sc_time_to_ps(sc_core::sc_time_stamp());
        // Select earliest-free port rather than modulo round-robin to preserve multi-port parallelism.
        int port_id = 0;
        for (size_t p = 1; p < port_busy_until_ps_.size(); ++p) {
            if (port_busy_until_ps_[p] < port_busy_until_ps_[static_cast<size_t>(port_id)]) {
                port_id = static_cast<int>(p);
            }
        }

        uint64_t access_ps = compute_access_latency_ps(gp.get_address(), is_write, bank_id);
        uint64_t size_bytes = (ext != nullptr) ? ext->size_bytes : gp.get_data_length();
        uint64_t mem_beat_bytes = spec_.port_beat_bytes();
        uint64_t mem_beats = std::max<uint64_t>(1, (size_bytes + mem_beat_bytes - 1ULL) / mem_beat_bytes);
        uint64_t mem_data_ps = mem_beats * spec_.mem_clk_period_ps();

        uint64_t mem_start = now_ps;
        uint64_t mem_done = now_ps;
        if (spec_.kind == "SimpleSRAM") {
            mem_start = std::max(now_ps, port_busy_until_ps_[port_id]);
            mem_done = mem_start + access_ps;
            port_busy_until_ps_[port_id] = mem_done;
        } else {
            mem_start = std::max({now_ps, bank_busy_until_ps_[bank_id], port_busy_until_ps_[port_id]});
            uint64_t bank_done = mem_start + access_ps;
            uint64_t port_done = mem_start + mem_data_ps;
            mem_done = std::max(bank_done, port_done);
            bank_busy_until_ps_[bank_id] = mem_done;
            port_busy_until_ps_[port_id] = port_done;
        }
        uint64_t mem_queue_ps = mem_start - now_ps;
        uint64_t service_ps = mem_done - mem_start;
        uint64_t total_resp_wait_from_now_ps = mem_done - now_ps;

        if (ext != nullptr) {
            ext->mem_queue_ps = mem_queue_ps;
            ext->target_ps = service_ps;
        }
        gp.set_response_status(tlm::TLM_OK_RESPONSE);
        tlm::tlm_phase resp_phase = tlm::BEGIN_RESP;
        sc_core::sc_time resp_delay(static_cast<double>(total_resp_wait_from_now_ps), sc_core::SC_PS);
        socket->nb_transport_bw(gp, resp_phase, resp_delay);
    }
}

void MemoryTargetSC::b_transport(tlm::tlm_generic_payload& gp, sc_core::sc_time& delay) {
    auto* ext = gp.get_extension<Axi4Extension>();
    int bank_id = 0;
    uint64_t t_ps = compute_access_latency_ps(gp.get_address(), gp.is_write(), bank_id);
    if (ext != nullptr) {
        ext->target_ps = t_ps;
        ext->mem_queue_ps = 0;
    }
    delay += sc_core::sc_time(static_cast<double>(t_ps), sc_core::SC_PS);
    gp.set_response_status(tlm::TLM_OK_RESPONSE);
}

}  // namespace heterobus
