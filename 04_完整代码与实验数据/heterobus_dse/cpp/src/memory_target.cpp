#include "heterobus/targets/memory_target.hpp"

#include <algorithm>
#include <cmath>

namespace heterobus {

MemoryTargetSC::MemoryTargetSC(sc_core::sc_module_name name, const SlaveSpec& spec)
    : sc_core::sc_module(name),
      socket("socket"),
      spec_(spec),
      open_row_per_bank_(std::max(1, spec.num_banks), -1),
      peq_(this, &MemoryTargetSC::peq_cb) {
    socket.register_nb_transport_fw(this, &MemoryTargetSC::nb_transport_fw);
    socket.register_b_transport(this, &MemoryTargetSC::b_transport);
}

uint64_t MemoryTargetSC::compute_access_latency_ps(uint64_t addr, bool is_write) {
    total_accesses_++;
    if (spec_.kind == "SimpleSRAM") {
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

    double lat_ns = 0.0;
    if (spec_.page_policy == "closed_page") {
        // Every access activates and precharges
        lat_ns = spec_.t_rcd_ns + spec_.t_cas_ns + spec_.t_rp_ns;
        row_conflicts_++;
    } else {
        // open_page policy
        if (open_row_per_bank_[bank_id] == row_id) {
            lat_ns = spec_.t_cas_ns;
            row_hits_++;
        } else if (open_row_per_bank_[bank_id] < 0) {
            // Cold bank (empty row buffer) -> tRCD + tCAS
            lat_ns = spec_.t_rcd_ns + spec_.t_cas_ns;
            open_row_per_bank_[bank_id] = row_id;
        } else {
            // Row conflict -> tRP + tRCD + tCAS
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
        uint64_t t_ps = compute_access_latency_ps(gp.get_address(), is_write);
        if (ext != nullptr) {
            ext->target_ps = t_ps;
        }
        gp.set_response_status(tlm::TLM_OK_RESPONSE);
        tlm::tlm_phase resp_phase = tlm::BEGIN_RESP;
        sc_core::sc_time resp_delay(static_cast<double>(t_ps), sc_core::SC_PS);
        socket->nb_transport_bw(gp, resp_phase, resp_delay);
    }
}

void MemoryTargetSC::b_transport(tlm::tlm_generic_payload& gp, sc_core::sc_time& delay) {
    auto* ext = gp.get_extension<Axi4Extension>();
    uint64_t t_ps = compute_access_latency_ps(gp.get_address(), gp.is_write());
    if (ext != nullptr) {
        ext->target_ps = t_ps;
    }
    delay += sc_core::sc_time(static_cast<double>(t_ps), sc_core::SC_PS);
    gp.set_response_status(tlm::TLM_OK_RESPONSE);
}

}  // namespace heterobus
