#pragma once

#include <cstdint>
#include <vector>

#include <systemc>
#include <tlm>
#include <tlm_utils/peq_with_cb_and_phase.h>
#include <tlm_utils/simple_target_socket.h>

#include "heterobus/config/spec_types.hpp"
#include "heterobus/tlm/axi4_extension.hpp"

namespace heterobus {

// MemoryControllerSC (alias MemoryTargetSC) with genuine per-bank queues and shared data port contention (M2).
class MemoryTargetSC : public sc_core::sc_module {
public:
    tlm_utils::simple_target_socket<MemoryTargetSC> socket;

    MemoryTargetSC(sc_core::sc_module_name name, const SlaveSpec& spec);

    uint64_t compute_access_latency_ps(uint64_t addr, bool is_write, int& bank_out);

    uint64_t row_hits() const { return row_hits_; }
    uint64_t row_conflicts() const { return row_conflicts_; }
    uint64_t total_accesses() const { return total_accesses_; }
    uint64_t total_mem_queue_ps() const { return total_mem_queue_ps_; }

private:
    tlm::tlm_sync_enum nb_transport_fw(
        tlm::tlm_generic_payload& gp,
        tlm::tlm_phase& phase,
        sc_core::sc_time& delay);

    void b_transport(tlm::tlm_generic_payload& gp, sc_core::sc_time& delay);
    void peq_cb(tlm::tlm_generic_payload& gp, const tlm::tlm_phase& phase);

    SlaveSpec spec_;
    std::vector<int64_t> open_row_per_bank_;
    std::vector<uint64_t> bank_busy_until_ps_;
    std::vector<uint64_t> port_busy_until_ps_;
    uint64_t row_hits_ = 0;
    uint64_t row_conflicts_ = 0;
    uint64_t total_accesses_ = 0;
    uint64_t total_mem_queue_ps_ = 0;
    tlm_utils::peq_with_cb_and_phase<MemoryTargetSC> peq_;
};

using MemoryControllerSC = MemoryTargetSC;

}  // namespace heterobus
