#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "heterobus/config/spec_types.hpp"

namespace heterobus {

struct ArbRequest {
    size_t queue_index = 0;
    int master_idx = 0;
    int priority = 0;
    int weight = 1;
    int qos = 0;
    uint64_t bytes = 0;
    uint64_t enqueue_ps = 0;
};

class IArbiter {
public:
    virtual ~IArbiter() = default;
    // Returns index into candidates, or -1 if non-work-conserving arbiter must wait (e.g., empty TDMA slot).
    virtual int select(
        const std::vector<ArbRequest>& candidates,
        uint64_t now_ps,
        uint64_t clk_period_ps) = 0;
    virtual uint64_t next_slot_wait_ps(uint64_t /*now_ps*/, uint64_t /*clk_period_ps*/) const {
        return 0;
    }
    virtual void add_wasted_cycles(uint64_t /*cycles*/) {}
    virtual uint64_t wasted_cycles() const { return 0; }
};

std::unique_ptr<IArbiter> create_arbiter(
    const std::string& kind,
    const std::vector<MasterSpec>& masters,
    int quantum_bytes,
    int aging_cycles);

}  // namespace heterobus
