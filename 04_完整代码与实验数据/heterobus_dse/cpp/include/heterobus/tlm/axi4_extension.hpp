#pragma once

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <systemc>
#include <tlm>

namespace heterobus {

inline uint64_t sc_time_to_ps(const sc_core::sc_time& t) {
    const auto ps_ticks = sc_core::sc_time(1, sc_core::SC_PS).value();
    if (ps_ticks > 0) {
        return static_cast<uint64_t>(t.value() / ps_ticks);
    }
    return static_cast<uint64_t>(std::llround(t.to_seconds() * 1e12));
}

struct Axi4Extension : public tlm::tlm_extension<Axi4Extension> {
    std::string task_id;
    std::string master_id;
    std::string slave_id;
    std::string tag = "normal";
    uint64_t burst_beats = 1;
    uint64_t size_bytes = 0;
    int qos = 0;
    int priority = 0;
    int weight = 1;
    bool is_write = false;

    uint64_t issue_ps = 0;
    uint64_t arb_wait_ps = 0;
    uint64_t req_xfer_ps = 0;
    uint64_t target_ps = 0;
    uint64_t mem_queue_ps = 0;
    uint64_t resp_wait_ps = 0;
    uint64_t bridge_ps = 0;

    tlm_extension_base* clone() const override {
        return new Axi4Extension(*this);
    }

    void copy_from(tlm_extension_base const& ext) override {
        *this = static_cast<Axi4Extension const&>(ext);
    }
};

class AxiPayloadPool : public tlm::tlm_mm_interface {
public:
    AxiPayloadPool() = default;
    ~AxiPayloadPool() override {
        for (auto& gp : owned_) {
            gp->set_mm(nullptr);
            gp->reset();
        }
        free_list_.clear();
        owned_.clear();
    }

    tlm::tlm_generic_payload* allocate() {
        tlm::tlm_generic_payload* gp = nullptr;
        if (!free_list_.empty()) {
            gp = free_list_.back();
            free_list_.pop_back();
        } else {
            auto owned_gp = std::make_unique<tlm::tlm_generic_payload>(this);
            owned_gp->set_extension(new Axi4Extension());
            gp = owned_gp.get();
            owned_.push_back(std::move(owned_gp));
        }
        gp->set_response_status(tlm::TLM_INCOMPLETE_RESPONSE);
        gp->acquire();
        return gp;
    }

    void free(tlm::tlm_generic_payload* gp) override {
        gp->set_response_status(tlm::TLM_INCOMPLETE_RESPONSE);
        free_list_.push_back(gp);
    }

private:
    std::vector<std::unique_ptr<tlm::tlm_generic_payload>> owned_;
    std::vector<tlm::tlm_generic_payload*> free_list_;
};

}  // namespace heterobus
