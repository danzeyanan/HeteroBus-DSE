#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <systemc>
#include <tlm>

namespace heterobus {

struct Axi4Extension : public tlm::tlm_extension<Axi4Extension> {
    uint64_t tx_id = 0;
    int master_idx = 0;
    int slave_idx = 0;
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
    uint64_t grant_ps = 0;
    uint64_t req_done_ps = 0;
    uint64_t mem_start_ps = 0;
    uint64_t mem_done_ps = 0;
    uint64_t resp_grant_ps = 0;
    uint64_t complete_ps = 0;

    uint64_t contention_ps = 0;
    uint64_t arb_wait_ps = 0;
    uint64_t req_xfer_ps = 0;
    uint64_t resp_xfer_ps = 0;
    uint64_t target_ps = 0;
    uint64_t mem_queue_ps = 0;
    uint64_t resp_wait_ps = 0;
    uint64_t bridge_ps = 0;
    uint64_t transfer_ps = 0;
    bool has_grant = false;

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
        for (auto* gp : free_list_) {
            gp->reset();
            delete gp;
        }
        free_list_.clear();
    }

    tlm::tlm_generic_payload* allocate() {
        tlm::tlm_generic_payload* gp = nullptr;
        if (!free_list_.empty()) {
            gp = free_list_.back();
            free_list_.pop_back();
        } else {
            gp = new tlm::tlm_generic_payload(this);
            auto* ext = new Axi4Extension();
            gp->set_extension(ext);
        }
        gp->acquire();
        return gp;
    }

    void free(tlm::tlm_generic_payload* gp) override {
        gp->set_response_status(tlm::TLM_INCOMPLETE_RESPONSE);
        free_list_.push_back(gp);
    }

private:
    std::vector<tlm::tlm_generic_payload*> free_list_;
};

}  // namespace heterobus
