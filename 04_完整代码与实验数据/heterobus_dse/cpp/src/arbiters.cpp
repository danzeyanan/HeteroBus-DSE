#include "heterobus/arbiters/arbiter_base.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace heterobus {

namespace {

class FixedPriorityArbiter final : public IArbiter {
public:
    int select(const std::vector<ArbRequest>& candidates, uint64_t, uint64_t) override {
        if (candidates.empty()) return -1;
        int best = 0;
        for (size_t i = 1; i < candidates.size(); ++i) {
            if (candidates[i].priority > candidates[best].priority ||
                (candidates[i].priority == candidates[best].priority &&
                 candidates[i].enqueue_ps < candidates[best].enqueue_ps)) {
                best = static_cast<int>(i);
            }
        }
        return best;
    }
};

class RoundRobinArbiter final : public IArbiter {
public:
    explicit RoundRobinArbiter(int num_masters) : num_masters_(std::max(1, num_masters)) {}

    int select(const std::vector<ArbRequest>& candidates, uint64_t, uint64_t) override {
        if (candidates.empty()) return -1;
        int best = -1;
        int best_dist = std::numeric_limits<int>::max();
        for (size_t i = 0; i < candidates.size(); ++i) {
            int dist = (candidates[i].master_idx - next_ptr_ + num_masters_) % num_masters_;
            if (dist < best_dist) {
                best_dist = dist;
                best = static_cast<int>(i);
            }
        }
        if (best >= 0) {
            next_ptr_ = (candidates[best].master_idx + 1) % num_masters_;
        }
        return best;
    }

private:
    int num_masters_ = 1;
    int next_ptr_ = 0;
};

class WeightedRoundRobinArbiter final : public IArbiter {
public:
    explicit WeightedRoundRobinArbiter(const std::vector<MasterSpec>& masters) {
        weights_.reserve(masters.size());
        credits_.reserve(masters.size());
        for (const auto& m : masters) {
            int w = std::max(1, m.weight);
            weights_.push_back(w);
            credits_.push_back(w);
        }
        if (weights_.empty()) {
            weights_.push_back(1);
            credits_.push_back(1);
        }
    }

    int select(const std::vector<ArbRequest>& candidates, uint64_t, uint64_t) override {
        if (candidates.empty()) return -1;
        int n = static_cast<int>(weights_.size());
        auto find_eligible = [&]() -> int {
            int best = -1;
            int best_dist = std::numeric_limits<int>::max();
            for (size_t i = 0; i < candidates.size(); ++i) {
                int mid = ((candidates[i].master_idx % n) + n) % n;
                if (credits_[mid] <= 0) continue;
                int dist = (mid - ptr_ + n) % n;
                if (dist < best_dist) {
                    best_dist = dist;
                    best = static_cast<int>(i);
                }
            }
            return best;
        };

        int chosen = find_eligible();
        if (chosen < 0) {
            for (size_t i = 0; i < weights_.size(); ++i) {
                credits_[i] = weights_[i];
            }
            chosen = find_eligible();
        }
        if (chosen >= 0) {
            int mid = ((candidates[chosen].master_idx % n) + n) % n;
            credits_[mid]--;
            if (credits_[mid] <= 0) {
                ptr_ = (mid + 1) % n;
            }
        }
        return chosen;
    }

private:
    std::vector<int> weights_;
    std::vector<int> credits_;
    int ptr_ = 0;
};

// Shreedhar & Varghese O(1) Deficit Round-Robin (byte-accurate fairness under variable burst sizes)
class DeficitRoundRobinArbiter final : public IArbiter {
public:
    DeficitRoundRobinArbiter(const std::vector<MasterSpec>& masters, int quantum_bytes)
        : quantum_bytes_(std::max(16, quantum_bytes)) {
        weights_.reserve(masters.size());
        deficit_.assign(masters.size(), 0);
        for (const auto& m : masters) {
            weights_.push_back(std::max(1, m.weight));
        }
        if (weights_.empty()) {
            weights_.push_back(1);
            deficit_.push_back(0);
        }
    }

    int select(const std::vector<ArbRequest>& candidates, uint64_t, uint64_t) override {
        if (candidates.empty()) return -1;
        int n = static_cast<int>(weights_.size());

        // Reset deficits for masters with no queued request to prevent idle credit hoarding.
        std::vector<bool> active(n, false);
        for (const auto& c : candidates) {
            int mid = ((c.master_idx % n) + n) % n;
            active[mid] = true;
        }
        for (int i = 0; i < n; ++i) {
            if (!active[i]) {
                deficit_[i] = 0;
            }
        }

        // Exact O(1) rounds calculation so large bursts with small quantum never stall.
        int64_t min_rounds = std::numeric_limits<int64_t>::max();
        for (const auto& c : candidates) {
            int mid = ((c.master_idx % n) + n) % n;
            int64_t bytes = static_cast<int64_t>(
                std::min<uint64_t>(c.bytes, static_cast<uint64_t>(std::numeric_limits<int64_t>::max() / 2)));
            int64_t q = std::max<int64_t>(1, static_cast<int64_t>(quantum_bytes_) * weights_[mid]);
            int64_t need = bytes - deficit_[mid];
            int64_t rounds = (need <= 0) ? 0 : ((need + q - 1) / q);
            if (rounds < min_rounds) {
                min_rounds = rounds;
            }
        }
        if (min_rounds > 0) {
            for (int i = 0; i < n; ++i) {
                if (active[i]) {
                    int64_t q = std::max<int64_t>(1, static_cast<int64_t>(quantum_bytes_) * weights_[i]);
                    deficit_[i] += min_rounds * q;
                }
            }
        }

        int best = -1;
        int best_dist = std::numeric_limits<int>::max();
        for (size_t i = 0; i < candidates.size(); ++i) {
            int mid = ((candidates[i].master_idx % n) + n) % n;
            int64_t bytes = static_cast<int64_t>(
                std::min<uint64_t>(candidates[i].bytes, static_cast<uint64_t>(std::numeric_limits<int64_t>::max() / 2)));
            if (deficit_[mid] >= bytes) {
                int dist = (mid - ptr_ + n) % n;
                if (dist < best_dist) {
                    best_dist = dist;
                    best = static_cast<int>(i);
                }
            }
        }
        if (best >= 0) {
            int mid = ((candidates[best].master_idx % n) + n) % n;
            int64_t bytes = static_cast<int64_t>(
                std::min<uint64_t>(candidates[best].bytes, static_cast<uint64_t>(std::numeric_limits<int64_t>::max() / 2)));
            deficit_[mid] -= bytes;
            ptr_ = (mid + 1) % n;
            return best;
        }
        return 0;
    }

private:
    int quantum_bytes_ = 256;
    std::vector<int> weights_;
    std::vector<int64_t> deficit_;
    int ptr_ = 0;
};

class TdmaArbiter final : public IArbiter {
public:
    explicit TdmaArbiter(const std::vector<MasterSpec>& masters) {
        uint64_t acc = 0;
        for (size_t i = 0; i < masters.size(); ++i) {
            uint64_t slot = static_cast<uint64_t>(std::max(1, masters[i].tdma_slot_cycles));
            slot_ends_.push_back(acc + slot);
            acc += slot;
        }
        frame_cycles_ = std::max<uint64_t>(1, acc);
    }

    int select(
        const std::vector<ArbRequest>& candidates,
        uint64_t now_ps,
        uint64_t clk_period_ps) override {
        if (candidates.empty()) return -1;
        uint64_t cyc = (clk_period_ps > 0) ? (now_ps / clk_period_ps) : 0;
        uint64_t pos = cyc % frame_cycles_;
        int owner = 0;
        for (size_t i = 0; i < slot_ends_.size(); ++i) {
            if (pos < slot_ends_[i]) {
                owner = static_cast<int>(i);
                break;
            }
        }
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (candidates[i].master_idx == owner) {
                return static_cast<int>(i);
            }
        }
        // True Non-Work-Conserving TDMA: owner has no pending request -> do NOT grant to other masters.
        // Scheduler thread sleeps until end of current empty slot (or owner arrival) and logs wasted cycles.
        return -1;
    }

    uint64_t next_slot_wait_ps(uint64_t now_ps, uint64_t clk_period_ps) const override {
        uint64_t clk = std::max<uint64_t>(1, clk_period_ps);
        uint64_t frame_ps = frame_cycles_ * clk;
        uint64_t pos_ps = now_ps % frame_ps;
        uint64_t pos_cyc = pos_ps / clk;
        uint64_t slot_end_cyc = frame_cycles_;
        for (size_t i = 0; i < slot_ends_.size(); ++i) {
            if (pos_cyc < slot_ends_[i]) {
                slot_end_cyc = slot_ends_[i];
                break;
            }
        }
        uint64_t slot_end_ps = slot_end_cyc * clk;
        return (slot_end_ps > pos_ps) ? (slot_end_ps - pos_ps) : clk;
    }

    void add_wasted_cycles(uint64_t cycles) override { wasted_cycles_ += cycles; }
    uint64_t wasted_cycles() const override { return wasted_cycles_; }

private:
    std::vector<uint64_t> slot_ends_;
    uint64_t frame_cycles_ = 1;
    uint64_t wasted_cycles_ = 0;
};

class Axi4QosAgingArbiter final : public IArbiter {
public:
    explicit Axi4QosAgingArbiter(int aging_cycles)
        : aging_cycles_(std::max(1, aging_cycles)) {}

    int select(
        const std::vector<ArbRequest>& candidates,
        uint64_t now_ps,
        uint64_t clk_period_ps) override {
        if (candidates.empty()) return -1;
        uint64_t clk = std::max<uint64_t>(1, clk_period_ps);
        int best = 0;
        int64_t best_eff_qos = std::numeric_limits<int64_t>::min();
        for (size_t i = 0; i < candidates.size(); ++i) {
            uint64_t wait_cycles =
                (now_ps > candidates[i].enqueue_ps) ? ((now_ps - candidates[i].enqueue_ps) / clk) : 0;
            uint64_t boost_u64 = wait_cycles / static_cast<uint64_t>(aging_cycles_);
            int64_t age_boost = static_cast<int64_t>(
                std::min<uint64_t>(boost_u64, static_cast<uint64_t>(std::numeric_limits<int64_t>::max() / 2)));
            int64_t eff_qos = static_cast<int64_t>(candidates[i].qos) + age_boost;
            if (eff_qos > best_eff_qos ||
                (eff_qos == best_eff_qos && candidates[i].enqueue_ps < candidates[best].enqueue_ps)) {
                best_eff_qos = eff_qos;
                best = static_cast<int>(i);
            }
        }
        return best;
    }

private:
    int aging_cycles_ = 32;
};

}  // namespace

std::unique_ptr<IArbiter> create_arbiter(
    const std::string& kind,
    const std::vector<MasterSpec>& masters,
    int quantum_bytes,
    int aging_cycles) {
    if (kind == "FP") return std::make_unique<FixedPriorityArbiter>();
    if (kind == "RR") return std::make_unique<RoundRobinArbiter>(static_cast<int>(masters.size()));
    if (kind == "WRR") return std::make_unique<WeightedRoundRobinArbiter>(masters);
    if (kind == "DRR") return std::make_unique<DeficitRoundRobinArbiter>(masters, quantum_bytes);
    if (kind == "TDMA") return std::make_unique<TdmaArbiter>(masters);
    if (kind == "AXI4_QOS") return std::make_unique<Axi4QosAgingArbiter>(aging_cycles);
    throw std::invalid_argument("Unsupported arbiter kind: " + kind);
}

}  // namespace heterobus
