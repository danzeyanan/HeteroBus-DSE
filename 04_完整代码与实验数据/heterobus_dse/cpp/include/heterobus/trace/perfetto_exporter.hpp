#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace heterobus {

struct TraceEvent {
    std::string name;
    std::string cat;
    int pid = 1;
    int tid = 0;
    uint64_t ts_ps = 0;
    uint64_t dur_ps = 0;
    std::string slave_id;
    uint64_t bytes = 0;
    uint64_t beats = 0;
    uint64_t contention_ps = 0;
};

class PerfettoExporter {
public:
    void record(TraceEvent ev);
    void write_json(const std::string& path) const;
    size_t size() const { return events_.size(); }

private:
    std::vector<TraceEvent> events_;
};

}  // namespace heterobus
