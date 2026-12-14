#include "heterobus/trace/perfetto_exporter.hpp"

#include <fstream>
#include <nlohmann/json.hpp>

namespace heterobus {

void PerfettoExporter::record(TraceEvent ev) {
    events_.push_back(std::move(ev));
}

void PerfettoExporter::write_json(const std::string& path) const {
    if (path.empty()) return;
    nlohmann::json trace_events = nlohmann::json::array();
    for (const auto& ev : events_) {
        // Chrome Trace Event Format uses microseconds (us) for ts and dur
        trace_events.push_back({
            {"name", ev.name},
            {"cat", ev.cat},
            {"ph", "X"},
            {"pid", ev.pid},
            {"tid", ev.tid},
            {"ts", static_cast<double>(ev.ts_ps) / 1e6},
            {"dur", static_cast<double>(ev.dur_ps) / 1e6},
            {"args",
             {
                 {"slave", ev.slave_id},
                 {"bytes", ev.bytes},
                 {"beats", ev.beats},
                 {"contention_ns", static_cast<double>(ev.contention_ps) / 1000.0},
             }},
        });
    }
    nlohmann::json root = {
        {"displayTimeUnit", "ns"},
        {"traceEvents", trace_events},
    };
    std::ofstream ofs(path);
    ofs << root.dump(2) << "\n";
}

}  // namespace heterobus
