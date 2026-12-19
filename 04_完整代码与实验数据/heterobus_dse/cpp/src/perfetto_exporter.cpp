#include "heterobus/trace/perfetto_exporter.hpp"

#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include "heterobus/config/spec_types.hpp"

namespace heterobus {

void PerfettoExporter::record(TraceEvent ev) {
    events_.push_back(std::move(ev));
}

void PerfettoExporter::write_json(const std::string& path) const {
    if (path.empty()) return;
    std::ofstream ofs(utf8_to_path(path));
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open trace JSON output path: " + path);
    }
    ofs << "{\n  \"displayTimeUnit\": \"ns\",\n  \"traceEvents\": [";
    for (size_t i = 0; i < events_.size(); ++i) {
        const auto& ev = events_[i];
        // Chrome Trace Event Format uses microseconds (us) for ts and dur.
        nlohmann::json obj = {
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
        };
        ofs << (i == 0 ? "\n    " : ",\n    ") << obj.dump();
    }
    ofs << (events_.empty() ? "]\n}\n" : "\n  ]\n}\n");
    ofs.flush();
    if (!ofs) {
        throw std::runtime_error("Failed to write trace JSON output path: " + path);
    }
}

}  // namespace heterobus
