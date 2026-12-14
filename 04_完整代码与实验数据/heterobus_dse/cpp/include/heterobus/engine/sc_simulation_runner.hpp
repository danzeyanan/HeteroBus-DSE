#pragma once

#include <nlohmann/json.hpp>

#include "heterobus/config/spec_types.hpp"

namespace heterobus {

// Executes a single clean SystemC simulation (must be run once per process due to sc_simcontext).
nlohmann::json run_systemc_simulation(const SimulationRequest& req);

}  // namespace heterobus
