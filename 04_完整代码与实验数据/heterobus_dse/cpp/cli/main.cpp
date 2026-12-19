#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include <nlohmann/json.hpp>
#include <systemc>

#include "heterobus/config/spec_types.hpp"
#include "heterobus/engine/sc_simulation_runner.hpp"

int sc_main(int argc, char* argv[]) {
    try {
        std::string input_str;
        if (argc >= 2) {
            std::ifstream ifs(argv[1]);
            if (!ifs) {
                nlohmann::json err = {
                    {"schema_version", 2},
                    {"status", "error"},
                    {"error_message", std::string("Cannot open input file: ") + argv[1]},
                };
                std::cout << err.dump() << "\n";
                return 1;
            }
            std::ostringstream ss;
            ss << ifs.rdbuf();
            input_str = ss.str();
        } else {
            std::ostringstream ss;
            ss << std::cin.rdbuf();
            input_str = ss.str();
        }

        auto j = nlohmann::json::parse(input_str);
        auto req = heterobus::parse_simulation_request(j);
        auto res = heterobus::run_systemc_simulation(req);
        std::cout << res.dump() << "\n";
        return 0;
    } catch (const std::exception& ex) {
        nlohmann::json err = {
            {"schema_version", 2},
            {"status", "error"},
            {"error_message", ex.what()},
        };
        std::cout << err.dump() << "\n";
        return 1;
    }
}
