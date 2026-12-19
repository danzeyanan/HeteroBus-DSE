#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#ifdef _WIN32
#include <io.h>
#else
#include <cerrno>
#include <unistd.h>
#endif

#include <nlohmann/json.hpp>
#include <systemc>

#include "heterobus/config/spec_types.hpp"
#include "heterobus/engine/sc_simulation_runner.hpp"

namespace {

void write_all_fd(int fd, const std::string& data) {
    const char* ptr = data.data();
    size_t rem = data.size();
    while (rem > 0) {
#ifdef _WIN32
        const unsigned int chunk = static_cast<unsigned int>(std::min<size_t>(rem, 65536));
        int w = _write(fd, ptr, chunk);
        if (w <= 0) break;
        ptr += w;
        rem -= static_cast<size_t>(w);
#else
        ssize_t w = write(fd, ptr, rem);
        if (w < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (w == 0) break;
        ptr += w;
        rem -= static_cast<size_t>(w);
#endif
    }
}

}  // namespace

int sc_main(int argc, char* argv[]) {
    std::cout.flush();
    std::fflush(stdout);
    std::streambuf* orig_cout_buf = std::cout.rdbuf();
#ifdef _WIN32
    int out_fd = _dup(_fileno(stdout));
    if (out_fd >= 0) {
        _dup2(_fileno(stderr), _fileno(stdout));
        std::cout.rdbuf(std::cerr.rdbuf());
    }
#else
    int out_fd = dup(STDOUT_FILENO);
    if (out_fd >= 0) {
        dup2(STDERR_FILENO, STDOUT_FILENO);
        std::cout.rdbuf(std::cerr.rdbuf());
    }
#endif
    auto emit_json = [&](const nlohmann::json& obj) {
        std::string out_line = obj.dump() + "\n";
        std::cout.flush();
        std::fflush(stdout);
        if (out_fd >= 0) {
            write_all_fd(out_fd, out_line);
#ifdef _WIN32
            _close(out_fd);
#else
            close(out_fd);
#endif
            out_fd = -1;
        } else {
            std::cout.rdbuf(orig_cout_buf);
            std::cout << out_line << std::flush;
        }
    };

    try {
        std::string input_str;
        if (argc >= 2) {
            std::ifstream ifs(heterobus::utf8_to_path(argv[1]));
            if (!ifs) {
                nlohmann::json err = {
                    {"schema_version", 2},
                    {"status", "error"},
                    {"error_message", std::string("Cannot open input file: ") + argv[1]},
                };
                emit_json(err);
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
        emit_json(res);
        return 0;
    } catch (const std::exception& ex) {
        nlohmann::json err = {
            {"schema_version", 2},
            {"status", "error"},
            {"error_message", ex.what()},
        };
        emit_json(err);
        return 1;
    }
}
