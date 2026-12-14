#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdlib>
#include <iostream>
#include <string>

#include <nlohmann/json.hpp>
#include <systemc>

#include "heterobus/config/spec_types.hpp"
#include "heterobus/engine/sc_simulation_runner.hpp"

// Fork-isolated persistent worker (NDJSON-over-Pipe).
// Each simulation executes inside a clean forked child process so sc_simcontext
// is never reused across runs, eliminating singleton state leaks and crashes.
int sc_main(int /*argc*/, char* /*argv*/[]) {
    std::ios::sync_with_stdio(false);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;

        int pipefd[2];
        if (pipe(pipefd) != 0) {
            nlohmann::json err = {{"status", "error"}, {"error_message", "pipe() failed"}};
            std::cout << err.dump() << "\n" << std::flush;
            continue;
        }

        pid_t pid = fork();
        if (pid < 0) {
            close(pipefd[0]);
            close(pipefd[1]);
            nlohmann::json err = {{"status", "error"}, {"error_message", "fork() failed"}};
            std::cout << err.dump() << "\n" << std::flush;
            continue;
        }

        if (pid == 0) {
            // Child process: run a single clean SystemC simulation
            close(pipefd[0]);
            dup2(STDERR_FILENO, STDOUT_FILENO);
            std::string out_str;
            try {
                auto j = nlohmann::json::parse(line);
                auto req = heterobus::parse_simulation_request(j);
                auto res = heterobus::run_systemc_simulation(req);
                out_str = res.dump();
            } catch (const std::exception& ex) {
                nlohmann::json err = {{"status", "error"}, {"error_message", ex.what()}};
                out_str = err.dump();
            }
            const char* ptr = out_str.data();
            size_t rem = out_str.size();
            while (rem > 0) {
                ssize_t w = write(pipefd[1], ptr, rem);
                if (w <= 0) break;
                ptr += w;
                rem -= static_cast<size_t>(w);
            }
            close(pipefd[1]);
            _exit(0);
        } else {
            // Parent process: read JSON result and reap child (0 zombies)
            close(pipefd[1]);
            std::string result;
            char buf[4096];
            ssize_t n = 0;
            while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
                result.append(buf, static_cast<size_t>(n));
            }
            close(pipefd[0]);
            int status = 0;
            waitpid(pid, &status, 0);

            if (result.empty()) {
                nlohmann::json err = {
                    {"status", "error"},
                    {"error_message", "worker child exited without output"},
                };
                std::cout << err.dump() << "\n" << std::flush;
            } else {
                std::cout << result << "\n" << std::flush;
            }
        }
    }
    return 0;
}
