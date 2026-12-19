#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <poll.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>
#include <systemc>

#include "heterobus/config/spec_types.hpp"
#include "heterobus/engine/sc_simulation_runner.hpp"

namespace {

nlohmann::json execute_request_json(const nlohmann::json& j) {
    try {
        auto req = heterobus::parse_simulation_request(j);
        return heterobus::run_systemc_simulation(req);
    } catch (const std::exception& ex) {
        return nlohmann::json{
            {"schema_version", 2},
            {"status", "error"},
            {"error_message", ex.what()},
        };
    }
}

std::string execute_single_json(const std::string& line) {
    try {
        auto j = nlohmann::json::parse(line);
        return execute_request_json(j).dump();
    } catch (const std::exception& ex) {
        return nlohmann::json{
            {"schema_version", 2},
            {"status", "error"},
            {"error_message", ex.what()},
        }.dump();
    }
}

#ifdef _WIN32
std::wstring get_self_exe_path_win32() {
    std::vector<wchar_t> buf(MAX_PATH);
    while (true) {
        DWORD len = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        if (len == 0) return {};
        if (len < buf.size() - 1) {
            return std::wstring(buf.data(), len);
        }
        buf.resize(buf.size() * 2);
        if (buf.size() > 32768) {
            return std::wstring(buf.data(), len);
        }
    }
}

std::string run_isolated_win32(const std::wstring& exe_path, const std::string& line, int timeout_s) {
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE child_stdin_rd = nullptr;
    HANDLE child_stdin_wr = nullptr;
    HANDLE child_stdout_rd = nullptr;
    HANDLE child_stdout_wr = nullptr;

    if (!CreatePipe(&child_stdin_rd, &child_stdin_wr, &sa, 0)) {
        return nlohmann::json({{"schema_version", 2}, {"status", "error"}, {"error_message", "CreatePipe stdin failed"}}).dump();
    }
    SetHandleInformation(child_stdin_wr, HANDLE_FLAG_INHERIT, 0);

    if (!CreatePipe(&child_stdout_rd, &child_stdout_wr, &sa, 0)) {
        CloseHandle(child_stdin_rd);
        CloseHandle(child_stdin_wr);
        return nlohmann::json({{"schema_version", 2}, {"status", "error"}, {"error_message", "CreatePipe stdout failed"}}).dump();
    }
    SetHandleInformation(child_stdout_rd, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = child_stdin_rd;
    si.hStdOutput = child_stdout_wr;
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);

    PROCESS_INFORMATION pi{};
    std::wstring cmd = L"\"" + exe_path + L"\" --run-once";
    BOOL ok = CreateProcessW(
        exe_path.c_str(),
        cmd.data(),
        nullptr,
        nullptr,
        TRUE,
        0,
        nullptr,
        nullptr,
        &si,
        &pi);

    CloseHandle(child_stdin_rd);
    CloseHandle(child_stdout_wr);

    if (!ok) {
        CloseHandle(child_stdin_wr);
        CloseHandle(child_stdout_rd);
        return nlohmann::json({{"schema_version", 2}, {"status", "error"}, {"error_message", "CreateProcess failed"}}).dump();
    }

    // Drain stdout concurrently on a background thread to avoid 4 KB pipe deadlocks.
    std::string result;
    std::thread reader([&]() {
        char buf[4096];
        DWORD bytes_read = 0;
        while (ReadFile(child_stdout_rd, buf, sizeof(buf), &bytes_read, nullptr) && bytes_read > 0) {
            result.append(buf, static_cast<size_t>(bytes_read));
        }
    });

    std::string payload = line + "\n";
    size_t offset = 0;
    while (offset < payload.size()) {
        DWORD written = 0;
        if (!WriteFile(
                child_stdin_wr,
                payload.data() + offset,
                static_cast<DWORD>(payload.size() - offset),
                &written,
                nullptr) ||
            written == 0) {
            break;
        }
        offset += static_cast<size_t>(written);
    }
    CloseHandle(child_stdin_wr);

    DWORD wait_ms = timeout_s > 0 ? static_cast<DWORD>(timeout_s) * 1000u : INFINITE;
    DWORD wait_rc = WaitForSingleObject(pi.hProcess, wait_ms);
    if (wait_rc == WAIT_TIMEOUT) {
        TerminateProcess(pi.hProcess, 124);
        WaitForSingleObject(pi.hProcess, 1000);
        CancelIoEx(child_stdout_rd, nullptr);
        if (reader.joinable()) reader.join();
        CloseHandle(child_stdout_rd);
        CloseHandle(pi.hProcess);
        CloseHandle(pi.hThread);
        return nlohmann::json({{"schema_version", 2}, {"status", "timeout"}, {"error_message", "worker child timed out"}}).dump();
    }

    if (reader.joinable()) reader.join();
    CloseHandle(child_stdout_rd);

    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);

    while (!result.empty() && (result.back() == '\n' || result.back() == '\r')) {
        result.pop_back();
    }
    if (exit_code != 0) {
        return nlohmann::json({
            {"schema_version", 2},
            {"status", "crashed"},
            {"error_message", "worker child exited with code " + std::to_string(exit_code)},
        }).dump();
    }
    if (result.empty()) {
        return nlohmann::json({{"schema_version", 2}, {"status", "crashed"}, {"error_message", "worker child exited without output"}}).dump();
    }
    return result;
}
#else
std::string run_isolated_posix(const std::string& line, int timeout_s) {
    int pipefd[2];
    if (pipe(pipefd) != 0) {
        return nlohmann::json({{"schema_version", 2}, {"status", "error"}, {"error_message", "pipe() failed"}}).dump();
    }

    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return nlohmann::json({{"schema_version", 2}, {"status", "error"}, {"error_message", "fork() failed"}}).dump();
    }

    if (pid == 0) {
        close(pipefd[0]);
        dup2(STDERR_FILENO, STDOUT_FILENO);
        sigset_t sigset;
        sigemptyset(&sigset);
        sigaddset(&sigset, SIGALRM);
        sigprocmask(SIG_UNBLOCK, &sigset, nullptr);
        signal(SIGALRM, SIG_DFL);
        if (timeout_s > 0) {
            alarm(static_cast<unsigned int>(timeout_s));
        }
        std::string out_str = execute_single_json(line);
        const char* ptr = out_str.data();
        size_t rem = out_str.size();
        while (rem > 0) {
            ssize_t w = write(pipefd[1], ptr, rem);
            if (w < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (w == 0) break;
            ptr += w;
            rem -= static_cast<size_t>(w);
        }
        close(pipefd[1]);
        _exit(0);
    }

    close(pipefd[1]);
    std::string result;
    char buf[4096];
    bool timed_out = false;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(std::max(1, timeout_s) + 1);

    while (true) {
        int poll_ms = -1;
        if (timeout_s > 0) {
            auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              deadline - std::chrono::steady_clock::now())
                              .count();
            if (rem_ms <= 0) {
                timed_out = true;
                break;
            }
            poll_ms = static_cast<int>(std::min<int64_t>(rem_ms, 5000));
        }
        struct pollfd pfd{};
        pfd.fd = pipefd[0];
        pfd.events = POLLIN;
        int pr = poll(&pfd, 1, poll_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) {
            if (timeout_s > 0 && std::chrono::steady_clock::now() >= deadline) {
                timed_out = true;
                break;
            }
            continue;
        }
        ssize_t n = read(pipefd[0], buf, sizeof(buf));
        if (n > 0) {
            result.append(buf, static_cast<size_t>(n));
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            break;
        }
    }
    close(pipefd[0]);
    if (timed_out) {
        kill(pid, SIGKILL);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }

    if (timed_out) {
        return nlohmann::json({
            {"schema_version", 2},
            {"status", "timeout"},
            {"error_message", "worker child timed out"},
        }).dump();
    }
    if (WIFSIGNALED(status)) {
        int sig = WTERMSIG(status);
        if (sig == SIGALRM) {
            return nlohmann::json({
                {"schema_version", 2},
                {"status", "timeout"},
                {"error_message", "worker child timed out (SIGALRM)"},
            }).dump();
        }
        return nlohmann::json({
            {"schema_version", 2},
            {"status", "crashed"},
            {"error_message", "worker child killed by signal " + std::to_string(sig)},
        }).dump();
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        return nlohmann::json({
            {"schema_version", 2},
            {"status", "crashed"},
            {"error_message", "worker child exited abnormally"},
        }).dump();
    }
    if (result.empty()) {
        return nlohmann::json({
            {"schema_version", 2},
            {"status", "crashed"},
            {"error_message", "worker child exited without output"},
        }).dump();
    }
    return result;
}
#endif

}  // namespace

// Process-isolated persistent worker (NDJSON-over-Pipe).
// Supports request_id envelope {"request_id": ..., "timeout_s": ..., "request": ...}
// and emits startup hello handshake {"hello": {"schema_version": 2, ...}}.
int sc_main(int argc, char* argv[]) {
    std::ios::sync_with_stdio(false);

    if (argc >= 2 && std::string(argv[1]) == "--run-once") {
        std::string line;
        if (!std::getline(std::cin, line)) {
            return 1;
        }
        while (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            return 1;
        }
        std::cout << execute_single_json(line) << "\n" << std::flush;
        return 0;
    }

#ifdef _WIN32
    SetEnvironmentVariableA("SYSTEMC_DISABLE_COPYRIGHT_MESSAGE", "1");
    std::wstring self_exe = get_self_exe_path_win32();
#endif

    nlohmann::json hello = {
        {"hello", {{"schema_version", 2}, {"protocol", "ndjson-v2"}}}
    };
    std::cout << hello.dump() << "\n" << std::flush;

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) continue;

        bool wrapped = false;
        std::string request_id;
        int timeout_s = 30;
        std::string req_payload = line;

        try {
            auto parsed = nlohmann::json::parse(line);
            if (parsed.is_object() && parsed.contains("request_id") && parsed.contains("request")) {
                wrapped = true;
                request_id = parsed.at("request_id").get<std::string>();
                timeout_s = std::clamp(parsed.value("timeout_s", 30), 1, 3600);
                req_payload = parsed.at("request").dump();
            }
        } catch (const std::exception& ex) {
            nlohmann::json err_body = {
                {"schema_version", 2},
                {"status", "error"},
                {"error_message", std::string("invalid JSON input: ") + ex.what()},
            };
            if (wrapped) {
                nlohmann::json env = {
                    {"request_id", request_id},
                    {"result", std::move(err_body)},
                };
                std::cout << env.dump() << "\n" << std::flush;
            } else {
                std::cout << err_body.dump() << "\n" << std::flush;
            }
            continue;
        }

#ifdef _WIN32
        std::string out = run_isolated_win32(self_exe, req_payload, timeout_s);
#else
        std::string out = run_isolated_posix(req_payload, timeout_s);
#endif
        if (wrapped) {
            try {
                auto res_j = nlohmann::json::parse(out);
                nlohmann::json env = {
                    {"request_id", request_id},
                    {"result", std::move(res_j)},
                };
                std::cout << env.dump() << "\n" << std::flush;
            } catch (const std::exception& ex) {
                nlohmann::json env = {
                    {"request_id", request_id},
                    {"result", {{"schema_version", 2}, {"status", "crashed"}, {"error_message", ex.what()}}},
                };
                std::cout << env.dump() << "\n" << std::flush;
            }
        } else {
            std::cout << out << "\n" << std::flush;
        }
    }
    return 0;
}
