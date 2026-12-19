#include <gtest/gtest.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#else
#include <cerrno>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>
#include <systemc>

#include "heterobus/arbiters/arbiter_base.hpp"
#include "heterobus/config/spec_types.hpp"
#include "heterobus/engine/sc_simulation_runner.hpp"
#include "heterobus/targets/memory_target.hpp"

using namespace heterobus;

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

// Helper: execute a SystemC simulation inside an isolated child process
// (POSIX fork / Win32 CreateProcess) so multiple SystemC GTest cases never collide on sc_simcontext.
nlohmann::json run_sim_forked(const SimulationRequest& req) {
#ifdef _WIN32
    SetEnvironmentVariableA("SYSTEMC_DISABLE_COPYRIGHT_MESSAGE", "1");
    std::vector<wchar_t> exe_buf(MAX_PATH);
    std::wstring self_exe;
    while (true) {
        DWORD exe_len = GetModuleFileNameW(nullptr, exe_buf.data(), static_cast<DWORD>(exe_buf.size()));
        if (exe_len == 0) break;
        if (exe_len < exe_buf.size() - 1) {
            self_exe.assign(exe_buf.data(), exe_len);
            break;
        }
        exe_buf.resize(exe_buf.size() * 2);
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE child_stdin_rd = nullptr;
    HANDLE child_stdin_wr = nullptr;
    HANDLE child_stdout_rd = nullptr;
    HANDLE child_stdout_wr = nullptr;

    EXPECT_TRUE(CreatePipe(&child_stdin_rd, &child_stdin_wr, &sa, 0));
    SetHandleInformation(child_stdin_wr, HANDLE_FLAG_INHERIT, 0);
    EXPECT_TRUE(CreatePipe(&child_stdout_rd, &child_stdout_wr, &sa, 0));
    SetHandleInformation(child_stdout_rd, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = child_stdin_rd;
    si.hStdOutput = child_stdout_wr;
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);

    PROCESS_INFORMATION pi{};
    std::wstring cmd = L"\"" + self_exe + L"\" --sim-worker";
    BOOL ok = CreateProcessW(
        self_exe.c_str(),
        cmd.data(),
        nullptr,
        nullptr,
        TRUE,
        CREATE_NO_WINDOW,
        nullptr,
        nullptr,
        &si,
        &pi);
    CloseHandle(child_stdin_rd);
    CloseHandle(child_stdout_wr);
    if (!ok) {
        CloseHandle(child_stdin_wr);
        CloseHandle(child_stdout_rd);
        ADD_FAILURE() << "CreateProcessW failed for test worker";
        return nlohmann::json::object();
    }

    std::string out;
    std::thread reader([&]() {
        char buf[4096];
        DWORD bytes_read = 0;
        while (ReadFile(child_stdout_rd, buf, sizeof(buf), &bytes_read, nullptr) && bytes_read > 0) {
            out.append(buf, static_cast<size_t>(bytes_read));
        }
    });

    std::string payload = heterobus::serialize_simulation_request(req).dump() + "\n";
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

    WaitForSingleObject(pi.hProcess, INFINITE);
    if (reader.joinable()) reader.join();
    CloseHandle(child_stdout_rd);
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    EXPECT_EQ(exit_code, 0u);
    return nlohmann::json::parse(out);
#else
    int pipefd[2];
    EXPECT_EQ(pipe(pipefd), 0);
    pid_t pid = fork();
    EXPECT_GE(pid, 0);
    if (pid == 0) {
        close(pipefd[0]);
        auto res = run_systemc_simulation(req);
        std::string s = res.dump();
        const char* ptr = s.data();
        size_t rem = s.size();
        while (rem > 0) {
            ssize_t written = write(pipefd[1], ptr, rem);
            if (written < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (written == 0) break;
            ptr += written;
            rem -= static_cast<size_t>(written);
        }
        close(pipefd[1]);
        _exit(0);
    }
    close(pipefd[1]);
    std::string out;
    char buf[4096];
    while (true) {
        ssize_t n = read(pipefd[0], buf, sizeof(buf));
        if (n > 0) {
            out.append(buf, static_cast<size_t>(n));
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            break;
        }
    }
    close(pipefd[0]);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {
    }
    EXPECT_TRUE(WIFEXITED(st));
    EXPECT_EQ(WEXITSTATUS(st), 0);
    return nlohmann::json::parse(out);
#endif
}

}  // namespace

TEST(Axi4Split4KbTest, SplitsAcross4KbBoundaryAndConservesBytes) {
    // Start 128 bytes before 4KB boundary, transfer 512 bytes on 16-byte bus, max 16 beats (256B)
    auto chunks = split_axi4_bursts(3968, 512, 16, 16);
    ASSERT_EQ(chunks.size(), 3u);
    EXPECT_EQ(chunks[0].addr, 3968u);
    EXPECT_EQ(chunks[0].size_bytes, 128u);
    EXPECT_EQ(chunks[0].n_beats, 8u);
    EXPECT_EQ(chunks[1].addr, 4096u);
    EXPECT_EQ(chunks[1].size_bytes, 256u);
    EXPECT_EQ(chunks[1].n_beats, 16u);
    EXPECT_EQ(chunks[2].addr, 4352u);
    EXPECT_EQ(chunks[2].size_bytes, 128u);
    EXPECT_EQ(chunks[2].n_beats, 8u);

    uint64_t total = 0;
    for (const auto& c : chunks) {
        total += c.size_bytes;
        EXPECT_LE((c.addr % 4096ULL) + c.size_bytes, 4096ULL);
    }
    EXPECT_EQ(total, 512u);
}

TEST(DrRArbiterFairnessTest, VariableBurstBandwidthErrorUnder1Percent) {
    std::vector<MasterSpec> masters(2);
    masters[0].id = "M0";
    masters[0].weight = 1;
    masters[1].id = "M1";
    masters[1].weight = 1;

    auto arb = create_arbiter("DRR", masters, 256, 32);
    // M0 sends 64B bursts, M1 sends 512B bursts
    uint64_t bytes_served[2] = {0, 0};
    for (int step = 0; step < 2000; ++step) {
        std::vector<ArbRequest> cands = {
            {0, 1, 4, 64, 0},
            {1, 1, 4, 512, 0},
        };
        int w = arb->select(cands, static_cast<uint64_t>(step) * 1000ULL, 1000ULL);
        ASSERT_GE(w, 0);
        bytes_served[cands[w].master_idx] += cands[w].bytes;
    }
    double ratio = static_cast<double>(bytes_served[0]) / static_cast<double>(bytes_served[1]);
    EXPECT_NEAR(ratio, 1.0, 0.01);
}

TEST(Axi4QosAgingTest, LowQosRequestNotStarvedAfterAging) {
    std::vector<MasterSpec> masters(2);
    masters[0].id = "HIGH";
    masters[1].id = "LOW";
    auto arb = create_arbiter("AXI4_QOS", masters, 256, 10);

    // At t=0, HIGH (qos=12) beats LOW (qos=2)
    std::vector<ArbRequest> cands = {
        {0, 1, 12, 64, 0},
        {1, 1, 2, 64, 0},
    };
    EXPECT_EQ(arb->select(cands, 0, 1000), 0);

    // After 110 cycles (aging_cycles=10 -> +11 boost => eff_qos = 13 > 12), LOW wins
    cands[0].enqueue_ps = 110000; EXPECT_EQ(arb->select(cands, 110000, 1000), 1);
}

TEST(BankedDramRowConflictTest, OpenPageHitVsConflictTiming) {
    SimulationRequest req;
    req.architecture.bus_width_bits = 128;
    req.architecture.bus_freq_mhz = 1000.0;
    req.architecture.max_burst_beats = 4;

    MasterSpec m;
    m.id = "CPU";
    m.kind = "CPU";
    m.max_outstanding = 1;
    req.architecture.masters.push_back(m);

    SlaveSpec dram;
    dram.id = "DRAM";
    dram.kind = "BankedDRAM";
    dram.base_addr = 0;
    dram.size_bytes = 64ULL * 1024ULL * 1024ULL;
    dram.num_banks = 4;
    dram.row_size_bytes = 4096;
    dram.page_policy = "open_page";
    dram.t_rp_ns = 14.0;
    dram.t_rcd_ns = 14.0;
    dram.t_cas_ns = 14.0;
    req.architecture.slaves.push_back(dram);

    // Access 1: Bank 0 Row 0 (cold -> 28ns)
    // Access 2: Bank 0 Row 0 (hit -> 14ns)
    // Access 3: Bank 0 Row 1 (addr = 4*4096 = 16384 -> conflict -> 42ns)
    req.workload.name = "dram_test";
    req.workload.tasks = {
        {"t0", "CPU", "DRAM", "READ", 0, 64, 0.0, 4, {}, "normal"},
        {"t1", "CPU", "DRAM", "READ", 64, 64, 0.0, 4, {"t0"}, "normal"},
        {"t2", "CPU", "DRAM", "READ", 16384, 64, 0.0, 4, {"t1"}, "normal"},
    };
    req.options.record_tx_details = true;

    auto res = run_sim_forked(req);
    EXPECT_EQ(res.at("status"), "ok");
    EXPECT_EQ(res.at("dram_row_hits").get<uint64_t>(), 1u);
    EXPECT_EQ(res.at("dram_row_conflicts").get<uint64_t>(), 1u);
    const auto& txs = res.at("tx_records");
    ASSERT_EQ(txs.size(), 3u);
    EXPECT_EQ(txs[0].at("target_ps").get<uint64_t>(), 28000u);
    EXPECT_EQ(txs[1].at("target_ps").get<uint64_t>(), 14000u);
    EXPECT_EQ(txs[2].at("target_ps").get<uint64_t>(), 42000u);
}

TEST(Axi4ReadWriteAsymmetryTest, ExactZeroPsParityWithAnalyticalFormula) {
    SimulationRequest req;
    req.architecture.topology = "shared_bus";
    req.architecture.tlm_mode = "TLM_AT";
    req.architecture.bus_width_bits = 128;  // 16 bytes/beat
    req.architecture.bus_freq_mhz = 1000.0; // 1000 ps/cycle
    req.architecture.c_arb_cycles = 1;
    req.architecture.c_addr_cycles = 1;
    req.architecture.c_bresp_cycles = 1;
    req.architecture.max_burst_beats = 16;

    MasterSpec m;
    m.id = "CPU";
    m.kind = "CPU";
    m.max_outstanding = 1;
    req.architecture.masters.push_back(m);

    SlaveSpec sram;
    sram.id = "SRAM";
    sram.kind = "SimpleSRAM";
    sram.base_addr = 0;
    sram.size_bytes = 1024 * 1024;
    sram.read_latency_ns = 10.0;  // 10000 ps
    sram.write_latency_ns = 12.0; // 12000 ps
    req.architecture.slaves.push_back(sram);

    // 256 bytes = 16 beats
    // READ expected  = (1 + 1)*1000 + 10000 + 16*1000 = 28000 ps
    // WRITE expected = (1 + 1 + 16)*1000 + 12000 + 1*1000 = 31000 ps
    req.workload.name = "rw_asymmetry";
    req.workload.tasks = {
        {"rd", "CPU", "SRAM", "READ", 0, 256, 0.0, 4, {}, "normal"},
        {"wr", "CPU", "SRAM", "WRITE", 256, 256, 0.0, 4, {"rd"}, "normal"},
    };
    req.options.record_tx_details = true;

    auto res = run_sim_forked(req);
    EXPECT_EQ(res.at("status"), "ok");
    const auto& txs = res.at("tx_records");
    ASSERT_EQ(txs.size(), 2u);
    EXPECT_EQ(txs[0].at("latency_ps").get<uint64_t>(), 28000u);
    EXPECT_EQ(txs[1].at("latency_ps").get<uint64_t>(), 31000u);
    EXPECT_EQ(res.at("total_sim_time_ps").get<uint64_t>(), 59000u);
}

TEST(HierarchicalBridgeUpsizerTest, ConservesBytesAndAddsPackingLatency) {
    SimulationRequest req;
    req.architecture.topology = "hierarchical_bus";
    req.architecture.tlm_mode = "TLM_AT";
    req.architecture.bus_width_bits = 256;  // 32B backbone
    req.architecture.bus_freq_mhz = 1000.0;
    req.architecture.bridge.local_width_bits = 64;  // 8B local -> 4x Upsizer
    req.architecture.bridge.local_freq_mhz = 500.0;
    req.architecture.bridge.cdc_sync_cycles = 2;
    req.architecture.bridge.store_and_forward = true;
    req.architecture.bridge.local_masters = {"CPU"};

    MasterSpec m;
    m.id = "CPU";
    m.kind = "CPU";
    m.max_outstanding = 2;
    req.architecture.masters.push_back(m);

    SlaveSpec sram;
    sram.id = "SRAM";
    sram.kind = "SimpleSRAM";
    sram.base_addr = 0;
    sram.size_bytes = 1024 * 1024;
    sram.read_latency_ns = 10.0;
    req.architecture.slaves.push_back(sram);

    req.workload.name = "bridge_upsizer";
    req.workload.tasks = {
        {"t0", "CPU", "SRAM", "READ", 0, 128, 0.0, 4, {}, "normal"},
    };
    req.options.record_tx_details = true;

    auto res = run_sim_forked(req);
    EXPECT_EQ(res.at("status"), "ok");
    EXPECT_EQ(res.at("total_bytes").get<uint64_t>(), 128u);
    EXPECT_GT(res.at("bridge_pack_cycles").get<uint64_t>(), 0u);
    EXPECT_GT(res.at("tx_records")[0].at("bridge_ps").get<uint64_t>(), 0u);
}


TEST(TrueTdmaEmptySlotWasteTest, NonWorkConservingEmptySlotWaitsAndCountsWaste) {
    SimulationRequest req;
    req.architecture.topology = "shared_bus";
    req.architecture.tlm_mode = "TLM_AT";
    req.architecture.arbiter = "TDMA";
    req.architecture.bus_width_bits = 128;
    req.architecture.bus_freq_mhz = 1000.0;  // 1000 ps/cycle
    req.architecture.split_rw_channels = true;

    // Master 0 owns cycles [0..19] (20 cycles) but has NO tasks!
    // Master 1 owns cycles [20..39] (20 cycles) and issues a READ at t=0.
    // True non-work-conserving TDMA MUST waste Master 0's 20-cycle slot before granting Master 1!
    MasterSpec m0;
    m0.id = "M0_IDLE";
    m0.kind = "CPU";
    m0.tdma_slot_cycles = 20;
    m0.max_outstanding = 2;
    MasterSpec m1;
    m1.id = "M1_ACTIVE";
    m1.kind = "VPU";
    m1.tdma_slot_cycles = 20;
    m1.max_outstanding = 2;
    req.architecture.masters = {m0, m1};

    SlaveSpec sram;
    sram.id = "SRAM";
    sram.kind = "SimpleSRAM";
    sram.base_addr = 0;
    sram.size_bytes = 1024 * 1024;
    sram.read_latency_ns = 10.0;
    req.architecture.slaves = {sram};

    req.workload.name = "tdma_empty_slot";
    req.workload.tasks = {
        {"t0", "M1_ACTIVE", "SRAM", "READ", 0, 64, 0.0, 4, {}, "normal"},
    };
    req.options.record_tx_details = true;

    auto res = run_sim_forked(req);
    EXPECT_EQ(res.at("status"), "ok");
    EXPECT_GE(res.at("tdma_wasted_cycles").get<uint64_t>(), 20u);
    ASSERT_EQ(res.at("tx_records").size(), 1u);
    // Master 1 waited at least 20 cycles (20000 ps) for M0's empty slot
    EXPECT_GE(res.at("tx_records")[0].at("contention_ps").get<uint64_t>(), 20000u);
}

TEST(SplitRwFalseMutexTest, HalfDuplexBusSerializesReqAndResp) {
    auto build_req = [](bool split_rw) {
        SimulationRequest req;
        req.architecture.topology = "shared_bus";
        req.architecture.tlm_mode = "TLM_AT";
        req.architecture.arbiter = "RR";
        req.architecture.bus_width_bits = 128;
        req.architecture.bus_freq_mhz = 1000.0;
        req.architecture.max_burst_beats = 16;
        req.architecture.split_rw_channels = split_rw;

        MasterSpec m0;
        m0.id = "M0";
        m0.kind = "VPU";
        m0.max_outstanding = 4;
        MasterSpec m1;
        m1.id = "M1";
        m1.kind = "CIM";
        m1.max_outstanding = 4;
        req.architecture.masters = {m0, m1};

        SlaveSpec sram;
        sram.id = "SRAM";
        sram.kind = "SimpleSRAM";
        sram.base_addr = 0;
        sram.size_bytes = 1024 * 1024;
        sram.read_latency_ns = 10.0;
        sram.write_latency_ns = 10.0;
        req.architecture.slaves = {sram};

        // Concurrent READ + WRITE streams: split_rw=false must serialize req & resp on 1 bus!
        req.workload.name = "split_rw_mutex";
        req.workload.tasks = {
            {"r0", "M0", "SRAM", "READ", 0, 2048, 0.0, 4, {}, "normal"},
            {"w0", "M1", "SRAM", "WRITE", 4096, 2048, 0.0, 4, {}, "normal"},
        };
        return req;
    };

    auto res_split = run_sim_forked(build_req(true));
    auto res_half = run_sim_forked(build_req(false));
    EXPECT_EQ(res_split.at("status"), "ok");
    EXPECT_EQ(res_half.at("status"), "ok");
    EXPECT_GT(
        res_half.at("total_sim_time_ps").get<uint64_t>(),
        res_split.at("total_sim_time_ps").get<uint64_t>());
    EXPECT_GT(res_half.at("bus_utilization").get<double>(), 0.0);
    EXPECT_LE(res_half.at("bus_utilization").get<double>(), 1.0);
}

TEST(QuadrantWallClockConservationTest, MultiOutstandingNeverInflatesWallTime) {
    auto build_req = [](int max_out) {
        SimulationRequest req;
        req.architecture.topology = "shared_bus";
        req.architecture.tlm_mode = "TLM_AT";
        req.architecture.bus_width_bits = 128;
        req.architecture.bus_freq_mhz = 1000.0;
        req.architecture.max_burst_beats = 16;

        MasterSpec m0;
        m0.id = "CIM";
        m0.kind = "CIM";
        m0.max_outstanding = max_out;
        req.architecture.masters = {m0};

        SlaveSpec sram;
        sram.id = "SRAM";
        sram.kind = "SimpleSRAM";
        sram.base_addr = 0;
        sram.size_bytes = 1024 * 1024;
        sram.read_latency_ns = 20.0;
        req.architecture.slaves = {sram};

        req.workload.name = "quad_wall_test";
        req.workload.tasks = {
            {"t0", "CIM", "SRAM", "READ", 0, 4096, 100.0, 4, {}, "normal"},
        };
        return req;
    };

    auto r1 = run_sim_forked(build_req(1));
    auto r8 = run_sim_forked(build_req(8));
    for (const auto& res : {r1, r8}) {
        uint64_t sim_ps = res.at("total_sim_time_ps").get<uint64_t>();
        const auto& m = res.at("masters").at("CIM");
        uint64_t wall_sum = m.at("compute_time_ps").get<uint64_t>() +
                            m.at("transfer_time_ps").get<uint64_t>() +
                            m.at("contention_time_ps").get<uint64_t>() +
                            m.at("outstanding_stall_ps").get<uint64_t>();
        // Orthogonal wall-clock sum MUST NOT exceed total simulation wall time
        EXPECT_LE(wall_sum, sim_ps);
    }
    // Pipelined M=8 finishes faster than M=1
    EXPECT_LT(
        r8.at("total_sim_time_ps").get<uint64_t>(),
        r1.at("total_sim_time_ps").get<uint64_t>());
}

TEST(DeadlockDetectionTest, ReverseIntraMasterDepsReportsDeadlock) {
    SimulationRequest req;
    req.architecture.topology = "shared_bus";
    MasterSpec m;
    m.id = "CPU";
    m.kind = "CPU";
    req.architecture.masters = {m};
    SlaveSpec sram;
    sram.id = "SRAM";
    sram.kind = "SimpleSRAM";
    sram.base_addr = 0;
    sram.size_bytes = 1024 * 1024;
    req.architecture.slaves = {sram};
    req.workload.name = "deadlock";
    req.workload.tasks = {
        {"t0", "CPU", "SRAM", "READ", 0, 64, 0.0, 4, {"t1"}, "normal"},
        {"t1", "CPU", "SRAM", "READ", 64, 64, 0.0, 4, {}, "normal"},
    };
    auto res = run_sim_forked(req);
    EXPECT_EQ(res.at("status"), "deadlock");
    EXPECT_NE(res.at("error_message").get<std::string>().find("t0"), std::string::npos);
}

TEST(AddressDecodeErrorTest, OutOfRangeAddressReturnsError) {
    SimulationRequest req;
    req.architecture.topology = "shared_bus";
    MasterSpec m;
    m.id = "CPU";
    m.kind = "CPU";
    req.architecture.masters = {m};
    SlaveSpec sram;
    sram.id = "SRAM";
    sram.kind = "SimpleSRAM";
    sram.base_addr = 0;
    sram.size_bytes = 65536;
    req.architecture.slaves = {sram};
    req.workload.name = "oob";
    req.workload.tasks = {
        {"t0", "CPU", "SRAM", "READ", 0x10000000ULL, 64, 0.0, 4, {}, "normal"},
    };
    auto res = run_sim_forked(req);
    EXPECT_EQ(res.at("status"), "error");
    EXPECT_EQ(res.at("address_errors").get<uint64_t>(), 1u);
}

TEST(HierarchicalIsolationTest, LocalTrafficUnaffectedByBackboneLoad) {
    auto build_hier = [](uint64_t bb_bytes) {
        SimulationRequest req;
        req.architecture.topology = "hierarchical_bus";
        req.architecture.bus_width_bits = 128;
        req.architecture.bus_freq_mhz = 1000.0;
        req.architecture.bridge.local_width_bits = 64;
        req.architecture.bridge.local_freq_mhz = 500.0;
        req.architecture.bridge.local_masters = {"CPU"};
        req.architecture.bridge.local_slaves = {"LSRAM"};

        MasterSpec cpu;
        cpu.id = "CPU";
        cpu.kind = "CPU";
        cpu.max_outstanding = 4;
        MasterSpec cim;
        cim.id = "CIM";
        cim.kind = "CIM";
        cim.max_outstanding = 8;
        req.architecture.masters = {cpu, cim};

        SlaveSpec lsram;
        lsram.id = "LSRAM";
        lsram.kind = "SimpleSRAM";
        lsram.base_addr = 0;
        lsram.size_bytes = 1024 * 1024;
        lsram.read_latency_ns = 5.0;
        SlaveSpec dram;
        dram.id = "DRAM";
        dram.kind = "BankedDRAM";
        dram.base_addr = 1024 * 1024;
        dram.size_bytes = 16 * 1024 * 1024;
        req.architecture.slaves = {lsram, dram};

        req.workload.name = "hier_isolation";
        req.workload.tasks = {
            {"c0", "CPU", "LSRAM", "READ", 0, 128, 0.0, 15, {}, "cpu_ctrl"},
            {"c1", "CPU", "LSRAM", "READ", 128, 128, 0.0, 15, {"c0"}, "cpu_ctrl"},
            {"d0", "CIM", "DRAM", "READ", 1024 * 1024, bb_bytes, 0.0, 4, {}, "cim_weight_reload"},
        };
        return req;
    };

    auto r_light = run_sim_forked(build_hier(1024));
    auto r_heavy = run_sim_forked(build_hier(16384));
    EXPECT_EQ(r_light.at("status"), "ok");
    EXPECT_EQ(r_heavy.at("status"), "ok");
    double p99_light = r_light.at("masters").at("CPU").at("p99_latency_ns").get<double>();
    double p99_heavy = r_heavy.at("masters").at("CPU").at("p99_latency_ns").get<double>();
    EXPECT_DOUBLE_EQ(p99_light, p99_heavy);
}

TEST(MemoryPortContentionTest, DramPortLimitsSustainedBandwidth) {
    SimulationRequest req;
    req.architecture.topology = "crossbar";
    req.architecture.bus_width_bits = 512;  // 96 GB/s bus
    req.architecture.bus_freq_mhz = 1500.0;
    req.architecture.max_burst_beats = 16;

    MasterSpec m;
    m.id = "CIM";
    m.kind = "CIM";
    m.max_outstanding = 16;
    req.architecture.masters = {m};

    SlaveSpec dram;
    dram.id = "DRAM";
    dram.kind = "BankedDRAM";
    dram.base_addr = 0;
    dram.size_bytes = 64ULL * 1024ULL * 1024ULL;
    dram.num_banks = 8;
    dram.port_width_bits = 64;   // 8 GB/s memory port ceiling
    dram.mem_freq_mhz = 1000.0;
    dram.num_ports = 1;
    req.architecture.slaves = {dram};

    req.workload.name = "dram_port_cap";
    req.workload.tasks = {
        {"t0", "CIM", "DRAM", "READ", 0, 16384, 0.0, 4, {}, "cim_weight_reload"},
    };
    auto res = run_sim_forked(req);
    EXPECT_EQ(res.at("status"), "ok");
    // Sustained throughput must be strictly bounded by 8.0 GB/s memory port ceiling
    EXPECT_LE(res.at("system_throughput_gbps").get<double>(), 8.0);
}

TEST(SixStateAttributionTest, SumEqualsActiveWindowZeroPs) {
    SimulationRequest req;
    req.architecture.topology = "shared_bus";
    req.architecture.bus_width_bits = 128;
    req.architecture.bus_freq_mhz = 1000.0;
    MasterSpec m0;
    m0.id = "CPU";
    m0.kind = "CPU";
    m0.max_outstanding = 4;
    MasterSpec m1;
    m1.id = "CIM";
    m1.kind = "CIM";
    m1.max_outstanding = 4;
    req.architecture.masters = {m0, m1};

    SlaveSpec dram;
    dram.id = "DRAM";
    dram.kind = "BankedDRAM";
    dram.base_addr = 0;
    dram.size_bytes = 16 * 1024 * 1024;
    req.architecture.slaves = {dram};

    req.workload.name = "six_state";
    req.workload.tasks = {
        {"c0", "CPU", "DRAM", "READ", 0, 512, 20.0, 15, {}, "cpu_ctrl"},
        {"m0", "CIM", "DRAM", "READ", 4096, 4096, 30.0, 4, {}, "cim_weight_reload"},
    };
    auto res = run_sim_forked(req);
    EXPECT_EQ(res.at("status"), "ok");
    uint64_t sim_ps = res.at("total_sim_time_ps").get<uint64_t>();
    for (const auto& mid : {"CPU", "CIM"}) {
        const auto& m = res.at("masters").at(mid);
        uint64_t sum6 = m.at("compute_time_ps").get<uint64_t>() +
                        m.at("outstanding_stall_ps").get<uint64_t>() +
                        m.at("arb_wait_time_ps").get<uint64_t>() +
                        m.at("bus_xfer_time_ps").get<uint64_t>() +
                        m.at("memory_time_ps").get<uint64_t>() +
                        m.at("resp_wait_time_ps").get<uint64_t>();
        uint64_t active_w = m.at("active_window_ps").get<uint64_t>();
        uint64_t idle_ps = m.at("idle_time_ps").get<uint64_t>();
        EXPECT_EQ(sum6, active_w);
    EXPECT_EQ(active_w + idle_ps, sim_ps);
    }
}

TEST(TlmLtModeTest, MatchesAnalyticalLatencyAndRecordsDetails) {
    SimulationRequest req;
    req.architecture.topology = "shared_bus";
    req.architecture.tlm_mode = "TLM_LT";
    req.architecture.bus_width_bits = 128;
    req.architecture.bus_freq_mhz = 1000.0;
    req.architecture.c_arb_cycles = 1;
    req.architecture.c_addr_cycles = 1;
    req.architecture.c_bresp_cycles = 1;
    req.architecture.max_burst_beats = 16;

    MasterSpec m;
    m.id = "CPU";
    m.kind = "CPU";
    req.architecture.masters = {m};

    SlaveSpec sram;
    sram.id = "SRAM";
    sram.kind = "SimpleSRAM";
    sram.base_addr = 0;
    sram.size_bytes = 1024 * 1024;
    sram.read_latency_ns = 10.0;
    req.architecture.slaves = {sram};

    req.workload.name = "lt_test";
    req.workload.tasks = {
        {"t0", "CPU", "SRAM", "READ", 0, 256, 0.0, 4, {}, "normal"},
    };
    req.options.record_tx_details = true;

    auto res = run_sim_forked(req);
    EXPECT_EQ(res.at("status"), "ok");
    ASSERT_EQ(res.at("tx_records").size(), 1u);
    EXPECT_EQ(res.at("tx_records")[0].at("latency_ps").get<uint64_t>(), 28000u);
}

TEST(ArbitersFpWrrUnknownTest, SelectsExpectedMastersAndRejectsUnknown) {
    std::vector<MasterSpec> masters(2);
    masters[0].id = "M0";
    masters[0].weight = 2;
    masters[1].id = "M1";
    masters[1].weight = 1;

    auto fp = create_arbiter("FP", masters, 256, 32);
    std::vector<ArbRequest> cands = {
        {0, 1, 4, 64, 0},
        {1, 5, 4, 64, 1000},
    };
    EXPECT_EQ(fp->select(cands, 1000, 1000), 1);

    auto wrr = create_arbiter("WRR", masters, 256, 32);
    int m0_wins = 0;
    int m1_wins = 0;
    for (int i = 0; i < 6; ++i) {
        int w = wrr->select(cands, static_cast<uint64_t>(i) * 1000ULL, 1000);
        ASSERT_GE(w, 0);
        if (cands[static_cast<size_t>(w)].master_idx == 0) m0_wins++;
        else m1_wins++;
    }
    EXPECT_EQ(m0_wins, 4);
    EXPECT_EQ(m1_wins, 2);

    EXPECT_THROW(create_arbiter("UNKNOWN", masters, 256, 32), std::invalid_argument);
}

TEST(DrrSmallQuantumLargeBurstTest, RefillsInExactRoundsWithoutStall) {
    std::vector<MasterSpec> masters(2);
    masters[0].id = "M0";
    masters[0].weight = 1;
    masters[1].id = "M1";
    masters[1].weight = 1;

    auto arb = create_arbiter("DRR", masters, 16, 32);
    std::vector<ArbRequest> cands = {
        {0, 1, 4, 16384, 0},
        {1, 1, 4, 16384, 0},
    };
    int w0 = arb->select(cands, 0, 1000);
    int w1 = arb->select(cands, 1000, 1000);
    EXPECT_EQ(w0, 0);
    EXPECT_EQ(w1, 1);
}

TEST(TdmaSubCycleAlignmentTest, LandsExactlyOnNextSlotBoundary) {
    std::vector<MasterSpec> masters(2);
    masters[0].id = "M0";
    masters[0].tdma_slot_cycles = 10;
    masters[1].id = "M1";
    masters[1].tdma_slot_cycles = 10;
    auto arb = create_arbiter("TDMA", masters, 256, 32);
    // Mid-cycle at 1500 ps with 1000 ps clock -> slot 0 ends at 10000 ps -> wait = 8500 ps.
    EXPECT_EQ(arb->next_slot_wait_ps(1500, 1000), 8500u);
    EXPECT_EQ(arb->next_slot_wait_ps(10500, 1000), 9500u);
}

TEST(BridgeDownsizerAndBackpressureTest, HandlesNarrowBackboneAndSmallFifo) {
    SimulationRequest req;
    req.architecture.topology = "hierarchical_bus";
    req.architecture.bus_width_bits = 64;  // 8B backbone (downsizer from 32B local)
    req.architecture.bus_freq_mhz = 1000.0;
    req.architecture.bridge.local_width_bits = 256;
    req.architecture.bridge.local_freq_mhz = 500.0;
    req.architecture.bridge.cdc_sync_cycles = 2;
    req.architecture.bridge.store_and_forward = true;
    req.architecture.bridge.fifo_depth = 1;
    req.architecture.bridge.local_masters = {"CPU"};

    MasterSpec cpu;
    cpu.id = "CPU";
    cpu.kind = "CPU";
    cpu.max_outstanding = 4;
    req.architecture.masters = {cpu};

    SlaveSpec sram;
    sram.id = "SRAM";
    sram.kind = "SimpleSRAM";
    sram.base_addr = 0;
    sram.size_bytes = 1024 * 1024;
    sram.read_latency_ns = 15.0;
    req.architecture.slaves = {sram};

    req.workload.name = "bridge_downsize_bp";
    req.workload.tasks = {
        {"t0", "CPU", "SRAM", "READ", 0, 1024, 0.0, 4, {}, "normal"},
    };
    req.options.record_tx_details = true;

    auto res = run_sim_forked(req);
    EXPECT_EQ(res.at("status"), "ok");
    EXPECT_EQ(res.at("total_bytes").get<uint64_t>(), 1024u);
    EXPECT_GT(res.at("bridge_pack_cycles").get<uint64_t>(), 0u);
}

TEST(PrefetchComputeConservationAndRawOrderTest, PreservesAttributionAndAvoidsRawBypass) {
    SimulationRequest req;
    req.architecture.topology = "shared_bus";
    req.architecture.bus_width_bits = 128;
    req.architecture.bus_freq_mhz = 1000.0;

    MasterSpec m;
    m.id = "VPU";
    m.kind = "VPU";
    m.max_outstanding = 4;
    m.prefetch_depth = 2;
    req.architecture.masters = {m};

    SlaveSpec sram;
    sram.id = "SRAM";
    sram.kind = "SimpleSRAM";
    sram.base_addr = 0;
    sram.size_bytes = 1024 * 1024;
    sram.read_latency_ns = 10.0;
    sram.write_latency_ns = 10.0;
    req.architecture.slaves = {sram};

    // t1 writes [256..512), t2 reads [256..512) -> t2 must NOT prefetch before t1 finishes!
    req.workload.name = "prefetch_raw";
    req.workload.tasks = {
        {"t0", "VPU", "SRAM", "READ", 0, 256, 80.0, 4, {}, "normal"},
        {"t1", "VPU", "SRAM", "WRITE", 256, 256, 0.0, 4, {}, "normal"},
        {"t2", "VPU", "SRAM", "READ", 256, 256, 0.0, 4, {}, "normal"},
    };
    req.options.record_tx_details = true;

    auto res = run_sim_forked(req);
    EXPECT_EQ(res.at("status"), "ok");
    const auto& txs = res.at("tx_records");
    uint64_t t1_issue = 0;
    uint64_t t2_issue = 0;
    for (const auto& r : txs) {
        if (r.at("task_id") == "t1") t1_issue = r.at("issue_ps").get<uint64_t>();
        if (r.at("task_id") == "t2") t2_issue = r.at("issue_ps").get<uint64_t>();
    }
    EXPECT_GE(t2_issue, t1_issue);
    const auto& mv = res.at("masters").at("VPU");
    EXPECT_LE(mv.at("compute_time_ps").get<uint64_t>(), 80000u);
}

TEST(MultiPortSramAndClosedPageDramTest, ParallelPortsAndClosedPageLatency) {
    auto build_sram = [](int ports) {
        SimulationRequest req;
        req.architecture.topology = "crossbar";
        req.architecture.bus_width_bits = 128;
        req.architecture.bus_freq_mhz = 1000.0;
        MasterSpec m0;
        m0.id = "M0";
        m0.kind = "CPU";
        m0.max_outstanding = 4;
        req.architecture.masters = {m0};
        SlaveSpec sram;
        sram.id = "SRAM";
        sram.kind = "SimpleSRAM";
        sram.base_addr = 0;
        sram.size_bytes = 1024 * 1024;
        sram.read_latency_ns = 40.0;
        sram.num_ports = ports;
        req.architecture.slaves = {sram};
        req.workload.name = "mp_sram";
        req.workload.tasks = {
            {"t0", "M0", "SRAM", "READ", 0, 512, 0.0, 4, {}, "normal"},
        };
        return req;
    };
    auto r1 = run_sim_forked(build_sram(1));
    auto r2 = run_sim_forked(build_sram(2));
    EXPECT_LT(r2.at("total_sim_time_ps").get<uint64_t>(), r1.at("total_sim_time_ps").get<uint64_t>());

    SimulationRequest dram_req;
    dram_req.architecture.topology = "shared_bus";
    MasterSpec m;
    m.id = "CPU";
    m.kind = "CPU";
    m.max_outstanding = 1;
    dram_req.architecture.masters = {m};
    SlaveSpec dram;
    dram.id = "DRAM";
    dram.kind = "BankedDRAM";
    dram.base_addr = 0;
    dram.size_bytes = 1024 * 1024;
    dram.page_policy = "closed_page";
    dram.t_rp_ns = 14.0;
    dram.t_rcd_ns = 14.0;
    dram.t_cas_ns = 14.0;
    dram_req.architecture.slaves = {dram};
    dram_req.workload.name = "closed_page";
    dram_req.workload.tasks = {
        {"t0", "CPU", "DRAM", "READ", 0, 64, 0.0, 4, {}, "normal"},
        {"t1", "CPU", "DRAM", "READ", 64, 64, 0.0, 4, {"t0"}, "normal"},
    };
    dram_req.options.record_tx_details = true;
    auto rd = run_sim_forked(dram_req);
    EXPECT_EQ(rd.at("status"), "ok");
    EXPECT_EQ(rd.at("dram_row_hits").get<uint64_t>(), 0u);
    EXPECT_EQ(rd.at("dram_row_conflicts").get<uint64_t>(), 2u);
    EXPECT_EQ(rd.at("tx_records")[0].at("target_ps").get<uint64_t>(), 42000u);
}

TEST(ParseValidationGuardsTest, RejectsInvalidDomainAndTraversalPaths) {
    nlohmann::json base = {
        {"schema_version", 2},
        {"architecture",
         {
             {"schema_version", 2},
             {"topology", "shared_bus"},
             {"bus_width_bits", 128},
             {"bus_freq_mhz", 1000.0},
             {"masters", {{{"id", "CPU"}, {"kind", "CPU"}}}},
             {"slaves", {{{"id", "SRAM"}, {"kind", "SimpleSRAM"}, {"base_addr", 0}, {"size_bytes", 65536}}}},
         }},
        {"workload",
         {
             {"name", "val"},
             {"tasks", {{{"id", "t0"}, {"master_id", "CPU"}, {"slave_id", "SRAM"}, {"op", "READ"}, {"base_addr", 0}, {"total_bytes", 64}}}},
         }},
    };
    EXPECT_NO_THROW(parse_simulation_request(base));

    auto bad_freq = base;
    bad_freq["architecture"]["bus_freq_mhz"] = 0.0;
    EXPECT_THROW(parse_simulation_request(bad_freq), std::invalid_argument);

    auto bad_width = base;
    bad_width["architecture"]["bus_width_bits"] = 4;
    EXPECT_THROW(parse_simulation_request(bad_width), std::invalid_argument);

    auto bad_path = base;
    bad_path["options"] = {{"trace_json_path", "../escape.json"}};
    EXPECT_THROW(parse_simulation_request(bad_path), std::invalid_argument);

    auto bad_ext = base;
    bad_ext["options"] = {{"vcd_path", "not_a_vcd.txt"}};
    EXPECT_THROW(parse_simulation_request(bad_ext), std::invalid_argument);
}

TEST(LargeTxDetailsResponseTest, StreamsOver4KbPipeWithoutDeadlock) {
    SimulationRequest req;
    req.architecture.topology = "shared_bus";
    req.architecture.bus_width_bits = 128;
    req.architecture.bus_freq_mhz = 1000.0;
    req.architecture.max_burst_beats = 4;
    MasterSpec m;
    m.id = "CIM";
    m.kind = "CIM";
    m.max_outstanding = 4;
    req.architecture.masters = {m};
    SlaveSpec sram;
    sram.id = "SRAM";
    sram.kind = "SimpleSRAM";
    sram.base_addr = 0;
    sram.size_bytes = 1024 * 1024;
    req.architecture.slaves = {sram};
    req.workload.name = "large_tx_resp";
    req.workload.tasks = {
        {"t0", "CIM", "SRAM", "READ", 0, 8192, 0.0, 4, {}, "normal"},
    };
    req.options.record_tx_details = true;
    req.options.max_tx_details = 256;

    auto res = run_sim_forked(req);
    EXPECT_EQ(res.at("status"), "ok");
    EXPECT_GT(res.dump().size(), 8192u);
}

TEST(DeadlockNoLeakTest, InflightPayloadsCleanedUpUnderSanitizer) {
    SimulationRequest req;
    req.architecture.topology = "shared_bus";
    MasterSpec m;
    m.id = "CPU";
    m.kind = "CPU";
    m.max_outstanding = 4;
    req.architecture.masters = {m};
    SlaveSpec sram;
    sram.id = "SRAM";
    sram.kind = "SimpleSRAM";
    sram.base_addr = 0;
    sram.size_bytes = 65536;
    req.architecture.slaves = {sram};
    req.workload.name = "deadlock_cleanup";
    req.workload.tasks = {
        {"t0", "CPU", "SRAM", "READ", 0, 256, 0.0, 4, {"t1"}, "normal"},
        {"t1", "CPU", "SRAM", "READ", 256, 256, 0.0, 4, {"t0"}, "normal"},
    };
    auto res = run_sim_forked(req);
    EXPECT_EQ(res.at("status"), "deadlock");
}

TEST(Utf8ChineseOutputPathTest, WritesTraceJsonAndVcdUnderChinesePath) {
    struct TempDirGuard {
        std::filesystem::path dir;
        ~TempDirGuard() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    };

#ifdef _WIN32
    const unsigned long pid = static_cast<unsigned long>(GetCurrentProcessId());
#else
    const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
    const std::string dir_name = "heterobus_\xE4\xB8\xAD\xE6\x96\x87\xE6\xB5\x8B\xE8\xAF\x95_" + std::to_string(pid);
    TempDirGuard guard{std::filesystem::temp_directory_path() / utf8_to_path(dir_name)};
    std::filesystem::create_directories(guard.dir);

    const std::filesystem::path trace_p = guard.dir / utf8_to_path("\xE8\xBD\xA8\xE8\xBF\xB9_\xE6\xB5\x8B\xE8\xAF\x95.json");
    const std::filesystem::path vcd_p = guard.dir / utf8_to_path("\xE6\xB3\xA2\xE5\xBD\xA2_\xE6\xB5\x8B\xE8\xAF\x95.vcd");

    SimulationRequest req;
    req.architecture.topology = "shared_bus";
    req.architecture.tlm_mode = "TLM_AT";
    req.architecture.bus_width_bits = 128;
    req.architecture.bus_freq_mhz = 1000.0;
    MasterSpec m;
    m.id = "CPU";
    m.kind = "CPU";
    req.architecture.masters = {m};
    SlaveSpec sram;
    sram.id = "SRAM";
    sram.kind = "SimpleSRAM";
    sram.base_addr = 0;
    sram.size_bytes = 65536;
    req.architecture.slaves = {sram};
    req.workload.name = "utf8_cn_path";
    req.workload.tasks = {
        {"t0", "CPU", "SRAM", "READ", 0, 256, 0.0, 4, {}, "normal"},
    };
    req.options.trace_json_path = trace_p.u8string();
    req.options.vcd_path = vcd_p.u8string();

    auto res = run_sim_forked(req);
    ASSERT_EQ(res.at("status"), "ok") << res.dump();
    ASSERT_TRUE(std::filesystem::exists(trace_p));
    ASSERT_TRUE(std::filesystem::exists(vcd_p));

    std::ifstream trace_ifs(trace_p);
    ASSERT_TRUE(trace_ifs.is_open());
    nlohmann::json trace_json = nlohmann::json::parse(trace_ifs);
    ASSERT_TRUE(trace_json.contains("traceEvents"));
    EXPECT_FALSE(trace_json.at("traceEvents").empty());

    std::ifstream vcd_ifs(vcd_p);
    ASSERT_TRUE(vcd_ifs.is_open());
    std::string vcd_text(
        (std::istreambuf_iterator<char>(vcd_ifs)), std::istreambuf_iterator<char>());
    EXPECT_NE(vcd_text.find("$enddefinitions"), std::string::npos);
    EXPECT_NE(vcd_text.find("active_master"), std::string::npos);
}

int sc_main(int argc, char* argv[]) {
    if (argc >= 2 && std::string(argv[1]) == "--sim-worker") {
        std::string line;
        if (!std::getline(std::cin, line) || line.empty()) {
            return 1;
        }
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
        auto req = heterobus::parse_simulation_request(nlohmann::json::parse(line));
        auto res = heterobus::run_systemc_simulation(req);
        std::string out_line = res.dump() + "\n";
        std::cout.flush();
        std::fflush(stdout);
        if (out_fd >= 0) {
            write_all_fd(out_fd, out_line);
#ifdef _WIN32
            _close(out_fd);
#else
            close(out_fd);
#endif
        } else {
            std::cout.rdbuf(orig_cout_buf);
            std::cout << out_line << std::flush;
        }
        return 0;
    }
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
