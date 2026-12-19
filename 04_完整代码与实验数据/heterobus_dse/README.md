# HeteroBus-DSE

C++17 Accellera SystemC 3.0.1 TLM-2.0 × Python 异构片上总线仿真与设计空间探索框架。

## 核心模块

- **TLM-2.0 仿真内核（`cpp/`）**：实现 4-Phase AT（`BEGIN_REQ` / `END_REQ` / `BEGIN_RESP` / `END_RESP`）与对照用 LT 模式。
  - `hierarchical_bus` 使用独立两级 `InterconnectSC` 与 `BridgeSC`（CDC 两周期同步、Store-and-Forward 位宽转换及有界 CDC FIFO，支持 `local_slaves` 局部从设备隔离）。
  - `MemoryTargetSC` / `BankedDRAM` 建模多体行缓冲命中/冲突与共享端口竞争。
  - 六态互斥时间区间统计（`Compute`、`ArbWait`、`BusXfer`、`OutstandingStall`、`Memory`、`RespWait`）在活动窗口内严格守恒。
  - 支持逆序死锁检出（`status="deadlock"`）和越界地址错误响应（`TLM_ADDRESS_ERROR_RESPONSE`）。
- **无量纲成本代理（`configs/calibration/default_cost_weights.yaml`）**：用于早期架构方案的相对代价排序（包含 `freq^1.4`、拓扑连接复杂度与容量项）。由于尚未绑定具体工艺库与综合网表，不代表实际硅片面积（$\text{mm}^2$）或功耗（$\text{mW}$）。
- **实验审计与可复现机制**：
  - 按 `(algorithm, seed)` 独立空缓存运行并落盘 `RunManifest`（记录 worker SHA-256 与实际墙钟耗时 `sim_wall_s`）。
  - 双负载 DSE 与 50 例 `NL2Template` 基准保留 `results/llm_sessions/*.jsonl` 与 `configs/llm_replay_cache.json`（历史 `510` 条记录采自 `v1.1.0` 单轮基线；当前在线推理已升级为多轮前缀缓存、批量热启动 `batch_size=4` 及 `BridgeConfig` 提示）。
  - 通过 `tools/forbid_fabrication.py` 与 `tools/check_claims.py` 校验实验产物与日志一致性。

## 构建与校验命令

```bash
# CMake 编译 + C++ / Pytest 全套测试
make check

# 重新生成论文图表（fig1 - fig8）
make reproduce

# 数据溯源与静态门禁检查（含优化模式 -O）
python3 tools/forbid_fabrication.py
python3 tools/check_claims.py
python3 -O tools/check_claims.py
```

## Windows 原生环境与一键验收（PowerShell）

```powershell
# 自动创建 .venv 安装 CPU 依赖；若已有 bin\*.exe 则直接复用，否则经 MSVC + 短路径 C:\hb_build 编译
.\scripts\setup_windows.ps1

# 如需强制从源码重编 C++ 内核
.\scripts\setup_windows.ps1 -ForceBuild -BuildDir C:\hb_build

# 一键运行 GTest / Ruff / Mypy / Pytest / 防造假与溯源门禁 / doctor
.\scripts\run_acceptance_audit.ps1
```
