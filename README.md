# HeteroBus-DSE：基于事务级仿真的异构芯片总线架构设计空间探索

[![CI & Dual-Platform Release](https://github.com/danzeyanan/HeteroBus-DSE/actions/workflows/ci-and-release.yml/badge.svg)](https://github.com/danzeyanan/HeteroBus-DSE/actions/workflows/ci-and-release.yml)

C++17（Accellera SystemC 3.0.1 TLM-2.0）与 Python 混合构建的异构片上总线仿真及设计空间探索平台，支持 Linux x86_64 与 Windows x86_64 原生运行。

## 跨平台发布包

- **Linux x86_64（`*-linux-x64`）**：基于 SystemC 3.0.1 QuickThreads 协程与 POSIX `fork()` 进程隔离执行池，适合跑全量多目标消融和论文图表复现，包内附带论文、答辩 PPT、演示视频和交互式实验看板。
- **Windows x86_64（`*-win64`）**：基于 MSVC 静态链接 SystemC 3.0.1 WinFiber 与 Win32 `CreateProcessW` 管道隔离，包含免编译 `.exe` 可执行程序（`heterobus_sc_worker.exe`、`heterobus_sc_cli.exe`、`heterobus_tests.exe`），解压即可调用仿真内核。

## 目录结构

- `01_论文与答辩/`：毕业论文终稿（[`HeteroBus_DSE_Thesis.docx`](01_论文与答辩/HeteroBus_DSE_Thesis.docx)）与答辩幻灯片（[`HeteroBus_DSE_Defense.pptx`](01_论文与答辩/HeteroBus_DSE_Defense.pptx)）
- `02_高清AI配音演示视频/`：系统实机与图表讲解视频（[`HeteroBus_DSE_Demo_AI_Voice.mp4`](02_高清AI配音演示视频/HeteroBus_DSE_Demo_AI_Voice.mp4)）
- `03_仪表盘与验收手册/`：离线交互式结果看板（[`heterobus_dse_audit_dashboard.html`](03_仪表盘与验收手册/heterobus_dse_audit_dashboard.html)）与实验复现说明（[`heterobus_dse_walkthrough.md`](03_仪表盘与验收手册/heterobus_dse_walkthrough.md)）
- `04_完整代码与实验数据/heterobus_dse/`：SystemC C++ 仿真内核、Python 算子图编译与 DSE 优化源码、实验配置、原始日志和图件

## 主要模块与实验口径

1. **SystemC TLM-2.0 仿真内核（`cpp/`）**
   支持四相近似定时（AT）和松散定时（LT）两种模式，实现了 AXI4 读写通道不对称时延、4KB 地址边界突发拆分、非分离通道半双工互斥、双总线局部/骨干桥接（`BridgeSC`）、多体与共享端口存储争抢（`MemoryTargetSC`），以及 `FP`、`RR`、`WRR`、`DRR`、`TDMA`（非工作守恒）和 `AXI4_QOS+Aging` 六种可插拔仲裁器。
2. **CIM 容量受限重载模型与六态时间归因**
   将 TinyLlama 解码与 ResNet-18 层表编译成带数据依赖的事务 DAG。在 Edge-LLM Decode 场景下，片上 CIM 容量跨过 `512 KB → 1024 KB` 时，片外权重重载占比单步下降 `26.6` 个百分点（较 `64 KB` 起点累计下降 `35.45` 个百分点）。仿真端使用扫描线区间并集统计活跃窗口内 `Compute`、`ArbWait`、`BusXfer`、`OutstandingStall`、`Memory` 与 `RespWait` 六个互斥状态的时间比例，使多并发事务不出现重复累计。
3. **三层模板校验与混合优化**
   `NL2Template`（Schema v2 + 拓扑/DAG 检查 + SystemC AT 冒烟）在 `50` 条分层测试用例上（实时接入 `deepseek-flash`，无规则回退）一次通过率为 `78.0% (39/50)`，经自修复后 `Pass@3` 达到 `84.0% (42/50)`，其余 `8` 条（`7` 条 `hierarchical_bus` 的 `BridgeConfig` 约束样本与 `1` 条 `A03` 地址重叠样本）未通过校验而被拒止。在 `10` 随机种子（`budget=40`）对比中，`LLM-Trace-Hybrid` 在 Edge-LLM Decode 上取得最高 3D 超体积均值（`1.1165 ± 0.0097`，$p_{\text{holm}} = 0.0072$ 优于 `BlackBox-LLM` 与 `Rule-Trace-Hybrid`）；在流式分布较均衡的 Edge-Vision ResNet-18 上，几种主要方法之间统计差异不显著（$p_{\text{holm}} \ge 0.3123$）。
   > 说明：论文实验数据与 `configs/llm_replay_cache.json` 中留档的 `510` 条历史记录采自 `v1.1.0` 单轮基线；当前代码已在此基础上将在线 LLM 推理升级为多轮前缀缓存、批量热启动（`batch_size=4`）及显式 `BridgeConfig` 约束提示。

## 快速检查

用 Python 3.10+ 标准库即可直接跑数据一致性与源码静态检查：

```bash
python3 04_完整代码与实验数据/heterobus_dse/tools/forbid_fabrication.py
python3 04_完整代码与实验数据/heterobus_dse/tools/check_claims.py
```

详细编译与参数复现步骤见 [`04_完整代码与实验数据/heterobus_dse/README.md`](04_完整代码与实验数据/heterobus_dse/README.md)。

### Windows 原生开箱使用（PowerShell）

```powershell
cd 04_完整代码与实验数据\heterobus_dse
.\scripts\setup_windows.ps1            # 复用已有 bin\*.exe，或自动经 MSVC 短路径 C:\hb_build 编译，并建 .venv 装 CPU 依赖
.\scripts\run_acceptance_audit.ps1     # 一键运行 GTest / Ruff / Mypy / Pytest / 双门禁 / doctor
```

说明：Win32 后端默认启用 Job Object（`KILL_ON_JOB_CLOSE`）、`CREATE_NO_WINDOW` 防弹窗与 UTF-8 编码/中文路径读写支持。
