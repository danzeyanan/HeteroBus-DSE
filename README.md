# HeteroBus-DSE：基于事务级仿真的异构芯片总线架构设计空间探索

[![CI & Dual-Platform Release](https://github.com/danzeyanan/HeteroBus-DSE/actions/workflows/ci-and-release.yml/badge.svg)](https://github.com/danzeyanan/HeteroBus-DSE/actions/workflows/ci-and-release.yml)

**C++17 Accellera SystemC 3.0.1 TLM-2.0 × Python 混合智能异构互连设计空间探索（DSE）平台**（2026–2027 届本科毕业设计完整交付包，支持 **Linux x86_64** 与 **Windows x86_64** 双平台原生运行）。

## 跨平台发布（GitHub Releases）

* **Linux x86_64 版（`*-linux-x64`）**：基于 Accellera SystemC 3.0.1 **QuickThreads** 用户态纤程 + POSIX `fork()` 零拷贝隔离执行池，面向高吞吐全量 DSE 消融与学术复现，附完整论文、PPT、演示视频与审校清单。
* **Windows x86_64 版（`*-win64`）**：基于 MSVC 静态链接 Accellera SystemC 3.0.1 **WinFiber** + Win32 `CreateProcessW` 匿名管道隔离池，内置自包含 `.exe`（`heterobus_sc_worker.exe`、`heterobus_sc_cli.exe`、`heterobus_tests.exe`），解压即用无需手动编译 SystemC。

## 仓库目录结构

- `01_论文与答辩/`：毕业论文终稿（[`HeteroBus_DSE_Thesis.docx`](01_论文与答辩/HeteroBus_DSE_Thesis.docx)）与答辩幻灯片（[`HeteroBus_DSE_Defense.pptx`](01_论文与答辩/HeteroBus_DSE_Defense.pptx)）
- `02_高清AI配音演示视频/`：全流程系统演示视频（[`HeteroBus_DSE_Demo_AI_Voice.mp4`](02_高清AI配音演示视频/HeteroBus_DSE_Demo_AI_Voice.mp4)）
- `03_仪表盘与验收手册/`：
  - 自包含交互式审计控制台（[`heterobus_dse_audit_dashboard.html`](03_仪表盘与验收手册/heterobus_dse_audit_dashboard.html)）
  - 工程验收与审计说明（[`heterobus_dse_walkthrough.md`](03_仪表盘与验收手册/heterobus_dse_walkthrough.md)）
  - 审稿退修核验、5-Seed 原始数据与五要素《引用核对表》（[`退修核验与回复清单.md`](03_仪表盘与验收手册/退修核验与回复清单.md)）
- `04_完整代码与实验数据/heterobus_dse/`：C++17 SystemC 3.0.1 AT/LT 仿真内核、Python 算子图编译器、NL2Template 防幻觉三层编译器、LLM-Trace-Hybrid DSE 引擎、实验 JSON/SQLite 原始数据及 8 组 300 DPI PNG/SVG/PDF 图表。

## 核心技术特性

1. **SystemC TLM-2.0 精确总线内核（`cpp/`）**：支持 4-Phase AT 与 LT 双模式，刻画 AXI4 读写非对称时序、4KB 地址页突发拆分、读写非分离物理互斥、跨时钟域/位宽桥接，以及 `FP`、`RR`、`WRR`、`DRR`、`TDMA`、`AXI4_QOS+Aging` 六类可插拔仲裁器。
2. **容量受限 CIM 权重驻留模型与四象限归因**：支持 `TinyLlama` 解码阶段与 `ResNet-18` 层表编译为 DAG，揭示 `512 KB → 1024 KB` 权重重载容量悬崖，并基于扫描线区间并集严格分离计算/传输/争抢/未决停顿四象限挂钟时间。
3. **三层防幻觉编译（NL2Template）与物理轨迹驱动 DSE**：`Schema + 物理/DAG防环护栏 + SystemC AT 冒烟` 自修复闭环将 20 例对抗基准从 `Pass@1 = 55.0%` 提升至 `Pass@3 = 100.0%`；在 `Edge-LLM Decode` 与 `Edge-Vision ResNet-18` 双全层负载上实现低预算高质量帕累托搜索（`LLM-Trace-Hybrid` 相比 `BlackBox-LLM` / `Sobol` / `NSGA-II`，独立 5 种子单侧 Mann–Whitney U 检验 $p = 0.003968$，配对 Wilcoxon 符号秩检验 $p = 0.03125$）。

## 本地零依赖复核脚本

无需安装任何第三方依赖，使用 Python 3.10+ 标准库即可重算统计显著性、成本模型敏感性与论文一致性：

```bash
python3 04_完整代码与实验数据/heterobus_dse/scripts/verify_rebuttal_evidence.py
```

完整仿真环境与工具链复现请见 [`04_完整代码与实验数据/heterobus_dse/README.md`](04_完整代码与实验数据/heterobus_dse/README.md)。
