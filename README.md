# HeteroBus-DSE：基于事务级仿真的异构芯片总线架构设计空间探索

[![CI & Dual-Platform Release](https://github.com/danzeyanan/HeteroBus-DSE/actions/workflows/ci-and-release.yml/badge.svg)](https://github.com/danzeyanan/HeteroBus-DSE/actions/workflows/ci-and-release.yml)

**C++17 Accellera SystemC 3.0.1 TLM-2.0 × Python 混合智能异构互连设计空间探索（DSE）平台**（2026–2027 届本科毕业设计交付包，支持 **Linux x86_64** 与 **Windows x86_64** 双平台原生构建与运行）。

## 跨平台发布（GitHub Releases）

* **Linux x86_64 版（`*-linux-x64`）**：基于 Accellera SystemC 3.0.1 **QuickThreads** 用户态纤程与 POSIX `fork()` 隔离执行池，支持全量 DSE 消融实验与论文图表复现，附论文终稿、答辩幻灯片、演示视频与验收控制台。
* **Windows x86_64 版（`*-win64`）**：基于 MSVC 静态链接 Accellera SystemC 3.0.1 **WinFiber** 与 Win32 `CreateProcessW` 管道隔离池，内置独立可执行文件（`heterobus_sc_worker.exe`、`heterobus_sc_cli.exe`、`heterobus_tests.exe`），解压即可运行仿真内核。

## 仓库目录结构

- `01_论文与答辩/`：毕业论文终稿（[`HeteroBus_DSE_Thesis.docx`](01_论文与答辩/HeteroBus_DSE_Thesis.docx)）与答辩幻灯片（[`HeteroBus_DSE_Defense.pptx`](01_论文与答辩/HeteroBus_DSE_Defense.pptx)）
- `02_高清AI配音演示视频/`：系统全流程演示视频（[`HeteroBus_DSE_Demo_AI_Voice.mp4`](02_高清AI配音演示视频/HeteroBus_DSE_Demo_AI_Voice.mp4)）
- `03_仪表盘与验收手册/`：
  - 自包含交互式验收控制台（[`heterobus_dse_audit_dashboard.html`](03_仪表盘与验收手册/heterobus_dse_audit_dashboard.html)）
  - 工程交付与实验验收手册（[`heterobus_dse_walkthrough.md`](03_仪表盘与验收手册/heterobus_dse_walkthrough.md)）
  - 问题核验、10-Seed 统计明细与五要素《引用核对表》（[`退修核验与回复清单.md`](03_仪表盘与验收手册/退修核验与回复清单.md)）
- `04_完整代码与实验数据/heterobus_dse/`：C++17 SystemC 3.0.1 AT/LT 仿真内核、Python 算子图编译器、NL2Template 三层校验编译器、LLM-Trace-Hybrid DSE 引擎、实验 JSON/SQLite 原始数据及 8 组 300 DPI PNG/SVG/PDF 图表。

## 核心技术特性

1. **SystemC TLM-2.0 精确总线内核（`cpp/`）**：支持 4-Phase AT 与 LT 双模式，完整刻画 AXI4 读写非对称时序、4KB 地址页突发拆分、读写非分离物理互斥、真双总线隔离桥接（`BridgeSC`）、多体与共享端口存储争用（`MemoryTargetSC`），以及 `FP`、`RR`、`WRR`、`DRR`、`TDMA`（严格非工作守恒）、`AXI4_QOS+Aging` 六类可插拔仲裁器。
2. **容量受限 CIM 权重驻留模型与六态归因**：支持 `TinyLlama` 解码阶段与 `ResNet-18` 层表编译为 DAG，量化揭示 `512 KB → 1024 KB` 权重重载容量悬崖（单步下降 `26.6` 个百分点，较 `64 KB` 基线累计下降 `35.45` 个百分点），并基于扫描线区间并集严格保障 `Compute`、`ArbWait`、`BusXfer`、`OutstandingStall`、`Memory`、`RespWait` 六态挂钟时间零误差守恒。
3. **三层契约校验编译（NL2Template）与轨迹驱动 DSE**：Schema v2 约束、物理拓扑/DAG 检查与 SystemC AT 冒烟仿真三层闭环在 `50` 例分层基准上（实时 `deepseek-flash`，无规则回退）达到 `Pass@1 = 78.0% (39/50)`、`Pass@3 = 84.0% (42/50)`，严格拒止 `8` 例未收敛用例；在 `10` 随机种子（`budget=40`）消融实验中，`LLM-Trace-Hybrid` 在耦合型负载 `Edge-LLM Decode` 上取得最高超体积均值（`1.1165 ± 0.0097`，`Holm-Bonferroni` 校正 $p_{\text{holm}} = 0.0072$ 显著优于 `BlackBox-LLM` 与 `Rule-Trace-Hybrid`），同时在流式 `Edge-Vision ResNet-18` 负载上给出了该方法与标量/代理模型无显著差异的明确适用边界。

## 本地零依赖核验

无需安装第三方分析库，使用 Python 3.10+ 标准库即可执行防伪造检测与实验数据溯源一致性核验：

```bash
python3 04_完整代码与实验数据/heterobus_dse/tools/forbid_fabrication.py
python3 04_完整代码与实验数据/heterobus_dse/tools/check_claims.py
```

完整源码构建与实验复现说明请见 [`04_完整代码与实验数据/heterobus_dse/README.md`](04_完整代码与实验数据/heterobus_dse/README.md)。
