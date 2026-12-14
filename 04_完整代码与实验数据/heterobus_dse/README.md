# HeteroBus-DSE v2

**C++17 Accellera SystemC 3.0.1 TLM-2.0 × Python 智能异构芯片总线设计空间探索平台**

## 核心特性
- **唯一权威仿真内核**：C++17 Accellera SystemC 3.0.1 (`ENABLE_PTHREADS=ON`) + TLM-2.0 4-Phase AT (`BEGIN_REQ`/`END_REQ`/`BEGIN_RESP`/`END_RESP`) 与对照用 LT (`b_transport` + `tlm_quantumkeeper`)。
- **硬件协议真实度**：AXI4 读写通道不对称时序、4KB 地址页边界与最大突发长度双重拆分、6 类可插拔仲裁器（`FP`、`RR`、`WRR`、`DRR O(1)`、`TDMA`、`AXI4_QOS+Aging`）、3 类总线拓扑（`SharedBusAT`、`CrossbarAT`、`HierarchicalBusAT` 含跨时钟域与 Upsizer/Downsizer `BusBridgeAT`）、`SimpleSRAM` & `BankedDRAM`（Open/Closed-Page 行命中与行冲突）。
- **真实神经网络编译器与容量受限 CIM 建模**：支持 ResNet-18 与 TinyLlama-1.1B Edge-LLM Decode 算子层表编译，自动触发片外权重重加载 Tiling 突发流量。
- **进程隔离多核执行**：持久化 Fork 隔离 C++ Worker（`heterobus_sc_worker` NDJSON-over-Pipe），彻底规避 `sc_simcontext` 全局单例污染，C++ 侧独立跑 ASan/UBSan。
- **混合智能 DSE 与出版级资产**：集成 `Sobol`、`pymoo NSGA-II`、`Optuna MOTPE`、`BoTorch qNEHVI`、`BlackBox-LLM` 与 `Trace-Guided Hybrid Warm-Start DSE`，支持 5 随机种子统计检验（Hypervolume + Wilcoxon 秩和检验）、TOPSIS 拐点推荐、Perfetto Chrome Trace JSON、SystemC VCD 波形与 8 套 300 DPI 矢量图表。

## 一键运行
```bash
./scripts/bootstrap_toolchain.sh
./scripts/run_acceptance_audit.sh
./scripts/reproduce_thesis_figures.sh
```
