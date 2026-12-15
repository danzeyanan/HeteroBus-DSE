# HeteroBus-DSE v2

**C++17 Accellera SystemC 3.0.1 TLM-2.0 × Python 异构芯片总线设计空间探索平台（全量诚实化重建版）**

## 核心特性
- **权威仿真内核**：C++17 Accellera SystemC 3.0.1 + TLM-2.0 4-Phase AT (`BEGIN_REQ`/`END_REQ`/`BEGIN_RESP`/`END_RESP`) 与对照用 LT。
- **真实硬件微架构建模**：
  - `hierarchical_bus` 采用真实两级 `InterconnectSC` + 独立 `BridgeSC`（CDC 同步、Store-and-Forward 位宽转换与有限 CDC FIFO，支持 `local_slaves` 隔离）。
  - `MemoryControllerSC` 建模 per-bank 排队队列与共享数据端口占用，真实受限于 `port_width_bits × mem_freq_mhz`。
  - 六态正交时间归因（`compute` / `outstanding_stall` / `arb_wait` / `bus_xfer` / `memory` / `resp_wait`）严格守恒于活动窗口。
  - 显式检测并报告图级/同主设备逆序死锁（`status="deadlock"`）与越界地址错误（`TLM_ADDRESS_ERROR_RESPONSE`）。
- **诚实化成本代理声明（M8）**：
  - 本项目中的 `Normalized Hardware Cost Proxy`（如 `freq^1.4`、拓扑权重系数等）为**未经过综合网表标定的无量纲假设模型**，仅用于多目标相对权衡对比，不得解释为真实硅片面积（$\text{mm}^2$）或功耗（$\text{mW}$）。
- **可复现实验与 Live LLM 溯源**：
  - 每次实验按 `(algorithm, seed)` 独立空缓存运行并记录 `RunManifest`（git SHA、worker SHA-256、真实 `sim_wall_s`）。
  - `LLM-Trace-Hybrid`、`BlackBox-LLM` 与 50 例 `NL2Template` 基准均通过真实 OpenAI-compatible / DeepSeek API 运行并记录原始会话日志与 SHA-256 校验。
  - 提供 `tools/forbid_fabrication.py`（静态防造假闸门）与 `tools/check_claims.py`（全量指标溯源复核）。

## 验收与复现命令
```bash
make check
make reproduce
make claims
```
