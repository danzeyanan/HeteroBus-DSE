# HeteroBus-DSE 实验环境与验收说明

本说明梳理 `HeteroBus-DSE` 项目的构建方式、验证范围以及论文/答辩所采用的最终实测结果。

## 1. 软件构建与运行依赖

- **C++ 内核**：基于 `CMake`、`Ninja`、`nlohmann-json v3.11.3` 和 `GoogleTest v1.14.0` 编译 Accellera SystemC 3.0.1（TLM-2.0.6）。
  - `build/` 开启 `PThreads` 与 `ASan/UBSan`，跑内存安全与协议回归；
  - `build_release/` 在 Linux 上启用 `QuickThreads` 协程（`-O3`），在 Windows 上静态链接 `WinFiber`。
  - 常驻隔离执行池在 Linux 下用 `fork()`、在 Windows 下用 `CreateProcessW` 管道隔离开销，单次评估结束即隔离清理全局状态。
- **Python 栈**：`Pydantic v2`、`SimPy`、`Optuna`（MOTPE）、`pymoo`（NSGA-II）、`BoTorch`（独热 `SingleTaskGP + qLogNEHVI`）、`SciPy`、`Matplotlib`、`pytest`、`Hypothesis`、`ruff`、`mypy`。

## 2. 自动化测试清单

| 验证项 | 覆盖范围 | 实测结果 |
| :--- | :--- | :--- |
| C++ 核心测试（Release） | `ctest --test-dir build_release` | **24 / 24 PASSED** |
| C++ 内存与未定义行为检查 | `ctest --test-dir build`（ASan / UBSan） | **24 / 24 PASSED** |
| Python 静态规范检查 | `ruff check python/ tests/ tools/ scripts/` | **0 告警 / 0 错误** |
| Python 类型检查 | `mypy --strict python/heterobus/` | **34 个源文件 0 错误** |
| Python 集成与随机边界测试 | `pytest tests/ -v`（含 Hypothesis 4KB 随机突发与对齐 SimPy 差分对拍） | **37 / 37 PASSED** |
| 三方零误差一致性 | `heterobus doctor`（解析解 vs SystemC AT vs SimPy） | **PASS（`0 ps` 误差，`74,000 ps`）** |
| 静态扫描与数据溯源 | `tools/forbid_fabrication.py`、`python3 [-O] tools/check_claims.py` | **ALL PASSED** |

## 3. 主要实测结果汇总（对应图 1 – 图 8）

### 3.1 仿真速度与精度权衡（Fig 1，`ResNet-18`）

在与同样建模 Delta 周期仲裁、通道分离及存储体/端口竞争的 Python SimPy 参考模型对比下：

- **SystemC AT（QuickThreads Release）**：核内仿真 `81.90 ms`（含进程通信端到端 `115.44 ms`），吞吐 `9.4509 GB/s`，相对对齐 SimPy 实现 **内核 `52.41×` / 端到端 `37.20×` 加速**；
- **SystemC LT**：核内 `21.34 ms`（端到端 `44.36 ms`），缺少握手细节导致吞吐低估为 `6.0323 GB/s`；
- **SimPy 语义对齐模型**：核内 `4292.88 ms`（端到端 `4294.86 ms`），吞吐 `9.4509 GB/s`。

### 3.2 拓扑消融与六态区间归因（Fig 2 & Fig 6）

- **Fig 2（三类拓扑）**：`Edge-Vision` 与 `Edge-LLM` 受限于存储端口与长突发搬运，三类拓扑吞吐分别收敛于 `~9.45 GB/s` 与 `~12.90–12.91 GB/s`。在 `Realtime Mixed-Crit` 下，Crossbar 将 CPU P99 尾延迟从共享总线的 `39.75 ns`（分层总线为 `84.75 ns`）降到 **`20.75 ns`**（降低 `47.8%`），同时 `pair1` 同窗波形显示 `59.75 ns → 20.75 ns`（降低 `65.3%`），`pair2` 显示未决深度从 `M=1` 升到 `M=8` 使吞吐从 `10.36 GB/s` 升至 `13.46 GB/s`（`+29.9%`）。
- **Fig 6（六态互斥归因）**：通过扫描线区间并集确保活动窗口内六个状态占比加和等于 `100%`：`LLM-shared_bus` 下 `Compute=11.24%`、`BusXfer=78.91%`、`OutstandingStall=7.14%`、`ArbWait=2.70%`；`RT-OutStall(M=1)` 下 `OutstandingStall` 占 `41.30%`、`BusXfer=52.77%`、`Compute=4.02%`、`Memory=1.60%`、`RespWait=0.20%`、`ArbWait=0.10%`。

### 3.3 六类仲裁策略权衡（Fig 3）

在半双工物理互斥（`split_rw_channels = false`）与存储体竞争条件下实测：

| 仲裁策略 | Jain 公平性 | CPU P99 尾延迟 (ns) | 特征说明 |
| :--- | :---: | :---: | :--- |
| **TDMA（非工作守恒）** | **`0.9452`** | **`56.25`** | 固定物理时隙隔绝了长突发堵塞，兼具最高公平性与最低尾延迟 |
| **DRR** | `0.7267` | `385.00` | 按字节赤字调度变长突发，在工作守恒组中公平性最高 |
| **WRR** | `0.7258` | `386.25` | 按整数权重分配连续授权机会 |
| **RR** | `0.7240` | `383.75` | 事务级等权轮转 |
| **FP / AXI4_QOS** | `0.6965` | `382.50` | 在默认 `aging_cycles=16` 下二者序列一致，高优抢占拉低整体带宽公平性 |

### 3.4 CIM 容量悬崖与二维相图（Fig 4 & Fig 5）

- **Fig 4（`Edge-LLM Decode`, `reuse_steps=16`）**：片上容量从 `64 KB` 扩至 `2048 KB`，片外分块数从 `36` 降至 `4`，权重重载流量比例依次为 `95.58% → 95.02% → 93.37% → 86.73% → 60.13% → 60.13%`。在 `512→1024 KB` 跨越点单步下降 `26.6` 个百分点，较 `64 KB` 基线累计下降 `35.45` 个百分点，外部总线吞吐从 `13.33 GB/s` 降到 `8.36 GB/s`。
- **Fig 5（位宽 × 计算尺度）**：`1×` 计算尺度下，位宽从 `32 bit` 扩至 `128 bit` 使吞吐近线性增长（`3.6 → 7.2 → 13.4 GB/s`），随后在 `256 bit`（`15.8 GB/s`，Compute-Bound）和 `512 bit`（`16.3 GB/s`，Memory-Bound）受后端存储端口饱和限制不再翻倍；`64×` 和 `160×` 分别封顶于 `5.3 GB/s` 与 `2.1 GB/s`。

### 3.5 自然语言编译与双负载多种子消融（Fig 7 & Fig 8）

- **NL2Template（50 例分层基准，`deepseek-flash` 实时接口，无规则回退）**：`Pass@1 = 39/50 (78.0%)`，`Pass@3 = 42/50 (84.0%)`，平均修复 `0.40` 轮（共 `70` 次调用 / `266,690` tokens）。`basic_compliant` `15/20→15/20`，`multi_constraint` `12/15→13/15`，`adversarial_invalid` `12/15→14/15`。未通过的 `8` 例中有 `7` 例为 `hierarchical_bus` 下的复杂 `BridgeConfig` 约束，另 `1` 例为 `A03_overlapping_slave_addr`。
- **双场景 10 随机种子消融（`seeds=11..101`，`budget=40`，独立空缓存，联合冻结边界，Holm-Bonferroni 校正与 `A12`）**：

| 优化算法 | Edge-LLM HV (均值 ± 标准差) | LLM $p_{\text{holm}}$ / $A_{12}$ | LLM 总耗时 / 仿真耗时 (s) | Edge-Vision HV (均值 ± 标准差) | Vision $p_{\text{holm}}$ / $A_{12}$ | Vision 总耗时 / 仿真耗时 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LLM-Trace-Hybrid** | **`1.1165 ± 0.0097`** | 基准 | `136.76 / 13.99` | `1.1452 ± 0.0572` | 基准 | `89.57 / 8.16` |
| **BoTorch-qNEHVI** | `1.1046 ± 0.0170` | `0.1212` / `0.71` | `13.68 / 26.66` | `1.1543 ± 0.0287` | `1.0000` / `0.49` | `9.18 / 16.29` |
| **BlackBox-LLM** | `1.1003 ± 0.0084` | **`0.0072`** / `0.88` | `107.07 / 13.89` | **`1.1725 ± 0.0382`** | `1.0000` / `0.35` | `107.68 / 9.71` |
| **MOTPE** | `1.0970 ± 0.0313` | `0.1212` / `0.66` | `16.54 / 16.34` | `1.1469 ± 0.0288` | `1.0000` / `0.50` | `9.69 / 9.48` |
| **Rule-Trace-Hybrid** | `1.0828 ± 0.0220` | **`0.0072`** / `0.89` | `12.61 / 12.39` | `1.1548 ± 0.0398` | `1.0000` / `0.49` | `8.01 / 7.77` |
| **Sobol** | `1.0662 ± 0.0092` | **`0.00055`** / `1.00` | `18.37 / 65.30` | `1.1126 ± 0.0236` | `0.9617` / `0.62` | `10.39 / 37.74` |
| **NSGA-II** | `1.0437 ± 0.0281` | **`0.00055`** / `1.00` | `22.90 / 22.86` | `1.0928 ± 0.0481` | `0.3123` / `0.72` | `12.11 / 12.07` |

- **TOPSIS 膝点配置**：
  - **Edge-LLM Decode**（`141` 个非支配解）：`shared_bus / DRR / 128b@1000MHz / max_burst=16 / fifo=4 / CIM=2 / split_rw=True`，吞吐 `13.2527 GB/s`，成本代理 `1.7575`，CPU P99 `74.0 ns`，Jain 公平性 `0.7979`。
  - **Edge-Vision ResNet-18**（`117` 个非支配解）：`shared_bus / AXI4_QOS / 128b@1500MHz / max_burst=16 / fifo=4 / CIM=2 / split_rw=False`，吞吐 `11.2736 GB/s`，成本代理 `2.3776`，CPU P99 `66.711 ns`，Jain 公平性 `0.6839`。
