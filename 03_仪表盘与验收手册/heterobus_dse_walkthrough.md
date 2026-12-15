# HeteroBus-DSE — 工程实现与实验验收报告（Walkthrough）

> **课题名称**：基于事务级仿真的异构芯片总线架构设计空间探索（Heterogeneous SoC Interconnect DSE based on SystemC TLM-2.0）
>
> **仿真内核**：C++17 Accellera SystemC 3.0.1 + TLM-2.0.6（双构建分离：`build/` 启用 `PThreads` + `ASan/UBSan`；`build_release/` 启用高性能 `QuickThreads` 用户态协程及进程隔离常驻 Worker 池）
>
> **验证状态**：C++ ASan/UBSan（**14/14 PASSED**）、C++ Release（**14/14 PASSED**）、Ruff（**0 告警**）、Mypy Strict（**36 模块 0 错误**）、Pytest + Hypothesis（**17/17 PASSED**）、三方零误差一致性（**`0 ps` 误差**）、防伪造与数据溯源门禁（`forbid_fabrication.py` / `check_claims.py` **ALL PASSED**）。

---

## 1. 工程底座与强契约建模

### 1.1 双轨 SystemC 3.0.1 工具链构建

* **C++ / SystemC 构建**：采用 `CMake` + `Ninja` + `nlohmann-json v3.11.3` + `GoogleTest v1.14.0` 集成构建 **Accellera SystemC 3.0.1 + TLM-2.0.6**：
  * **调试校验构建（`build/`）**：开启 `PThreads` 与 `ASan/UBSan`，覆盖全部协议与并发单元回归测试；
  * **高性能发布构建（`build_release/`）**：在 Linux 上启用 `QuickThreads` 用户态协程（`-O3`），在 Windows 上静态链接 `WinFiber`，消除线程切换与跨平台部署依赖；
  * **进程隔离常驻池**：Linux 使用 `fork()`、Windows 使用 `CreateProcessW` 管道实现单次仿真内核彻底隔离。
* **Python 分析与优化栈**：`Pydantic v2`、`SimPy`（语义对齐离散事件基准）、`Optuna`（MOTPE）、`pymoo`（整数多目标 NSGA-II）、`BoTorch`（独热编码 `SingleTaskGP + qLogNoisyExpectedHypervolumeImprovement`）、`SciPy`、`Matplotlib`、`pytest`、`Hypothesis`、`ruff`、`mypy`。

### 1.2 三元组强契约 Schema v2 与 CIM 部分驻留分块编译器

* **三元组强契约（`python/heterobus/schemas/`）**：定义 `ArchitectureSpec`、`WorkloadSpec`、`SimulationOptions`，强制检查节点标识唯一性、从设备地址区间互不重叠、分层总线 `BridgeConfig` 主/从总线挂载与位宽/时钟约束、以及任务依赖有向无环图（DAG）无环性。
* **真实神经网络 DAG 与容量受限 CIM 分块（`nn_dag_compiler.py`）**：
  * 将 `TinyLlama` 自回归解码全层表（`reuse_steps=16`）与 `ResNet-18` 卷积残差全层表编译为带数据依赖的事务 DAG；
  * 建立 Weight-Stationary 部分驻留物理模型 $W_{\text{total}}(C) = \min(W, C) + S \cdot \max(0, W - C)$：单层权重不大于片上 CIM 容量 $C$ 时仅冷启动加载一次并在片上驻留；超出部分在每个复用步产生片外 DRAM 分块重载、输入激活重读及部分和写回流量。
* **无量纲归一化硬件成本代理（`cost_proxy.py`）**：采用综合拓扑交叉点复杂度、位宽、通道分离系数、工作频率指数 `1.4`、入口队列及 CIM 阵列容量的可微代理函数，并预留 `default_cost_weights.yaml` 校准接口，避免在未绑定工艺节点（PDK）前虚设绝对物理面积或功耗。

---

## 2. SystemC 3.0.1 TLM-2.0 高保真微架构内核

* **四相 AT 与松散 LT 双引擎**：`AT` 模式完整实现 `BEGIN_REQ`/`END_REQ`/`BEGIN_RESP`/`END_RESP` 握手与有界入口 FIFO 反压；`LT` 模式用于高速粗粒度对照。
* **关键微架构机制**：
  * **双总线隔离桥接（`BridgeSC`）**：严格隔离局部低速总线与高速骨干总线，刻画 CDC 同步周期开销及位宽升/降采样打包机制；
  * **分体与共享端口存储控制器（`MemoryTargetSC`）**：建模多 Bank 行命中/冲突（`Row Hit` / `Row Miss`）、共享从设备端口排队竞争及周期刷新开销；
  * **严格非工作守恒 TDMA（`arbiters.cpp`）**：当前时隙主设备空闲时严格空转等待至时隙结束并累计 `wasted_cycles_`，绝不转赠闲置带宽；
  * **半双工物理互斥（`topologies.cpp`）**：`split_rw_channels = false` 时读写请求与响应共享物理通道锁互斥推进，真实再现半双工总线阻塞；
  * **六态互斥挂钟时间归因**：采用扫描线区间并集（Sweep-Line Interval Union）将主设备活跃窗口正交分解为 `Compute`、`ArbWait`、`BusXfer`、`OutstandingStall`、`Memory` 与 `RespWait` 六个互斥状态，保证严格时间守恒且不受高并发度重复统计影响。

### 2.1 自动化测试与校验门禁汇总

| 验证项目 | 覆盖范围 | 最新结果 |
| :--- | :--- | :--- |
| C++ 核心测试（Release） | `ctest --test-dir build_release`（双总线桥、存储竞争、TDMA 空槽、半双工互斥、六态区间守恒等） | **14 / 14 PASSED** |
| C++ 内存安全测试（ASan/UBSan） | `ctest --test-dir build`（全量地址与未定义行为检查） | **14 / 14 PASSED** |
| Python 静态规范检查 | `ruff check python/ tests/ tools/ scripts/` | **0 告警 / 0 错误** |
| Python 严格类型检查 | `mypy --strict python/heterobus/` | **36 个源文件 0 错误** |
| Python 集成与随机性质测试 | `pytest tests/ -v`（含 Hypothesis 随机 4KB 边界、CIM 悬崖、对齐 SimPy 差分比对） | **17 / 17 PASSED** |
| 三方零误差一致性 | `heterobus doctor`（`Analytical` vs `SystemC AT` vs `SimPy`） | **PASS（`0 ps` 误差，`74,000 ps`）** |
| 防伪造与数据溯源检查 | `tools/forbid_fabrication.py` + `tools/check_claims.py` | **ALL PASSED** |

---

## 3. 核心实验定量实测结果（Fig 1 – Fig 8）

### 3.1 仿真引擎速度与精度权衡（Fig 1，`ResNet-18`）

在语义完全对齐（支持 Delta 周期仲裁、分离请求/响应与 Bank/端口竞争）的对比条件下：

* **SystemC AT（QuickThreads Release）**：核内仿真时间 **`81.90 ms`**（端到端含进程通信 **`115.44 ms`**），系统吞吐 **`9.4509 GB/s`**；
* **SystemC LT**：核内 **`21.34 ms`**（端到端 **`44.36 ms`**），吞吐 `6.0323 GB/s`；
* **SimPy 对齐参考模型**：核内 **`4292.88 ms`**（端到端 **`4294.86 ms`**），吞吐 `9.4509 GB/s`；
* **加速比**：SystemC AT 相对对齐 SimPy 实现 **内核 `52.41×` / 端到端 `37.20×`** 提速，同时保证全周期微架构精度无损。

### 3.2 互连拓扑消融（Fig 2）与六态时间归因（Fig 6）

* **Fig 2（三类拓扑跨场景对比）**：
  * `Edge-Vision (ResNet-18)` 与 `Edge-LLM (TinyLlama)` 均以大突发 DRAM 访存为主，三类拓扑总吞吐分别收敛在 `~9.45 GB/s` 与 `~12.90–12.91 GB/s`（Crossbar 在 Edge-LLM 下 P99 为 `74.0 ns` vs 分层桥接 `160.0 ns`）；
  * `Realtime Mixed-Crit`（混合关键性负载）：Crossbar 将实时 CPU P99 尾延迟从 `shared_bus` 的 `39.75 ns`（`hierarchical_bus` 为 `84.75 ns`）降低至 **`20.75 ns`**，降幅 **`47.8%`**（吞吐 `13.4612 GB/s`）。
* **Fig 6（六态互斥区间归因）**：
  * `LLM-shared_bus`：`Compute = 11.24%`、`BusXfer = 78.91%`、`OutstandingStall = 7.14%`、`ArbWait = 2.70%`；
  * `RT-OutStall(M=1)`：`BusXfer = 52.77%`、`OutstandingStall = 41.30%`、`Compute = 4.02%`、`Memory = 1.60%`、`RespWait = 0.20%`、`ArbWait = 0.10%`，精准定位到未决事务深度受限瓶颈。

### 3.3 六类仲裁策略权衡（Fig 3）

在严格半双工互斥（`split_rw_channels = false`）与重度混合关键性争抢场景下：

| 仲裁策略 | Jain 公平性指数 | CPU P99 尾延迟 (ns) | 行为与适用特征 |
| :--- | :---: | :---: | :--- |
| **TDMA（严格非工作守恒）** | **`0.9452`** | **`56.25`** | 固定物理时隙彻底隔绝大突发阻塞，兼具最高带宽公平性与最低实时尾延迟 |
| **DRR（赤字轮询）** | `0.7267` | `385.00` | 按字节赤字调度变长突发，但受半双工非抢占长突发牵制 |
| **WRR（加权轮询）** | `0.7258` | `386.25` | 权重固定分配连续授权机会 |
| **RR（轮询）** | `0.7240` | `383.75` | 事务级等权轮转，公平性略低于字节级 DRR |
| **FP / AXI4_QOS** | `0.6965` | `382.50` | 在途大突发不可抢占条件下表现接近，高优先级持续抢占拉低整体公平性 |

### 3.4 CIM 容量悬崖（Fig 4）与二维瓶颈相变图（Fig 5）

* **Fig 4（`Edge-LLM Decode`, `reuse_steps=16`）**：片上 CIM 容量从 `64 KB` 扩至 `2048 KB` 时，片外分块数从 `36` 降至 `4`，权重重载流量占比依次为 **`95.58% → 95.02% → 93.37% → 86.73% → 60.13% → 60.13%`**。在 `512 KB → 1024 KB` 关键阶跃处单步下降 **`26.6`** 个百分点，较 `64 KB` 起点累计下降 **`35.45`** 个百分点，片外总线吞吐压力同步从 `13.33 GB/s` 释放至 `8.36 GB/s`。
* **Fig 5（位宽 × 计算尺度网格扫描）**：在低计算尺度 `1×` 下，吞吐从 `32 bit` 的 `3.6 GB/s`、64 bit 的 `7.2 GB/s` 升至 `128 bit` 的 `13.4 GB/s`，随后在 `256 bit`（`15.8 GB/s`，Compute-Bound）和 `512 bit`（`16.3 GB/s`，Memory-Bound）受存储端口饱和限制不再线性翻倍；高计算倍率 `64× / 160×` 分别于 `5.3 GB/s` 与 `2.1 GB/s` 提前锁死于算力上限。

### 3.5 自然语言编译与双负载多种子 DSE 消融（Fig 7 & Fig 8）

* **NL2Template 50 例分层基准（实时 `deepseek-flash`，无规则回退）**：
  * 汇总 `Pass@1 = 39/50 (78.0%)`，经最多 2 轮结构化反馈自修复后 **`Pass@3 = 42/50 (84.0%)`**，平均修复 `0.40` 轮，共消耗 `70` 次 API 调用 / `266,690` tokens；
  * 分类明晰：`basic_compliant` `15/20 → 15/20`，`multi_constraint` `12/15 → 13/15`，`adversarial_invalid` `12/15 → 14/15`；未能收敛的 `8` 例中，`7` 例为 `hierarchical_bus` 下 `BridgeConfig` 复杂强约束未满足，`1` 例为 `A03_overlapping_slave_addr`。
* **双场景 10 随机种子消融对比（`seeds = 11..101`，`budget = 40`，独立缓存，联合冻结边界，Holm-Bonferroni `p_holm` 与 Vargha-Delaney `A12`）**：

| 优化算法 | Edge-LLM HV (均值 ± 标准差) | LLM $p_{\text{holm}}$ / $A_{12}$ | LLM 总耗时 / 仿真耗时 (s) | Edge-Vision HV (均值 ± 标准差) | Vision $p_{\text{holm}}$ / $A_{12}$ | Vision 总耗时 / 仿真耗时 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LLM-Trace-Hybrid（本文）** | **`1.1165 ± 0.0097`** | 基准 | `136.76 / 13.99` | `1.1452 ± 0.0572` | 基准 | `89.57 / 8.16` |
| **BoTorch-qNEHVI** | `1.1046 ± 0.0170` | `0.1212` / `0.71` | `13.68 / 26.66` | `1.1543 ± 0.0287` | `1.0000` / `0.49` | `9.18 / 16.29` |
| **BlackBox-LLM** | `1.1003 ± 0.0084` | **`0.0072`** / `0.88` | `107.07 / 13.89` | **`1.1725 ± 0.0382`** | `1.0000` / `0.35` | `107.68 / 9.71` |
| **MOTPE** | `1.0970 ± 0.0313` | `0.1212` / `0.66` | `16.54 / 16.34` | `1.1469 ± 0.0288` | `1.0000` / `0.50` | `9.69 / 9.48` |
| **Rule-Trace-Hybrid** | `1.0828 ± 0.0220` | **`0.0072`** / `0.89` | `12.61 / 12.39` | `1.1548 ± 0.0398` | `1.0000` / `0.49` | `8.01 / 7.77` |
| **Sobol** | `1.0662 ± 0.0092` | **`0.00055`** / `1.00` | `18.37 / 65.30` | `1.1126 ± 0.0236` | `0.9617` / `0.62` | `10.39 / 37.74` |
| **NSGA-II** | `1.0437 ± 0.0281` | **`0.00055`** / `1.00` | `22.90 / 22.86` | `1.0928 ± 0.0481` | `0.3123` / `0.72` | `12.11 / 12.07` |

* **TOPSIS 推荐膝点**：
  * **Edge-LLM Decode**（`141` 个帕累托解）：`shared_bus` / `DRR` / `128-bit @ 1000 MHz` / `max_burst=16` / `fifo=4` / `CIM=2 macros` / `split_rw=True`，吞吐 **`13.2527 GB/s`**，成本代理 **`1.7575`**，CPU P99 **`74.0 ns`**，Jain 公平性 **`0.7979`**。
  * **Edge-Vision ResNet-18**（`117` 个帕累托解）：`shared_bus` / `AXI4_QOS` / `128-bit @ 1500 MHz` / `max_burst=16` / `fifo=4` / `CIM=2 macros` / `split_rw=False`，吞吐 **`11.2736 GB/s`**，成本代理 **`2.3776`**，CPU P99 **`66.711 ns`**，Jain 公平性 **`0.6839`**。
