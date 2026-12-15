# HeteroBus-DSE 实验环境与验收说明

本文件同步收录在代码交付目录，内容与 [`03_仪表盘与验收手册/heterobus_dse_walkthrough.md`](../../03_仪表盘与验收手册/heterobus_dse_walkthrough.md) 一致，简要记录项目构建、测试门禁及主要实测数据。

- **C++ 核心单测（Release & ASan/UBSan）**：`14 / 14 PASSED`
- **Python 集成与随机边界测试**：`17 / 17 PASSED`（Ruff 0 告警，Mypy Strict 36 模块 0 错误）
- **三方零误差对拍**：`74,000 ps`（`0 ps` 误差），SystemC AT 相对对齐 SimPy 实现内核 `52.41×` / 端到端 `37.20×` 加速
- **NL2Template（50 例分层基准，`deepseek-flash`）**：`Pass@1 = 78.0% (39/50)`，`Pass@3 = 84.0% (42/50)`，`Failed = 8`
- **10 种子双负载消融**：Edge-LLM 下 `LLM-Trace-Hybrid` 取得 `1.1165 ± 0.0097`（`p_holm=0.0072` 优于 `BlackBox-LLM` 与 `Rule-Trace-Hybrid`）；Edge-Vision 下各主流方法无显著统计学差异（`p_holm >= 0.3123`）。

完整核验命令：

```bash
make check
python3 tools/forbid_fabrication.py
python3 tools/check_claims.py
```
