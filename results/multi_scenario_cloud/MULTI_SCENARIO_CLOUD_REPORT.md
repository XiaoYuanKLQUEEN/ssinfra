# ssinfra v0.5 — 云端 CPU 大脑 + 多场景异构算力众包仿真验收报告

- **运行时间**: `2026-12-09 12:31:25`
- **中央大脑 (CPU Brain)**: `http://127.0.0.1:18080`
- **异构算力池**: `NVIDIA H100 80GB HBM3 (SM90) + NVIDIA GeForce RTX 5090 32GB (SM120)`
- **决策模型**: `med-jev-llama3-8b` (System 1.5 快慢思考)

## 1. 三大社会仿真场景跨架构异构实测总表

| 场景域 | 社区边切率 | 跨卡 JSD (H100 vs 5090) | 准入评级 | 联合吞吐 (ag/s) | S2 慢思考占比 | Merkle 链验真 | 零拷贝分叉耗时 |
|---|---:|---:|:---:|---:|---:|:---:|---:|
| `med_jev_care` | `0.0082` | `9.9e-05` (Top-1 `100%`) | **A** | **7.82** | `9.4%` | `True` (#6 blks) | `32.9 ms` |
| `info_cascade` | `0.0081` | `0.000373` (Top-1 `83%`) | **A** | **44.08** | `100.0%` | `True` (#12 blks) | `29.5 ms` |
| `fin_market_run` | `0.0112` | `8.8e-05` (Top-1 `100%`) | **A** | **47.15** | `79.7%` | `True` (#12 blks) | `30.1 ms` |

## 2. 众包算力节点信誉分与积分账本 (Worker Marketplace Ledger)

| 节点名 | 硬件 | 精度 | 评级 / JSD | 完成微片 | 完成 Agent | S1 / S2 | 信誉分 | 算力积分 |
|---|---|---|:---:|---:|---:|---:|---:|---:|
| `sensecore-h100-bf16` | NVIDIA H100 80GB HBM3 | `bf16` | **A** (`0.0`) | 127 | 3810 | 3810/3171 | **100.0** | **14908.5** |
| `sensecore-rtx5090-bf16` | NVIDIA GeForce RTX 5090 | `bf16` | **A** (`6e-05`) | 69 | 2070 | 2070/1853 | **100.0** | **8555.5** |

## 3. 可视化图表

![Multi-Scenario Heterogeneous Overview](fig1_multi_scenario_hetero.png)

![Multi-Scenario Counterfactual Policy Forks](fig2_multi_scenario_forks.png)