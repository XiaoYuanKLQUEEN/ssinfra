# Social-Simulation Infra (`ssinfra`) 真实异构算力全链路实测报告

> 生成时间（UTC）：`2026-12-09T11:02:45Z` | 决策模型：**`med-jev-llama3-8b`**（SenseCore 微调 Med-Jev 权重） | 总耗时：`428.19s`

## 一、实测异构算力池配置

| 角色 | 硬件型号 | 推理引擎与精度 | 接入端点 |
| :--- | :--- | :--- | :--- |
| **Reference 基线节点 (`h100_bfloat16`)** | `NVIDIA H100 80GB HBM3` | `sglang` (`bfloat16`) | `http://10.120.6.6:30081/v1` |
| **Heterogeneous 异构节点 (`rtx5090_bfloat16`)** | `NVIDIA GeForce RTX 5090` | `sglang` (`bfloat16`) | `http://10.120.6.11:30082/v1` |

## 二、Exp 1：五维公理化评测（CheckList）与跨节点/跨精度一致性（Real GPU）

| 评测维度 | 核心指标 | 实测结果 |
| :--- | :--- | :--- |
| **1. 方向性 (DIR)** | 病情加重 / 基层补贴 / 诊所断药 / 无保自付配对通过率 | **100.0%** (13/13, 平均预期移位 `+0.0519`) |
| **2. 无关变量鲁棒性 (INV)** | 居民 ID 与无关市政新闻扰动 | **100.0%** (mean JSD=`0.00037`, top-1 flip=`6.7%`) |
| **3. 逻辑传递性 (Transitivity)** | 有序三元组 (Sev 3 > 2 > 1) 违背率 | **0.0%** (0/5) |
| **4. 采样信度与同分布一致性** | 个体重复一致率 / 双独立群体宏观 JSD | **100.0%** / 群体宏观 JSD=`2e-05` |
| **5. 跨异构节点一致性 (`h100_bfloat16` vs `rtx5090_bfloat16`)** | 24 例真模型探针 JSD / Top-1 一致率 / 准入等级 | mean JSD=**`9.5e-05`**, max JSD=`0.000232`, Top-1=**95.8%**, Grade=**A** |

### System 1.5（快慢思考）典型决策轨迹抽样

| 场景 | 触发路由原因 | System-1 分布 (自疗/基层/三甲) | System-1.5 分布 | S2 选择与 JSD 偏移 |
| :--- | :--- | :--- | :--- | :--- |
| Primary Clinic 85% Subsidy Reform | `novel_intervention:primary_subsidy_reform` | 0.24 / 0.38 / 0.38 | 0.16 / 0.59 / 0.25 | `primary_clinic` (JSD=0.0318) |
| Primary Clinic Essential-Drug Stockout | `novel_intervention:clinic_stockout` | 0.22 / 0.32 / 0.46 | 0.15 / 0.19 / 0.66 | `tertiary_hospital` (JSD=0.0314) |
| High-Stakes Uninsured Elderly Episode | `local_adverse_or_peer_warning` | 0.28 / 0.33 / 0.39 | 0.20 / 0.53 / 0.27 | `primary_clinic` (JSD=0.0312) |

## 三、Exp 2：异构算力池（`h100_bfloat16` + `rtx5090_bfloat16`）有界异步窗口 $S$ 与图切分实测

| 配置 | 窗口 $S$ | 切分模式 (Cut Ratio) | 总耗时 (s) | 集群吞吐 (ag/s) | 相对单卡同步加速比 | 相对单卡同步宏观 JSD | S2 升级率 |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `ref_only_sync_s0` | 0 | `community` (0.0093) | 28.67 | **50.2** | 1.00x | `0.00000` | 50.2% |
| `hetero_sync_s0_comm` | 0 | `community` (0.0093) | 23.11 | **62.3** | 1.24x | `0.00070` | 53.3% |
| `hetero_async_s2_comm` | 2 | `community` (0.0093) | 20.22 | **71.2** | 1.42x | `0.00134` | 53.4% |
| `hetero_async_s2_rand` | 2 | `random` (0.8875) | 21.37 | **67.4** | 1.34x | `0.00000` | 52.4% |
| `hetero_async_s4_comm` | 4 | `community` (0.0093) | 21.35 | **67.5** | 1.34x | `0.00027` | 52.8% |

## 四、Exp 3：零拷贝反事实政策分叉（Merkle Chain）与运行期热加入/故障转派

- **零拷贝分叉创建耗时**：仅 **`42.79 ms`**（从 Block `#5` 零拷贝分叉），基线与两条政策反事实分支 Merkle 哈希链校验全部 `verified=True`。
- **运行期动态热加入 + Spot 抢占强杀转派（`exp3_live_churn`）**：主节点 `h100_bfloat16` 启动 → Step 1 动态热加入异构节点 `rtx5090_bfloat16` 分担算力 → Step 3 模拟强杀 `rtx5090_bfloat16` → 租约超时自动转派回主节点，总耗时 `9.31s`，零 Agent 丢失，Merkle 链校验 **`True`**。

## 五、Exp 4：真实异构集群 Scaling Law（$N = 100 \to 1200$）

| 规模 $N$ | 重复种子数 | 平均耗时 (s) | 集群吞吐 (ag/s) | 三甲就诊率均值 ± Std | 基层就诊率均值 ± Std | 账本磁盘占用 (KB) | 每 Agent-Step 存储 (B) |
| ---: | :---: | ---: | ---: | :---: | :---: | ---: | ---: |
| 100 | 3 | 2.21 | **181.9** | 42.33% ± 5.03pp | 36.33% ± 4.62pp | 920.8 | 2357.4 |
| 300 | 3 | 4.35 | **276.6** | 40.33% ± 1.77pp | 37.78% ± 1.26pp | 3448.1 | 2942.4 |
| 600 | 3 | 8.25 | **291.4** | 39.94% ± 1.50pp | 36.89% ± 0.26pp | 8305.1 | 3543.5 |
| 1200 | 1 | 15.58 | **308.1** | 42.50% ± 0.00pp | 35.67% ± 0.00pp | 14419.9 | 3076.2 |
