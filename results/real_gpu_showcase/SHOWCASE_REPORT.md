# Social-Simulation Infra (`ssinfra`) 真实异构算力全链路实测报告

> 生成时间（UTC）：`2026-12-09T10:41:27Z` | 决策模型：**`med-jev-llama3-8b`**（SenseCore 微调 Med-Jev 权重） | 总耗时：`362.38s`

## 一、实测异构算力池配置

| 角色 | 硬件型号 | 推理引擎与精度 | 接入端点 |
| :--- | :--- | :--- | :--- |
| **Reference 基线节点 (`rtx5090_bfloat16`)** | `NVIDIA GeForce RTX 5090` | `sglang` (`bfloat16`) | `http://10.120.0.29:30082/v1` |
| **Heterogeneous 异构节点 (`rtx5090_fp16_float16`)** | `NVIDIA GeForce RTX 5090` | `sglang` (`float16`) | `http://10.120.1.150:30083/v1` |

## 二、Exp 1：五维公理化评测（CheckList）与跨节点/跨精度一致性（Real GPU）

| 评测维度 | 核心指标 | 实测结果 |
| :--- | :--- | :--- |
| **1. 方向性 (DIR)** | 病情加重 / 基层补贴 / 诊所断药 / 无保自付配对通过率 | **100.0%** (13/13, 平均预期移位 `+0.0493`) |
| **2. 无关变量鲁棒性 (INV)** | 居民 ID 与无关市政新闻扰动 | **100.0%** (mean JSD=`0.00022`, top-1 flip=`0.0%`) |
| **3. 逻辑传递性 (Transitivity)** | 有序三元组 (Sev 3 > 2 > 1) 违背率 | **0.0%** (0/5) |
| **4. 采样信度与同分布一致性** | 个体重复一致率 / 双独立群体宏观 JSD | **100.0%** / 群体宏观 JSD=`3e-05` |
| **5. 跨异构节点一致性 (`rtx5090_bfloat16` vs `rtx5090_fp16_float16`)** | 24 例真模型探针 JSD / Top-1 一致率 / 准入等级 | mean JSD=**`6.8e-05`**, max JSD=`0.000347`, Top-1=**95.8%**, Grade=**A** |

### System 1.5（快慢思考）典型决策轨迹抽样

| 场景 | 触发路由原因 | System-1 分布 (自疗/基层/三甲) | System-1.5 分布 | S2 选择与 JSD 偏移 |
| :--- | :--- | :--- | :--- | :--- |
| Primary Clinic 85% Subsidy Reform | `novel_intervention:primary_subsidy_reform` | 0.24 / 0.38 / 0.38 | 0.15 / 0.60 / 0.24 | `primary_clinic` (JSD=0.0319) |
| Primary Clinic Essential-Drug Stockout | `novel_intervention:clinic_stockout` | 0.22 / 0.32 / 0.46 | 0.14 / 0.20 / 0.67 | `tertiary_hospital` (JSD=0.0313) |
| High-Stakes Uninsured Elderly Episode | `local_adverse_or_peer_warning` | 0.28 / 0.33 / 0.39 | 0.18 / 0.21 / 0.60 | `tertiary_hospital` (JSD=0.0319) |

## 三、Exp 2：异构算力池（`rtx5090_bfloat16` + `rtx5090_fp16_float16`）有界异步窗口 $S$ 与图切分实测

| 配置 | 窗口 $S$ | 切分模式 (Cut Ratio) | 总耗时 (s) | 集群吞吐 (ag/s) | 相对单卡同步加速比 | 相对单卡同步宏观 JSD | S2 升级率 |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `ref_only_sync_s0` | 0 | `community` (0.0093) | 52.94 | **27.2** | 1.00x | `0.00000` | 50.2% |
| `hetero_sync_s0_comm` | 0 | `community` (0.0093) | 28.79 | **50.0** | 1.84x | `0.00047` | 50.8% |
| `hetero_async_s2_comm` | 2 | `community` (0.0093) | 27.71 | **52.0** | 1.91x | `0.00145` | 51.0% |
| `hetero_async_s2_rand` | 2 | `random` (0.8875) | 28.99 | **49.7** | 1.83x | `0.00007` | 50.8% |
| `hetero_async_s4_comm` | 4 | `community` (0.0093) | 27.93 | **51.6** | 1.90x | `0.00044` | 50.6% |

## 四、Exp 3：零拷贝反事实政策分叉（Merkle Chain）与运行期热加入/故障转派

- **零拷贝分叉创建耗时**：仅 **`49.82 ms`**（从 Block `#6` 零拷贝分叉），基线与两条政策反事实分支 Merkle 哈希链校验全部 `verified=True`。
- **运行期动态热加入 + Spot 抢占强杀转派（`exp3_live_churn`）**：主节点 `rtx5090_bfloat16` 启动 → Step 1 动态热加入异构节点 `rtx5090_fp16_float16` 分担算力 → Step 3 模拟强杀 `rtx5090_fp16_float16` → 租约超时自动转派回主节点，总耗时 `15.98s`，零 Agent 丢失，Merkle 链校验 **`True`**。

## 五、Exp 4：真实异构集群 Scaling Law（$N = 100 \to 1200$）

| 规模 $N$ | 重复种子数 | 平均耗时 (s) | 集群吞吐 (ag/s) | 三甲就诊率均值 ± Std | 基层就诊率均值 ± Std | 账本磁盘占用 (KB) | 每 Agent-Step 存储 (B) |
| ---: | :---: | ---: | ---: | :---: | :---: | ---: | ---: |
| 100 | 3 | 2.60 | **154.5** | 42.00% ± 5.57pp | 36.33% ± 4.73pp | 1031.1 | 2639.7 |
| 300 | 3 | 6.13 | **196.0** | 40.22% ± 2.27pp | 38.00% ± 1.76pp | 3887.6 | 3317.5 |
| 600 | 3 | 11.73 | **204.7** | 40.00% ± 1.74pp | 36.50% ± 0.72pp | 9452.2 | 4032.9 |
| 1200 | 1 | 22.70 | **211.5** | 42.67% ± 0.00pp | 35.42% ± 0.00pp | 14273.2 | 3044.9 |
