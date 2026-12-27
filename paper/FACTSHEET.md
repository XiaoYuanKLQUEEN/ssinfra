# ssinfra SYS 论文事实冻结表（FACTSHEET — 权威数值与术语红线）

> 依据 `paper-writing-cn` 铁律 1（数字先冻结）编制。正文与 PPT 中出现的全部经验性数值均必须严格回溯至下方原始 JSON 文件，禁止推测或篡改归属。

---

## 一、统一科学术语与基线命名映射（禁止在论文正文使用工程时间流水账 `v0/v2/v3`）

| 内部脚本键名 | 论文正式科学命名 | 机制定义 |
| :--- | :--- | :--- |
| `v0_random_baseline` | `Random-Push` | 无拓扑感知随机切分 + 朴素大 V 点对点推模式 + 中心化无界记忆 |
| `v2_static_community` | `SingleGraph-LP` | 单层静态社区微分区（无多图折叠、无大 V 剥离镜像、中心记忆） |
| `v3_step1_multiplex_fold` | `+MultiplexFold` | 在 `SingleGraph-LP` 上开启多图加权折叠切分与 `zlib` 批量压缩信封 |
| `v3_step2_plus_hub_mirror` | `+HubMirror` | 在 `+MultiplexFold` 上开启超级大 V 剥离、推拉本地镜像与扇入本地归并 |
| `v3_full_plus_3tier_mem` | **`ssinfra`（完整系统）** | 完整开启多图折叠切分 + 大 V 推拉镜像 + 分片本地化三级记忆与事件去重 |

---

## 二、权威实测数据冻结账本

### 1. 受控渐进消融（来源：`results/v3_infra_benchmark/v3_ablation_and_scale_results.json` -> `exp1_ablation`）
- **测试条件**：`N = 3,200`，`T = 60` 步，`M = 4` Workers，3 层多图（`private_circle` + `workplace_network` + `public_superhub_media`）+ 2 跨图桥接，`36,611` 条静态边，8 个超级大 V（各覆盖 `25%` 人口），`mean_d = 22.88`，`max_d = 825`，`phi_hub = 4.051`，实测批量信封压缩比 `0.1948×`（`49,627 B → 9,668 B`），广域网带宽模型 `100 Mbps`。
- **各变体精确数值**：
  - `Random-Push`：`t_wall = 95.14 s`，`WAN = 742.25 MB`，`LA = 0.37×`，`cut_ratio = 0.7468`，`eta_eff = 18.16%`，`S-TEPS = 18,078.1`，`EIS_edge = 3,283.5`，`avg_prompt_mem_tok = 597.0`，`bytes/ag = 7,608.0`
  - `SingleGraph-LP`：`t_wall = 89.01 s`，`WAN = 667.59 MB`，`LA = 0.41×`，`cut_ratio = 0.4939`，`eta_eff = 19.42%`，`S-TEPS = 19,327.7`，`EIS_edge = 3,752.5`，`t_sync = 11.81 s`，`t_comm = 56.04 s` (`62.96%`)
  - `+MultiplexFold`：`t_wall = 77.31 s`，`WAN = 542.55 MB`，`LA = 0.50×`，`cut_ratio = 0.3439`，`eta_eff = 22.35%`，`S-TEPS = 22,251.5`，`EIS_edge = 4,973.9` (`1.33×` vs `SingleGraph-LP`)
  - `+HubMirror`：`t_wall = 60.81 s`，`WAN = 478.54 MB`，`LA = 0.57×`，`cut_ratio = 0.3197`，`eta_eff = 28.42%`，`S-TEPS = 28,290.1`，`EIS_edge = 8,039.8` (`2.14×`), `t_sync = 0.72 s`（降 `16.4×`）
  - **`ssinfra`（完整系统）**：`t_wall = 16.56 s`（加速 `5.37×`），`WAN = 18.08 MB`（压缩 `36.9×`），`LA = 15.15×`，`cut_ratio = 0.3197`，`eta_eff = 81.69%`，`S-TEPS = 103,873.0`，`EIS_edge = 84,856.0`（原始 `84855.95`，相对 `SingleGraph-LP` 提升 **`22.61×`**，相对 `Random-Push` 提升 **`25.84×`**），`avg_prompt_mem_tok = 158.5`，`bytes/ag = 191.21`，`t_think = 13.53 s`（因 $O(1)$ 记忆压缩降低 `21.7%`）

### 2. 超级大 V 幂律风暴（来源：`v3_ablation_and_scale_results.json` -> `exp2_superhub_storm`）
- **测试条件**：`N = 5,000`，`M = 4`，`10` 步，`8` 大 V，粉丝覆盖率 $r \in \{0.00, 0.05, 0.15, 0.30, 0.50\}$。
- `r = 0.00` ($\phi_{\text{hub}}=1.02, d_{\max}=29$)：`EIS` 增益 `4.24×`，`eta_eff`: `0.292 → 0.602`
- `r = 0.05` ($\phi_{\text{hub}}=1.27, d_{\max}=272$)：大 V 流量 `3.81 MB → 0.0578 MB` (`65.9×`↓)，大 V 上下文 `691 → 400` Token，`EIS` 增益 `4.85×`
- `r = 0.15` ($\phi_{\text{hub}}=2.95, d_{\max}=773$)：大 V 流量 `11.24 MB → 0.0580 MB` (`193.8×`↓)，大 V 上下文 `1,648 → 400` Token，`EIS` 增益 `6.24×`
- `r = 0.30` ($\phi_{\text{hub}}=7.28, d_{\max}=1,522$)：大 V 流量 `22.70 MB → 0.0582 MB` (`389.9×`↓)，大 V 上下文 `3,088 → 400` Token，`EIS` 增益 `8.50×`
- `r = 0.50` ($\phi_{\text{hub}}=14.58, d_{\max}=2,526$)：大 V 流量 `37.87 MB → 0.0582 MB` (**`651.2×`↓**)，大 V 上下文 `5,005 → 400` Token，`eta_eff`: `0.170 → 0.593`，`EIS` 增益 **`12.20×`**

### 3. 500 步长周期记忆扩展性（来源：`v3_ablation_and_scale_results.json` -> `exp3_long_horizon_memory`）
- **测试条件**：`N = 1,600`，`T = 500` 步，`M = 4` Workers。
- 第 1 步：I/O `2.55 ms → 2.62 ms`，存储 `0.22 MB → 0.127 MB`，Prompt 记忆 Token `66.0 → 74.8`
- 第 100 步：I/O `55.51 ms → 9.41 ms`，存储 `21.96 MB → 0.206 MB`，Prompt 记忆 Token `1,848.0 → 166.0`，累计跨网 `606.1 MB → 0.027 MB`
- 第 200 步：`v2` Prompt 记忆 Token 达 `2,048.0` 截断上限，`v3` 恒定 `166.0`
- 第 500 步：I/O `266.74 ms → 7.19 ms` (**`37.1×` 提速**)，存储 `110.46 MB → 0.249 MB` (**`443.6×` 压缩**)，Prompt 记忆 Token `2,048.0 → 166.0` ($O(1)$ 恒定)，累计记忆跨网 `5,688.4 MB → 0.1385 MB` (**`41,071×` 压缩**，原始 `41071.4×`)

### 4. 众包公网带宽敏感度（来源：`v3_sys_supplemental_results.json` -> `exp_s2_wan_sensitivity`）
- **测试条件**：基于实验一 `N=3,200, T=60` 实测物理字节数，扫描 `20 Mbps → 10 Gbps`：
  - `20 Mbps` (家用公网)：`313.02 s → 22.59 s` (`13.9×`)，`eta_eff: 5.5% → 59.9%`，**`EIS` 增益 `150.36×`**
  - `50 Mbps` (普通宽带)：`145.01 s → 18.04 s` (`8.0×`)，`eta_eff: 11.9% → 75.0%`，**`EIS` 增益 `50.60×`**
  - `100 Mbps` (云公网)：`89.01 s → 16.52 s` (`5.4×`)，`eta_eff: 19.4% → 81.9%`，**`EIS` 增益 `22.73×`**
  - `500 Mbps` (骨干网)：`44.21 s → 15.31 s` (`2.9×`)，`eta_eff: 39.1% → 88.4%`，**`EIS` 增益 `6.53×`**
  - `1,000 Mbps` (千兆内网)：`38.61 s → 15.16 s` (`2.5×`)，`eta_eff: 44.8% → 89.3%`，**`EIS` 增益 `5.08×`**
  - `10,000 Mbps` (万兆内网)：`33.57 s → 15.02 s` (`2.2×`)，`eta_eff: 51.5% → 90.1%`，**`EIS` 增益 `3.91×`**

### 5. 1 万 → 1 亿（100M）真实交互 Agent 向量化规模测试（来源：`v3_ablation_and_scale_results.json` `exp4_scale_10m` & `v3_sys_supplemental_results.json` `exp_s1_100m_scale`）
- `N = 10,000`：`AEPS = 1,787,646`，`S-TEPS = 20,075,981`，`Mem = 17.0 B/ag`，`EIS = 195,988` (`1,599.8×` vs `SingleGraph-LP`)
- `N = 100,000`：`AEPS = 2,954,950`，`S-TEPS = 33,124,759`，`Mem = 17.0 B/ag`，`EIS = 256,519` (`5,003.3×`)
- `N = 1,000,000`：`AEPS = 3,114,864`，`S-TEPS = 34,884,753`，`Mem = 17.0 B/ag`，`EIS = 679,193` (`4,056.8×`)
- `N = 10,000,000`：`AEPS = 3,110,536`，`S-TEPS = 34,835,492`，`Mem = 17.0 B/ag`，`LA = 92.09×`，`EIS = 934,397` (`4,811.8×`)
- `N = 50,000,000`（分块原地优化）：`Mem = 13.0 B/ag (0.61 GB)`，`AEPS = 3,153,228`，`S-TEPS = 35,316,882`，`EIS = 551,284` (`6,203.3×`)，`Ω = 2.027 × 10^{11}`
- **`N = 100,000,000`（1 亿真实交互 Agent）**：`Mem = 13.0 B/ag (1.21 GB)`，`alloc = 1.81 s`，`AEPS = 3,154,949`，`S-TEPS = 35,335,007`，`EIS = 536,029` (**`6,206.9×`**)，`Ω = 4.251 × 10^{11}`

### 6. 商汤 `2× RTX 5090` 真实云端 GPU 双系统实测（来源：`results/v3_infra_benchmark/v3_cloud_gpu_results.json`）
- **硬件与模型**：商汤 `computing-cluster-5090-01g` 实开 `2× RTX 5090 32GB`（`YN-9b-Generalist-Final` 快思考 LoRA + 原生未微调 `Qwen3.5-9B` 慢思考），共实跑 `7,712` 次云端 GPU 双系统决策。
- `SingleGraph-LP` 云端基线（`N=320, T=8`）：`wall = 141.80 s`（步耗随记忆增长从 `15.30s` 涨至 `18.22s`），`WAN = 3.204 MB` (`LA = 1.03×`)，`Mem = 744.0 B/ag`，`eta_eff = 99.34%`，`EIS = 148.9`，`Ω = 6.446 × 10^{17}`
- `ssinfra` 云端完整版（`N=320, T=8`）：`wall = 130.60 s`（第 6–8 步恒定 `14.61s / 14.60s / 14.61s`），`WAN = 0.123 MB` (**降 `25.97×`**，`LA = 26.85×`)，`Mem = 133.1 B/ag` (**降 `5.59×`**)，`eta_eff = 99.58%`，`EIS = 162.0` (`1.09×`)，`Ω = 6.711 × 10^{17}`
- **`ssinfra` 3-Tier 混合社会（`N=100,324, T=8`：4 慢思考大 V + 320 双系统 9B + 100K 向量化大众）**：`wall = 125.93 s`（100K CPU 步耗仅 `3.3–5.5 ms` 完全被 GPU 隐藏），`phi_hub = 177.82`，`max_d = 25,300`，`WAN = 3.836 MB` (`LA = 87.91×`)，`Mem = 26.55 B/ag`，`eta_eff = 99.36%`，`EIS = 69,754.8` (**`468.6×`**)，`Ω = 1.565 × 10^{18}`
- **历史既有 4× RTX 5090 单图对照**（来源：`v2_existing_gpu_metrics.json`）：`N=600, T=12`，`Ω = 6.372 × 10^{17}`，`EIS = 101.8–152.7`，跨 4 卡同架构一致性 `JSD = 0.0`；先前 `H100 (SM90) vs RTX 5090 (SM120)` 跨芯片实测 `JSD = 0.000001–0.000005`（Grade A）。

### 7. 实时多任务并发、准入拦截与 33% 强杀容错（来源：`v3_sys_supplemental_results.json` -> `exp_s3_multitenant_crash`）
- **条件**：真实 `CoordinatorHTTPServer` + `6` 异构节点（H100 / 5090 / Ascend-910C / Volunteer-4060）+ `1` 劣质漂移节点 + **3 个并发仿真任务同时提交**（各 `N=300, T=8`），运行中强杀 `2/6`（`33.3%`）节点并测试 `TTL = 4 s` 自动租约回迁与节点重入。
- **结果**：劣质节点 `rejected = True`（100% 拦截）；3 个并发任务全部 `COMPLETED`，全链 Merkle 校验 `100%` 通过，累计 `7,200` 次决策（`931.44 ag/s`），总耗时 `7.73 s`，零拷贝反事实政策分叉耗时 **`73.17 ms`**。

### 8. 真实 OS TCP 套接字 + 令牌桶广域网限速消融（Loop 2 含等算力纯网络隔离与 RTT 0/20/80ms 扫描；来源：`v4_osdi_real_tcp_adaptive_results.json` -> `exp_a_real_tcp_wan`）
- **测试条件**：真实 OS 内核 `socket.SOCK_STREAM` 持久化连接 + `TokenBucketPacer`（`50 Mbps` 带宽、`RTT ∈ {0, 20, 80} ms`），`N = 1,600`，`T = 8` 步，`M = 4` Workers，参考计算基线 `R = 1.20 s`，单位严格区分二进制 `MiB`（`bytes / 1024^2`）。
- **5 项数学恒等式验真**（`metric_identities`）：全部 `True`。
- **50 Mbps / 20 ms RTT 消融精确值**：
  - `Random-Push`：`t_wall = 17.76 s`，TCP `16.22 MiB`（`1,392` 帧，`LA = 1.1×`），`S-TEPS = 7,069.7`，`EIS* = 477.8`
  - `SingleGraph-LP`：`t_wall = 17.75 s`，TCP `12.70 MiB`（`1,400` 帧，`LA = 1.4×`），`S-TEPS = 7,071.9`，`EIS* = 478.1`
  - `+MultiplexFold`：`t_wall = 7.13 s`，TCP `7.44 MiB`（`400` 帧，`LA = 2.4×`），`S-TEPS = 17,617.7`，`EIS* = 2,967.4`
  - `+HubMirror`：`t_wall = 7.67 s`，TCP `5.05 MiB`（`448` 帧，`LA = 3.5×`），`S-TEPS = 16,365.5`，`EIS* = 2,560.8`
  - **`ssinfra-Full-EqCompute`（等认知计算量对照，与基线同 FLOPs）**：`t_wall = 5.61 s`（加速 **`3.16×`**），TCP **`0.17 MiB`**（`408` 帧，按未舍入字节精确压降 **`74.89×`**，`LA = 104.2×`），`S-TEPS = 22,366.9`，**`EIS* = 4,783.5`**（等算力 `EIS*` 增益 **`10.01×`**）
  - **`ssinfra-Full`（联合 Prefill 压缩）**：`t_wall = 5.39 s`（联合加速 **`3.29×`**），TCP **`0.17 MiB`**（`408` 帧，压降 **`74.89×`**），`S-TEPS = 23,290.7`，**`EIS* = 4,987.4`**（联合 `EIS*` 增益 **`10.43×`**）
- **RTT 档位对照（50 Mbps, `0/80 ms` 采用 `T=6, R=0.90 s`；`20 ms` 采用 `T=8, R=1.20 s`）**：
  - `RTT = 0 ms`：`2.810 s → EqComp 1.019 s`（纯网络 `EIS* 7.61×`）`→ Full 0.845 s`（联合 `EIS* 9.29×`）
  - `RTT = 20 ms`：`17.754 s → EqComp 5.613 s`（纯网络 `EIS* 10.01×`）`→ Full 5.391 s`（联合 `EIS* 10.43×`）
  - `RTT = 80 ms`：`46.081 s → EqComp 13.401 s`（纯网络 `EIS* 11.83×`）`→ Full 13.243 s`（联合 `EIS* 11.96×`）

### 9. 动态图演化 + 随机新兴大 V + 零先知影子探针 UCB 正交 8 策略 3 种子实测（来源：`v4_osdi_real_tcp_adaptive_results.json` -> `exp_b_joint_adaptive_fidelity`）
- **测试条件与计时口径披露**：`N = 1,600`，`T = 36` 步，3 组随机种子与随机大 V 涌现时刻 `(seed=42, t_hub=14)`、`(137, 12)`、`(2026, 16)`，严格零外部冲击先知（仅依据 5% 影子同步探针 JSD 与经验速率 UCB 选择 $S_t$）。显式区分 `real_cpu_ms`（Python 实测 CPU 耗时）与 `modeled_wan_wall_ms`（`16ms/步` 基线计算 + 实测跨边字节/50Mbps + `20ms RTT/(1+S_t)` + 实测迁移与影子开销），报告 3 种子均值 ± 95% Student-t 置信区间。
- **8 策略正交消融精确值（3 种子均值 ± 95% CI）**：
  - `Static-Sync (S=0)`：`WAN_wall = 2,825.23 ± 4.92 ms` (`CPU = 101.4 ms`)，`cut = 25.37%`，`S = 0.00`，`tip_err = 0.00`，`max_JS = 0.000000`，`mig = 0.0 ms`
  - `Static-Async-S1`：`WAN_wall = 2,465.23 ± 4.92 ms`，`cut = 25.37%`，`S = 1.00`，`tip_err = 1.00`，`max_JS = 0.037416 ± 0.021688`
  - `Static-Async-S2`：`WAN_wall = 2,345.23 ± 4.92 ms`，`cut = 25.37%`，`S = 2.00`，`tip_err = 1.67`，`max_JS = 0.092270 ± 0.047645`
  - `Static-Async-S3`：`WAN_wall = 2,285.23 ± 4.92 ms`，`cut = 25.37%`，`S = 3.00`，`tip_err = 2.67`，`max_JS = 0.129729 ± 0.042162`
  - `Full-Repartition (每8步全局重切, S=0)`：`WAN_wall = 2,158.60 ± 793.27 ms`（高方差），`cut = 11.34%`，`tip_err = 0.00`，`max_JS = 0.000000`，`mig = 198.5 ms`
  - `Rebalance-Only (仅增量迁移, S=0)`：`WAN_wall = 2,654.52 ± 37.88 ms`，`cut = 23.73%`，`S = 0.00`，`tip_err = 0.00`，`max_JS = 0.000000`，`mig = 1.4 ms`（较全局重切降 `140.8×`）
  - `Adaptive-S-Only (静态切分 + 零先知自适应 S(t))`：`WAN_wall = 2,450.10 ± 11.80 ms`，`cut = 25.37%`，`S = 2.16`，`tip_err = 0.33`，`max_JS = 0.011491 ± 0.047332`
  - **`ssinfra-Adaptive`（联合增量迁移 + 零先知自适应 $S(t)$）**：`WAN_wall = 2,279.39 ± 38.22 ms`（较 `Static-Sync` 快 `19.3%`，建模均值较 `Static-Async-S3` 低 `5.84 ms`，且置信区间较全局重切缩窄 `20.8×`），`cut = 23.73%`，`S = 2.16`，`tip_err = 0.33`（较 `S3` 降 `8.0×`），**逐种子峰值漂移均值 `0.011491 ± 0.047332`**（较 `S3` 漂移压降 **`11.29×`**、较 `S2` 压降 **`8.03×`**），`mig = 1.4 ms`
- **$\epsilon$ 敏感度帕累托旋钮（seed=42）**：
  - $\epsilon = 0.002$：`2,528.6 ms`，$\bar{S} = 0.61$，`tip_err = 1`，`max_JS = 0.008088`
  - $\epsilon = 0.008$：`2,276.9 ms`，$\bar{S} = 2.19$，`tip_err = 1`，`max_JS = 0.033484`
  - $\epsilon = 0.025$：`2,228.6 ms`，$\bar{S} = 2.39$，`tip_err = 2`，`max_JS = 0.066655`
  - $\epsilon = 0.080$：`2,175.3 ms`，$\bar{S} = 2.72$，`tip_err = 3`，`max_JS = 0.115106`

### 10. 历史实验严格单调 `EIS*` 与云端 3-Tier 分层 $\Omega^*$ 精确重算（来源：`v4_osdi_real_tcp_adaptive_results.json` -> `exp_c_stratified_and_eis_star_reconciliation`）
- **v4 表 4（100 Mbps 受控消融）`EIS*` 重算**（锁定 `R = 17.281 s`）：`SingleGraph-LP EIS* = 3,752.5` → **`ssinfra EIS* = 88,368.4`**，严格单调 `EIS*` 增益 **`23.55×`**（高于名义 `EIS` `22.61×`）。
- **v4 表 5（商汤 `2× RTX 5090` 3-Tier 混合 100,324 智能体）分层 $\Omega^*$ 精确核算**：
  - `Tier-2 慢思考 4 大 V`：`2.365 × 10^{16} SimFLOPs`
  - `Tier-1 双系统 320 核心居民`：`5.019 × 10^{17} SimFLOPs`
  - `Tier-0 向量化 100,000 大众`：`3.320 × 10^{8} SimFLOPs`
  - **精确分层 $\Omega^* = 5.255 \times 10^{17}\text{ SimFLOPs}$**，成功消除了旧统一口径（`1.565 × 10^{18}`）存在的 **`2.98×`** 跨层通胀！

### 11. 专项系统鲁棒性、准入攻击拦截、在线热插拔与分叉扩展实测（来源：`results/v3_infra_benchmark/v5_robustness_hotswap_results.json`）
- **Exp R1（7 类节点准入校准与攻击拦截矩阵）**：
  - 正常异构节点 `4/4` 全部 `Grade A` 入池：`H100-Ref (JSD=0.00000)`、`RTX5090-Spot (JSD=0.00001)`、`Ascend-910C (JSD=0.00003)`、`Volunteer-4060 INT8 (JSD=0.01595)`。
  - 恶意/漂移节点 `3/3 (100%)` 拦截拒收：`Rogue-Drift (Corrupt LoRA, JSD=0.34160)`、`Attack-IncompleteProbes (仅提交 1/6 探针)`、`Attack-AnchorTamper (动作锚点篡改)`。
- **Exp R2（在线全生命周期热插拔弹性实测，`N=480, T=10`）**：
  - 运行中于 `2.35 s` 热加入 2 台异构节点（池 `2 → 4`）、于 `3.85 s` 对 `Hot-Node-2` 执行 `Pause/Yield` 礼让（池 `4 → 3`）、于 `5.37 s` 恢复 `Hot-Node-2` 并优雅排水停止 `Hot-Join-Ascend`；全程 `8.788 s` `COMPLETED`，完成 `4,800` 次决策，Merkle 全链 `100%` 验真。
- **Exp R3（阶梯式无预警硬强杀容错，`4` 节点池，`N=360, T=8, TTL=3 s`）**：
  - `0%` 强杀（`0/4`）：`3.57 s`，`806.5 ag/s`（`100.0%`），Merkle `100%`，零丢步。
  - `25%` 强杀（`1/4`）：`3.99 s`，`722.5 ag/s`（吞吐留存 `89.6%`，存活节点数占比 `75%`），Merkle `100%`，零丢步。
  - `50%` 强杀（`2/4`）：`6.23 s`，`462.1 ag/s`（吞吐留存 `57.3%`，存活节点数占比 `50%`），Merkle `100%`，零丢步。
- **Exp R4（稀疏 Merkle 免重放快照分叉延迟扩展，3 次重复均值）**：
  - `N = 120`（6 分片）：`57.03 ms`；`N = 300`（23 分片）：`95.79 ms`；`N = 600`（41 分片）：`139.41 ms`；`N = 1,200`（82 分片）：`237.90 ms`。

### 12. 真实云端异构 GPU 集群（`2×H100 + 2×RTX 5090` / `4×RTX 5090`）大模型与决策模型实测冻结账本（`v8` 全实证替换旧 NumPy 数组实验，累计 > 69 万次真实 GPU 推理）
> **v8 铁律**：严禁在 `v8` 论文正文、摘要或图表中引用旧第 5 节的 `100M/10M` CPU NumPy 数组测试或 `100,324` 含 10 万数组大众的混合实验。所有规模与扩展评估均严格回溯以下真实云端 GPU 大模型/决策模型 JSON：

1. **跨代异构 GPU 实机校准、异步窗口扫描、热插拔与分叉**（来源：`results/h100_5090_showcase/real_gpu_showcase_results.json`，硬件：`NVIDIA H100 80GB HBM3 (SM90)` + `NVIDIA GeForce RTX 5090 32GB (SM120)`，模型：`Med-Jev-Llama3-8B`，推理引擎：`SGLang BF16`）：
   - **24 探针跨代硬件实机校准**：`H100 Ref` 平均延迟 `22.62 ms`；`RTX 5090 BF16 S1` vs `H100 Ref` 实测 `mean_jsd = 9.5×10^{-5}`、`max_jsd = 2.32×10^{-4}`、`top1_agreement = 95.83%`、`avg_latency = 25.85 ms`（`Grade A`）；System 1.5 跨代校准 `H100` (`mean_jsd = 0.0154`, `Grade A`) vs `RTX 5090` (`mean_jsd = 0.0158`, `Grade A`)；`DIR` 方向性检验 `13/13 (100%)`，`INV` 不变性检验 `15/15 (100%)`，传递性违规 `0/5 (0%)`。
   - **真实跨代异构异步窗口扫描**（`N = 240, T = 6`, `1,440` 次真实 LLM 决策/组，全组 Merkle `100%` 验真）：
     - 单卡 `H100 Sync (S=0)`：`wall = 28.671 s`，`50.22 ag/s`，社区切边比 `0.93%`
     - `H100 + RTX 5090 Sync (S=0)`：`wall = 23.114 s`，`62.30 ag/s`（`1.24×`），切边比 `0.93%`
     - **`H100 + RTX 5090 Async (S=2, Community)`**：**`wall = 20.219 s`**，**`71.22 ag/s`**（相对单卡 H100 加速 **`1.42×`**，相对异构同步加速 `1.14×`），切边比 `0.93%`
     - `H100 + RTX 5090 Async (S=2, Random)`：`wall = 21.368 s`，`67.39 ag/s`，随机切边比 `88.75%`
     - `H100 + RTX 5090 Async (S=4, Community)`：`wall = 21.347 s`，`67.46 ag/s`，切边比 `0.93%`
   - **真实 `H100 + RTX 5090` 在线突发抢占容错**（`live_churn`, `N = 320, T = 6`, `1,920` 次真实 LLM 决策）：`t=0.0 s` 仅 H100 启动 → `t=3.12 s` 热加入 `RTX 5090` → `t=5.14 s` 无预警强杀 `RTX 5090` 模拟云端抢占 → `t=9.31 s` 零丢步 `COMPLETED`（`206.23 ag/s`，Merkle 全链 `100%` 验真）。
   - **真实 `H100 + RTX 5090` 免重放反事实快照分叉**：从第 `5` 区块发起平行政策分叉仅耗 **`42.79 ms`**，并成功执行补贴改革与基层缺药双分支对照（均 Merkle `100%` 验真）。

2. **真实 `2× H100 80GB + 2× RTX 5090 32GB` 万人级 LLM 扩展律实测**（来源：`results/scaling_law_10k/scaling_law_10k_results.json`，模型：`Med-Jev-Llama3-8B`，累计 **`210,185`** 次真实 LLM 决策，全组 `100%` Merkle 验真）：
   - `N = 100`（5 种子）：`394.77 ag/s`（峰值 `444.44`），墙钟 `0.77 s`，切边比 `0.89%`，宏观标准差 `5.97 pp`，政策信噪比 `SNR = 3.11`，账本 `8.24 KB/ag`
   - `N = 300`（5 种子）：`652.29 ag/s`（峰值 `694.98`），墙钟 `1.38 s`，切边比 `1.04%`，宏观标准差 `0.56 pp`，账本 `7.40 KB/ag`
   - `N = 1,000`（5 种子）：`709.24 ag/s`（峰值 `749.63`），墙钟 `4.24 s`，切边比 `0.68%`，宏观标准差 `1.87 pp`，`SNR = 2.15`，账本 `9.54 KB/ag`
   - `N = 3,000`（3 种子）：**`757.32 ag/s`**（峰值 `768.77`），墙钟 `11.89 s`，切边比 `0.68%`，宏观标准差 `0.23 pp`，`SNR = 6.49`，账本 `8.64 KB/ag`
   - **`N = 10,000`（2 种子）**：**`692.33 ag/s`**（峰值 `707.28`），墙钟 **`43.35 s`**，切边比 **`0.67%`**，宏观标准差压降至 **`0.22 pp`**（相对 `N=100` 降低 `27.3×`），`SNR = 6.20`，账本 **`7.93 KB/ag`**，两次 `N = 10,000` 免重放反事实快照分叉分别耗时 **`1,085.39 ms`** 与 **`1,128.46 ms`**；宏观方差幂律拟合 $\alpha = 0.645\ (R^2 = 0.680)$，低收入子群（Q1）幂律拟合 $\alpha = 0.532\ (R^2 = 0.739)$。

3. **真实 `4× NVIDIA RTX 5090` 三领域双系统实测与全生命周期热插拔**（来源：`results/champion_generalist_final/champion_sys15_results.json`，模型：`YN-9b-Generalist-Final` + `Qwen3.5-9B`，累计 **`45,200`** 次真实双系统决策，全组 `100%` Merkle 验真，三领域 `DIR` 与 `INV` 行为测试 `100%` 通过）：
   - 医保就医分流（`med_jev_care`, `N=600, T=12`）：`362.97 s`（`19.84 ag/s`），切边比 `1.84%`，第 77 区块反事实分叉 **`85.09 ms`**
   - 公共舆论辟谣（`info_cascade`, `N=600, T=12`）：`242.48 s`（`29.69 ag/s`），切边比 `0.85%`，第 56 区块反事实分叉 **`59.40 ms`**
   - 金融银行挤兑（`fin_market_run`, `N=600, T=12`）：`250.70 s`（`28.72 ag/s`），切边比 `0.92%`，第 59 区块反事实分叉 **`59.91 ms`**
   - **真实 4× RTX 5090 在线弹性全生命周期**（`N=600, T=12`, `421.70 s`, `17.07 ag/s`, `180` 区块 `100%` Merkle 验真）：第 2 步热加入 2 张 5090（`1,417.0 ms` / `1,414.8 ms`）→ 第 4 步再热加入 1 卡（`1,430.6 ms`）→ 第 6 步优雅排水退出 1 卡（`3,728.3 ms`, `0` 未完成租约流失）→ 第 8 步无排水硬强杀 1 卡自动故障转移 → 第 10 步重新热加入（`1,397.2 ms`）。

4. **真实 `2× H100 + 2× RTX 5090` 十年长周期（120 月）习惯化双系统纵向实验**（来源：`results/ten_year_habituation_study/ten_year_habituation_results.json`，模型：`Med-Jev-Llama3-8B`，累计 **`424,800`** 次真实 LLM 决策，全组 `100%` Merkle 验真）：
   - **3 年（36 步, `N=600`）System 1.5 路由消融**：纯快思考 `fast_only`（`30.84 s`, `700.34 ag/s`, `S2 = 0%`）；无习惯化慢思考 `novelty_stakes`（`243.33 s`, `88.77 ag/s`, `S2 = 84.28%`）；**自适应习惯化 `adaptive_habituation`**（**`51.90 s`**, **`416.17 ag/s`**, `S2 = 12.48%`, 习惯化快思考占比 `72.22%`，较无习惯化慢思考提速 **`4.69×`**）。
   - **3 × 10 年（120 月, `N=1,000`, 每场景 `120,000` 次真实 LLM 决策）长程演化**：医保场景 `242.56 s`（`494.72 ag/s`, 切边比 `0.67%`, `203` 区块）、舆情场景 `213.64 s`（`561.69 ag/s`, 切边比 `0.94%`, `218` 区块）、金融场景 `217.62 s`（`551.43 ag/s`, 切边比 `0.98%`, `211` 区块），三场景全部 `100%` Merkle 链式验真。

---

## 三、已核验真实参考文献清单（与正文 `[1]..[11]` 严格一一对齐，零编造）
1. Gonzalez et al., "PowerGraph: Distributed Graph-Parallel Computation on Natural Graphs," USENIX OSDI 2012.
2. Collier & North, "Parallel Agent-Based Simulation with Repast for High Performance Computing," SIMULATION, 2013.
3. Murphy et al., "Introducing the Graph 500," Cray User's Group (CUG), 2010.
4. Ribeiro et al., "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList," ACL 2020.
5. Park et al., "Generative Agents: Interactive Simulacra of Human Behavior," ACM UIST 2023.
6. Borzunov et al., "Petals: Collaborative Inference and Fine-tuning of Large Models," ACL 2023 (System Demonstrations).
7. Gao et al., "AgentScope: A Flexible yet Robust Multi-Agent Platform," arXiv:2402.14034, 2024.
8. Yang et al., "OASIS: Open Agent Social Interaction Simulations with One Million Agents," arXiv:2411.11581, 2024.
9. Altera.AL et al., "Project Sid: Many-agent simulations toward AI civilization," arXiv, 2024.
10. Piao et al., "AgentSociety: Large-Scale Simulation of LLM-Driven Generative Agents Advances Understanding of Human Behaviors and Society," arXiv:2502.08691, 2025.
11. Zhang et al., "SocioVerse: A World Model for Social Simulation Powered by LLM Agents and A Pool of 10 Million Real-World Users," arXiv:2504.10157, 2025.


---

## 13. `v9` Unified `YN-9b-Generalist-Final + Qwen3.5-9B` Multi-Architecture Shootout Freeze (Canonical)

- **Source of Truth**: `results/v9_unified_yn9b_shootout_final.json` (merged from `results/v9_unified_yn9b_shootout_round1.json` [P1, E1, E4-10K] + `results/v9_unified_yn9b_shootout_r2.json` & `results/v9_shootout_r2_3gpu.log` [E2, E3, E4-1K/5K]).
- **Single Unified Model Stack (100% of `v9` Tables 1–5)**: `YN-9b-Generalist-Final` (Fast System 1 LoRA + FP32 Decision Head) + untouched `Qwen3.5-9B` (Slow System 2 via PEFT `disable_adapter()`). ZERO `Med-Jev-Llama3-8B`, ZERO CPU NumPy arrays.
- **Total Real Cloud GPU 9B Decisions**:
  - Canonical reported tables (`P1 + E1 + E2 + E3 + E4`): **`326,056`** real 9B decisions (`P1=2,080`, `E1_T1=192`, `E1_T2=24,576`, `E2=53,248`, `E3=61,960`, `E4_1K5K=64,000`, `E4_10K=120,000`).
  - Full `v9` Round 1 + Round 2 cloud campaign total: **`571,220`** real 9B decisions.
  - Prior 3-domain behavioral check on the exact same `YN-9b-Generalist-Final + Qwen3.5-9B` stack (`4× RTX 5090`, `N=600, T=12`): `45,200` real 9B decisions, `DIR 100%` & `INV 100%` across medical / rumor / financial domains.

### 13.1 Stage P1 — Real GPU Profiling & Numerical Equivalence
- **`H100 80GB HBM3` (`SM90`)**: Equivalence vs stock `DecisionPredictor`: `max_jsd = 4.43×10⁻⁵`, `top1 = 100.0%`. Optimal Fast `cand_bs = 96`: `22.26 dec/s` (`13,551.9 eff tok/s`, `pad_waste = 1.59%`, `23.28 GB`). Optimal Dual `slow_bs = 64`: `18.65 dec/s` (`23.28 GB`).
- **`RTX 5090 32GB` (`SM120`)**: Equivalence vs stock: `max_jsd = 3.42×10⁻⁵`, `top1 = 100.0%`. Optimal Fast `cand_bs = 24`: `12.96 dec/s` (`7,890.4 eff tok/s`, `pad_waste = 0.39%`, `19.02 GB`). Optimal Dual `slow_bs = 16`: `10.88 dec/s` (`19.02 GB`).
- **4-GPU Combined Peak**: `~70.4 dec/s` Fast / `~59.1 dec/s` Dual (`3.0×–3.6×` over earlier unoptimized `2× RTX 5090` `19.6 dec/s`).

### 13.2 Stage E1 — Table 1 (Cross-Hardware Admission) & Table 2 (4-GPU Elasticity)
- **Table 1 (`2× H100 + 2× RTX 5090`, 24 probes = 6 online + 18 held-out, Measured)**:
  - `H100-1 / H100-2 Fast`: `mean_jsd = 7.0×10⁻⁶`, `max_jsd = 4.5×10⁻⁵`, `Top-1 = 95.83%`, `admit = 331.4 / 339.0 ms`, `Grade A`.
  - `H100-1 / H100-2 Dual`: `mean_jsd = 2.2×10⁻⁵`, `max_jsd = 2.34×10⁻⁴`, `Top-1 = 100.00%`, `admit = 490.0 / 497.7 ms`, `Grade A`.
  - `RTX-5090-1 / RTX-5090-2 Fast`: `mean_jsd = 7.0×10⁻⁶`, `max_jsd = 2.5×10⁻⁵`, `Top-1 = 100.00%`, `admit = 518.0 / 524.4 ms`, `Grade A`.
  - `RTX-5090-1 / RTX-5090-2 Dual`: `mean_jsd = 3.5×10⁻⁵`, `max_jsd = 2.49×10⁻⁴`, `Top-1 = 100.00%`, `admit = 696.3 / 698.6 ms`, `Grade A`.
  - **Fault Gate (`CoordinatorEngine`)**: Normal `4/4` accepted; Faults (`incomplete 1/6`, `anchor permutation`, `corrupt LoRA drift`) **`3/3` rejected**.
- **Table 2 (`2× H100 + 2× RTX 5090`, Real `CoordinatorEngine`, `N=256, T=8`, 2 seeds = `4,096` dec/row)**:
  - `F0 (Normal)`: `Random-Push` `43.08 s / 47.55 dec/s` vs **`ssinfra` `39.47 s / 51.89 dec/s` (`+9.1%`)**, `Rec=0.00 s`, `Lost=0`, `Dup=0`, `Valid=100%`.
  - `F1 (50% Hard Kill)`: `Random-Push` `57.16 s / 35.83 dec/s / Rec=8.85 s` vs **`ssinfra` `53.65 s / 38.17 dec/s (+6.5%) / Rec=8.36 s`**, `Lost=0`, `Dup=0`, `409Rej=4`, `Valid=100%`.
  - `F2 (Hot-Join + Drain + Rejoin)`: `Random-Push` `77.63 s / 26.38 dec/s / Rec=1.38 s` vs **`ssinfra` `77.84 s / 26.31 dec/s / Rec=1.38 s`**, `Lost=0`, `Dup=0`, `Valid=100%`.

### 13.3 Stage E2 — Table 3 (5-Architecture Head-to-Head + Ablation, `2×H100 + 1×5090`, Throughput-Weighted, `N=512, T=8`)
- **@ 100 Mbps (20 ms RTT, `R = 167.23 s`, `39,424` logical edges)**:
  - `Random-Push`: `170.57 s | 24.01 dec/s | 7.21 MiB | 66.70% | 231.1 S-TEPS | EIS*=220.9 | 950.0 B/ag`
  - `Static-Graph`: `173.91 s | 23.55 dec/s | 6.40 MiB | 41.52% | 226.7 S-TEPS | EIS*=218.0 | 950.0 B/ag`
  - `Batch-Engine`: `112.66 s | 36.36 dec/s | 7.08 MiB | 65.20% | 350.0 S-TEPS | EIS*=347.6 | 950.0 B/ag`
  - `ssinfra-Sync`: `99.55 s | 41.15 dec/s | 0.12 MiB | 33.49% | 396.0 S-TEPS | EIS*=394.1 | 128.5 B/ag`
  - **`ssinfra-Full`**: **`98.93 s | 41.40 dec/s | 0.12 MiB | 33.49% | 398.5 S-TEPS | EIS*=398.3 | 128.5 B/ag`** (`1.76×` Wall / `1.83×` `EIS*` vs Static-Graph; `1.14×` Wall / `1.15×` `EIS*` vs Batch-Engine; `52.80×–59.55×` WAN↓; `7.39×` Mem↓; `43.1% / 12.2%` GPU-h saved).
- **@ 50 Mbps (20 ms RTT, `R = 167.14 s`)**:
  - `Random-Push`: `170.91 s | 23.97 dec/s | 7.21 MiB | 66.70% | 230.7 S-TEPS | EIS*=220.4`
  - `Static-Graph`: `173.83 s | 23.56 dec/s | 6.40 MiB | 41.52% | 226.8 S-TEPS | EIS*=218.1`
  - `Batch-Engine`: `112.69 s | 36.35 dec/s | 7.08 MiB | 65.20% | 349.8 S-TEPS | EIS*=347.5`
  - `+MultiplexFold`: `111.95 s | 36.59 dec/s | 5.20 MiB | 37.39% | 352.1 S-TEPS | EIS*=350.0`
  - `+Rebalance`: `117.62 s | 34.82 dec/s | 5.17 MiB | 33.46% | 335.2 S-TEPS | EIS*=333.0`
  - `+HubMirror`: `117.70 s | 34.80 dec/s | 4.34 MiB | 33.46% | 335.0 S-TEPS | EIS*=332.8`
  - `ssinfra-Sync`: `99.76 s | 41.06 dec/s | 0.12 MiB | 33.46% | 395.2 S-TEPS | EIS*=393.3`
  - **`ssinfra-Full`**: **`98.83 s | 41.45 dec/s | 0.12 MiB | 33.46% | 398.9 S-TEPS | EIS*=398.7`** (`1.76×` Wall / `1.83×` `EIS*` vs Static-Graph; `1.14×` Wall / `1.15×` `EIS*` vs Batch-Engine; `52.82×–59.57×` WAN↓; `10.17×` TCP frames↓ `2,034 → 200`; `tcp_exposed_s`: `7.74 → 0.01 s`; `7.39×` Mem↓).

### 13.4 Stage E3 — Table 4 (Real 9B Phase-Transition Speed–Fidelity Trade-off, `N=256, T=20`, 2 seeds)
- `Sync`: `S̄=0.00 | Wall=115.59 s | 1.00× | PeakJSD=0.00000 | Δtc=0 | Pass=100% | EIS*=879.0`
- `Fixed-1`: `S̄=1.00 | Wall=115.61 s | 1.00× | PeakJSD=0.11443 | Δtc=1 | Pass=0% | EIS*=884.9 (Disqualified)`
- `Fixed-2`: `S̄=2.00 | Wall=116.65 s | 0.99× | PeakJSD=0.23751 | Δtc=2 | Pass=0% | EIS*=877.3 (Disqualified)`
- `Fixed-3`: `S̄=3.00 | Wall=117.50 s | 0.98× | PeakJSD=0.34800 | Δtc=3 | Pass=0% | EIS*=870.8 (Disqualified)`
- `Fixed-3-NC`: `S̄=3.00 | Wall=118.56 s | 0.97× | PeakJSD=0.23058 | Δtc=2 | Pass=0% | EIS*=863.1 (Disqualified)`
- **`Adaptive`**: **`S̄=1.55 | Wall=148.05 s | 0.78× (+28.1% shadow GPU cost) | PeakJSD=0.00166 (209.6×↓ vs Fixed-3) | Δtc=0 | Pass=100% | EIS*=575.3`**.

### 13.5 Stage E4 — Table 5 (Independent vs Socially-Coupled Scaling & Snapshot Fork)
- **`N = 1,000, T = 4` (`2×H100 + 1×5090` Weighted)**:
  - `Batch-Engine`: `Indep=40.83 | Coupled=40.52 | Ret=99.2% | WAN=5.05 MiB | GPU-h=0.0823 | Fork=—`
  - `ssinfra-Sync`: `Indep=43.96 | Coupled=42.95 | Ret=97.7% | WAN=0.11 MiB | GPU-h=0.0776 | Fork=32.45 ms`
  - **`ssinfra-Full`**: **`Indep=44.03 | Coupled=43.12 (+6.4%) | Ret=97.9% | WAN=0.11 MiB (45.9×↓) | GPU-h=0.0773 (-6.1%) | Fork=32.45 ms`**
- **`N = 5,000, T = 2` (`2×H100 + 1×5090` Weighted)**:
  - `Batch-Engine`: `Indep=51.84 | Coupled=51.48 | Ret=99.3% | WAN=10.47 MiB | GPU-h=0.1619 | Fork=—`
  - **`ssinfra-Sync`**: **`Indep=51.51 | Coupled=52.08 (+1.2%) | Ret=101.1% | WAN=0.33 MiB (31.7×↓) | GPU-h=0.1600 (-1.2%) | Fork=134.20 ms`**
- **`N = 10,000, T = 2` (`2×H100 + 2×5090` Pre-Weighting Equal-1/M Baseline)**:
  - `Batch-Engine`: `Indep=62.89 | Coupled=62.67 | Ret=99.7% | WAN=14.63 MiB | GPU-h=0.3546 | Fork=—`
  - `ssinfra-Sync`: `Indep=46.04 | Coupled=46.05 | Ret=100.0% | WAN=0.80 MiB (18.3×↓) | GPU-h=0.4826 | Fork=248.57 ms`
  - **`ssinfra-Full`**: **`Indep=46.07 | Coupled=46.09 | Ret=100.0% | WAN=0.80 MiB (18.3×↓) | GPU-h=0.4821 | Fork=248.57 ms`**
- **Replay-Free Snapshot Fork Sub-linear Scaling**: `32.45 ms (N=1K) → 134.20 ms (N=5K) → 248.57 ms (N=10K)` (`7.66×` latency growth for `10×` population).
