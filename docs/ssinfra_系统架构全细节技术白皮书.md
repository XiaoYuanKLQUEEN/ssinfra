# `ssinfra` 系统架构全细节技术白皮书

> **文档定位**：本文档为 `ssinfra`（Socially-Structured Crowdsourced Heterogeneous Infrastructure for Society-Scale Simulation）的**完整实现级架构技术规范**，面向系统研发、论文复现、架构评审与二次扩展，全面覆盖系统的物理拓扑、端到端运行流、四大核心架构平面、全部数据结构、网络与通信协议、存储与稀疏 Merkle 账本格式、双系统/多层级推理引擎、容错与热插拔状态机、可计算遥测模块以及前端控制台实现细节。本文档所述全部模块、类名、路由与参数均与代码仓库 `e:\01_科研\ssinfra` 逐一对齐。

---

## 1. 系统总体蓝图：一句话看懂 `ssinfra` 是什么

### 1.1 物理角色划分：“一脑多异构节点，出站拉取解耦”

`ssinfra` 本质上是一套**主从控制解耦、面向社会拓扑局部性优化的众包分布式仿真系统**，由两类物理节点构成：

1. **中心协调大脑（Coordinator / Brain）**：
   - 运行在一台普通多核 CPU 服务器或本地工作站上（无需 GPU），基于 Python 3.11 标准库 `ThreadingHTTPServer` 与 SQLite WAL 构建，零第三方重型框架依赖。
   - 负责“全局调度、图切分与重平衡、节点准入与生命周期管理、租约与围栏锁、稀疏 Merkle 状态账本、自适应异步控制 $S(t)$、Web 控制台与可计算遥测汇总”，**不承担繁重的模型前向推理计算**。
2. **众包异构算力池（Heterogeneous Worker Pool）**：
   - 由跨地域、碎片化接入的任意异构计算节点组成，包括：云端高阶 GPU（NVIDIA H100 / RTX 5090）、国产 NPU（华为昇腾 910C，支持 `vLLM-Ascend` / `MindIE` 与 `npu-smi` 礼让监控）、AMD ROCm 卡、边缘消费级显卡（如 RTX 4060 INT8）、商业 OpenAI 兼容推理 API，以及本地多核 CPU（承载超大规模向量化 Tier-0 规则群体）。
   - **全部 Worker 均采用出站拉取模式（Outbound Pull）**：只需能够向 Coordinator 发起 HTTP/TCP 出站连接即可接入，无需在校园网/内网/家庭宽带侧暴露公网入站端口或配置复杂 VPN。

```mermaid
flowchart TB
    User["研究者 / 外部平台<br/>Web 控制台 · CLI · DDD 网关"] --> Coord

    subgraph Coord["中心协调控制面 Coordinator (普通 CPU 节点)"]
        direction LR
        P1["平面 1: 拓扑与动态放置<br/>Multiplex DSL · 加权折叠切分<br/>Top-k 增量重平衡 · 枢纽剥离"]
        P2["平面 2: 准入、热插拔与容错<br/>6 探针准入 · 生命周期控制<br/>围栏租约 · 16 叉稀疏 Merkle"]
        P3["平面 3: 自适应一致性与调度<br/>5% 影子探针 UCB S(t)<br/>亲和优先微分区调度 · 慢节点救援"]
        P4["可计算遥测与观测<br/>分层 Ω* · 严格单调 EIS*<br/>协议事件流 · 实时曲线"]
    end

    Coord <== "HTTP REST (注册/校准/领单/提交/心跳)<br/>+ 长度前缀持久化 TCP + zlib 压缩信封" ==> Pool

    subgraph Pool["众包异构执行与分片本地数据面 (Worker Pool)"]
        direction LR
        W1["Tier-2 慢思考 / 枢纽节点<br/>云端 H100 / 5090 (原生基座)"]
        W2["Tier-1 双系统决策节点<br/>5090 / 昇腾 910C / 4060<br/>System 1.5 快慢门控 + 本地三级记忆"]
        W3["Tier-0 向量化规则节点<br/>多核 CPU / NumPy 原地分块<br/>13 B/Agent · 亿级交互群体"]
    end
```

### 1.2 一次社会模拟任务的完整端到端运行流（5 阶段闭环）

为了从全局直觉上彻底看懂 `ssinfra` 如何运转，下面沿着**一个任务从提交到完成（及中途故障/分叉）的真实时间线**拆解全链路：

```mermaid
sequenceDiagram
    autonumber
    participant W as 异构 Worker (GPU/NPU/CPU)
    participant C as Coordinator (控制面)
    participant L as MerkleStateLedger (WAL+SQLite)
    participant U as 研究者 (Web Console / CLI)

    Note over W,C: 阶段 1：节点入池与 6 探针行为准入
    W->>C: POST /v1/workers/register (Manifest + join_key)
    C-->>W: worker_id + worker_token + 6 条校准探针考卷
    W->>W: 本地推理 6 条探针，输出概率分布与动作锚点
    W->>C: POST /v1/workers/calibrate
    C->>C: 校验 6/6 完整性 + 锚点对齐 + Base-2 JSD 分级
    C-->>W: ACTIVE (Grade A/B) 或 REJECT (直接拦截)

    Note over U,C: 阶段 2：声明式多图任务提交与混合切分
    U->>C: POST /v1/sims/create (Multiplex DSL: 圈层+多图+桥接)
    C->>C: parse_simulation_spec() 校验并固化 spec.json + spec_hash
    C->>C: 剥离高阶枢纽 -> 通信加权折叠切分 -> 生成微分区 Micro-Shards
    C->>L: 写入创世区块 Block #0 + 内容寻址 Blobs (画像/上下文)

    Note over W,C: 阶段 3：单步异步拉取、本地记忆、枢纽镜像与压缩通信
    loop 每个仿真步 t = 1..T
        W->>W: yield_monitor 检测宿主机 GPU/NPU 利用率与活跃时段
        W->>C: POST /v1/tasks/pull (附带 recent_shard_ids 亲和提示)
        C-->>W: 签发 ShardLease (含单调递增 fencing_token + TTL)
        W->>W: 拉取/缓存 Blob + 读 LocalHubMirror + 读本地 L1/L2/L3 记忆
        W->>W: 路由至 Tier-2 / System 1.5 / Tier-0 并发批次推理
        W->>W: 本地归并枢纽回复 (LocalFanInReducer) + 批量压缩跨机信封
        W->>C: POST /v1/tx/submit (DecisionTx + fencing_token)
        C->>C: 校验 fencing_token -> 入 Mempool -> 5% 影子探针更新 S(t)
        C->>C: 若动态改边 -> Top-k 容量过滤后摊销验算增量迁移
    end

    Note over C,L: 阶段 4：异步出块封印与突发失效自愈
    C->>L: Block Sequencer 定期将 Mempool 写入 WAL + 16 叉稀疏 Merkle Trie + 原子替换 HEAD
    Note right of C: 若某 Worker 断电强杀 -> TTL 到期自动释放租约 -> 存活 Worker 接管重算 -> 迟到旧提交触发 HTTP 409

    Note over U,L: 阶段 5：任意历史截面零拷贝反事实分叉
    U->>C: POST /v1/sims/fork (from_block_height + 政策干预覆盖)
    C->>L: 零拷贝复用历史 Trie/Blob 指针 + 映射真实步水位 + 重建子实验 spec_hash
    C-->>U: 毫秒级返回独立可运行的平行对照实验 sim_id
```

### 1.3 代码仓库全模块映射总览

| 所属架构平面 | 核心源码路径 | 核心类与关键函数 | 代码行数 | 核心职责 |
| :--- | :--- | :--- | :---: | :--- |
| **平面 1：拓扑与放置** | `ssinfra/coordinator/multiplex.py` | `GraphLayerSpec`, `InterGraphBridgeSpec`, `MultiplexGraphSpec`, `build_multiplex_graph`, `partition_multiplex_graph`, `encode_batched_envelope` | 576 | 声明式多图构建、通信加权折叠切分、枢纽剥离、`zlib` 批量信封 |
| **平面 1：拓扑与放置** | `ssinfra/coordinator/partitioner.py` | `PartitionResult`, `partition_graph_micro_shards`, `_bfs_split_chunk` | 266 | 基础社区发现与 BFS 等大微分区切分 |
| **平面 1：拓扑与放置** | `ssinfra/coordinator/hub_router.py` | `HubPost`, `LocalHubMirror`, `FanInSummary`, `HubPushPullRouter` | 272 | 高阶枢纽推拉本地镜像、受众零拷贝读取与本地扇入归并器 |
| **平面 1 & 3：动态闭环** | `ssinfra/coordinator/adaptive_engine.py` | `IncrementalTopologyRebalancer`, `CriticalityAdaptiveStalenessController` | 302 | 动态枢纽晋升、Top-$k$ 摊销增量迁移、5% 影子探针 UCB 自适应 $S(t)$ |
| **平面 2：控制与容错** | `ssinfra/coordinator/scheduler.py` | `CoordinatorEngine`, `WorkerState`, `ActiveLease`, `SimulationRuntime`, `default_canary_cases` | 1896 | 6 探针准入、租约/围栏锁、亲和调度、慢节点推测救援、出块与分叉编排 |
| **平面 2：控制与容错** | `ssinfra/coordinator/ledger.py` | `MerkleStateLedger`, `compute_merkle_root` | 591 | CRC32 防撕裂 WAL、SQLite 16 叉稀疏 Merkle Trie、原子 `HEAD`、零拷贝分叉 |
| **平面 2：服务与网关** | `ssinfra/coordinator/server.py` | `CoordinatorHTTPServer`, `CoordinatorRequestHandler`, `parse_simulation_spec` | 1158 | 多线程 REST API、统一规范校验器、Demo 沙盒管控、全生命周期端点 |
| **平面 2：服务与网关** | `ssinfra/gateway/ddd_contracts.py` | `ReplicaPoolRouter` | 497 | 兼容外部微服务（如 `MAS_Engine_Microservice`）的 DDD 副本路由网关 |
| **平面 2：传输层** | `ssinfra/network/tcp_transport.py` | `TokenBucketPacer`, `FramedTCPServer`, `PersistentTCPClient`, `send_framed` | 190 | 真实 OS `SOCK_STREAM` 长度前缀持久 TCP 与令牌桶广域网限速整形 |
| **平面 3：异构执行** | `ssinfra/worker/agent_worker.py` | `CrowdsourcedWorker` | 432 | 通用纯 Python 异步拉取 Worker 主循环（并发微分区、本地 Blob 缓存、优雅退出） |
| **平面 3：异构执行** | `ssinfra/worker/system15_adapter.py` | `System15Adapter`, `evaluate_novelty_stakes_gate`, `bayesian_s2_update` | 459 | System 1.5 快慢双系统推理适配、$N$-不变新奇度/利害门控与贝叶斯对数更新 |
| **平面 3：异构执行** | `ssinfra/worker/adapters.py` | `OpenAICompatAdapter`, `SystemOneAdapter`, `S2MASDecisionAdapter`, `MockHeteroAdapter` | 678 | 多后端推理适配（vLLM / SGLang / vLLM-Ascend / 商业 API / 本地决策模型） |
| **平面 3：异构执行** | `ssinfra/worker/yield_monitor.py` | `check_local_accelerator_busy`, `is_within_active_hours` | 71 | 宿主机 `nvidia-smi` / `npu-smi` / `rocm-smi` 利用率检测与闲时礼让窗口 |
| **平面 3：异构执行** | `ssinfra/worker/prob_extractor.py` | `extract_probs_from_top_logprobs`, `extract_probs_from_samples` | 97 | 从 `top_logprobs` 精确提取校准动作概率分布（含 log-sum-exp 数值稳定） |
| **平面 3：亿级引擎** | `ssinfra/engine/scale_engine.py` | `run_vectorized_scale_benchmark` | 196 | 向量化 Tier-0 多图+枢纽+记忆高密度引擎（13 B/Agent，支持千万至 1 亿级） |
| **平面 4：记忆与遥测** | `ssinfra/worker/memory_engine.py` | `ShardLocalTieredMemory`, `SharedPublicEventStore`, `CentralNaiveMemoryBaseline` | 288 | 分片本地 L1/L2/L3 三级记忆、BLAKE2b 公共事件去重、线程池异步预取 |
| **平面 4：记忆与遥测** | `ssinfra/eval/sim_metrics.py` | `TierComplexitySlice`, `SimRunTelemetry`, `evaluate_sim_metrics`, `verify_metric_identities` | 387 | 分层 $\Omega^*$、二维能力包络面、严格单调 $\text{EIS}^*$ 与 5 项恒等式自验 |
| **协议与领域环境** | `ssinfra/protocol/schemas.py` & `prompt_canonical.py` | `WorkerManifest`, `ShardLease`, `DecisionTx`, `SimulationBlock`, `jensen_shannon_divergence` | 778 | 规范化 JSON 序列化、确定性动作采样、跨硬件一致提示词模板与哈希锁 |
| **协议与领域环境** | `ssinfra/envs/med_ewm.py` & `scenarios.py` | `generate_med_ewm_population`, `generate_info_cascade_population`, `generate_fin_market_population` | 958 | 医保分级诊疗、舆论信息级联、金融挤兑三大内置社科环境与领域探针 |
| **产品与交互层** | `ssinfra/coordinator/console_ui.py` & `ssinfra/cli.py` | `CONSOLE_HTML`, `_cmd_server_start`, `_cmd_worker_join`, `_cmd_sim_submit` | 2159 | 白底极简 Web 控制台（4 大模块 + SVG 拓扑/实时曲线）与全功能 CLI |

---

## 2. 平面 1 详解：拓扑与动态状态放置平面

该平面解决的核心工程问题是：**社会关系是多重重叠、重尾非对称且随时间动态演化的，如何把 $N$ 个智能体和它们的社交边摆放到 $M$ 台通过窄带公网相连的异构机器上，使跨机流量与热点排队降到最低？**

### 2.1 声明式多图协议（Multiplex Graph DSL）与统一规范校验器

研究者无需修改底层调度代码，只需通过 JSON 描述社会结构。前后端通过 **`parse_simulation_spec(body, for_preview=False)`**（`server.py`）执行同一套强校验：

- **输入字段完整规范**：
  - `num_agents`：交互式单控制面范围为 `[30, 5000]`（预览模式 `for_preview=True` 允许估算更大规模，超大规模由分布式/向量化 CLI 启动）；
  - `total_steps`：允许范围 `[1, 200]`；
  - `staleness_window_s`：允许范围 `[0, 16]`（`0` 为严格同步，`\ge 1` 为有界异步）；
  - `memory_mode`：枚举 `shard_local_3tier`（默认）或 `central_naive_rag`（对照基线）；
  - `circles`（社会圈层数组）：每项包含 `circle_id`（唯一非空）、`label`、`ratio`（必须在 `(0, 1]` 且全部圈层占比之和必须精确校验为 `1.00`）、`tier`（`tier2_slow` / `tier1_sys15` / `tier0_rule`）、`tau_ent`（认知熵阈值）；
  - `layers`（多重关系图层数组，`GraphLayerSpec`）：每层定义 `name`、`topology`（支持 `community_small_world` / `scale_free_hub` / `spatial_grid` / `custom` 外部自定义边表 `custom_edges`）、`num_communities`、`intra_degree`、`inter_degree`、`hub_count`、`hub_follower_ratio`、单步交互频次 `interaction_freq`（$f_g$）、平均载荷字节 `msg_bytes`（$b_g$）；
  - `bridges`（跨层桥接规则，`InterGraphBridgeSpec`）：校验 `src_layer` 与 `dst_layer` 合法存在，定义 `bridge_type`（`role_bridge` / `random_bridge` / `broadcast_channel`）、`bridge_ratio`、`edges_per_bridge`、桥接频次 $f_r^{\text{br}}$、载荷 $b_r^{\text{br}}$ 及信号衰减因子 `attenuation`。
- **防静默截断持久化**：通过校验后的规范被规范化序列化写入 `<data_dir>/<sim_id>/spec.json` 并计算 `SHA-256` 指纹 `spec_hash`，确保提交的任务、预览估算与反事实分叉严格可复现。

### 2.2 混合 Edge-Cut + Vertex-Cut：高阶枢纽剥离与通信加权折叠切分

在 `partition_multiplex_graph()`（`multiplex.py`）中，初始状态放置严格按四步流水线执行：

1. **高阶枢纽自动识别与剥离（Vertex-Cut 预处理）**：
   - 计算全图合并度数均值 $\mu_d$ 与标准差 $\sigma_d$，自适应设定剥离阈值：
     $$\theta_{\text{hub}} = \max\big(64,\; \mu_d + 4\sigma_d\big)$$
   - 所有满足 $d_i \ge \theta_{\text{hub}}$ 的顶点从普通社区切分图中剥离，记入集合 `stripped_hubs`，避免单个连接数千受众的枢纽节点像黑洞一样把原本独立的社区拉扯成一个巨型连通块导致切分坍塌。
2. **多图层通信加权折叠**：
   - 对非枢纽顶点对 $(u, v)$，将全部 $G$ 张图层与 $K_{\text{br}}$ 条跨层桥接上的预期单步通信字节量叠加为单张联合加权图：
     $$w(u, v) = \sum_{g=1}^{G} f_g \cdot b_g \cdot \mathbb{I}\big[(u, v) \in E_g\big] + \sum_{r=1}^{K_{\text{br}}} f_r^{\text{br}} \cdot b_r^{\text{br}} \cdot \mathbb{I}\big[(u, v) \in E_r^{\text{br}}\big]$$
   - 高频高载荷的强关系（如家庭私域圈层）获得最高边权，低频跨层弱桥接获得较低边权。
3. **确定性加权标签传播（`_weighted_label_propagation`）与容量均衡装箱（`_pack_communities_to_workers`）**：
   - 固定随机种子执行多轮加权标签传播，使每个节点归入与其通信总权重最大的局部社区；
   - 按社区规模降序使用最小负载优先（Longest-Processing-Time-First）装箱策略分配至 $M$ 台物理 Worker；对单机内过大的分区通过 `_bfs_split_chunk()`（`partitioner.py`）按 BFS 连通子块拆分为约 16–32 个智能体/片的微分区（Micro-Shard），兼顾并行度与局部性。
4. **微步批量压缩跨机信封（`encode_batched_envelope` / `decode_batched_envelope`）**：
   - 同一时间步内，同一源 Worker 发往同一目标 Worker 的全部跨层消息合并为单一批次 JSON 载荷，经 **`zlib.compress(..., level=3)`** 压缩后一次性发送，消除逐条 JSON 帧头与 RTT 放大（实测压缩比 `0.1948×`，节省 `80.5%` 线缆字节）。

### 2.3 高阶枢纽推拉镜像与本地扇入归并器（`hub_router.py`）

针对被剥离的高阶枢纽节点，`HubPushPullRouter` 将其双向交互彻底改造为“**下行推拉镜像 + 上行本地归并**”：

- **下行扇出（Fan-out：$O(d_{\text{hub}}) \to O(M)$）**：
  - 枢纽节点发布带单调递增 `version`（对应步号）与 `content_hash` 的 `HubPost`；
  - 路由层将其序列化并 `zlib(level=3)` 压缩为一份 `wire_payload`，向每台存在受众的远端 Worker **至多传输 1 次**，存入各机内存中的只读缓存 **`LocalHubMirror`**（带版本幂等去重：`if prev.version == post.version: return`）；
  - 该机内全部受众零拷贝调用 `mirror.read_local(hub_id)` 直接读取内存，跨公网字节数彻底与粉丝数 $d_{\text{hub}}$ 脱钩。
- **上行扇入（Fan-in：上下文 $O(d_{\text{hub}}) \to O(M)$）**：
  - 当受众回复枢纽时，各 Worker 本地先执行规约，统计本机全部回复的 `total_replies`、`stance_counts`（支持/反对计数）、`mean_sentiment` 及至多 `top_samples`（2 条代表性样本），封装为紧凑结构体 **`FanInSummary`** 并 `zlib` 压缩；
  - 每台 Worker 每步仅向枢纽所在节点回传 1 份极小摘要，使枢纽的输入上下文被严格约束为 `256 + 36 * M` Token（$M=4$ 时恒定 `400` Token），杜绝海量回复引发的上下文爆炸与推理长尾排队。

### 2.4 先晋升枢纽、先容量过滤、后摊销验算的 Top-$k$ 增量重平衡（`adaptive_engine.py`）

当社会关系在推演中途发生动态改边或突然涌现新枢纽时，`IncrementalTopologyRebalancer.step_rebalance()` 按严格四阶段执行，避免全图重切的巨大停顿：

1. **阶段 1 — 动态枢纽即时晋升**：扫描全图顶点度数，凡新满足 `len(adjacency[u]) >= hub_threshold`（默认 `120`）的节点立即加入 `mirrored_hubs`，零拷贝切换为本地镜像路由。
2. **阶段 2 — 边界节点切边净减量评分**：对所有非枢纽节点统计邻居在各 Worker 上的分布 `w_deg`，计算迁往最优目标 Worker 的切边净减量 `gain = w_deg[best_w] - w_deg[wu]`，仅保留满足 `gain >= 2` 的热边界候选。
3. **阶段 3 — 容量上限与单步配额预过滤**：按 `gain` 降序遍历候选，在满足单步迁移上限（`max_migrations_per_step = 64`）与目标机负载均衡容量上限（`cap = ceil((N / M) * 1.15)`）的前提下，预先筛选出真正允许执行的迁移集合 $\Delta V_{\text{acc}}$。
4. **阶段 4 — 基于可执行集的精确摊销验算**：在副本映射 `trial_map` 上精确计算迁移 $\Delta V_{\text{acc}}$ 后的真实跨边净减少量 `actual_edges_saved`（避免两个相邻节点同时迁移导致的收益高估），验证固定预测窗口（`horizon_steps = 6`）内的预期带宽节省是否严格大于状态迁移与切换成本（`bytes_per_migrated_node = 240 B`, `switch_overhead_ms = 0.8 ms`）：
   $$\hat{L}_t \cdot \frac{\text{actual\_edges\_saved} \cdot b_{\text{edge}}}{B_{\text{WAN}}} > \frac{|\Delta V_{\text{acc}}| \cdot b_{\text{mig}}}{B_{\text{WAN}}} + T_{\text{switch}}$$
   只有严格成立时才提交迁移，确保每一步迁移均为净正收益且总耗时稳定在毫秒级。

---

## 3. 平面 2 详解：准入校准、热插拔与容错控制平面

该平面是 `ssinfra` 区别于同构内网框架的核心鲁棒性支柱，直接应对众包算力池中**“芯片/量化精度混杂导致行为漂移、恶意/故障节点混入、宿主机随时抢占算力、公网突然断线强杀”**四大现实风险。

### 3.1 6 探针行为一致性准入校验（Canary / Qualify Gate）

位于 `scheduler.py`（`default_canary_cases` / `calibrate_worker`）：

1. **全覆盖唯一探针集**：每个领域内置 6 条确定性行为边界探针（通用默认集为 `cn_01_high_risk_subsidy`、`cn_02_low_risk_no_interv`、`cn_03_mid_high_social`、`cn_04_mid_low_social`、`cn_05_inv_probe_a`、`cn_06_inv_probe_b`，其中 `05/06` 构成无关属性不变性测试对：`hobby=hiking` vs `hobby=cooking`；医保/金融/谣言领域自动切换对应领域 6 探针集）。
2. **三重强校验规则**：
   - **完整性与唯一性检验**：必须返回全部 6 条唯一 `case_id`，缺报、重复刷报或缺失合法概率分布直接拒收；
   - **动作锚点对齐检验**：核验模型分词器对动作锚点字母（如 `A/B/C`）的映射与规范模板哈希 `prompt_template_hash` 一致，拦截篡改模板或错位解码；
   - **Base-2 Jensen-Shannon 散度分级**：将节点 6 条输出分布与参考基线（优先取已注册的 Reference 硬件节点如 H100 输出，否则取确定性数学基线）逐条计算 Base-2 JSD 并求均值：
     - **`Grade A`**（`mean_jsd <= 0.02`）：高质量准入，全权重优先调度；
     - **`Grade B`**（`0.02 < mean_jsd <= 0.05`）：轻度量化误差（如消费卡 INT8），准入并标记等级；
     - **`REJECT`**（`mean_jsd > 0.05` 或违反探针/锚点约束）：状态置为 `REJECTED`，禁止拉取任何任务分片。
3. **运行期动态影子抽检**：对已入池节点在推演过程中按固定比例注入加盐影子复检，防止节点在准入阶段作弊缓存考卷、运行期切换劣质权重，触发阈值即转入 `QUARANTINED` 隔离并扣除信誉分。

### 3.2 异构节点全生命周期状态机与宿主机礼让机制

每个 Worker 在 `CoordinatorEngine` 中由 `WorkerState` 严格追踪状态流转：

```mermaid
stateDiagram-v2
    [*] --> CALIBRATING : POST /v1/workers/register
    CALIBRATING --> ACTIVE : 6探针通过 (Grade A/B)
    CALIBRATING --> REJECTED : 探针失败 / JSD>0.05 / 锚点篡改
    ACTIVE --> PAUSED : 控制台 Pause 或宿主机 GPU/NPU 忙碌礼让
    PAUSED --> ACTIVE : Resume 或宿主机恢复空闲
    ACTIVE --> DRAINING : POST /v1/workers/drain (停止新领单, 等待在途完成)
    DRAINING --> OFFLINE : POST /v1/workers/leave (优雅退池)
    ACTIVE --> OFFLINE : 进程强杀 / 心跳超时 (TTL 释放全部租约)
    ACTIVE --> QUARANTINED : 运行期影子抽检漂移超限
    OFFLINE --> CALIBRATING : 真实远端节点 Rejoin 必须重新校准
```

- **非侵入式宿主机礼让（`yield_monitor.py`）**：Worker 每轮拉取任务前自动检测两项本地条件：
  1. `is_within_active_hours(active_hours)`：检查当前墙钟时间是否位于志愿机主设置的闲时窗口（如 `22:00-08:00` 跨夜窗口）；
  2. `check_local_accelerator_busy(provider_type, util_threshold_pct=75)`：按设备类型调用 `nvidia-smi --query-gpu=utilization.gpu`（CUDA）、`npu-smi info` 解析 `AICore` 占比（华为昇腾）或 `rocm-smi --showuse`（AMD）。一旦宿主机有其他本地训练任务启动（利用率 `>= 75%`），Worker 立即暂停领单，待本机空闲后自动恢复，实现真正对机主无打扰的众包协同。

### 3.3 防脑裂围栏租约、短周期 TTL 故障恢复与慢节点推测救援

在 `CoordinatorEngine`（`scheduler.py`）中：

- **亲和优先微分区调度**：Worker 拉取任务时上报最近处理过的 `recent_shard_ids`，调度器优先将同一微分区连续分配给原 Worker，最大化复用本地 L1/L2/L3 记忆与 LLM Prefix KV-Cache，减少跨机状态冷启动。
- **单调递增围栏锁（`fencing_token`）**：每次签发 `ActiveLease` 时全局原子递增 `fencing_token` 并设定过期时间戳 `expires_at = now + lease_ttl_sec`。若某节点发生网络假死导致租约超时并被转交给另一节点，原假死节点苏醒后迟到的提交会因 `fencing_token` 过期被严格拒收（返回 **HTTP `409 Conflict`**），彻底杜绝双写脑裂。
- **短周期 TTL 自动故障回迁**：后台清扫逻辑检测 `now > lease.expires_at` 的在途租约，自动标记失效并把对应 `(shard_id, target_step)` 立即放回就绪队列由存活异构节点接管；对持续失败的毒丸分片设有死信隔离计数防止无限重试。
- **慢节点推测救援（Speculative Straggler Rescue）**：当同一步仅剩少数尾部微分区长时间未提交且存在空闲高算力 Worker 时，调度器可签发标记 `is_speculative=True` 的备份租约并发竞速，首个合法提交生效，其余自动丢弃。

### 3.4 磁盘存储布局、CRC32 WAL 与 16 叉稀疏 Merkle 零拷贝分叉（`ledger.py`）

每个模拟实验在 `<data_dir>/<sim_id>/` 下拥有独立、崩溃安全、可审计的存储目录：

```text
<data_dir>/<sim_id>/
├── spec.json                  # 统一校验后的不可变任务规范 (附 spec_hash)
├── sim_meta.json              # 实验元信息、父分支血缘与水位映射
├── HEAD                       # 64 字节最新区块哈希 (fsync + os.replace 原子替换)
├── wal/
│   └── pending_txs.wal        # 防撕裂预写日志: [4B Big-Endian Len][UTF-8 JSON][4B CRC32]
├── blocks/
│   └── block_00000000.json    # 哈希链区块头 (prev_hash, state_root, tx_root, watermark_min_step)
└── state_trie.sqlite          # SQLite WAL 模式持久化库 (4 张核心表)
```

- **SQLite 4 张核心表结构**：
  1. `trie_nodes(node_hash TEXT PRIMARY KEY, payload TEXT)`：存储 16 叉稀疏 Merkle Trie 的内部节点与叶节点，键为内容哈希，天然去重；
  2. `agent_states(agent_id, step, block_height, state_hash, state_json)`：按 `(agent_id, step)` 主键与 `(agent_id, block_height)` 复合索引记录历史状态快照；
  3. `tx_records(tx_id, block_height, shard_id, target_step, worker_id, tx_json)`：完整审计交易流水；
  4. `blobs(sha256 TEXT PRIMARY KEY, zdata BLOB)`：`zlib(level=4)` 压缩的内容寻址不可变大对象（个体画像、全局上下文），按 `SHA-256` 去重存储。
- **崩溃自愈与防撕裂机制**：每条待落盘交易先追加写入 `pending_txs.wal` 并附带 4 字节 CRC32 校验和；`Block Sequencer` 定期批量成块，更新 16 叉稀疏 Merkle 根、写入 `block_*.json` 后，通过 `fsync + 原子 os.replace` 切换 `HEAD`。若进程中途意外崩溃，重启时自动回放 `HEAD` 之后的合法 WAL 记录并截断末尾半截损坏字节。
- **毫秒级零拷贝反事实分叉（`fork_simulation`）**：研究者指定历史区块高度 `from_block_height` 与政策干预覆盖 `intervention_overlay` 后，系统读取该区块精确记录的 `watermark_min_step`（真实全局推进步水位），通过内容寻址引用与快照索引快速克隆截至该高度的有效状态，保留父实验血缘指针并生成全新 `spec.json` 与 `spec_hash`，无需重跑前序时间步。

### 3.5 网络通信协议全景（REST 控制面 + 真实长度前缀持久化 TCP 数据面）

1. **HTTP REST 控制面完整端点清单（`server.py`）**：
   - **集群观测与静态资产**：`GET /console`（白底控制台 SPA）、`GET /v1/status`（全局集群与大脑信息）、`GET /v1/chain/head`、`GET /v1/sims/{id}/metrics?verify=1`（含可选 Merkle 全链校验）、`GET /v1/sims/{id}/outbox?after_height=...`、`GET /v1/blobs/{sha256}`、`GET /results/{rel}`；
   - **任务与拓扑**：`POST /v3/multiplex/preview`（前后端一致的防抖拓扑与分层 $\Omega^*$ 预检）、`POST /v1/sims/create`、`POST /v1/sims/fork`、`POST /v1/sims/{id}/control`（幂等启停控制）；
   - **节点接入与全生命周期**：`POST /v1/workers/register`（`join_key` 鉴权）、`POST /v1/workers/calibrate`（`worker_token` 鉴权）、`POST /v1/workers/{id}/control`（`pause`/`resume`/`stop`/`hard_kill`/`rejoin`）、`POST /v1/workers/drain`、`POST /v1/workers/leave`；
   - **任务拉取与提交**：`POST /v1/tasks/pull`、`POST /v1/leases/heartbeat`、`POST /v1/tx/submit`；
   - **外部 DDD 微服务兼容网关**：`POST /v1/systemone`、`POST /v2/brain/replicas/register`、`GET /v2/brain/replicas`、`POST /v2/brain/sync_definitions`、`POST /v2/brain/sync_profiles`、`POST /v2/brain/decide_batch`。
2. **真实 OS 内核 TCP 传输与令牌桶整形层（`tcp_transport.py`）**：
   - 底层基于 `socket.AF_INET` / `socket.SOCK_STREAM` 长连接，默认启用 `TCP_NODELAY` 关闭 Nagle 延迟，二进制帧格式严格为 **`[4B Big-Endian uint32 Payload Length][Raw/Compressed Payload]`**（`_HDR = struct.Struct("!I")`）；
   - `TokenBucketPacer` 提供线程安全的出口令牌桶限速（默认突发桶 `65,536 B`）与单向传播延迟注入（`one_way_delay_s = rtt_ms / 2000.0`），确保在可控环境下忠实测量真实内核协议栈字节数、帧数与墙钟关键路径耗时。

---

## 4. 平面 3 详解：自适应一致性与异构执行平面

该平面解决的核心工程问题是：**如何在高延迟广域网中通过异步执行掩盖通信开销，却不在群体相变临界窗口破坏宏观演化真实性；同时如何让不同算力芯片与不同认知深度的智能体高效协同？**

### 4.1 无外部事件先验的 5% 影子探针 UCB 自适应有界异步 $S(t)$（`adaptive_engine.py`）

`CriticalityAdaptiveStalenessController` 严格不接受任何外部冲击时刻或事件标签输入，仅凭在线观测自适应调节步间异步窗口 $S_t \in \{0, 1, \dots, S_{\max}\}$：

1. **5% 确定性影子同步探针**：每步驱动层对固定 `5%` 的代表性影子智能体额外执行一次 $S=0$ 严格同步参照步进，测得当前异步状态与同步参照在宏观分布上的 Base-2 散度 $D_t^{\text{sh}} = \text{JSD}(\hat{P}_t^{(S)} \,\|\, \hat{P}_t^{(0)})$ 与宏观演化速率 $v_t^{\text{raw}} = |\hat{p}_t - \hat{p}_{t-1}|$。
2. **滑动窗口单位漂移统计与速率前瞻投影**：
   - 将本步影子散度按当前窗口归一化为单位步漂移 $u_t = D_t^{\text{sh}} / \max(1, S_{t-1})$，维护长度为 `window_len = 6` 的滑动窗口，计算经验均值 $\hat{\mu}_u$ 与带样本量修正项的标准误：
     $$\hat{\sigma}_u = \sqrt{\frac{\text{Var}(u)}{n_{\text{obs}}}} + \frac{0.0008}{\sqrt{N_{\text{shadow}}}}$$
   - 取近 3 步速率护栏 $v_t = \max(v_t^{\text{raw}}, \bar{v}_{t-2:t})$，对每个候选窗口 $s \in \{1,\dots,S_{\max}\}$ 计算未来 $s$ 步前瞻状态 $\tilde{p}_{t,s} = \text{clip}(\hat{p}_t + 1.5 s v_t, 0.01, 0.99)$ 及其速率风险散度 $\text{JSD}(\hat{p}_t \,\|\, \tilde{p}_{t,s})$。
3. **UCB 风险上界与可行最大窗口求解**：
   $$\text{UCB}[D_t(s)] = \max\!\Big(s(\hat{\mu}_u + z \hat{\sigma}_u),\; \text{JSD}(\hat{p}_t \,\|\, \tilde{p}_{t,s})\Big), \qquad S_t^{\text{target}} = \max\Big\{s \in \{0,\dots,S_{\max}\} : \text{UCB}[D_t(s)] \le \epsilon\Big\}$$
   （默认 $z = 1.96, \epsilon = 0.008, S_{\max} = 3$）。
4. **非对称迟滞与冷却护栏**：
   - **风险上升（$S_t^{\text{target}} < S_{t-1}$）**：立即单步直接收紧至 $S_t^{\text{target}}$，并进入冷却保持（降至 `0` 冷却 2 步，其余冷却 1 步），第一时间锁住相变拐点；
   - **系统平稳（$S_t^{\text{target}} > S_{t-1}$ 且冷却结束）**：每步至多放宽 `+1`（`min(target_s, current_s + 1)`），避免窗口剧烈震荡。

### 4.2 三层认知-算力分层调度与 System 1.5 快慢双系统执行

1. **三层认知路由**：
   - **Tier-2（慢思考核心 / 高阶枢纽）**：路由至高显存 GPU（H100 / 5090）执行深度自然语言推演（System 2），承担关键机构、媒体与意见领袖角色；
   - **Tier-1（双系统主体居民）**：路由至各类 GPU / 昇腾 NPU / 兼容推理节点执行 **System 1.5** 融合推理；
   - **Tier-0（向量化规则大众）**：路由至本地多核 CPU 执行高密度 NumPy 向量化演化，与 GPU 批次推理天然并行重叠。
2. **单卡共享基座双系统服务（`serve_yn9b_pod.py`）**：
   - 在单张 32 GB RTX 5090 内仅加载一份 `Qwen3.5-9B` 基座权重并挂载通用微调决策 LoRA（`YN-9b-Generalist-Final`）；
   - 快思考（System 1）启用 LoRA 单次前向输出动作锚点 `top_logprobs`（经 `prob_extractor.py` `logsumexp` 稳定化提取精确概率分布）；慢思考（System 2）通过 PEFT `disable_adapter()` 零复制切换回原生基座进行审慎推理，**无需额外加载第二份基座模型权重**。
3. **严格的 $N$-不变新奇度与利害门控（`evaluate_novelty_stakes_gate`, `system15_adapter.py`）**：
   - 仅依据个体局部信息触发 System 2 升级（确保群体规模 $N$ 放大时个体升级率不变）：
     - **(a) 新奇政策干预/冲击**：存在自然语言干预消息或冲击强度 `>= 0.45`；
     - **(b) 局部负面经历或邻里预警**：私域上下文存在 `recent_adverse_fact`、`peer_warning` 或习惯记录含缺药/挤兑/警告关键词；
     - **(c) 局部不确定度 × 领域利害比**：计算 System 1 分布归一化熵 $H(p^{S1}) \in [0, 1]$，结合领域利害权重（医保为预期自付额与月收入比值 `expected_oop / max(500, monthly_inc)`，金融为流动性压力与个人杠杆，舆论为恐慌指数与邻居传谣比），超过阈值 $\kappa$（默认 `0.22`）时升级 System 2，随后以 **`bayesian_s2_update()`** 在 System 1 校准先验之上执行贝叶斯对数更新，既保留慢思考语义洞察又不破坏整体概率校准性。
4. **1 亿（`100M`）向量化 Tier-0 引擎内存布局（`scale_engine.py`）**：
   - 彻底消除 Python 对象头与 JSON 序列化税，采用连续 `float32` / `bool` 数组与 500 万分块原地切片卷积：单智能体状态仅占 **`13.0 Bytes`**（立场 `4B` + L1 记忆 `4B` + L3 信念 `4B` + 枢纽归属掩码 `1B`，或按需配合阈值数组），支持 1 亿真实交互智能体在 **`1.21 GiB`** 物理内存中完成三层图交互与记忆更新。

---

## 5. 平面 4 详解：分片本地化记忆与可计算遥测平面

### 5.1 分片本地化三级冷热记忆（L1/L2/L3）与公共事件去重（`memory_engine.py`）

针对长周期（500–1000+ 步）模拟中中心 RAG 出现的锁争用、跨网检索爆炸与 Prompt 截断，`ShardLocalTieredMemory` 采用**状态随分片下沉本地 + 三级冷热分层 + 公共内容去重 + 后台线程异步预取**：

| 记忆层级 | 代码数据结构 (`_AgentTieredState`) | 单智能体字节占用 | 写入/更新机制 | 检索复杂度与 Token 贡献 |
| :--- | :--- | :---: | :--- | :--- |
| **L1 短期工作记忆** | `deque(maxlen=4)` 存储 `(step, event_id, stance_i8)` | 固定 `48 B`（4 × 12B） | 每步 $O(1)$ 滑动覆盖 | $O(1)$ 读取最近 4 步（约 `56` Token） |
| **L2 惊讶度门控事件库** | `List[Tuple[int, int, int]]`（上限 `16` 条） | `0–192 B`（蒸馏后留 Top-4 仅 `48 B`） | **惊讶度门控**（默认 $\tau=0.75$），仅写入高惊讶/突发事件，过滤约 `75%–80%` 日常噪声；满载时最早记录挤出并融合进 L3 | $O(1)$ 取 Top-3 显著锚点（约 `54` Token） |
| **L3 周期语义信念向量** | 固定 4 维浮点 `l3_belief_vec` | 固定 `32 B` | 每 `consolidate_every=20` 步将 L2 记录指数滑动蒸馏为定长信念状态并裁剪 L2 仅留绝对立场 Top-4 | 固定结构化摘要（约 `56` Token，保留全历史跨度 $H_{\text{mem}}=T$） |
| **公共事件内容去重库** | `SharedPublicEventStore`（`BLAKE2b` 8B 哈希索引） | 全网仅存 **1 份原文**，单 Agent 仅存 8B ID | 公共新闻/枢纽公告全集群内容寻址去重，每台远端 Worker 至多同步 1 次原文，提升 LLM Prefix KV-Cache 复用 | 跨网通信与存储由 $O(N)$ 降至 $O(M)$ |

- **后台异步预取流水线**：维护 `ThreadPoolExecutor(max_workers=min(4, num_workers))`，按分片并发预取下一批智能体的 L1/L2/L3 上下文，与当前批次 GPU 推理计算并行重叠，进一步隐藏 CPU 侧组装耗时。

### 5.2 可计算遥测与防操纵评测引擎（`sim_metrics.py`）

系统在微步执行、TCP 传输与记忆引擎中嵌入轻量计数器，由 `evaluate_sim_metrics(SimRunTelemetry)` 自动聚合输出：
- **分层综合复杂度 $\Omega^*$**：接收各认知层级切片列表 `List[TierComplexitySlice]`，逐层独立核算 $C_{k,t} \cdot \mathcal{H}_{k,t} \cdot \mathcal{V}_{k,t}$ 并累加，防止高阶枢纽偏斜系数跨层污染海量规则群体；
- **二维能力包络坐标**：单层恒定条件下精确满足 $X_{\text{ind}} \cdot Y_{\text{pop}} \equiv \Omega / T$；
- **严格单调有效交互效能分 $\text{EIS}^*$ 与局部性放大比 `LA`**：以同负载固定正值参考计算时间 $R$ 计算 $\text{EIS}^* = \frac{E}{C+O}\cdot\frac{R}{R+O}$，并内置 **`verify_metric_identities()`** 单元测试套件，在每次构建与评测时自动验证 5 项数学恒等式（强通信区计算提速严格加分、弱通信区计算提速严格加分、减损优化严格加分、无交互归零、$C=R$ 精确退化兼容）。

---

## 6. 交互式平台层：白底极简控制台与 CLI 工具链

- **白底极简 Web 控制台（`console_ui.py`，Vercel/Linear 视觉体系）**：单文件零构建依赖，经 `GET /console` 直出，划分为四大功能视图：
  1. **Overview & Fleet（总览与异构算力池）**：明确区分“真实远端节点 CLI 接入指南”与“本地 Demo 沙盒一键模拟”；每个节点行内直接渲染 **6 探针 JSD 微型柱图**（含 `0.02` / `0.05` 准入红线）及全生命周期操控按钮（Pause/Yield、Resume、Stop、Hard Kill、Rejoin）；断连自动显示 Stale 告警；
  2. **Task Studio（55:45 交互式多图拓扑工作台）**：可视化编辑社会圈层占比（实时校验和为 `1.00`）、多重关系图层与跨层桥接，右侧粘滞 SVG 实时联动绘制 `圈层 ↔ 图层 ↔ 桥接` 拓扑图，并经 `350 ms` 防抖请求 `/v3/multiplex/preview` 实时估算切边比与分层 $\Omega^*$；侧滑抽屉内置《社会圈层划定与多图配置参考规范》；
  3. **Experiments（实验追踪与反事实分叉）**：点击任意实验展开三联实时 SVG 曲线（单步延迟、吞吐 `ag/s`、多动作占比演化）；支持自定义分叉弹窗精确选择历史区块高度并注入政策覆盖，选中子分支自动叠绘父实验虚线参照轨迹；
  4. **Benchmarks（实测基准画廊）**：直读 `results/v3_infra_benchmark/` 中的真实 JSON 数据与全部高清图表。
- **命令行工具链（`ssinfra/cli.py`）**：支持 `server start`、`worker join`、`quick-join`（一行命令拉起异构节点入池）、`sim submit`、`sim fork` 与实时终端仪表盘状态观测。

---

## 7. 架构核心设计取舍与扩展边界总结

| 架构维度 | 当前工程选型 | 核心收益 | 已知边界与后续演进 |
| :--- | :--- | :--- | :--- |
| **节点连接方向** | Worker 主动出站拉取（HTTP + 持久 TCP） | 穿透校园网/NAT，支持随时热加入与宿主机礼让 | 大规模跨地域公网需补充 TLS 双向认证与拥塞窗口自适应 |
| **状态一致性** | 5% 影子探针 UCB 自适应 $S(t)$ | 无外部事件先验，兼顾广域网并发加速与相变拐点保护 | 面向高维多动作大模型任务可扩展至多维分布散度监控 |
| **容错与状态账本** | 单调围栏租约 + 短周期 TTL + SQLite 16 叉稀疏 Merkle | 零第三方数据库运维成本，突发失效零丢步恢复，百毫秒级分叉 | 超十万级持久化交互账本可平滑替换底层 KV 为 RocksDB / TiKV |
| **异构推理适配** | OpenAI 兼容协议 + PEFT `disable_adapter()` 共享基座 | 统一纳管 CUDA / 昇腾 NPU / ROCm / API，单卡省去第二份基座显存 | 后续需在真实昇腾 910C 物理卡上完成 `vLLM-Ascend` 实机全链路验收 |
