# `ssinfra` 基础设施（Infra）网络协议规范、安全纵深防御、权威对标 Case 与项目 Idea 规划

> **文档聚焦**：本文档**暂不展开具体社科模型细节**，先把整个项目最核心的地基——**第一部分：异构众包社会仿真基础设施（Infra）**——的网络接口协议、系统安全与防作弊机制、以及可引用的顶会/工业界权威背书 Case 全部明确落定；文末一并归档项目后续高价值 Idea 路线图（含“异质圈层认知调配与双边开放众包平台”）。

---

## 一、明确后的网络接口协议（Network & REST Protocol Spec · v0.8）

`ssinfra` 采用 **零第三方依赖纯标准库 HTTP/JSON 协议**（Header 统一携带 `X-Protocol-Version`），避免重型 RPC/K8s 绑定，使 NVIDIA CUDA、华为昇腾 ARM64、AMD ROCm、Mac 与科研实验室闲置机器都能用一条命令秒级接入。

全部 **18 个已落地接口**（源码见 [server.py](file:///e:/01_科研/ssinfra/ssinfra/coordinator/server.py) 与 [schemas.py](file:///e:/01_科研/ssinfra/ssinfra/protocol/schemas.py)）划分为 **4 个逻辑平面**：

### 1.1 算力众包数据面（Worker Compute Plane）— 节点级 `Bearer worker_token` 鉴权

| 方法与路径 | 鉴权方式 | 核心职责 | 关键字段与安全/一致性保障 |
|---|---|---|---|
| `POST /v1/workers/register` | `Bearer join_key` | 异构算力节点入网注册 | 提交 `WorkerManifest`（芯片型号、显存、精度、推理引擎、模型哈希、`yield_on_local_busy`、活跃时段）；签发独立 `worker_token` 并下发 **Canary 准入考试卷** |
| `POST /v1/workers/calibrate` | `Bearer worker_token` | 跨硬件金丝雀准入校准 | 节点返回标准题概率分布；大脑对照基准卡计算平均 JSD（`≤0.02` 授 **Grade A**，`≤0.05` 授 **Grade B**，`>0.05` **直接拒收**） |
| `POST /v1/tasks/pull` | `Bearer worker_token` | 拉取有界异步微片任务（Pull 模式） | 天然穿透内网 NAT（Worker 主动外连，无需暴露公网端口）；按 `preferred_shard_ids` 亲和调度，返回带 **`lease_id` + 单调 `fencing_token` + 内联画像** 的 `ShardLease` |
| `POST /v1/leases/heartbeat` | `Bearer worker_token` | 长任务租约续期 | 防止慢卡或大批量微片被误判宕机；若租约已过期改派，返回 **`HTTP 409`** 阻止继续做无用功 |
| `POST /v1/tx/submit` | `Bearer worker_token` | 提交决策交易进入 Mempool | 携带 `tx_id = sha256(...)`、`fencing_token`、`base_block_hash` 与概率分布；校验不通过返回 `HTTP 409`（过期僵尸包）或 **`HTTP 422 WORKER_QUARANTINED`**（异常隔离） |
| `POST /v1/workers/drain` | `Bearer worker_token` | 声明优雅排水 | 停止向该卡派发新任务，等待在手微片安全提交 |
| `POST /v1/workers/leave` | `Bearer worker_token` | 优雅退池释放租约 | 立即释放未完成租约并标记 `OFFLINE`，保障 **0 丢步、0 遗留锁** |

### 1.2 控制面与任务编排面（Control & Orchestration Plane）— 管理员 `join_key` 鉴权

| 方法与路径 | 鉴权方式 | 核心职责 | 关键工程保障 |
|---|---|---|---|
| `POST /v1/sims/create` | `Bearer join_key` | 创建社会仿真任务 | 配置规模 $N$、社区微切分粒度、有界异步窗口 $S$、干预时间轴；自动执行社区发现与微片打包 |
| `POST /v1/sims/fork` | `Bearer join_key` | **原地零拷贝政策分叉** | 指定 `parent_sim_id` 与任意历史 `from_block_height`，毫秒级（`44–223 ms`）基于 Merkle 历史根分叉平行世界 |
| `POST /v1/sims/{id}/control` | `Bearer join_key` | 生命周期控制（暂停/恢复/停止） | 支持 **`idempotency_key` 幂等键**，防止网络重试引发重复状态切换 |
| `GET /v1/status` · `GET /v1/sims/{id}/metrics` | 只读公开 / 内网 | 全网拓扑、信誉分、算力积分与步级指标 | 实时驱动云端 Web 控制台（`/`、`/console`）与自动化评测 |
| `GET /v1/scenarios` · `GET /v1/benchmarks` | 只读 | 场景插件注册表与历史压测归档 | 自动发现插件场景与实验报告 |

### 1.3 内容寻址存储与审计面（CAS & Audit Plane）

| 方法与路径 | 核心职责 | 安全与一致性机制 |
|---|---|---|
| `GET /v1/blobs/{sha256}` | 内容寻址对象拉取（CAS） | 全局上下文与画像以 `SHA-256` 哈希寻址，Worker 本地永久缓存（不可变对象，天然防篡改、省 90%+ 带宽） |
| `GET /v1/chain/head` | 查询 Merkle 状态链头区块 | 返回各仿真当前 `head_block_height`、`head_block_hash` 与链完整性校验状态 |
| `GET /v1/sims/{id}/outbox?after_height=H` | 事务型发件箱（Transactional Outbox） | 下游分析/可视化系统按区块高度游标增量拉取已确认事件，保证 **At-Least-Once + 严格有序** |
| `GET /results/{rel_path}` | 静态实验报告与图表访问 | 强制执行 `target.relative_to(results_dir)` 沙箱路径校验，阻断 `../` 目录穿越攻击（`HTTP 403`） |

### 1.4 DDD 微服务兼容网关面（External Engine Gateway）
- `POST /v1/systemone`、`POST /v2/brain/replicas/register`、`POST /v2/brain/sync_definitions`、`POST /v2/brain/sync_profiles`、`POST /v2/brain/decide_batch`、`GET /v2/brain/replicas`：直接兼容外部金融/社会引擎（如 `MAS_Engine_Microservice`）的多副本故障转移路由接口。

### 1.5 生产级网络协议加固清单（v0.8 已落地 vs v1.0 公开公网部署升级项）
- **v0.8 已全部落地**：双级 Bearer Token 隔离、`X-Protocol-Version` 版本协商、Pull-Only NAT 穿透、Fencing Token 防脑裂、Canary 准入 + Quarantine 隔离、SHA-256 内容寻址与 Merkle 链审计、CRC32 WAL 掉电恢复、路径穿越拦截、幂等控制键。
- **v1.0 面向公网开放众包时建议补齐的 4 项网络加固**：
  1. **传输加密（mTLS / HTTPS）**：在反向代理（Nginx/Caddy）或内网 WireGuard 隧道上强制 TLS 1.3，防止公网明文窃听 Token 与状态负载；
  2. **交易签名（HMAC-SHA256 / Ed25519）**：Worker 对 `DecisionTx` 签名防中间人篡改与身份冒充；
  3. **多级限流与熔断（Token Bucket + Circuit Breaker）**：按 `worker_id` 限制 `/tasks/pull` 与 `/tx/submit` QPS，防恶意节点 DDoS 打爆 CPU 大脑；
  4. **可选二进制压缩通道（HTTP/2 + zstd 或 gRPC）**：当单微片扩展至千人以上时进一步压缩 JSON 序列化与带宽开销。

---

## 二、为什么说我们的 Infra“安全、防作弊、防脑裂、抗宕机”？（六层纵深防御体系）

对外汇报或写论文讲“我们这个系统很安全、很牛逼”时，切忌空喊口号，应该用 **“威胁模型（Threat Model）→ 防御机制（Mechanism）→ 真实云端实测证据（Evidence）”** 的硬核系统论文叙事逐条击穿：

| 威胁场景（异构众包最致命的 6 大风险） | `ssinfra` 的纵深防御机制（全部已写进源码） | 云端真卡压测硬核证据 |
|---|---|---|
| **1. 僵尸节点“脑裂脏写”**<br>（某卡突然假死/断网，任务已改派给别卡，结果旧卡 30 秒后又苏醒把过期结果提交上来） | **租约 TTL + 单调递增 `Fencing Token`（栅栏令牌）**（[scheduler.py](file:///e:/01_科研/ssinfra/ssinfra/coordinator/scheduler.py)）：每次改派令牌严格 $+1$；提交时若 `tx.fencing_token < active_token`，大脑直接拒收 **`HTTP 409`**，从数学上杜绝分布式脑裂 | `1→3→4→3→2→3` 弹性压测中直接 `HARD_KILL` 强杀 `RTX 5090-B`，任务自动转派 H100，全程 **0 丢步、0 脏写、149 区块 100% 验真** |
| **2. 算力造假 / 静默错配 / 劣质量化漂移**<br>（志愿者声称跑 `YN-9b` 实则偷换小模型、漏挂 LoRA、或劣质 INT4 量化导致全盘概率失真） | **三道数值防线**：① 上岗前 **Canary 金丝雀考试**（与基准卡比对 JSD，$\le 0.02$ 才授 Grade A，超 `0.05` 拒入）；② 运行期 **合法概率单纯形强校验**（非负、和为 1、无 NaN）；③ **随机抽检 + 自动隔离（`HTTP 422 WORKER_QUARANTINED`）** | 跨代异构卡（Hopper H100 vs Blackwell RTX 5090）实测校准误差低至 **`JSD = 0.000002–0.000005`**；人工注入漏挂 LoRA 偏移卡被 **100% 拦截拒收** |
| **3. 历史结果被篡改 / 实验不可复现**<br>（论文审稿人质疑“你的仿真曲线是不是事后改的？”或换台机器跑出完全不同的结论） | **SHA-256 内容寻址 Blob + 16 叉稀疏 Merkle 哈希链 + 规范 Prompt 哈希 + 确定性 `rng_seed` 采样**（[ledger.py](file:///e:/01_科研/ssinfra/ssinfra/coordinator/ledger.py)）：任何单步单个 Agent 状态被改动都会触发整条链哈希雪崩失效 | 10,000 人全链紧凑归档仅 **`7.92 KB/人`**；累计 **`796,677` 次**真实云端决策全部 **`merkle_verified = True`**；零拷贝分叉耗时 **`44–223 ms`** |
| **4. 跨机通信爆炸与木桶效应**<br>（不同显卡速度差 2–5 倍，且社会网络全员互联拖垮公网带宽） | **社区感知微切分（Community Micro-Sharding）+ 有界异步窗口 $S=2$**：99% 强关系锁在单微片内部，快卡不必每步干等慢卡，同时窗口上界严格锁定因果滞后 | 跨机边切率从随机切分的 **`88.75%`** 压低至 **`0.67%–1.62%`**（降通信 99%）；H100+5090 有界异步提速 **`1.42×`**，宏观轨迹偏差仅 **`0.00134`** |
| **5. 宿主断电 / 进程崩溃导致账本损坏**<br>（跑了 10 小时的长程仿真突然机器断电） | **CRC32 预写日志（WAL）+ 原子区块提交**：Mempool 交易先落盘带校验和，断电撕裂尾部自动截断修复，从最近完整 Merkle 块无损续跑 | 自动化容错测试集（[test_ddd_contracts.py](file:///e:/01_科研/ssinfra/scripts/test_ddd_contracts.py) 等）验证撕裂 WAL 修复零损坏 |
| **6. 志愿者隐私与本机作业冲突**<br>（高校课题组担心“借出闲置卡会影响我白天自己炼丹”或被反控） | **Pull-Only 零开放端口架构 + `yield_on_local_busy` GPU 占用礼让 + `active_hours` 闲时窗口 + `max_requests` 配额熔断**（[yield_monitor.py](file:///e:/01_科研/ssinfra/ssinfra/worker/yield_monitor.py)） | 检测到宿主 `nvidia-smi` / `npu-smi` 忙碌时自动暂停领单礼让本机任务；无任何远程代码执行（RCE）通道，大脑只下发纯 JSON 数据 |

---

## 三、可以权威引用的顶会论文与工业界标杆 Case（直接背书我们 Infra 很牛逼！）

在论文的 *Introduction / Related Work / System Design* 中，精准引用以下 **7 个顶级系统 Case**，并且用一句话说清 **“他们解决了什么经典问题 → 在异构大模型社会仿真上遇到了什么新瓶颈 → `ssinfra` 是如何优雅超越/适配的”**，评审专家一眼就会觉得你的 Infra 功底极其扎实：

### 1. 异构志愿众包计算鼻祖：**BOINC** & **Folding@home**
- **权威引用**：
  - David P. Anderson, *"BOINC: A System for Public-Resource Computing and Storage"*, **IEEE/ACM GRID 2004**.
  - A. L. Beberg et al., *"Folding@home: Lessons from Eight Years of Volunteer Distributed Computing"*, **IEEE IPDPS 2009**.
- **怎么用来给我们背书**：
  - 它们证明了**“中央调度服务器 + 异构 Pull-Only 志愿者节点 + 信誉积分账本”**可以在公网上稳定聚合数十万台异构消费级设备；
  - **我们的核心创新突破**：经典 BOINC 靠“同一任务发 2 份比对**比特级完全一致**（Redundant Exact Replication）”来防作弊，但这套方法在异构 LLM 推理上彻底失效（Hopper H100 和 Blackwell 5090 的 BF16 Tensor Core 舍入天然存在微小浮点差异）。**`ssinfra` 用“基于概率单纯形 JSD 的金丝雀准入校准（Canary Gate）+ 基准卡随机抽检”取代比特级重复计算**，既省去 50%–100% 的冗余算力浪费，又解决了跨芯片非确定性校验难题！

### 2. 去中心化异构大模型推理标杆：**Petals (NeurIPS 2023)**
- **权威引用**：
  - Alexander Borzunov et al., *"Petals: Collaborative Inference and Fine-tuning of Large Models"*, **NeurIPS 2023 / ACL Demo**.
- **怎么用来给我们背书**：
  - Petals 开创了用异构消费卡众包运行大模型的先河，但它采用的是**单模型按层流水线切分（Pipeline Parallelism）**——每次生成 1 个 token 都要跨公网传输隐藏状态，对网络 RTT 极度敏感且单节点掉线会打断流水线。
  - **我们的差异化优势**：社会仿真的核心负载是**海量独立 Agent 的高吞吐决策**而非单个 176B 超巨模型。`ssinfra` 采用 **社区微片数据并行（Community Micro-Shard Data Parallelism）**，每张异构卡独立托管完整 8B/9B 决策模型，网络只传轻量 JSON 摘要（`0.67%` 跨片通信），单卡随时掉线秒级无缝转派，**吞吐和抗公网抖动能力比流水线架构高出 1–2 个数量级**！

### 3. 异构算力有界异步调度理论奠基：**SSP — Stale Synchronous Parallel (NeurIPS 2013)**
- **权威引用**：
  - Qirong Ho et al., *"More Effective Distributed ML via a Stale Synchronous Parallel Parameter Server"*, **NeurIPS 2013**.
- **怎么用来给我们背书**：
  - SSP 是分布式机器学习里证明“在异构慢节点存在时，允许有限陈旧度（Bounded Staleness $S$）既能打破同步木桶效应，又能提供严格收敛误差上界”的开山之作。
  - **我们的承接与拓展**：`ssinfra` 首次将 SSP 思想引入**有因果交互的社会多智能体仿真**，结合社区微切分，把有界异步窗口 $S=2$ 下的跨芯片混跑提速做到 `1.42×`，同时把宏观行为偏差严格锁死在 `0.00134`！

### 4. 分布式租约防脑裂工业级金标准：**Fencing Tokens (Martin Kleppmann, 2016)**
- **权威引用**：
  - Martin Kleppmann, *"How to do distributed locking"* (2016) & *Designing Data-Intensive Applications (DDIA)*, O'Reilly, 2017.
- **怎么用来给我们背书**：
  - Kleppmann 在分布式系统界著名地指出：单纯的超时锁（Lease TTL）无法防止 GC 停顿或网络延迟后的僵尸节点覆写状态，必须引入**单调递增的栅栏令牌（Fencing Token）**在存储层拦截过期写请求。
  - **我们的落地**：`ssinfra` 原生在 `ShardLease` 与 `DecisionTx` 协议中内置了 `fencing_token` 强校验（拦截返回 `HTTP 409`），直接达到工业级分布式存储的一致性安全水准。

### 5. 大规模图计算低通信切分标杆：**PowerGraph (OSDI 2012)** & **METIS**
- **权威引用**：
  - Joseph E. Gonzalez et al., *"PowerGraph: Distributed Graph-Parallel Computation on Natural Graphs"*, **USENIX OSDI 2012**.
  - George Karypis & Vipin Kumar, *"A Fast and High Quality Multilevel Scheme for Partitioning Irregular Graphs (METIS)"*, **SIAM J. Sci. Comput. 1998**.
- **怎么用来给我们背书**：
  - 真实社会网络服从幂律与小世界社区聚类特性，随机划分会导致近 90% 的边跨机。我们借鉴图社区切分思想，将实测跨机边切率从 `88.75%` 压缩至 **`0.67%`**，为低带宽众包网络跑万人仿真扫清了通信瓶颈。

### 6. 去中心化 AI 安全验证前沿：**VeriLLM / Decentralized Verifiable Inference (2024–2025)**
- **权威引用**：
  - *"Towards Secure and Private AI: A Framework for Decentralized Inference"*, **arXiv:2407.19401 (2024)**；以及轻量化概率抽检验证研究（如 *VeriLLM* 类公开可验证去中心化推理框架）。
- **怎么用来给我们背书**：
  - 前沿研究指出，对 9B 大模型做全量零知识证明（ZKML）会带来 $100\times$–$1000\times$ 的算力灾难，而消费级硬件又不普遍具备 GPU TEE。因此，**“轻量化准入探针 + 随机概率抽检 + 经济/信誉惩罚隔离”** 是学术界公认在可验证性与高吞吐之间最务实的帕累托最优解——这正是 `ssinfra` 已经工程化落地并实测验证的方案！

### 7. 不可篡改审计与零拷贝分叉：**Git Merkle DAG & Certificate Transparency (RFC 6962) & Transactional Outbox**
- **权威引用**：
  - B. Laurie et al., *"Certificate Transparency"*, **IETF RFC 6962**（Merkle 哈希树防篡改审计日志工业标准）；
  - Chris Richardson, *"Microservices Patterns"*（Transactional Outbox 模式，对应我们已实现的 `/v1/sims/{id}/outbox` 游标事件流）。
- **怎么用来给我们背书**：
  - 赋予社会仿真像 Git 一样的**“毫秒级零拷贝平行宇宙分叉（`44 ms`）”**能力与像区块链/证书透明日志一样的**“全历史防篡改科研审计链（`7.92 KB/人`）”**，直接回应社会科学界对大模型仿真不可复现、黑箱操作的质疑。

---

## 四、项目后续高价值 Idea 备忘归档（留待 Infra 夯实后演进）

以下是本轮头脑风暴中沉淀的高价值架构 Idea，统一归档到项目路线图中，确保好想法不丢失：

1. **【Idea #1 — 异质圈层认知调配（Heterogeneous Cognitive Styles）】**
   - 打破当前“全员统一快慢思考阈值”的假设，让每个社会圈层/个体画像携带可调的认知风格参数向量：
     - **深度审慎型（`deliberative`）**：高 S2 占比、低触发阈值、长习惯化窗口（如医生圈、机构投资者）；
     - **邻里从众型（`social_peer`）**：平时高 S1、但对邻居比例与口碑极度敏感（如老年微信群、跟风散户）；
     - **客观权威型（`objective_anchored`）**：强锚定结构化硬指标与官方权威数据（如退休储户、理性白领）。
2. **【Idea #2 — 双边开放众包平台 API（研究者可编程调参接口）】**
   - 在已建成的“供给侧（算力与模型众包）”之上，开放“需求侧（研究者编排接口）”：允许外部研究者通过纯 JSON / REST API 自由指定 `model_routing (S1/S2 搭配 + 慢思考算力预算上限)`、`cohort_cognitive_policies (各圈层快慢思考比例与从众/客观权重)` 与 `eval_suite (自动公理体检)`，零代码改动即可提交自定义社会实验。
3. **【Idea #3 — 角色层级 × 异构算力同构绑定】**
   - 把 `1%–5%` 核心 KOL / 决策节点绑定 H100 大卡 + 长记忆慢思考，将 `95%` 普通大众绑定轻量消费卡或 322M 级校准打分头（如 `YN-322m`），实现社会分工结构与异构硬件算力结构的天然同构。
4. **【Idea #4 — 危机动态“时间变焦”（Adaptive Multi-Timescale Clock）】**
   - 社会平稳期按月/季大步快跑，监测到全网恐慌/挤兑指标或慢思考唤醒率飙升时自动缩放至天/小时级精细推演，危机平息后恢复粗粒度时钟。
5. **【Idea #5 — 双层习惯记忆（硬政策不衰减 vs 软冲击快遗忘）+ 跨场景信任溢出】**
   - 区分“持续价格/创伤硬记忆”与“口号/热点软记忆”，并允许个体在医保/金融/舆情多场景间共享“制度信任度”。
6. **【Idea #6 — 共享前缀单前向候选打分头 & `YN-9b (S1) + Qwen3.5-9B (S2)` 混合闭环】**
   - 保留 `YN-9b` 的 `10⁻⁶` 跨芯片高精度与金融校准优势，同时把 3 选项独立前向改造为共享上下文 KV 前缀单次前向（提速 10×+），并在纯文本突发政策窗口自动唤醒 `Qwen3.5-9B` 对话慢思考补齐文本盲区。

---

## 五、下一阶段核心模型蓝图：面向 80% 常规任务开箱即用的「通用人类行为底座」

在 `ssinfra` 异构底座完全就绪后，平台向外部研究者提供 **“设定圈层人设配比 + 参考规模 $N$ → 一键开箱即用还原 ~80% 真实社会现状”** 的终极体验，核心技术路线为：

$$\text{通用社会智能体} \;=\; \underbrace{\text{真实人类心理与社科行为底座（权重层）}}_{\text{Psych-101 + SocSci210 + S}^2\text{-MAS 联合微调}} \;\times\; \underbrace{\text{用户自定义圈层与人设画像（上下文层）}}_{\text{年龄/收入/信任/圈层配比零样本注入}}$$

### 5.1 基于 `S²-MAS YN-9b` 的双源开源极简配比方案（`YN-9b-SocPsych`）

由于 **`YN-9b` 权重本身已经具备完整的 20 万条金融家庭决策底座**，无需重复塞入金融数据；增量微调直接聚焦两份公开高质量开源数据（建议首批原型总规模 **`50k–80k` 条**，单卡 H100 约 2–3 小时 / 4 卡 H100 约 1 小时内完成）：

| 数据成分 | 推荐配比 | 开源数据源（HF 公开可下） | 抽样与训练定位 |
|---|---:|---|---|
| **① 社科实验与人设文化（主力）** | **70%–75%** | `socratesft/SocSci210`（210 项社科实验、290 万条个体响应） | 按实验均衡封顶抽样，完整保留人口/文化/社会态度人设；重点教会模型**按人设与文化背景做群体分化及政策/舆情响应** |
| **② 基础人类心理决策（辅料）** | **25%–30%** | `marcelbinz/Psych-101`（*Nature* 2025 Centaur，Apache-2.0） | 按心理实验均衡封顶抽样；补齐**损失厌恶、风险权衡、探索-利用与有限理性**底层认知机制 |

> **防遗忘轻巧保障（免重加金融数据）**：增量微调时采用小学习率（`1e-5 ~ 2e-5`）与 1 epoch 轻量更新；训完后直接扔进 `ssinfra` 全三域五维公理套件验收——若原有金融基线出现轻微漂移，可直接对新旧两套 LoRA + Head 做 **零重训权重插值融合（LoRA Merging，如 $\alpha \cdot \Delta W_{\text{SocPsych}} + (1-\alpha)\cdot \Delta W_{\text{YN-9b}}$）**，秒级找到“金融 + 社科 + 心理”全局帕累托最优点！

### 5.2 平台用户的极简 3 步开箱范式 & 群体规模 $N$ 科学参考例

外部研究者无需自训模型，只需通过 `ssinfra` 平台配置 3 项参数即可在 ~80% 常规社会问题上开箱即用（剩余 20% 极度新奇政策由平台自带的习惯化 System 1.5 慢思考自动兜底）：
1. **设定圈层结构与人口配比**（例：城市白领 35% / 老年群体 25% / 农村居民 20% / 高杠杆散户 15% / 专业 KOL 5%，并给出各圈层人设与认知风格）；
2. **按实测 Scaling Law 选择推荐模拟规模 $N$**（直接引用 `ssinfra` 万级实测方差收敛表作为平台官方参考例）：
   - **快速机制预演 / 交互调试**：**$N = 300 \sim 500$**（已过噪声拐点，单步波动 $< 1\%$，秒级出结果）；
   - **标准政策效果与平行分叉评估**：**$N = 1,000 \sim 3,000$**（宏观标准差压至 `0.2%` 级别，政策信噪比 $\text{SNR} > 6$）；
   - **长尾弱势小圈层（如占比 5% 的极低收入群体）精细统计**：**$N = 10,000$**（弱势亚群跨种子标准差压至 `±0.41 pp`，全链存储仅 `7.92 KB/人`）；
3. **注入背景与政策冲击 → 提交异构算力池运行**，自动产出群体演化曲线、零拷贝反事实对照与五维公理体检报告。
