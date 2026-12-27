# `ssinfra v3` 面向大规模社会模拟的众包异构算力基础设施：通用可计算评测基准与第三版架构升级技术报告

> **版本标识**：第三版实验与技术总报告（`ssinfra v3.0`）  
> **生成日期**：2026-12-11  
> **实验硬件**：本地向量化极限基准机（CPU Multi-Core，10K→10M 规模） + 商汤 SenseCore 云端 `2× NVIDIA RTX 5090 32GB`（挂载最终冠军双系统模型 `YN-9b-Generalist-Final` 快思考 + 原生未微调 `Qwen3.5-9B` 慢思考，实测完成后已全部停机释放）  
> **数据归档路径**：[v3_infra_benchmark/](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/results/v3_infra_benchmark/)

---

## 摘要与核心结论

在大规模多智能体社会模拟（Social Simulation）走向**千万级群体规模**与**长周期演化**的过程中，传统分布式推理/算力调度平台（如面向无状态请求的 Ray / vLLM / Vast.ai）会系统性撞上三类社会模拟原生瓶颈：**多圈层社交图交叉切分失效、幂律超级大 V 引发的写扩散与扇入排队风暴、以及长周期记忆检索与上下文膨胀导致的 I/O 与显存墙**。

本第三版工作（`ssinfra v3`）完成了从**“评测标准先行”**到**“痛点驱动架构升级”**再到**“本地 10M 规模极限 + 云端真实多 GPU 双系统全量验证”**的完整闭环：

1. **提出一套模型无关、零主观权重、全领域可复现的 Social-Sim Infra 评测指标体系**：
   - **指标一：社会模拟综合复杂度标尺 $\Omega$ 与 2D 能力包络面**（精确因子分解 $X_{\text{ind}} \times Y_{\text{pop}} = \Omega / T$），首次以统一物理量纲（`SimFLOPs`）囊括个体认知算力（规则与 LLM Token/Tool-calling）、横向多图与大 V 幂律偏斜耦合（$\phi_{\text{hub}} = \mathbb{E}[d^2]/(\mathbb{E}[d])^2$）及纵向长周期记忆回溯跨度（$H_{\text{mem}}$）。
   - **指标二：有效交互算力效能分 $\text{EIS} = B_{\text{soc}} \times \eta_{\text{eff}}$**，将**横向社交交流带宽（`S-TEPS` / `Mbps`）**与**算力有效留存率（$1 - \text{Infra 折损比}$）**融合为单一防作弊核心分，同步惩罚“无交流假并行”与“强交流高折损”。
2. **完成三大核心架构升级与向量化扩展引擎**：
   - **多图声明协议（Multiplex DSL）+ 加权折叠协同切分 + 批量压缩信封**（线缆体积压缩 `0.195×`）；
   - **超级大 V 自动剥离（Hybrid Edge-Cut + Vertex-Cut）+ 推拉混合本地镜像（`LocalHubMirror`）+ 扇入本地归并（`LocalFanInReducer`）**，跨公网广播流量从 $O(d_{\text{hub}})$ 降至 $O(M)$；
   - **分片本地化三级冷热记忆（L1 环形热缓存 / L2 惊讶度门控温索引 / L3 语义信念蒸馏）+ 公共事件内容寻址去重（`SharedPublicEventStore`）+ CPU 异步预取流水线**；
   - **向量化 CSR Tier-0 规模引擎**，内存密度压缩至 `17.0 Bytes/Agent`，实现 `1,000 万（10M）` 真实交互 Agent 秒级推进。
3. **关键实测结果总览（全部数据 100% 实跑落盘）**：
   - **受控渐进消融（`N=3,200`, 3 层多图 + 8 超级大 V + 60 步记忆, 100 Mbps 公网）**：相对 `v2` 单图静态基线，跨公网物理流量从 `667.59 MB` 压至 `18.08 MB`（**降 `36.9×`**，局部性放大比 **`15.2×`**），算力有效留存率 $\eta_{\text{eff}}$ 从 **`19.4%` 跃升至 `81.7%`**，核心效能分 $\text{EIS}$ 从 `3,752.5` 飙升至 **`84,855.9 eff-edges/s`（提升 `22.6×`）**；
   - **超级大 V 幂律风暴压测（$\phi_{\text{hub}}: 1.0 \to 14.6$）**：大 V 跨公网流量从 `37.87 MB` 压至恒定 `0.058 MB`（**降 `651.2×`**），$\text{EIS}$ 增益随大 V 偏斜度单调扩大至 **`12.20×`**；
   - **500 步长周期记忆压测（`N=1,600`, $T=1 \to 500$）**：第 500 步单步记忆 I/O 从 `266.74 ms` 降至 **`7.19 ms`（提速 `37.1×`）**，总存储从 `110.46 MB` 降至 **`0.249 MB`（降 `443.6×`）**，Prompt 记忆 Token 稳定在 $O(1)$ 恒定 **`166.0`**（对比 `v2` 线性触顶 `2,048`），累计记忆跨网流量降 **`40,924×`**；
   - **1,000 万（10M）交互 Agent 极限扩展测试**：实测达成 **`3,110,536 AEPS`**、**`34,835,492 S-TEPS`**、`17.0 B/Agent`，$\text{EIS}$ 相对 `v2` 提升 **`4,811.8×`**；
   - **商汤 `2× RTX 5090` 真实云端 GPU 双系统实测**：纯 9B LLM 场景（`N=320`, 3 层多图 + 大 V）下 `v3` 将跨网流量压降 **`25.97×`**、内存占用降 **`5.59×`**，消除 `v2` 随步数增长的 GPU Prefill 变慢现象（步耗稳定在 `14.60s`）；进一步开启 **3-Tier 混合社会（`100,324 Agents` = 4 个慢思考大 V + 320 个快慢 9B 核心 + 100,000 向量化背景人群）**，在仅 2 张 5090 上实现 $\eta_{\text{eff}} = \mathbf{99.36\%}$、局部性放大 **`87.91×`**、$\text{EIS} = \mathbf{69,754.8\text{ eff-edges/s}}$、$\Omega = \mathbf{1.565 \times 10^{18}\text{ SimFLOPs}}$。

---

## 1. 社会模拟 Infra 通用可计算评测基准（$\Omega$ 与 $\text{EIS}$）

为了解决当前社会模拟领域“拿无交互规则百万规模对比高交互大模型千人规模”的不可比乱象，我们提出两项**完全模型无关、严格可计算、零人为拍脑袋超参数**的基础设施基准指标，代码实现归档于 [sim_metrics.py](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/ssinfra/eval/sim_metrics.py)。

### 1.1 指标一：社会模拟综合复杂度标尺 $\Omega$ 与 2D 能力包络面

设一次社会模拟实验包含 $N$ 个智能体、连续推进 $T$ 个时间步，运行在 $G$ 层互联社交图上。第 $i$ 个智能体在第 $t$ 步的个体认知计算量 $C_{i,t}$（单位：`FLOPs`）统一定义为：

$$
C_{i,t} = C_{\text{rule}}(i) + 2 P_{M_i} \cdot \Big(L_{\text{in}}(i,t) + L_{\text{mem}}(i,t) + L_{\text{out}}(i,t) + L_{\text{tool}}(i,t)\Big)
$$

其中 $P_{M_i}$ 为模型参数量（如 `YN-9b` / `Qwen3.5-9B` 为 $9 \times 10^9$），$L_{\text{in}}, L_{\text{mem}}, L_{\text{out}}, L_{\text{tool}}$ 分别为环境上下文、检索记忆、推理生成与工具调用的真实 Token 数；对于极简规则/Yes-No 智能体，$P_{M_i}=0$，直接以真实 ALU 指令操作数 $C_{\text{rule}}(i)$ 计量。

在此基础上，定义**社会模拟综合复杂度 $\Omega$**（单位：`SimFLOPs`）：

$$
\Omega = \underbrace{\left(\sum_{t=1}^{T}\sum_{i=1}^{N} C_{i,t}\right)}_{\text{总认知计算规模 } W_{\text{comp}}} \;\times\; \underbrace{\Big(1 + \log_2\!\big(1 + \bar{d}_{\text{act}} \cdot \phi_{\text{hub}}\big)\Big)}_{\text{横向多图与大V耦合因子 } \mathcal{H}_{\text{soc}} \ge 1} \;\times\; \underbrace{\Big(1 + \log_2\!\big(1 + H_{\text{mem}}\big)\Big)}_{\text{纵向长周期记忆耦合因子 } \mathcal{V}_{\text{mem}} \ge 1}
$$

其中关键物理量定义如下：
- **平均活跃交互度 $\bar{d}_{\text{act}}$**：每步每个智能体在全部图与跨图桥接上实际收发交互消息的平均边数；
- **零超参数超级大 V 偏斜度 $\phi_{\text{hub}}$**：直接借用复杂网络传播理论的二阶矩与一阶矩平方比：
  $$
  \phi_{\text{hub}} = \frac{\mathbb{E}[d^2]}{\big(\mathbb{E}[d]\big)^2} = 1 + \frac{\text{Var}(d)}{\big(\mathbb{E}[d]\big)^2} = 1 + \text{CV}^2(d) \ge 1
  $$
  当所有节点度完全均匀（无大 V）时 $\phi_{\text{hub}} = 1$；一旦网络呈强幂律分布、存在头部大 V 时，$\phi_{\text{hub}}$ 自动陡增，客观量化大 V 扇出/扇入对 Infra 造成的拓扑调度压力；
- **有效记忆回溯跨度 $H_{\text{mem}}$**：智能体决策可访问并影响当前行为的历史时间跨度（无记忆马尔可夫模型 $H_{\text{mem}}=0$，长周期全息记忆或 L3 蒸馏记忆 $H_{\text{mem}}=T$）。

#### 理论性质 1：严格退化性与 2D 能力包络面精确分解
1. **无交互无记忆退化**：当 $\bar{d}_{\text{act}} = 0$ 且 $H_{\text{mem}} = 0$ 时，$\mathcal{H}_{\text{soc}} = \mathcal{V}_{\text{mem}} = 1$，$\Omega$ 严格退化为经典并行计算量 $\sum C_{i,t}$，量纲绝对自洽。
2. **2D 能力包络面精确因子分解**：记单步平均个体认知算力 $\bar{C} = \frac{1}{NT}\sum_{t,i} C_{i,t}$，定义两个正交坐标轴：
   $$
   X_{\text{ind}} = \bar{C} \cdot \mathcal{V}_{\text{mem}} \quad (\text{单 Agent 认知} \times \text{记忆深度}), \qquad Y_{\text{pop}} = N \cdot \mathcal{H}_{\text{soc}} \quad (\text{交互群体规模} \times \text{多图大V耦合})
   $$
   恒有精确恒等式 $X_{\text{ind}} \cdot Y_{\text{pop}} = \Omega / T$。因此，在双对数坐标系（$\log X_{\text{ind}}$ vs $\log Y_{\text{pop}}$）上，**等复杂度轮廓线严格为斜率 $-1$ 的直线**，不同 Infra 平台可直接在二维平面上绘制各自的能力前沿（Capability Frontier），直观区分“极简规则 × 亿级规模（左上 Comm-Bound 区）”、“重型 LLM × 小规模（右下 Compute-Bound 区）”与“混合异构社会突破区”。

---

### 1.2 指标二：有效交互算力效能分 $\text{EIS}$

为防止系统通过“削减 Agent 间交流”骗取高 GPU 利用率，或通过“硬堆大通信图”忽略基础设施严重卡顿，我们将**横向社交交流带宽 $B_{\text{soc}}$** 与 **算力有效留存率 $\eta_{\text{eff}}$** 乘积融合为单一主评分：

$$
\eta_{\text{eff}} = \frac{T_{\text{think}}}{T_{\text{wall}}} = 1 - \underbrace{\frac{T_{\text{comm}} + T_{\text{sync}} + T_{\text{mem\_io}} + T_{\text{sched}} + T_{\text{fault}}}{T_{\text{wall}}}}_{\text{Infra 总折损比 } \eta_{\text{loss}}} \in (0, 1]
$$

$$
B_{\text{soc}}^{\text{edge}} = \frac{\sum_{t=1}^{T} |E_{\text{delivered}}(t)|}{T_{\text{wall}}} \;\; (\text{S-TEPS}), \qquad B_{\text{soc}}^{\text{bw}} = \frac{8 \cdot \text{LogicalSocialBytes}}{T_{\text{wall}} \cdot 10^6} \;\; (\text{Mbps})
$$

$$
\text{EIS}_{\text{edge}} = B_{\text{soc}}^{\text{edge}} \times \eta_{\text{eff}}, \qquad \text{EIS}_{\text{bw}} = B_{\text{soc}}^{\text{bw}} \times \eta_{\text{eff}}
$$

并配套输出**局部性放大比（Locality Amplification）**：$\text{LA} = \frac{\text{LogicalSocialBytes}}{\text{PhysicalCrossNodeBytes}}$，直接度量图切分、大 V 镜像与压缩信封将多少逻辑社交信息“消化”在了机器本地。

#### 理论性质 2：天然防作弊机制（已在 `verify_metric_identities()` 通过数值验证）
- **砍交流作弊**：若关闭 Agent 间交互（$|E_{\text{delivered}}|=0$），尽管 $\eta_{\text{eff}} \to 1$，但 $B_{\text{soc}}=0 \implies \text{EIS} \equiv 0$；
- **硬堆交互忽视 Infra 优化**：若直接跑高密度多图/大 V 但不做切分与本地记忆，跨公网通信和同步排队导致 $\eta_{\text{eff}} \ll 1$，$\text{EIS}$ 同样坍塌；
- **唯有同时保持“高强度真实社交交互”与“极低 Infra 折损”的架构才能拿下高 $\text{EIS}$ 分数。**

---

## 2. `ssinfra v3` 总体架构与三大核心升级原理

在用 $\Omega$ 与 $\text{EIS}$ 对 `v2` 进行实测诊断后（见第 3.1 节），我们针对暴露出的三大瓶颈对系统实施了架构级升级。总体四层架构如下图所示：

![图 1  ssinfra v3 面向大规模社会模拟的众包异构算力基础设施总体架构](C:/Users/guojiamei/.gemini/antigravity/brain/2b1ced93-a864-4396-83c2-7047cbeba153/fig_v3_1_architecture_overview.png)

### 2.1 端到端内部执行数据流与状态流转逻辑

在单个仿真时间步 $t \to t+1$ 内，中心协调器（Coordinator）与各异构 Worker 节点按以下四阶段闭环协作：

```mermaid
flowchart LR
    DSL["1. Multiplex DSL\n多图与跨图桥接声明"] --> FOLD["2. 加权折叠协同切图\nw(u,v)=Σ f_g·b_g + Hub剥离"]
    FOLD --> DIST["3. 微分区派发\nBatched Compressed Envelope"]
    DIST --> HUB["4A. 超级大V VIP通道\n1份发布 -> O(M) LocalHubMirror"]
    DIST --> MEM["4B. 分片本地三级记忆\nL1热/L2惊讶门控/L3蒸馏 + 事件去重"]
    HUB --> EXEC["5. 异构分层执行引擎\nTier-2慢思考 / Tier-1快思考 / Tier-0向量化"]
    MEM -->|"CPU异步预取隐藏I/O"| EXEC
    EXEC --> REDUCE["6. LocalFanInReducer\n大V扇入本地归并 + 跨图信封回传"]
    REDUCE --> LEDGER["7. 16叉稀疏Merkle账本\nCRC32 WAL + 零拷贝分叉 + Ω/EIS遥测"]
```

---

### 2.2 架构升级一：用户自定义多图声明协议与加权折叠协同切分

- **源码模块**：[multiplex.py](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/ssinfra/coordinator/multiplex.py)
- **痛点根源**：真实社会模拟由多张相互叠加的关系网络组成（例如私域家庭/亲友小世界图 + 职场/专业行业图 + 公域大 V 媒体图，且存在跨图信息溢出）。`v2` 仅针对单层图执行静态社区发现，导致其余图层的边与跨图桥接边大量跨越公网边界（`weighted_cut_ratio` 高达 `49.4%`）。
- **方法与原理**：
  1. **声明式多图 DSL（`MultiplexGraphSpec`）**：用户只需以极简 JSON/Python 结构声明若干 `GraphLayerSpec`（指定拓扑类型 `community_small_world` / `scale_free_hub` / `spatial_grid` / `custom`、交互频率 $f_g$、单消息载荷 $b_g$）和 `InterGraphBridgeSpec`（声明图间桥接类型 `role_bridge` / `broadcast_channel`、桥接比例与信号衰减），系统自动实例化并构建全网拓扑；
  2. **通信加权折叠切分（Weighted Multiplex Folding）**：切分前将全部 $G$ 张图层与跨图桥接按预期每步通信字节权重折叠为一张联合加权通信图：
     $$
     w(u, v) = \sum_{g=1}^{G} f_g \cdot b_g \cdot \mathbb{I}\big[(u, v) \in E_g\big] + \sum_{k=1}^{K} f^{\text{br}}_k \cdot b^{\text{br}}_k \cdot \mathbb{I}\big[(u, v) \in E^{\text{br}}_k\big]
     $$
     随后在剥离超级大 V 后的非 Hub 子图上运行**加权标签传播（Weighted Label Propagation）+ 负载均衡装箱**，将高频、重消息的紧密圈层优先锁入同一物理 Worker 机器内部，把低频弱桥接留给跨机公网；
  3. **跨图压缩信封（Batched Cross-Graph Envelope）**：跨机消息不再按单条 HTTP/JSON 独立发送，而是按微步聚合为批量二进制信封并以 `zlib (level=3)` 压缩发送。在真实异构随机消息样本上实测线缆体积从 `49,627 B` 压缩至 `9,668 B`（**压缩比 `0.195×`，节省 `80.5%` 线缆开销**）。

---

### 2.3 架构升级二：超级大 V 剥离与推拉混合镜像路由

- **源码模块**：[hub_router.py](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/ssinfra/coordinator/hub_router.py)
- **痛点根源**：无标度社会网络中，不足 `0.5%` 的头部大 V（机构/网红/央行）连着全网 `20%–50%` 的粉丝。采用传统点切分 + `Push` 推送时，大 V 每发 1 条帖子就必须跨越公网复制 $O(d_{\text{hub}})$ 份发给远端粉丝，且粉丝同时回复产生的 $O(d_{\text{hub}})$ 扇入会瞬间撑爆大 V 节点的 Prompt 上下文和推理队列。
- **方法与原理（Hybrid Edge-Cut + Vertex-Cut）**：
  1. **自动 Hub 检测与剥离**：切图阶段自动检测度数超过自适应阈值 $\theta_{\text{hub}} = \max(64, \mu_d + 4\sigma_d)$ 的超级大 V 节点，将其从普通社区 Edge-Cut 中剥离，改为类似图计算 PowerGraph 的 **Vertex-Cut 镜像**；
  2. **推拉混合广播（Push–Pull Hybrid Broadcast）**：普通节点圈层内交互继续走低延迟本地 `Push`；超级大 V 发言仅向全局镜像通道写入 **1 份带版本号的压缩消息**，全集群 $M$ 台远端 Worker 机器**每机至多拉取 1 次**写入本地只读 `LocalHubMirror`，该机器内成千上万名粉丝全部走零拷贝本地内存读取——**将跨公网广播复杂度从 $O(d_{\text{hub}})$ 数学降阶至 $O(M)$**；
  3. **扇入本地归并（`LocalFanInReducer`）与 VIP 通道隔离**：当海量粉丝回复/冲击大 V 时，各 Worker 先在本地将本机所有回复归并成极小的 `FanInSummary`（立场频次分布 + 情感均值 + Top-2 代表观点），每机仅回传 1 份压缩摘要给大 V，将大 V 上下文严格锁在 $O(M)$ 有界范围（本实验恒定 `400` Token，对比 `v2` 暴涨至 `15,616–16,384` Token），彻底根除大 V 拖尾卡顿。

---

### 2.4 架构升级三：长周期分片本地化三级记忆与公共事件去重

- **源码模块**：[memory_engine.py](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/ssinfra/worker/memory_engine.py)
- **痛点根源**：在几百至上千步的长周期社会模拟中，传统中心化向量库（Central RAG）面临三大硬伤：① 所有 Worker 跨网争抢中心存储锁；② 同一条大 V 公告/新闻冲击被重复复制存进 $N$ 个 Agent 私有记忆里；③ 历史记录与 Prompt 上下文随步数 $t$ 线性膨胀，导致后期单步检索 I/O 与 LLM Prefill 耗时双双崩溃。
- **方法与原理**：
  1. **记忆随分片本地化下沉（Shard-Local Co-Location）**：每个 Agent 的记忆直接与所属微分区绑定驻留在 Worker 本地内存中，正常推演 **99%+ 的记忆读写零跨网 I/O**；仅当节点故障迁移分片时通过 Merkle 增量块按需同步；
  2. **三级冷热分层（L1 / L2 / L3）**：
     - **L1 工作记忆（热）**：定长环形缓冲（`maxlen=4`），$O(1)$ 写入与读取；
     - **L2 惊讶度门控事件记忆（温）**：仅当外部刺激/情绪惊讶度 $\ge \tau$（默认 `0.75`）时写入 `12-byte` 紧凑元组，自动过滤约 `75%–80%` 重复日常噪声；
     - **L3 周期语义信念蒸馏（冷）**：每隔 $M=20$ 步将旧 L2 记忆蒸馏吸收进定长 4 维结构化信念向量并仅保留 Top-4 显著锚点——既保持全历史回溯跨度 $H_{\text{mem}} = T$，又保证单步 Prompt 记忆长度永远 **$O(1)$ 有界（约 `166` Token）**；
  3. **公共事件内容寻址去重（`SharedPublicEventStore`）**：采用 `BLAKE2b` 哈希去重，大 V 广播与全局事件全系统只存 **1 份原文**，各 Agent 私有记忆仅保存 `8-byte EventID + 1-byte Int8 态度值`，同时大幅提升大模型推理时的 Prefix KV-Cache 复用；
  4. **异步 CPU 预取流水线**：借助线程池将下一批次的记忆检索与当前批次的 GPU 计算重叠隐藏。

---

### 2.5 向量化 Tier-0 规模引擎（支撑千万级极限与 3-Tier 混合社会）

- **源码模块**：[scale_engine.py](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/ssinfra/engine/scale_engine.py)
- 针对纯 Python 对象字典跑上百万 Agent 时的内存与序列化税率瓶颈，构建了基于 NumPy 连续 `float32` 数组的向量化多图 + 大 V 镜像 + L1/L3 信念更新引擎：单 Agent 峰值状态内存仅 **`17.0 Bytes`**（`1,000 万` Agent 仅占 `170 MB` 内存），既可独立冲击 **10M+ 规模极限轴**，又可与云端 GPU 池通过 `LocalHubMirror` 实时耦合，构成 **Tier-2（慢思考大 V）+ Tier-1（快思考核心群体）+ Tier-0（十万~千万级向量化大众）** 三层混合社会仿真架构。

---

## 3. 第三版（`v3`）系统性实测实验结果

所有实验均由可复现脚本直接跑出并保存原始 JSON 账本。

### 3.1 实验零：新指标对既有 `v2` 云端实跑基线的诊断测评

首先使用新定义的 $\Omega$ 与 $\text{EIS}$ 指标对 `v2` 在商汤 `4× RTX 5090` 上实测完成的三大场景（[v2_existing_gpu_metrics.json](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/results/v3_infra_benchmark/v2_existing_gpu_metrics.json)）进行基线打分：

| `v2` 场景（4× RTX 5090） | 规模 $N \times T$ | 图层数 / $\phi_{\text{hub}}$ / $H_{\text{mem}}$ | 墙钟耗时 | 综合复杂度 $\Omega$ (`SimFLOPs`) | 有效留存率 $\eta_{\text{eff}}$ | `S-TEPS` | 有效交互分 $\text{EIS}_{\text{edge}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `med_jev_care`（医保） | `600 × 12` | `1 层 / 1.08 / 1 步` | `363.0 s` | `6.372 × 10^{17}` | `0.778` | `130.9` | **`101.8`** |
| `info_cascade`（舆情） | `600 × 12` | `1 层 / 1.08 / 1 步` | `242.5 s` | `6.372 × 10^{17}` | `0.779` | `196.0` | **`152.7`** |
| `fin_market_run`（金融） | `600 × 12` | `1 层 / 1.08 / 1 步` | `250.7 s` | `6.372 × 10^{17}` | `0.779` | `189.6` | **`147.6`** |

> [!NOTE]
> **基线诊断结论**：`v2` 在单层均匀小图（$\phi_{\text{hub}}=1.08, H_{\text{mem}}=1$）上表现尚可（$\eta_{\text{eff}} \approx 78\%$），但一旦进入真实复杂社会负载（多图交叉 + 幂律大 V + 长周期记忆），下方实验一表明 `v2` 的 $\eta_{\text{eff}}$ 会直接暴跌至 **`19.4%`**，80% 以上的时间被跨公网通信、大 V 排队与中心记忆 I/O 吞噬。

---

### 3.2 实验一：三层多图 + 超级大 V + 60 步记忆受控渐进消融（`v0` → `v2` → `v3`）

在完全相同的 3 层互联社会图（`N = 3,200`, `36,611` 条静态边, `8` 个超级大 V 各连 `25%` 人群, $\max d = 825$, $\phi_{\text{hub}} = 4.051$, `2` 条跨图桥接, `T = 60` 步, `4` Worker 跨 `100 Mbps` 公网）上逐项开启升级模块（原始数据：[v3_ablation_and_scale_results.json](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/results/v3_infra_benchmark/v3_ablation_and_scale_results.json)）：

| 架构版本 | 墙钟耗时 (`s`) | 60 步跨公网流量 (`MB`) | 局部性放大 `LA` | 加权切边比 $\gamma_{\text{cut}}$ | 有效留存率 $\eta_{\text{eff}}$ | `S-TEPS` (`edges/s`) | **核心分 $\text{EIS}_{\text{edge}}$** | 相对 `v2` 提升 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0` 随机切分基线** | `95.14` | `742.25` | `0.37×` | `0.7468` | `18.16%` | `18,078.1` | `3,283.5` | `0.88×` |
| **`v2` 单图静态社区切分** | `89.01` | `667.59` | `0.41×` | `0.4939` | `19.42%` | `19,327.7` | `3,752.5` | `1.00×` (基线) |
| **`v3-Step1` +多图折叠+压缩信封** | `77.31` | `542.55` | `0.50×` | `0.3439` | `22.35%` | `22,251.5` | `4,973.9` | `1.33×` |
| **`v3-Step2` +大V推拉镜像+归并** | `60.81` | `478.54` | `0.57×` | `0.3197` | `28.42%` | `28,290.1` | `8,039.8` | `2.14×` |
| **`v3-Full` +本地三级记忆+去重预取** | **`16.56`** | **`18.08`** | **`15.15×`** | **`0.3197`** | **`81.69%`** | **`103,873.0`** | **`84,855.9`** | **`22.61×` 🚀** |

![图 2  ssinfra v0 / v2 / v3 渐进式消融与折损分解](C:/Users/guojiamei/.gemini/antigravity/brain/2b1ced93-a864-4396-83c2-7047cbeba153/fig_v3_2_ablation_and_overhead.png)

> [!IMPORTANT]
> **系统级关键洞察（阿姆达尔木桶效应验证）**：从 `v2` 到 `v3-Step2`，即便切边比已大幅下降、大 V 同步等待从 `11.81 s` 骤降至 `0.72 s`（降 `16.4×`），但中心记忆读写产生的 `450+ MB` 跨网流量仍霸占 `66.1%` 的墙钟时间；直到 `v3-Full` 将记忆本地化并去重后，总跨网流量断崖式跌至 `18.08 MB`（**降 `36.9×`**），$\eta_{\text{eff}}$ 才从 `28.4%` 飙升至 **`81.7%`**，一举撬动 **`22.6×` 的 $\text{EIS}$ 飞跃**。这严格证明了三大升级模块缺一不可的协同闭环。

---

### 3.3 实验二：超级大 V 幂律风暴压测（$\phi_{\text{hub}}$ 扫描）与 实验三：500 步长周期记忆压测

#### （1）超级大 V 风暴扫描（`N = 5,000`, `4` Workers, 粉丝覆盖率 `0% → 50%`）

| 大 V 粉丝比例 $r$ | 幂律偏斜度 $\phi_{\text{hub}}$ | 最大度 $d_{\max}$ | `v2` 大 V 跨网流量 (`MB`) | `v3` 大 V 跨网流量 (`MB`) | 大 V 流量压缩比 | `v2` / `v3` 大 V 上下文 Token | `v2` → `v3` $\eta_{\text{eff}}$ | **$\text{EIS}$ 增益倍数** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` (均匀) | `1.0` | `20` | `0.00` | `0.0000` | `1.0×` | `0 / 0` | `0.292 → 0.602` | `4.24×` |
| `0.05` | `1.3` | `265` | `3.81` | `0.0578` | **`65.9×`** | `736 → 400` | `0.270 → 0.595` | `4.85×` |
| `0.15` | `3.0` | `767` | `11.24` | `0.0580` | **`193.8×`** | `1,696 → 400` | `0.239 → 0.596` | `6.24×` |
| `0.30` | `7.3` | `1,520` | `22.70` | `0.0582` | **`389.9×`** | `3,136 → 400` | `0.203 → 0.593` | `8.50×` |
| `0.50` (极强幂律) | **`14.6`** | **`2,519`** | `37.87` | **`0.0582`** | **`651.2×`** | `5,056 → 400` | `0.170 → 0.593` | **`12.20×`** |

#### （2）500 步长周期记忆扩展性（`N = 1,600`, `4` Workers, $T = 1 \to 500$ 步）

| 仿真步数 $t$ | `v2` 单步记忆 I/O (`ms`) | `v3` 单步记忆 I/O (`ms`) | `v2` 总存储 (`MB`) | `v3` 总存储 (`MB`) | `v2` Prompt 记忆 Token | `v3` Prompt 记忆 Token | `v2` 累计记忆跨网 (`MB`) | `v3` 累计记忆跨网 (`MB`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `t = 1` | `2.55` | `2.62` | `0.22` | `0.127` | `66.0` | `74.8` | `0.6` | `0.000` |
| `t = 50` | `27.90` | `2.36` | `10.97` | `0.253` | `948.0` | `166.0` | `165.7` | `0.014` |
| `t = 100` | `55.51` | `9.41` | `21.96` | `0.206` | `1,848.0` | `166.0` | `606.1` | `0.027` |
| `t = 300` | `132.37` | `6.86` | `66.21` | `0.228` | `2,048.0` (爆顶) | `166.0` | `3,144.1` | `0.083` |
| **`t = 500`** | **`266.74`** | **`7.19` (`37.1×`↓)** | **`110.46`** | **`0.249` (`443.6×`↓)** | **`2,048.0`** | **`166.0` ($O(1)$)** | **`5,688.4`** | **`0.139` (`40,924×`↓)** |

![图 3  超级大V 幂律风暴专项测试 与 500步长周期记忆稳定性验证](C:/Users/guojiamei/.gemini/antigravity/brain/2b1ced93-a864-4396-83c2-7047cbeba153/fig_v3_3_hub_storm_and_500step_memory.png)

---

### 3.4 实验四：1,000 万（10M）真实交互 Agent 向量化极限压测（Tier-0 上界轴）

在 `4` 分区、3 层多图 + 8 个超级大 V（每大 V 覆盖 `15%` 全网人口，10M 规模下单个大 V 拥有 **`1,498,990` 名粉丝**，$\phi_{\text{hub}} = \mathbf{11,693.2}$）+ L1/L3 滚动信念记忆下，实测 `10K → 10M` 扩展表现：

| 规模 $N$ | $\phi_{\text{hub}}$ | `v3` `AEPS` (`agent-steps/s`) | `v3` `S-TEPS` (`edges/s`) | 内存密度 (`B/Agent`) | 跨网流量 (`v2` → `v3`, `MB`) | 局部性放大 `LA` | `v2` $\text{EIS}$ | **`v3` $\text{EIS}$** | `v3/v2` $\text{EIS}$ 提升 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `10,000` | `13.2` | `1,787,646` | `20,075,981` | `17.0` | `24.85 → 0.37` | `92.1×` | `123` | **`195,988`** | `1,599.8×` |
| `100,000` | `118.2` | `2,954,950` | `33,124,759` | `17.0` | `248.5 → 3.71` | `92.1×` | `51` | **`256,519`** | `5,003.3×` |
| `1,000,000` | `1,170.7` | `3,114,864` | `34,884,753` | `17.0` | `2,485 → 37.1` | `92.1×` | `167` | **`679,193`** | `4,056.8×` |
| **`10,000,000`** | **`11,693.2`** | **`3,110,536`** | **`34,835,492`** | **`17.0`** | **`12,425.7 → 185.6`** | **`92.1×`** | `194` | **`934,397`** | **`4,811.8×`** |

> [!TIP]
> **Sim-Roofline 实证发现**：在 `1,000 万` 极简规则 Agent 规模下，纯向量化计算仅耗 `0.43 s`（5 步），而即便经过 `v3` `92.1×` 局部性放大压缩后，100 Mbps 公网通信仍耗 `15.57 s`（$\eta_{\text{eff}} = 2.68\%$）。这从实验上精准印证了 2D 能力包络面的物理分界：**超大规模极简 Agent 属于典型的通信受限区（Comm-Bound），而全量大模型 Agent 属于算力受限区（Compute-Bound）**。

---

### 3.5 实验五：商汤 `2× RTX 5090` 真实云端 GPU A/B 实测与 `100,324 Agents` 3-Tier 混合社会突破

在商汤 SenseCore `computing-cluster-5090-01g` 实开两台 `RTX 5090 32GB` 推理节点（`pt-7ob815si`, `pt-96126zj1`，部署最终版冠军双系统 `YN-9b-Generalist-Final` + 原生未微调 `Qwen3.5-9B`，实跑共 `7,712` 次真实云端 GPU 双系统决策并自动释放，数据见 [v3_cloud_gpu_results.json](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/results/v3_infra_benchmark/v3_cloud_gpu_results.json)）：

| 实测分组（商汤 `2× RTX 5090` 真实运行） | 总人数 $N$ / 步数 | 慢思考占比 | 墙钟总耗时 (`s`) | 跨公网物理流量 (`MB`) | 局部性放大 `LA` | 峰值内存 (`B/ag`) | $\eta_{\text{eff}}$ | 综合复杂度 $\Omega$ (`SimFLOPs`) | **实测 $\text{EIS}_{\text{edge}}$** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v2` 云端基线（纯 9B 双系统）** | `320 × 8` | `29.96%` | `141.80` | `3.204` | `1.03×` | `744.0` | `99.34%` | `6.446 × 10^{17}` | `148.9` |
| **`v3` 全量升级（纯 9B 双系统）** | `320 × 8` | `35.23%` | **`130.60`** | **`0.123` (`25.97×`↓)** | **`26.85×`** | **`133.1` (`5.59×`↓)** | **`99.58%`** | `6.711 × 10^{17}` | **`162.0` (`1.09×`)** |
| **`v3` 3-Tier 混合社会（2×5090 + CPU）** | **`100,324 × 8`** | `25.31%` | **`125.93`** | **`3.836`** | **`87.91×`** | **`26.6`** | **`99.36%`** | **`1.565 × 10^{18}`** | **`69,754.8` (`468.6×`🚀)** |

**三点关键真机观察**：
1. **消除长程 GPU Prefill 退化**：在仅 8 步的纯 9B 真机对比中，`v2` 因原始记忆拼接增长，第 6–8 步单步 GPU 推理耗时一路爬升（`17.30s → 17.71s → 18.22s`），而 `v3` 凭借 L1/L3 $O(1)$ 有界记忆锁死在 **`14.61s / 14.60s / 14.61s`**（第 8 步即快 `20%`），且跨网流量每步恒定 `15.8 KB`（对比 `v2` 从 `323.9 KB` 涨至 `496.4 KB`，压缩 `25.97×`）；
2. **完整保留双系统涌现效度**：两张 5090 上真实双系统在 $t=3,4$ 谣言冲击时转发率如实攀升至 `20% → 40%`，而在 $t=6..8$ 官方辟谣介入后迅速降至 **`0.0%`** 且辟谣核查率稳定在 **`60.0%`**；
3. **混合异构算力打破双极瓶颈**：在 `v3_hybrid_100k` 中，`100,000` 向量化背景人群仅耗 `3.3–5.5 ms/步`，完全隐藏在 `2× RTX 5090` 14.5s 的 GPU 推理流水线背后！仅凭 2 张 5090 即达到 $\Omega = \mathbf{1.565 \times 10^{18}\text{ SimFLOPs}}$（超越 `v2` 4 张 5090 集群的 `2.46×`），并将 2D 能力包络面大幅推向右上角（见图 4a）。

![图 4  社会模拟 2D 能力包络面 (Ω) 与 商汤 2×RTX 5090 真实云端实测对比](C:/Users/guojiamei/.gemini/antigravity/brain/2b1ced93-a864-4396-83c2-7047cbeba153/fig_v3_4_capability_frontier_and_cloud_gpu.png)

---

## 4. 可复现代码、数据与图表资产总清单

所有第三版实验源码、配置、原始 JSON 数据与高清图表均已永久归档至本地工作区与商汤持久盘（AFS）：

| 资产类别 | 文件路径 | 核心用途 |
| :--- | :--- | :--- |
| **通用指标引擎** | [sim_metrics.py](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/ssinfra/eval/sim_metrics.py) | $\Omega$、2D 能力包络面坐标、$\phi_{\text{hub}}$、$\text{EIS}$ 与数学恒等式自检 |
| **多图 DSL 与协同切分** | [multiplex.py](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/ssinfra/coordinator/multiplex.py) | `MultiplexGraphSpec`、加权折叠协同切图、Hub 剥离与 `zlib` 批量压缩信封 |
| **大 V 推拉路由引擎** | [hub_router.py](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/ssinfra/coordinator/hub_router.py) | `LocalHubMirror`（$O(M)$ 广播）、`LocalFanInReducer` 与 `v2` Naive Push 对照 |
| **长周期三级记忆引擎** | [memory_engine.py](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/ssinfra/worker/memory_engine.py) | L1/L2/L3 本地化分层记忆、`SharedPublicEventStore` 去重与异步预取 |
| **千万级向量化引擎** | [scale_engine.py](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/ssinfra/engine/scale_engine.py) | `17 B/Agent` Contiguous Tier-0 引擎（实测 10K→10M 交互 Agent） |
| **全量评测脚本** | [eval_v2_existing_gpu.py](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/scripts/eval_v2_existing_gpu.py) · [run_v3_infra_benchmarks.py](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/scripts/run_v3_infra_benchmarks.py) · [run_v3_cloud_gpu_eval.py](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/scripts/run_v3_cloud_gpu_eval.py) | 一键复现 `v2` 测评、本地 4 组基准及云端 `2× RTX 5090` 实测（含自动停卡 [run_v3_cloud_benchmark.sh](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/deploy/run_v3_cloud_benchmark.sh)） |
| **原始 JSON 数据** | [v2_existing_gpu_metrics.json](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/results/v3_infra_benchmark/v2_existing_gpu_metrics.json) · [v3_ablation_and_scale_results.json](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/results/v3_infra_benchmark/v3_ablation_and_scale_results.json) · [v3_cloud_gpu_results.json](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/results/v3_infra_benchmark/v3_cloud_gpu_results.json) | 全部第三版实验的完整原始遥测、分步轨迹与计算结果 |
| **高清图表（300 DPI）** | [fig_v3_1](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/results/v3_infra_benchmark/fig_v3_1_architecture_overview.png) · [fig_v3_2](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/results/v3_infra_benchmark/fig_v3_2_ablation_and_overhead.png) · [fig_v3_3](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/results/v3_infra_benchmark/fig_v3_3_hub_storm_and_500step_memory.png) · [fig_v3_4](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/results/v3_infra_benchmark/fig_v3_4_capability_frontier_and_cloud_gpu.png) | 总体架构图、消融与折损图、大 V 与 500 步记忆图、2D 能力包络面与云端实测图 |
| **绘图与 Word 导出脚本** | [plot_v3_infra_report_charts.py](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/scripts/plot_v3_infra_report_charts.py) · [build_v3_report_docx.py](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/scripts/build_v3_report_docx.py) | 自动生成 4 张 300 DPI 配图与排版完整的 `.docx` Word 报告 |

### 一键复现命令

```powershell
# 1. 运行 v2 既有云端实跑基线指标计算
python scripts/eval_v2_existing_gpu.py

# 2. 运行 v3 渐进消融 + 超级大V风暴 + 500步长周期记忆 + 10M 规模压测
python scripts/run_v3_infra_benchmarks.py

# 3. (在商汤 CPU 节点) 启动 2x RTX 5090 实跑云端 A/B + 100K 混合社会并自动停机
bash /data/projects/guojiamei/ssinfra/deploy/run_v3_cloud_benchmark.sh

# 4. 重新生成 4 张 300-DPI 论文配图与 Word 技术报告
python scripts/plot_v3_infra_report_charts.py
python scripts/build_v3_report_docx.py results/v3_infra_benchmark/ssinfra_v3_技术报告.md results/ssinfra_v3_社会模拟Infra架构升级与评测基准技术报告.docx
```
