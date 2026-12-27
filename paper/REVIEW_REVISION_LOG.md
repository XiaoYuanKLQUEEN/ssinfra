# ssinfra SYS 中文论文初稿独立审阅与修订闭环记录（Cycle 1 → Cycle 2）

> 依据 `paper-writing-cn` 第 6 节《锐评处理》要求，完整留存独立只读审稿 Agent（fresh-context `SYS Paper Reviewer & Auditor`）发现的全部 21 项实质问题与逐条修订落点，不覆写为“从未存在问题”。

| 编号 | 级别 | 问题摘要 | 处理决策 | v2 定稿修改位置 | 验收 |
| :---: | :---: | :--- | :---: | :--- | :---: |
| **1** | High | 正文缺失 `[1]..[11]` 文内引用编号 | 采纳 | 全文 §1 / §2.3 / §3.2 / §3.4 / §7 / 表 4 补齐全部 `[1]..[11]` | ✅ |
| **2** | High | `[3]` (Graph 500) 与 `[4]` (CheckList) 孤立未引 | 采纳 | §2.3 引入 `S-TEPS` 时引 `[3]`；§3.4 引入行为探针时引 `[4]` | ✅ |
| **3** | Low | `[9]` 缺少说明、Ray 可补充引用 | 部分采纳 | 保持严格核验原则不编造未核 arXiv ID，补注公开预印本口径 | ✅ |
| **4** | High | 表 2 全部 5 行 `d_max` 与 `v2_hub_ctx_tokens` 与 JSON 不符 | 采纳 | 同步更正 `FACTSHEET.md` 与定稿表 2 为原始 JSON 精确值 (`29/272/773/1,522/2,526` 及 `0/691/1,648/3,088/5,005`) | ✅ |
| **5** | High | §8.2 误称实验五为“机房高速内网”，实为 `100 Mbps` WAN 建模 | 采纳 | §5、§6.4、§8.2 明确 GPU 计算为真机实测、跨机 `t_comm` 为 `100 Mbps` WAN 建模，$\eta_{\text{eff}}>99\%$ 源于 Compute-Bound | ✅ |
| **6** | High | §6.6 未明确 6 节点为本地模拟画像 HTTP Worker 进程 | 采纳 | §6.6 显式标明为模拟异构画像的本地真实 HTTP Worker（控制面/RPC/WAL/TTL 为真、推理延迟为模拟），并补入实测跨芯 `H100 vs 5090` JSD 证据 | ✅ |
| **7** | High | 表 4 `Merkle 59–85 ms` 未冻结（JSON 中仅冻结 `73.17 ms`） | 采纳 | 表 4 统一改为冻结实测值 `73.17 ms`（并标注 `N=300` 规模条件） | ✅ |
| **8** | Med | Exp 3 二次四舍五入误差 (`40,924×` vs 原始 `41,071×`) 及步数插值 | 采纳 | 同步更新为 `0.1385 MB` / `41,071×`，并改写为“第 100 步达 `1,848` 并在第 200 步前触顶 `2,048`” | ✅ |
| **9** | Med | `100 Mbps` 点位 §6.1 (`22.61×`) 与 §6.5 (`22.73×`) 存在 `0.5%` 口径差异 | 采纳 | 在 §6.5 增加单句口径说明（带宽扫描剔除每步固定序列化抖动，偏差 `<0.6%`） | ✅ |
| **10** | Med | 云端真机逐步骤耗时未落盘 JSON 且 `15.30s` vs `17.30s` 冲突 | 采纳 | 正文严格改以 JSON 冻结聚合指标（`141.80 s → 130.60 s`）为主，剔除未落盘的逐步骤数字冲突 | ✅ |
| **11** | Med | §6.1 将 `+HubMirror` 总跨网 `66.1%` 归因为纯记忆流量 | 采纳 | 精确拆分为总跨网 `66.1%`（其中中心记忆跨网约 `63.5% / 460.5 MB`，非记忆社交跨网约 `2.6% / 18.1 MB`） | ✅ |
| **12** | Low | 表 1 `84855.95` 截断为 `84,855.9` | 采纳 | 修正为标准四舍五入 `84,856.0` | ✅ |
| **13** | Med | §1 贡献 3 区间口径混用（总流量 vs 仅大 V 流量、隐藏纯 9B `1.09×`） | 采纳 | 按场景分项精确限定，不混用分母 | ✅ |
| **14** | High | $\text{EIS}$ 在 Comm-Bound ($\eta_{\text{eff}}<50\%$) 下“绝对防作弊”不成立，且 `10M→100M` `EIS` 回落未解释 | 采纳 | §2.3 明确 $\text{EIS}$ 须在**固定计算负载口径**下横向比较（不可靠拖慢计算刷分），并在 §6.5/§8.1 科学解释 `10M→100M` 因分块原地提速导致 Comm-Bound 区间 `EIS` 回调 | ✅ |
| **15** | High | Exp 1 压缩导致 $\Omega$ 降 43% 未披露；3-Tier Hybrid 跨层 `S-TEPS`/$\Omega$ 权重未拆解 | 采纳 | §6.1 显式披露 `t_think` 降 `21.7%` 与压缩后执行量；§6.4 与 §8.2 明确给出 LLM (`3.14×10^{16}` FLOPs) 与 Tier-0 (`1.76×10^7` FLOPs) 分层拆解及非加权口径 | ✅ |
| **16** | High | 云端实测 `slow_trigger_ratio` (+5.27%) 与第 5 步 `debunk` (`0%→19.69%`) 变化未解释 | 采纳 | §6.4 精确修正 `t=3,4,5` 曲线描述，并客观讨论 L3 蒸馏记忆对冲击记忆留存带来的行为差异假设 | ✅ |
| **17** | High | 图 5 先于图 4 出现；§8“实验一/四/五”编号与 §6 错位 | 采纳 | 重排 §6 为严格单调图序（§6.4 云端与 2D 包络面→图 4；§6.5 带宽与 1 亿规模→图 5；§6.6 并发容错）；§8 全部改为精确 `第 6.x 节` 引用 | ✅ |
| **18** | Med | 缺少 `LocalHubMirror` 异步边界、探针防缓存机制及跨芯 `H100 vs 5090` 实测 JSD | 采纳 | §3.2 补有界陈旧度 $\le S$ 与 epoch 归并语义；§3.4 补加盐随机影子探针；§6.6 补实测跨芯 `JSD = 10^{-6}–5×10^{-6}` | ✅ |
| **19** | Med | `100M` 缺少 `T=3` 步、隐式社区-大V 拓扑与 `1.44s CPU + 93.39s WAN` 透明披露 | 采纳 | §6.5 完整披露上述三项事实 | ✅ |
| **20** | Med | §4 偏产品宣传；§5 缺软硬件版本；§6.6 缺 `MTTR=4.0s` 与 `N=300` 分叉限定 | 采纳 | 重写 §4 聚焦系统实现细节（代码规模、RPC/WAL、内存布局）；§5 补全 Python 3.11 / NumPy 2.4.6 / 节点配置；§6.6 补 `MTTR=4.0s` 与规模限定 | ✅ |
| **21** | Low | 式 (1) 省略长上下文 $O(L^2)$ 注意力与 decode 访存差异 | 采纳 | 在 §2.2 式 (1) 后补充一阶前向近似限定 | ✅ |


---

## Round 2–4 多模型三轮自主协同升级日志（Antigravity + `pi / openai-codex/gpt-6.3-astra` & `gpt-6.2-sol`）

### Loop 1：OSDI 级架构升维与白底控制台重构（`gpt-6.3-astra` 双线初审 → 落地）
1. **数学评测基准升级（`sim_metrics.py`）**：提出严格单调 `EIS* = [E/(C+O)]·[R/(R+O)]` 与分层复杂度标尺 `Ω*`，代码验真 5 项恒等式（`verify_metric_identities()` 全通过）。
2. **真实 OS 内核 TCP 传输层（`network/tcp_transport.py`）**：以真实 `socket.SOCK_STREAM` + `TokenBucketPacer` 替代纯分析式带宽公式。
3. **动态图重平衡与自适应一致性内核（`coordinator/adaptive_engine.py`）**：实现增量热边重平衡 + 临界自适应有界异步控制器 `S(t)`，并修复 `memory_engine.py` 真实线程池预取重叠与 `hub_router.py` 真实立场分布归并。
4. **前后端与白底极简控制台全链路重构（`scheduler.py`, `server.py`, `console_ui.py`）**：打通规范 `spec.json/spec_hash` 持久化、统一 `parse_simulation_spec()` 校验、Worker 全生命周期管控 `/v1/workers/{id}/control`、6 探针 JSD 微型柱图、Task Studio 55:45 交互式“圈层 ↔ 多图 ↔ 桥接”SVG、Experiments 三联实时曲线与自定义分叉弹窗、独立 Benchmarks 页。

### Loop 2：`gpt-6.3-astra` 深度双线审计 → P0/P1 全清零重跑
1. **算法与实验严格闭环**：消除 `adaptive_engine.py` 外部冲击先知泄露，改为纯 5% 影子同步探针经验 UCB + Top-k 先容量过滤后摊销验算；重跑含 `ssinfra-Full-EqCompute` 等认知计算量对照、`RTT=0/20/80ms` 档位验证、8 策略 × 3 随机种子（95% Student-t CI）+ ε 敏感度旋钮 + 精确分层 `Ω* = 5.255×10^17`（消除 `2.98×` 混合通胀）的新一轮基准并重绘高清图 6。
2. **UI/后端 P0/P1 全修复**：修复 `S=0` / `strength=0` 假值丢弃、`openForkModal(STATE.selectedSimId)`、子分叉独立 `spec_hash` 重建、强制 6 探针全覆盖唯一校准、真实节点 Rejoin 严禁跳过校准直接 `ACTIVE`、父子实验虚实线叠加对照与防乱序轮询、去除 Benchmark 硬编码兜底；实时控制台通过 **9/9 E2E 自动化验证**。

### Loop 3：`gpt-6.2-sol`（500K 全文上下文）终审交叉核对 → 精准微修与终稿导出
1. 核对并修正全部未舍入精度细节：表 1 `EIS* 88,368.4`、真实 TCP 压降 `74.89×`、名义折损 `93.22%`、迁移比 `140.8×`、拐点误差比 `8.0×`、100M 通信占比 `98.21%`（总折损 `98.48%`）、表 5 逐种子峰值漂移均值 `0.011491 ± 0.047332` 与 `5.84 ms` 建模均值差、表 2 `r=0.00` 标注 `N/A`、§3.4 式（7）（8）与实现细节完全一致、图 4/图 6 标注口径及 `FACTSHEET.md` 参考文献编号 `[1]..[11]` 与正文严格一一对齐。
2. 机械门禁 100% 通过，同步导出终稿 Artifact MD、Word `.docx` 与 13 页学术 `.pptx`。


---

## Round 5 (`v5` — SYS 论文结构大翻新、AI 图标化四平面架构图、专项鲁棒性/热插拔评估与 `gpt-6.3-astra` 独立审计闭环，2026-12-12)

### 一、导师核心结构与视觉翻新要求落实
1. **标准顶会 SYS 论文宏模块重组**：重构为 `摘要 → 1. 引言 → 2. 背景与相关研究 → 3. 面向社会模拟的可计算评测基准体系 → 4. ssinfra 通用系统架构与核心模块设计 → 5. 系统评估 → 6. 讨论与局限 → 7. 结论 → 参考文献`。
2. **第 2 节动机纯度清洗**：删除背景与动机中的所有具体耗时/流量/加速倍数数字，表 1 的本文行完全定性化，所有瓶颈先在 §5.2 通过基线实测复现、再逐层呈现优化收益。
3. **第 3 节评测体系升级**：先剖析现有评测体系三大失真并给出四个互补能力维度，再在**全部 5 条公式（式 1–5）后紧跟一段直觉化的“公式直觉总结”**。
4. **第 4 节通用化架构重构与 AI 图标化架构图**：全文与全部图表彻底消除“大V/超级大V”口语表达（统一为“高阶枢纽节点”）；生成全新白底图标化四平面矢量风格架构图 `fig_v5_1_architecture_overview.png`，将“准入校准、热插拔与容错控制平面”升格为一等架构平面；先完整呈现通用四平面架构（§4.1 + 图 1），再用表 2（§4.2）显式映射社会学挑战与对应子模块。
5. **第 5.5 节专项系统鲁棒性与热插拔压测**：在真实 `CoordinatorHTTPServer` 控制面运行 `scripts/run_v5_robustness_hotswap_eval.py`（结果冻结于 `v5_robustness_hotswap_results.json`），覆盖 R1 异构准入与异常拦截（`4/4` 正常 `Grade A` 接纳、`3/3` 异常拒收）、R2 运行中在线热加入/暂停礼让/恢复/优雅排水（`8.788 s` 完成 `4,800` 决策且 Merkle 验真）、R3 阶梯式突发失效（`0%/25%/50%` 均零丢步与 Merkle 验真，吞吐留存 `100%/89.6%/57.3%`）及 R4 零拷贝反事实分叉扩展（`N=120..1,200`，`57.03–237.90 ms`），并绘制 `fig_v5_robustness_and_hotswap.png`（图 7）。

### 二、`gpt-6.3-astra` 独立审计发现与全量修复（P0 + P1 + P2）
- **P0-1 修正表 5 三处静态异步 JS 置信区间**（回溯 `v4_osdi_real_tcp_adaptive_results.json` 原始数据并同步更新 `FACTSHEET.md`）：`Static-Async-S1` `±0.021688`、`S2` `±0.047645`、`S3` `±0.042162`。
- **P0-2 修正 §5.2 `80.58%` 折损归因与 `460.5 MiB` 差值表述**：补全 `框架调度 (2.16%)`，明确 `460.46 MiB` 为前后两组总跨网流量差值。
- **P0-3 修正结论中增益对比基线**：明确区分相对固定异步 `S=3` 的漂移降 `11.29×` 与相对周期全图重切的迁移降 `140.8×`。
- **P0-4 & P0-5 收紧 §5.5 证据边界**：首段提前披露本地受控控制面与异构节点画像语义；将历史 3 并发任务实验与新增 R4 分叉拆行呈现；去除无独立日志佐证的“零租约丢失/零中断/高亲和领单”推断，图 7 灰色对照改为 `Surviving Worker-Count Proportional Reference`。
- **P1 数学严谨性与模块补全**：补全式（1）–（5）激活参数、零均值度边界（$\mathbb{E}[d]=0 \implies \phi=1$）、单层恒定分解条件、严格单调定义域（$E>0, R>0, C+O>0$）与预冻结有效负载/保真门槛规则；式（6）桥接数改用 $K_{\text{br}}$ 消除符号冲突；§4.6 补充独立“可计算遥测模块”说明；§5.3 补充三随机种子描述性统计说明。
- **P2 引用重排、相对图片路径与交付同步**：11 条参考文献按正文首次出现顺序严格重排为 `[1]–[11]`；7 张图统一迁入 `paper/figures/` 使用相对路径；同步导出 `results/ssinfra_SYS_论文中文定稿_v5.docx`（3.46 MB）与 14 页学术汇报 `results/ssinfra_社会模拟Infra系统与统一复杂度基准_学术汇报.pptx`。


---

## Round 6 (`v6` — 论文可读性精修与独立全细节架构白皮书交付，2026-12-12)

1. **§2.2 取消表 1，重构为“三条现有技术路线 → 各自定位与缺陷 → 本文解决思路 → 综合收束”叙事结构**：全文表格顺延重排为 `表 1`–`表 6`，同步更新图 5 标题引用（`见表 5`）。
2. **§3 导语易读化 + 公式解释自然融入正文**：移除晦涩的“独立于特定大模型主观文本质量”表述，改为自然过渡到“无论上层采用何种决策模型，基础设施都需回答承载难度与算力转化效率”；移除全部显式 `> **公式直觉总结（式 X）**` 框体，将每条公式的物理含义以流畅学术段落（“估算 / 刻画 / 衡量 / 映射 / 评估”）紧随公式呈现。
3. **§4.1 总体架构具象化重构**：先用通俗直观的物理拓扑（“单控制大脑 Coordinator + 分布式出站拉取异构算力池 Worker Pool”）与“一次模拟任务的 5 阶段端到端运行闭环”讲清系统怎么转起来，再落入四平面模块总览（图 1）与社会学挑战映射（表 1）。
4. **`gpt-6.3-astra` 终审 8 项细节全修复**：修正 Petals 状态表述、修正式（5）$R/(R+O)$ 参考留存率物理解释、明确表 4 置信区间适用列并润色学术措辞；机械门禁 `CITES=[1..11] / FIGS=[1..7] / TABS=[1..6]` 100% 通过。
5. **新增独立架构白皮书**：基于 27 个源码模块逐行核验，撰写并导出 `docs/ssinfra_系统架构全细节技术白皮书.md` 与 `results/ssinfra_系统架构全细节技术白皮书.docx`（含系统蓝图、5 阶段时序图、Worker 生命周期状态机、全部 REST/TCP 协议、SQLite+WAL+16 叉 Merkle 存储结构、System 1.5 门控、100M 向量化内存布局及 L1/L2/L3 记忆细节）。


---

## Round 7 (`v7` — OSDI/NSDI 级 §4 系统深度重构、评测局限前移至 §2.3、四步用户旅程 §5 重排 + 中英双语白底 Web 控制台，2026-12-13)

1. **§2.3 评测局限前移 + §3 精炼直切**：将现有“唯规模论 / 唯利用率论 / 唯速度论”及名义 EIS 强通信区非单调反向激励全部前移至 §2.3，§2 保持零前置实验参数；§3 开篇简洁承接，补齐有效交互逻辑计数契约（含 Hub 扇入归并口径）与 §3.4 宏观演化保真/系统鲁棒性评测协议。
2. **联合 `gpt-6.3-astra` 深度升级 §4 至 OSDI/NSDI 系统论证深度（占比达正文 `32.5%`，§4.1–§4.8）**：
   - 对照核心源码修正多项关键系统表述：将 `fork_simulation` 诚实更名为**基于历史状态快照的免重放反事实分叉（Replay-Free Snapshot Forking）**；明确区分**核心运行时 / 可组合优化模块 / 专项执行引擎**；形式化定义 `At-least-once execution + At-most-once logical acceptance` 三大不变量（I1–I3）、租约状态机、慢节点推测救援阈值 $\tau_{\text{rescue}}=\max(2\bar{L}_{30}, 3\text{s})$ 与故障恢复时间线；
   - 补齐 Pull vs Push、6 探针行为校准 vs 白名单、协作式宿主机礼让（`yield_monitor.py`）、算法 1 成本摊销 Top-$k$ 增量重平衡（含 $O(NM+\lvert E\rvert+K_c\log K_c)$ 扫描复杂度）、高阶枢纽精确 $m_h$ 通信界、UCB 启发式经验风险控制器（显式定义 $\text{UCB}[D_t(0)]\equiv 0$）、System 1.5 形式化门控（式 14）、WAL-first 顺序以及**表 2：状态所有权、机制复杂度与额外代价分析**。
3. **§5 重排为四步用户旅程（RQ1–RQ4）与三类测量口径契约（Measured / Estimated / Modeled）**：
   - §5.2 节点准入与动态算力池鲁棒性（表 3 + 新图 2 `fig_v7_2_admission_and_resilience.png`）→ §5.3 核心交互与长程记忆效率（表 4 + 图 3/4）→ §5.4 广域网真实 OS TCP 与动态相变保真（表 5/6 + 图 5，显式检验离线保真门槛 $D_{\text{peak}}\le 0.05,\ \Delta t_c\le 1.0$ 步）→ §5.5 云端 `2×RTX 5090` 真机、1 亿分块数组极限（`13.0 B/Agent` vs 通用 `17.0 B/Agent`）与免重放快照反事实分叉（表 7 + 图 6 + 新图 7 `fig_v7_7_scale_100m_and_fork.png`）。
   - 全文通过机械门禁及 `gpt-6.3-astra` 12 项终审细节修复（`CITES=[1..11]`、`FIGS=[1..7]`、`TABS=[1..7]`、`EQS=[1..14]`），导出 `results/ssinfra_SYS_论文中文定稿_v7.docx`。
4. **平台 UI 中英双语升级并在线交付**：为白底极简控制台新增顶栏 `中文 / EN` 一键切换开关（150 项 UI 词条 100% 双语覆盖、持久化于 `localStorage`、集成全 7 张论文图与 `v5_robustness_hotswap_results.json`），通过 `node --check` 零语法错误校验与 9/9 端到端回归测试，在线运行于 `http://127.0.0.1:18080/console`（预置 3 台异构节点）。


---

## Round 8 (`v8` — 全面清除纯数组模拟实验、100% 回归真实云端 GPU 大模型/决策模型负载、学术散文化重写与 `gpt-6.3-astra` 终审闭环，2026-12-13)

1. **彻底清除 CPU NumPy 数组实验，全部规模与性能实证回归真实云端 GPU 大模型与决策模型（累计 `697,725` 次真实 GPU 推理）**：
   - 依据作者反馈，彻底删除旧 `1 亿 / 100M`、`10M` 与 `100K` Tier-0 纯数组压测结果，代之以商汤 SenseCore 跨代真实异构 GPU 集群（`2× H100 80GB SM90 + 2× RTX 5090 32GB SM120`、`4× RTX 5090` 与 `2× RTX 5090`）上已完成并冻结于 `FACTSHEET.md` §12 的四组核心真实模型实证：跨代 `H100 vs 5090` 24 探针实机校准（`JSD = 9.5×10^{-5}`、`Grade A`）、异构异步扫描（`S=2` 相对单 H100 提速 `1.42×`）与突发抢占恢复（`9.31 s`、`206.23 ag/s`）；`2× H100 + 2× RTX 5090` `N = 100 → 10,000` 万人级真实 LLM 扩展律（`210,185` 次真实决策，`N=10,000` 耗 `43.35 s`、`692.33 ag/s`，宏观标准差压降 `27.3×` 至 `0.22 pp`，$\alpha=0.645$）；同集群三领域 10 年（120 月）长周期演进（`360,000` 次决策）与独立三年习惯化双系统消融（`4.69×` 加速，共 `424,800` 次决策）；以及 `4× RTX 5090` 三领域双系统评估与全生命周期弹性热插拔（`45,200` 次决策，`100%` DIR/INV，180 区块全链验真）。
2. **结构与学术文体大翻新（零编号列表、零 ASCII 状态机、零冗余映射/代价表）**：
   - 删除旧 §4.1 架构映射表（改写为一段精炼流畅的学术散文）与旧 §4.8 状态所有权/复杂度代价表（直接交由第 5 节实测数据说话）；
   - 删除 §4.3 ASCII 文本状态机，绘制出版级淡彩双面板矢量风格 **图 2（`fig_v8_2_lease_state_machine.png`）** 与 **图 7（`fig_v8_7_real_llm_10k_scaling_and_fork.png`）**，保留用户上传的 Nature 风格 **图 1**；
   - 全文消除所有 Markdown `1. 2. 3.` 编号列表与 `- ` 项目符号堆砌，全部重写为连贯高密度学术段落（机械质检确认 `NUM_LISTS = []`、`BUL_LISTS = []`、`CODE_FENCES = []`、`BANNED_LEAKS = {}`）。
3. **`gpt-6.3-astra` 终审 8 项严谨性微修 + 2 项排版校正全量落地**：
   - 明确区分真实 LLM 推理与受控机制基准（Granovetter 动态级联内核）的边界；
   - 严谨修正式（8）有界派单资格解释、纯 9B 单步耗时（`14.61 / 14.60 / 14.61 s`）与 $\Omega$ 符号、真实 TCP 折损实测占比（`93.22%`）、跨微分区切边压降比（`95.7×`, `1,436 → 15`）及迁移耗时遥测口径；
   - 严格区分三年路由消融（`4.69×`）与十年演进（`360,000` 次决策），并诚实限定反事实快照分叉规模边界（`N = 240–600`: `42.79–85.09 ms`；`N = 10,000`: `1,085.39 / 1,128.46 ms`）；
   - 修正图 2 图注布局为“（上）/（下）”与图 7(a) 右轴标签为 `Macro Standard Deviation Across Seeds (pp)`。
   - 最终导出 `paper/ssinfra_SYS_论文中文定稿_v8.md`、Artifact 镜像及 `results/ssinfra_SYS_论文中文定稿_v8.docx`（`3,183.9 KB`）。


---

## Round 9 (`v9` Unified `YN-9b-Generalist-Final + Qwen3.5-9B` Multi-Architecture Shootout & `GPT-6.3-Astra` Final Audit)
- **Date**: 2026-12-14
- **Core Experiment & System Upgrades**:
  1. **100% Unified Single Model Stack**: Eliminated all `Med-Jev-Llama3-8B` and CPU NumPy array benchmarks; re-executed the full 5-table evaluation suite exclusively on `YN-9b-Generalist-Final` (Fast System 1 LoRA + FP32 Decision Head) + untouched `Qwen3.5-9B` (Slow System 2 via PEFT `disable_adapter()`) on SenseCore `2× H100 80GB + 2× RTX 5090 32GB` (`326,056` canonical reported real 9B decisions; `571,220` across Round 1 + Round 2).
  2. **Throughput-Aware Heterogeneous Multiplex Partitioning**: Upgraded `ssinfra/coordinator/multiplex.py` and `adaptive_engine.py` to size per-worker capacity caps by admission-measured throughput weights $w_m = v_m / \sum_j v_j$, resolving the `H100 + RTX 5090` `1/M` straggler bottleneck and achieving a clean sweep over `Random-Push`, `Static-Graph`, and `Batch-Engine` in Table 3 (`1.76× / 1.14×` Wall speedup, `1.83× / 1.15×` `EIS*`, `52.80×–59.57×` real OS TCP WAN reduction, `7.39×` memory compression).
  3. **5 Ultra-Clean Pure-Numeric SYS Tables + 4 New Publication Figures (`fig_v9_3`–`fig_v9_6`)**: Replaced prose-stuffed Table 1 with crisp numeric tables (`表 1`–`表 5`), verified zero glyph warnings and zero label overlaps via visual inspection.
  4. **Surgical Text Micro-Edits + `GPT-6.3-Astra` Final Audit**: Preserved §1–§4 cleanly, added `[12]–[16]` sociology/behavioral-economics citations and `[17]` S²-MAS (`arXiv:2610.27746`), and resolved 100% of `GPT-6.3-Astra` audit findings (3 Table 1 `admit_ms` typos, `97.7%–101.1%` retention range, Eq. 8 & Eq. 14 exact phrasing, Sim-Roofline derivation scope, `1,746×` throughput-converted fork speedup, and transparent `±0.1` rounding note on Table 3).
- **Mechanical Gate**: `100% PASS` (`17/17` refs, `6/6` figs, `5/5` tables, `14/14` eqs, `0` leaks, `0` lists/fences).
- **Synchronized Deliverables**: `paper/ssinfra_SYS_论文中文定稿_v9.md`, Artifact mirror `ssinfra_SYS_论文中文定稿_v9.md`, `results/ssinfra_SYS_论文中文定稿_v9.docx`, `results/v9_unified_yn9b_shootout_final.json`.


---

## Round 10 (`v10` Surgical "Keynote Framing" & Separate Baseline vs. Ablation Modules)
- **Date**: 2026-12-14
- **Surgical Refinements (preserving §1–§4 verbatim & all verified `v9` measurements 100% intact)**:
  1. **§5.2 Admission Lead**: Opened crisply with 24 behavioral probes + 3 anomalous/corrupted node types `100%` (`3/3`) rejected, admitting only fully verified `Grade A` nodes (`4/4` normal cross-gen GPUs).
  2. **Separated External Baselines (§5.3 `表 3`) vs. Independent Internal Ablation (§5.4 `表 4`)**: Moved `+MultiplexFold / +Rebalance / +HubMirror` out of the external shootout into a dedicated progressive ablation module (§5.4), leaving §5.3 as a clean head-to-head comparison against `Random-Push`, `Static-Graph`, and `Batch-Engine`.
  3. **Keynote Framing in §5 + All Trade-offs Moved to §6.1**: Emphasized concrete compute-budget impact (`14%–76%` more full socially-coupled 9B simulations on identical GPU budgets, `1,746×` counterfactual fork speedup, `100%` fidelity pass vs `0%` for fixed-async baselines), while transparently relocating the compute-bound `+28.1%` shadow-probe cost and pre-weighting `1/M` `N=10,000` straggler lesson into §6.1 Discussion.
  4. **Updated Fig 5(b)** to highlight Fidelity-Gated Valid Ranking (`ssinfra-Sync` & `ssinfra-Adaptive` pass vs `Fixed-1/2/3` disqualified).
- **Mechanical Gate**: `100% PASS` (`17/17` refs, `6/6` figs, `6/6` pure-numeric tables, `14/14` eqs, `0` leaks, `0` lists/fences).
- **Deliverables**: `paper/ssinfra_SYS_论文中文定稿_v10.md`, Artifact mirror `ssinfra_SYS_论文中文定稿_v10.md`, `results/ssinfra_SYS_论文中文定稿_v10.docx`.


---

## Round 11 (`v11` Full Academic Register Polish — Zero Code Smell)
- **Date**: 2026-12-14
- **Academic Register Cleanup (zero data/metric changes, pure journal-grade prose)**:
  1. Removed all 12 `.py` filenames (`scheduler.py`, `agent_worker.py`, `ledger.py`, etc.) and replaced them with abstract academic architectural components (协调调度模块、工作节点执行代理、状态账本引擎、多图拓扑放置模块等).
  2. Removed all 14 self-invented CamelCase class names (`CriticalityAdaptiveStalenessController`, `IncrementalTopologyRebalancer`, `ShardLocalTieredMemory`, etc.) and all internal `snake_case` code identifiers (`disable_adapter`, `pending_txs.wal`, `gpu_crit_s`, etc.).
  3. Removed all 897 Markdown inline-code backticks (`BACKTICKS: 0`) and trimmed over-specific hardware/parenthetical examples (`PAREN_RU: []`, `例如: 0`) so both Markdown and Word read like an authentic Chinese top-venue SYS paper.
- **Strict Academic Cleanliness Gate**: `100% PASS` (`PY_FILES=[]`, `BAD_CAMEL=[]`, `BACKTICKS=0`, `PAREN_RU=[]`, `LEAKS=[]`, `17/17` refs, `6/6` figs, `6/6` tables, `14/14` eqs).
- **Deliverables**: `paper/ssinfra_SYS_论文中文定稿_v11.md`, Artifact mirror `ssinfra_SYS_论文中文定稿_v11.md`, `results/ssinfra_SYS_论文中文定稿_v11.docx`.
