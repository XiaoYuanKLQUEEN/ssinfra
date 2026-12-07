# Social-Simulation Crowdsourced Infrastructure (`ssinfra`) 架构与协议设计文档（v0.2）

> **定位**：面向多课题组/科研协作的**非商业志愿算力聚合大平台**（类比 Folding@home / BOINC / Petals），无 K8s、无重型前端网页、零发币与商业激励，聚合 **华为昇腾 NPU + AMD A卡 + NVIDIA N卡 + 闲置 CPU + 商业 API Token** 协同执行大规模 Agent 社会仿真。

---

## 一、四层系统架构

1. **L1 异构算力协议层（Protocol Layer）**
   - 统一 OpenAI-Compatible Serving 解耦硬件驱动（`vLLM` / `vLLM-Ascend` / `MindIE` / `vLLM-ROCm` / `llama.cpp` / 商业 API），一套纯 Python 标准库 `worker` 通吃全平台。
   - 节点注册画像 + 6 条金丝雀校准探针（JSD 门控 Grade A $\le 0.02$、Grade B $\le 0.05$、$>0.05$ 拒收，并校验单字母动作锚点是否存在前导空格错位）。
   - 科研机器友好：内置 `nvidia-smi` / `npu-smi` / `rocm-smi` 自动礼让抢占（`--yield-on-busy`）、闲时窗口（`--active-hours`）与 API 额度上限（`--max-requests`）。
2. **L2 仿真执行与账本层（Execution & Ledger Layer）**
   - **社区微分区（Community-Coherent Micro-Sharding）**：Label Propagation 社区发现 + BFS Split & Pack，将强互动社交圈子切入同一微分区（32~128 Agents），显著降低跨区 Cut Ratio。
   - **有界异步窗口 $S$ + 类区块链出块**：Worker 异步拉取 $[t_{\min}, t_{\min}+S]$ 内的微分区，交回 `DecisionTx` 进入 Mempool（写 CRC32 WAL），后台 Sequencer 定时按规范序打包为 `SimulationBlock`，增量更新 16 叉稀疏 Merkle Trie 并原子切换 `HEAD`。
   - **容错与零拷贝分叉**：支持租约超时自动回收、单调 `fencing_token` 防僵尸节点覆写、尾部备份抢救（Speculative Retry）、防毒丸死信隔离、断电撕裂 WAL 自动修复，以及从任意历史区块零拷贝分叉做反事实干预对照实验（`sim fork`）。
3. **L3 决策模型层（JEFF/JEV Decision Layer）**
   - 形式化定义：$(\text{profile},\; \text{global\_context},\; \text{private\_context},\; \text{intervention}) \to P(a \mid x) \in \Delta(\mathcal{A})$。
   - 3-Tier 概率分布统一抽取：`guided_logprobs` $\to$ `topk_logprobs`（平滑下界 $\ell_{\min}-1.0$）$\to$ `mc_sampling`（$K$ 次采样 + Laplace 平滑）。
4. **L4 公理化评测层（CheckList / BehaviorNLP Evaluation Layer）**
   - 无需 Ground-Truth，围绕 5 大期望属性自动评测：**DIR（方向性配对）**、**INV（无关变量鲁棒性）**、**Transitivity（三角传递性）**、**Sampling Reliability（采样信度与同分布队列一致性）**、**Cross-Hardware Invariance（跨异构卡偏差矩阵）**。

---

## 二、论文写作与实验规划（核心 5 张主图表）

1. **Fig 1 — Scaling Law 双缩放曲线**：Agent 规模 $N \in [10^2, 5\times 10^4]$ 下的集群吞吐近线性扩展曲线 + 同分布多次采样宏观轨迹方差幂律收敛曲线（$\text{Var} \propto N^{-\alpha}$）。
2. **Fig 2 — 有界异步窗口 $S$ 权衡曲线**：$S \in \{0, 1, 2, 4, \infty\}$ 与「随机切分 vs. 社区微分区」的吞吐 vs. 保真度对比。
3. **Fig 3 — 极端动态扰动（Churn）与断电重启时间线**：运行期热加入昇腾卡、强杀 30% 算力节点、断电撕裂 WAL 重启验证零数据损坏。
4. **Table 1 — 跨异构硬件一致性矩阵 & JEFF 五项公理评测表**。
5. **Table 2 — Merkle 增量状态链存储压缩比、写盘延迟与反事实分叉开销对比**。
