# ssinfra 代码文件与模块说明清单（File & Module Manifest）

本清单按系统四层架构梳理仓库中每一个文件的职责、核心接口以及对应的论文模块，便于团队分工开发、导师评审与后续扩展。

---

## 一、目录总览

```text
ssinfra/
├── README.md                          # SSH/CLI 快速上手指南与四类异构硬件接入命令
├── FILE_MANIFEST.md                   # 本文档：完整代码文件与职责说明清单
├── pyproject.toml                     # Python 包配置（零第三方强制依赖，注册 `ssinfra` 命令）
├── configs/
│   ├── exp_demo.json                  # 仿真实验配置模板（Agent 规模、社区微分区、窗口 S、干预项）
│   └── worker_example.json            # 异构算力节点配置模板（昇腾/A卡/N卡/API 通用）
├── scripts/
│   └── demo_hetero_async.py           # 一键端到端验证脚本（异步混跑 + 故障注入 + 断电恢复 + 分叉 + 评测）
└── ssinfra/
    ├── __init__.py                    # 版本号与协议版本号（PROTOCOL_VERSION = "0.2"）
    ├── __main__.py                    # 支持 `python -m ssinfra ...` 直接启动
    ├── cli.py                         # 完整 SSH 命令行工具（无需网页前端）
    ├── protocol/                      # 【L1 协议层：契约与规范化】
    │   ├── __init__.py
    │   ├── schemas.py                 # 所有网络/存储数据结构、SHA-256 确定性序列化、JSD 与概率校验
    │   └── prompt_canonical.py        # Prefix-Cache 友好型统一 Prompt 模板 + 单 Token 动作锚定
    ├── coordinator/                   # 【L2 仿真执行层 + L1 中心调度与账本】
    │   ├── __init__.py
    │   ├── partitioner.py             # 社区发现（Label Propagation）+ Split/Pack 微分区 + Cut Ratio 指标
    │   ├── ledger.py                  # 16 叉稀疏 Merkle 增量状态链 + CRC32 WAL 崩溃恢复 + 反事实分叉
    │   ├── scheduler.py               # 有界异步窗口 S、金丝雀校准、Fencing Token、尾部抢救、异步出块与抽检
    │   └── server.py                  # 多线程 HTTP REST 服务端（实现协议 v0.2 全部端点）
    ├── worker/                        # 【L1 异构接入层 + L3 决策模型推理适配】
    │   ├── __init__.py
    │   ├── prob_extractor.py          # 3-Tier 概率抽取器（guided_logprobs / topk_logprobs / mc_sampling）
    │   ├── adapters.py                # OpenAI 兼容通用适配器 + 本地异构模拟适配器（MockHeteroAdapter）
    │   ├── yield_monitor.py           # 本地 GPU/NPU 礼让检测（nvidia-smi / npu-smi / rocm-smi）与闲时窗口
    │   └── agent_worker.py            # 通用异步 Worker 主循环（注册->校准->缓存->异步拉单提交->重连自愈）
    └── eval/                          # 【L4 公理化行为评测层】
        ├── __init__.py
        └── checklist_suite.py         # CheckList 5 大属性评测（DIR/INV/传递性/采样信度/跨硬件矩阵）
```

---

## 二、逐文件详细职责说明

### 1. 协议层（`ssinfra/protocol/`）
| 文件 | 核心类 / 函数 | 职责说明 | 对应论文模块 |
| :--- | :--- | :--- | :--- |
| `schemas.py` | `WorkerManifest`, `ShardLease`, `DecisionTx`, `SimulationBlock`, `jensen_shannon_divergence`, `validate_action_probs`, `sample_action_deterministic` | 定义跨异构节点与账本的全部数据结构；提供确定性 JSON 哈希、概率单纯形合法性检验、Base-2 JS 散度计算以及基于 `rng_seed` 的可复现动作采样。 | Section 3.1 Protocol Specification |
| `prompt_canonical.py` | `build_canonical_prompt`, `get_prompt_template_hash`, `DEFAULT_ACTION_ANCHORS` | 将 `(profile, global_context, private_context, intervention)` 渲染为固定格式 Prompt；把 `global_context` 置于顶部以最大化 Prefix KV-Cache 复用，并以单字母锚点约束输出概率空间。 | Section 3.2 Prompt & Probability Harmonization |

### 2. 中心调度与状态账本层（`ssinfra/coordinator/`）
| 文件 | 核心类 / 函数 | 职责说明 | 对应论文模块 |
| :--- | :--- | :--- | :--- |
| `partitioner.py` | `generate_modular_social_graph`, `partition_graph_micro_shards`, `PartitionResult` | 实现可解释的社区微分区（Label Propagation + BFS 切分 + 小社区打包），自动计算 `cut_ratio` 并与 `random` 随机切分基线对比，支撑异步低误差解释。 | Section 3.3 Community-Coherent Micro-Sharding |
| `ledger.py` | `MerkleStateLedger`, `compute_merkle_root` | 实现类区块链磁盘状态引擎：不可变 `blobs/` 去重存储、带 CRC32 防撕裂的 `pending_txs.wal`、16 叉稀疏 Merkle Trie（SQLite）、原子 `HEAD` 切换、`verify_chain()` 全链校验，以及 `fork_simulation()` 零拷贝反事实分叉。 | Section 3.4 Merkle Delta Ledger & Crash Recovery |
| `scheduler.py` | `CoordinatorEngine`, `SimulationRuntime`, `WorkerState`, `default_canary_cases` | 核心调度与异步 Sequencer：管理入网金丝雀校准（Grade A/B/REJECT + 空格锚点校验）、有界异步窗口 $S$ 派单、双时钟因果快照组装、尾部备份抢救、`fencing_token` 冲突拒收、毒丸死信隔离、定时打包出块、2%~5% 异步一致性抽检以及启动时自动断电恢复。 | Section 3.1 & 3.3 Async Bounded-Staleness Scheduling |
| `server.py` | `CoordinatorHTTPServer`, `CoordinatorRequestHandler`, `start_coordinator_server` | 基于 Python 标准库 `ThreadingHTTPServer` 的多线程 REST 服务端，暴露 `/v1/workers/*`, `/v1/tasks/pull`, `/v1/tx/submit`, `/v1/blobs/*`, `/v1/sims/*`, `/v1/status` 等全部接口与 Token 鉴权。 | Section 3 Implementation |

### 3. 异构算力接入与推理层（`ssinfra/worker/`）
| 文件 | 核心类 / 函数 | 职责说明 | 对应论文模块 |
| :--- | :--- | :--- | :--- |
| `prob_extractor.py` | `extract_probs_from_top_logprobs`, `extract_probs_from_samples` | 实现 3-Tier 概率抽取与平滑降级算法，同时提取实际命中的锚点 Token 字符串供入网阶段排查前导空格错位问题。 | Section 3.2 Probability Harmonization |
| `adapters.py` | `OpenAICompatAdapter`, `MockHeteroAdapter`, `BudgetExhaustedError` | `OpenAICompatAdapter` 一套代码通吃 `vLLM` / `vLLM-Ascend` / `MindIE` / `vLLM-ROCm` / `llama.cpp` / 商业 API，内置令牌桶 RPM 限流与 `max_requests` 额度熔断；`MockHeteroAdapter` 用于无 GPU 单机模拟异构延迟与硬件漂移。 | Section 3.2 Hardware Abstraction |
| `yield_monitor.py` | `check_local_accelerator_busy`, `is_within_active_hours` | 通过 `nvidia-smi` / `npu-smi` / `rocm-smi` 非侵入检测宿主机显存/算力占用，实现科研机器“有人用卡自动让路、闲时自动续跑”。 | Section 3.5 Volunteer Compute Etiquette |
| `agent_worker.py` | `CrowdsourcedWorker` | 通用异步 Worker 主循环：注册 $\to$ 金丝雀校准 $\to$ 本地 Blob 缓存 $\to$ 异步拉单计算提交 $\to$ 收到 `409` 安全丢弃 $\to$ Coordinator 重启后自动重连重注册 $\to$ `SIGINT/SIGTERM` 优雅排水退出。 | Section 3.1 Worker Lifecycle |

### 4. 公理化评测与命令行工具（`ssinfra/eval/`, `ssinfra/cli.py`, `scripts/`）
| 文件 | 核心类 / 函数 | 职责说明 | 对应论文模块 |
| :--- | :--- | :--- | :--- |
| `checklist_suite.py` | `run_dir_tests`, `run_inv_tests`, `run_transitivity_tests`, `run_sampling_reliability_tests`, `run_cross_hardware_invariance`, `run_full_checklist_suite` | 无需 Ground-Truth 的行为公理评测引擎（对齐 CheckList ACL 2020），既可直接测本地 Mock，也可加 `--endpoint` 测真实部署在昇腾/A卡/N卡/API 上的 JEFF 模型服务。 | Section 4 Axiomatic Evaluation |
| `cli.py` & `__main__.py` | `build_parser`, `main` | 全套 SSH 命令行入口，覆盖 `server start`, `sim submit`, `sim fork`, `worker join`, `status --watch`, `eval run`, `demo`。 | Appendix / Artifact Usage |
| `scripts/demo_hetero_async.py` | `run_end_to_end_demo` | 自动化端到端演示与回归测试脚本：一次跑完 4 类异构卡混跑、拒收故障卡、强杀掉线、断电撕裂 WAL 恢复、Merkle 链校验、反事实分叉与 CheckList 全套评测。 | Section 5 PoC Verification |

---

## 三、下一步接入真实 JEFF 模型的 3 处改动点（极简）

当前原型已经可以直接对接任何暴露 OpenAI 兼容接口的开源微调 JEFF 模型，后续接入你们内部特定仿真任务时，只需关注 3 处：
1. **替换任务配置**：复制 `configs/exp_demo.json`，填入你们真实任务的 `action_anchors`、`profiles`、`adjacency` 和 `interventions`。
2. **自定义 Prompt 模板**：如需适配你们微调 JEFF 时使用的特定指令格式，只改 `ssinfra/protocol/prompt_canonical.py` 里的 `_TEMPLATE_BODY`。
3. **自定义宏观状态更新逻辑**：在 `ssinfra/coordinator/scheduler.py` 的 `_refresh_global_context_blob` 里，把默认的宏观动作比例统计替换成你们复用业务场景的全局环境指标即可。
