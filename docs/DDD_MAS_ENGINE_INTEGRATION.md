# `ssinfra` v0.4 × `MAS_Engine_Microservice`（Genese Engine）DDD 微服务对齐指南

本文档说明 `ssinfra` v0.4 如何参考 [`MAS-Infra-Layer/MAS_Engine_Microservice`](https://github.com/MAS-Infra-Layer/MAS_Engine_Microservice)（ADR-005、`brain_batch.proto` 与 `feat/jev-decision-policy`）的 DDD 领域边界，实现**双向无缝对接**。

---

## 一、DDD 限界上下文对照表

| Genese Engine (`MAS_Engine_Microservice`) | `ssinfra` v0.4 对应实现 | 对齐契约与边界原则 |
| :--- | :--- | :--- |
| **World Core**（权威状态、规则、提交与回滚、Writer Fencing） | `ssinfra/coordinator/scheduler.py` + `ledger.py` + `envs/med_ewm.py` | 唯一写者、`fencing_token`、程序强制医保会计记账、16 叉稀疏 Merkle 增量状态链 + CRC32 WAL |
| **Brain (`BrainDecisionService`)**<br>`SyncDecisionDefinitions` / `SyncAgentProfiles` / `DecideBatch` | `ssinfra/gateway/ddd_contracts.py` + `server.py`<br>`/v2/brain/sync_definitions`、`/v2/brain/sync_profiles`、`/v2/brain/decide_batch` | DTO-only 传参、`shared_environment` 按分片传一次、静态画像按 SHA-256 Digest 复用、模型失败显式输出 `status="error"`（**零静默 fallback**） |
| **Jev / Laya-Serve (`POST /v1/systemone`)** | `POST /v1/systemone` 异构算力路由网关 + `SystemOneAdapter` | 与 `MAS_Engine_Microservice` 的 `SystemOneClient` 100% 线协议兼容；支持多副本随机路由、503/断连单调截止期故障转移 |
| **Session Controls**（`start/pause/resume/step/stop`） | `POST /v1/sims/<sim_id>/control` | 携带 `idempotency_key` 幂等回执，`step` 强制要求 `PAUSED` 状态并单步推进水位线 |
| **Outbox Committed Events**（驱动 Memory / Projection） | `GET /v1/sims/<sim_id>/outbox?after_height=N` | 仅在 Merkle 区块原子提交后发布 `decision.committed` 事实事件，供下游 Graphiti/FalkorDB 或 Projection 幂等消费 |

---

## 二、如何把 `MAS_Engine_Microservice` 直接接到 `ssinfra` 异构算力池

无需修改 `MAS_Engine_Microservice` 任何源码，只需在启动 `ssinfra` Coordinator 并注册各异构卡（H100 / RTX 5090 / 昇腾 910C）为推理副本后，在 Genese Engine Brain 侧配置：

```bash
export DECISION_MODEL_PROVIDER=laya
export DECISION_MODEL_BASE_URL=http://<ssinfra-coordinator-ip>:9000
export DECISION_MODEL_NAME=med-jev-llama3-8b
export DECISION_MODEL_TIMEOUT_SECONDS=30
```

所有来自 `MAS_Engine_Microservice` `DecisionModelPolicy` 的 `POST /v1/systemone` 请求将自动经由 `ssinfra` 的 **Grade-A 校准筛选 + 多副本负载均衡 + 截止期故障转移** 调度到 H100 / RTX 5090 / 昇腾 910C 算力池执行。

---

## 三、如何把本地 `laya-serve`（`/data/models/laya`）作为 Worker 接入 `ssinfra`

`ssinfra/worker/adapters.py` 新增了原生 `SystemOneAdapter`，可直接对接 `laya-serve` 或 TypeSafe Jev 的逗号分隔多副本地址（`http://127.0.0.1:18091,http://127.0.0.1:18092`），与 SGLang / vLLM / vLLM-Ascend 节点在同一个有界异步算力池内协同运行。
