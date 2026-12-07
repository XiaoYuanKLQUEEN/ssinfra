# ssinfra — 社会仿真众包算力基础设施（v0.2 MVP）

> 面向科研协作的非商业志愿算力聚合平台（类比 **Folding@home + Petals**）：无 K8s、无重型前端网页、零第三方强制依赖（纯 Python 3.10+ 标准库），通过 **SSH + CLI** 即可把多台异构机器（**华为昇腾 NPU / AMD A卡 / NVIDIA N卡 / CPU / 商业 API Token**）拼成一台异步社会仿真超算。

详细的文件与模块对照清单见：[FILE_MANIFEST.md](FILE_MANIFEST.md)。

---

## 核心特性

1. **零硬件代码侵入的异构接入**：开源微调 JEFF/JEV 模型在各类硬件上统一暴露 OpenAI 兼容端口（`vLLM` / `vLLM-Ascend` / `MindIE` / `vLLM-ROCm` / `llama.cpp` / 商业 API），同一份 `worker.py` 走天下。
2. **类区块链异步出块 + 有界异步窗口 $S$**：节点异步拉取社区微分区、交回 `DecisionTx` 进入 Mempool，中心 Sequencer 定时打包出块并写入 **16 叉稀疏 Merkle 增量状态链 + CRC32 WAL**，极端断电零数据损坏，还支持从任意历史区块**零拷贝反事实分叉（Counterfactual Fork）**。
3. **跨硬件一致性护栏**：入网 6 条金丝雀探针（JSD 门控 + Tokenizer 空格锚点校验）+ 3-Tier 概率抽取降级（`guided_logprobs` / `topk_logprobs` / `mc_sampling`）+ 后台异步抽检。
4. **科研机器友好**：内置 `nvidia-smi` / `npu-smi` / `rocm-smi` 自动礼让抢占（`--yield-on-busy`）、闲时运行窗口（`--active-hours`）与 API 额度上限（`--max-requests`）。
5. **内置 CheckList 行为公理评测套件**：一键输出 `DIR` / `INV` / `Transitivity` / `SamplingReliability` / `CrossHardwareMatrix`。

---

## 1 分钟快速体验（无需 GPU，纯标准库直接跑通）

```bash
# 在项目根目录直接运行全链路验证（模拟 N卡+昇腾+A卡+API 混跑 + 拒收故障卡 + 强杀掉线 + 断电撕裂 WAL 恢复 + 反事实分叉 + CheckList 评测）
python -m ssinfra demo
```

---

## SSH / CLI 实操指南

### 第一步：在中心机（无需显卡）启动 Coordinator

```bash
python -m ssinfra server start --host 0.0.0.0 --port 9000 --data-dir ./ssinfra_data --join-key lab_secret_2026
```

### 第二步：提交社会仿真实验

```bash
python -m ssinfra sim submit --server http://127.0.0.1:9000 --join-key lab_secret_2026 --config configs/exp_demo.json
```

### 第三步：各异构节点通过 SSH 接入算力池

#### A. NVIDIA N卡（作为参考基线节点）
```bash
# 1) 本地起 vLLM 暴露 OpenAI 兼容端口
vllm serve Qwen/Qwen2.5-7B-Instruct --enable-lora --lora-modules jeff-7b-v1=/path/to/lora --port 8000

# 2) 一条命令加入算力池
python -m ssinfra worker join \
  --server http://中心机IP:9000 --join-key lab_secret_2026 \
  --node-name lab-4090-ref --provider local_cuda --device RTX-4090 \
  --endpoint http://127.0.0.1:8000/v1 --model-id jeff-7b-v1 \
  --reference --yield-on-busy
```

#### B. 华为昇腾 NPU（Ascend 910B）
```bash
# 1) 使用官方 vLLM-Ascend 或 MindIE 镜像暴露 8000 端口（建议开启 BF16）
# 2) 用配置文件或 CLI 接入
python -m ssinfra worker join -c configs/worker_example.json
```

#### C. AMD A卡（ROCm / llama.cpp）
```bash
python -m ssinfra worker join \
  --server http://中心机IP:9000 --join-key lab_secret_2026 \
  --node-name lab-amd-7900xtx --provider local_rocm --device RX-7900XTX \
  --endpoint http://127.0.0.1:8000/v1 --model-id jeff-7b-v1 --yield-on-busy
```

#### D. 商业 API Token（带限流与额度上限）
```bash
python -m ssinfra worker join \
  --server http://中心机IP:9000 --join-key lab_secret_2026 \
  --node-name deepseek-api-pool --provider remote_api --device DeepSeek-API \
  --endpoint https://api.deepseek.com/v1 --api-key sk-xxxx \
  --serving-model deepseek-chat --chat-api \
  --rpm-limit 60 --max-requests 5000
```

#### E. 无显卡单机快速联调（Mock 模式）
```bash
python -m ssinfra worker join --server http://127.0.0.1:9000 --join-key lab_secret_2026 --node-name mock-ascend --provider local_npu --mock --mock-latency-ms 5
```

### 第四步：终端实时监控 & 反事实分叉 & CheckList 评测

```bash
# 终端实时看板
python -m ssinfra status --server http://127.0.0.1:9000 --watch

# 从第 2 个历史区块零拷贝分叉，注入新政策干预跑对照实验
python -m ssinfra sim fork \
  --server http://127.0.0.1:9000 --join-key lab_secret_2026 \
  --parent sim_policy_demo --new-sim sim_policy_cf --from-block 2 \
  --intervention-json '{"step":3,"end_step":6,"type":"strong_subsidy","strength":0.95}'

# 运行 CheckList 5 大公理评测（可加 --endpoint 测真实模型服务）
python -m ssinfra eval run
```
