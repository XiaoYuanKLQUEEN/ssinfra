# ssinfra — Heterogeneous Volunteer Compute & Dual-Process Runtime for Large-Scale Social Simulation

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-2563EB?logo=python&logoColor=white" alt="Python 3.11+"/></a>
  <a href="#societyir-v12--wonderecon-verification"><img src="https://img.shields.io/badge/Pytest-287%2F287%20PASS-059669" alt="Pytest 287/287"/></a>
  <a href="docs/YuLan_OneSim_and_WonderEcon_Integration_Report.md"><img src="https://img.shields.io/badge/WonderEcon-6%2F6%20Macro%20Laws%20PASS-0891B2" alt="WonderEcon 6/6 PASS"/></a>
  <a href="societyir/personas/DATASET_CARD.md"><img src="https://img.shields.io/badge/CN--Personas-v5.0%20Nemotron%20Aligned-0369A1" alt="CN-Personas v5.0"/></a>
  <a href="paper/latex/paper_en.pdf"><img src="https://img.shields.io/badge/Paper-Bilingual%20LaTeX%20(EN%20%2F%20ZH)-D97706" alt="Bilingual LaTeX Paper"/></a>
  <a href="https://ssinfra.pages.dev"><img src="https://img.shields.io/badge/Live%20UI-ssinfra.pages.dev%20(v27.0)-1D4ED8" alt="Live UI Demo"/></a>
</p>

> **Zero-Kubernetes, pure-stdlib coordinator + adaptive System 1.5 inference runtime + deterministic `SocietyIR v1.3` social simulation engine + `SSInfra-CN-Personas-2026 v5.0` (`N=10,000`, 31 GB/T 2260 provinces, 135 columns, Nemotron-Personas aligned, 35/35 NBS/NHSA calibrated) + native WonderEcon macroeconomy + Living UI `v27.0`.**  
> Aggregate heterogeneous idle GPUs/NPUs (**NVIDIA H100 / RTX 5090 / Ascend 910B & 910C / AMD ROCm / CPU / OpenAI-compatible APIs**) into a single verifiable, schedule-invariant social simulator — linked live to our zero-dependency frontend [**`ssinfra-ui` v27.0**](https://github.com/XiaoYuanKLQUEEN/ssinfra-ui) ([Live Demo: `ssinfra.pages.dev`](https://ssinfra.pages.dev)).

<p align="center">
  <img src="paper/latex/figures/fig1_architecture_overview.png" alt="ssinfra Architecture Overview" width="92%"/>
</p>

### Living UI `v27.0` & `SSInfra-CN-Personas-2026 v5.0` Showcase ([`ssinfra.pages.dev`](https://ssinfra.pages.dev))

| Standard Schema · Pixel Mentor & Good/Bad Guide | Interactive 4-Tab Visual Handbook (`好例子 vs 坏例子`) |
| :---: | :---: |
| ![v27.0 Pixel Mentor Guide](docs/screenshots/v27_01_pixel_guide_schema.png) | ![v27.0 Visual Handbook](docs/screenshots/v27_02_handbook_good_bad.png) |
| **`SSInfra-CN-Personas-2026 v5.0` (Nemotron Aligned · 31 Provinces)** | **Interactive Observables & Parallel World A/B Studio** |
| ![v27.0 CN-Personas v5.0](docs/screenshots/v27_04_persondb_nemotron_v5.png) | ![v27.0 Observables Studio](docs/screenshots/v27_03_observables_interactive.png) |

> **Standalone Open-Source Dataset Repositories & Research Docs (2026)**:
> - **Standalone Population Dataset Repo (`SSInfra-CN-Personas-2026 v5.0.0`, Nemotron-Personas Aligned)**: https://github.com/XiaoYuanKLQUEEN/SSInfra-CN-Personas-2026 · Dataset Card: [`societyir/personas/DATASET_CARD.md`](societyir/personas/DATASET_CARD.md) (`N=10,000` · `31/31` GB/T 2260 provinces · GB/T 4754 industries · `6` multi-angle narrative slices · `135` columns · `35/35 [OK]` NBS 2025 & NHSA 2025 calibration · `0` contradictions)
> - **Standalone Primitives Dataset Repo (`SocietyIR-Primitives-2026 v1.3.0`)**: https://github.com/XiaoYuanKLQUEEN/SocietyIR-Primitives-2026 · Handbook: [`docs/SocietyIR_Primitive_Design_and_StepByStep_Guide_2026.md`](docs/SocietyIR_Primitive_Design_and_StepByStep_Guide_2026.md) · Word Edition: [`docs/SocietyIR_社会原语设计与逐步填写手册_2026.docx`](docs/SocietyIR_社会原语设计与逐步填写手册_2026.docx)
> - **Global 15-Dataset PersonDB Comparative Evaluation**: [`docs/PersonDB_Global_Benchmark_Evaluation_2026.md`](docs/PersonDB_Global_Benchmark_Evaluation_2026.md)
> - **Real Cloud GPU (`Tesla T4 · Qwen/Qwen2.5-3B-Instruct`) Custom Standard Schema E2E Run**: [`results/custom_schema_real_gpu_e2e_2026.json`](results/custom_schema_real_gpu_e2e_2026.json) (`325` calls, `114.88 tok/s`, Off-peak ATE `+54.73pp`, double-entry `points` `net_sum=0`)

---

## Real-Hardware Evolution & v11 Breakthroughs (Zero Mock)

All metrics below are measured directly on a **SenseCore 2 vCPU / 8 GiB coordinator (`sensecore-cpu`)** orchestrating live **NVIDIA H100 80GB HBM3** + **NVIDIA GeForce RTX 5090 32GB** pods across **>43,000 real LLM agent decisions** and **140,639 concurrent HTTP `/v1/status` polls** (**0.00% HTTP error rate**). See full report: [`results/Remote_FastSlow_RealHardware_Stress_Report.md`](results/Remote_FastSlow_RealHardware_Stress_Report.md).

| Stage / Engine | Core Architecture Change | H100 Fast S1 (`K=3` / `K=8`) | Dual-Card Burst (`N=1,024`) | RTX 5090 32GB OOM / Peak VRAM | Long-Memory 36 Entries (`5,476` chars) | HTTP `/v1/status` 48t P99 | Fidelity vs 9B Teacher |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v9 Baseline** | `YN-9b` $K\times$ Prefill + low gate + `auto_c=192` | `12.0` / `5.6 ag/s` | `22.5 ag/s` *(3-card, S2=82.9%)* | **291 OOMs** / `30.8 GB` | `8,284 ms` / `16,148 ms` *(+3 OOM)* | `1,044.8 ms` | Baseline (H100↔5090 JSD `2e-5–7e-5`) |
| **v10 Hardened** | 32GB `auto_c=64` + token budget + entropy+margin gate | `17.6` / `5.6 ag/s` | `16.6 ag/s` *(2-card, S2=47.1%)* | **0 OOMs** / `23.4 GB` | `8,470 ms` / `15,859 ms` *(0 OOM)* | `1,051.6 ms` | `6/6` dir hits, JSD −71% to −83% |
| **Route ① `v11-prefix-cache`** | **Zero-retrain exact LCP shared-prefix cache** across `Qwen3.5` hybrid `LinearAttentionLayer` + GQA KV + `request_queue_size=256` | **`34.8` / `21.0 ag/s`** (`1.97×` / `3.75×`) | **`32.3 ag/s`** (**`+94.6%`**) | **0 OOMs** / **`20.7 GB`** *(H100 −26.8 GB)* | **`3,884 ms` (`2.18×`)** / **`6,773 ms` (`2.34×`)** | **`118.2 ms`** (**`8.9×` ↓**) | **`mean JSD = 4.69e-6`**, **Top-1 `100.0%`** |
| **Route ② `v11-asymmetric`** | **H100 KL-distilled `Qwen3-1.7B` Fast S1** (`111.6s`) + co-located **`Qwen3.5-9B` Slow S2** | **`383.5` / `373.2 ag/s`** (**`31.9×` / `66.5×`** vs v9) | Single-pass **`2.61 ms/ag`** *(K-invariant)* | **`20.36 GB`** co-located *(fits 32GB 5090)* | Single-pass Prefill *(no $K\times$ blowup)* | Same v11 coordinator (`118.2 ms`) | **`val JSD = 0.00423`** (`−93.4%`), **Top-1 `96.18%`** |

> **Honest Status Note on Route ②**: `SSInfra-FastS1-Qwen3-1.7B-Distilled` training metrics (`pt-2q3uh9r0`), single-pass `383.5 ag/s` H100 throughput, and dual-card `20,360.3 MB` co-located VRAM residency are all verified and saved in [`results/route2_distill_1p7b_h100.json`](results/route2_distill_1p7b_h100.json). The final `v11asym` end-to-end HTTP S1–S8 rerun was interrupted when `sensecore-cpu` dropped SSH; once restarted, run `bash scripts/run_v11_route2_verify.sh` to append the HTTP suite JSON.

### Additional Key Metrics

- **Route ① Exact Equivalence Lab (`K=2/3/5/8`, H100 80GB)**: Token compute reduction `1.88×` / `2.59×` / `3.78×` / `5.06×`, `max JSD ≤ 4.18e-5`, `Top-1 = 100.0%` ([`route1_prefix_cache_h100.json`](results/route1_prefix_cache_h100.json)).
- **6-Scenario AGIL Validity (H100 ↔ RTX 5090)**: `6/6` directional matches across S1 / S1.5 / S2 (`med_jev_care`, `info_cascade`, `fin_market_run`, `workplace_org`, `campus_gov`, `market_ticket`); shock JSD vs pure S2 drops **71.0%–83.6%** (mean `0.03008 → 0.00630`); cross-card `mean JSD = 4.7e-5` (max `7.0e-5`), `Top-1 = 100%` ([`remote_v11_route1_prefixcache.json`](results/remote_v11_route1_prefixcache.json)).
- **Systems Scaling Foundations (`v3`–`v9`)**: Controlled multiplex-fold + hub-mirror + 3-tier memory ablation lifts `EIS` **`22.61×`** (`WAN 667.59 → 18.08 MB`, `36.9×`); 500-step memory stays $O(1)$ (`166` tok, `443.6×` storage reduction, `41,071×` cumulative WAN savings); vectorized core scales to **`100,000,000` interacting agents** at `13.0 B/agent` (`1.21 GB`, `S-TEPS = 35.3M`, `6,206.9×` EIS vs `SingleGraph-LP`).

---

## Architecture & `SocietyIR v1.2` + Native WonderEcon

### 1. Adaptive System 1.5 Dual-Process Engine
- **Fast-S1 Express Lane**: Either **Route ①** (`Qwen3.5-9B` zero-retrain exact token-level LCP prefix caching across `conv_states` / `recurrent_states` + GQA KV in [`deploy/serve_yn9b_pod.py`](deploy/serve_yn9b_pod.py)) or **Route ②** (KL-distilled `Qwen3-1.7B` single-pass scorer in [`deploy/serve_dual_asymmetric_pod.py`](deploy/serve_dual_asymmetric_pod.py)).
- **Dual-Gated Escalation (`H / Δ / Novelty`)**: Ambiguous, low-margin, or policy-shock states escalate cleanly to Slow-S2 `Qwen3.5-9B` deliberation (`100%` on novel shocks, `0%` after habituation `hab=2`).
- **Hardened Coordinator & Fault Tolerance**: Lock-free status snapshots (`ssinfra/coordinator/scheduler.py`), `request_queue_size=256` (`ssinfra/coordinator/server.py`), background worker lease heartbeats (`ssinfra/worker/agent_worker.py`), canary admission gating (`Grade A ≤ 0.020 / B ≤ 0.050`), fencing-token zombie `409` rejection, and `403/200` owner-scoped counterfactual fork isolation.

### 2. `SocietyIR v1.2` — Verification, WonderEcon Macroeconomy, Persona Pool & Schema Catalog
- **7-Phase Operational Semantics + Intra-Tick Stages (`clock.stages`)** ([`societyir/semantics/engine.py`](societyir/semantics/engine.py)):
  `P0 Activate → P1 Observe → P2 Decide → P3 Admit (+ Declarative Clamp) → P4 Resolve → P5 Settle → P6 Publish`, supporting multi-stage intra-tick interleaving and selective Player-Mode tape-override counterfactuals (`1` live agent vs `N-1` replayed agents).
- **14 Canonical Pure-Integer Kernels (`K1–K14`)** ([`societyir/kernels/`](societyir/kernels/__init__.py)):
  - Core `K1–K8`: `std.formula_budgeted@1`, `std.allocate.capacity@1`, `std.auction.uniform_call@1` (with `PRICE_SCORE` & `budget_denominated` buy orders), `std.lob.continuous@1`, `std.match.bilateral@1`, `std.rank.feed_exposure@1`, `std.vote.collective@1`, `std.flow.contagion@1`
  - Extensions `K9–K11`: `std.auction.sealed_bid@1`, `std.protocol.bargain@1`, `std.network.rewire@1`
  - **v1.2 Macroeconomic & Institutional Kernels `K12–K14`**: `std.match.posted_offer@1` (KT loss-aversion + `AddressedRNG` Plackett-Luce multi-round clearing + VAT), `std.finance.balance_sheet@1` (contract accrual, mortgage/loan rollover, production/R&D, fiscal transfers), `std.aggregate.cross_section@1` (subgroup quintiles & macro aggregates)
- **Native WonderEcon Benchmark (`6/6` Stylized Facts PASS)** ([`societyir/benchmarks/wonderecon_macroeconomy.societyir.json`](societyir/benchmarks/wonderecon_macroeconomy.societyir.json), audit: [`docs/YuLan_OneSim_and_WonderEcon_Integration_Report.md`](docs/YuLan_OneSim_and_WonderEcon_Integration_Report.md)):
  - Full 156-agent, 13-tick 5-market SFC macroeconomy runs natively with **0 invariant violations**, exact integer zero-drift conservation across 5 assets, bit-exact Theorem 1 schedule independence, and **6/6 macroeconomic laws passing** (`DDM -16.3%`, `Okun -17.1 pp`, `Credit -56.5%`, `Euler +81.5%`, `IS -39.8%`, `Phillips -163.8 bp`).
- **7-Layer Hierarchical Schema Catalog & 240-Person Multi-Faceted Persona Pool**:
  - **196 typed schema fields** (`31` Required / `165` Optional / `194` with defaults / `12` Quick-mode fields) + 6 presets in [`societyir/schema/hierarchical_catalog.py`](societyir/schema/hierarchical_catalog.py) & [`docs/SocietyIR_Hierarchical_Schema_Guide.md`](docs/SocietyIR_Hierarchical_Schema_Guide.md).
  - **240 empirically correlated personas × 41 attributes** (AGIL `4×60`, Big Five OCEAN, Bourdieu Capitals, Prospect Theory $\lambda$/risk/price/trust, CSV & JSON) in [`societyir/personas/`](societyir/personas/__init__.py) + process-disclosure trace exporter in [`societyir/viz_trace.py`](societyir/viz_trace.py).
- **Formal Guarantees**: **Theorem 1** schedule-invariant sparse Merkle roots, **Theorem 2** double-entry integer conservation with atomic rollback, and **CRN `AddressedRNG`** paired counterfactual forks (**`252/252` tests passing**).

---

## Quickstart

### 1. One-Minute Local Demo & Test Suite (No GPU Required)

```bash
# Run end-to-end heterogeneous simulation, failover, WAL recovery, fork & CheckList eval
python -m ssinfra demo

# Run full cross-platform verification suite (232/232 PASS)
pytest
```

### 2. Start the Coordinator (CPU-Only Node)

```bash
python -m ssinfra server start \
  --host 0.0.0.0 --port 9000 \
  --data-dir ./ssinfra_data \
  --join-key lab_secret_2026
```

### 3. Launch GPU Serving Pods (v11 Dual Routes)

#### Route ①: Zero-Retrain Exact PrefixCache (`YN-9b` / `Qwen3.5-9B`)
```bash
NODE_TAG=v11pc-h100-1 PORT=30131 HOLD_HOURS=1 \
  bash deploy/start_yn9b_pod.sh
```

#### Route ②: Asymmetric Dual-Model (`Qwen3-1.7B Distilled + Qwen3.5-9B`, `20.36 GB` VRAM)
```bash
NODE_TAG=asym-h100-1 PORT=30121 HOLD_HOURS=1 \
  bash deploy/start_dual_asymmetric_pod.sh
```

#### Generic Heterogeneous Worker Join (`CUDA / Ascend NPU / ROCm / API`)
```bash
python -m ssinfra worker join \
  --server http://<COORDINATOR_IP>:9000 --join-key lab_secret_2026 \
  --node-name lab-5090-01 --provider local_cuda --device RTX-5090 \
  --endpoint http://127.0.0.1:8000/v1 --model-id yn9b-generalist-final \
  --yield-on-busy
```

### 4. Connect the Living Dual-Process Frontend (`ssinfra-ui` v16.0)

- **Online Zero-Setup Demo**: **[https://ssinfra.pages.dev](https://ssinfra.pages.dev)**
- **Connect to Your Live Coordinator**:
  ```bash
  git clone https://github.com/XiaoYuanKLQUEEN/ssinfra-ui.git
  cd ssinfra-ui
  python serve_ui.py --host 0.0.0.0 --port 3000 --backend http://127.0.0.1:9000
  ```
  Or open `https://ssinfra.pages.dev/?api=https://<YOUR_COORDINATOR_ENDPOINT>`.

---

## Paper, Reports & Artifacts

| Artifact | Path |
| :--- | :--- |
| **English Paper (LaTeX / PDF)** | [`paper/latex/paper_en.pdf`](paper/latex/paper_en.pdf) · source: [`paper/latex/paper_en.tex`](paper/latex/paper_en.tex) |
| **Chinese Paper (LaTeX / PDF)** | [`paper/latex/paper_zh.pdf`](paper/latex/paper_zh.pdf) · markdown draft: [`paper/ssinfra_SYS_论文中文定稿_v11.md`](paper/ssinfra_SYS_论文中文定稿_v11.md) |
| **v9 → v11 Stress Report** | [`results/Remote_FastSlow_RealHardware_Stress_Report.md`](results/Remote_FastSlow_RealHardware_Stress_Report.md) |
| **Route ① PrefixCache JSON** | [`results/route1_prefix_cache_h100.json`](results/route1_prefix_cache_h100.json) · [`results/remote_v11_route1_prefixcache.json`](results/remote_v11_route1_prefixcache.json) · [`results/remote_v11_route1_http_edge.json`](results/remote_v11_route1_http_edge.json) |
| **Route ② 1.7B Distillation JSON** | [`results/route2_distill_1p7b_h100.json`](results/route2_distill_1p7b_h100.json) |
| **Authoritative Numbers Factsheet** | [`paper/FACTSHEET.md`](paper/FACTSHEET.md) |
| **File & Module Manifest** | [`FILE_MANIFEST.md`](FILE_MANIFEST.md) |

---

## Companion Repositories

| Repository | Role | URL |
| :--- | :--- | :--- |
| **`ssinfra`** *(this repo)* | Coordinator, heterogeneous workers, Route ①/② serving pods, `SocietyIR v1.1`, benchmarks & LaTeX paper | https://github.com/XiaoYuanKLQUEEN/ssinfra |
| **`ssinfra-ui`** | Zero-dependency **v16.0 Living Dual-Process Studio** frontend + Cloudflare Pages demo | https://github.com/XiaoYuanKLQUEEN/ssinfra-ui |
