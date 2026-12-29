# YuLan-OneSim & WonderEcon Deep Technical Audit & ssinfra v17.0 / SocietyIR v1.2 Integration Report

> **Date**: 2026-12-29 | **Systems Audited**: [`RUC-GSAI/YuLan-OneSim`](https://github.com/RUC-GSAI/YuLan-OneSim) & [`Planet-300894/WonderEcon`](https://github.com/Planet-300894/WonderEcon) (`v0.0.1`, arXiv:2612.24956v1)
> **Targets Upgraded**: `ssinfra` (`SocietyIR v1.2`, 240-Person Multi-Faceted Persona Pool, 7-Layer Hierarchical Schema Catalog, 252/252 tests) & `ssinfra-ui` (**Living UI v17.0**).

---

## 1. YuLan-OneSim Architecture & Visualization Audit (取之所长)

Direct inspection of 63 source files in `RUC-GSAI/YuLan-OneSim` reveals how its "AI Town" experience achieves intuitive process disclosure—and where `ssinfra` Living UI v17.0 deliberately surpasses it:

| Dimension | YuLan-OneSim Implementation | What We Adopted | How `ssinfra` Living UI v17.0 Surpasses It |
| :--- | :--- | :--- | :--- |
| **2D Micro-World Canvas** | PixiJS 8.9 + 4-layer Tiled map (`128×128`) + 3 heavy PNG sprite bundles (`bgrd-{0,1,2}.json`) | Spatial semantic zones, animated walking citizens, building **Hover X-Ray Cutaway** | Zero heavy PNG sprite bundles: crisp procedural 12×16 HiDPI pixel-art sprites + pastel daylight town + animated **double-entry ledger coin/policy transfer arcs** |
| **Speech & Cognitive Disclosure** | Icon-only speech bubbles (`bubble/1..4.png`); no inline memory/CoT tab in `CharacterDetailPanel` | Click-to-focus citizen + 1-on-1 agent interview chat + global `Broadcast` shock injection | **Readable floating frosted-glass bilingual text speech bubbles**, glowing `S1 Fast` cyan vs `S2 Slow` violet cognitive halos, live decision probability bars, memory timeline & Big Five/Prospect profile |
| **Layout & Co-Viewing** | Blocking 60%–90% modal `el-drawer` (`.event-blocker` freezes map); 5s REST metric polling | Rich multi-tab inspector + live event feed with clickable participant jump tags | **Non-blocking split-glass workspace**: Micro Pixel-World + Mind Inspector + 4 synchronized SVG Macro Sparklines visible simultaneously |
| **Replay & Determinism** | Client-side `setInterval` queue drain (`5s × (6-speed)`); no timeline scrubber or deterministic replay | Smooth multi-speed playback (`0.5×–4×`) | **Deterministic Tick `0…T` Timeline Scrubber** backed by `SocietyIR` Merkle state hashes & `Conservation Δ=0` verification |
| **Schema & Personas** | Flat profile JSON + ODD chat wizard + CSV import | Auto-generated typed UI controls & CSV/JSON cohort export | **7-Layer Hierarchical Schema (196 fields)** with explicit `必填 / 选填 / 缺省值` badges + **240-Person × 41-Attribute** empirically correlated Persona Pool |

---

## 2. WonderEcon Expressiveness Stress-Test & `SocietyIR v1.2` Upgrade

Direct line-by-line audit of `WonderEcon-code-v0.0.1.zip` (`156` agents: `100` LF households, `40` NLF households, `10` necessity firms, `2` luxury firms, `2` commercial banks, `1` central bank, `1` government; `13` monthly ticks across China's 2010–2011 PBOC rate-hiking cycle) exposed **5 structural expressiveness gaps** in `SocietyIR v1.1`. Rather than hardcoding WonderEcon, we resolved all 5 via minimal, generalizable `SocietyIR v1.2` primitives while preserving **Theorem 1 (Schedule Independence)**, **Theorem 2 (Exact Integer Double-Entry Conservation)**, and **Zero `eval()`**:

| WonderEcon Mechanism | `SocietyIR v1.1` Status | `SocietyIR v1.2` Generalizable Upgrade |
| :--- | :---: | :--- |
| **6 Sequential Intra-Tick Stages** (Policy → Balance Sheet → Loan → Labor/Prod → Dual Goods → Dual Stock & Deposit) | Missing (1 pass/tick) | Declarative **`clock.stages`** executing deterministic stage-scoped `(Observe→Decide→Admit→Resolve→Settle)` sub-rounds |
| **4 Decentralized Posted-Offer Markets** (Labor, Dual Goods, Loan, Deposit with KT loss-aversion + softmax-$\beta$ + multi-round clearing) | Missing | **`K12` (`std.match.posted_offer@1`)**: unified permutation-invariant posted-offer discrete-choice kernel with `AddressedRNG` Plackett-Luce ranking, 5 fill policies, VAT leg, and $\beta$-priority queues (fixing WonderEcon's own loan-market list-order bias!) |
| **Financial Contract Accrual, Production/R&D & Weighted Fiscal Transfers** (deposit/loan/mortgage interest, rollover, inventory minting, PIT/CIT/VAT, safety-net floor) | Partial / Missing | **`K13` (`std.finance.balance_sheet@1`)** + dynamic **`metadata.system_accounts`** (`@central_bank`, `@production_mint`, etc.) + integer `ceil_div` |
| **Subgroup Quintiles & Macro Aggregate Refresh** (`wealth_level` by LF/NLF, `scale_level`, `profit_rank`, GDP/CPI/inflation) | Missing | **`K14` (`std.aggregate.cross_section@1`)**: pure, zero-posting cross-sectional ranking & macro state refresh |
| **Dual-Stock Budget-Denominated Call Auction, Post-LLM Clamping & Player Mode Counterfactual** | Partial | **`K3`** `PRICE_SCORE` + `budget_denominated` buy orders; Phase-3 **`on_violation: "clamp"`** (`admit.clamped` facts); selective **`override_policies`** tape replay (`1` live agent vs `155` replayed agents) |

### Verified 13-Tick Native `SocietyIR v1.2` WonderEcon Results (`wonderecon_macroeconomy.societyir.json`)

Executed natively inside `societyir.ReferenceEngine` (`tests/test_wonderecon_v12.py` + `tests/test_viz_trace.py`):
- **Invariant & Conservation Audit**: **0 violations** across all 13 ticks; exact integer zero-drift across `cash`, `goods_necessity`, `goods_luxury`, `stock_necessity`, and `stock_luxury`.
- **Theorem 1 Schedule Independence**: **Bit-exact identical final Merkle state hash** under sequential vs. reversed/shuffled agent submission order.
- **Phase-3 Clamp & Player Mode Counterfactual**: Verified (`999 → 200` CB liquidity clamp + 1-vs-155 live household override).
- **All 6 Macroeconomic Stylized Facts (`pre: ticks 0..5` vs `post: ticks 6..12`) — 6/6 PASSED**:
  1. **DDM (Stock Price Index)**: `390.33 → 326.71` (`-16.30%`) — **PASS**
  2. **Okun's Law (Employment Rate)**: `96.00% → 78.86%` (`-17.14 pp`) — **PASS**
  3. **Credit Channel (Loan Volume)**: `916,800 → 398,605.7` (`-56.52%`) — **PASS**
  4. **Euler / Intertemporal Substitution (Deposit Flow)**: `428,474.5 → 777,689.3` (`+81.50%`, stock `+139.9%`) — **PASS**
  5. **IS Curve (GDP Proxy)**: `260,868.2 → 157,150.0` (`-39.76%`) — **PASS**
  6. **Phillips Curve (Goods Inflation)**: `+111.40 bp → -52.43 bp` (`-163.83 bp`) — **PASS**

---

## 3. Rich Multi-Faceted Persona Pool (`N = 240 × 41 Fields`) & Hierarchical Schema (`196 Fields`)

- **Persona Pool** ([persona_pool.json](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/societyir/personas/persona_pool.json) / [persona_pool.csv](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/societyir/personas/persona_pool.csv)): 240 unique individuals (60 per AGIL domain, 37 role archetypes) synthesizing PersonaHub, NVIDIA Nemotron-Personas, CFPS/GSS/WVS demographics, Bourdieu Capitals, Big Five OCEAN, Schwartz Values, and Kahneman-Tversky / Fehr-Schmidt behavioral parameters with verified realistic correlations (`education × cultural_capital r = +0.853`, `economic_capital × price_sensitivity r = -0.747`, `extraversion × social_capital r = +0.778`, `age × risk_aversion r = +0.534`).
- **Hierarchical Schema Catalog** ([SocietyIR_Hierarchical_Schema_Guide.md](file:///e:/01_%E7%A7%91%E7%A0%94/ssinfra/docs/SocietyIR_Hierarchical_Schema_Guide.md)): 7 layers, **196** typed fields (`31` Required / `165` Optional / `194` with defaults / `12` Quick-Mode fields), **14** kernels (`K1`–`K14`), **6** one-click presets, directly driving the Living UI v17.0 form builder and live `POST /api/societyir/run` backend.
