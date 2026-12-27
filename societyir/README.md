# SocietyIR v1.0-rc1

**A Compositional, Effect-Typed Intermediate Representation for Reproducible Institutional Simulation**

`societyir` is a standalone, type-checked Python 3.11+ package implementing the **SocietyIR v1.0-rc1** specification, 8-stage static compiler, orthogonal pure-function resolution kernels (`K1–K8`), algebraic mechanism combinators, sparse multiplex graph primitives, exact integer fixed-point double-entry ledger, deterministic 7-phase `ReferenceEngine`, bilingual Natural-Language-to-IR compiler, and `ssinfra` distributed lowering bridge.

---

## Core Design Paradigm

SocietyIR enforces a **hard neuro-symbolic boundary** anchored by its first axiom:

$$\text{Intent} \;\neq\; \text{Outcome} \;\neq\; \text{Settlement}$$

Behavioral policies (rule-based, prospect-theoretic, or LLM oracles) observe only role-restricted, read-only state projections and emit typed **`Intent`** records—never mutating world state or balances directly. Institutions resolve competition via versioned pure-function kernels over recursively deep-frozen views (`FrozenView`) and fail-closed capability envelopes (`ResourceEnvelope`), committing verified double-entry integer journals atomically inside a 7-phase superdense logical clock $\lambda = (t, p, \mu)$.

To prevent opcode explosion across disparate social science domains, SocietyIR separates the language stack into three orthogonal tiers:

| Tier | Constituents | Key Guarantees |
| :--- | :--- | :--- |
| **L0 Core IR & SafeExpr DSL** | **15+1 Core Ops** (15 language ops + 1 runtime-only `Commit`) mapped 1-to-1 to 16 `EffectKind`s; zero-`eval()` bounded AST `SafeExpr` DSL (`256`-bit integer cap, static dimensional unit checking) | New domains never add L0 opcodes; static rejection of cross-unit arithmetic (`Money[CNY] + Money[USD]`), decision write effects, `WRITE_SKEW_CONFLICT`, and Tarjan `INSTITUTION_CYCLE`s |
| **Kernel Registry × Combinators** | **8 pure versioned kernels (`K1–K8`)** × **4 closed combinators** (`Sequential`, `Parallel`, `GroupBy`, `BoundedFixpoint`) | Deep-frozen `FrozenView`, fail-closed `ResourceEnvelope` (empty set = deny-all), structured `Certificate`s, monotonic `StalenessClass` derivation |
| **L1 Hygienic AGIL Macros** | **14 Parsons AGIL macros**: **10 `executable_verified`** + **4 `declarative_blueprint`** (`circuit_breaker`, `network_rewiring`, `reputation_ema_decay`, `endogenous_bank_run`) | 6 hygiene invariants (depth $\le 4$, node cap $\le 256$, capability/effect non-escalation, zero variable capture, registered adapters only, full `desugar_trace`) |
| **L2 Theoretical Population & Multiplex Graphs** | Parsons AGIL × Merton Role-Sets × Bourdieu 4-capital typing (`CapitalKind`) × Kahneman Dual-System; **7 sparse/implicit graph generators** (4 storage modes) + **5-layer `ExposureFunnel`** | Pure-integer Hamilton quotas; $O(E)$ CSR sparse graphs (`6.4 B/edge`) and zero-edge-materialization `IMPLICIT_DESCRIPTOR` broadcasts; addressed BLAKE2b counter PRNG with `CouplingGroup` CRN |

---

## Package Layout

```text
societyir/
├── __init__.py                        # Top-level public API exports
├── __main__.py                        # Module entry point: python -m societyir
├── cli.py                             # CLI subcommands: validate | run | lower | compile-nl
├── schema/
│   ├── societyir_v1.schema.json       # JSON Schema Draft 2020-12 (19 top-level blocks)
│   ├── types.py                       # 15+1 CORE_OPS, 16 EffectKinds, LedgerKind, StalenessClass, ExecutionPolicy, UnitSpec
│   └── expr_dsl.py                    # Zero-eval SafeExprEvaluator & static dimensional unit checker
├── compiler/
│   ├── validator.py                   # 8-stage static compiler: compile_world() -> CompiledWorld
│   ├── desugar.py                     # 14 hygienic L1 AGIL macros (10 executable + 4 blueprint) & 6 registered adapters
│   ├── typecheck_effects.py           # Compiler-inferred effects, agency-institution separation, Tarjan SCC, write-skew check
│   └── nl_compiler.py                 # Bilingual (ZH/EN) NL-to-SocietyIR compiler + compile-verify-repair loop
├── kernels/
│   ├── protocol.py                    # ResolutionKernel, FrozenView, ResourceEnvelope, ResolutionPlan, 4 Combinators
│   ├── allocation_formula.py          # K1 FormulaBudgetedKernel, K2 CapacityAllocationKernel
│   ├── auction_lob.py                 # K3 UniformCallAuctionKernel, K4 ContinuousLOBKernel
│   └── matching_rank_vote.py          # K5 BilateralMatchingKernel, K6 FeedRankingExposureKernel, K7 CollectiveChoiceKernel, K8 ComplexContagionFlowKernel
├── experiment/
│   ├── random_streams.py              # AddressedRNG (BLAKE2b counter-based PRNG) & CRN CouplingGroup streams
│   ├── oracle_tape.py                 # OracleTape, R1 ReplayTapePolicy, RulePolicy, ProspectTheoryPolicy, LLMOracleAdapter
│   ├── graphs.py                      # 7 sparse/implicit multiplex graph generators (CSR, GROUP_MAILBOX, IMPLICIT_DESCRIPTOR, EPHEMERAL_TICK) + 5-layer ExposureFunnel
│   └── population.py                  # Pure-integer Hamilton quotas, conditional attribute DAG, AGIL/Merton/Bourdieu population builder
├── semantics/
│   ├── logical_time.py                # SuperdenseTime (t, p, mu) & deterministic EventQueue
│   ├── ledger.py                      # FixedPointLedger (4 LedgerKinds, 6 @system accounts, exact integer zero-sum journals)
│   ├── snapshot.py                    # SocietyIR Canonical JSON v1 (RFC 8785 UTF-16BE key order), SemanticSnapshot, MerkleTrajectoryLedger
│   ├── engine.py                      # 7-phase ReferenceEngine, full-tick internal-state rollback, fork_and_intervene(), visit-order invariance checker
│   └── ssinfra_lowering.py            # lower_to_ssinfra_plan(), ConsistencyContract, monotonic StalenessClass & HubMirror descriptors
└── benchmarks/
    ├── run_all_benchmarks.py          # Read-only master RC1 evaluation, CRN counterfactuals & 10K scaling CLI
    ├── stock_exchange_twinmarket.societyir.json
    ├── medical_insurance_reform.societyir.json
    ├── labor_housing_matching.societyir.json
    ├── collective_governance_ostrom.societyir.json
    ├── xiaohongshu_media_feed.societyir.json
    └── opinion_complex_contagion.societyir.json
```

Regression and adversarial release-gate suites live in `../tests/` (**127/127 passed**):
- `tests/test_societyir.py` (**58** core unit tests)
- `tests/test_rc1_release_gates.py` (**40** adversarial RC1 release gates: G1–G5 + H5 + H6)
- `tests/test_macro_semantic_equivalence.py` (**18** tests: 10-macro domain-state mutation checks, 3-domain L1/L0 observational equivalence tests, tier audit & CLI end-to-end checks)
- `tests/test_nl_compiler.py` (**11** NL-to-IR & compile-verify-repair tests)

---

## Prerequisites

- **Python**: `3.11+` (verified on Python `3.11.9`)
- **Required third-party packages**: `jsonschema` (Draft 2020-12 validator) and `pytest` (for running the test suite). All graph generators, ledgers, cryptographic hashes (`hashlib.blake2b` / `sha256`), and kernels use the Python standard library with zero heavy runtime dependencies.

Run commands from the repository root (`ssinfra/`):

```powershell
# Verify all 127 automated tests (core, RC1 gates, 10-macro checks, 3-domain L1/L0 equivalence, CLI & NL compiler, ~24s)
python -m pytest tests/ -q

# Run the built-in CLI (validate, run, lower, compile-nl)
python -m societyir validate societyir/benchmarks/medical_insurance_reform.societyir.json
python -m societyir run societyir/benchmarks/stock_exchange_twinmarket.societyir.json --ticks 5 --verify-r1 --verify-visit-order
python -m societyir lower societyir/benchmarks/collective_governance_ostrom.societyir.json --shards 4
python -m societyir compile-nl "医保报销比例从70%提高到80%，比较农村低收入群体就医公平与基金支出" --dry-run-ticks 3

# Run the complete read-only RC1 master benchmark suite (6 domains + 4 CRN counterfactuals + 10K scaling, ~2 min)
python -m societyir.benchmarks.run_all_benchmarks --output ./rc1_benchmark_report.json
```

---

## Python API Quickstart

### 1. Compile, Simulate, Verify Visit-Order Invariance & Replay Bit-Exactly (R1)

```python
from societyir import (
    ExecutionPolicy,
    ReferenceEngine,
    ReplayTapePolicy,
    compile_world,
    lower_to_ssinfra_plan,
)
from societyir.benchmarks import load_benchmark_spec

# 1. Load and statically compile a SocietyIR v1.0 specification (8-stage compiler)
spec = load_benchmark_spec("medical_insurance_reform.societyir.json")
compiled = compile_world(spec)
print("world_id:", compiled.world_id)
print("ir_digest:", compiled.ir_digest[:16])
print("execution_order:", compiled.execution_order)
print("staleness_map:", compiled.staleness_map)

# 2. Execute on the deterministic 7-phase ReferenceEngine
engine = ReferenceEngine(compiled)
result = engine.run(ticks=10)
assert result.invariant_violations == []
print("merkle_root:", result.merkle_root[:16], "| facts:", result.facts_count)

# 3. Verify single-node agent visit-order invariance (metamorphic test for H1)
inv = ReferenceEngine.verify_agent_visit_order_invariance(compiled, ticks=10)
assert inv.equivalent and inv.merkle_root_sequential == inv.merkle_root_reordered

# 4. Bit-exact R1 replay with strict observation-digest verification
replay_engine = ReferenceEngine(
    compiled,
    execution_policy=ExecutionPolicy(replay_profile="R1_EXACT_REPLAY"),
    policies=ReplayTapePolicy(result.oracle_tape, strict_obs_check=True),
)
replay_result = replay_engine.run(ticks=10)
assert replay_result.merkle_root == result.merkle_root

# 5. Lower to a mechanism-aware ssinfra distributed execution plan (monotonic staleness checked)
plan = lower_to_ssinfra_plan(
    compiled,
    ExecutionPolicy(num_shards=4, hub_mirroring=True, logical_observation_lag=0),
)
print("strictest_staleness_class:", plan["strictest_staleness_class"])
print("effective_max_staleness_S:", plan["effective_max_staleness_S"])
```

### 2. Paired CRN Counterfactual Intervention (`fork_and_intervene`)

```python
from societyir import ReferenceEngine, compile_world
from societyir.benchmarks import load_benchmark_spec

# Ostrom CPR Governance: flip K7 abstention_mode on identical ballots at fork_tick=1
spec = load_benchmark_spec("collective_governance_ostrom.societyir.json")
compiled = compile_world(spec)
engine = ReferenceEngine(compiled)
engine.run(ticks=12)

cf = engine.fork_and_intervene(
    fork_tick=1,
    intervention_patch={
        "institutions": {
            "governance_vote": {"params": {"abstention_mode": "count_as_no"}}
        }
    },
    end_tick=12,
    coupling_group="crn_ostrom",
)
assert cf.pre_fork_delta_max == 0.0
assert cf.baseline.invariant_violations == []
assert cf.treatment.invariant_violations == []
print("Baseline CPR version:", cf.baseline.final_snapshot.institution_versions["cpr_compute_commons"])
print("Treatment CPR version:", cf.treatment.final_snapshot.institution_versions["cpr_compute_commons"])
```

### 3. Natural-Language-to-SocietyIR Compilation (`compile_from_nl`)

```python
from societyir.compiler.nl_compiler import compile_from_nl

# Deterministic offline compilation + 8-stage static check + 3-tick ReferenceEngine dry-run
res = compile_from_nl(
    "Build a 10,000-agent stock call auction with 20% price limits, 3% social circle density, and a positive shock on day 5."
)
assert res.verified_dry_run is True
print("archetype:", res.domain_archetype)
print("ir_digest:", res.compiled_world.ir_digest[:16])
print("dry_run_merkle:", res.dry_run_merkle_root[:16])

# Also accepts a pluggable llm_callable(prompt, structured_error_feedback) -> spec_dict
# for automatic compile-verify-repair loops up to max_repair_rounds.
```

---

## Six Canonical Cross-Domain Benchmarks (RC1 Verified)

All 6 read-only `.societyir.json` specifications run on the **same `ReferenceEngine` using default built-in policies**, achieving **0 invariant violations**, **0 ledger/rounding conservation drift**, **6/6 monotonic staleness lowering**, **6/6 single-node visit-order invariance**, and **6/6 bit-exact R1 tape replay** (verified in `rc1_all_6_benchmarks_results.json`):

| # | Benchmark (`societyir/benchmarks/`) | Scale ($N \times T$) | Kernel / Macro | Lowered Staleness ($S_{\max}$) | Verified Key Metrics (`0` Violations / `0` Drift) | `ir_digest` / `merkle_root` (12 hex) |
| :-: | :--- | :---: | :--- | :---: | :--- | :--- |
| 1 | `stock_exchange_twinmarket.societyir.json` | $1{,}000 \times 10$ | `macro.stock_call_auction@1` → **K3** | `STRICT_LOGICAL_BATCH` (`0`) | `24,925` shares (`242,679,471¢`); prices `10,059→10,067→null(0 vol)→8,200`; Tick-5 shock triggers panic (`1,000` delivered / `444` absorbed); `0/0` cash & share drift | `885d23320550` / `56547aff91e5` |
| 2 | `medical_insurance_reform.societyir.json` | $259 \times 10$ | `Seq(GroupBy(K2), K1)` | `STRICT_LOGICAL_BATCH` (`0`) | `796` treated / `1,335` demand (`539` unmet); `rural_low` `256` (`32.16%`); bills `9,779,900¢`, insurer `7,020,720¢`, patient `2,759,180¢`; `rounding_drift_max=0`; `v1→v2` (`8000 bp`) | `a42964314238` / `4f10bdd440e9` |
| 3 | `labor_housing_matching.societyir.json` | $140 \times 5$ | **K5** (Gale–Shapley DA) | `STRICT_LOGICAL_BATCH` (`0`) | `97` stable matches/tick (`485` total contracts, `97` persisted); **`max_blocking_pairs = 0`** across all 5 ticks; `65,900,000¢` wages settled | `43e27158e139` / `17d7bbe45620` |
| 4 | `collective_governance_ostrom.societyir.json` | $40 \times 12$ | **K7** (Vote) + **K8** (CPR) | `STRICT_LOGICAL_BATCH` (`0`) | Default run referendum `26Y/10N/4A` (`denom=36`) PASSED & ENACTED (`v1→v2`); `1,730` harvested; `196,200¢` fines (`58` violators); `0` unmatched intents | `2982d4b17434` / `eaf56b14d808` |
| 5 | `xiaohongshu_media_feed.societyir.json` | $60 \times 10$ | **K6** (Top-$K$ Feed + Viral Pools) | `DYNAMIC_TIGHTEN` (`1`*) | `3,734` total exposures; focal post `108` exposures; `28` posts published; `2` posts promoted to viral pool | `0bdb1a528893` / `2b01a65794c5` |
| 6 | `opinion_complex_contagion.societyir.json` | $48 \times 12$ | **K8** (Double-Buffered Contagion) | `DYNAMIC_TIGHTEN` (`1`*) | Adoption reaches `47/47` (`100.0%`); official media node remains immune; `0` attention conservation drift | `ad84425d0cf2` / `d5a217f40c60` |

*\*Note: $S_{\max}=1$ for Benchmarks 5 & 6 is the lowered distributed plan's allowed lag upper bound; single-node `ReferenceEngine` executes at exact $S=0$.*

### Highlighted CRN Counterfactual & Scaling Results (RC1 Verified)

- **Medical Insurance `70% → 80%` CRN Reform (`fork_tick=5`, `pre_fork_delta_max = 0.0`)**: Demand rises `635 → 695` (`+60`), `rural_low` treated visits rise `105 → 131` (`+26`, equity share `26.18% → 32.43%`, **`+6.24 pp`** exact from `131/404 − 105/401`), insurer payouts rise `+508,970¢` and pool balance changes by exact **`-508,970¢`** (`8,427,210¢ → 7,918,240¢`) with `0` rounding drift on total cash supply `39,253,887¢`.
- **Medical 4-Mechanism Swap (10 ticks, zero code changes, `0` drift)**: Swapping K2 rules on the same world exposes the clinical efficiency–equity frontier: `priority_score(severity_bp)` maximizes mean treated severity (**`7,123.36 bp`**, `+707.00 bp` over `seeded_lottery`'s `6,416.36 bp`), whereas `priority_score(-income)` maximizes `rural_low` equity share (**`42.45%`**, reducing rural deferrals from `116` to **`3`**).
- **Ostrom Abstention-Mode Counterfactual (`fork_tick=1`, identical ballots `22Y/12N/6A`, quorum `50%`, threshold `>55%`)**: Flipping K7 `abstention_mode` from `exclude_from_denom` (`22/34 = 64.71% > 55%` → `PASSED`, `v2`) to `count_as_no` (`22/40 = 55.00% ≯ 55%` → `REJECTED`, `v1` open access) causes commons exhaustion **3 ticks earlier** (Tick 4 vs. Tick 7), reducing cumulative harvest by **`-238` GPU-h** (`1,722 → 1,484`) and fines from `163,200¢` (`48` violators) to `0¢`.
- **Xiaohongshu `#Shenzhen` Geo-Tag & Complex Contagion Debunk**: Adding `#Shenzhen` lifts focal post exposures by **`+72.82%`** (`103 → 178`, `total_feed_exposures_delta = 0`); a Tick-3 authoritative debunk cuts rumor adoption from **`100.0%` (`47/47`) to `36.17%` (`17/47`)**, protecting `30` citizens (`-63.83%`).
- **10,000-Agent Call Auction & 50,000-Agent Sparse Multiplex Graph Scaling**:
  - `stock_exchange_twinmarket` scaled to **$N=10{,}000$, $T=7$**: compiles in **`6.2 ms`**, initializes in **`0.92 s`**, executes in **`34.62 s`** (`205,242` shares / `2,044,974,836¢` traded, `0` cash/share drift, `0` violations), with `999,900` logical broadcast edges requiring **`0` materialized edges**.
  - Sparse graph micro-benchmarks at **$N=50{,}000$, $\bar{d}=10$** (`r3_scale_and_coverage_results.json`): `sbm_community` builds `500,746` edges in **`735.4 ms`** / **`3.06 MiB`** (**`3,416×`** faster than extrapolated naive $O(N^2)$ `2,512.5 s`, **`780×`** smaller than dense `uint8` `2,384.2 MiB`); `sparse_erdos_renyi` builds `500,102` edges in **`756.0 ms`** / **`3.05 MiB`** (**`3,323×`** speedup, **`781×`** memory reduction); empirical log-log scaling slopes are `1.01–1.07` vs. `2.03` for naive $O(N^2)$.

---

## Scope, Boundaries & Release Transparency

SocietyIR v1.0-rc1 is audited under strict non-overclaiming standards:
1. **Discrete Institutional Scope (`C4` Boundary)**: Continuous-space $\mathbb{R}^2/\mathbb{R}^3$ social-force physics (e.g., Helbing & Molnár 1995) is intentionally classified as **`C4` (Out of Scope)** rather than forced into discrete institutional IR. In the 12-model static adaptation audit, `10/12` (`83.33%`) compile with built-in ops/macros (`C0+C1`), `11/12` (`91.67%`) including custom pure kernel `C2` (`Schelling`), `0` require new Core Ops (`C3=0`), and `1` is `C4`.
2. **Single-Node Reference Semantics vs. Multi-Machine Distributed Execution**: RC1 verifies all 6 benchmarks on the single-node `ReferenceEngine` (including visit-order invariance) and emits monotonically validated `ssinfra` distributed lowering plans (`plan_version="1.0-beta"`). End-to-end multi-machine execution, network fault injection, and WAL crash-recovery differential testing are scheduled for v1.1.
3. **Rollback & Determinism Boundaries**: Full-tick exception rollback restores all captured internal engine state (verified via `complete_state_digest()`), excluding external LLM API side effects or opaque stateful custom policies. Bit-exact `R1_EXACT_REPLAY` requires a recorded `OracleTape` with `strict_obs_check=True`; cross-GPU live LLM sampling falls under `R3_DISTRIBUTIONAL` equivalence testing rather than bit-exact replay.
4. **Canonical Serialization**: `SocietyIR Canonical JSON v1` enforces RFC 8785 UTF-16BE key sorting, rejects `NaN`/`Inf`, and normalizes `±0.0 → 0`; non-ledger statistical floats use Python's deterministic shortest representation, while all conserved resources use exact arbitrary-precision integers.
