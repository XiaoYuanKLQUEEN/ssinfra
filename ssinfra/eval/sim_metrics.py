"""ssinfra v4 Universal Computable Social-Simulation Infra Benchmark Metrics.

Upgraded through Loop 1 mathematical audit (gpt-6.3-astra + Antigravity):
1. Reference-Normalized Effective Interactive Score (EIS*):
       EIS* = (E / W) * (R / (R + O)) = (E * R) / ((C + O) * (R + O))
   where:
     - E = delivered unique logical social interactions (edges)
     - C = actual measured cognitive compute time [s]
     - O = exposed critical-path infrastructure overhead [s] (W = C + O)
     - R = fixed reference cognitive replay time [s] on the identical benchmark workload
   Provably strictly monotonic in BOTH compute speedup (dEIS*/dC < 0) and overhead
   reduction (dEIS*/dO < 0) across EVERY regime (Compute-Bound AND Comm-Bound),
   zero tunable weights, E=0 => 0, O->inf => 0, O=0 => S-TEPS, C=R => legacy EIS!

2. Stratified Comprehensive Simulation Complexity Index (Omega*):
       Omega* = Sum_{t, k} C_{k,t} * (1 + log2(1 + d_{k,t} * phi_{k,t})) * (1 + log2(1 + H_eff_{k,t}))
   Eliminates cross-tier topology-to-FLOPs inflation when mixing Tier-0 rules with LLM tiers.
   When a single homogeneous tier runs, Omega* == legacy Omega identically.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence


def compute_hub_skewness(degrees: Sequence[float]) -> Dict[str, float]:
    """Compute exact network degree moments and zero-hyperparameter hub skewness phi_hub."""
    n = len(degrees)
    if n == 0:
        return {"mean_degree": 0.0, "max_degree": 0.0, "std_degree": 0.0, "cv": 0.0, "phi_hub": 1.0}
    s1 = 0.0
    s2 = 0.0
    d_max = 0.0
    for d in degrees:
        df = float(d)
        s1 += df
        s2 += df * df
        if df > d_max:
            d_max = df
    mean_d = s1 / n
    mean_d2 = s2 / n
    if mean_d <= 1e-12:
        return {"mean_degree": 0.0, "max_degree": 0.0, "std_degree": 0.0, "cv": 0.0, "phi_hub": 1.0}
    var_d = max(0.0, mean_d2 - mean_d * mean_d)
    std_d = math.sqrt(var_d)
    cv = std_d / mean_d
    phi_hub = mean_d2 / (mean_d * mean_d)
    return {
        "mean_degree": round(mean_d, 4),
        "max_degree": round(d_max, 2),
        "std_degree": round(std_d, 4),
        "cv": round(cv, 4),
        "phi_hub": round(phi_hub, 4),
    }


def estimate_agent_step_flops(
    model_params: float = 0.0,
    tokens_in: float = 0.0,
    tokens_mem: float = 0.0,
    tokens_out: float = 0.0,
    tokens_tool: float = 0.0,
    rule_ops: float = 0.0,
) -> float:
    """First-order per-agent per-step cognitive FLOPs (2*P per token + ALU rule ops)."""
    llm_flops = 2.0 * float(model_params) * (
        float(tokens_in) + float(tokens_mem) + float(tokens_out) + float(tokens_tool)
    )
    return float(rule_ops) + llm_flops


@dataclass
class TierComplexitySlice:
    """Per-cognitive-tier telemetry slice for Stratified Omega* computation."""

    tier_name: str
    num_agents: int
    total_cognitive_flops: float
    mean_active_degree: float
    phi_hub: float
    effective_memory_horizon: float

    def compute_omega_slice(self) -> float:
        h_fac = 1.0 + math.log2(1.0 + max(0.0, self.mean_active_degree) * max(1.0, self.phi_hub))
        v_fac = 1.0 + math.log2(1.0 + max(0.0, self.effective_memory_horizon))
        return float(self.total_cognitive_flops) * h_fac * v_fac


@dataclass
class StepTimingBreakdown:
    """Critical-path wall-clock decomposition (seconds)."""

    t_think: float = 0.0
    t_comm: float = 0.0
    t_sync: float = 0.0
    t_mem_io: float = 0.0
    t_sched: float = 0.0
    t_fault: float = 0.0
    measured_wall_override: Optional[float] = None  # Use real outer wall clock under async overlap!

    @property
    def t_overhead(self) -> float:
        if self.measured_wall_override is not None:
            return max(0.0, self.measured_wall_override - self.t_think)
        return self.t_comm + self.t_sync + self.t_mem_io + self.t_sched + self.t_fault

    @property
    def t_wall(self) -> float:
        if self.measured_wall_override is not None:
            return max(self.measured_wall_override, 1e-12)
        return self.t_think + self.t_overhead

    def add(self, other: "StepTimingBreakdown") -> None:
        self.t_think += other.t_think
        self.t_comm += other.t_comm
        self.t_sync += other.t_sync
        self.t_mem_io += other.t_mem_io
        self.t_sched += other.t_sched
        self.t_fault += other.t_fault
        if other.measured_wall_override is not None:
            self.measured_wall_override = (self.measured_wall_override or 0.0) + other.measured_wall_override

    def to_dict(self) -> Dict[str, float]:
        tw = max(self.t_wall, 1e-12)
        ovh = self.t_overhead
        return {
            "t_think_s": round(self.t_think, 6),
            "t_comm_s": round(self.t_comm, 6),
            "t_sync_s": round(self.t_sync, 6),
            "t_mem_io_s": round(self.t_mem_io, 6),
            "t_sched_s": round(self.t_sched, 6),
            "t_fault_s": round(self.t_fault, 6),
            "t_overhead_s": round(ovh, 6),
            "t_wall_s": round(tw, 6),
            "pct_think": round(100.0 * min(tw, self.t_think) / tw, 2),
            "pct_comm": round(100.0 * self.t_comm / tw, 2),
            "pct_sync": round(100.0 * self.t_sync / tw, 2),
            "pct_mem_io": round(100.0 * self.t_mem_io / tw, 2),
            "pct_sched": round(100.0 * self.t_sched / tw, 2),
            "pct_fault": round(100.0 * self.t_fault / tw, 2),
        }


@dataclass
class SimRunTelemetry:
    """Raw observable counters collected from any social simulation run."""

    name: str
    num_agents: int
    num_steps: int
    num_workers: int = 1
    num_graph_layers: int = 1
    mean_active_degree: float = 0.0
    phi_hub: float = 1.0
    max_degree: float = 0.0
    memory_horizon_steps: float = 0.0
    total_cognitive_flops: float = 0.0
    total_delivered_edges: int = 0
    total_logical_social_bytes: int = 0
    total_physical_cross_node_bytes: int = 0
    total_memory_bytes_peak: int = 0
    cut_ratio: float = 0.0
    timing: StepTimingBreakdown = field(default_factory=StepTimingBreakdown)
    reference_think_s: Optional[float] = None  # Fixed workload reference R for strictly monotonic EIS*
    tier_slices: List[TierComplexitySlice] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SimBenchmarkReport:
    """Computed Stratified Omega*, Legacy Omega, Reference-Normalized EIS*, and Legacy EIS."""

    name: str
    num_agents: int
    num_steps: int
    num_workers: int
    num_graph_layers: int

    # Complexity Indices
    total_cognitive_flops: float
    mean_agent_step_flops: float
    mean_active_degree: float
    phi_hub: float
    max_degree: float
    memory_horizon_steps: float
    horizontal_coupling_factor: float
    vertical_memory_factor: float
    omega_total: float                   # Legacy aggregate Omega
    omega_stratified: float              # Upgraded Stratified Omega* (zero cross-tier inflation!)
    omega_per_step: float
    omega_rate_per_sec: float
    frontier_x_individual: float
    frontier_y_population: float

    # Interactive Efficiency Scores (Upgraded EIS* + Backwards-Compat Legacy EIS)
    reference_think_s: float
    exposed_overhead_s: float
    eta_eff: float                       # Legacy C / W
    eta_ref: float                       # Upgraded R / (R + O)
    eta_loss: float
    s_teps: float
    b_soc_mbps: float
    aeps: float
    eis_edges: float                     # Legacy S-TEPS * (C / W)
    eis_ref_edges: float                 # Upgraded EIS* = S-TEPS * (R / (R + O))
    eis_mbps: float
    eis_ref_mbps: float

    # Diagnostic Locality & Memory
    cut_ratio: float
    locality_amplification: float
    bytes_per_agent_peak: float
    physical_cross_node_mb: float
    logical_social_mb: float
    timing: Dict[str, float]
    tier_breakdown: List[Dict[str, Any]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_sim_metrics(tel: SimRunTelemetry) -> SimBenchmarkReport:
    """Compute exact Omega*, EIS*, and legacy metrics from raw telemetry."""
    n = max(1, int(tel.num_agents))
    t = max(1, int(tel.num_steps))
    t_wall = max(tel.timing.t_wall, 1e-9)
    t_think = max(0.0, tel.timing.t_think)
    t_ovh = max(0.0, tel.timing.t_overhead)
    r_ref = float(tel.reference_think_s) if (tel.reference_think_s is not None and tel.reference_think_s > 0) else max(t_think, 1e-9)

    c_total = float(tel.total_cognitive_flops)
    c_bar = c_total / (n * t)

    d_act = max(0.0, float(tel.mean_active_degree))
    phi_hub = max(1.0, float(tel.phi_hub))
    h_mem = max(0.0, float(tel.memory_horizon_steps))

    h_factor = 1.0 + math.log2(1.0 + d_act * phi_hub)
    v_factor = 1.0 + math.log2(1.0 + h_mem)

    omega_total = c_total * h_factor * v_factor
    tier_breakdown: List[Dict[str, Any]] = []
    if tel.tier_slices:
        omega_strat = 0.0
        for sl in tel.tier_slices:
            om_s = sl.compute_omega_slice()
            omega_strat += om_s
            tier_breakdown.append(
                {
                    "tier_name": sl.tier_name,
                    "num_agents": sl.num_agents,
                    "cognitive_flops": sl.total_cognitive_flops,
                    "mean_active_degree": round(sl.mean_active_degree, 3),
                    "phi_hub": round(sl.phi_hub, 3),
                    "effective_memory_horizon": round(sl.effective_memory_horizon, 2),
                    "omega_slice": om_s,
                }
            )
    else:
        omega_strat = omega_total

    omega_per_step = omega_strat / t
    omega_rate = omega_strat / t_wall

    frontier_x = c_bar * v_factor
    frontier_y = n * h_factor

    eta_eff = max(0.0, min(1.0, t_think / t_wall))
    eta_ref = max(0.0, min(1.0, r_ref / max(r_ref + t_ovh, 1e-12)))
    eta_loss = 1.0 - eta_ref

    s_teps = float(tel.total_delivered_edges) / t_wall
    b_soc_mbps = (float(tel.total_logical_social_bytes) * 8.0) / (t_wall * 1e6)
    aeps = float(n * t) / t_wall

    eis_edges = s_teps * eta_eff
    eis_ref_edges = s_teps * eta_ref
    eis_mbps = b_soc_mbps * eta_eff
    eis_ref_mbps = b_soc_mbps * eta_ref

    phys_bytes = max(1, int(tel.total_physical_cross_node_bytes))
    loc_amp = float(tel.total_logical_social_bytes) / float(phys_bytes) if tel.total_logical_social_bytes > 0 else 1.0

    return SimBenchmarkReport(
        name=tel.name,
        num_agents=n,
        num_steps=t,
        num_workers=max(1, int(tel.num_workers)),
        num_graph_layers=max(1, int(tel.num_graph_layers)),
        total_cognitive_flops=c_total,
        mean_agent_step_flops=c_bar,
        mean_active_degree=round(d_act, 4),
        phi_hub=round(phi_hub, 4),
        max_degree=round(float(tel.max_degree), 2),
        memory_horizon_steps=round(h_mem, 2),
        horizontal_coupling_factor=round(h_factor, 4),
        vertical_memory_factor=round(v_factor, 4),
        omega_total=omega_total,
        omega_stratified=omega_strat,
        omega_per_step=omega_per_step,
        omega_rate_per_sec=omega_rate,
        frontier_x_individual=frontier_x,
        frontier_y_population=frontier_y,
        reference_think_s=round(r_ref, 6),
        exposed_overhead_s=round(t_ovh, 6),
        eta_eff=round(eta_eff, 6),
        eta_ref=round(eta_ref, 6),
        eta_loss=round(eta_loss, 6),
        s_teps=round(s_teps, 2),
        b_soc_mbps=round(b_soc_mbps, 4),
        aeps=round(aeps, 2),
        eis_edges=round(eis_edges, 2),
        eis_ref_edges=round(eis_ref_edges, 2),
        eis_mbps=round(eis_mbps, 4),
        eis_ref_mbps=round(eis_ref_mbps, 4),
        cut_ratio=round(float(tel.cut_ratio), 4),
        locality_amplification=round(loc_amp, 2),
        bytes_per_agent_peak=round(float(tel.total_memory_bytes_peak) / n, 2),
        physical_cross_node_mb=round(float(tel.total_physical_cross_node_bytes) / (1024.0 * 1024.0), 4),
        logical_social_mb=round(float(tel.total_logical_social_bytes) / (1024.0 * 1024.0), 4),
        timing=tel.timing.to_dict(),
        tier_breakdown=tier_breakdown,
        extra=dict(tel.extra),
    )


def verify_metric_identities() -> Dict[str, bool]:
    """Verify degeneracy, zero-interaction anti-gaming, AND strict Comm-Bound monotonicity of EIS*."""
    # 1. Zero interaction -> EIS* == 0
    r0 = evaluate_sim_metrics(
        SimRunTelemetry(
            name="zero_comm",
            num_agents=100,
            num_steps=10,
            total_cognitive_flops=1e12,
            total_delivered_edges=0,
            timing=StepTimingBreakdown(t_think=10.0),
            reference_think_s=10.0,
        )
    )
    # 2. Strict monotonicity under compute speedup IN COMM-BOUND REGIME (O=10s >> C)!
    # Legacy EIS fails here (drops when C goes 2.0 -> 1.0), while EIS* strictly INCREASES!
    r_slow = evaluate_sim_metrics(
        SimRunTelemetry(
            name="comm_bound_slow_compute",
            num_agents=1000,
            num_steps=10,
            total_cognitive_flops=1e12,
            total_delivered_edges=100_000,
            timing=StepTimingBreakdown(t_think=2.0, t_comm=10.0),
            reference_think_s=2.0,
        )
    )
    r_fast = evaluate_sim_metrics(
        SimRunTelemetry(
            name="comm_bound_fast_compute",
            num_agents=1000,
            num_steps=10,
            total_cognitive_flops=1e12,
            total_delivered_edges=100_000,
            timing=StepTimingBreakdown(t_think=1.0, t_comm=10.0),
            reference_think_s=2.0,
        )
    )
    # 3. Strict monotonicity under overhead reduction
    r_low_ovh = evaluate_sim_metrics(
        SimRunTelemetry(
            name="low_overhead",
            num_agents=1000,
            num_steps=10,
            total_cognitive_flops=1e12,
            total_delivered_edges=100_000,
            timing=StepTimingBreakdown(t_think=2.0, t_comm=2.0),
            reference_think_s=2.0,
        )
    )
    return {
        "degeneracy_to_pure_flops": abs(r0.omega_stratified - 1e12) < 1e-3,
        "anti_gaming_zero_comm_zero_eis_star": r0.eis_ref_edges == 0.0,
        "comm_bound_compute_speedup_monotonic": r_fast.eis_ref_edges > r_slow.eis_ref_edges,
        "overhead_reduction_monotonic": r_low_ovh.eis_ref_edges > r_slow.eis_ref_edges,
        "legacy_compat_when_C_eq_R": abs(r_slow.eis_ref_edges - r_slow.eis_edges) < 1e-2,
    }
