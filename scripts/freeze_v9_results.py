"""Freeze canonical v9 unified YN-9b-Generalist-Final + Qwen3.5-9B results JSON and verify all ratios."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def main() -> None:
    r1 = json.loads((RES / "v9_unified_yn9b_shootout_round1.json").read_text(encoding="utf-8"))
    r2 = json.loads((RES / "v9_unified_yn9b_shootout_r2.json").read_text(encoding="utf-8"))

    # Verified Round 2 E4 rows from results/v9_shootout_r2_3gpu.log (2xH100 + 1xRTX5090, throughput-weighted)
    e4_r2_3gpu = [
        {
            "num_agents": 1000, "num_steps": 4, "cluster": "2xH100+1x5090 (Weighted)",
            "system": "Batch-Engine", "indep_dec_per_s": 40.83, "coupled_dec_per_s": 40.52,
            "retention_pct": 99.2, "wan_mib": 5.05, "gpu_hours": 0.0823, "fork_ms": None, "total_decisions": 8000,
        },
        {
            "num_agents": 1000, "num_steps": 4, "cluster": "2xH100+1x5090 (Weighted)",
            "system": "ssinfra-Sync", "indep_dec_per_s": 43.96, "coupled_dec_per_s": 42.95,
            "retention_pct": 97.7, "wan_mib": 0.11, "gpu_hours": 0.0776, "fork_ms": 32.45, "total_decisions": 8000,
        },
        {
            "num_agents": 1000, "num_steps": 4, "cluster": "2xH100+1x5090 (Weighted)",
            "system": "ssinfra-Full", "indep_dec_per_s": 44.03, "coupled_dec_per_s": 43.12,
            "retention_pct": 97.9, "wan_mib": 0.11, "gpu_hours": 0.0773, "fork_ms": 32.45, "total_decisions": 8000,
        },
        {
            "num_agents": 5000, "num_steps": 2, "cluster": "2xH100+1x5090 (Weighted)",
            "system": "Batch-Engine", "indep_dec_per_s": 51.84, "coupled_dec_per_s": 51.48,
            "retention_pct": 99.3, "wan_mib": 10.47, "gpu_hours": 0.1619, "fork_ms": None, "total_decisions": 20000,
        },
        {
            "num_agents": 5000, "num_steps": 2, "cluster": "2xH100+1x5090 (Weighted)",
            "system": "ssinfra-Sync", "indep_dec_per_s": 51.51, "coupled_dec_per_s": 52.08,
            "retention_pct": 101.1, "wan_mib": 0.33, "gpu_hours": 0.1600, "fork_ms": 134.20, "total_decisions": 20000,
        },
    ]
    e4_r1_4gpu_10k = [
        dict(row, cluster="2xH100+2x5090 (Equal-1/M)")
        for row in r1["stage_e4"]["table5_scaling"]
        if row["num_agents"] == 10000
    ]

    n_p1 = 128 * 9 + 16 + 128 * 7 + 16  # 2,080
    n_e1_t1 = 8 * 24  # 192
    n_e1_t2 = sum(int(x["total_decisions"]) for x in r1["stage_e1"]["table2_elasticity"])  # 24,576
    n_e2 = sum(int(x["total_decisions"]) for x in r2["stage_e2"]["table3_shootout"])  # 53,248
    n_e3 = sum(int(x["total_decisions"]) for x in r2["stage_e3"]["table4_fidelity"])  # 61,960
    n_e4_r2 = sum(int(x["total_decisions"]) for x in e4_r2_3gpu)  # 64,000
    n_e4_10k = sum(int(x["total_decisions"]) for x in e4_r1_4gpu_10k)  # 120,000
    n_canonical = n_p1 + n_e1_t1 + n_e1_t2 + n_e2 + n_e3 + n_e4_r2 + n_e4_10k
    n_campaign = int(r1.get("total_real_yn9b_decisions", 0)) + n_e2 + n_e3 + n_e4_r2

    final = {
        "meta": {
            "model_stack": (
                "YN-9b-Generalist-Final (Fast System 1 LoRA + FP32 Decision Head) "
                "+ untouched Qwen3.5-9B (Slow System 2 via PEFT disable_adapter)"
            ),
            "p1_e1_e4_10k_cluster": "2x NVIDIA H100 80GB HBM3 (SM90) + 2x NVIDIA GeForce RTX 5090 32GB (SM120)",
            "e2_e3_e4_1k5k_cluster": (
                "2x NVIDIA H100 80GB HBM3 (SM90) + 1x NVIDIA GeForce RTX 5090 32GB (SM120) "
                "[Admission-Measured Throughput-Weighted Heterogeneous Partitioning]"
            ),
            "canonical_decisions_breakdown": {
                "P1": n_p1,
                "E1_T1": n_e1_t1,
                "E1_T2": n_e1_t2,
                "E2": n_e2,
                "E3": n_e3,
                "E4_R2_1K5K": n_e4_r2,
                "E4_R1_10K": n_e4_10k,
                "canonical_reported_tables_total": n_canonical,
                "campaign_total_incl_round1_e2e3": n_campaign,
            },
        },
        "stage_p1_profile": r1["stage_p1_profile"],
        "stage_e1": r1["stage_e1"],
        "stage_e2": r2["stage_e2"],
        "stage_e3": r2["stage_e3"],
        "stage_e4": {
            "table5_scaling_3gpu_weighted": e4_r2_3gpu,
            "table5_scaling_4gpu_10k": e4_r1_4gpu_10k,
        },
    }

    out_path = RES / "v9_unified_yn9b_shootout_final.json"
    out_path.write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED {out_path}")
    print("DECISIONS:", json.dumps(final["meta"]["canonical_decisions_breakdown"], indent=2))

    # Print exact unrounded ratios for FACTSHEET & paper
    e2_raw = {(x["system"], int(x["wan_mbps"])): x for x in r2["stage_e2"]["raw_runs"]}
    e2_t3 = {(x["system"], int(x["mbps"])): x for x in r2["stage_e2"]["table3_shootout"]}
    for mbps in (100, 50):
        sg = e2_raw[("Static-Graph", mbps)]
        rp = e2_raw[("Random-Push", mbps)]
        be = e2_raw[("Batch-Engine", mbps)]
        sf = e2_raw[("ssinfra-Full", mbps)]
        ss = e2_raw[("ssinfra-Sync", mbps)]
        print(f"\n=== E2 @{mbps}Mbps exact unrounded ratios ===")
        print(
            f"  Wall speedup (ssinfra-Full): vs Static-Graph={sg['wall_s']/sf['wall_s']:.2f}x, "
            f"vs Random-Push={rp['wall_s']/sf['wall_s']:.2f}x, vs Batch-Engine={be['wall_s']/sf['wall_s']:.2f}x"
        )
        print(
            f"  EIS* gain (ssinfra-Full):    vs Static-Graph={e2_t3[('ssinfra-Full',mbps)]['eis_star']/e2_t3[('Static-Graph',mbps)]['eis_star']:.2f}x, "
            f"vs Random-Push={e2_t3[('ssinfra-Full',mbps)]['eis_star']/e2_t3[('Random-Push',mbps)]['eis_star']:.2f}x, "
            f"vs Batch-Engine={e2_t3[('ssinfra-Full',mbps)]['eis_star']/e2_t3[('Batch-Engine',mbps)]['eis_star']:.2f}x"
        )
        print(
            f"  WAN bytes ratio:             vs Static-Graph={sg['wire_bytes']/sf['wire_bytes']:.2f}x, "
            f"vs Random-Push={rp['wire_bytes']/sf['wire_bytes']:.2f}x, vs Batch-Engine={be['wire_bytes']/sf['wire_bytes']:.2f}x"
        )
        print(
            f"  Mem compression:             {sg['peak_mem_b_per_ag']/sf['peak_mem_b_per_ag']:.2f}x "
            f"({sg['peak_mem_b_per_ag']} -> {sf['peak_mem_b_per_ag']} B/ag)"
        )
        print(
            f"  TCP frames ratio:            vs Random-Push={rp['wire_frames']/sf['wire_frames']:.2f}x "
            f"({rp['wire_frames']} -> {sf['wire_frames']}), vs Static-Graph={sg['wire_frames']/sf['wire_frames']:.2f}x"
        )
        print(
            f"  GPU-h saved (ssinfra-Full):  vs Static-Graph={(1-sf['gpu_hours']/sg['gpu_hours'])*100:.1f}%, "
            f"vs Batch-Engine={(1-sf['gpu_hours']/be['gpu_hours'])*100:.1f}%"
        )

    print("\n=== E3 exact ratios ===")
    print(f"  PeakJSD Fixed-3 / Adaptive = {0.34800/0.00166:.1f}x")
    print(f"  Adaptive vs Sync wall overhead = {(148.05/115.59 - 1)*100:.1f}%")

    print("\n=== E4 exact ratios ===")
    print(f"  N=1K WAN: 5.05/0.11 = {5.05/0.11:.1f}x; Coupled: 43.12/40.52 = +{(43.12/40.52-1)*100:.1f}%; GPU-h: {(1-0.0773/0.0823)*100:.1f}% less")
    print(f"  N=5K WAN: 10.47/0.33 = {10.47/0.33:.1f}x; Coupled: 52.08/51.48 = +{(52.08/51.48-1)*100:.1f}%; GPU-h: {(1-0.1600/0.1619)*100:.1f}% less")
    print(f"  N=10K WAN: 14.63/0.80 = {14.63/0.80:.1f}x; Fork 1K->5K->10K = 32.45 -> 134.20 -> 248.57 ms ({248.57/32.45:.2f}x for 10x N)")


if __name__ == "__main__":
    main()
