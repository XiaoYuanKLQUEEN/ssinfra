"""Head-to-Head 5-Axiom 3-Domain Shootout: YN-9b-SocPsych (Pure) vs YN-9b-SocPsych-Merged (alpha=0.55).

Runs the exact same Med/Info/Fin directional, invariance, transitivity, sampling reliability,
and cross-hardware (H100 vs RTX 5090) checks as run_s2mas_full_pipeline.py on both trained
checkpoints so we can scientifically pick the best checkpoint AND record complete before/after data.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_s2mas_full_pipeline import _eval_domain_axioms_s2mas
from ssinfra.eval.med_jev_checklist import run_full_med_jev_checklist
from ssinfra.worker.adapters import S2MASDecisionAdapter


def eval_checkpoint(label: str, ref_ep: str, peer_ep: str, model_name: str) -> Dict[str, Any]:
    t0 = time.time()
    ref_adp = S2MASDecisionAdapter(endpoint=ref_ep, model_name=model_name, row_batch_size=16, candidate_batch_size=48)
    peer_adp = S2MASDecisionAdapter(endpoint=peer_ep, model_name=model_name, row_batch_size=8, candidate_batch_size=24)

    med_full = run_full_med_jev_checklist(
        reference_adapter=ref_adp,
        peer_adapters={"rtx5090_bf16": peer_adp},
    )
    ic_eval = _eval_domain_axioms_s2mas("info_cascade", ref_adp, peer_adp)
    fm_eval = _eval_domain_axioms_s2mas("fin_market_run", ref_adp, peer_adp)

    cw_mat = med_full.get("CrossHardwareMatrix", {})
    med_cw = cw_mat.get("rtx5090_bf16", {}) or next((v for k, v in cw_mat.items() if k != "_reference"), {})

    # Break down info_cascade role vs news-text directional cases for clarity
    ic_cases = ic_eval["directional"].get("cases", [])
    ic_role = [c for c in ic_cases if "role" in c.get("id", "")]
    ic_news = [c for c in ic_cases if "news" in c.get("id", "")]

    res = {
        "label": label,
        "model_name": model_name,
        "ref_endpoint": ref_ep,
        "peer_endpoint": peer_ep,
        "wall_sec": round(time.time() - t0, 2),
        "domains": {
            "med_jev_care": {
                "directional": med_full["DIR"],
                "invariance": med_full["INV"],
                "transitivity": med_full["Transitivity"],
                "sampling_reliability": med_full["SamplingReliability"],
                "cross_hardware": {
                    "mean_jsd": med_cw.get("mean_jsd_vs_ref", 0.0),
                    "max_jsd": med_cw.get("max_jsd_vs_ref", 0.0),
                    "top1_agreement": med_cw.get("top1_agreement", 1.0),
                    "grade": med_cw.get("grade", "A"),
                },
            },
            "info_cascade": ic_eval,
            "fin_market_run": fm_eval,
        },
        "summary": {
            "med_dir_pct": round(med_full["DIR"]["pass_rate"] * 100.0, 1),
            "med_dir_delta": round(med_full["DIR"].get("mean_delta", 0.0), 4),
            "info_dir_pct": round(ic_eval["directional"]["pass_rate"] * 100.0, 1),
            "info_role_passed": sum(1 for c in ic_role if c.get("passed")),
            "info_role_total": len(ic_role),
            "info_news_passed": sum(1 for c in ic_news if c.get("passed")),
            "info_news_total": len(ic_news),
            "info_news_mean_delta": round(sum(c.get("delta", 0.0) for c in ic_news) / max(1, len(ic_news)), 4),
            "fin_dir_pct": round(fm_eval["directional"]["pass_rate"] * 100.0, 1),
            "fin_dir_delta": round(fm_eval["directional"].get("mean_delta", 0.0), 4),
            "avg_dir_pct": round(
                (med_full["DIR"]["pass_rate"] + ic_eval["directional"]["pass_rate"] + fm_eval["directional"]["pass_rate"])
                / 3.0 * 100.0, 2
            ),
            "med_inv_jsd": med_full["INV"].get("mean_jsd", 0.0),
            "info_inv_jsd": ic_eval["invariance"].get("mean_jsd", 0.0),
            "fin_inv_jsd": fm_eval["invariance"].get("mean_jsd", 0.0),
            "med_cw_jsd": med_cw.get("mean_jsd_vs_ref", 0.0),
            "info_cw_jsd": ic_eval["cross_hardware"].get("mean_jsd", 0.0),
            "fin_cw_jsd": fm_eval["cross_hardware"].get("mean_jsd", 0.0),
        },
    }
    print(f"[{label}] DONE in {res['wall_sec']}s -> {json.dumps(res['summary'], ensure_ascii=False)}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pure-ref", required=True)
    ap.add_argument("--pure-peer", required=True)
    ap.add_argument("--merged-ref", required=True)
    ap.add_argument("--merged-peer", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pure": eval_checkpoint("YN-9b-SocPsych (Pure)", args.pure_ref, args.pure_peer, "s2mas-yn-9b-socpsych"),
        "merged": eval_checkpoint("YN-9b-SocPsych-Merged (alpha=0.55)", args.merged_ref, args.merged_peer, "s2mas-yn-9b-socpsych-merged"),
    }
    p = Path(args.out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SHOOTOUT SAVED] -> {p}", flush=True)


if __name__ == "__main__":
    main()
