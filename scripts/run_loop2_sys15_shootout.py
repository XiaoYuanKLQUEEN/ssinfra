"""Loop 2/3 Multi-Model Shootout: Fast-Only vs Dual-Process System 1.5 (Trained Fast + Untouched Qwen3.5-9B Slow).

Evaluates a list of served model endpoints across ALL 3 domains' 5 Axioms (DIR, INV, Transitivity,
SamplingReliability, and Cross-GPU Determinism) in BOTH Fast-Only and Fast+Slow System 1.5 modes,
plus computes a composite Generalist Balance Score (GBS) to rank candidates objectively.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_s2mas_full_pipeline import _eval_domain_axioms_s2mas
from ssinfra.eval.med_jev_checklist import run_full_med_jev_checklist
from ssinfra.worker.adapters import S2MASDecisionAdapter


def eval_heldout_val_http(ep: str, val_jsonl: str) -> Dict[str, Any]:
    """Evaluate served checkpoint on the locked held-out SocSci210 + Psych-101 val.jsonl via /v1/s2mas/predict_batch."""
    rows = [json.loads(ln) for ln in Path(val_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_src: Dict[str, Dict[str, float]] = {}
    tot_loss, tot_ok, tot_n = 0.0, 0, 0
    url = ep.rstrip("/") + "/v1/s2mas/predict_batch"
    for off in range(0, len(rows), 16):
        chunk = rows[off : off + 16]
        payload = json.dumps({"rows": chunk, "row_batch_size": 8, "candidate_batch_size": 24}).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=180) as r:
            preds = json.loads(r.read().decode("utf-8")).get("predictions") or []
        for row, pred in zip(chunk, preds):
            cids = pred.get("candidate_ids") or row["candidate_ids"]
            probs = pred.get("probabilities") or []
            if not probs or row["label"] not in cids:
                continue
            lbl_idx = cids.index(row["label"])
            p_true = max(1e-12, float(probs[lbl_idx]))
            loss = -math.log(p_true)
            pred_idx = max(range(len(probs)), key=lambda i: probs[i])
            ok = int(pred_idx == lbl_idx)
            src = row.get("source", "all")
            if src not in by_src:
                by_src[src] = {"loss": 0.0, "ok": 0.0, "n": 0.0}
            by_src[src]["loss"] += loss
            by_src[src]["ok"] += ok
            by_src[src]["n"] += 1
            tot_loss += loss
            tot_ok += ok
            tot_n += 1
    out: Dict[str, Any] = {
        "n": tot_n,
        "loss": round(tot_loss / max(1, tot_n), 4),
        "acc": round(100.0 * tot_ok / max(1, tot_n), 2),
        "by_source": {},
    }
    for s, d in by_src.items():
        out["by_source"][s] = {
            "n": int(d["n"]),
            "loss": round(d["loss"] / max(1, d["n"]), 4),
            "acc": round(100.0 * d["ok"] / max(1, d["n"]), 2),
        }
    return out


def eval_one_mode(label: str, ep: str, peer_ep: str, model_name: str, enable_sys15: bool) -> Dict[str, Any]:
    t0 = time.time()
    ref_adp = S2MASDecisionAdapter(
        endpoint=ep, model_name=model_name, row_batch_size=8, candidate_batch_size=24, enable_sys15=enable_sys15
    )
    peer_adp = S2MASDecisionAdapter(
        endpoint=peer_ep, model_name=model_name, row_batch_size=8, candidate_batch_size=24, enable_sys15=enable_sys15
    )

    med_full = run_full_med_jev_checklist(
        reference_adapter=ref_adp,
        peer_adapters={"peer_gpu": peer_adp},
    )
    ic_eval = _eval_domain_axioms_s2mas("info_cascade", ref_adp, peer_adp)
    fm_eval = _eval_domain_axioms_s2mas("fin_market_run", ref_adp, peer_adp)

    cw_mat = med_full.get("CrossHardwareMatrix", {})
    med_cw = cw_mat.get("peer_gpu", {}) or next((v for k, v in cw_mat.items() if k != "_reference"), {})

    med_cases = med_full["DIR"].get("cases", [])
    reform_d = [c["delta"] for c in med_cases if "primary_reform" in c.get("case", "")]
    stockout_d = [c["delta"] for c in med_cases if "clinic_stockout" in c.get("case", "")]

    ic_cases = ic_eval["directional"].get("cases", [])
    ic_role = [c for c in ic_cases if "literacy" in c.get("case", "")]
    ic_news = [c for c in ic_cases if "debunk" in c.get("case", "")]

    fm_cases = fm_eval["directional"].get("cases", [])
    fm_trust = [c["delta"] for c in fm_cases if "trust" in c.get("case", "")]
    fm_policy = [c["delta"] for c in fm_cases if "policy" in c.get("case", "")]

    med_dir = round(med_full["DIR"]["pass_rate"] * 100.0, 1)
    info_dir = round(ic_eval["directional"]["pass_rate"] * 100.0, 1)
    fin_dir = round(fm_eval["directional"]["pass_rate"] * 100.0, 1)
    avg_dir = round((med_dir + info_dir + fin_dir) / 3.0, 2)

    summary = {
        "mode": "sys15_fast_plus_slow" if enable_sys15 else "fast_only",
        "wall_sec": round(time.time() - t0, 2),
        "med_dir_pct": med_dir,
        "med_reform_delta": round(sum(reform_d) / max(1, len(reform_d)), 4),
        "med_stockout_delta": round(sum(stockout_d) / max(1, len(stockout_d)), 4),
        "med_inv_jsd": med_full["INV"].get("mean_jsd", 0.0),
        "info_dir_pct": info_dir,
        "info_role_passed": f"{sum(1 for c in ic_role if c.get('pass'))}/{len(ic_role)}",
        "info_news_passed": f"{sum(1 for c in ic_news if c.get('pass'))}/{len(ic_news)}",
        "info_news_delta": round(sum(c.get("delta", 0.0) for c in ic_news) / max(1, len(ic_news)), 4),
        "info_inv_jsd": ic_eval["invariance"].get("mean_jsd", 0.0),
        "fin_dir_pct": fin_dir,
        "fin_trust_delta": round(sum(fm_trust) / max(1, len(fm_trust)), 4),
        "fin_policy_delta": round(sum(fm_policy) / max(1, len(fm_policy)), 4),
        "fin_inv_jsd": fm_eval["invariance"].get("mean_jsd", 0.0),
        "avg_3domain_dir_pct": avg_dir,
        "cw_jsd_med": med_cw.get("mean_jsd_vs_ref", 0.0),
        "cw_jsd_info": ic_eval["cross_hardware"].get("mean_jsd", 0.0),
        "cw_jsd_fin": fm_eval["cross_hardware"].get("mean_jsd", 0.0),
        "sys15_stats": dict(ref_adp.sys15_stats),
    }
    print(f"  [{label} | {summary['mode']}] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return {
        "summary": summary,
        "domains": {
            "med_jev_care": {
                "directional": med_full["DIR"],
                "invariance": med_full["INV"],
                "transitivity": med_full["Transitivity"],
                "sampling_reliability": med_full["SamplingReliability"],
                "cross_hardware": med_cw,
            },
            "info_cascade": ic_eval,
            "fin_market_run": fm_eval,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True, help="Comma-separated label|endpoint|peer_endpoint|model_name")
    ap.add_argument("--val-jsonl", default="", help="Optional locked val.jsonl to evaluate SocSci210/Psych-101")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    results: Dict[str, Any] = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "candidates": {}}
    for item in args.specs.split(","):
        parts = [x.strip() for x in item.split("|")]
        if len(parts) < 4:
            continue
        lbl, ep, peer_ep, mname = parts[:4]
        print(f"\n=== Evaluating {lbl} ({ep}) ===", flush=True)
        val_res = None
        if args.val_jsonl:
            val_res = eval_heldout_val_http(ep, args.val_jsonl)
            print(f"  [{lbl} | heldout_val] {json.dumps(val_res, ensure_ascii=False)}", flush=True)
        fast_res = eval_one_mode(lbl, ep, peer_ep, mname, enable_sys15=False)
        sys15_res = eval_one_mode(lbl, ep, peer_ep, mname, enable_sys15=True)
        results["candidates"][lbl] = {"heldout_val": val_res, "fast_only": fast_res, "sys15_combined": sys15_res}

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[LOOP SHOOTOUT SAVED] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
