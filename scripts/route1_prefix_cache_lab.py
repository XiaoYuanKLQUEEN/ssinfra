"""Route 1 Lab: Zero-Retraining Exact Shared-Prefix Cache for YN-9b-Generalist-Final (Qwen3.5-9B).

Probes Qwen3.5-9B's hybrid Gated-DeltaNet + GQA cache structure on real H100 GPU,
implements Exact Longest-Common-Token-Prefix (LCP) Prefix Caching for Fast S1,
verifies mathematical equivalence vs stock DecisionPredictor.predict(), and benchmarks
real speedup across K={2,3,5,8} and Long-Context Social Memory (1..36 entries).
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

SSINFRA_ROOT = Path("/mnt/afs/260010107/projects/guojiamei/ssinfra")
PACKAGE_PATH = SSINFRA_ROOT / "models" / "YN-9b-Generalist-Final"
UPSTREAM_MODEL = "/mnt/afs/260010107/models/Qwen3.5-9B"

sys.path.insert(0, str(PACKAGE_PATH))
from qwen_decision import DecisionPredictor, prompt as render_fast_prompt, text_model, validate_row  # type: ignore


def jsd_base2(p: List[float], q: List[float]) -> float:
    sp = sum(p) or 1.0
    sq = sum(q) or 1.0
    pn = [max(0.0, float(x)) / sp for x in p]
    qn = [max(0.0, float(x)) / sq for x in q]
    m = [0.5 * (a + b) for a, b in zip(pn, qn)]
    kl_pm = sum(a * math.log2(a / mm) for a, mm in zip(pn, m) if a > 1e-12 and mm > 1e-12)
    kl_qm = sum(b * math.log2(b / mm) for b, mm in zip(qn, m) if b > 1e-12 and mm > 1e-12)
    return max(0.0, 0.5 * (kl_pm + kl_qm))


def inspect_cache_structure(cache: Any) -> Dict[str, Any]:
    info: Dict[str, Any] = {"class": type(cache).__name__, "attrs": []}
    for attr in dir(cache):
        if attr.startswith("__"):
            continue
        try:
            val = getattr(cache, attr)
        except Exception:
            continue
        if callable(val):
            continue
        if isinstance(val, list):
            non_none = [x for x in val if x is not None]
            sample_shape = tuple(non_none[0].shape) if non_none and isinstance(non_none[0], torch.Tensor) else (type(non_none[0]).__name__ if non_none else "empty")
            info["attrs"].append({"name": attr, "type": f"list[{len(val)}]", "non_none": len(non_none), "sample": str(sample_shape)})
        elif isinstance(val, torch.Tensor):
            info["attrs"].append({"name": attr, "type": "Tensor", "shape": str(tuple(val.shape))})
        elif isinstance(val, (int, float, bool, str)):
            info["attrs"].append({"name": attr, "type": type(val).__name__, "val": val})
    return info


def expand_cache_for_candidates(cache: Any, repeats: torch.Tensor) -> Any:
    """Clone & repeat_interleave every per-layer tensor in Qwen3_5DynamicCache / DynamicCache safely."""
    new_cache = copy.copy(cache)

    def _rep_tensor(t: Any) -> Any:
        if isinstance(t, torch.Tensor) and t.ndim >= 1 and t.shape[0] == repeats.shape[0]:
            return t.repeat_interleave(repeats, dim=0)
        return t

    # Standard list-of-tensors attributes (key_cache, value_cache, conv_states, recurrent_states, etc.)
    for attr in ("key_cache", "value_cache", "conv_states", "recurrent_states"):
        if hasattr(cache, attr):
            lst = getattr(cache, attr)
            if isinstance(lst, list):
                setattr(new_cache, attr, [_rep_tensor(x) for x in lst])

    # Transformers v4.50+/v5 layer-object list (`cache.layers`: LinearAttentionLayer + DynamicLayer)
    if hasattr(cache, "layers") and isinstance(cache.layers, list):
        new_layers = []
        new_bs = int(repeats.sum().item())
        for lyr in cache.layers:
            nl = copy.copy(lyr)
            for lattr in ("keys", "values", "key_cache", "value_cache", "conv_states", "recurrent_states", "conv_state", "recurrent_state"):
                if hasattr(lyr, lattr):
                    val = getattr(lyr, lattr)
                    if isinstance(val, torch.Tensor):
                        setattr(nl, lattr, _rep_tensor(val).contiguous())
            if hasattr(lyr, "max_batch_size") and getattr(lyr, "max_batch_size") is not None:
                nl.max_batch_size = new_bs
            new_layers.append(nl)
        new_cache.layers = new_layers

    return new_cache


def compute_row_lcp(cand_token_ids: List[List[int]]) -> Tuple[List[int], List[List[int]]]:
    """Exact token-level Longest Common Prefix across all K candidates of one row."""
    min_len = min(len(x) for x in cand_token_ids)
    lcp = 0
    while lcp < min_len:
        tok0 = cand_token_ids[0][lcp]
        if all(x[lcp] == tok0 for x in cand_token_ids[1:]):
            lcp += 1
        else:
            break
    # Keep at least 1 token in every suffix so suffix forward is always non-empty
    lcp = min(lcp, min_len - 1)
    prefix = cand_token_ids[0][:lcp]
    suffixes = [x[lcp:] for x in cand_token_ids]
    return prefix, suffixes


def fast_predict_baseline(
    t_model: Any,
    tok: Any,
    head: Any,
    device: torch.device,
    rows: List[Dict[str, Any]],
    cand_bs: int = 384,
) -> Tuple[List[Dict[str, Any]], int]:
    """Current v10 baseline: length-bucketed Kx full prefills (no prefix caching)."""
    counts = [len(r["candidate_ids"]) for r in rows]
    texts = [render_fast_prompt(r, cid) for r in rows for cid in r["candidate_ids"]]
    encoded = tok(texts, add_special_tokens=True, truncation=False, padding=False)
    lengths = [len(v) for v in encoded["input_ids"]]
    n_total = len(texts)
    order = sorted(range(n_total), key=lambda i: lengths[i], reverse=True)
    sorted_ids = [encoded["input_ids"][i] for i in order]
    sorted_masks = [encoded["attention_mask"][i] for i in order]
    scores_sorted = torch.empty(n_total, dtype=torch.float32, device=device)
    total_toks = 0

    with torch.inference_mode():
        off = 0
        while off < n_total:
            end = min(n_total, off + cand_bs)
            padded = tok.pad({"input_ids": sorted_ids[off:end], "attention_mask": sorted_masks[off:end]}, padding=True, return_tensors="pt")
            inp = padded["input_ids"].to(device, non_blocking=True)
            msk = padded["attention_mask"].to(device, non_blocking=True)
            b_size, seq_len = inp.shape
            hidden = t_model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True).last_hidden_state
            pos = (msk.sum(dim=1) - 1).clamp(min=0) if tok.padding_side != "left" else torch.full((b_size,), seq_len - 1, dtype=torch.long, device=device)
            vals = hidden[torch.arange(b_size, device=device), pos].float()
            scores_sorted[off:end] = head(F.normalize(vals, dim=-1)).squeeze(-1)
            total_toks += b_size * seq_len
            off = end

    inv = torch.empty(n_total, dtype=torch.long, device=device)
    inv[torch.tensor(order, dtype=torch.long, device=device)] = torch.arange(n_total, dtype=torch.long, device=device)
    scores_cpu = scores_sorted[inv].cpu()
    preds = []
    cur = 0
    for r, c in zip(rows, counts):
        rl = scores_cpu[cur : cur + c]
        cur += c
        rp = F.softmax(rl, dim=-1).tolist()
        bi = int(torch.argmax(rl).item())
        preds.append({"qid": r["qid"], "candidate_ids": list(r["candidate_ids"]), "probabilities": rp, "prediction": r["candidate_ids"][bi]})
    return preds, total_toks


def fast_predict_prefix_cached(
    t_model: Any,
    tok: Any,
    head: Any,
    device: torch.device,
    rows: List[Dict[str, Any]],
    prefix_bs: int = 32,
    use_left_pad_prefix: bool = True,
) -> Tuple[List[Dict[str, Any]], int]:
    """Route 1 Exact LCP Shared-Prefix Cache Fast S1.

    Step 1: Compute exact token-level LCP across each row's K candidates.
    Step 2: Run shared prefixes ONCE (use_cache=True) in tight length-sorted micro-batches.
    Step 3: Expand cache by K_i via repeat_interleave and score ONLY the tiny ~25-token suffixes!
    """
    n_rows = len(rows)
    row_prefixes: List[List[int]] = []
    row_suffixes: List[List[List[int]]] = []
    counts: List[int] = []

    all_texts = [render_fast_prompt(r, cid) for r in rows for cid in r["candidate_ids"]]
    enc_all = tok(all_texts, add_special_tokens=True, truncation=False, padding=False)["input_ids"]
    cur = 0
    for r in rows:
        k = len(r["candidate_ids"])
        counts.append(k)
        c_toks = enc_all[cur : cur + k]
        cur += k
        pref, sufs = compute_row_lcp(c_toks)
        row_prefixes.append(pref)
        row_suffixes.append(sufs)

    # Sort rows by prefix length descending for tight bucketing
    order = sorted(range(n_rows), key=lambda i: len(row_prefixes[i]), reverse=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    out_probs: List[Any] = [None] * n_rows
    total_toks = 0

    with torch.inference_mode():
        # Group either by exact prefix length (zero prefix padding) or micro-batches with left-padding
        if not use_left_pad_prefix:
            # Exact-length groups -> 0 padding tokens on prefix!
            groups: List[List[int]] = []
            by_len: Dict[int, List[int]] = {}
            for ri in order:
                by_len.setdefault(len(row_prefixes[ri]), []).append(ri)
            for plen in sorted(by_len.keys(), reverse=True):
                lst = by_len[plen]
                for off in range(0, len(lst), prefix_bs):
                    groups.append(lst[off : off + prefix_bs])
        else:
            groups = [order[off : off + prefix_bs] for off in range(0, n_rows, prefix_bs)]

        for grp in groups:
            b_rows = len(grp)
            p_lens = [len(row_prefixes[ri]) for ri in grp]
            max_p = max(p_lens)

            # Build left-padded prefix tensors
            p_ids = torch.full((b_rows, max_p), pad_id, dtype=torch.long, device=device)
            p_msk = torch.zeros((b_rows, max_p), dtype=torch.long, device=device)
            for bi, ri in enumerate(grp):
                pl = p_lens[bi]
                p_ids[bi, max_p - pl :] = torch.tensor(row_prefixes[ri], dtype=torch.long, device=device)
                p_msk[bi, max_p - pl :] = 1

            # Pass 1: Shared prefix forward (ONCE per row!)
            p_out = t_model(input_ids=p_ids, attention_mask=p_msk, use_cache=True, return_dict=True)
            total_toks += b_rows * max_p
            pkv = p_out.past_key_values

            # Expand cache by each row's K_i
            k_list = [counts[ri] for ri in grp]
            reps = torch.tensor(k_list, dtype=torch.long, device=device)
            exp_cache = expand_cache_for_candidates(pkv, reps)
            exp_p_msk = p_msk.repeat_interleave(reps, dim=0)

            # Build right-padded suffix tensors (tiny ~25 tokens!)
            flat_sufs = [s for ri in grp for s in row_suffixes[ri]]
            b_cands = len(flat_sufs)
            s_lens = [len(s) for s in flat_sufs]
            max_s = max(s_lens)
            s_ids = torch.full((b_cands, max_s), pad_id, dtype=torch.long, device=device)
            s_msk = torch.zeros((b_cands, max_s), dtype=torch.long, device=device)
            for ci, s in enumerate(flat_sufs):
                sl = len(s)
                s_ids[ci, :sl] = torch.tensor(s, dtype=torch.long, device=device)
                s_msk[ci, :sl] = 1

            full_msk = torch.cat([exp_p_msk, s_msk], dim=1)
            cache_pos = torch.arange(max_p, max_p + max_s, dtype=torch.long, device=device)

            # Pass 2: Tiny suffix forward reusing shared prefix cache!
            s_out = t_model(
                input_ids=s_ids,
                attention_mask=full_msk,
                past_key_values=exp_cache,
                cache_position=cache_pos,
                use_cache=True,
                return_dict=True,
            )
            total_toks += b_cands * max_s
            hidden = s_out.last_hidden_state
            last_s_pos = torch.tensor([sl - 1 for sl in s_lens], dtype=torch.long, device=device)
            vals = hidden[torch.arange(b_cands, device=device), last_s_pos].float()
            scores_cpu = head(F.normalize(vals, dim=-1)).squeeze(-1).cpu()

            c_cur = 0
            for ri in grp:
                k = counts[ri]
                rl = scores_cpu[c_cur : c_cur + k]
                c_cur += k
                rp = F.softmax(rl, dim=-1).tolist()
                bi = int(torch.argmax(rl).item())
                out_probs[ri] = {
                    "qid": rows[ri]["qid"],
                    "candidate_ids": list(rows[ri]["candidate_ids"]),
                    "probabilities": rp,
                    "prediction": rows[ri]["candidate_ids"][bi],
                }

    return out_probs, total_toks


def build_test_rows(n: int, k: int = 3, n_mem: int = 1, seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    letters = ["A", "B", "C", "D", "E", "F", "G", "H"][:k]
    all_crit = {
        "A": "Cooperate with community primary clinic policy and official guidance",
        "B": "Delay action and wait to observe neighbor outcomes first",
        "C": "Switch to tertiary hospital or alternative market channel",
        "D": "Verify official fact-check bulletin and share with group",
        "E": "Organize peer neighborhood mutual-aid coordination",
        "F": "Opt out and boycott current institutional channel",
        "G": "Hedge partially across multiple available options",
        "H": "File formal public feedback demanding transparent reform",
    }
    rows = []
    for i in range(n):
        mem = [
            f"Day {d}: observed clinic waiting time, peer adoption ratio, and household medical expense trend."
            for d in range(1, max(1, n_mem - (i % 3)) + 1)
        ]
        rows.append(
            {
                "qid": f"r1_k{k}_m{n_mem}_{i:04d}",
                "state": {
                    "agent_id": f"ag_{i:04d}",
                    "age": rng.randint(22, 74),
                    "income": rng.choice([2400, 4500, 8200, 14500]),
                    "circle": rng.choice(["urban_whitecollar", "elderly_wechat", "community_kol", "doctor_circle"]),
                    "peer_adopt": round(rng.uniform(0.1, 0.9), 2),
                    "memory": mem,
                    "context": "BREAKING POLICY REFORM: Evening primary clinic hours extended to 20:00 with 85% reimbursement.",
                },
                "question": {
                    "instructions": "Choose the single most realistic social action for this resident.",
                    "criteria": {c: all_crit[c] for c in letters},
                },
                "candidate_ids": letters,
            }
        )
    return rows


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t0 = time.perf_counter()
    print("=== [Route 1 Lab] Loading YN-9b-Generalist-Final on live GPU ===", flush=True)
    predictor = DecisionPredictor.from_pretrained(str(PACKAGE_PATH), UPSTREAM_MODEL, device="cuda", local_files_only=True)
    tok = predictor.tokenizer
    t_model = text_model(predictor.backbone)
    head = predictor.head
    device = predictor.device
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Loaded in {time.perf_counter()-t0:.1f}s on {gpu_name} (padding_side={tok.padding_side})", flush=True)

    # 1. Inspect cache structure on 2 rows
    probe_rows = build_test_rows(4, k=3, n_mem=4, seed=1)
    sample_ids = tok(render_fast_prompt(probe_rows[0], "A"), return_tensors="pt").to(device)
    with torch.inference_mode():
        out = t_model(**sample_ids, use_cache=True, return_dict=True)
    cache_info = inspect_cache_structure(out.past_key_values)
    print(f"Cache structure: {json.dumps(cache_info, indent=2)}", flush=True)

    # 2. Equivalence verification: Left-Padded Batched Prefix vs Exact-Length Zero-Pad Prefix vs Baseline!
    eq_rows = build_test_rows(16, k=3, n_mem=8, seed=7)
    base_preds, _ = fast_predict_baseline(t_model, tok, head, device, eq_rows)

    mode_equiv = {}
    for mode_name, use_lpad in [("left_pad_batched", True), ("exact_len_zeropad", False)]:
        try:
            pc_preds, _ = fast_predict_prefix_cached(t_model, tok, head, device, eq_rows, prefix_bs=16, use_left_pad_prefix=use_lpad)
            jsds = [jsd_base2(a["probabilities"], b["probabilities"]) for a, b in zip(base_preds, pc_preds)]
            max_abs = max(max(abs(x - y) for x, y in zip(a["probabilities"], b["probabilities"])) for a, b in zip(base_preds, pc_preds))
            top1 = sum(1 for a, b in zip(base_preds, pc_preds) if a["prediction"] == b["prediction"]) / len(eq_rows)
            mode_equiv[mode_name] = {
                "ok": True,
                "max_jsd": round(max(jsds), 8),
                "mean_jsd": round(sum(jsds) / len(jsds), 8),
                "max_prob_abs_diff": round(max_abs, 6),
                "top1_agreement": round(top1, 4),
            }
            print(f"  [EQUIV {mode_name:18s}] max_jsd={mode_equiv[mode_name]['max_jsd']:.8f} | max_abs={max_abs:.6f} | top1={top1:.1%}", flush=True)
        except Exception as exc:
            mode_equiv[mode_name] = {"ok": False, "error": str(exc)}
            print(f"  [EQUIV {mode_name:18s}] FAILED: {exc}", flush=True)

    best_lpad = bool(mode_equiv.get("left_pad_batched", {}).get("ok") and mode_equiv["left_pad_batched"]["max_jsd"] < 1e-4)
    print(f"Selected prefix mode: use_left_pad_prefix={best_lpad}", flush=True)

    # 3. Speedup Sweep across K = 2, 3, 5, 8 (N=64)
    k_bench = []
    for k in [2, 3, 5, 8]:
        rows = build_test_rows(64, k=k, n_mem=3, seed=100 + k)
        # Warmup
        _ = fast_predict_baseline(t_model, tok, head, device, rows[:8])
        _ = fast_predict_prefix_cached(t_model, tok, head, device, rows[:8], prefix_bs=32, use_left_pad_prefix=best_lpad)
        torch.cuda.synchronize()

        t_b0 = time.perf_counter()
        b_preds, b_toks = fast_predict_baseline(t_model, tok, head, device, rows)
        torch.cuda.synchronize()
        b_ms = (time.perf_counter() - t_b0) * 1000.0

        t_p0 = time.perf_counter()
        p_preds, p_toks = fast_predict_prefix_cached(t_model, tok, head, device, rows, prefix_bs=32, use_left_pad_prefix=best_lpad)
        torch.cuda.synchronize()
        p_ms = (time.perf_counter() - t_p0) * 1000.0

        jsds = [jsd_base2(a["probabilities"], b["probabilities"]) for a, b in zip(b_preds, p_preds)]
        top1 = sum(1 for a, b in zip(b_preds, p_preds) if a["prediction"] == b["prediction"]) / len(rows)
        rec = {
            "K": k,
            "n_agents": len(rows),
            "baseline_ms": round(b_ms, 1),
            "baseline_ag_s": round(len(rows) * 1000.0 / b_ms, 2),
            "baseline_tokens": b_toks,
            "prefix_cache_ms": round(p_ms, 1),
            "prefix_cache_ag_s": round(len(rows) * 1000.0 / p_ms, 2),
            "prefix_cache_tokens": p_toks,
            "speedup_x": round(b_ms / max(1e-6, p_ms), 2),
            "token_reduction_x": round(b_toks / max(1, p_toks), 2),
            "max_jsd": round(max(jsds), 8),
            "top1_agreement": round(top1, 4),
        }
        k_bench.append(rec)
        print(
            f"  [K={k}] Base={b_ms:6.0f}ms ({rec['baseline_ag_s']:5.1f} ag/s) -> "
            f"PrefixCache={p_ms:6.0f}ms ({rec['prefix_cache_ag_s']:5.1f} ag/s) | "
            f"Speedup={rec['speedup_x']}x | TokCut={rec['token_reduction_x']}x | max_JSD={rec['max_jsd']:.6f} | Top1={top1:.1%}",
            flush=True,
        )

    # 4. Long-Memory Speedup Sweep (K=3, n_mem=1, 8, 20, 36; N=32)
    mem_bench = []
    for nm in [1, 8, 20, 36]:
        rows = build_test_rows(32, k=3, n_mem=nm, seed=200 + nm)
        torch.cuda.synchronize()
        t_b0 = time.perf_counter()
        b_preds, b_toks = fast_predict_baseline(t_model, tok, head, device, rows)
        torch.cuda.synchronize()
        b_ms = (time.perf_counter() - t_b0) * 1000.0

        t_p0 = time.perf_counter()
        p_preds, p_toks = fast_predict_prefix_cached(t_model, tok, head, device, rows, prefix_bs=16, use_left_pad_prefix=best_lpad)
        torch.cuda.synchronize()
        p_ms = (time.perf_counter() - t_p0) * 1000.0

        jsds = [jsd_base2(a["probabilities"], b["probabilities"]) for a, b in zip(b_preds, p_preds)]
        top1 = sum(1 for a, b in zip(b_preds, p_preds) if a["prediction"] == b["prediction"]) / len(rows)
        rec = {
            "mem_entries": nm,
            "n_agents": len(rows),
            "baseline_ms": round(b_ms, 1),
            "prefix_cache_ms": round(p_ms, 1),
            "speedup_x": round(b_ms / max(1e-6, p_ms), 2),
            "token_reduction_x": round(b_toks / max(1, p_toks), 2),
            "max_jsd": round(max(jsds), 8),
            "top1_agreement": round(top1, 4),
        }
        mem_bench.append(rec)
        print(
            f"  [MEM={nm:2d}] Base={b_ms:6.0f}ms -> PrefixCache={p_ms:6.0f}ms | "
            f"Speedup={rec['speedup_x']}x | TokCut={rec['token_reduction_x']}x | max_JSD={rec['max_jsd']:.6f} | Top1={top1:.1%}",
            flush=True,
        )

    out_path = SSINFRA_ROOT / "results" / "route1_prefix_cache_h100.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "gpu": gpu_name,
        "cache_structure": cache_info,
        "equivalence_modes": mode_equiv,
        "selected_use_left_pad_prefix": best_lpad,
        "k_sweep": k_bench,
        "long_memory_sweep": mem_bench,
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== [Route 1 Lab] Saved -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
