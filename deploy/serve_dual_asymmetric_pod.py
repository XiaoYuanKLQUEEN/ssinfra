"""Route 2 Production Server: Asymmetric Dual-Model System 1.5 Pod (`v11-asymmetric`).

Co-locates TWO distinct models inside ONE GPU (fits on both H100 80GB and RTX 5090 32GB!):
  - System 1 (Fast Decision — Distilled Single-Pass): `SSInfra-FastS1-Qwen3-1.7B-Distilled`
      * 3.4 GB BF16, ONE single forward pass for ANY candidate menu K=2..8!
      * Last-token-only LM head projection over candidate letters A..H.
  - System 2 (Slow Deliberation — Untouched 9B): `Qwen3.5-9B`
      * 18.0 GB BF16, triggered ONLY on novel breaking shocks (habituation < 2) or genuinely
        ambiguous high-entropy + narrow top-2 margin dilemmas!
  - Total weights: ~21.4 GB (58 GB free on H100 80GB; ~10 GB free on RTX 5090 32GB).
  - 100% drop-in compatible with `/v1/s2mas/predict_batch` and `/v1/s2mas/predict_batch_sys15`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3_5ForConditionalGeneration


_CIRCLE_SYS15_PROFILE: Dict[str, Tuple[float, float, float, float]] = {
    "doctor_circle": (0.90, 0.65, 0.45, 0.22),
    "institutional_anchor": (0.90, 0.62, 0.42, 0.22),
    "community_kol": (0.91, 0.60, 0.40, 0.20),
    "small_business": (0.92, 0.58, 0.38, 0.20),
    "urban_whitecollar": (0.93, 0.58, 0.36, 0.18),
    "middle_household": (0.93, 0.55, 0.35, 0.18),
    "young_parent": (0.93, 0.55, 0.35, 0.18),
    "young_consumer": (0.94, 0.52, 0.34, 0.16),
    "retiree_saver": (0.94, 0.52, 0.34, 0.16),
    "elderly_wechat": (0.96, 0.45, 0.28, 0.14),
    "rural_village": (0.96, 0.46, 0.30, 0.14),
    "leveraged_retail": (0.95, 0.48, 0.32, 0.16),
}
_DEFAULT_CIRCLE_PROFILE = (0.93, 0.56, 0.36, 0.18)


class PredictRequest(BaseModel):
    row: Dict[str, Any]
    candidate_batch_size: Optional[int] = None


class PredictBatchRequest(BaseModel):
    rows: List[Dict[str, Any]]
    row_batch_size: Optional[int] = None
    candidate_batch_size: Optional[int] = None


class Sys15PredictRequest(BaseModel):
    row: Dict[str, Any]
    sys15_meta: Dict[str, Any] = {}
    candidate_batch_size: Optional[int] = None


class Sys15PredictBatchRequest(BaseModel):
    rows: List[Dict[str, Any]]
    sys15_metas: List[Dict[str, Any]] = []
    row_batch_size: Optional[int] = None
    candidate_batch_size: Optional[int] = None
    slow_batch_size: Optional[int] = None


def _norm_entropy(probs: List[float]) -> float:
    k = len(probs)
    if k <= 1:
        return 0.0
    h = 0.0
    for p in probs:
        if p > 1e-12:
            h -= p * math.log(p)
    return h / math.log(k)


def _last_valid_indices(attn_mask: torch.Tensor, padding_side: str) -> torch.Tensor:
    if padding_side == "left":
        return torch.full((attn_mask.shape[0],), attn_mask.shape[1] - 1, dtype=torch.long, device=attn_mask.device)
    return (attn_mask.sum(dim=1) - 1).clamp(min=0)


def _compact_priority_state(row: Dict[str, Any], max_chars: int = 1800) -> str:
    state = dict(row.get("state") or {})
    priority_keys = (
        "breaking_policy_shock",
        "breaking_policy",
        "breaking_event",
        "shock",
        "context",
        "global_context",
        "domain",
        "circle",
        "l3_belief_summary",
        "l1_recent_memory",
        "profile",
        "private_context",
    )
    ordered: Dict[str, Any] = {}
    for pk in priority_keys:
        if pk in state and state[pk] not in ("", None, []):
            ordered[pk] = state[pk]
    for k, v in state.items():
        if k not in ordered:
            ordered[k] = v

    s = json.dumps(ordered, ensure_ascii=False, separators=(",", ":"))
    if len(s) > max_chars:
        compacted = dict(ordered)
        for k, v in list(compacted.items()):
            if isinstance(v, list) and len(v) > 4 and k not in ("l1_recent_memory",):
                compacted[k] = [f"...({len(v) - 4} earlier)..."] + v[-4:]
        s = json.dumps(compacted, ensure_ascii=False, separators=(",", ":"))
        if len(s) > max_chars:
            s = s[:max_chars] + "..."
    return s


def _build_fast_single_pass_prompt(row: Dict[str, Any]) -> str:
    q = row.get("question") or {}
    instructions = str(q.get("instructions") or "Choose the single most realistic human action.")
    criteria = q.get("criteria") or {}
    cids = row.get("candidate_ids") or list(criteria.keys())
    state_json = _compact_priority_state(row, max_chars=1800)
    opts_txt = "\n".join(f"{cid}: {criteria.get(cid, cid)}" for cid in cids)
    valid = ", ".join(cids)
    return (
        "Predict the realistic human action choice for this citizen.\n"
        f"State: {state_json}\n"
        f"Task: {instructions}\n"
        f"Options:\n{opts_txt}\n"
        f"Select ONLY one option letter ({valid}).\n"
        "Answer:"
    )


def _build_slow_prompt(row: Dict[str, Any]) -> str:
    q = row.get("question") or {}
    instructions = str(q.get("instructions") or "Choose the single most realistic human action.")
    criteria = q.get("criteria") or {}
    cids = row.get("candidate_ids") or list(criteria.keys())
    state_json = _compact_priority_state(row, max_chars=2400)
    opts_txt = "\n".join(f"  {cid}: {criteria.get(cid, cid)}" for cid in cids)
    valid = ", ".join(cids)
    return (
        "You are an analytical System-2 human behavior simulator. Carefully read the resident's "
        "persona, financial/social constraints, and ANY breaking news, policy reform, supply shortage, "
        "or official fact-check bulletin in the state below.\n"
        f"State: {state_json}\n"
        f"Task: {instructions}\n"
        f"Options:\n{opts_txt}\n"
        f"Think carefully about how this specific person reacts to the current situation and official notices. "
        f"Respond with ONLY the single best option letter ({valid}).\n"
        "Answer:"
    )


def _cache_letter_ids(tok: Any) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {}
    for ch in ["A", "B", "C", "D", "E", "F", "G", "H"]:
        ids: List[int] = []
        for s in (ch, " " + ch):
            enc = tok.encode(s, add_special_tokens=False)
            if enc and int(enc[-1]) not in ids:
                ids.append(int(enc[-1]))
        out[ch] = ids
    return out


def _get_text_backbone_and_head(model: Any) -> Tuple[Any, Any]:
    lm_head = model.lm_head if hasattr(model, "lm_head") else model.get_output_embeddings()
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model, lm_head
    if hasattr(model, "language_model"):
        return model.language_model, lm_head
    if hasattr(model, "model"):
        return model.model, lm_head
    raise ValueError(f"Cannot locate text backbone on {type(model).__name__}")


@dataclass
class _QueuedJob:
    rows: List[Dict[str, Any]]
    metas: Optional[List[Dict[str, Any]]]
    fast_bs: int
    slow_bs: int
    future: concurrent.futures.Future


def create_app(
    fast_model_path: str,
    slow_model_path: str,
    served_name: str,
    default_fast_bs: int = 0,
    default_slow_bs: int = 0,
    coalesce_ms: float = 4.0,
) -> FastAPI:
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0

    print(f"[v11-asymmetric] Loading Fast S1 (1.7B distilled) from {fast_model_path} ...", flush=True)
    fast_tok = AutoTokenizer.from_pretrained(fast_model_path, local_files_only=True)
    if fast_tok.pad_token_id is None:
        fast_tok.pad_token = fast_tok.eos_token
    fast_tok.padding_side = "left"
    fast_model = AutoModelForCausalLM.from_pretrained(
        fast_model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    fast_backbone, fast_lm_head = _get_text_backbone_and_head(fast_model)
    fast_letters = _cache_letter_ids(fast_tok)

    print(f"[v11-asymmetric] Loading Slow S2 (Qwen3.5-9B) from {slow_model_path} ...", flush=True)
    slow_tok = AutoTokenizer.from_pretrained(slow_model_path, local_files_only=True)
    if slow_tok.pad_token_id is None:
        slow_tok.pad_token = slow_tok.eos_token
    slow_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        slow_model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    slow_backbone, slow_lm_head = _get_text_backbone_and_head(slow_model)
    slow_letters = _cache_letter_ids(slow_tok)

    load_s = round(time.time() - t0, 2)
    auto_f = 128 if vram_gb >= 65.0 else (64 if vram_gb >= 28.0 else 32)
    auto_s = 64 if vram_gb >= 65.0 else (24 if vram_gb >= 28.0 else 12)
    eff_fast_bs = default_fast_bs if default_fast_bs > 0 else auto_f
    eff_slow_bs = default_slow_bs if default_slow_bs > 0 else auto_s

    adaptive_caps = {
        "max_fast_tokens": int(260_000 if vram_gb >= 65.0 else (48_000 if vram_gb >= 28.0 else 20_000)),
        "max_slow_tokens": int(96_000 if vram_gb >= 65.0 else (18_000 if vram_gb >= 28.0 else 10_000)),
    }
    print(
        f"[v11-asymmetric] Ready in {load_s}s on {gpu_name} ({vram_gb:.1f} GiB) | "
        f"VRAM_alloc={torch.cuda.memory_allocated()/(1024**2):.0f}MB | fast_bs={eff_fast_bs}, slow_bs={eff_slow_bs}",
        flush=True,
    )

    stats: Dict[str, Any] = {
        "requests": 0,
        "coalesced_batches": 0,
        "rows": 0,
        "slow_rows": 0,
        "total_ms": 0.0,
        "fast_gpu_ms": 0.0,
        "slow_gpu_ms": 0.0,
        "effective_tokens": 0,
        "padded_tokens": 0,
        "oom_backoffs": 0,
    }
    stats_lock = threading.Lock()

    def _run_single_pass_scorer(
        backbone: Any,
        lm_head: Any,
        tok: Any,
        letters: Dict[str, List[int]],
        prompts: List[str],
        cids_list: List[List[str]],
        batch_size: int,
        cap_key: str,
        max_len: int,
    ) -> Tuple[List[List[float]], int, int]:
        n = len(prompts)
        if n == 0:
            return [], 0, 0
        encoded = tok(prompts, add_special_tokens=True, truncation=True, max_length=max_len, padding=False)
        lengths = [len(v) for v in encoded["input_ids"]]
        order = sorted(range(n), key=lambda idx: lengths[idx], reverse=True)
        sorted_ids = [encoded["input_ids"][idx] for idx in order]
        sorted_masks = [encoded["attention_mask"][idx] for idx in order]

        next_logits_chunks: List[torch.Tensor] = []
        eff_toks = 0
        pad_toks = 0
        with torch.inference_mode():
            cur_bs = max(1, batch_size)
            off = 0
            while off < n:
                lead_len = max(1, lengths[order[off]])
                tok_capped = max(2, adaptive_caps[cap_key] // lead_len)
                eff_bs = min(cur_bs, tok_capped)
                end = min(n, off + eff_bs)
                padded = tok.pad(
                    {"input_ids": sorted_ids[off:end], "attention_mask": sorted_masks[off:end]},
                    padding=True,
                    return_tensors="pt",
                )
                b_size, seq_len = padded["input_ids"].shape
                ii = padded["input_ids"].to(device, non_blocking=True)
                am = padded["attention_mask"].to(device, non_blocking=True)
                try:
                    hidden = backbone(input_ids=ii, attention_mask=am, use_cache=False, return_dict=True).last_hidden_state
                    last_idx = _last_valid_indices(am, tok.padding_side)
                    last_h = hidden[torch.arange(b_size, device=device), last_idx, :]
                    next_logits_chunks.append(lm_head(last_h).float())
                    eff_toks += int(sum(lengths[order[k]] for k in range(off, end)))
                    pad_toks += b_size * seq_len
                    off = end
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    with stats_lock:
                        stats["oom_backoffs"] += 1
                    adaptive_caps[cap_key] = max(4096, int((b_size * seq_len) * 0.65))
                    if eff_bs <= 2:
                        raise
                    cur_bs = max(2, eff_bs // 2)

        all_sorted_logits = torch.cat(next_logits_chunks, dim=0)
        first_cids = tuple(cids_list[0])
        if all(tuple(c) == first_cids for c in cids_list):
            cols = []
            for cid in first_cids:
                tids = letters.get(str(cid)) or [0]
                cols.append(all_sorted_logits[:, tids[0]] if len(tids) == 1 else torch.logsumexp(all_sorted_logits[:, tids], dim=1))
            sorted_probs = F.softmax(torch.stack(cols, dim=1), dim=1)
            inv = torch.empty(n, dtype=torch.long, device=device)
            inv[torch.tensor(order, dtype=torch.long, device=device)] = torch.arange(n, dtype=torch.long, device=device)
            return sorted_probs[inv].cpu().tolist(), eff_toks, pad_toks

        inv_map = {orig_i: sort_i for sort_i, orig_i in enumerate(order)}
        needed = sorted({tid for cids in cids_list for cid in cids for tid in (letters.get(str(cid)) or [0])})
        tid_to_col = {tid: col for col, tid in enumerate(needed)}
        compact_cpu = all_sorted_logits[:, needed].cpu()
        out_probs: List[List[float]] = []
        for orig_i, cids in enumerate(cids_list):
            rl = compact_cpu[inv_map[orig_i]]
            sc = []
            for cid in cids:
                tids = letters.get(str(cid)) or [0]
                cc = [tid_to_col[t] for t in tids]
                sc.append(rl[cc[0]] if len(cc) == 1 else torch.logsumexp(rl[cc], dim=0))
            out_probs.append(F.softmax(torch.stack(sc), dim=0).tolist())
        return out_probs, eff_toks, pad_toks

    def _run_fast(rows: List[Dict[str, Any]], fast_bs: int) -> Tuple[List[Dict[str, Any]], int, int]:
        prompts = [_build_fast_single_pass_prompt(r) for r in rows]
        cids_list = [list(r.get("candidate_ids") or list((r.get("question") or {}).get("criteria", {}).keys())) for r in rows]
        probs_list, eff_t, pad_t = _run_single_pass_scorer(
            fast_backbone, fast_lm_head, fast_tok, fast_letters, prompts, cids_list, fast_bs, "max_fast_tokens", 1280
        )
        preds = []
        for r, cids, probs in zip(rows, cids_list, probs_list):
            bi = max(range(len(probs)), key=probs.__getitem__)
            preds.append(
                {
                    "qid": r.get("qid", ""),
                    "candidate_ids": cids,
                    "probabilities": probs,
                    "prediction_index": bi,
                    "prediction": cids[bi],
                    "predicted_id": cids[bi],
                }
            )
        return preds, eff_t, pad_t

    def _run_sys15(
        rows: List[Dict[str, Any]],
        metas: List[Dict[str, Any]],
        fast_bs: int,
        slow_bs: int,
    ) -> Tuple[List[Dict[str, Any]], int, int, int, float, float]:
        tf0 = time.perf_counter()
        fast_preds, f_eff, f_pad = _run_fast(rows, fast_bs)
        fast_ms = (time.perf_counter() - tf0) * 1000.0

        slow_indices: List[int] = []
        slow_gammas: Dict[int, float] = {}
        slow_reasons: Dict[int, str] = {}

        for i, fp_rec in enumerate(fast_preds):
            meta = metas[i] if i < len(metas) else {}
            if not bool(meta.get("enable_slow", True)):
                continue
            circle = str(meta.get("circle", "")).strip()
            ent_thr, shock_gamma, ent_gamma, margin_thr = _CIRCLE_SYS15_PROFILE.get(circle, _DEFAULT_CIRCLE_PROFILE)
            if meta.get("entropy_threshold") is not None:
                ent_thr = float(meta["entropy_threshold"])

            fp = fp_rec["probabilities"]
            h_norm = _norm_entropy(fp)
            sp_desc = sorted(fp, reverse=True)
            top_margin = (sp_desc[0] - sp_desc[1]) if len(sp_desc) >= 2 else 1.0
            is_novel = bool(meta.get("is_novel_shock", meta.get("is_novel", False)))
            habit_cnt = int(meta.get("habituation_count", meta.get("habituation", 0)))
            force_slow = bool(meta.get("force_slow", False))

            gamma = 0.0
            reason = "fast_only"
            if force_slow:
                gamma = shock_gamma
                reason = "forced_slow"
            elif is_novel and habit_cnt < 2:
                gamma = shock_gamma * (1.0 if habit_cnt == 0 else 0.75)
                reason = "novel_shock"
            elif h_norm >= ent_thr and top_margin <= margin_thr:
                sig = 1.0 / (1.0 + math.exp(-16.0 * (h_norm - ent_thr)))
                gamma = ent_gamma * sig
                if gamma >= 0.05:
                    reason = "high_entropy_ambiguous"
                else:
                    gamma = 0.0

            if gamma > 0.0:
                slow_indices.append(i)
                slow_gammas[i] = gamma
                slow_reasons[i] = reason

        ts0 = time.perf_counter()
        slow_map: Dict[int, List[float]] = {}
        s_eff, s_pad = 0, 0
        if slow_indices:
            s_prompts = [_build_slow_prompt(rows[i]) for i in slow_indices]
            s_cids = [fast_preds[i]["candidate_ids"] for i in slow_indices]
            s_probs, s_eff, s_pad = _run_single_pass_scorer(
                slow_backbone, slow_lm_head, slow_tok, slow_letters, s_prompts, s_cids, slow_bs, "max_slow_tokens", 1536
            )
            for idx, sp in zip(slow_indices, s_probs):
                slow_map[idx] = sp
        slow_ms = (time.perf_counter() - ts0) * 1000.0

        out: List[Dict[str, Any]] = []
        for i, fp_rec in enumerate(fast_preds):
            cids = fp_rec["candidate_ids"]
            fp = fp_rec["probabilities"]
            h_norm = round(_norm_entropy(fp), 4)
            if i in slow_map:
                sp = slow_map[i]
                g = slow_gammas[i]
                fused = [(1.0 - g) * a + g * b for a, b in zip(fp, sp)]
                tot = sum(fused) or 1.0
                fused = [x / tot for x in fused]
                bi = max(range(len(fused)), key=fused.__getitem__)
                out.append(
                    {
                        "qid": fp_rec["qid"],
                        "candidate_ids": cids,
                        "probabilities": fused,
                        "predicted_id": cids[bi],
                        "prediction": cids[bi],
                        "used_slow": True,
                        "slow_reason": slow_reasons[i],
                        "gamma": round(g, 3),
                        "entropy_norm": h_norm,
                        "fast_probabilities": fp,
                        "slow_probabilities": sp,
                    }
                )
            else:
                out.append(
                    {
                        "qid": fp_rec["qid"],
                        "candidate_ids": cids,
                        "probabilities": fp,
                        "predicted_id": fp_rec["predicted_id"],
                        "prediction": fp_rec["prediction"],
                        "used_slow": False,
                        "slow_reason": "fast_only",
                        "gamma": 0.0,
                        "entropy_norm": h_norm,
                    }
                )
        return out, len(slow_indices), f_eff + s_eff, f_pad + s_pad, fast_ms, slow_ms

    job_q: "queue.Queue[_QueuedJob]" = queue.Queue()

    def _gpu_loop() -> None:
        while True:
            first = job_q.get()
            batch_jobs = [first]
            total_rows = len(first.rows)
            deadline = time.perf_counter() + (coalesce_ms / 1000.0)
            while total_rows < 256:
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    break
                try:
                    nxt = job_q.get(timeout=rem)
                    if (nxt.metas is None) == (first.metas is None):
                        batch_jobs.append(nxt)
                        total_rows += len(nxt.rows)
                    else:
                        job_q.put(nxt)
                        break
                except queue.Empty:
                    break

            merged_rows: List[Dict[str, Any]] = []
            merged_metas: List[Dict[str, Any]] = []
            slices: List[Tuple[int, int]] = []
            fbs = max(j.fast_bs for j in batch_jobs)
            sbs = max(j.slow_bs for j in batch_jobs)
            for j in batch_jobs:
                st = len(merged_rows)
                merged_rows.extend(j.rows)
                if j.metas is not None:
                    pm = list(j.metas) + [{}] * max(0, len(j.rows) - len(j.metas))
                    merged_metas.extend(pm[: len(j.rows)])
                slices.append((st, len(merged_rows)))

            te0 = time.perf_counter()
            try:
                if first.metas is None:
                    preds, eff_t, pad_t = _run_fast(merged_rows, fbs)
                    exec_ms = (time.perf_counter() - te0) * 1000.0
                    with stats_lock:
                        stats["coalesced_batches"] += 1
                        stats["rows"] += len(merged_rows)
                        stats["total_ms"] = round(stats["total_ms"] + exec_ms, 2)
                        stats["fast_gpu_ms"] = round(stats["fast_gpu_ms"] + exec_ms, 2)
                        stats["effective_tokens"] += eff_t
                        stats["padded_tokens"] += pad_t
                    for j, (a, b) in zip(batch_jobs, slices):
                        j.future.set_result((preds[a:b], 0, exec_ms))
                else:
                    preds, n_slow, eff_t, pad_t, f_ms, s_ms = _run_sys15(merged_rows, merged_metas, fbs, sbs)
                    exec_ms = (time.perf_counter() - te0) * 1000.0
                    with stats_lock:
                        stats["coalesced_batches"] += 1
                        stats["rows"] += len(merged_rows)
                        stats["slow_rows"] += n_slow
                        stats["total_ms"] = round(stats["total_ms"] + exec_ms, 2)
                        stats["fast_gpu_ms"] = round(stats["fast_gpu_ms"] + f_ms, 2)
                        stats["slow_gpu_ms"] = round(stats["slow_gpu_ms"] + s_ms, 2)
                        stats["effective_tokens"] += eff_t
                        stats["padded_tokens"] += pad_t
                    for j, (a, b) in zip(batch_jobs, slices):
                        sub = preds[a:b]
                        j.future.set_result((sub, sum(1 for p in sub if p.get("used_slow")), exec_ms))
            except Exception as exc:
                for j in batch_jobs:
                    if not j.future.done():
                        j.future.set_exception(exc)

    threading.Thread(target=_gpu_loop, name="ssinfra-v11-asym-batcher", daemon=True).start()

    def _submit(rows: List[Dict[str, Any]], metas: Optional[List[Dict[str, Any]]], fbs: Optional[int], sbs: Optional[int] = None):
        fut: concurrent.futures.Future = concurrent.futures.Future()
        job_q.put(_QueuedJob(rows=rows, metas=metas, fast_bs=fbs or eff_fast_bs, slow_bs=sbs or eff_slow_bs, future=fut))
        return fut.result()

    app = FastAPI(title="ssinfra v11 Asymmetric Dual-Model System 1.5 Server")

    @app.get("/health")
    def health() -> Dict[str, Any]:
        with stats_lock:
            snap = dict(stats)
        tot_rows = max(1, snap["rows"])
        tot_pad = max(1, snap["padded_tokens"])
        tot_s = max(1e-6, snap["total_ms"] / 1000.0)
        return {
            "status": "ok",
            "version": "v11-asymmetric-1.7b+9b",
            "model": served_name,
            "fast_model": fast_model_path,
            "slow_model": slow_model_path,
            "gpu": gpu_name,
            "vram_total_gb": round(vram_gb, 2),
            "vram_allocated_mb": round(torch.cuda.memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0,
            "vram_peak_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0,
            "load_sec": load_s,
            "dual_process_sys15": True,
            "default_row_batch_size": eff_fast_bs,
            "default_slow_batch_size": eff_slow_bs,
            "coalesce_ms": coalesce_ms,
            "slow_trigger_ratio": round(snap["slow_rows"] / tot_rows, 4),
            "padding_waste_pct": round(100.0 * (1.0 - snap["effective_tokens"] / tot_pad), 2) if snap["padded_tokens"] > 0 else 0.0,
            "effective_tokens_per_sec": round(snap["effective_tokens"] / tot_s, 1) if snap["rows"] > 0 else 0.0,
            "decisions_per_sec": round(snap["rows"] / tot_s, 2) if snap["rows"] > 0 else 0.0,
            **snap,
        }

    @app.post("/v1/s2mas/predict")
    def predict_one(req: PredictRequest) -> Dict[str, Any]:
        with stats_lock:
            stats["requests"] += 1
        preds, _, _ = _submit([req.row], None, req.candidate_batch_size)
        return preds[0]

    @app.post("/v1/s2mas/predict_batch")
    def predict_batch(req: PredictBatchRequest) -> Dict[str, Any]:
        if not req.rows:
            return {"predictions": [], "elapsed_ms": 0.0}
        with stats_lock:
            stats["requests"] += 1
        st = time.perf_counter()
        preds, _, _ = _submit(req.rows, None, req.candidate_batch_size)
        return {"predictions": preds, "elapsed_ms": round((time.perf_counter() - st) * 1000.0, 2)}

    @app.post("/v1/s2mas/predict_sys15")
    def predict_one_sys15(req: Sys15PredictRequest) -> Dict[str, Any]:
        with stats_lock:
            stats["requests"] += 1
        preds, _, _ = _submit([req.row], [req.sys15_meta], req.candidate_batch_size)
        return preds[0]

    @app.post("/v1/s2mas/predict_batch_sys15")
    def predict_batch_sys15(req: Sys15PredictBatchRequest) -> Dict[str, Any]:
        if not req.rows:
            return {"predictions": [], "slow_count": 0, "elapsed_ms": 0.0}
        with stats_lock:
            stats["requests"] += 1
        st = time.perf_counter()
        try:
            preds, n_slow, _ = _submit(req.rows, req.sys15_metas, req.candidate_batch_size, req.slow_batch_size)
            return {"predictions": preds, "slow_count": n_slow, "elapsed_ms": round((time.perf_counter() - st) * 1000.0, 2)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-model", default="/mnt/afs/260010107/projects/guojiamei/ssinfra/models/SSInfra-FastS1-Qwen3-1.7B-Distilled")
    ap.add_argument("--slow-model", default="/mnt/afs/260010107/models/Qwen3.5-9B")
    ap.add_argument("--served-name", default="ssinfra-asym-1.7b-9b")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=30121)
    ap.add_argument("--fast-batch-size", type=int, default=0)
    ap.add_argument("--slow-batch-size", type=int, default=0)
    ap.add_argument("--coalesce-ms", type=float, default=4.0)
    args = ap.parse_args()

    app = create_app(
        fast_model_path=args.fast_model,
        slow_model_path=args.slow_model,
        served_name=args.served_name,
        default_fast_bs=args.fast_batch_size,
        default_slow_bs=args.slow_batch_size,
        coalesce_ms=args.coalesce_ms,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
