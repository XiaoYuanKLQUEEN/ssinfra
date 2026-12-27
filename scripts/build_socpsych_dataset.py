"""Build a stratified, anti-bias YN-9b decision training dataset from SocSci210 (75%) + Psych-101 (25%).

Outputs JSONL rows strictly matching `/data/models/YN-9b/qwen_decision.py`'s native schema:
  {
    "qid": "...",
    "source": "socsci210" | "psych101",
    "group": "study_id:task_num" | "experiment_name",
    "state": {...},
    "question": {"instructions": "...", "criteria": {"1": "...", ...}},
    "candidate_ids": ["1", "2", ...],
    "label": "2"
  }
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re
from typing import Any, Dict, List, Optional, Tuple

import pyarrow.parquet as pq


def _clean_demo(demo: Any) -> Dict[str, Any]:
    if not isinstance(demo, dict):
        return {}
    out: Dict[str, Any] = {}
    for k, v in demo.items():
        if v is None:
            continue
        sv = str(v).strip()
        if not sv or sv.lower() in ("none", "nan", "null", "unknown"):
            continue
        out[k] = v
    return out


def _parse_socsci_options(stimuli: str) -> Optional[Tuple[str, str, Dict[str, str], List[str]]]:
    """Extract (vignette, question_instructions, criteria_dict, candidate_ids) from SocSci210 stimuli."""
    text = stimuli.strip()
    if not text or len(text) > 2200:
        return None

    # Split vignette and question when possible
    vignette = text
    instructions = "Answer the survey question below as this respondent."
    m_ask = re.search(r'(?:and then were asked|Then you were asked|you were asked)\s*:\s*["“](.+?)["”]', text, flags=re.DOTALL | re.IGNORECASE)
    if m_ask:
        instructions = m_ask.group(1).strip()
        vignette = text[: m_ask.start()].strip()

    # Pattern 1: "integer from X to Y, where X means A and Y means B"
    m_scale = re.search(
        r"from\s+(\d+)\s+to\s+(\d+)(?:[^.\n]*?where\s+\1\s+means\s+['\"“]?([^'\"”,.\n]+?)['\"”]?\s+and\s+\2\s+means\s+['\"“]?([^'\"”,.\n]+?)['\"”]?)?",
        text,
        flags=re.IGNORECASE,
    )
    if m_scale:
        lo, hi = int(m_scale.group(1)), int(m_scale.group(2))
        n_opt = hi - lo + 1
        if 2 <= n_opt <= 7:
            lo_lbl = (m_scale.group(3) or "").strip(" '\"“”.,;")
            hi_lbl = (m_scale.group(4) or "").strip(" '\"“”.,;")
            cids = [str(v) for v in range(lo, hi + 1)]
            criteria: Dict[str, str] = {}
            for v in range(lo, hi + 1):
                sv = str(v)
                if v == lo and lo_lbl:
                    criteria[sv] = f"{sv} ({lo_lbl})"
                elif v == hi and hi_lbl:
                    criteria[sv] = f"{sv} ({hi_lbl})"
                elif n_opt % 2 == 1 and v == (lo + hi) // 2 and lo_lbl and hi_lbl:
                    criteria[sv] = f"{sv} (Midpoint / Neutral)"
                else:
                    criteria[sv] = f"{sv} on scale {lo} to {hi}"
            return vignette[:1200], instructions[:400], criteria, cids

    # Pattern 2: "return 1 for 'X' or 2 for 'Y'" (2 to 6 discrete named options)
    pairs = re.findall(r"(\d+)\s+(?:for|=|means)\s+['\"“]([^'\"”]{1,80})['\"”]", text, flags=re.IGNORECASE)
    if pairs:
        criteria = {}
        cids = []
        for k, desc in pairs:
            if k not in criteria:
                criteria[k] = desc.strip()
                cids.append(k)
        if 2 <= len(cids) <= 7:
            return vignette[:1200], instructions[:400], criteria, cids

    return None


def collect_socsci210(
    raw_dir: Path,
    target_total: int,
    max_per_group: int,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    rng = random.Random(seed)
    pools: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    parquet_files = sorted(raw_dir.glob("socsci_*.parquet"))
    for pf in parquet_files:
        try:
            tbl = pq.read_table(pf, columns=["study_id", "task_num", "participant", "demographic", "stimuli", "response"])
        except Exception as exc:
            print(f"[warn] skip {pf.name}: {exc}", flush=True)
            continue

        n_rows = tbl.num_rows
        # Subsample scan stride for speed while keeping full study coverage
        indices = list(range(n_rows))
        rng.shuffle(indices)
        study_col = tbl["study_id"]
        task_col = tbl["task_num"]
        part_col = tbl["participant"]
        demo_col = tbl["demographic"]
        stim_col = tbl["stimuli"]
        resp_col = tbl["response"]

        for idx in indices:
            sid = str(study_col[idx].as_py())
            tnum = str(task_col[idx].as_py())
            grp = f"{sid}:t{tnum}"
            if len(pools[grp]) >= max_per_group:
                continue
            resp_raw = resp_col[idx].as_py()
            if resp_raw is None:
                continue
            resp_str = str(resp_raw).strip()
            if resp_str.endswith(".0"):
                resp_str = resp_str[:-2]
            stim = str(stim_col[idx].as_py() or "")
            parsed = _parse_socsci_options(stim)
            if not parsed:
                continue
            vignette, instructions, criteria, cids = parsed
            if resp_str not in criteria:
                continue
            demo = _clean_demo(demo_col[idx].as_py())
            if not demo:
                continue
            row = {
                "qid": f"socsci_{sid}_t{tnum}_p{part_col[idx].as_py()}",
                "source": "socsci210",
                "group": grp,
                "state": {
                    "respondent_persona": demo,
                    "scenario_context": vignette,
                },
                "question": {
                    "instructions": instructions,
                    "criteria": criteria,
                },
                "candidate_ids": cids,
                "label": resp_str,
            }
            pools[grp].append(row)

    # Balanced round-robin draw across all groups to prevent any study dominating
    groups = sorted(pools.keys())
    for g in groups:
        rng.shuffle(pools[g])

    selected: List[Dict[str, Any]] = []
    group_counts: Dict[str, int] = defaultdict(int)
    pos = {g: 0 for g in groups}
    while len(selected) < target_total:
        progressed = False
        for g in groups:
            if pos[g] < len(pools[g]):
                selected.append(pools[g][pos[g]])
                pos[g] += 1
                group_counts[g] += 1
                progressed = True
                if len(selected) >= target_total:
                    break
        if not progressed:
            break

    print(
        f"[SocSci210] collected {len(selected)} rows across {len(group_counts)} unique (study,task) groups "
        f"(raw pool groups={len(groups)})",
        flush=True,
    )
    return selected, dict(group_counts)


def collect_psych101(
    raw_dir: Path,
    target_total: int,
    max_per_exp: int,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    rng = random.Random(seed + 7)
    pools: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for sf in sorted(raw_dir.glob("psych101_slice_*.bin")):
        raw = sf.read_bytes().decode("utf-8", errors="ignore")
        lines = raw.splitlines()
        # Drop first and last partial lines from byte-range slice
        valid_lines = lines[1:-1] if len(lines) > 2 else lines
        rng.shuffle(valid_lines)

        for ln in valid_lines:
            ln = ln.strip()
            if not ln.startswith("{") or not ln.endswith("}"):
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            exp = str(obj.get("experiment", "unknown"))
            if len(pools[exp]) >= max_per_exp:
                continue
            txt = str(obj.get("text", ""))
            pid = str(obj.get("participant", "0"))
            matches = list(re.finditer(r"<<([^>\n]{1,12})>>", txt))
            if len(matches) < 2:
                continue
            # Discover discrete candidate option set within this participant transcript
            cids_set = sorted({m.group(1).strip() for m in matches if m.group(1).strip()})
            if not (2 <= len(cids_set) <= 6):
                continue

            # Extract instructions header (everything before the first choice's sentence)
            first_pos = matches[0].start()
            header = txt[: min(first_pos, 650)].strip()

            # Sample up to 3 well-spaced decision points from this participant
            pick_idxs = sorted(set([
                0,
                len(matches) // 3,
                (2 * len(matches)) // 3,
            ]))
            for mi in pick_idxs:
                if len(pools[exp]) >= max_per_exp:
                    break
                m = matches[mi]
                choice = m.group(1).strip()
                if choice not in cids_set:
                    continue
                prefix = txt[: m.start()]
                # Keep header + most recent trial context so sequence stays compact (<1200 chars)
                if len(prefix) > 1250:
                    recent = prefix[-700:]
                    ctx = header[:500] + "\n...\n" + recent
                else:
                    ctx = prefix
                # Clean << >> markers in history into natural text
                ctx = ctx.replace("<<", "").replace(">>", "").strip()
                criteria = {c: f"Press or choose option '{c}'" for c in cids_set}
                row = {
                    "qid": f"psych_{exp.replace('/', '_')}_p{pid}_t{mi}",
                    "source": "psych101",
                    "group": exp,
                    "state": {
                        "experiment": exp,
                        "participant_id": pid,
                        "experiment_transcript": ctx,
                    },
                    "question": {
                        "instructions": "Predict the exact option this human participant chooses next in this cognitive/behavioral experiment.",
                        "criteria": criteria,
                    },
                    "candidate_ids": cids_set,
                    "label": choice,
                }
                pools[exp].append(row)

    exps = sorted(pools.keys())
    for e in exps:
        rng.shuffle(pools[e])

    selected: List[Dict[str, Any]] = []
    exp_counts: Dict[str, int] = defaultdict(int)
    pos = {e: 0 for e in exps}
    while len(selected) < target_total:
        progressed = False
        for e in exps:
            if pos[e] < len(pools[e]):
                selected.append(pools[e][pos[e]])
                pos[e] += 1
                exp_counts[e] += 1
                progressed = True
                if len(selected) >= target_total:
                    break
        if not progressed:
            break

    print(
        f"[Psych-101] collected {len(selected)} rows across {len(exp_counts)} unique experiments: {dict(exp_counts)}",
        flush=True,
    )
    return selected, dict(exp_counts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="/data/projects/guojiamei/ssinfra/training/raw")
    ap.add_argument("--out-dir", default="/data/projects/guojiamei/ssinfra/training/data_socpsych")
    ap.add_argument("--socsci-total", type=int, default=9600)
    ap.add_argument("--psych-total", type=int, default=3200)
    ap.add_argument("--val-ratio", type=float, default=0.06)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    soc_rows, soc_counts = collect_socsci210(raw_dir, target_total=args.socsci_total, max_per_group=400, seed=args.seed)
    psy_rows, psy_counts = collect_psych101(raw_dir, target_total=args.psych_total, max_per_exp=900, seed=args.seed)

    rng = random.Random(args.seed)
    all_rows = soc_rows + psy_rows
    rng.shuffle(all_rows)

    n_val = max(200, int(len(all_rows) * args.val_ratio))
    val_rows = all_rows[:n_val]
    train_rows = all_rows[n_val:]

    with (out_dir / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "val.jsonl").open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "socsci_rows": len(soc_rows),
        "psych_rows": len(psy_rows),
        "socsci_ratio": round(len(soc_rows) / max(1, len(all_rows)), 4),
        "psych_ratio": round(len(psy_rows) / max(1, len(all_rows)), 4),
        "socsci_unique_groups": len(soc_counts),
        "psych_unique_experiments": len(psy_counts),
        "psych_exp_counts": psy_counts,
        "socsci_top10_groups": sorted(soc_counts.items(), key=lambda kv: -kv[1])[:10],
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved train={len(train_rows)}, val={len(val_rows)} -> {out_dir}", flush=True)
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
