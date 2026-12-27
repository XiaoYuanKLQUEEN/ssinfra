"""Build Loop 3 targeted polish dataset (6,000 leak-free rows) from v2 clean pools.

Focuses on the exact remaining weaknesses diagnosed in Loop 2:
  - 55% fresh SocSci210 rows (3,300 rows, emphasizing the tail of the 405-group pool not yet seen in v2B)
  - 33% Psych-101 rows (1,980 rows across all 10 cognitive psychology experiments)
  - 12% balanced dynamic-shock + neutral-ID prompt-invariance calibration anchors (720 rows)
Strictly verifies 0% overlap with locked `/data/projects/guojiamei/ssinfra/training/data_socpsych/val.jsonl`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import random
from typing import Any, Dict, List


V1_VAL = Path("/data/projects/guojiamei/ssinfra/training/data_socpsych/val.jsonl")
V2_DIR = Path("/data/projects/guojiamei/ssinfra/training/data_socpsych_v2")
OUT_JSONL = V2_DIR / "train_v3.jsonl"


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> None:
    val_rows = load_jsonl(V1_VAL)
    locked_qids = {r["qid"] for r in val_rows}

    socsci = [r for r in load_jsonl(V2_DIR / "pool_socsci.jsonl") if r["qid"] not in locked_qids]
    psych = [r for r in load_jsonl(V2_DIR / "pool_psych.jsonl") if r["qid"] not in locked_qids]
    anchors = load_jsonl(V2_DIR / "pool_anchors.jsonl")

    rng = random.Random(3030)

    # Prioritize fresh SocSci210 tail (indices 6600..end) plus stratified draw from head
    socsci_tail = socsci[6600:]
    socsci_head = socsci[:6600]
    rng.shuffle(socsci_tail)
    rng.shuffle(socsci_head)
    sel_socsci = (socsci_tail + socsci_head)[:3300]

    # Diverse Psych-101 across all 10 cognitive psychology experiments
    rng.shuffle(psych)
    sel_psych = psych[:1980]

    # Balanced dynamic anchors + paired neutral-ID invariance regularization
    rng.shuffle(anchors)
    base_anchors = anchors[:480]
    inv_pairs: List[Dict[str, Any]] = []
    for idx, a in enumerate(base_anchors[:240]):
        dup = copy.deepcopy(a)
        dup["qid"] = f"{a['qid']}_inv_{idx}"
        # Perturb irrelevant administrative metadata only, keeping exact same human label
        if isinstance(dup.get("state"), dict):
            dup["state"]["record_ref_code"] = f"REF-{rng.randint(10000, 99999)}"
        inv_pairs.append(dup)
    sel_anchors = base_anchors + inv_pairs  # 720 total

    rows = sel_socsci + sel_psych + sel_anchors
    rng.shuffle(rows)

    overlap = sum(1 for r in rows if r["qid"] in locked_qids)
    assert overlap == 0, f"Leakage detected: {overlap}"

    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[V3 DATASET READY] total={len(rows)} | socsci={len(sel_socsci)} ({len(sel_socsci)/len(rows)*100:.1f}%) | "
        f"psych={len(sel_psych)} ({len(sel_psych)/len(rows)*100:.1f}%) | "
        f"anchors+inv={len(sel_anchors)} ({len(sel_anchors)/len(rows)*100:.1f}%) | val_overlap={overlap}",
        flush=True,
    )


if __name__ == "__main__":
    main()
