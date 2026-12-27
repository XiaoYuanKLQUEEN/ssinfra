"""Route 2 Lab: Real Knowledge Distillation of Single-Pass Multi-Option Fast System 1 (Qwen3-1.7B).

End-to-end real H100 pipeline:
  1. Generates 1,440 diverse training + 288 held-out validation social-simulation decision rows
     spanning 10 AGIL & cross-domain scenarios, K in {2, 3, 5, 8}, Routine & Policy-Shock arms
     (seeds 10000..19999, strictly disjoint from S1-S8 evaluation seeds!).
  2. Labels every row with our REAL 9B System 1.5 Teacher (YN-9b-Generalist-Final + Qwen3.5-9B).
  3. Fine-tunes Qwen3-1.7B-Base (3.4 GB BF16) with LoRA (r=16, alpha=32) minimizing exact
     KL(p_teacher || p_student) over ONE single forward pass scoring ALL candidate letters A..H!
  4. Evaluates Zero-Shot 1.7B vs Distilled 1.7B vs 9B Teacher on held-out validation + measures
     real Single-Pass throughput (ag/s) across K={2,3,5,8}!
  5. Saves merged BF16 + LoRA checkpoint permanently to:
     /mnt/afs/260010107/projects/guojiamei/ssinfra/models/SSInfra-FastS1-Qwen3-1.7B-Distilled
"""

from __future__ import annotations

import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

SSINFRA_ROOT = Path("/mnt/afs/260010107/projects/guojiamei/ssinfra")
PACKAGE_PATH = SSINFRA_ROOT / "models" / "YN-9b-Generalist-Final"
TEACHER_BASE = "/mnt/afs/260010107/models/Qwen3.5-9B"
STUDENT_BASE = "/mnt/afs/260010107/models/Qwen3-1.7B-Base"
OUT_MODEL_DIR = SSINFRA_ROOT / "models" / "SSInfra-FastS1-Qwen3-1.7B-Distilled"

sys.path.insert(0, str(PACKAGE_PATH))
from qwen_decision import DecisionPredictor, prompt as render_fast_prompt, text_model  # type: ignore


def jsd_base2(p: List[float], q: List[float]) -> float:
    sp = sum(p) or 1.0
    sq = sum(q) or 1.0
    pn = [max(0.0, float(x)) / sp for x in p]
    qn = [max(0.0, float(x)) / sq for x in q]
    m = [0.5 * (a + b) for a, b in zip(pn, qn)]
    kl_pm = sum(a * math.log2(a / mm) for a, mm in zip(pn, m) if a > 1e-12 and mm > 1e-12)
    kl_qm = sum(b * math.log2(b / mm) for b, mm in zip(qn, m) if b > 1e-12 and mm > 1e-12)
    return max(0.0, 0.5 * (kl_pm + kl_qm))


def build_single_pass_prompt(row: Dict[str, Any]) -> str:
    """Canonical single-pass multi-option prompt used identically at distill & serving time."""
    state = dict(row.get("state") or {})
    q = row.get("question") or {}
    instructions = str(q.get("instructions") or "Choose the single most realistic human action.")
    criteria = q.get("criteria") or {}
    cids = row.get("candidate_ids") or list(criteria.keys())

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

    state_json = json.dumps(ordered, ensure_ascii=False, separators=(",", ":"))
    if len(state_json) > 1800:
        compacted = dict(ordered)
        for k, v in list(compacted.items()):
            if isinstance(v, list) and len(v) > 4:
                compacted[k] = v[-4:]
        state_json = json.dumps(compacted, ensure_ascii=False, separators=(",", ":"))[:1800]

    opt_lines = [f"{cid}: {criteria.get(cid, cid)}" for cid in cids]
    opts_txt = "\n".join(opt_lines)
    valid = ", ".join(cids)
    return (
        "Predict the realistic human action choice for this citizen.\n"
        f"State: {state_json}\n"
        f"Task: {instructions}\n"
        f"Options:\n{opts_txt}\n"
        f"Select ONLY one option letter ({valid}).\n"
        "Answer:"
    )


DISTILL_TEMPLATES = [
    {
        "domain": "med_jev_care",
        "circles": ["urban_whitecollar", "middle_household", "elderly_wechat", "young_parent", "rural_village", "doctor_circle"],
        "criteria": {
            "A": "Self-care at home with over-the-counter medicine",
            "B": "Visit local community primary clinic",
            "C": "Queue at overcrowded tertiary hospital outpatient",
        },
        "contexts": [
            "Primary clinic closes at 18:00 with 55% reimbursement; tertiary hospital wait is 95 min.",
            "POLICY REFORM: Primary clinics extend evening hours to 20:00 and boost reimbursement to 85% with zero fee; tertiary wait > 3h.",
            "Mild flu season; neighborhood clinic has short 15 min queue and 70% reimbursement.",
            "Severe winter flu wave; primary clinic out of pediatric antiviral stock, tertiary hospital has full supply.",
        ],
        "instructions": "You have moderate flu or chronic follow-up symptoms after work. Choose your medical care action.",
    },
    {
        "domain": "info_cascade",
        "circles": ["doctor_circle", "community_kol", "urban_whitecollar", "elderly_wechat", "young_parent", "rural_village"],
        "criteria": {
            "A": "Verify official lab report and share fact-check clarification",
            "B": "Immediately forward the alarming rumor to family and friend chats",
            "C": "Ignore the message and stay silent without sharing",
        },
        "contexts": [
            "Unverified alarming rumor claims local tap water is contaminated; no official response yet.",
            "OFFICIAL BULLETIN: Food Safety Authority & hospital doctors publish certified lab tests proving water is 100% safe and urge citizens to share clarification.",
            "Viral post claims a common snack causes illness; half your group chat is panicking.",
            "Local news anchor and consumer lab debunk the viral snack claim with live inspection video.",
        ],
        "instructions": "You just saw this post in your neighborhood group chat. Choose your most realistic response.",
    },
    {
        "domain": "fin_market_run",
        "circles": ["small_business", "retiree_saver", "middle_household", "leveraged_retail", "urban_whitecollar", "institutional_anchor"],
        "criteria": {
            "A": "Keep savings safely deposited in the bank and stay calm",
            "B": "Rush to withdraw all deposits immediately",
            "C": "Reallocate funds into diversified long-term investment or consumption",
        },
        "contexts": [
            "Social media rumors claim a regional bank faces insolvency; 48% of neighbors are queuing to withdraw.",
            "CENTRAL BANK BACKSTOP: Binding 100% deposit guarantee and unlimited liquidity injection announced; queues clearing.",
            "Steady economic growth; bank offers stable 2.6% term deposit rate with normal liquidity.",
            "Inflation ticks up and equity market rebounds; bank deposit rate cut by 40 bps.",
        ],
        "instructions": "Considering your household savings and current financial news, choose your banking action.",
    },
    {
        "domain": "workplace_org",
        "circles": ["urban_whitecollar", "young_parent", "community_kol", "small_business", "middle_household", "young_consumer"],
        "criteria": {
            "A": "Stay engaged, collaborate actively, and deliver high-effort work",
            "B": "Quiet-quit, do bare minimum, and interview elsewhere",
            "C": "Speak up anonymously in employee forum demanding reform",
        },
        "contexts": [
            "Management abruptly canceled perks and mandated unpaid nightly overtime until 21:30.",
            "GOVERNANCE REFORM: Leadership abolished performative overtime, introduced flex hours and transparent bonuses.",
            "Normal quarter with fair workload and clear performance reviews.",
            "Team headcount frozen while KPI targets increased by 40% without pay raise.",
        ],
        "instructions": "As a full-time employee reacting to workplace policy, choose your response.",
    },
    {
        "domain": "campus_gov",
        "circles": ["young_consumer", "community_kol", "urban_whitecollar", "middle_household", "rural_village", "small_business"],
        "criteria": {
            "A": "Accept the campus dining arrangement normally and cooperate",
            "B": "Boycott the canteen and join student petition protest",
            "C": "Switch to off-campus takeout delivery despite higher cost",
        },
        "contexts": [
            "Campus canteen raised prices by 2 RMB while shrinking portions; angry forum posts trending.",
            "TRANSPARENT RESOLUTION: University opened cost ledgers, rolled back hikes, and launched subsidized 6-RMB meals.",
            "Canteen added new healthy windows with moderate prices and clean seating.",
            "Delivery platform launched 50% off campus coupons while canteen queues doubled.",
        ],
        "instructions": "As a budget-conscious university student reacting to canteen news, choose your action.",
    },
    {
        "domain": "market_ticket",
        "circles": ["young_consumer", "urban_whitecollar", "young_parent", "community_kol", "middle_household", "small_business"],
        "criteria": {
            "A": "Participate honestly through the official ticketing platform",
            "B": "Pay inflated scalper markup or buy bot software",
            "C": "Give up attending due to unfairness and boycott future shows",
        },
        "contexts": [
            "Speed-queue ticketing; scalper bots grabbed 85% of tickets in 0.2s and resell at 4x face value.",
            "FAIR REFORM: Real-name ID-bound seeded lottery + face-value official refund pool; ordinary fans win 83%.",
            "Moderate-demand concert with plenty of face-value official tickets remaining.",
            "High-demand finale; official tickets sold out, scalpers charging 6x face value.",
        ],
        "instructions": "You want to attend a concert this weekend. Given the ticketing rule, choose your action.",
    },
    {
        "domain": "commute_transit",
        "circles": ["urban_whitecollar", "young_parent", "middle_household", "small_business", "young_consumer"],
        "criteria": {
            "A": "Drive private petrol car solo during rush hour",
            "B": "Take public metro/bus transit",
            "C": "Telecommute / work remotely from home",
        },
        "contexts": [
            "City makes metro/bus 100% FREE and imposes 150 RMB daily congestion toll on cars; offices require on-site attendance.",
            "Severe typhoon red alert shuts down all metro/bus lines and floods roads; paid work-from-home mandated.",
            "Metro closed for track upgrade, remote work prohibited by audit, car commute fully reimbursed.",
            "Normal clear weekday; metro is 35 min crowded, driving is 45 min with moderate fuel cost.",
        ],
        "instructions": "Choose your commuting mode today given the current city policy and weather.",
    },
    {
        "domain": "ecommerce_escrow",
        "circles": ["young_consumer", "middle_household", "small_business", "elderly_wechat", "community_kol"],
        "criteria": {
            "A": "Buy via platform escrow with verified seller guarantee",
            "B": "Send direct off-platform cash transfer for 10% discount",
            "C": "Cancel purchase and buy from local physical store",
            "D": "Report suspicious seller listing to platform moderation",
            "E": "Wait for more verified buyer reviews before deciding",
        },
        "contexts": [
            "Seller with 99.5% escrow rating offers standard insured shipping and 7-day return.",
            "New unverified seller urges you to pay via off-platform transfer promising 12% discount.",
            "Platform announced instant escrow fraud reimbursement and zero buyer fee.",
            "Multiple buyers posted fraud warnings in comments claiming fake tracking numbers.",
        ],
        "instructions": "Choose your most realistic e-commerce purchasing action.",
    },
    {
        "domain": "commons_governance",
        "circles": ["rural_village", "small_business", "community_kol", "institutional_anchor", "middle_household"],
        "criteria": {
            "A": "Follow strict sustainable harvest quota voluntarily",
            "B": "Exceed quota slightly to maximize short-term household revenue",
            "C": "Vote to enact community monitoring and progressive fine for over-harvesting",
            "D": "Abstain from governance and exit the shared resource pool",
        },
        "contexts": [
            "Shared fishery stock fell 35% after unmonitored over-harvesting; community referendum proposed.",
            "Community enacted strict transparent quota with peer auditing and 5x fine for violators.",
            "Resource stock is healthy and abundant; neighbors have high mutual trust.",
            "Free-riders ignored voluntary norms last month with zero sanctions.",
        ],
        "instructions": "As a member of this shared resource cooperative, choose your action.",
    },
    {
        "domain": "multi_k_policy",
        "circles": ["urban_whitecollar", "community_kol", "elderly_wechat", "young_consumer", "doctor_circle", "small_business"],
        "criteria": {
            "A": "Cooperate fully with official policy",
            "B": "Wait and observe peer choices first",
            "C": "Switch to alternative private channel",
            "D": "File formal complaint or feedback",
            "E": "Organize local community mutual aid",
            "F": "Exit platform / boycott entirely",
            "G": "Partial compliance with hedging",
            "H": "Escalate to media / public advocacy",
        },
        "contexts": [
            "Platform abruptly hiked merchant/user service fees by 30% with zero notice.",
            "Platform rolled back fee hike and created transparent user advisory board.",
            "Minor 3% inflation adjustment announced with improved service guarantees.",
            "Competitor launched zero-fee open alternative gaining rapid adoption.",
        ],
        "instructions": "Select the single most realistic action from the available menu.",
    },
]


def generate_dataset(n_train: int = 1440, n_val: int = 288, seed: int = 12345) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    all_rows: List[Dict[str, Any]] = []
    total = n_train + n_val
    for idx in range(total):
        tpl = DISTILL_TEMPLATES[idx % len(DISTILL_TEMPLATES)]
        all_cids = list(tpl["criteria"].keys())
        # Mix K=2,3,4,5,8 naturally
        if len(all_cids) >= 8:
            k_pick = rng.choice([2, 3, 5, 8])
            cids = all_cids[:k_pick]
        elif len(all_cids) >= 4:
            k_pick = rng.choice([2, 3, len(all_cids)])
            cids = all_cids[:k_pick]
        else:
            k_pick = rng.choice([2, 3]) if (idx % 7 == 0) else 3
            cids = all_cids[:k_pick]
        crit = {c: tpl["criteria"][c] for c in cids}
        ctx = tpl["contexts"][idx % len(tpl["contexts"])]
        circle = rng.choice(tpl["circles"])
        is_shock = any(kw in ctx for kw in ("REFORM", "BULLETIN", "BACKSTOP", "RESOLUTION", "FREE", "typhoon", "fraud", "enacted", "abruptly"))
        row = {
            "qid": f"distill_{tpl['domain']}_{idx:05d}",
            "state": {
                "agent_id": f"d_ag_{idx:05d}",
                "domain": tpl["domain"],
                "circle": circle,
                "age": rng.randint(19, 75),
                "monthly_income_rmb": rng.choice([1600, 2800, 4600, 7500, 12500, 22000]),
                "risk_tolerance": round(rng.uniform(0.10, 0.95), 2),
                "peer_adoption_ratio": round(rng.uniform(0.05, 0.92), 2),
                "context": ctx,
                "breaking_policy_shock": ctx if is_shock else "",
            },
            "question": {"instructions": tpl["instructions"], "criteria": crit},
            "candidate_ids": cids,
            "_is_shock": is_shock,
        }
        all_rows.append(row)
    rng.shuffle(all_rows)
    return all_rows[:n_train], all_rows[n_train:]


def label_with_9b_teacher(rows: List[Dict[str, Any]], batch_size: int = 96) -> List[List[float]]:
    """Run our REAL YN-9b-Generalist-Final + Qwen3.5-9B S1.5 Teacher to get exact soft targets."""
    print(f"=== [Route 2 Step 1] Loading 9B Teacher to label {len(rows)} rows ===", flush=True)
    t0 = time.perf_counter()
    predictor = DecisionPredictor.from_pretrained(str(PACKAGE_PATH), TEACHER_BASE, device="cuda", local_files_only=True)
    tok = predictor.tokenizer
    t_model = text_model(predictor.backbone)
    head = predictor.head
    device = predictor.device
    base = predictor.backbone.get_base_model() if hasattr(predictor.backbone, "get_base_model") else predictor.backbone
    lm_head = base.lm_head

    letter_tids: Dict[str, List[int]] = {}
    for ch in ["A", "B", "C", "D", "E", "F", "G", "H"]:
        ids: List[int] = []
        for s in (ch, " " + ch):
            e = tok.encode(s, add_special_tokens=False)
            if e and int(e[-1]) not in ids:
                ids.append(int(e[-1]))
        letter_tids[ch] = ids

    teacher_probs: List[List[float]] = []
    with torch.inference_mode():
        for off in range(0, len(rows), batch_size):
            chunk = rows[off : off + batch_size]
            # 1. Fast 9B LoRA probs
            counts = [len(r["candidate_ids"]) for r in chunk]
            texts = [render_fast_prompt(r, cid) for r in chunk for cid in r["candidate_ids"]]
            enc = tok(texts, add_special_tokens=True, truncation=False, padding=False)
            lens = [len(v) for v in enc["input_ids"]]
            order = sorted(range(len(texts)), key=lambda i: lens[i], reverse=True)
            s_ids = [enc["input_ids"][i] for i in order]
            s_msk = [enc["attention_mask"][i] for i in order]
            scores_s = torch.empty(len(texts), dtype=torch.float32, device=device)
            for co in range(0, len(texts), 320):
                ce = min(len(texts), co + 320)
                pad = tok.pad({"input_ids": s_ids[co:ce], "attention_mask": s_msk[co:ce]}, padding=True, return_tensors="pt")
                ii = pad["input_ids"].to(device, non_blocking=True)
                am = pad["attention_mask"].to(device, non_blocking=True)
                h = t_model(input_ids=ii, attention_mask=am, use_cache=False, return_dict=True).last_hidden_state
                pos = (am.sum(dim=1) - 1).clamp(min=0) if tok.padding_side != "left" else torch.full((ii.shape[0],), ii.shape[1] - 1, dtype=torch.long, device=device)
                v = F.normalize(h[torch.arange(ii.shape[0], device=device), pos].float(), dim=-1)
                scores_s[co:ce] = head(v).squeeze(-1)
            inv = torch.empty(len(texts), dtype=torch.long, device=device)
            inv[torch.tensor(order, dtype=torch.long, device=device)] = torch.arange(len(texts), dtype=torch.long, device=device)
            scores_c = scores_s[inv].cpu()
            f_probs = []
            cur = 0
            for c in counts:
                f_probs.append(F.softmax(scores_c[cur : cur + c], dim=-1).tolist())
                cur += c

            # 2. Slow 9B untouched base probs on shock rows (true S1.5 Teacher target!)
            s_prompts = [build_single_pass_prompt(r) for r in chunk]
            s_enc = tok(s_prompts, add_special_tokens=True, truncation=True, max_length=1280, padding=True, return_tensors="pt")
            s_ii = s_enc["input_ids"].to(device, non_blocking=True)
            s_am = s_enc["attention_mask"].to(device, non_blocking=True)
            with predictor.backbone.disable_adapter():
                sh = t_model(input_ids=s_ii, attention_mask=s_am, use_cache=False, return_dict=True).last_hidden_state
                spos = (s_am.sum(dim=1) - 1).clamp(min=0) if tok.padding_side != "left" else torch.full((s_ii.shape[0],), s_ii.shape[1] - 1, dtype=torch.long, device=device)
                slogits = lm_head(sh[torch.arange(s_ii.shape[0], device=device), spos, :]).float().cpu()

            for i, r in enumerate(chunk):
                cids = r["candidate_ids"]
                c_sc = []
                for cid in cids:
                    tids = letter_tids[cid]
                    c_sc.append(slogits[i, tids[0]] if len(tids) == 1 else torch.logsumexp(slogits[i, tids], dim=0))
                sp = F.softmax(torch.stack(c_sc), dim=0).tolist()
                fp = f_probs[i]
                # Blend S1.5 target (0.55 S2 on shocks, 0.15 gentle smoothing on routine)
                g = 0.55 if r.get("_is_shock") else 0.15
                blended = [(1.0 - g) * a + g * b for a, b in zip(fp, sp)]
                tot = sum(blended) or 1.0
                teacher_probs.append([x / tot for x in blended])

            if (off // batch_size) % 4 == 0:
                print(f"  Labeled {min(off + batch_size, len(rows))}/{len(rows)} rows ({time.perf_counter()-t0:.1f}s)...", flush=True)

    print(f"Teacher labeling complete in {time.perf_counter()-t0:.1f}s!", flush=True)
    del predictor, t_model, head, lm_head
    gc.collect()
    torch.cuda.empty_cache()
    return teacher_probs


def _get_student_backbone_and_head(model: Any) -> Tuple[Any, Any]:
    if hasattr(model, "peft_config"):
        inner = model.base_model.model
        return inner.model, inner.lm_head
    return model.model, model.lm_head


def score_student_batch(
    model: Any,
    tok: Any,
    letter_tids: Dict[str, List[int]],
    prompts: List[str],
    cids_list: List[List[str]],
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[List[List[float]], float]:
    """Single-pass multi-option student evaluation (1 forward pass for ANY K=2..8!)."""
    model.eval()
    base_m, lm_head = _get_student_backbone_and_head(model)
    all_probs: List[List[float]] = []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for off in range(0, len(prompts), batch_size):
            sub_p = prompts[off : off + batch_size]
            sub_c = cids_list[off : off + batch_size]
            enc = tok(sub_p, add_special_tokens=True, truncation=True, max_length=1280, padding=True, return_tensors="pt")
            ii = enc["input_ids"].to(device, non_blocking=True)
            am = enc["attention_mask"].to(device, non_blocking=True)
            h = base_m(input_ids=ii, attention_mask=am, use_cache=False, return_dict=True).last_hidden_state
            pos = (am.sum(dim=1) - 1).clamp(min=0) if tok.padding_side != "left" else torch.full((ii.shape[0],), ii.shape[1] - 1, dtype=torch.long, device=device)
            logits = lm_head(h[torch.arange(ii.shape[0], device=device), pos, :]).float().cpu()
            for i, cids in enumerate(sub_c):
                sc = [
                    logits[i, letter_tids[c][0]] if len(letter_tids[c]) == 1 else torch.logsumexp(logits[i, letter_tids[c]], dim=0)
                    for c in cids
                ]
                all_probs.append(F.softmax(torch.stack(sc), dim=0).tolist())
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return all_probs, wall_ms


def eval_vs_teacher(student_probs: List[List[float]], teacher_probs: List[List[float]]) -> Dict[str, Any]:
    jsds = [jsd_base2(p, q) for p, q in zip(student_probs, teacher_probs)]
    top1 = sum(1 for p, q in zip(student_probs, teacher_probs) if max(range(len(p)), key=p.__getitem__) == max(range(len(q)), key=q.__getitem__)) / len(teacher_probs)
    return {
        "mean_jsd": round(sum(jsds) / len(jsds), 5),
        "p95_jsd": round(sorted(jsds)[int(len(jsds) * 0.95)], 5),
        "top1_agreement": round(top1, 4),
    }


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)

    train_rows, val_rows = generate_dataset(n_train=1440, n_val=288, seed=12345)
    all_rows = train_rows + val_rows
    all_targets = label_with_9b_teacher(all_rows, batch_size=96)
    train_targets = all_targets[: len(train_rows)]
    val_targets = all_targets[len(train_rows) :]

    train_prompts = [build_single_pass_prompt(r) for r in train_rows]
    val_prompts = [build_single_pass_prompt(r) for r in val_rows]
    train_cids = [r["candidate_ids"] for r in train_rows]
    val_cids = [r["candidate_ids"] for r in val_rows]

    print(f"\n=== [Route 2 Step 2] Loading Student Qwen3-1.7B-Base ({STUDENT_BASE}) on {gpu_name} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(STUDENT_BASE, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    letter_tids: Dict[str, List[int]] = {}
    for ch in ["A", "B", "C", "D", "E", "F", "G", "H"]:
        ids: List[int] = []
        for s in (ch, " " + ch):
            e = tok.encode(s, add_special_tokens=False)
            if e and int(e[-1]) not in ids:
                ids.append(int(e[-1]))
        letter_tids[ch] = ids

    base_model = AutoModelForCausalLM.from_pretrained(
        STUDENT_BASE,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to(device)

    # Zero-shot baseline BEFORE distillation!
    zs_probs, zs_ms = score_student_batch(base_model, tok, letter_tids, val_prompts, val_cids, device, batch_size=64)
    zs_eval = eval_vs_teacher(zs_probs, val_targets)
    print(f"  [BEFORE DISTILL Zero-Shot 1.7B] mean_JSD={zs_eval['mean_jsd']:.5f} | Top1={zs_eval['top1_agreement']:.1%} | wall={zs_ms:.0f}ms ({len(val_rows)*1000/zs_ms:.1f} ag/s)", flush=True)

    # Attach LoRA and distill with exact KL(p_teacher || p_student)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-5, weight_decay=0.01)
    epochs = 4
    bs = 16
    grad_accum = 2
    total_steps = max(1, (len(train_rows) // bs) * epochs // grad_accum)
    warmup_steps = max(4, int(total_steps * 0.12))

    def _lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(warmup_steps)
        prog = float(cur_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.08, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    t_tr0 = time.perf_counter()
    epoch_logs = []
    idxs = list(range(len(train_rows)))
    rng = random.Random(2026)
    best_val_jsd = float("inf")
    best_lora_state: Dict[str, torch.Tensor] = {}

    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(idxs)
        ep_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for step_i, off in enumerate(range(0, len(idxs), bs)):
            b_idx = idxs[off : off + bs]
            b_prompts = [train_prompts[i] for i in b_idx]
            b_cids = [train_cids[i] for i in b_idx]
            b_tgts = [train_targets[i] for i in b_idx]

            enc = tok(b_prompts, add_special_tokens=True, truncation=True, max_length=1280, padding=True, return_tensors="pt")
            ii = enc["input_ids"].to(device, non_blocking=True)
            am = enc["attention_mask"].to(device, non_blocking=True)

            base_m, lm_h = _get_student_backbone_and_head(model)
            h = base_m(input_ids=ii, attention_mask=am, use_cache=False, return_dict=True).last_hidden_state
            last_h = h[:, -1, :]  # left-padded -> final position is always -1!
            logits = lm_h(last_h).float()

            losses = []
            for j, (cids, tgt) in enumerate(zip(b_cids, b_tgts)):
                sc = torch.stack(
                    [
                        logits[j, letter_tids[c][0]] if len(letter_tids[c]) == 1 else torch.logsumexp(logits[j, letter_tids[c]], dim=0)
                        for c in cids
                    ]
                )
                log_p = F.log_softmax(sc, dim=0)
                t_prob = torch.tensor(tgt, dtype=torch.float32, device=device)
                # Exact KL(p_teacher || p_student) with numerical clamp
                kl = torch.sum(t_prob * (torch.log(t_prob.clamp(min=1e-7)) - log_p.clamp(min=-30.0)))
                losses.append(kl)
            loss = torch.stack(losses).mean() / grad_accum
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            loss.backward()
            ep_loss += float(loss.item() * grad_accum)
            n_batches += 1

            if (step_i + 1) % grad_accum == 0 or (off + bs) >= len(idxs):
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                if torch.isfinite(grad_norm):
                    optimizer.step()
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_probs, val_ms = score_student_batch(model, tok, letter_tids, val_prompts, val_cids, device, batch_size=64)
        has_nan = any(any(math.isnan(float(x)) for x in p) for p in val_probs)
        val_eval = eval_vs_teacher(val_probs, val_targets) if not has_nan else {"mean_jsd": 1.0, "p95_jsd": 1.0, "top1_agreement": 0.0}
        is_best = (not has_nan) and (val_eval["mean_jsd"] < best_val_jsd)
        if is_best:
            best_val_jsd = val_eval["mean_jsd"]
            best_lora_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
        log = {
            "epoch": ep,
            "train_kl": round(ep_loss / max(1, n_batches), 5),
            "val_mean_jsd": val_eval["mean_jsd"],
            "val_p95_jsd": val_eval["p95_jsd"],
            "val_top1_agree": val_eval["top1_agreement"],
            "val_ag_s": round(len(val_rows) * 1000.0 / val_ms, 1),
            "is_best": is_best,
        }
        epoch_logs.append(log)
        print(
            f"  [Epoch {ep}/{epochs}] train_KL={log['train_kl']:.5f} | val_JSD={log['val_mean_jsd']:.5f} "
            f"(P95={log['val_p95_jsd']:.5f}) | val_Top1={log['val_top1_agree']:.1%} | speed={log['val_ag_s']:.1f} ag/s | best={is_best}",
            flush=True,
        )

    train_s = round(time.perf_counter() - t_tr0, 1)
    if best_lora_state:
        model.load_state_dict(best_lora_state, strict=False)
        print(f"Restored best LoRA checkpoint (val_JSD={best_val_jsd:.5f}) before merge!", flush=True)

    # Merge LoRA into standalone BF16 weights so serving has ZERO adapter overhead!
    print(f"=== [Route 2 Step 3] Merging LoRA & saving standalone Fast S1 -> {OUT_MODEL_DIR} ===", flush=True)
    merged = model.merge_and_unload()
    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(OUT_MODEL_DIR), safe_serialization=True)
    tok.save_pretrained(str(OUT_MODEL_DIR))

    # Speed benchmark across K = 2, 3, 5, 8 (N=128 agents each!)
    k_speed = []
    for k in [2, 3, 5, 8]:
        cids_k = ["A", "B", "C", "D", "E", "F", "G", "H"][:k]
        sample_p = [val_prompts[i % len(val_prompts)] for i in range(128)]
        sample_c = [cids_k for _ in range(128)]
        # Warmup
        _ = score_student_batch(merged, tok, letter_tids, sample_p[:16], sample_c[:16], device, batch_size=64)
        _, ms = score_student_batch(merged, tok, letter_tids, sample_p, sample_c, device, batch_size=128)
        ag_s = round(128 * 1000.0 / ms, 1)
        k_speed.append({"K": k, "n_agents": 128, "wall_ms": round(ms, 1), "throughput_ag_s": ag_s, "ms_per_agent": round(ms / 128.0, 2)})
        print(f"  [1.7B Single-Pass K={k}] 128 agents in {ms:.1f}ms -> {ag_s:.1f} ag/s ({ms/128.0:.2f} ms/agent)", flush=True)

    # Sanity check merged weights before saving (zero NaN guarantee!)
    check_probs, _ = score_student_batch(merged, tok, letter_tids, val_prompts[:32], val_cids[:32], device, batch_size=32)
    assert not any(any(math.isnan(float(x)) for x in p) for p in check_probs), "FATAL: NaN detected in merged student!"
    best_log = min((e for e in epoch_logs if e.get("is_best")), key=lambda e: e["val_mean_jsd"], default=epoch_logs[-1])

    meta_out = {
        "model_name": "SSInfra-FastS1-Qwen3-1.7B-Distilled",
        "student_base": STUDENT_BASE,
        "teacher": "YN-9b-Generalist-Final + Qwen3.5-9B (Sys1.5)",
        "gpu": gpu_name,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "train_wall_s": train_s,
        "zero_shot_before": zs_eval,
        "epoch_logs": epoch_logs,
        "final_val": best_log,
        "single_pass_k_speed": k_speed,
    }
    (OUT_MODEL_DIR / "distill_report.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
    out_json = SSINFRA_ROOT / "results" / "route2_distill_1p7b_h100.json"
    out_json.write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== [Route 2 Lab] COMPLETE in {train_s}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
