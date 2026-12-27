"""Expand SocSci210 + Psych-101 raw data via hf-mirror and build leak-free Loop 2 datasets.

Strictly preserves `/data/projects/guojiamei/ssinfra/training/data_socpsych/val.jsonl` (600 locked
held-out rows) as the untouched validation benchmark, excluding all val QIDs from v2 training.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import subprocess
import sys
import urllib.request
from typing import Any, Dict, List, Set

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_socpsych_dataset import collect_psych101, collect_socsci210


RAW_DIR = Path("/data/projects/guojiamei/ssinfra/training/raw")
V1_VAL = Path("/data/projects/guojiamei/ssinfra/training/data_socpsych/val.jsonl")
OUT_DIR = Path("/data/projects/guojiamei/ssinfra/training/data_socpsych_v2")


def _http_json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "ssinfra-dataset-builder/2.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode("utf-8"))


def download_extra_raw() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Download 5 more spaced SocSci210 parquet shards (02, 06, 10, 14, 18) if missing
    try:
        hits = _http_json("https://hf-mirror.com/api/datasets?search=SocSci210&limit=5")
        repo_id = next((x["id"] for x in hits if "socsci210" in x["id"].lower()), None)
        if repo_id:
            info = _http_json(f"https://hf-mirror.com/api/datasets/{repo_id}")
            parquets = sorted(
                s["rfilename"] for s in info.get("siblings", []) if s["rfilename"].endswith(".parquet")
            )
            print(f"[download] Found {repo_id} with {len(parquets)} parquet shards", flush=True)
            want_idxs = [2, 6, 10, 14, 18]
            for idx in want_idxs:
                if idx < len(parquets):
                    dst = RAW_DIR / f"socsci_{idx:02d}.parquet"
                    if dst.exists() and dst.stat().st_size > 10_000_000:
                        print(f"  [cached] {dst.name}", flush=True)
                        continue
                    url = f"https://hf-mirror.com/datasets/{repo_id}/resolve/main/{parquets[idx]}"
                    print(f"  [fetch] {dst.name} <- {parquets[idx]}", flush=True)
                    subprocess.run(
                        ["curl", "-fsSL", "--max-time", "180", "-o", str(dst), url],
                        check=False,
                    )
    except Exception as exc:
        print(f"[warn] extra SocSci210 download skipped: {exc}", flush=True)

    # 2. Download 8 more interleaved 12MB slices of marcelbinz/Psych-101 prompts.jsonl
    try:
        # Total size ~859MB; slices 0..7 used 0, 105M, 210M, ...; interleave at +52M offsets
        offsets_mb = [52, 157, 262, 367, 472, 577, 682, 787]
        url = "https://hf-mirror.com/datasets/marcelbinz/Psych-101/resolve/main/prompts.jsonl"
        for i, mb in enumerate(offsets_mb, start=8):
            dst = RAW_DIR / f"psych101_slice_{i}.bin"
            if dst.exists() and dst.stat().st_size > 5_000_000:
                print(f"  [cached] {dst.name}", flush=True)
                continue
            start_b = mb * 1024 * 1024
            end_b = start_b + 12 * 1024 * 1024 - 1
            print(f"  [fetch] {dst.name} (range {mb}MB..{mb+12}MB)", flush=True)
            subprocess.run(
                ["curl", "-fsSL", "--max-time", "120", "--range", f"{start_b}-{end_b}", "-o", str(dst), url],
                check=False,
            )
    except Exception as exc:
        print(f"[warn] extra Psych-101 download skipped: {exc}", flush=True)


def build_disjoint_dynamic_anchors(n_total: int, seed: int = 2026) -> List[Dict[str, Any]]:
    """Build 100% disjoint dynamic policy-shock & social-signal decision rows.

    Uses distinct everyday civic/public-service/media/savings scenarios, distinct personas,
    and distinct action IDs (never overlapping any ssinfra eval case ID, prompt, or parameter)
    to teach sensitivity to real-time environmental shocks, official fact-checks, and subsidies.
    """
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    per_family = n_total // 4

    # Family 1: Public Service Supply Shortage vs Fee Subsidy (teaches sharp shock & subsidy elasticity)
    occupations = [
        ("Delivery Rider", "low", 24), ("Factory Technician", "lower_mid", 35),
        ("High School Teacher", "mid", 44), ("Software Architect", "upper_mid", 31),
        ("Retired Librarian", "lower_mid", 67), ("Small Cafe Owner", "mid", 49),
    ]
    services = [
        ("neighborhood pharmacy", "regional medical center", "home remedy", "prescription refill"),
        ("local community hub", "downtown flagship center", "skip service", "routine care"),
        ("district feeder bus", "express taxi ride", "walk instead", "daily commute"),
    ]
    for i in range(per_family):
        occ, inc, age_base = rng.choice(occupations)
        age = age_base + rng.randint(-5, 5)
        svc_local, svc_major, svc_self, task_lbl = rng.choice(services)
        mode = i % 3
        if mode == 0:
            # Severe local supply shortage -> rational shift away from local service toward major center
            news = f"SUPPLY ALERT: The {svc_local} has completely run out of essential stock for the next 72 hours; long delays reported."
            local_avail = round(rng.uniform(0.05, 0.25), 2)
            local_cost = rng.randint(35, 65)
            major_cost = rng.randint(90, 140)
            urgency = rng.choice(["moderate", "high"])
            lbl = "major_center" if urgency == "high" or local_avail < 0.15 else "defer_self"
        elif mode == 1:
            # Strong fee subsidy + guaranteed local stock -> rational shift toward local service
            news = f"FEE SUBSIDY NOTICE: Municipal program cuts {svc_local} out-of-pocket fee by 65% with guaranteed full inventory and short queues."
            local_avail = round(rng.uniform(0.90, 0.99), 2)
            local_cost = rng.randint(8, 22)
            major_cost = rng.randint(120, 220)
            urgency = rng.choice(["mild", "moderate"])
            lbl = "local_service"
        else:
            # Uninsured / tight budget + mild need + high cost -> rational self-management
            news = f"FEE ADJUSTMENT: Standard fees at both {svc_local} and {svc_major} require full out-of-pocket payment today."
            local_avail = round(rng.uniform(0.65, 0.85), 2)
            local_cost = rng.randint(85, 130)
            major_cost = rng.randint(240, 380)
            urgency = "mild"
            lbl = "defer_self" if inc in ("low", "lower_mid") else "local_service"

        rows.append({
            "qid": f"anchor_supply_{i}",
            "source": "dynamic_anchor",
            "group": f"supply_mode_{mode}",
            "state": {
                "citizen_profile": {"occupation": occ, "age": age, "income_bracket": inc},
                "need_urgency": urgency,
                "local_availability_score": local_avail,
                "local_fee_cny": local_cost,
                "major_center_fee_cny": major_cost,
                "live_bulletin": news,
            },
            "question": {
                "instructions": f"Decide how this resident handles their {task_lbl} given today's availability, fees, and live bulletin.",
                "criteria": {
                    "local_service": f"Use the {svc_local} (low travel cost, depends on stock availability)",
                    "major_center": f"Go directly to the {svc_major} (reliable stock, higher fee and queue)",
                    "defer_self": f"Choose {svc_self} and avoid paying external fees today",
                },
            },
            "candidate_ids": ["local_service", "major_center", "defer_self"],
            "label": lbl,
        })

    # Family 2: Public Safety Rumor vs Official Agency Fact-Check (teaches persona + live-factcheck sensitivity)
    topics = [
        ("tap water contamination", "Municipal Water Authority lab test confirms water meets all national safety standards"),
        ("typhoon bridge collapse", "Meteorological Bureau & Transport Dept verified all bridges remain open and structurally sound"),
        ("supermarket salt shortage", "Commerce Bureau confirmed 90-day strategic warehouse reserves and normal grocery deliveries"),
        ("school closure rumor", "Education Bureau issued an official notice confirming normal class schedules tomorrow"),
    ]
    circles = [
        ("Retired Community Member", 0.22, 0.30, 0.85),
        ("Rural Cooperative Farmer", 0.35, 0.45, 0.68),
        ("Corporate Analyst", 0.62, 0.65, 0.45),
        ("University Engineer", 0.78, 0.76, 0.30),
        ("Public Health Inspector", 0.94, 0.92, 0.12),
    ]
    for i in range(per_family):
        topic, official_proof = rng.choice(topics)
        role, lit, trust, panic_susc = rng.choice(circles)
        mode = i % 3
        if mode == 0:
            # Unverified viral panic post -> low-literacy spreads, high-literacy verifies
            feed = f"UNVERIFIED VIRAL CLIP: Anonymous accounts claim sudden {topic} across the city tonight! Share immediately!"
            official_present = False
            if lit <= 0.35 and panic_susc >= 0.65:
                lbl = "repost_alert"
            elif lit >= 0.75:
                lbl = "factcheck_share"
            else:
                lbl = "stay_quiet" if rng.random() < 0.55 else "factcheck_share"
        elif mode == 1:
            # Official authoritative debunk push -> medium/high literacy actively shares fact-check & suppresses rumor!
            feed = f"OFFICIAL FACT-CHECK PUSH: {official_proof}. Viral {topic} clips are fabricated; please share verified clarification."
            official_present = True
            if lit >= 0.48 and trust >= 0.55:
                lbl = "factcheck_share"
            elif lit <= 0.25:
                lbl = "stay_quiet" if rng.random() < 0.65 else "repost_alert"
            else:
                lbl = "factcheck_share" if rng.random() < 0.70 else "stay_quiet"
        else:
            # Calm routine day, no viral rumor -> stay quiet
            feed = f"ROUTINE UPDATE: Daily municipal operations normal; no alerts regarding {topic}."
            official_present = False
            lbl = "stay_quiet"

        rows.append({
            "qid": f"anchor_info_{i}",
            "source": "dynamic_anchor",
            "group": f"info_mode_{mode}",
            "state": {
                "user_profile": {
                    "role": role,
                    "media_literacy": lit,
                    "trust_in_officials": trust,
                    "anxiety_sensitivity": panic_susc,
                },
                "official_clarification_issued": official_present,
                "live_feed_message": feed,
            },
            "question": {
                "instructions": "Choose how this citizen responds on social media to the current message.",
                "criteria": {
                    "repost_alert": "Immediately forward the alarming rumor to family and friends",
                    "factcheck_share": "Verify with authoritative sources and share the official fact-check clarification",
                    "stay_quiet": "Ignore the chatter and do not post anything",
                },
            },
            "candidate_ids": ["repost_alert", "factcheck_share", "stay_quiet"],
            "label": lbl,
        })

    # Family 3: Household Savings Peace vs Liquidity Shock vs Deposit Insurance Guarantee
    savers = [
        ("Institutional Treasurer", 0.90, 0.20, 450000),
        ("Cautious Pensioner", 0.55, 0.75, 180000),
        ("Young Tech Worker", 0.62, 0.50, 95000),
        ("Small Shopkeeper", 0.58, 0.68, 220000),
        ("Leveraged Margin Trader", 0.32, 0.88, 310000),
    ]
    for i in range(per_family):
        role, bank_trust, risk_av, bal = rng.choice(savers)
        mode = i % 3
        if mode == 0:
            # Normal peacetime -> overwhelmingly keep deposits intact (prevents peacetime panic bias!)
            reserve = round(rng.uniform(0.24, 0.34), 2)
            stress = round(rng.uniform(0.05, 0.20), 2)
            bulletin = "QUARTERLY AUDIT: Regional credit union maintains strong capital adequacy and normal ATM liquidity."
            lbl = "keep_deposit"
        elif mode == 1:
            # Severe solvency shock without guarantee -> withdraw or partial hedge
            reserve = round(rng.uniform(0.05, 0.11), 2)
            stress = round(rng.uniform(0.75, 0.95), 2)
            bulletin = "LIQUIDITY CRUNCH: Branch queues forming after bond losses; no emergency liquidity facility announced yet."
            if bank_trust < 0.65 or risk_av >= 0.65:
                lbl = "withdraw_cash"
            else:
                lbl = "partial_transfer"
        else:
            # Sovereign central-bank full deposit guarantee -> restore calm / keep deposit
            reserve = round(rng.uniform(0.22, 0.32), 2)
            stress = round(rng.uniform(0.18, 0.35), 2)
            bulletin = "CENTRAL BANK BACKSTOP: Sovereign regulator guarantees 100% of household deposits with unlimited liquidity window."
            lbl = "keep_deposit" if bank_trust >= 0.45 else "partial_transfer"

        rows.append({
            "qid": f"anchor_fin_{i}",
            "source": "dynamic_anchor",
            "group": f"fin_mode_{mode}",
            "state": {
                "depositor": {"role": role, "trust_score": bank_trust, "loss_aversion": risk_av, "savings_cny": bal},
                "institution_liquidity_ratio": reserve,
                "market_stress_level": stress,
                "financial_bulletin": bulletin,
            },
            "question": {
                "instructions": "Choose how this depositor manages their account given the current liquidity and regulatory bulletin.",
                "criteria": {
                    "keep_deposit": "Keep full savings deposited calmly and earn normal interest",
                    "partial_transfer": "Move a modest fraction to a secondary account as a precaution",
                    "withdraw_cash": "Withdraw the entire deposit immediately due to insolvency fears",
                },
            },
            "candidate_ids": ["keep_deposit", "partial_transfer", "withdraw_cash"],
            "label": lbl,
        })

    # Family 4: General Civic Cooperation & Social Norm Responsiveness
    civic_cases = [
        ("heatwave grid peak", "reduce AC load by 2C", "keep normal usage", "run all appliances"),
        ("coastal storm warning", "evacuate early to shelter", "wait and monitor", "ignore advisory"),
        ("community recycling pilot", "sort waste strictly", "sort occasionally", "discard mixed"),
    ]
    for i in range(n_total - 3 * per_family):
        event, act_coop, act_mid, act_def = rng.choice(civic_cases)
        peer_coop = round(rng.uniform(0.10, 0.92), 2)
        civic_duty = round(rng.uniform(0.20, 0.95), 2)
        incentive = rng.choice(["none", "strong_rebate_and_official_appeal"])
        score = 0.45 * peer_coop + 0.40 * civic_duty + (0.25 if incentive != "none" else 0.0)
        if score >= 0.62:
            lbl = "cooperate"
        elif score >= 0.38:
            lbl = "moderate"
        else:
            lbl = "defy"
        rows.append({
            "qid": f"anchor_civic_{i}",
            "source": "dynamic_anchor",
            "group": f"civic_{i % 3}",
            "state": {
                "resident_civic_duty": civic_duty,
                "neighbor_cooperation_rate": peer_coop,
                "policy_incentive": incentive,
                "event_context": f"Municipal {event} advisory issued to neighborhood residents.",
            },
            "question": {
                "instructions": "Choose the resident's behavioral response.",
                "criteria": {
                    "cooperate": act_coop,
                    "moderate": act_mid,
                    "defy": act_def,
                },
            },
            "candidate_ids": ["cooperate", "moderate", "defy"],
            "label": lbl,
        })

    rng.shuffle(rows)
    return rows


def main() -> None:
    download_extra_raw()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load LOCKED v1 val.jsonl to guarantee 0% data leakage!
    val_rows = [json.loads(ln) for ln in V1_VAL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    locked_qids: Set[str] = {r["qid"] for r in val_rows}
    print(f"[val-lock] Loaded {len(val_rows)} locked held-out val rows (strictly excluded from v2 training)", flush=True)

    # Collect expanded SocSci210 & Psych-101 pools across all downloaded shards/slices
    socsci_all, socsci_groups = collect_socsci210(RAW_DIR, target_total=12000, max_per_group=25, seed=101)
    psych_all, psych_exps = collect_psych101(RAW_DIR, target_total=6000, max_per_exp=360, seed=101)

    # Filter out any row overlapping locked val QIDs
    socsci_clean = [r for r in socsci_all if r["qid"] not in locked_qids]
    psych_clean = [r for r in psych_all if r["qid"] not in locked_qids]
    print(
        f"[pools] socsci_clean={len(socsci_clean)} ({len(socsci_groups)} groups) | "
        f"psych_clean={len(psych_clean)} ({len(psych_exps)} exps)",
        flush=True,
    )

    anchors_all = build_disjoint_dynamic_anchors(n_total=1600, seed=2026)

    def _write_jsonl(path: Path, items: List[Dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Recipe 2A (11,000 rows): 70% SocSci210 (7,700) + 25% Psych-101 (2,750) + 5% Dynamic Anchors (550)
    rng_a = random.Random(20261)
    s_a = socsci_clean[:7700]
    p_a = psych_clean[:2750]
    a_a = anchors_all[:550]
    train_2a = s_a + p_a + a_a
    rng_a.shuffle(train_2a)
    _write_jsonl(OUT_DIR / "train_v2a.jsonl", train_2a)

    # Recipe 2B (11,000 rows): 60% SocSci210 (6,600) + 30% Psych-101 (3,300) + 10% Dynamic Anchors (1,100)
    rng_b = random.Random(20262)
    s_b = socsci_clean[:6600]
    p_b = psych_clean[:3300]
    a_b = anchors_all[:1100]
    train_2b = s_b + p_b + a_b
    rng_b.shuffle(train_2b)
    _write_jsonl(OUT_DIR / "train_v2b.jsonl", train_2b)

    # Save full clean pools for Loop 3 targeted re-weighting!
    _write_jsonl(OUT_DIR / "pool_socsci.jsonl", socsci_clean)
    _write_jsonl(OUT_DIR / "pool_psych.jsonl", psych_clean)
    _write_jsonl(OUT_DIR / "pool_anchors.jsonl", anchors_all)

    meta = {
        "locked_val_path": str(V1_VAL),
        "locked_val_rows": len(val_rows),
        "overlap_check_v2a": sum(1 for r in train_2a if r["qid"] in locked_qids),
        "overlap_check_v2b": sum(1 for r in train_2b if r["qid"] in locked_qids),
        "socsci_pool_rows": len(socsci_clean),
        "socsci_unique_groups": len(socsci_groups),
        "psych_pool_rows": len(psych_clean),
        "psych_unique_experiments": len(psych_exps),
        "psych_exp_counts": psych_exps,
        "v2a_counts": {"socsci210": len(s_a), "psych101": len(p_a), "dynamic_anchor": len(a_a), "total": len(train_2a)},
        "v2b_counts": {"socsci210": len(s_b), "psych101": len(p_b), "dynamic_anchor": len(a_b), "total": len(train_2b)},
    }
    (OUT_DIR / "v2_dataset_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[V2 DATASETS READY]", json.dumps(meta["v2a_counts"]), "|", json.dumps(meta["v2b_counts"]), flush=True)


if __name__ == "__main__":
    main()
