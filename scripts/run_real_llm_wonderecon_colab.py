#!/usr/bin/env python3
"""Real GPU-LLM-Driven WonderEcon 13-Tick Cognitive & Dialogue Runner for Colab A100.

Couples SocietyIR v1.2 ReferenceEngine (`wonderecon_macroeconomy.societyir.json`,
156 agents, 13 monthly ticks across China's 2010-2011 PBOC tightening cycle) and the
240-person CFPS/CGSS 8-life-domain Persona Database (`persona_pool.json`) with a
real open-weights bilingual instruction LLM (`Qwen/Qwen2.5-7B-Instruct` in BF16 on
NVIDIA A100, with automatic fallback to `Qwen/Qwen2.5-3B-Instruct` only if loading
the 7B model fails).

Generates:
  - 13 ticks x 24 stratified spotlight citizens = 312 real batched LLM cognitive calls
  - 13 ticks x 2 co-located 3-turn peer dialogues = 26 real LLM multi-turn dialogues
  - Full real hardware telemetry (GPU name, VRAM, wall seconds, generated tokens, tok/s)

Outputs verified JSON artifact to `/content/wonderecon_real_llm_a100_run.json` (or `--output`).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

# Ensure societyir is importable whether run from /content/ssinfra_work or repo root
for _cand in (
    Path(__file__).resolve().parent.parent,
    Path("/content/ssinfra_work"),
    Path("/content"),
    Path.cwd(),
):
    if (_cand / "societyir").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from societyir.benchmarks import load_benchmark_spec
from societyir.compiler.validator import compile_world
from societyir.personas import load_persona_pool
from societyir.semantics.engine import ReferenceEngine
from societyir.viz_trace import export_process_trace

MONTH_LABELS: list[tuple[str, str]] = [
    ("2010年10月", "Oct 2010"),
    ("2010年11月", "Nov 2010"),
    ("2010年12月", "Dec 2010"),
    ("2011年1月", "Jan 2011"),
    ("2011年2月", "Feb 2011"),
    ("2011年3月", "Mar 2011"),
    ("2011年4月", "Apr 2011"),
    ("2011年5月", "May 2011"),
    ("2011年6月", "Jun 2011"),
    ("2011年7月", "Jul 2011"),
    ("2011年8月", "Aug 2011"),
    ("2011年9月", "Sep 2011"),
    ("2011年10月", "Oct 2011"),
]

ZONE_NAMES: dict[str, tuple[str, str]] = {
    "central_bank": ("央行与财政署", "Central Bank & Treasury"),
    "labor_factory": ("工业制造与雇佣区", "Industry & Labor"),
    "goods_market": ("商品消费市场", "Goods Market"),
    "stock_exchange": ("证券交易所", "Stock Exchange"),
    "commercial_bank": ("商业银行营业厅", "Commercial Banks"),
    "residential_plaza": ("居民社区广场", "Residential Plaza"),
}

ACTION_ZH: dict[str, str] = {
    "goods_order": "商品市场采购消费",
    "stock_order": "证券交易所买卖调仓",
    "deposit_order": "商业银行定期储蓄存款",
    "labor_order": "劳动力市场求职/排班雇佣",
    "loan_order": "商业银行信贷借贷",
    "prod_plan": "工厂排产定价与研发投入",
    "cb_policy": "货币政策操作",
    "gov_fiscal": "财政转移支付",
    "noop": "持币观望暂不操作",
}

ROLE_ZH: dict[str, str] = {
    "hh_lf": "劳动年龄居民户",
    "hh_nlf": "非劳动力居民户（退休/学生/投资或资深人士）",
    "firm_nec": "民生必需品制造企业厂长",
    "firm_lux": "高端可选消费品企业品牌经理",
}

REQUIRED_AGENT_STR_KEYS = (
    "emotion_zh",
    "emotion_en",
    "observation_zh",
    "observation_en",
    "belief_update_zh",
    "belief_update_en",
    "cot_reasoning_zh",
    "cot_reasoning_en",
    "speech_zh",
    "speech_en",
    "action_plan_zh",
    "action_plan_en",
    "reflection_zh",
    "reflection_en",
)


def log(msg: str) -> None:
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Robustly extract the outermost JSON object from LLM output."""
    text = raw_text.strip()
    if not text:
        return None

    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if fence_match:
        candidates = [fence_match.group(1)]
    else:
        candidates = []

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(text[start : end + 1])

    for cand in candidates:
        for attempt in (
            cand,
            re.sub(r",\s*([}\]])", r"\1", cand),
            re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", re.sub(r",\s*([}\]])", r"\1", cand)),
        ):
            try:
                obj = json.loads(attempt)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return None


def validate_and_normalize_agent_record(obj: dict[str, Any] | None) -> dict[str, Any] | None:
    """Validate strict real-LLM cognitive JSON schema and normalize numeric ranges."""
    if not isinstance(obj, dict):
        return None

    cleaned: dict[str, Any] = {}
    for k in REQUIRED_AGENT_STR_KEYS:
        val = obj.get(k)
        if not isinstance(val, str) or len(val.strip()) < 2:
            return None
        cleaned[k] = val.strip()

    # Enforce substantive Chinese inner CoT reasoning (not a one-liner)
    if len(cleaned["cot_reasoning_zh"]) < 45:
        return None

    try:
        ei = int(round(float(obj.get("emotion_intensity", -1))))
        sl = int(round(float(obj.get("stress_level", -1))))
    except Exception:
        return None
    if not (0 <= ei <= 100 and 0 <= sl <= 100):
        return None
    cleaned["emotion_intensity"] = ei
    cleaned["stress_level"] = sl

    raw_probs = obj.get("probs")
    if not isinstance(raw_probs, list) or len(raw_probs) < 3:
        return None
    probs_clean: list[dict[str, Any]] = []
    weights: list[float] = []
    for item in raw_probs[:3]:
        if not isinstance(item, dict):
            return None
        lzh = str(item.get("label_zh", "")).strip()
        len_ = str(item.get("label_en", "")).strip()
        if not lzh or not len_:
            return None
        try:
            p_val = float(item.get("p", 0.0))
        except Exception:
            return None
        if p_val < 0:
            p_val = 0.0
        probs_clean.append({"label_zh": lzh, "label_en": len_, "p": p_val})
        weights.append(p_val)

    total_w = sum(weights)
    if total_w <= 0:
        return None
    # Normalize to exact 1.00 sum with 2 decimals
    norm = [round(w / total_w, 2) for w in weights]
    diff = round(1.0 - sum(norm), 2)
    norm[0] = round(max(0.01, norm[0] + diff), 2)
    # Re-ensure exact 1.00
    norm[2] = round(1.0 - norm[0] - norm[1], 2)
    if norm[2] < 0:
        norm = [0.50, 0.30, 0.20]
    for i in range(3):
        probs_clean[i]["p"] = norm[i]
    cleaned["probs"] = probs_clean
    return cleaned


def validate_and_normalize_dialogue(
    obj: dict[str, Any] | None,
    speaker_a: dict[str, Any],
    speaker_b: dict[str, Any],
    place_id: str,
) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    topic_zh = str(obj.get("topic_zh", "")).strip()
    topic_en = str(obj.get("topic_en", "")).strip()
    if len(topic_zh) < 4 or len(topic_en) < 4:
        return None
    raw_turns = obj.get("turns")
    if not isinstance(raw_turns, list) or len(raw_turns) != 3:
        return None

    expected_speakers = [speaker_a, speaker_b, speaker_a]
    turns_out: list[dict[str, Any]] = []
    for idx, t_item in enumerate(raw_turns):
        if not isinstance(t_item, dict):
            return None
        tzh = str(t_item.get("text_zh", "")).strip()
        ten = str(t_item.get("text_en", "")).strip()
        if len(tzh) < 10 or len(ten) < 10:
            return None
        sp = expected_speakers[idx]
        turns_out.append(
            {
                "speaker_id": sp["id"],
                "speaker_name_zh": sp["name_zh"],
                "speaker_name_en": sp["name_en"],
                "text_zh": tzh,
                "text_en": ten,
            }
        )

    pzh, pen = ZONE_NAMES.get(place_id, ("居民社区广场", "Residential Plaza"))
    return {
        "place_id": place_id,
        "place_zh": pzh,
        "place_en": pen,
        "topic_zh": topic_zh,
        "topic_en": topic_en,
        "participants": [speaker_a["id"], speaker_b["id"]],
        "turns": turns_out,
    }


def load_llm(preferred_model: str, fallback_model: str) -> tuple[Any, Any, str, str]:
    """Load real open-weights LLM on CUDA (BF16 on Ampere+, FP16 on Turing; VRAM-aware 7B->3B fallback)."""
    assert torch.cuda.is_available(), "CUDA GPU is required for real GPU LLM execution!"
    major, minor = torch.cuda.get_device_capability(0)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        use_dtype = torch.bfloat16
        dtype_name = "bfloat16"
    else:
        use_dtype = torch.float16
        dtype_name = "float16"

    # Unquantized 7B in BF16/FP16 requires ~15.2 GB weights + KV cache (~18+ GB VRAM).
    if vram_gb < 18.0 and preferred_model != fallback_model:
        log(
            f"GPU {gpu_name} has {vram_gb:.2f} GB VRAM (cc {major}.{minor}, < 18 GB required for "
            f"unquantized {preferred_model}); using fallback {fallback_model} in {dtype_name}."
        )
        candidates = (fallback_model,)
    else:
        candidates = (preferred_model, fallback_model)

    for model_id in candidates:
        try:
            log(f"Loading model '{model_id}' in torch.{dtype_name} on {gpu_name} ({vram_gb:.2f} GB)...")
            t0 = time.perf_counter()
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
            tokenizer.padding_side = "left"
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=use_dtype,
                device_map="cuda",
                attn_implementation="sdpa",
            )
            model.eval()
            log(f"Loaded '{model_id}' in {time.perf_counter() - t0:.1f}s.")
            return tokenizer, model, model_id, dtype_name
        except Exception as exc:
            log(f"Failed loading '{model_id}': {exc!r}")
            if model_id == candidates[-1]:
                raise
    raise RuntimeError("No LLM model could be loaded.")


@torch.inference_mode()
def generate_chat_batch(
    tokenizer: Any,
    model: Any,
    conversations: list[list[dict[str, str]]],
    *,
    max_new_tokens: int = 768,
    temperature: float = 0.65,
    top_p: float = 0.9,
) -> tuple[list[str], list[int]]:
    """Run real batched GPU generation using chat template with left padding."""
    prompts = [
        tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        for conv in conversations
    ]
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=4096,
    ).to(model.device)
    input_len = inputs["input_ids"].shape[1]

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": True,
        "temperature": temperature,
        "top_p": top_p,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    outputs = model.generate(**inputs, **gen_kwargs)
    gen_tokens = outputs[:, input_len:]

    texts: list[str] = []
    token_counts: list[int] = []
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    for row in gen_tokens:
        ids = row.tolist()
        # Count real non-pad tokens up to first EOS (inclusive of content tokens)
        real_len = 0
        for tid in ids:
            if tid == pad_id:
                continue
            real_len += 1
            if tid == eos_id:
                break
        token_counts.append(max(1, real_len))
        texts.append(tokenizer.decode(ids, skip_special_tokens=True).strip())
    return texts, token_counts


def build_agent_conversation(
    *,
    tick: int,
    month_zh: str,
    month_en: str,
    kpis: dict[str, Any],
    prev_kpis: dict[str, Any] | None,
    cpi_proxy: float,
    avg_nec_price: float,
    shock: dict[str, Any] | None,
    agent_meta: dict[str, Any],
    persona: dict[str, Any],
    agent_frame: dict[str, Any],
    agent_attrs: dict[str, Any],
    memory_zh: list[str],
    retry_note: str = "",
) -> list[dict[str, str]]:
    name_zh = agent_meta["name_zh"]
    name_en = agent_meta["name_en"]
    role = agent_meta["role"]
    occ_zh = agent_meta["occupation_zh"]
    age = persona.get("age", agent_meta.get("age", 32))
    city_zh = persona.get("city_zh", "二线城市")
    city_tier_zh = persona.get("city_tier_zh", "")
    family_role_zh = persona.get("family_role_zh", "家庭成员")
    housing_zh = persona.get("housing_status_zh", "自住/租住")
    work_pressure_zh = persona.get("work_pressure_zh", "日常职场与收入波动")
    monthly_income = persona.get("monthly_income_cny", 8000)
    liquid_savings = persona.get("liquid_savings_cny", 50000)
    debt_cny = persona.get("debt_cny", 0)
    fixed_cost = persona.get("monthly_fixed_cost_cny", 3500)
    routine_zh = persona.get("daily_routine_zh", "")
    personality_zh = persona.get("personality_summary_zh", "")
    motto_zh = persona.get("decision_motto_zh", "")
    consumption_zh = persona.get("consumption_style_zh", "")
    investment_zh = persona.get("investment_habit_zh", "")

    rate = float(kpis.get("policy_rate_pct", 5.1))
    dep_rate = float(kpis.get("deposit_rate_pct", 2.35))
    stk = float(kpis.get("stock_price_index", 370.0))
    emp = float(kpis.get("employment_rate_pct", 90.0))
    gdp = float(kpis.get("gdp_proxy", 200000.0))
    infl = float(kpis.get("inflation_pct", 0.0))
    loan_vol = float(kpis.get("loan_volume", 0.0))
    dep_flow = float(kpis.get("deposit_flow", 0.0))

    if prev_kpis:
        prev_rate = float(prev_kpis.get("policy_rate_pct", rate))
        prev_stk = float(prev_kpis.get("stock_price_index", stk))
        prev_emp = float(prev_kpis.get("employment_rate_pct", emp))
        delta_line = (
            f"较上月变化：基准利率 {rate - prev_rate:+.2f}pp，股指 {stk - prev_stk:+.0f}点，"
            f"就业率 {emp - prev_emp:+.1f}pp。"
        )
    else:
        delta_line = "本月为2010年10月加息周期起点（首月）。"

    if shock:
        shock_desc = f"【重大政策冲击】{shock.get('title_zh', '')}：{shock.get('detail_zh', '')}"
    else:
        shock_desc = "本月央行利率维持不变，市场消化前期货币政策滞后效应。"

    act = str(agent_frame.get("action", "noop"))
    act_zh = ACTION_ZH.get(act, act)
    zone_id = str(agent_frame.get("zone", "residential_plaza"))
    zone_zh = ZONE_NAMES.get(zone_id, ("居民社区广场", ""))[0]
    sim_cash = int(agent_frame.get("cash", 0))
    employed = bool(agent_frame.get("employed", True))
    emp_state_zh = "在岗领薪" if employed else ("企业经营管理中" if role.startswith("firm") else "当前待业/非劳动状态")
    sim_debt = round(float(agent_attrs.get("debt_total", 0)) / 100.0, 0)
    sim_dep = round(float(agent_attrs.get("deposit_total", 0)) / 100.0, 0)
    sim_wage = round(float(agent_attrs.get("wage", 0)) / 100.0, 0)

    mem_block = (
        "\n".join(f"- {m}" for m in memory_zh[-2:])
        if memory_zh
        else "- 暂无历史反思（周期首月）。"
    )

    system_msg = (
        "你是社会科学宏观经济仿真系统 WonderEcon (SocietyIR v1.2) 中的真实微观认知智能体。\n"
        "你必须严格以指定中国居民/企业管理者的真实身份、财务账本、家庭负担与性格思考，"
        "结合当月央行利率、加息冲击、就业、股指、通胀与个人处境，输出严格合法的单个 JSON 对象。\n"
        "严禁输出任何 Markdown 解释文字或多余前后缀，只输出纯 JSON。所有中英文双语字段均需自然真实、紧扣当月具体数字。"
    )

    user_msg = f"""【人物档案（CFPS/CGSS 八维画像）】
- 姓名：{name_zh} ({name_en})，{age}岁，常住{city_zh}（{city_tier_zh}），系统角色：{ROLE_ZH.get(role, role)}
- 家庭与住房：{family_role_zh}；住房状况：{housing_zh}
- 职业与职场压力：{occ_zh}；压力源：{work_pressure_zh}
- 长期财务底色：参考月薪 ¥{monthly_income:,}，月固定开支 ¥{fixed_cost:,}，流动储蓄 ¥{liquid_savings:,}，个人/家庭负债 ¥{debt_cny:,}
- 消费与投资习惯：{consumption_zh}；{investment_zh}
- 一日作息：{routine_zh}
- 性格与格言：{personality_zh}；座右铭：“{motto_zh}”

【当前时间与宏观经济状态（Tick {tick} / {month_zh} · {month_en}）】
- 央行基准利率：{rate:.2f}%（银行存款利率：{dep_rate:.2f}%）
- 宏观指标：股指 {stk:.0f} 点，全镇就业率 {emp:.1f}%，名义GDP代理值 {gdp:,.0f}，月度通胀率 {infl:+.2f}%，CPI指数 {cpi_proxy:.0f}，日用品均价 ¥{avg_nec_price:.1f}
- 金融流量：本期全镇新增信贷 {loan_vol:,.0f}，居民新增存款流 {dep_flow:,.0f}
- {delta_line}
- {shock_desc}

【你本月的个人仿真账本与行动】
- 就业/经营状态：{emp_state_zh}（本月仿真工资记录 ¥{sim_wage:,.0f}）
- 账面现金：¥{sim_cash:,}；银行存款余额：¥{sim_dep:,.0f}；账面贷款余额：¥{sim_debt:,.0f}
- 本月所在场所：{zone_zh}；系统核定的核心经济行动：{act_zh} ({act})

【过去两个月的个人记忆反思】
{mem_block}

请严格按以下 JSON 结构输出你本月真实的内心推理与言行（不要省略任何字段）：
{{
  "emotion_zh": "4字中文情绪标签，如 审慎焦虑 / 谨慎观望 / 稳健安心 / 扩张乐观 / 承压紧绷",
  "emotion_en": "2-3 word English emotion label",
  "emotion_intensity": 0到100整数,
  "stress_level": 0到100整数,
  "observation_zh": "1-2句中文：你本月在菜场/公司/新闻/邻里观察到的具体物价、利率、就业或股市信号（引用当月真实数字）",
  "observation_en": "1-2 concise English sentences matching observation_zh",
  "belief_update_zh": "1-2句中文：你对接下来通胀、利率走势、个人收入或股市估值的明确信念更新",
  "belief_update_en": "1-2 concise English sentences matching belief_update_zh",
  "cot_reasoning_zh": "3-4句具体扎实的中文内心独白链（80-150字）：结合你的家庭开支、房贷/租房/存款、职业安全感与当前{rate:.2f}%利率，一步步权衡为什么选择本月行动",
  "cot_reasoning_en": "3 concise English sentences matching cot_reasoning_zh",
  "speech_zh": "1-2句自然口语化的中文台词（你对家人、同事或邻里脱口而出的话）",
  "speech_en": "1-2 natural spoken English sentences matching speech_zh",
  "action_plan_zh": "1句具体的本月财务或生活执行计划",
  "action_plan_en": "1 concise English sentence matching action_plan_zh",
  "reflection_zh": "1句简短的本月教训/备忘（将存入你的长期记忆供下月参考）",
  "reflection_en": "1 short English reflection sentence",
  "probs": [
    {{"label_zh": "首选策略中文名", "label_en": "Primary option", "p": 0.55}},
    {{"label_zh": "备选策略中文名", "label_en": "Second option", "p": 0.30}},
    {{"label_zh": "保守/备选策略中文名", "label_en": "Third option", "p": 0.15}}
  ]
}}
注意：probs 必须恰好3项且 p 之和严格为 1.00。{retry_note}"""

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def select_dialogue_pairs(
    tick: int,
    spotlight_ids: list[str],
    meta_by_id: dict[str, dict[str, Any]],
    frames_by_id: dict[str, dict[str, Any]],
) -> list[tuple[str, str, str]]:
    """Select 2 grounded, diverse citizen pairs co-located at real economic places for tick t."""
    by_zone: dict[str, list[str]] = {}
    for aid in spotlight_ids:
        z = str(frames_by_id[aid].get("zone", "residential_plaza"))
        by_zone.setdefault(z, []).append(aid)

    # Preferred places rotate across ticks so all economic venues get authentic peer dialogue
    preferred_places = [
        "goods_market",
        "labor_factory",
        "stock_exchange",
        "commercial_bank",
        "residential_plaza",
    ]
    rotated_places = preferred_places[tick % len(preferred_places) :] + preferred_places[: tick % len(preferred_places)]

    pairs: list[tuple[str, str, str]] = []
    used_agents: set[str] = set()

    # Pass 1: genuinely co-located citizens in the same zone at tick t
    for place in rotated_places:
        if len(pairs) >= 2:
            break
        cands = [a for a in by_zone.get(place, []) if a not in used_agents]
        if len(cands) >= 2:
            # Prefer pairing different roles (e.g., firm manager + worker, or lf + nlf) for rich tension
            a = cands[tick % len(cands)]
            diff_role = [b for b in cands if b != a and meta_by_id[b]["role"] != meta_by_id[a]["role"]]
            b = diff_role[0] if diff_role else next(x for x in cands if x != a)
            pairs.append((a, b, place))
            used_agents.add(a)
            used_agents.add(b)

    # Pass 2: if fewer than 2 zones had >=2 spotlight citizens, pair a manager+worker at labor_factory
    # or two households at goods_market / residential_plaza
    fallback_places = ["labor_factory", "goods_market", "stock_exchange", "residential_plaza"]
    for idx_f, place in enumerate(fallback_places):
        if len(pairs) >= 2:
            break
        rem = [a for a in spotlight_ids if a not in used_agents]
        if len(rem) < 2:
            break
        if place == "labor_factory":
            mgrs = [a for a in rem if meta_by_id[a]["role"] in ("firm_nec", "firm_lux")]
            wrks = [a for a in rem if meta_by_id[a]["role"] == "hh_lf"]
            if mgrs and wrks:
                a = mgrs[tick % len(mgrs)]
                b = wrks[(tick + idx_f) % len(wrks)]
                pairs.append((a, b, place))
                used_agents.add(a)
                used_agents.add(b)
                continue
        a = rem[(tick + idx_f) % len(rem)]
        b = rem[(tick + idx_f + 3) % len(rem)]
        if a == b:
            b = next(x for x in rem if x != a)
        pairs.append((a, b, place))
        used_agents.add(a)
        used_agents.add(b)

    return pairs[:2]


def build_dialogue_conversation(
    *,
    tick: int,
    month_zh: str,
    month_en: str,
    kpis: dict[str, Any],
    shock: dict[str, Any] | None,
    place_id: str,
    sp_a_meta: dict[str, Any],
    sp_b_meta: dict[str, Any],
    sp_a_persona: dict[str, Any],
    sp_b_persona: dict[str, Any],
    sp_a_cog: dict[str, Any],
    sp_b_cog: dict[str, Any],
    retry_note: str = "",
) -> list[dict[str, str]]:
    place_zh, place_en = ZONE_NAMES.get(place_id, ("居民社区广场", "Residential Plaza"))
    rate = float(kpis.get("policy_rate_pct", 5.1))
    dep_rate = float(kpis.get("deposit_rate_pct", 2.35))
    stk = float(kpis.get("stock_price_index", 370.0))
    emp = float(kpis.get("employment_rate_pct", 90.0))
    infl = float(kpis.get("inflation_pct", 0.0))
    shock_str = (
        f"本月刚发生重大事件：{shock.get('title_zh', '')}（{shock.get('detail_zh', '')}）"
        if shock
        else f"本月利率维持 {rate:.2f}%，市场正感受物价({infl:+.2f}%)与就业({emp:.1f}%)变化。"
    )

    system_msg = (
        "你是宏观经济微观社会仿真系统 WonderEcon 的真实对话生成器。\n"
        "请根据两位真实中国居民/企业管理者的身份画像、本月刚产生的内心思考与宏观事件，"
        "生成一段 3 轮（A -> B -> A）自然、接地气、有真实观点碰撞的中文+英文双语对话，输出严格单个 JSON 对象，不要任何多余文字。"
    )

    user_msg = f"""【对话时间与场所】
Tick {tick}（{month_zh} / {month_en}），地点：{place_zh} ({place_en})
宏观环境：央行基准利率 {rate:.2f}%，存款利率 {dep_rate:.2f}%，股指 {stk:.0f} 点，就业率 {emp:.1f}%，月通胀 {infl:+.2f}%。
{shock_str}

【人物 A】{sp_a_meta['name_zh']} ({sp_a_meta['name_en']})
- 身份：{sp_a_persona.get('age', 32)}岁，{sp_a_persona.get('city_zh', '')}，{sp_a_meta['occupation_zh']}，{sp_a_persona.get('family_role_zh', '')}，{sp_a_persona.get('housing_status_zh', '')}
- 本月情绪与心境：{sp_a_cog['emotion_zh']}（压力 {sp_a_cog['stress_level']}/100）；内心刚在想：{sp_a_cog['cot_reasoning_zh']}

【人物 B】{sp_b_meta['name_zh']} ({sp_b_meta['name_en']})
- 身份：{sp_b_persona.get('age', 35)}岁，{sp_b_persona.get('city_zh', '')}，{sp_b_meta['occupation_zh']}，{sp_b_persona.get('family_role_zh', '')}，{sp_b_persona.get('housing_status_zh', '')}
- 本月情绪与心境：{sp_b_cog['emotion_zh']}（压力 {sp_b_cog['stress_level']}/100）；内心刚在想：{sp_b_cog['cot_reasoning_zh']}

请输出严格 JSON（3 轮对话顺序必须是 A、B、A）：
{{
  "topic_zh": "8-18字对话主题",
  "topic_en": "Concise English dialogue topic",
  "turns": [
    {{"speaker_id": "{sp_a_meta['id']}", "text_zh": "人物A先开口（1-2句自然中文口语，带具体感受或数字）", "text_en": "Natural English translation"}},
    {{"speaker_id": "{sp_b_meta['id']}", "text_zh": "人物B回应（1-2句，结合自身职业/家庭处境表达共鸣或不同看法）", "text_en": "Natural English translation"}},
    {{"speaker_id": "{sp_a_meta['id']}", "text_zh": "人物A收尾（1-2句，说出自己接下来打算怎么做）", "text_en": "Natural English translation"}}
  ]
}}
{retry_note}"""

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real GPU-LLM WonderEcon 13-tick simulation.")
    parser.add_argument(
        "--output",
        type=str,
        default="/content/wonderecon_real_llm_a100_run.json",
        help="Output JSON artifact path",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Preferred HuggingFace model ID",
    )
    parser.add_argument(
        "--fallback-model",
        type=str,
        default="Qwen/Qwen2.5-3B-Instruct",
        help="Fallback HuggingFace model ID if primary fails",
    )
    parser.add_argument("--batch-size", type=int, default=24, help="Batch size for citizen inference")
    parser.add_argument("--max-new-tokens", type=int, default=768, help="Max new tokens per cognitive JSON")
    args = parser.parse_args()

    overall_t0 = time.perf_counter()

    # 1. Run exact SocietyIR v1.2 WonderEcon ReferenceEngine (156 agents, 13 ticks)
    log("Running SocietyIR v1.2 ReferenceEngine on wonderecon_macroeconomy.societyir.json (156 agents, 13 ticks)...")
    spec = load_benchmark_spec("wonderecon_macroeconomy.societyir.json")
    compiled = compile_world(spec)
    sim_res = ReferenceEngine(compiled).run(13)
    assert sim_res.ticks_run == 13, f"Expected 13 ticks, got {sim_res.ticks_run}"
    assert not sim_res.invariant_violations, f"Invariant violations: {sim_res.invariant_violations}"

    trace = export_process_trace(spec, sim_res, max_visual_agents=24, preset_id="wonderecon_macro")
    spotlight_ids: list[str] = list(trace["spotlight_ids"])
    assert len(spotlight_ids) == 24, f"Expected 24 spotlight citizens, got {len(spotlight_ids)}"

    meta_by_id: dict[str, dict[str, Any]] = {a["id"]: a for a in trace["agents"]}
    persona_pool = load_persona_pool()
    persona_by_id: dict[str, dict[str, Any]] = {str(p["persona_id"]): p for p in persona_pool}

    log(f"Ground-truth simulation ready: 156 total agents, {len(spotlight_ids)} spotlight citizens, 13 ticks.")

    # 2. Load real LLM on GPU
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    tokenizer, model, actual_model_id, actual_dtype = load_llm(args.model, args.fallback_model)
    log(f"GPU verified: {gpu_name} ({vram_gb} GB VRAM) | Model: {actual_model_id} ({actual_dtype})")

    # 3. Iterate ticks 0..12 with persistent real LLM memory stream
    memory_by_agent: dict[str, list[str]] = {aid: [] for aid in spotlight_ids}
    ticks_payload: dict[str, Any] = {}

    total_llm_calls = 0
    total_generated_tokens = 0
    llm_infer_seconds = 0.0
    total_retries = 0

    for t in range(13):
        tick_t0 = time.perf_counter()
        tk = trace["ticks"][t]
        kpis = dict(tk["kpis"])
        prev_kpis = dict(trace["ticks"][t - 1]["kpis"]) if t > 0 else None
        shock = tk.get("shock")
        snap = sim_res.checkpoints.get(t, sim_res.final_snapshot)
        cpi_proxy = float(snap.public_state.get("cpi_proxy", 205))
        avg_nec_price = float(snap.public_state.get("avg_price:goods_necessity", 1200)) / 100.0
        month_zh, month_en = MONTH_LABELS[t]

        frames_by_id: dict[str, dict[str, Any]] = {
            a["id"]: a for a in tk["agent_states"] if a["id"] in set(spotlight_ids)
        }

        # 3a. Batched cognitive generation for all 24 spotlight citizens
        pending_ids = list(spotlight_ids)
        agent_outputs: dict[str, dict[str, Any]] = {}
        attempt = 0

        while pending_ids and attempt < 4:
            attempt += 1
            retry_note = (
                ""
                if attempt == 1
                else "\n重要：上次输出未通过严格 JSON 校验，请务必只输出完整闭合的纯 JSON 对象，确保 cot_reasoning_zh 不少于 70 个汉字，所有字段完整非空且 probs 恰好 3 项。"
            )
            temp = 0.65 if attempt == 1 else max(0.35, 0.65 - 0.12 * (attempt - 1))

            convs: list[list[dict[str, str]]] = []
            for aid in pending_ids:
                am = meta_by_id[aid]
                persona = persona_by_id.get(str(am.get("persona_id", "")), {})
                convs.append(
                    build_agent_conversation(
                        tick=t,
                        month_zh=month_zh,
                        month_en=month_en,
                        kpis=kpis,
                        prev_kpis=prev_kpis,
                        cpi_proxy=cpi_proxy,
                        avg_nec_price=avg_nec_price,
                        shock=shock,
                        agent_meta=am,
                        persona=persona,
                        agent_frame=frames_by_id[aid],
                        agent_attrs=snap.agent_attrs.get(aid, {}),
                        memory_zh=memory_by_agent[aid],
                        retry_note=retry_note,
                    )
                )

            next_pending: list[str] = []
            for start in range(0, len(pending_ids), args.batch_size):
                sub_ids = pending_ids[start : start + args.batch_size]
                sub_convs = convs[start : start + args.batch_size]
                t_inf0 = time.perf_counter()
                texts, tok_counts = generate_chat_batch(
                    tokenizer,
                    model,
                    sub_convs,
                    max_new_tokens=args.max_new_tokens,
                    temperature=temp,
                    top_p=0.9,
                )
                llm_infer_seconds += time.perf_counter() - t_inf0
                total_llm_calls += len(sub_ids)
                total_generated_tokens += sum(tok_counts)

                for aid, raw_txt, ntok in zip(sub_ids, texts, tok_counts):
                    parsed = validate_and_normalize_agent_record(extract_json_object(raw_txt))
                    if parsed is None:
                        next_pending.append(aid)
                        total_retries += 1
                    else:
                        am = meta_by_id[aid]
                        af = frames_by_id[aid]
                        parsed["agent_id"] = aid
                        parsed["persona_id"] = am["persona_id"]
                        parsed["role"] = am["role"]
                        parsed["name_zh"] = am["name_zh"]
                        parsed["name_en"] = am["name_en"]
                        parsed["occupation_zh"] = am["occupation_zh"]
                        parsed["occupation_en"] = am["occupation_en"]
                        parsed["zone"] = af["zone"]
                        parsed["action"] = af["action"]
                        parsed["cash"] = af["cash"]
                        parsed["employed"] = af["employed"]
                        parsed["memory_used_zh"] = list(memory_by_agent[aid][-2:])
                        parsed["generated_tokens"] = int(ntok)
                        agent_outputs[aid] = parsed

            pending_ids = next_pending
            if pending_ids:
                log(f"  Tick {t:02d} attempt {attempt}: retrying {len(pending_ids)} citizen(s): {pending_ids}")

        if pending_ids:
            raise RuntimeError(f"Tick {t}: failed to obtain valid LLM JSON for citizens {pending_ids} after 4 attempts!")

        # Update persistent memory stream with each citizen's real LLM reflection
        for aid in spotlight_ids:
            refl = agent_outputs[aid]["reflection_zh"]
            memory_by_agent[aid] = (memory_by_agent[aid] + [f"[{month_zh}] {refl}"])[-2:]

        # 3b. Generate 2 real multi-turn (3-turn) peer dialogues for this tick
        pair_specs = select_dialogue_pairs(t, spotlight_ids, meta_by_id, frames_by_id)
        dialogues_out: list[dict[str, Any] | None] = [None, None]
        dlg_pending = list(range(len(pair_specs)))
        dlg_attempt = 0

        while dlg_pending and dlg_attempt < 4:
            dlg_attempt += 1
            retry_note = (
                ""
                if dlg_attempt == 1
                else "\n重要：上次输出未通过 JSON 校验，请只输出纯 JSON，确保 turns 恰好 3 轮（A、B、A）且中英文均完整非空。"
            )
            temp = 0.70 if dlg_attempt == 1 else max(0.35, 0.70 - 0.12 * (dlg_attempt - 1))

            dlg_convs: list[list[dict[str, str]]] = []
            for idx_d in dlg_pending:
                aid_a, aid_b, place_id = pair_specs[idx_d]
                ma, mb = meta_by_id[aid_a], meta_by_id[aid_b]
                pa = persona_by_id.get(str(ma.get("persona_id", "")), {})
                pb = persona_by_id.get(str(mb.get("persona_id", "")), {})
                dlg_convs.append(
                    build_dialogue_conversation(
                        tick=t,
                        month_zh=month_zh,
                        month_en=month_en,
                        kpis=kpis,
                        shock=shock,
                        place_id=place_id,
                        sp_a_meta=ma,
                        sp_b_meta=mb,
                        sp_a_persona=pa,
                        sp_b_persona=pb,
                        sp_a_cog=agent_outputs[aid_a],
                        sp_b_cog=agent_outputs[aid_b],
                        retry_note=retry_note,
                    )
                )

            t_inf0 = time.perf_counter()
            texts, tok_counts = generate_chat_batch(
                tokenizer,
                model,
                dlg_convs,
                max_new_tokens=640,
                temperature=temp,
                top_p=0.9,
            )
            llm_infer_seconds += time.perf_counter() - t_inf0
            total_llm_calls += len(dlg_pending)
            total_generated_tokens += sum(tok_counts)

            next_dlg_pending: list[int] = []
            for idx_d, raw_txt, ntok in zip(dlg_pending, texts, tok_counts):
                aid_a, aid_b, place_id = pair_specs[idx_d]
                parsed_d = validate_and_normalize_dialogue(
                    extract_json_object(raw_txt),
                    meta_by_id[aid_a],
                    meta_by_id[aid_b],
                    place_id,
                )
                if parsed_d is None:
                    next_dlg_pending.append(idx_d)
                    total_retries += 1
                else:
                    parsed_d["dialogue_id"] = f"dlg_t{t:02d}_{idx_d}"
                    parsed_d["generated_tokens"] = int(ntok)
                    dialogues_out[idx_d] = parsed_d

            dlg_pending = next_dlg_pending
            if dlg_pending:
                log(f"  Tick {t:02d} dialogue attempt {dlg_attempt}: retrying {dlg_pending}")

        if dlg_pending or any(d is None for d in dialogues_out):
            raise RuntimeError(f"Tick {t}: failed to obtain valid LLM dialogue JSON after 4 attempts!")

        # Preserve spotlight order in agents dict
        ordered_agents = {aid: agent_outputs[aid] for aid in spotlight_ids}
        ticks_payload[str(t)] = {
            "tick": t,
            "month_zh": month_zh,
            "month_en": month_en,
            "kpis": {**kpis, "cpi_proxy": cpi_proxy, "avg_price_necessity": avg_nec_price},
            "shock": shock,
            "agents": ordered_agents,
            "dialogues": [d for d in dialogues_out if d is not None],
        }

        avg_cot_len = sum(len(v["cot_reasoning_zh"]) for v in ordered_agents.values()) / len(ordered_agents)
        log(
            f"Tick {t:02d} ({month_zh}) done in {time.perf_counter() - tick_t0:.1f}s | "
            f"rate={kpis['policy_rate_pct']:.2f}% | avg_cot_zh={avg_cot_len:.1f} chars | "
            f"cum_tokens={total_generated_tokens:,} | tok/s={total_generated_tokens / max(0.01, llm_infer_seconds):.1f}"
        )

    wall_seconds = round(time.perf_counter() - overall_t0, 2)
    tokens_per_sec = round(total_generated_tokens / max(0.01, llm_infer_seconds), 2)

    artifact = {
        "provenance": {
            "mode": "real_gpu_llm",
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "model_id": actual_model_id,
            "dtype": actual_dtype,
            "total_llm_calls": total_llm_calls,
            "total_retries": total_retries,
            "total_generated_tokens": total_generated_tokens,
            "wall_seconds": wall_seconds,
            "llm_infer_seconds": round(llm_infer_seconds, 2),
            "tokens_per_sec": tokens_per_sec,
            "n_agents_total": 156,
            "n_llm_spotlight": len(spotlight_ids),
            "n_ticks": 13,
            "n_dialogues": sum(len(v["dialogues"]) for v in ticks_payload.values()),
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "benchmark": "wonderecon_macroeconomy.societyir.json",
            "persona_database": "societyir/personas/persona_pool.json",
            "spotlight_ids": spotlight_ids,
        },
        "ticks": ticks_payload,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(artifact, fh, ensure_ascii=False, indent=2)

    log(
        f"SUCCESS! Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB) | "
        f"GPU={gpu_name} | model={actual_model_id} | calls={total_llm_calls} | "
        f"tokens={total_generated_tokens:,} | wall={wall_seconds:.1f}s | tok/s={tokens_per_sec:.1f}"
    )


if __name__ == "__main__":
    main()
