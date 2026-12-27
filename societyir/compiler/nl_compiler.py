"""Natural-Language-to-SocietyIR Compiler & Static/Dynamic Verification Gate.

Bridges unconstrained natural-language experiment prompts (Chinese or English)
into statically verified, dynamically smoke-tested ``SocietyIR v1.0`` worlds
grounded in the 8 canonical Resolution Kernels (K1..K8) and hygienic L1 AGIL
institutional macros.

Architecture:
1. ``extract_nl_parameters(prompt)``: Deterministic bilingual (ZH/EN) domain
   archetype classifier + structured institutional parameter extractor
   (population size N, reimbursement/copay rates, price limits, shock/reform
   timing, multiplex edge probability, geo-tags, governance quorum/thresholds,
   matching/contagion parameters).
2. ``build_grounded_spec(archetype, params, prompt)``: Deterministic offline
   lowering into a complete, schema-valid ``SocietyIR v1.0`` JSON targeting
   real K1..K8 kernels / L1 macros with exact integer fixed-point ledgers
   (zero float drift) and fail-fast conservation invariants.
3. ``verify_and_dry_run(spec, dry_run_ticks=3)``: Full 8-stage static
   ``compile_world(spec)`` gate (JSON Schema Draft 2020-12 + Reference
   Resolution + Hygienic Macros + Dimensional Unit Typecheck + Effect &
   Write-Skew Conflict Check + Tarjan Causal Cycle Audit + Obligation
   Attachment + JCS SHA-256 Digest) followed by a real multi-tick
   ``ReferenceEngine`` smoke simulation verifying 0 invariant violations and
   returning ``(CompiledWorld, merkle_root)``.
4. ``compile_from_nl(prompt, llm_callable=None, max_repair_rounds=3, dry_run_ticks=3)``:
   Supports both zero-API deterministic offline compilation AND a pluggable
   LLM Compile-Verify-Repair feedback loop that feeds exact structured
   diagnostics ``(error_code, error_path, error_message)`` back to the LLM
   until a candidate passes both static verification and dynamic dry-run.

Theoretical Grounding:
- Parsons (1951), *The Social System* (AGIL A/G/I/L institutional domains)
- Merton (1957), *The Role-Set* & Bourdieu (1986), *The Forms of Capital*
- Hurwicz (1973) / Maskin (1999) Mechanism Design (Agency-Institution Separation)
- Ostrom (1990), *Governing the Commons*; Gale & Shapley (1962) Deferred Acceptance
- Granovetter (1978) & Centola (2010/2018) Complex Contagion; Kivelä et al. (2014)
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from societyir.compiler.desugar import CompileError
from societyir.compiler.validator import CompiledWorld, compile_world
from societyir.semantics.engine import InvariantViolationError, ReferenceEngine

SUPPORTED_ARCHETYPES: tuple[str, ...] = (
    "stock_exchange",
    "medical_insurance",
    "xiaohongshu_media",
    "collective_governance",
    "labor_matching",
    "opinion_contagion",
)

DEFAULT_DRY_RUN_POPULATION_CAP: int = 200
DEFAULT_MIN_POPULATION: int = 24


# ---------------------------------------------------------------------------
# Public Result & Audit Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompilationAttempt:
    """Single compile-verify-dry-run audit record for one candidate IR spec."""

    attempt_idx: int
    raw_spec: dict[str, Any]
    compiled_ok: bool
    error_code: str | None
    error_path: str | None
    error_message: str | None
    dry_run_ok: bool
    invariant_violations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_idx": self.attempt_idx,
            "compiled_ok": self.compiled_ok,
            "error_code": self.error_code,
            "error_path": self.error_path,
            "error_message": self.error_message,
            "dry_run_ok": self.dry_run_ok,
            "invariant_violations": list(self.invariant_violations),
        }


@dataclass(frozen=True)
class NLCompileResult:
    """Complete output of compiling a natural-language prompt into SocietyIR."""

    prompt: str
    domain_archetype: str
    compiled_world: CompiledWorld | None
    attempts: tuple[CompilationAttempt, ...]
    verified_dry_run: bool
    dry_run_merkle_root: str | None
    extracted_params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "domain_archetype": self.domain_archetype,
            "world_id": self.compiled_world.world_id if self.compiled_world is not None else None,
            "ir_digest": self.compiled_world.ir_digest if self.compiled_world is not None else None,
            "attempt_count": len(self.attempts),
            "attempts": [a.to_dict() for a in self.attempts],
            "verified_dry_run": self.verified_dry_run,
            "dry_run_merkle_root": self.dry_run_merkle_root,
            "extracted_params": copy.deepcopy(self.extracted_params),
        }


# ---------------------------------------------------------------------------
# Bilingual Chinese / English Number & Parameter Extraction
# ---------------------------------------------------------------------------

_CN_DIGITS: dict[str, int] = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "兩": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

_CN_SMALL_UNITS: dict[str, int] = {
    "十": 10,
    "百": 100,
    "千": 1000,
}

_ARCHETYPE_KEYWORDS: dict[str, tuple[tuple[str, int], ...]] = {
    "stock_exchange": (
        ("股票市场", 5),
        ("股票", 4),
        ("股市", 4),
        ("投资者", 4),
        ("集合竞价", 4),
        ("涨跌幅", 4),
        ("涨跌停", 4),
        ("散户", 3),
        ("twinmarket", 5),
        ("stock exchange", 5),
        ("stock market", 5),
        ("call auction", 4),
        ("limit order", 4),
        ("price limit", 4),
        ("investor", 3),
        ("equity", 3),
        ("shares", 2),
        ("trading", 2),
        ("stock", 3),
        ("利好", 2),
        ("利空", 2),
        ("财报", 2),
    ),
    "medical_insurance": (
        ("医保社会", 6),
        ("医疗保险", 5),
        ("医保", 5),
        ("报销比例", 5),
        ("报销率", 5),
        ("报销", 4),
        ("医院", 3),
        ("门诊", 3),
        ("挂号", 3),
        ("自付", 3),
        ("参保", 3),
        ("medical insurance", 6),
        ("reimbursement", 5),
        ("copay", 4),
        ("co-pay", 4),
        ("hospital", 4),
        ("healthcare", 4),
        ("clinic", 3),
        ("patient", 3),
        ("nhsa", 4),
    ),
    "xiaohongshu_media": (
        ("小红书", 6),
        ("流量池", 5),
        ("推荐算法", 5),
        ("种草", 4),
        ("信息流", 4),
        ("博主", 3),
        ("帖子", 3),
        ("标签", 2),
        ("曝光", 3),
        ("xiaohongshu", 6),
        ("rednote", 5),
        ("viral pool", 5),
        ("feed ranking", 5),
        ("recommendation", 4),
        ("geo-tag", 4),
        ("geotag", 4),
        ("hashtag", 3),
        ("creator", 3),
        ("kol", 3),
        ("feed", 2),
        ("viral", 2),
    ),
    "collective_governance": (
        ("公地治理", 6),
        ("公共资源", 5),
        ("公共池塘", 5),
        ("奥斯特罗姆", 5),
        ("公地", 5),
        ("算力池", 4),
        ("法定人数", 4),
        ("弃权", 4),
        ("制裁", 3),
        ("投票", 3),
        ("集体选择", 5),
        ("治理", 3),
        ("ostrom", 6),
        ("common-pool", 6),
        ("commons", 5),
        ("cpr", 5),
        ("referendum", 5),
        ("quorum", 4),
        ("abstention", 4),
        ("sanction", 3),
        ("governance", 4),
        ("collective choice", 5),
        ("voting", 3),
    ),
    "labor_matching": (
        ("双边匹配", 6),
        ("劳动力市场", 6),
        ("住房匹配", 5),
        ("求职者", 5),
        ("求职", 4),
        ("招聘", 4),
        ("雇主", 4),
        ("延迟接受", 5),
        ("盖尔-沙普利", 6),
        ("匹配市场", 5),
        ("薪资", 3),
        ("最低工资", 3),
        ("gale-shapley", 6),
        ("gale shapley", 6),
        ("deferred acceptance", 6),
        ("bilateral matching", 6),
        ("labor market", 5),
        ("labour market", 5),
        ("job seeker", 5),
        ("employer", 4),
        ("housing matching", 5),
        ("matching", 3),
        ("hiring", 3),
        ("wage", 2),
    ),
    "opinion_contagion": (
        ("复杂传染", 6),
        ("谣言", 5),
        ("辟谣", 5),
        ("舆情", 4),
        ("舆论", 4),
        ("观点扩散", 5),
        ("传染", 4),
        ("小世界", 3),
        ("社会强化", 4),
        ("complex contagion", 6),
        ("rumor", 5),
        ("rumour", 5),
        ("debunk", 5),
        ("misinformation", 5),
        ("contagion", 4),
        ("opinion", 4),
        ("diffusion", 3),
        ("watts-strogatz", 4),
        ("granovetter", 4),
        ("centola", 4),
    ),
}

_NUMBER_TOKEN_PATTERN = r"(?:\d[\d,]*(?:\.\d+)?\s*[kKwW万千百]?|[零〇一二两兩三四五六七八九十百千万]+)"


def _parse_chinese_int(text: str) -> int | None:
    """Parse Chinese numerals such as '一万', '五千', '两百', '十五', '五' into int."""
    s = text.strip()
    if not s:
        return None
    if "万" in s:
        parts = s.split("万", 1)
        left = _parse_chinese_int(parts[0]) if parts[0] else 1
        right = _parse_chinese_int(parts[1]) if parts[1] else 0
        if left is None or right is None:
            return None
        return left * 10_000 + right

    total = 0
    current = 0
    matched_any = False
    for ch in s:
        if ch in _CN_DIGITS:
            current = _CN_DIGITS[ch]
            matched_any = True
        elif ch in _CN_SMALL_UNITS:
            unit = _CN_SMALL_UNITS[ch]
            if current == 0:
                current = 1
            total += current * unit
            current = 0
            matched_any = True
        else:
            return None
    if not matched_any:
        return None
    return total + current


def _parse_number_token(token: str) -> int | None:
    """Parse an Arabic, suffixed (10k / 1.5万), or Chinese numeral into an integer."""
    cleaned = token.strip().replace(",", "").replace(" ", "")
    if not cleaned:
        return None

    m = re.fullmatch(r"(\d+(?:\.\d+)?)([kKwW万千百]?)", cleaned)
    if m:
        val = float(m.group(1))
        suffix = m.group(2)
        mult = 1
        if suffix in ("k", "K", "千"):
            mult = 1_000
        elif suffix in ("w", "W", "万"):
            mult = 10_000
        elif suffix == "百":
            mult = 100
        return int(round(val * mult))

    return _parse_chinese_int(cleaned)


def _pct_to_bp(pct_str: str) -> int:
    """Convert a percentage string (e.g. '70', '12.5') into exact integer basis points."""
    return int(round(float(pct_str) * 100))


def _clamp_int(val: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, val))


def _deterministic_seed(prompt: str, archetype: str) -> int:
    digest = hashlib.sha256(f"societyir:nl:{archetype}:{prompt}".encode("utf-8")).digest()
    return 100_000 + (int.from_bytes(digest[:4], "big") % 899_999)


def classify_domain_archetype(prompt: str) -> str:
    """Deterministically classify a ZH/EN prompt into one of the 6 SocietyIR archetypes."""
    text_lower = prompt.lower()
    scores: dict[str, int] = {arch: 0 for arch in SUPPORTED_ARCHETYPES}
    for arch, kw_weights in _ARCHETYPE_KEYWORDS.items():
        score = 0
        for kw, weight in kw_weights:
            if kw in text_lower:
                score += weight
        scores[arch] = score

    # Strong structural cues for hashtags when no stronger domain wins
    if re.search(r"#[A-Za-z0-9_\u4e00-\u9fff]+", prompt):
        scores["xiaohongshu_media"] += 3

    best_arch = max(
        SUPPORTED_ARCHETYPES,
        key=lambda a: (scores[a], -SUPPORTED_ARCHETYPES.index(a)),
    )
    if scores[best_arch] <= 0:
        return "stock_exchange"
    return best_arch


def extract_nl_parameters(
    prompt: str,
    *,
    max_population_size: int = DEFAULT_DRY_RUN_POPULATION_CAP,
) -> tuple[str, dict[str, Any]]:
    """Extract domain archetype and institutional parameters from a ZH/EN prompt.

    Works 100% offline with zero LLM or network calls.
    """
    archetype = classify_domain_archetype(prompt)
    params: dict[str, Any] = {
        "domain_archetype": archetype,
        "root_seed": _deterministic_seed(prompt, archetype),
    }

    # 1. Population size N
    pop_patterns = (
        rf"({_NUMBER_TOKEN_PATTERN})\s*(?:名|个|位|家)?\s*"
        r"(?:投资者|主体|居民|用户|参与者|代理|成员|公民|求职者|人|散户|"
        r"agents?|investors?|residents?|users?|citizens?|traders?|members?|seekers?|participants?)",
        rf"(?:包含|拥有|规模为?|共|总计|population(?:\s+of)?|with)\s*({_NUMBER_TOKEN_PATTERN})\s*(?:名|个|位)?",
        r"\b[nN]\s*=\s*(\d[\d,]*)",
    )
    requested_n: int | None = None
    for pat in pop_patterns:
        m = re.search(pat, prompt, flags=re.IGNORECASE)
        if m:
            parsed = _parse_number_token(m.group(1))
            if parsed is not None and parsed > 0:
                requested_n = parsed
                break

    default_n_by_arch: dict[str, int] = {
        "stock_exchange": 120,
        "medical_insurance": 120,
        "xiaohongshu_media": 60,
        "collective_governance": 48,
        "labor_matching": 100,
        "opinion_contagion": 60,
    }
    if requested_n is None:
        requested_n = default_n_by_arch[archetype]

    effective_n = _clamp_int(requested_n, DEFAULT_MIN_POPULATION, max(DEFAULT_MIN_POPULATION, max_population_size))
    params["population_size"] = requested_n
    params["effective_population_size"] = effective_n
    params["population_capped_for_dry_run"] = requested_n > effective_n

    # 2. Event / shock / reform / debunk day
    event_day: int | None = None
    event_day_patterns = (
        rf"第\s*({_NUMBER_TOKEN_PATTERN})\s*(?:天|日|步|轮|个交易日|tick)",
        r"(?:on|at)\s+(?:day|tick)\s*(\d+)",
        r"\b(?:day|tick)\s*(\d+)\b",
    )
    for pat in event_day_patterns:
        m = re.search(pat, prompt, flags=re.IGNORECASE)
        if m:
            parsed = _parse_number_token(m.group(1))
            if parsed is not None and parsed >= 0:
                event_day = parsed
                break
    if event_day is not None:
        params["event_day"] = event_day

    # 3. Simulation horizon (total_ticks)
    horizon_patterns = (
        rf"(?:模拟|运行|仿真|simulate|run(?:\s+for)?)\s*({_NUMBER_TOKEN_PATTERN})\s*(?:天|日|个交易日|步|轮|ticks?|days?|cycles?|rounds?)",
        rf"({_NUMBER_TOKEN_PATTERN})\s*(?:个交易日|ticks?|trading\s+days?)",
    )
    total_ticks: int | None = None
    for pat in horizon_patterns:
        m = re.search(pat, prompt, flags=re.IGNORECASE)
        if m:
            parsed = _parse_number_token(m.group(1))
            if parsed is not None and parsed >= 1:
                total_ticks = parsed
                break
    if total_ticks is None:
        total_ticks = max(10, (event_day + 5) if event_day is not None else 10)
    elif event_day is not None and total_ticks <= event_day:
        total_ticks = event_day + 5
    params["total_ticks"] = total_ticks

    # 4. Reimbursement / copay rate transition (medical insurance)
    reimb_range_patterns = (
        r"报销(?:比例|率)?(?:从|由)?\s*(\d+(?:\.\d+)?)%\s*(?:提高|上调|提升|调整|升|降|变更)?(?:到|至|->|→)\s*(\d+(?:\.\d+)?)%",
        r"reimbursement(?:\s+rate)?\s+(?:from\s+)?(\d+(?:\.\d+)?)%\s*(?:to|->|→)\s*(\d+(?:\.\d+)?)%",
        r"copay(?:\s+rate)?\s+(?:from\s+)?(\d+(?:\.\d+)?)%\s*(?:to|->|→)\s*(\d+(?:\.\d+)?)%",
    )
    reimb_matched = False
    for idx, pat in enumerate(reimb_range_patterns):
        m = re.search(pat, prompt, flags=re.IGNORECASE)
        if m:
            v1 = _clamp_int(_pct_to_bp(m.group(1)), 0, 10_000)
            v2 = _clamp_int(_pct_to_bp(m.group(2)), 0, 10_000)
            if idx == 2:
                # Explicitly specified as copay rate
                params["copay_bp_before"] = v1
                params["copay_bp_after"] = v2
                params["reimbursement_from_bp"] = 10_000 - v1
                params["reimbursement_to_bp"] = 10_000 - v2
            else:
                params["reimbursement_from_bp"] = v1
                params["reimbursement_to_bp"] = v2
                params["copay_bp_before"] = 10_000 - v1
                params["copay_bp_after"] = 10_000 - v2
            reimb_matched = True
            break

    if not reimb_matched:
        m_single = re.search(
            r"(?:报销(?:比例|率)?(?:为|设为)?|reimbursement(?:\s+rate)?(?:\s+of|\s+at|\s*=)?)\s*(\d+(?:\.\d+)?)%",
            prompt,
            flags=re.IGNORECASE,
        )
        if m_single:
            v = _clamp_int(_pct_to_bp(m_single.group(1)), 0, 10_000)
            params["reimbursement_from_bp"] = v
            params["reimbursement_to_bp"] = v
            params["copay_bp_before"] = 10_000 - v
            params["copay_bp_after"] = 10_000 - v

    # 5. Price limit (stock exchange)
    price_limit_patterns = (
        r"(?:涨跌幅|涨跌停)(?:限制)?(?:为|设为|上限)?\s*[±\+\-]?\s*(\d+(?:\.\d+)?)%",
        r"price\s+limits?(?:\s+of|\s+at|\s*=)?\s*[±\+\-]?\s*(\d+(?:\.\d+)?)%",
        r"[±]\s*(\d+(?:\.\d+)?)%\s*(?:涨跌幅|price\s+limit)",
    )
    for pat in price_limit_patterns:
        m = re.search(pat, prompt, flags=re.IGNORECASE)
        if m:
            params["price_limit_bp"] = _clamp_int(_pct_to_bp(m.group(1)), 100, 10_000)
            break

    # 6. Sentiment / shock direction
    pos_kw = ("利好", "超预期", "大涨", "牛市", "刺激", "bullish", "positive", "good news", "surge", "rally", "stimulus")
    neg_kw = ("利空", "暴跌", "恐慌", "危机", "下跌", "熊市", "bearish", "negative", "bad news", "crash", "miss", "panic")
    text_lower = prompt.lower()
    has_pos = any(k in text_lower for k in pos_kw)
    has_neg = any(k in text_lower for k in neg_kw)
    if has_pos and not has_neg:
        params["shock_direction"] = "positive"
    elif has_neg:
        params["shock_direction"] = "negative"

    # 7. Network connection probability p
    conn_patterns = (
        r"(\d+(?:\.\d+)?)%\s*(?:的)?(?:连接概率|连边概率|连接率|社交连接|连接密度)",
        r"(?:连接概率|连边概率|连接率|connection\s+prob(?:ability)?|edge\s+prob(?:ability)?)\s*(?:为|是|of|at|=)?\s*(\d+(?:\.\d+)?)(%?)",
        r"\bp\s*=\s*(0?\.\d+|\d+(?:\.\d+)?)(%?)",
    )
    for idx, pat in enumerate(conn_patterns):
        m = re.search(pat, prompt, flags=re.IGNORECASE)
        if m:
            raw_val = float(m.group(1))
            is_pct = (idx == 0) or (len(m.groups()) >= 2 and m.group(2) == "%") or raw_val > 1.0
            prob = raw_val / 100.0 if is_pct else raw_val
            params["connection_prob"] = round(max(0.0005, min(0.5, prob)), 6)
            break

    # 8. Hashtags / Geo-tags (Xiaohongshu / social media)
    raw_hashtags = re.findall(r"#([A-Za-z0-9_\u4e00-\u9fff]+)", prompt)
    geo_tags: list[str] = []
    for tag in raw_hashtags:
        # Trim trailing Chinese clause/suffix tokens when no whitespace follows a Chinese hashtag
        cleaned_tag = re.split(
            r"(?:标签|话题|词条|之后|以后|后|的|等|和|与|或|在|中|对|上|下|进入|进行|测试|观察|分析)",
            tag,
            maxsplit=1,
        )[0].strip()
        if not cleaned_tag:
            cleaned_tag = tag[:4]
        formatted = f"#{cleaned_tag}"
        if formatted not in geo_tags:
            geo_tags.append(formatted)
    if geo_tags:
        params["geo_tags"] = geo_tags
        params["geo_tag_boost"] = True
    elif any(k in text_lower for k in ("深圳", "shenzhen", "同城", "地域标签", "geo-tag", "geotag")):
        params["geo_tags"] = ["#Shenzhen"]
        params["geo_tag_boost"] = True

    # 9. Governance parameters (quorum, threshold, abstention_mode, carrying_capacity)
    m_quorum = re.search(
        r"(?:法定人数|参与率|quorum)\s*(?:为|设为|>=|of|at|=)?\s*(\d+(?:\.\d+)?)%",
        prompt,
        flags=re.IGNORECASE,
    )
    if m_quorum:
        params["quorum_bp"] = _clamp_int(_pct_to_bp(m_quorum.group(1)), 100, 10_000)

    m_thresh = re.search(
        r"(?:通过阈值|赞成阈值|表决阈值|approval\s+threshold|threshold)\s*(?:为|设为|>=|of|at|=)?\s*(\d+(?:\.\d+)?)%",
        prompt,
        flags=re.IGNORECASE,
    )
    if m_thresh:
        if archetype == "opinion_contagion":
            params["frac_thresh_bp"] = _clamp_int(_pct_to_bp(m_thresh.group(1)), 500, 9_500)
        else:
            params["threshold_bp"] = _clamp_int(_pct_to_bp(m_thresh.group(1)), 100, 10_000)

    if any(k in text_lower for k in ("弃权计入反对", "弃权视为反对", "count_as_no", "abstention as no")):
        params["abstention_mode"] = "count_as_no"
    elif archetype == "collective_governance":
        params["abstention_mode"] = "exclude_from_denom"

    m_cap = re.search(
        r"(?:承载力|容量|carrying\s+capacity|capacity)\s*(?:为|设为|=|of)?\s*(\d[\d,]*)",
        prompt,
        flags=re.IGNORECASE,
    )
    if m_cap:
        cap_val = _parse_number_token(m_cap.group(1))
        if cap_val is not None and cap_val >= 100:
            params["carrying_capacity"] = cap_val

    # 10. Labor / bilateral matching parameters
    m_emp = re.search(
        rf"({_NUMBER_TOKEN_PATTERN})\s*(?:家|个)?\s*(?:企业|雇主|公司|医院|employers?|firms?|hospitals?)",
        prompt,
        flags=re.IGNORECASE,
    )
    if m_emp:
        cnt = _parse_number_token(m_emp.group(1))
        if cnt is not None and cnt >= 2:
            if archetype == "medical_insurance":
                params["num_hospitals"] = _clamp_int(cnt, 3, 25)
            elif archetype == "labor_matching":
                params["num_employers"] = _clamp_int(cnt, 3, 25)

    m_min_wage = re.search(
        r"(?:最低工资|minimum\s+wage)\s*(?:为|设为|=|of)?\s*(\d[\d,]*)",
        prompt,
        flags=re.IGNORECASE,
    )
    if m_min_wage:
        mw = _parse_number_token(m_min_wage.group(1))
        if mw is not None and mw > 0:
            params["minimum_wage_cent"] = mw * 100 if mw < 50_000 else mw

    if archetype == "labor_matching":
        if any(k in text_lower for k in ("贪心", "greedy")):
            params["matching_method"] = "greedy_surplus"
        else:
            params["matching_method"] = "deferred_acceptance"

    # 11. Complex contagion reinforcement threshold
    m_abs = re.search(
        r"(\d+)\s*(?:个|名)?(?:邻居|好友|同伴|neighbors?|peers?)",
        prompt,
        flags=re.IGNORECASE,
    )
    if m_abs and archetype == "opinion_contagion":
        params["abs_thresh"] = _clamp_int(int(m_abs.group(1)), 1, 10)

    return archetype, params


# ---------------------------------------------------------------------------
# Grounded SocietyIR v1.0 Spec Builders (All 6 Canonical Archetypes)
# ---------------------------------------------------------------------------


def _build_stock_exchange_spec(params: dict[str, Any], prompt: str) -> dict[str, Any]:
    effective_n = int(params["effective_population_size"])
    requested_n = int(params["population_size"])
    total_ticks = int(params["total_ticks"])
    event_day = int(params.get("event_day", 5))
    price_limit_bp = int(params.get("price_limit_bp", 2000))
    lower_bp = max(100, 10_000 - price_limit_bp)
    upper_bp = 10_000 + price_limit_bp
    shock_direction = str(params.get("shock_direction", "negative"))
    conn_prob = float(params.get("connection_prob", 0.03))
    inter_p = round(max(0.0005, conn_prob * 0.2), 6)
    root_seed = int(params["root_seed"])

    if shock_direction == "positive":
        new_fundamental = 11_400
        surprise_bp = 1400
        press_stance_bp = 6500
        headline = "Positive earnings and policy catalyst lifts equity valuation"
    else:
        new_fundamental = 8_600
        surprise_bp = -1400
        press_stance_bp = -6500
        headline = "Major earnings miss triggers sector repricing"

    return {
        "ir_version": "1.0",
        "semantic_profile": {
            "profile_id": "societyir.strict_conservation.v1",
            "strict_conservation": True,
            "allow_oracle": True,
            "version": "1.0",
        },
        "metadata": {
            "world_id": f"nl_stock_exchange_{root_seed}",
            "title": "NL-Compiled Stock Exchange Uniform Call Auction World",
            "description": f"Grounded AGIL-A stock market compiled from NL prompt: {prompt[:200]}",
            "domain": "A",
            "version": "1.0.0",
            "authors": ["SocietyIR NL Compiler"],
            "tags": ["nl_compiled", "finance", "AGIL-A", "K3", "uniform_call_auction"],
            "root_seed": root_seed,
            "determinism_level": "R2_SEEDED_REEXEC",
            "fixed_point_scale": {"cash": 2, "shares": 0},
            "system_accounts": ["@treasury", "@escrow", "@sink", "@press"],
            "requested_population_size": requested_n,
        },
        "types": {
            "cash": {
                "name": "cash",
                "kind": "fixed",
                "unit": "CNY_cent",
                "scale": 2,
                "min_value": 0,
                "description": "Exact integer cash balance in CNY cents.",
            },
            "shares": {
                "name": "shares",
                "kind": "count",
                "unit": "share",
                "scale": 0,
                "min_value": 0,
                "description": "Exact integer equity share inventory.",
            },
            "price_cent": {
                "name": "price_cent",
                "kind": "fixed",
                "unit": "CNY_cent",
                "scale": 2,
                "min_value": 1,
                "description": "Order limit price in integer cents per share.",
            },
            "bp": {
                "name": "bp",
                "kind": "bp",
                "unit": "bp",
                "scale": 0,
                "description": "Basis points (10000 bp = 100%).",
            },
        },
        "population": {
            "mode": "exact_quota_stratified",
            "size": effective_n,
            "total_agents": effective_n,
            "roles": {
                "retail": {"role_id": "retail", "name": "Retail Investor", "weight_bp": 8800, "is_hub": False},
                "institution": {"role_id": "institution", "name": "Institutional Investor", "weight_bp": 1000, "is_hub": False},
                "analyst_hub": {"role_id": "analyst_hub", "name": "Market Analyst Hub", "weight_bp": 200, "is_hub": True},
            },
            "strata": [
                {
                    "name": "retail",
                    "role": "retail",
                    "prefix": "ret",
                    "weight": 8800,
                    "attributes": {
                        "attention_slots": 4,
                        "confidence_bound_bp": 7500,
                        "source_trust_bp": 8000,
                        "belief_bp": 0,
                    },
                },
                {
                    "name": "institution",
                    "role": "institution",
                    "prefix": "ins",
                    "weight": 1000,
                    "attributes": {
                        "attention_slots": 8,
                        "confidence_bound_bp": 6500,
                        "source_trust_bp": 7000,
                        "belief_bp": 0,
                    },
                },
                {
                    "name": "analyst_hub",
                    "role": "analyst_hub",
                    "prefix": "hub",
                    "weight": 200,
                    "attributes": {
                        "is_hub": True,
                        "attention_slots": 10,
                        "confidence_bound_bp": 6000,
                        "source_trust_bp": 7500,
                        "belief_bp": 0,
                    },
                },
            ],
            "attribute_dag": [
                {
                    "name": "cash_init",
                    "parent": "role",
                    "kind": "lognormal_int",
                    "mu": 12.6,
                    "sigma": 0.4,
                    "min": 80_000,
                    "max": 800_000,
                    "by_parent": {
                        "retail": {"kind": "lognormal_int", "mu": 12.6, "sigma": 0.4, "min": 80_000, "max": 800_000},
                        "institution": {"kind": "lognormal_int", "mu": 16.0, "sigma": 0.35, "min": 4_000_000, "max": 25_000_000},
                        "analyst_hub": {"kind": "lognormal_int", "mu": 14.8, "sigma": 0.3, "min": 1_500_000, "max": 8_000_000},
                    },
                },
                {
                    "name": "shares_init",
                    "parent": "role",
                    "kind": "uniform_int",
                    "min": 8,
                    "max": 45,
                    "by_parent": {
                        "retail": {"kind": "uniform_int", "min": 8, "max": 45},
                        "institution": {"kind": "uniform_int", "min": 120, "max": 450},
                        "analyst_hub": {"kind": "uniform_int", "min": 40, "max": 160},
                    },
                },
                {
                    "name": "risk_tolerance_bp",
                    "parent": "role",
                    "kind": "fixed_bp",
                    "mean_bp": 5000,
                    "std_bp": 1400,
                    "min_bp": 1000,
                    "max_bp": 9500,
                },
                {
                    "name": "loss_aversion_bp",
                    "parent": "role",
                    "kind": "fixed_bp",
                    "mean_bp": 22500,
                    "std_bp": 3500,
                    "min_bp": 11000,
                    "max_bp": 35000,
                },
                {
                    "name": "strategy",
                    "parent": "role",
                    "kind": "categorical",
                    "choices": ["noise", "momentum", "value"],
                    "weights": [0.55, 0.25, 0.20],
                    "by_parent": {
                        "retail": {"kind": "categorical", "choices": ["noise", "momentum", "value"], "weights": [0.6, 0.25, 0.15]},
                        "institution": {"kind": "categorical", "choices": ["value", "momentum", "noise"], "weights": [0.7, 0.2, 0.1]},
                        "analyst_hub": {"kind": "categorical", "choices": ["value", "momentum"], "weights": [0.8, 0.2]},
                    },
                },
            ],
            "ledger_mapping": {"cash_init": "cash", "shares_init": "shares"},
        },
        "resources": {
            "cash": {
                "name": "cash",
                "asset": "cash",
                "kind": "CONSERVED",
                "unit": "CNY_cent",
                "scale": 2,
                "allow_negative": False,
            },
            "shares": {
                "name": "shares",
                "asset": "shares",
                "kind": "CONSERVED",
                "unit": "share",
                "scale": 0,
                "allow_negative": False,
            },
        },
        "public_state": {
            "symbol": "TWIN_EQ",
            "asset_id": "shares",
            "ref_price": 10_000,
            "last_price": 10_000,
            "prev_price": 10_000,
            "fundamental_value": 10_000,
            "clearing_price:shares": 10_000,
            "clearing_volume:shares": 0,
            "tick_size": 1,
            "market_halted": False,
            "panic_active": False,
            "panic_triggered_count": 0,
            "earnings_surprise_bp": 0,
        },
        "clock": {
            "unit": "trading_day",
            "total_ticks": total_ticks,
            "phases": ["activate", "observe", "decide", "admit", "resolve", "settle", "publish"],
            "max_microsteps": 8,
            "start_tick": 0,
        },
        "communication": {
            "exposure_funnel": {
                "max_delay_ticks": 8,
                "default_attention_slots": 6,
                "default_confidence_bound_bp": 7500,
                "default_trust_bp": 8000,
            },
            "layers": {
                "press_broadcast": {
                    "layer_id": "press_broadcast",
                    "generator": "broadcast",
                    "representation": "IMPLICIT_DESCRIPTOR",
                    "directed": True,
                    "source_roles": ["analyst_hub"],
                    "p_deliver_bp": 10_000,
                    "delay_ticks": 0,
                    "weight_bp": 9000,
                    "fidelity_bp": 9800,
                },
                "investor_circles": {
                    "layer_id": "investor_circles",
                    "generator": "sbm_community",
                    "representation": "CSR_STATIC",
                    "directed": False,
                    "p_deliver_bp": 9000,
                    "delay_ticks": 1,
                    "weight_bp": 6500,
                    "fidelity_bp": 9000,
                    "params": {"intra_p": conn_prob, "inter_p": inter_p},
                },
                "analyst_followers": {
                    "layer_id": "analyst_followers",
                    "generator": "power_law_hub",
                    "representation": "CSR_STATIC",
                    "directed": True,
                    "p_deliver_bp": 9500,
                    "delay_ticks": 0,
                    "weight_bp": 7500,
                    "fidelity_bp": 9500,
                    "params": {
                        "mode": "chung_lu",
                        "gamma": 2.4,
                        "mean_degree": 6.0,
                        "hub_roles": ["analyst_hub"],
                        "hub_boost": 6.0,
                    },
                },
            },
        },
        "observations": {
            role_id: {
                "view_id": role_id,
                "role": role_id,
                "public_fields": [
                    "symbol",
                    "asset_id",
                    "ref_price",
                    "last_price",
                    "prev_price",
                    "fundamental_value",
                    "clearing_price:shares",
                    "clearing_volume:shares",
                    "market_halted",
                    "panic_active",
                ],
                "self_fields": ["strategy", "risk_tolerance_bp", "loss_aversion_bp", "belief_bp"],
                "ledgers": ["cash", "shares"],
                "layers": ["press_broadcast", "investor_circles", "analyst_followers"],
                "attention_slots": slots,
            }
            for role_id, slots in (("retail", 4), ("institution", 8), ("analyst_hub", 10))
        },
        "intents": {
            "place_order": {
                "intent_type": "place_order",
                "allowed_roles": ["retail", "institution", "analyst_hub"],
                "fields": {
                    "symbol": {"type": "str", "required": True},
                    "side": {"type": "enum", "enum": ["BUY", "SELL"], "required": True},
                    "price": {"type": "fixed", "unit": "CNY_cent", "min": 1, "required": True},
                    "qty": {"type": "int", "unit": "share", "min": 1, "required": True},
                },
            },
            "hold": {
                "intent_type": "hold",
                "allowed_roles": ["retail", "institution", "analyst_hub"],
                "fields": {"symbol": {"type": "str", "required": False}},
            },
        },
        "decisions": {
            "retail_trading": {
                "decision_id": "retail_trading",
                "role": "retail",
                "cognitive_mode": "rule_based",
                "observation_view": "retail",
                "allowed_intents": ["place_order", "hold"],
                "policy_binding": {
                    "domain": "stock_trading",
                    "asset_id": "shares",
                    "symbol": "TWIN_EQ",
                    "lot_size": 1,
                    "max_qty": 8,
                    "threshold_bp": 120,
                    "noise_sigma_bp": 480,
                    "signal_jitter_bp": 180,
                    "news_weight_bp": 3200,
                    "panic_sell_bp": 550,
                    "max_aggressiveness_bp": 700,
                },
            },
            "institution_trading": {
                "decision_id": "institution_trading",
                "role": "institution",
                "cognitive_mode": "rule_based",
                "observation_view": "institution",
                "allowed_intents": ["place_order", "hold"],
                "policy_binding": {
                    "domain": "stock_trading",
                    "asset_id": "shares",
                    "symbol": "TWIN_EQ",
                    "lot_size": 1,
                    "max_qty": 40,
                    "threshold_bp": 90,
                    "noise_sigma_bp": 300,
                    "signal_jitter_bp": 160,
                    "news_weight_bp": 2200,
                    "panic_sell_bp": 250,
                    "max_aggressiveness_bp": 550,
                },
            },
            "analyst_hub_trading": {
                "decision_id": "analyst_hub_trading",
                "role": "analyst_hub",
                "cognitive_mode": "rule_based",
                "observation_view": "analyst_hub",
                "allowed_intents": ["place_order", "hold"],
                "policy_binding": {
                    "domain": "stock_trading",
                    "asset_id": "shares",
                    "symbol": "TWIN_EQ",
                    "lot_size": 1,
                    "max_qty": 25,
                    "threshold_bp": 80,
                    "noise_sigma_bp": 220,
                    "signal_jitter_bp": 140,
                    "news_weight_bp": 2500,
                    "panic_sell_bp": 200,
                    "max_aggressiveness_bp": 500,
                },
            },
        },
        "institutions": {
            "twinmarket_call_auction": {
                "institution_id": "twinmarket_call_auction",
                "version": 1,
                "macro": "macro.stock_call_auction@1",
                "intent_types": ["place_order"],
                "resource_scope": ["cash", "shares"],
                "params": {
                    "cash_resource": "cash",
                    "shares_resource": "shares",
                    "asset_id": "shares",
                    "cash_asset": "cash",
                    "price_limit_bp": price_limit_bp,
                    "tick_size": 1,
                    "allocation_policy": "PRO_RATA",
                    "enforce_balances": True,
                    "session_gate_expr": "not public.market_halted",
                    "price_limit_expr": (
                        f"intent.price >= mul_bp(public.ref_price, {lower_bp}) "
                        f"and intent.price <= mul_bp(public.ref_price, {upper_bp})"
                    ),
                },
            }
        },
        "events": [
            {
                "event_id": f"day{event_day}_fundamental_shock",
                "kind": "emit",
                "topic": "shock",
                "tick": event_day,
                "target_phase": 0,
                "payload": {
                    "public_state": {
                        "fundamental_value": new_fundamental,
                        "earnings_surprise_bp": surprise_bp,
                    }
                },
            },
            {
                "event_id": f"day{event_day}_press_broadcast",
                "kind": "emit",
                "topic": "broadcast",
                "tick": event_day,
                "target_phase": 1,
                "payload": {
                    "sender_id": "@press",
                    "layer_id": "press_broadcast",
                    "msg_topic": "market_catalyst",
                    "stance_bp": press_stance_bp,
                    "urgency_bp": 9200,
                    "headline": headline,
                },
            },
            {
                "event_id": "endogenous_panic_trigger",
                "kind": "trigger_emit",
                "topic": "public_patch",
                "condition": (
                    "not public.panic_active and public['clearing_price:shares'] > 0 "
                    "and public['clearing_price:shares'] <= mul_bp(public.ref_price, 9500)"
                ),
                "max_microsteps": 4,
                "overflow": "abort_with_trace",
                "payload": {
                    "public_state": {
                        "panic_active": True,
                        "panic_triggered_count": 1,
                    }
                },
            },
        ],
        "settlement": {
            "mode": "double_entry_strict",
            "clearing_order": ["twinmarket_call_auction"],
            "default_escrow_account": "@escrow",
            "default_sink_account": "@sink",
            "default_treasury_account": "@treasury",
            "fail_on_invariant_violation": True,
            "atomic": True,
        },
        "invariants": [
            {"invariant_id": "inv_cash_balanced", "kind": "balanced_journal", "asset": "cash", "severity": "fatal"},
            {"invariant_id": "inv_shares_balanced", "kind": "balanced_journal", "asset": "shares", "severity": "fatal"},
            {"invariant_id": "inv_cash_nonneg", "kind": "nonnegative", "resource": "cash", "asset": "cash", "severity": "fatal"},
            {"invariant_id": "inv_shares_nonneg", "kind": "nonnegative", "resource": "shares", "asset": "shares", "severity": "fatal"},
            {
                "invariant_id": "inv_clearing_price_positive",
                "kind": "custom_assert",
                "expr": "public['clearing_price:shares'] > 0",
                "severity": "fatal",
            },
        ],
        "evaluation": {
            "metrics": [
                {"metric_id": "clearing_price", "name": "clearing_price", "expr": "public['clearing_price:shares']"},
                {"metric_id": "clearing_volume", "name": "clearing_volume", "expr": "public['clearing_volume:shares']"},
                {"metric_id": "panic_triggered", "name": "panic_triggered", "expr": "public.panic_triggered_count"},
            ]
        },
    }


def _build_medical_insurance_spec(params: dict[str, Any], prompt: str) -> dict[str, Any]:
    effective_n = int(params["effective_population_size"])
    requested_n = int(params["population_size"])
    num_hospitals = int(params.get("num_hospitals", 12))
    resident_count = max(18, effective_n - num_hospitals)
    total_agents = resident_count + num_hospitals
    total_ticks = int(params["total_ticks"])
    event_day = int(params.get("event_day", 5))
    reimb_from_bp = int(params.get("reimbursement_from_bp", 7000))
    reimb_to_bp = int(params.get("reimbursement_to_bp", 8000))
    copay_before_bp = int(params.get("copay_bp_before", 10_000 - reimb_from_bp))
    copay_after_bp = int(params.get("copay_bp_after", 10_000 - reimb_to_bp))
    root_seed = int(params["root_seed"])

    hospitals_manifest: list[dict[str, Any]] = []
    hospitals_public: list[dict[str, Any]] = []
    per_group_caps: dict[str, dict[str, int]] = {}
    total_slots = 0

    for idx in range(1, num_hospitals + 1):
        hid = f"hosp_{idx:02d}"
        if idx <= max(2, num_hospitals // 4):
            tier, slots, fee, quality, label = 3, 6, 18_000, round(1.35 - 0.02 * (idx - 1), 2), f"Tertiary Hospital {idx:02d}"
        elif idx <= max(4, (num_hospitals * 2) // 3):
            tier, slots, fee, quality, label = 2, 5, 12_000, round(1.08 - 0.01 * (idx - 1), 2), f"District Hospital {idx:02d}"
        else:
            tier, slots, fee, quality, label = 1, 4, 8_000, round(0.88 - 0.01 * (idx - 1), 2), f"Community Clinic {idx:02d}"
        total_slots += slots
        hospitals_manifest.append(
            {
                "agent_id": hid,
                "role": "hospital",
                "attrs": {"name": label, "tier": tier, "daily_slots": slots, "fee": fee, "quality": quality},
                "balances": {"cash": 0},
            }
        )
        hospitals_public.append(
            {"id": hid, "tier": tier, "daily_slots": slots, "fee": fee, "quality": quality}
        )
        per_group_caps[hid] = {"capacity": slots}

    # Communication layers: broadcast + households cliques (or SBM if connection_prob specified)
    layers: dict[str, Any] = {
        "nhsa_policy_notices": {
            "layer_id": "nhsa_policy_notices",
            "generator": "broadcast",
            "representation": "IMPLICIT_DESCRIPTOR",
            "directed": True,
            "target_roles": ["urban_high", "urban_mid", "rural_low", "hospital"],
            "p_deliver_bp": 10_000,
            "delay_ticks": 0,
            "weight_bp": 9500,
            "fidelity_bp": 10_000,
        },
        "households": {
            "layer_id": "households",
            "generator": "cliques",
            "representation": "GROUP_MAILBOX",
            "directed": False,
            "p_deliver_bp": 9800,
            "delay_ticks": 0,
            "weight_bp": 8500,
            "fidelity_bp": 9500,
            "params": {"group_size": 4, "clique_threshold": 16},
        },
    }
    resident_layers = ["nhsa_policy_notices", "households"]
    if "connection_prob" in params:
        conn_p = float(params["connection_prob"])
        layers["resident_social"] = {
            "layer_id": "resident_social",
            "generator": "sbm_community",
            "representation": "CSR_STATIC",
            "directed": False,
            "p_deliver_bp": 9000,
            "delay_ticks": 1,
            "weight_bp": 6500,
            "params": {"intra_p": conn_p, "inter_p": round(max(0.0005, conn_p * 0.25), 6)},
        }
        resident_layers.append("resident_social")

    gate_copay_bp = max(1000, max(copay_before_bp, copay_after_bp))

    return {
        "ir_version": "1.0",
        "semantic_profile": {
            "profile_id": "societyir.strict_conservation.v1",
            "strict_conservation": True,
            "allow_oracle": True,
            "version": "1.0",
        },
        "metadata": {
            "world_id": f"nl_medical_insurance_{root_seed}",
            "title": "NL-Compiled Public Medical Insurance Reform World",
            "description": f"Grounded AGIL-G medical insurance benchmark compiled from NL prompt: {prompt[:200]}",
            "domain": "G",
            "version": "1.0.0",
            "authors": ["SocietyIR NL Compiler"],
            "tags": ["nl_compiled", "healthcare", "medical_insurance", "AGIL-G", "K2", "K1"],
            "root_seed": root_seed,
            "determinism_level": "R2_SEEDED_REEXEC",
            "fixed_point_scale": {"cash": 2, "hospital_slots": 0},
            "system_accounts": ["@treasury", "@sink", "@nhsa"],
            "requested_population_size": requested_n,
        },
        "types": {
            "cash": {"name": "cash", "kind": "fixed", "unit": "CNY_cent", "scale": 2, "min_value": 0},
            "slot": {"name": "slot", "kind": "count", "unit": "slot", "scale": 0, "min_value": 0},
            "bp": {"name": "bp", "kind": "bp", "unit": "bp", "scale": 0},
        },
        "population": {
            "mode": "exact_quota_stratified",
            "total_agents": total_agents,
            "roles": {
                "urban_high": {"role_id": "urban_high", "name": "Urban High-Income Resident", "weight_bp": 2500},
                "urban_mid": {"role_id": "urban_mid", "name": "Urban Middle-Income Resident", "weight_bp": 4000},
                "rural_low": {"role_id": "rural_low", "name": "Rural Low-Income Resident", "weight_bp": 3500},
                "hospital": {"role_id": "hospital", "name": "Public Hospital", "is_hub": True},
            },
            "cohorts": [
                {
                    "mode": "exact_quota_stratified",
                    "size": resident_count,
                    "total_agents": resident_count,
                    "strata": [
                        {
                            "name": "urban_high",
                            "role": "urban_high",
                            "prefix": "res_a_uh",
                            "weight": 2500,
                            "attributes": {
                                "income_tier": "urban_high",
                                "rem_deductible_cent": 2000,
                                "rem_cap_cent": 500_000,
                                "attention_slots": 6,
                            },
                        },
                        {
                            "name": "urban_mid",
                            "role": "urban_mid",
                            "prefix": "res_b_um",
                            "weight": 4000,
                            "attributes": {
                                "income_tier": "urban_mid",
                                "rem_deductible_cent": 2000,
                                "rem_cap_cent": 500_000,
                                "attention_slots": 5,
                            },
                        },
                        {
                            "name": "rural_low",
                            "role": "rural_low",
                            "prefix": "res_c_rl",
                            "weight": 3500,
                            "attributes": {
                                "income_tier": "rural_low",
                                "rem_deductible_cent": 2000,
                                "rem_cap_cent": 500_000,
                                "attention_slots": 4,
                            },
                        },
                    ],
                    "attribute_dag": [
                        {
                            "name": "income",
                            "parent": "role",
                            "kind": "uniform_int",
                            "min": 200_000,
                            "max": 2_000_000,
                            "by_parent": {
                                "urban_high": {"kind": "uniform_int", "min": 1_200_000, "max": 2_400_000},
                                "urban_mid": {"kind": "uniform_int", "min": 500_000, "max": 1_050_000},
                                "rural_low": {"kind": "uniform_int", "min": 150_000, "max": 380_000},
                            },
                        },
                        {
                            "name": "cash_init",
                            "parent": "role",
                            "kind": "uniform_int",
                            "min": 25_000,
                            "max": 300_000,
                            "by_parent": {
                                "urban_high": {"kind": "uniform_int", "min": 140_000, "max": 320_000},
                                "urban_mid": {"kind": "uniform_int", "min": 45_000, "max": 110_000},
                                "rural_low": {"kind": "uniform_int", "min": 25_000, "max": 45_000},
                            },
                        },
                        {
                            "name": "severity_bp",
                            "parent": "role",
                            "kind": "fixed_bp",
                            "mean_bp": 4800,
                            "std_bp": 1800,
                            "min_bp": 1000,
                            "max_bp": 9600,
                        },
                    ],
                    "ledger_mapping": {"cash_init": "cash"},
                },
                {
                    "mode": "explicit_manifest",
                    "entities": hospitals_manifest,
                },
            ],
        },
        "resources": {
            "cash": {
                "name": "cash",
                "asset": "cash",
                "kind": "CONSERVED",
                "unit": "CNY_cent",
                "scale": 2,
                "allow_negative": False,
            },
            "insurance_pool": {
                "name": "insurance_pool",
                "asset": "cash",
                "kind": "CONSERVED",
                "unit": "CNY_cent",
                "scale": 2,
                "account": "insurance_pool",
                "initial_minor_units": 15_000_000,
                "allow_negative": False,
            },
            "hospital_slots": {
                "name": "hospital_slots",
                "asset": "slot",
                "kind": "CAPACITATED",
                "unit": "slot",
                "capacity": total_slots,
                "reset_each_tick": True,
            },
        },
        "public_state": {
            "reimbursement_rate_bp": reimb_from_bp,
            "copay_rate": round(copay_before_bp / 10_000.0, 4),
            "visit_fee": 12_000,
            "hospitals": hospitals_public,
        },
        "clock": {
            "unit": "day",
            "total_ticks": total_ticks,
            "phases": ["activate", "observe", "decide", "admit", "resolve", "settle", "publish"],
            "max_microsteps": 8,
            "start_tick": 0,
        },
        "communication": {
            "exposure_funnel": {
                "max_delay_ticks": 4,
                "default_attention_slots": 5,
                "default_confidence_bound_bp": 8000,
                "default_trust_bp": 8500,
            },
            "layers": layers,
        },
        "observations": {
            "urban_high": {
                "view_id": "urban_high",
                "role": "urban_high",
                "public_fields": ["reimbursement_rate_bp", "copay_rate", "visit_fee", "hospitals"],
                "self_fields": ["income", "severity_bp", "rem_deductible_cent", "rem_cap_cent", "income_tier"],
                "ledgers": ["cash"],
                "layers": resident_layers,
            },
            "urban_mid": {
                "view_id": "urban_mid",
                "role": "urban_mid",
                "public_fields": ["reimbursement_rate_bp", "copay_rate", "visit_fee", "hospitals"],
                "self_fields": ["income", "severity_bp", "rem_deductible_cent", "rem_cap_cent", "income_tier"],
                "ledgers": ["cash"],
                "layers": resident_layers,
            },
            "rural_low": {
                "view_id": "rural_low",
                "role": "rural_low",
                "public_fields": ["reimbursement_rate_bp", "copay_rate", "visit_fee", "hospitals"],
                "self_fields": ["income", "severity_bp", "rem_deductible_cent", "rem_cap_cent", "income_tier"],
                "ledgers": ["cash"],
                "layers": resident_layers,
            },
            "hospital": {
                "view_id": "hospital",
                "role": "hospital",
                "public_fields": ["reimbursement_rate_bp", "copay_rate"],
                "self_fields": ["name", "tier", "daily_slots", "fee", "quality"],
                "ledgers": ["cash"],
                "layers": ["nhsa_policy_notices"],
            },
        },
        "intents": {
            "seek_care": {
                "intent_type": "seek_care",
                "allowed_roles": ["urban_high", "urban_mid", "rural_low"],
                "fields": {
                    "provider_id": {"type": "str", "required": True},
                    "bill_cent": {"type": "fixed", "unit": "CNY_cent", "min": 1, "required": True},
                    "qty": {"type": "int", "unit": "slot", "min": 1, "required": True},
                    "severity_bp": {"type": "int", "unit": "bp", "min": 0, "max": 10_000, "required": True},
                },
            },
            "self_care": {
                "intent_type": "self_care",
                "allowed_roles": ["urban_high", "urban_mid", "rural_low"],
                "fields": {
                    "severity_bp": {"type": "int", "unit": "bp", "min": 0, "max": 10_000, "required": False},
                },
            },
            "operate_hospital": {
                "intent_type": "operate_hospital",
                "allowed_roles": ["hospital"],
                "fields": {},
            },
        },
        "decisions": {
            "urban_high_care": {
                "decision_id": "urban_high_care",
                "role": "urban_high",
                "cognitive_mode": "rule_based",
                "observation_view": "urban_high",
                "allowed_intents": ["seek_care", "self_care"],
                "policy_binding": {
                    "domain": "medical",
                    "strategy": "severity_threshold",
                    "severity_threshold": 0.36,
                    "cost_weight": 0.35,
                    "illness_shock_bp": 1600,
                    "provider_choice_noise": 0.42,
                },
            },
            "urban_mid_care": {
                "decision_id": "urban_mid_care",
                "role": "urban_mid",
                "cognitive_mode": "rule_based",
                "observation_view": "urban_mid",
                "allowed_intents": ["seek_care", "self_care"],
                "policy_binding": {
                    "domain": "medical",
                    "strategy": "cost_sensitive",
                    "severity_threshold": 0.38,
                    "cost_weight": 1.6,
                    "illness_shock_bp": 1600,
                    "provider_choice_noise": 0.42,
                },
            },
            "rural_low_care": {
                "decision_id": "rural_low_care",
                "role": "rural_low",
                "cognitive_mode": "rule_based",
                "observation_view": "rural_low",
                "allowed_intents": ["seek_care", "self_care"],
                "policy_binding": {
                    "domain": "medical",
                    "strategy": "cost_sensitive",
                    "severity_threshold": 0.40,
                    "cost_weight": 4.2,
                    "illness_shock_bp": 1600,
                    "provider_choice_noise": 0.42,
                },
            },
            "hospital_ops": {
                "decision_id": "hospital_ops",
                "role": "hospital",
                "cognitive_mode": "rule_based",
                "observation_view": "hospital",
                "allowed_intents": ["operate_hospital"],
                "policy_binding": {"domain": "generic"},
            },
        },
        "institutions": {
            "medical_care_pipeline": {
                "institution_id": "medical_care_pipeline",
                "version": 1,
                "intent_types": ["seek_care"],
                "combinator": {
                    "op": "sequential",
                    "adapter": "allocated_only",
                    "steps": [
                        {
                            "combinator": {
                                "op": "groupby",
                                "key": "provider_id",
                                "inner": "std.allocate.capacity@1",
                            }
                        },
                        {"kernel": "std.formula_budgeted@1"},
                    ],
                },
                "resource_scope": ["cash", "insurance_pool", "hospital_slots"],
                "admit_gates": [
                    f"intent.bill_cent > 0 and balances.cash >= mul_bp(intent.bill_cent, {gate_copay_bp}) + self.rem_deductible_cent"
                ],
                "params": {
                    "k1": {
                        "method": "seeded_lottery",
                        "score_field": "severity_bp",
                        "allow_partial": False,
                        "capacity": 4,
                        "per_group": per_group_caps,
                    },
                    "k2": {
                        "mode": "medical_reimbursement",
                        "asset": "cash",
                        "fund_account": "insurance_pool",
                        "treasury_account": "@treasury",
                        "default_deductible_cent": 2000,
                        "default_copay_bp": copay_before_bp,
                        "default_annual_cap_cent": 500_000,
                        "insolvency_policy": "PRO_RATA_HAIRCUT",
                    },
                },
            }
        },
        "events": [
            {
                "event_id": f"day{event_day}_nhsa_reimbursement_reform",
                "kind": "emit",
                "topic": "enact_rule",
                "tick": event_day,
                "target_phase": 0,
                "enact_rule": True,
                "payload": {
                    "institution_id": "medical_care_pipeline",
                    "version": 2,
                    "params": {"k2": {"default_copay_bp": copay_after_bp}},
                    "public_state": {
                        "reimbursement_rate_bp": reimb_to_bp,
                        "copay_rate": round(copay_after_bp / 10_000.0, 4),
                    },
                },
            },
            {
                "event_id": f"day{event_day}_nhsa_policy_notice",
                "kind": "emit",
                "topic": "broadcast",
                "tick": event_day,
                "target_phase": 1,
                "payload": {
                    "sender_id": "@nhsa",
                    "layer_id": "nhsa_policy_notices",
                    "msg_topic": "reimbursement_reform",
                    "stance_bp": 8000,
                    "urgency_bp": 9000,
                    "notice": (
                        f"NHSA updates medical reimbursement rate from {reimb_from_bp / 100:.0f}% "
                        f"to {reimb_to_bp / 100:.0f}% on Day {event_day}."
                    ),
                },
            },
        ],
        "settlement": {
            "mode": "double_entry_strict",
            "clearing_order": ["medical_care_pipeline"],
            "default_treasury_account": "@treasury",
            "default_sink_account": "@sink",
            "fail_on_invariant_violation": True,
            "atomic": True,
        },
        "invariants": [
            {"invariant_id": "inv_cash_balanced", "kind": "balanced_journal", "asset": "cash", "severity": "fatal"},
            {
                "invariant_id": "inv_insurance_pool_nonneg",
                "kind": "nonnegative",
                "resource": "insurance_pool",
                "target": "insurance_pool",
                "asset": "cash",
                "severity": "fatal",
            },
            {"invariant_id": "inv_cash_nonneg", "kind": "nonnegative", "resource": "cash", "asset": "cash", "severity": "fatal"},
            {
                "invariant_id": "inv_pool_balance_assert",
                "kind": "custom_assert",
                "expr": "balances.cash.insurance_pool >= 0",
                "severity": "fatal",
            },
        ],
        "evaluation": {
            "metrics": [
                {"metric_id": "insurance_pool_balance", "name": "insurance_pool_balance", "expr": "balances.cash.insurance_pool"},
                {"metric_id": "reimbursement_rate_bp", "name": "reimbursement_rate_bp", "expr": "public.reimbursement_rate_bp"},
            ]
        },
    }


def _build_xiaohongshu_media_spec(params: dict[str, Any], prompt: str) -> dict[str, Any]:
    effective_n = int(params["effective_population_size"])
    requested_n = int(params["population_size"])
    total_ticks = int(params["total_ticks"])
    root_seed = int(params["root_seed"])
    geo_tags: list[str] = list(params.get("geo_tags", []))
    geo_boost = bool(params.get("geo_tag_boost", False))
    conn_prob = float(params.get("connection_prob", 0.24))
    inter_p = round(max(0.005, conn_prob * 0.2), 6)

    focal_tags = ["coffee", "weekend", "lifestyle"]
    for t in geo_tags:
        if t not in focal_tags:
            focal_tags.insert(0, t)

    w_tag = 4200 if geo_boost else 3500
    w_engagement = 2600 if geo_boost else 2900
    w_quality = 2200 if geo_boost else 2600
    w_explore = 1000

    all_roles = [
        "shenzhen_white_collar",
        "lifestyle_seeding_kol",
        "silent_lurker",
        "intercity_travel_planner",
        "trend_chasing_student",
        "marketing_astroturfer",
    ]
    primary_geo = geo_tags[0] if geo_tags else "#Shenzhen"

    return {
        "ir_version": "1.0",
        "semantic_profile": {
            "profile_id": "societyir_core_v1",
            "strict_conservation": True,
            "allow_oracle": True,
            "version": "1.0",
        },
        "metadata": {
            "world_id": f"nl_xiaohongshu_media_{root_seed}",
            "title": "NL-Compiled Xiaohongshu Algorithmic Media Feed & Geo-Tag Viral Pool World",
            "description": f"Grounded AGIL-L algorithmic feed benchmark compiled from NL prompt: {prompt[:200]}",
            "domain": "L",
            "version": "1.0.0",
            "authors": ["SocietyIR NL Compiler"],
            "tags": ["nl_compiled", "domain_L", "K6", "media_feed", "xiaohongshu", "geo_tag"],
            "root_seed": root_seed,
            "determinism_level": "R2_SEEDED_REEXEC",
            "fixed_point_scale": 10_000,
            "system_accounts": ["@treasury", "@sink", "@escrow", "@tax_pool", "@external_source", "@external_sink"],
            "requested_population_size": requested_n,
        },
        "types": {
            "currency_cents": {"name": "currency_cents", "kind": "fixed", "unit": "CNY_cent", "scale": 2, "min_value": 0},
            "basis_points": {"name": "basis_points", "kind": "bp", "unit": "bp", "scale": 4, "min_value": 0, "max_value": 10_000},
            "attention_slot": {"name": "attention_slot", "kind": "count", "unit": "slot", "scale": 0, "min_value": 0},
            "exposure_count": {"name": "exposure_count", "kind": "count", "unit": "exposure", "scale": 0, "min_value": 0},
        },
        "population": {
            "mode": "exact_quota_stratified",
            "size": effective_n,
            "total_agents": effective_n,
            "roles": {
                "shenzhen_white_collar": {"role_id": "shenzhen_white_collar", "name": "Local Young Professional", "weight_bp": 3000, "is_hub": False},
                "lifestyle_seeding_kol": {"role_id": "lifestyle_seeding_kol", "name": "Lifestyle Seeding Creator", "weight_bp": 1000, "is_hub": True},
                "silent_lurker": {"role_id": "silent_lurker", "name": "Silent Lurker", "weight_bp": 2200, "is_hub": False},
                "intercity_travel_planner": {"role_id": "intercity_travel_planner", "name": "Intercity Travel Planner", "weight_bp": 1600, "is_hub": False},
                "trend_chasing_student": {"role_id": "trend_chasing_student", "name": "Trend-Chasing Student", "weight_bp": 1400, "is_hub": False},
                "marketing_astroturfer": {"role_id": "marketing_astroturfer", "name": "Marketing Seed Account", "weight_bp": 800, "is_hub": False},
            },
            "strata": [
                {
                    "name": "shenzhen_white_collar",
                    "role": "shenzhen_white_collar",
                    "prefix": "xhs_wc",
                    "weight": 3000,
                    "attributes": {"attention_slots": 6, "interest_tags": [primary_geo, "coffee", "weekend", "lifestyle"]},
                },
                {
                    "name": "lifestyle_seeding_kol",
                    "role": "lifestyle_seeding_kol",
                    "prefix": "xhs_kol",
                    "weight": 1000,
                    "attributes": {"is_hub": True, "attention_slots": 9, "interest_tags": [primary_geo, "lifestyle", "guide"]},
                },
                {
                    "name": "silent_lurker",
                    "role": "silent_lurker",
                    "prefix": "xhs_lurk",
                    "weight": 2200,
                    "attributes": {"attention_slots": 5, "interest_tags": [primary_geo, "food", "weekend"]},
                },
                {
                    "name": "intercity_travel_planner",
                    "role": "intercity_travel_planner",
                    "prefix": "xhs_trv",
                    "weight": 1600,
                    "attributes": {"attention_slots": 7, "interest_tags": [primary_geo, "travel", "guide"]},
                },
                {
                    "name": "trend_chasing_student",
                    "role": "trend_chasing_student",
                    "prefix": "xhs_stu",
                    "weight": 1400,
                    "attributes": {"attention_slots": 8, "interest_tags": ["coffee", "campus", "photo"]},
                },
                {
                    "name": "marketing_astroturfer",
                    "role": "marketing_astroturfer",
                    "prefix": "xhs_mkt",
                    "weight": 800,
                    "attributes": {"attention_slots": 7, "interest_tags": ["promo", "lifestyle"]},
                },
            ],
            "default_ledgers": {"currency_cents": 500_000},
            "role_relations": [
                {
                    "source_role": "shenzhen_white_collar",
                    "target_role": "lifestyle_seeding_kol",
                    "relation": "follows_creator",
                    "symmetric": False,
                    "layer_id": "kol_follower_graph",
                    "strength_bp": 7800,
                },
                {
                    "source_role": "shenzhen_white_collar",
                    "target_role": "shenzhen_white_collar",
                    "relation": "local_peer_circle",
                    "symmetric": True,
                    "layer_id": "interest_circles",
                    "strength_bp": 7000,
                },
            ],
            "capitals": {
                "economic": {"name": "economic", "kind": "CONSERVED_RESOURCE", "unit": "CNY_cent"},
                "cultural": {"name": "cultural", "kind": "NONCONSERVED_ATTRIBUTE", "unit": "bp"},
                "social": {"name": "social", "kind": "RELATIONAL_MEASURE", "unit": "bp"},
                "symbolic": {"name": "symbolic", "kind": "SYMBOLIC_STATUS", "unit": "bp"},
            },
            "functional_links": [
                {"source": "L", "target": "A", "medium": "value_commitments_to_consumption", "agil_axis": "L", "weight_bp": 2500},
                {"source": "L", "target": "I", "medium": "symbolic_norms", "agil_axis": "I", "weight_bp": 3000},
            ],
        },
        "resources": {
            "currency_cents": {"name": "currency_cents", "asset": "currency_cents", "kind": "CONSERVED", "unit": "CNY_cent", "scale": 2, "allow_negative": False},
            "attention_slots": {"name": "attention_slots", "asset": "attention_slot", "kind": "EPHEMERAL", "unit": "slot", "reset_each_tick": True},
            "impressions": {"name": "impressions", "asset": "exposure_count", "kind": "MONOTONIC_COUNTER", "unit": "exposure"},
        },
        "public_state": {
            "platform": "xiaohongshu_local_life",
            "focal_post_id": "post_focal_01",
            "geo_tag_treatment_active": geo_boost,
            "boosted_geo_tags": geo_tags if geo_tags else [primary_geo],
            "contents": {
                "post_focal_01": {
                    "content_id": "post_focal_01",
                    "author_id": "xhs_kol_0000",
                    "title": "Hidden Pour-Over Coffee & Metro Exit Weekend Guide",
                    "quality_bp": 7800,
                    "engagement_bp": 3400 if geo_boost else 1900,
                    "tags": focal_tags,
                    "created_tick": 0,
                    "traffic_tier": "tier1" if geo_boost else "tier0",
                    "removed": False,
                },
                "post_local_02": {
                    "content_id": "post_local_02",
                    "author_id": "xhs_kol_0001",
                    "title": "Rainy-Day Indoor Walk & Brunch Map",
                    "quality_bp": 7900,
                    "engagement_bp": 5400,
                    "tags": [primary_geo, "metro", "weekend", "food"],
                    "created_tick": 0,
                    "traffic_tier": "tier2",
                    "removed": False,
                },
                "post_viral_03": {
                    "content_id": "post_viral_03",
                    "author_id": "xhs_kol_0002",
                    "title": "Bay Park Sunset Cycling Route + Checklist",
                    "quality_bp": 8300,
                    "engagement_bp": 7800,
                    "tags": [primary_geo, "travel", "weekend", "guide"],
                    "created_tick": 0,
                    "traffic_tier": "viral",
                    "removed": False,
                },
                "post_campus_04": {
                    "content_id": "post_campus_04",
                    "author_id": "xhs_stu_0000",
                    "title": "University Town Matcha Latte & Film Camera Spots",
                    "quality_bp": 7200,
                    "engagement_bp": 5100,
                    "tags": ["campus", "coffee", "photo", "weekend"],
                    "created_tick": 0,
                    "traffic_tier": "tier2",
                    "removed": False,
                },
                "post_promo_05": {
                    "content_id": "post_promo_05",
                    "author_id": "xhs_mkt_0000",
                    "title": "Sponsored Cold Brew Pack Review",
                    "quality_bp": 5600,
                    "engagement_bp": 3800,
                    "tags": ["promo", "coffee", "lifestyle"],
                    "created_tick": 0,
                    "traffic_tier": "tier1",
                    "removed": False,
                },
            },
            "viral_pool": ["post_viral_03"],
            "exposures": [],
        },
        "clock": {
            "unit": "tick",
            "total_ticks": total_ticks,
            "step_minutes": 60,
            "phases": ["activate", "observe", "decide", "admit", "resolve", "settle", "publish"],
            "max_microsteps": 16,
            "start_tick": 0,
        },
        "communication": {
            "layers": {
                "kol_follower_graph": {
                    "layer_id": "kol_follower_graph",
                    "generator": "power_law_hub",
                    "representation": "CSR_STATIC",
                    "directed": False,
                    "weight_bp": 7200,
                    "params": {"mode": "chung_lu", "hub_roles": ["lifestyle_seeding_kol"], "hub_boost": 6.0, "mean_degree": 6.0},
                },
                "interest_circles": {
                    "layer_id": "interest_circles",
                    "generator": "sbm_community",
                    "representation": "CSR_STATIC",
                    "directed": False,
                    "weight_bp": 6800,
                    "params": {"intra_p": conn_prob, "inter_p": inter_p},
                },
                "algo_feed_exposure": {
                    "layer_id": "algo_feed_exposure",
                    "generator": "dynamic_rank_exposure",
                    "representation": "EPHEMERAL_TICK",
                    "directed": True,
                    "weight_bp": 7500,
                    "params": {"top_k": 5, "creator_roles": ["lifestyle_seeding_kol", "marketing_astroturfer", "shenzhen_white_collar"]},
                },
            },
            "default_delay": 0,
            "exposure_funnel": {
                "default_attention_slots": 6,
                "wearout_threshold": 3,
                "w_tie": 3000,
                "w_urg": 2000,
                "w_rel": 3500,
                "w_rec": 1500,
            },
        },
        "observations": {
            "default": {
                "view_id": "default",
                "roles": all_roles,
                "public_fields": ["platform", "focal_post_id", "contents", "viral_pool", "exposures", "geo_tag_treatment_active"],
                "self_fields": ["agent_id", "role", "attention_slots", "interest_tags"],
                "ledgers": ["currency_cents"],
                "layers": ["kol_follower_graph", "interest_circles", "algo_feed_exposure"],
                "snapshot_lag": 0,
                "attention_slots": 6,
            }
        },
        "intents": {
            "request_feed": {
                "intent_type": "request_feed",
                "allowed_roles": all_roles,
                "fields": {
                    "action": {"type": "str", "default": "REQUEST_FEED"},
                    "interest_tags": {"type": "array"},
                    "attention_budget_k": {"type": "int", "min": 1, "max": 12, "default": 5},
                },
            },
            "publish": {
                "intent_type": "publish",
                "allowed_roles": ["lifestyle_seeding_kol", "marketing_astroturfer", "shenzhen_white_collar", "trend_chasing_student", "intercity_travel_planner"],
                "fields": {
                    "action": {"type": "str", "default": "PUBLISH"},
                    "content_id": {"type": "str"},
                    "quality_bp": {"type": "int", "min": 0, "max": 10_000},
                    "engagement_bp": {"type": "int", "min": 0, "max": 10_000},
                    "tags": {"type": "array"},
                },
            },
        },
        "decisions": {
            "media_feed_decision": {
                "decision_id": "media_feed_decision",
                "roles": all_roles,
                "cognitive_mode": "rule_based",
                "observation_view": "default",
                "allowed_intents": ["request_feed", "publish"],
                "priority": 10,
                "enabled": True,
            }
        },
        "constraints": {
            "hard": [
                {
                    "id": "valid_attention_budget",
                    "kind": "hard",
                    "scope": "item",
                    "intent_types": ["request_feed"],
                    "expr": "intent.attention_budget_k >= 1 and intent.attention_budget_k <= 12",
                    "on_violation": "reject",
                    "message": "Per-user attention budget K_i must lie in [1, 12].",
                }
            ]
        },
        "institutions": {
            "xiaohongshu_feed_ranker": {
                "institution_id": "xiaohongshu_feed_ranker",
                "version": 1,
                "phase": "resolve",
                "priority": 10,
                "kernel": "std.rank.feed_exposure@1",
                "intent_types": ["request_feed", "publish"],
                "input_intents": ["request_feed", "publish"],
                "staleness_class": "DYNAMIC_TIGHTEN",
                "params": {
                    "w_quality": w_quality,
                    "w_engagement": w_engagement,
                    "w_tag": w_tag,
                    "w_explore": w_explore,
                    "tier1_threshold_bp": 2200,
                    "tier2_threshold_bp": 5000,
                    "viral_threshold_bp": 7200,
                    "viral_pool_limit": 8,
                    "creator_diversity_cap": 2,
                    "default_k": 5,
                    "allow_self_content": False,
                    "full_corpus_recall": True,
                    "graph_layer": "algo_feed_exposure",
                },
            }
        },
        "events": [],
        "settlement": {
            "mode": "double_entry_strict",
            "clearing_order": ["xiaohongshu_feed_ranker"],
            "default_escrow_account": "@escrow",
            "default_sink_account": "@sink",
            "default_treasury_account": "@treasury",
            "fail_on_invariant_violation": True,
            "atomic": True,
        },
        "invariants": [
            {"invariant_id": "inv_currency_balanced", "kind": "balanced_journal", "asset": "currency_cents", "severity": "fatal"},
            {"invariant_id": "inv_currency_nonneg", "kind": "nonnegative", "resource": "currency_cents", "asset": "currency_cents", "severity": "fatal"},
        ],
        "evaluation": {
            "metrics": [
                {"metric_id": "viral_pool_count", "name": "viral_pool_count", "expr": "len(public.viral_pool)"},
                {"metric_id": "exposure_count", "name": "exposure_count", "expr": "len(public.exposures)"},
            ]
        },
    }


def _build_collective_governance_spec(params: dict[str, Any], prompt: str) -> dict[str, Any]:
    effective_n = int(params["effective_population_size"])
    requested_n = int(params["population_size"])
    total_ticks = int(params["total_ticks"])
    referendum_tick = int(params.get("event_day", 1))
    quorum_bp = int(params.get("quorum_bp", 5000))
    threshold_bp = int(params.get("threshold_bp", 5500))
    abstention_mode = str(params.get("abstention_mode", "exclude_from_denom"))
    carrying_capacity = int(params.get("carrying_capacity", 1500))
    initial_stock = int(round(carrying_capacity * 0.8))
    root_seed = int(params["root_seed"])

    all_roles = [
        "core_maintainer",
        "lab_contributor",
        "active_contributor",
        "community_freerider",
        "arbitrage_prober",
    ]

    layers: dict[str, Any] = {
        "working_group_cliques": {
            "layer_id": "working_group_cliques",
            "generator": "cliques",
            "representation": "GROUP_MAILBOX",
            "directed": False,
            "weight_bp": 8200,
            "params": {"partition_by": "role", "group_size": 8, "clique_threshold": 12},
        },
        "committee_proposal_broadcast": {
            "layer_id": "committee_proposal_broadcast",
            "generator": "broadcast",
            "representation": "IMPLICIT_DESCRIPTOR",
            "directed": True,
            "weight_bp": 8500,
            "source_roles": ["core_maintainer"],
            "params": {"sender_roles": ["core_maintainer"]},
        },
    }
    obs_layers = ["working_group_cliques", "committee_proposal_broadcast"]
    if "connection_prob" in params:
        cp = float(params["connection_prob"])
        layers["peer_deliberation"] = {
            "layer_id": "peer_deliberation",
            "generator": "sbm_community",
            "representation": "CSR_STATIC",
            "directed": False,
            "weight_bp": 6500,
            "params": {"intra_p": cp, "inter_p": round(max(0.001, cp * 0.3), 6)},
        }
        obs_layers.append("peer_deliberation")

    return {
        "ir_version": "1.0",
        "semantic_profile": {
            "profile_id": "societyir_core_v1",
            "strict_conservation": True,
            "allow_oracle": True,
            "version": "1.0",
        },
        "metadata": {
            "world_id": f"nl_collective_governance_{root_seed}",
            "title": "NL-Compiled Ostrom Commons Governance & Quorum Referendum World",
            "description": f"Grounded AGIL-I Ostrom CPR governance world compiled from NL prompt: {prompt[:200]}",
            "domain": "I",
            "version": "1.0.0",
            "authors": ["SocietyIR NL Compiler"],
            "tags": ["nl_compiled", "domain_I", "K7", "K8", "ostrom_cpr", "collective_choice"],
            "root_seed": root_seed,
            "determinism_level": "R2_SEEDED_REEXEC",
            "fixed_point_scale": 10_000,
            "system_accounts": ["@treasury", "@sink", "@escrow", "@tax_pool", "@external_source", "@external_sink"],
            "requested_population_size": requested_n,
        },
        "types": {
            "currency_cents": {"name": "currency_cents", "kind": "fixed", "unit": "CNY_cent", "scale": 2, "min_value": 0},
            "gpu_hours": {"name": "gpu_hours", "kind": "count", "unit": "gpu_hour", "scale": 0, "min_value": 0, "max_value": carrying_capacity},
        },
        "population": {
            "mode": "exact_quota_stratified",
            "size": effective_n,
            "total_agents": effective_n,
            "roles": {
                "core_maintainer": {"role_id": "core_maintainer", "name": "Core Maintainer", "weight_bp": 1500, "is_hub": True},
                "lab_contributor": {"role_id": "lab_contributor", "name": "Volunteer Contributor", "weight_bp": 2500, "is_hub": False},
                "active_contributor": {"role_id": "active_contributor", "name": "Active Contributor", "weight_bp": 3500, "is_hub": False},
                "community_freerider": {"role_id": "community_freerider", "name": "Heavy Consumer", "weight_bp": 1500, "is_hub": False},
                "arbitrage_prober": {"role_id": "arbitrage_prober", "name": "Arbitrage Prober", "weight_bp": 1000, "is_hub": False},
            },
            "strata": [
                {"name": "core_maintainer", "role": "core_maintainer", "prefix": "gov_cm", "weight": 1500, "attributes": {"is_hub": True, "ideology": 0.8}},
                {"name": "lab_contributor", "role": "lab_contributor", "prefix": "gov_lc", "weight": 2500, "attributes": {"ideology": 0.6}},
                {"name": "active_contributor", "role": "active_contributor", "prefix": "gov_ac", "weight": 3500, "attributes": {"ideology": 0.4}},
                {"name": "community_freerider", "role": "community_freerider", "prefix": "gov_fr", "weight": 1500, "attributes": {"ideology": -0.5}},
                {"name": "arbitrage_prober", "role": "arbitrage_prober", "prefix": "gov_ap", "weight": 1000, "attributes": {"ideology": -0.7}},
            ],
            "default_ledgers": {"currency_cents": 300_000},
            "role_relations": [
                {
                    "source_role": "core_maintainer",
                    "target_role": "active_contributor",
                    "relation": "governance_proposal_broadcast",
                    "symmetric": False,
                    "layer_id": "committee_proposal_broadcast",
                    "strength_bp": 8500,
                },
                {
                    "source_role": "lab_contributor",
                    "target_role": "active_contributor",
                    "relation": "working_group_collaboration",
                    "symmetric": True,
                    "layer_id": "working_group_cliques",
                    "strength_bp": 7800,
                },
            ],
            "capitals": {
                "economic": {"name": "economic", "kind": "CONSERVED_RESOURCE", "unit": "CNY_cent"},
                "social": {"name": "social", "kind": "RELATIONAL_MEASURE", "unit": "bp"},
                "symbolic": {"name": "symbolic", "kind": "SYMBOLIC_STATUS", "unit": "bp"},
            },
            "functional_links": [
                {"source": "I", "target": "G", "medium": "influence_to_collective_rules", "agil_axis": "I", "weight_bp": 3500},
            ],
        },
        "resources": {
            "currency_cents": {
                "name": "currency_cents",
                "asset": "currency_cents",
                "kind": "CONSERVED",
                "unit": "CNY_cent",
                "scale": 2,
                "allow_negative": False,
            },
            "compute_commons_stock": {
                "name": "compute_commons_stock",
                "asset": "gpu_hours",
                "kind": "CAPACITATED",
                "unit": "gpu_hour",
                "capacity": carrying_capacity,
            },
        },
        "public_state": {
            "commons_name": "Shared_Commons_Pool",
            "cpr_stock:compute_commons": initial_stock,
            "referendum_tick": referendum_tick,
            "active_proposal": "prop_cpr_conservation_v2",
        },
        "clock": {
            "unit": "tick",
            "total_ticks": total_ticks,
            "step_minutes": 1440,
            "phases": ["activate", "observe", "decide", "admit", "resolve", "settle", "publish"],
            "max_microsteps": 16,
            "start_tick": 0,
        },
        "communication": {
            "layers": layers,
            "default_delay": 0,
            "exposure_funnel": {"default_attention_slots": 5, "wearout_threshold": 3},
        },
        "observations": {
            "default": {
                "view_id": "default",
                "roles": all_roles,
                "public_fields": ["commons_name", "cpr_stock:compute_commons", "referendum_tick", "active_proposal"],
                "self_fields": ["agent_id", "role", "ideology"],
                "ledgers": ["currency_cents"],
                "layers": obs_layers,
                "snapshot_lag": 0,
            }
        },
        "intents": {
            "cast_vote": {
                "intent_type": "cast_vote",
                "allowed_roles": all_roles,
                "fields": {
                    "proposal_id": {"type": "str"},
                    "choice": {"type": "enum", "enum": ["YES", "NO", "ABSTAIN"]},
                },
            },
            "harvest_cpr": {
                "intent_type": "harvest_cpr",
                "allowed_roles": all_roles,
                "fields": {
                    "action": {"type": "str", "default": "HARVEST"},
                    "harvest_qty": {"type": "int", "min": 0, "max": 40},
                },
            },
        },
        "decisions": {
            "commons_member_decision": {
                "decision_id": "commons_member_decision",
                "roles": all_roles,
                "cognitive_mode": "rule_based",
                "observation_view": "default",
                "allowed_intents": ["cast_vote", "harvest_cpr"],
                "priority": 10,
                "enabled": True,
            }
        },
        "constraints": {
            "hard": [
                {
                    "id": "valid_harvest_request",
                    "kind": "hard",
                    "scope": "item",
                    "intent_types": ["harvest_cpr"],
                    "expr": "intent.harvest_qty >= 0 and intent.harvest_qty <= 40",
                    "on_violation": "reject",
                    "message": "Single-tick CPR harvest request must be in [0, 40].",
                }
            ]
        },
        "institutions": {
            "governance_vote": {
                "institution_id": "governance_vote",
                "version": 1,
                "phase": "resolve",
                "priority": 10,
                "kernel": "std.vote.collective@1",
                "enacts_rule": True,
                "intent_types": ["cast_vote"],
                "input_intents": ["cast_vote"],
                "staleness_class": "STRICT_LOGICAL_BATCH",
                "params": {
                    "proposal_id": "prop_cpr_conservation_v2",
                    "abstention_mode": abstention_mode,
                    "quorum_denominator": "eligible",
                    "quorum_bp": quorum_bp,
                    "threshold_bp": threshold_bp,
                    "strict_majority": True,
                    "tie_rule": "status_quo",
                    "enact_patch": {
                        "target_kind": "institution",
                        "target_id": "cpr_compute_commons",
                        "field": "params",
                        "value": {
                            "params": {
                                "quota_per_agent": 5,
                                "monitor_prob_bp": 8500,
                                "base_fine": 1500,
                                "per_unit_fine": 600,
                            }
                        },
                    },
                },
            },
            "cpr_compute_commons": {
                "institution_id": "cpr_compute_commons",
                "version": 1,
                "phase": "resolve",
                "priority": 20,
                "depends_on": ["governance_vote"],
                "kernel": "std.flow.contagion@1",
                "intent_types": ["harvest_cpr"],
                "input_intents": ["harvest_cpr"],
                "resource_scope": ["currency_cents"],
                "staleness_class": "STRICT_CONSISTENT_OR_QUOTA",
                "params": {
                    "mode": "cpr_harvest_sanction",
                    "cpr_id": "compute_commons",
                    "cash_asset": "currency_cents",
                    "commons_pool_account": "@treasury",
                    "harvest_source_account": "@external_source",
                    "carrying_capacity": carrying_capacity,
                    "regen_rate_bp": 2200,
                    "unit_revenue": 100,
                    "quota_per_agent": 18,
                    "monitor_prob_bp": 1000,
                    "base_fine": 0,
                    "per_unit_fine": 0,
                },
            },
        },
        "events": [],
        "settlement": {
            "mode": "double_entry_strict",
            "clearing_order": ["governance_vote", "cpr_compute_commons"],
            "default_escrow_account": "@escrow",
            "default_sink_account": "@sink",
            "default_treasury_account": "@treasury",
            "fail_on_invariant_violation": True,
            "atomic": True,
        },
        "invariants": [
            {"invariant_id": "inv_currency_balanced", "kind": "balanced_journal", "asset": "currency_cents", "severity": "fatal"},
            {"invariant_id": "inv_currency_nonneg", "kind": "nonnegative", "resource": "currency_cents", "asset": "currency_cents", "severity": "fatal"},
            {
                "invariant_id": "inv_cpr_capacity",
                "kind": "capacity_bound",
                "resource": "compute_commons_stock",
                "asset": "gpu_hours",
                "max_value": carrying_capacity,
                "severity": "fatal",
            },
        ],
        "evaluation": {
            "metrics": [
                {"metric_id": "cpr_stock", "name": "cpr_stock", "expr": "public['cpr_stock:compute_commons']"},
            ]
        },
    }


def _build_labor_matching_spec(params: dict[str, Any], prompt: str) -> dict[str, Any]:
    effective_n = int(params["effective_population_size"])
    requested_n = int(params["population_size"])
    num_employers = int(params.get("num_employers", 12))
    seeker_count = max(18, effective_n - num_employers)
    total_agents = seeker_count + num_employers
    total_ticks = int(params["total_ticks"])
    minimum_wage_cent = int(params.get("minimum_wage_cent", 60_000))
    matching_method = str(params.get("matching_method", "deferred_acceptance"))
    root_seed = int(params["root_seed"])

    sectors = ("tech", "finance", "manufacturing", "services")
    employers_manifest: list[dict[str, Any]] = []
    for idx in range(1, num_employers + 1):
        eid = f"emp_{idx:02d}"
        sector = sectors[(idx - 1) % len(sectors)]
        wage = max(minimum_wage_cent + 15_000, 220_000 - (idx - 1) * 9_000)
        min_skill = max(2000, 7200 - (idx - 1) * 400)
        quality = max(60, 96 - (idx - 1) * 2)
        slots = 5
        employers_manifest.append(
            {
                "agent_id": eid,
                "role": "employer",
                "attrs": {
                    "name": f"Employer_{idx:02d}",
                    "sector": sector,
                    "job_slots": slots,
                    "offered_wage": wage,
                    "min_skill": min_skill,
                    "quality": quality,
                    "side": "RECEIVER",
                },
                "balances": {"cash": 50_000_000},
            }
        )

    referral_layer: dict[str, Any]
    if "connection_prob" in params:
        cp = float(params["connection_prob"])
        referral_layer = {
            "layer_id": "referral_network",
            "generator": "sbm_community",
            "representation": "CSR_STATIC",
            "directed": False,
            "p_deliver_bp": 9000,
            "delay_ticks": 0,
            "weight_bp": 6500,
            "params": {"intra_p": cp, "inter_p": round(max(0.001, cp * 0.25), 6)},
        }
    else:
        referral_layer = {
            "layer_id": "referral_network",
            "generator": "watts_strogatz_small_world",
            "representation": "CSR_STATIC",
            "directed": False,
            "p_deliver_bp": 9000,
            "delay_ticks": 0,
            "weight_bp": 6500,
            "params": {"k": 6, "beta": 0.15},
        }

    return {
        "ir_version": "1.0",
        "semantic_profile": {
            "profile_id": "societyir.strict_conservation.v1",
            "strict_conservation": True,
            "allow_oracle": True,
            "version": "1.0",
        },
        "metadata": {
            "world_id": f"nl_labor_matching_{root_seed}",
            "title": "NL-Compiled Two-Sided Labor Market Bilateral Matching World",
            "description": f"Grounded AGIL-A/I Gale-Shapley bilateral matching world compiled from NL prompt: {prompt[:200]}",
            "domain": "A",
            "version": "1.0.0",
            "authors": ["SocietyIR NL Compiler"],
            "tags": ["nl_compiled", "labor_market", "matching", "K5", "gale_shapley"],
            "root_seed": root_seed,
            "determinism_level": "R2_SEEDED_REEXEC",
            "fixed_point_scale": {"cash": 2},
            "system_accounts": ["@treasury", "@escrow", "@sink"],
            "requested_population_size": requested_n,
        },
        "types": {
            "cash": {"name": "cash", "kind": "fixed", "unit": "CNY_cent", "scale": 2, "min_value": 0},
            "bp": {"name": "bp", "kind": "bp", "unit": "bp", "scale": 0},
        },
        "population": {
            "mode": "exact_quota_stratified",
            "total_agents": total_agents,
            "roles": {
                "job_seeker": {"role_id": "job_seeker", "name": "Job Seeker", "weight_bp": 8500},
                "employer": {"role_id": "employer", "name": "Hiring Employer", "weight_bp": 1500, "is_hub": True},
            },
            "cohorts": [
                {
                    "mode": "exact_quota_stratified",
                    "size": seeker_count,
                    "total_agents": seeker_count,
                    "strata": [
                        {"name": "high_skill", "role": "job_seeker", "prefix": "js_hi", "weight": 2500, "attributes": {"skill_tier": "high", "education_level": 3, "side": "PROPOSER"}},
                        {"name": "mid_skill", "role": "job_seeker", "prefix": "js_md", "weight": 4500, "attributes": {"skill_tier": "mid", "education_level": 2, "side": "PROPOSER"}},
                        {"name": "entry_skill", "role": "job_seeker", "prefix": "js_lo", "weight": 3000, "attributes": {"skill_tier": "entry", "education_level": 1, "side": "PROPOSER"}},
                    ],
                    "attribute_dag": [
                        {
                            "name": "skill",
                            "parent": "skill_tier",
                            "kind": "uniform_int",
                            "min": 2000,
                            "max": 9800,
                            "by_parent": {
                                "high": {"kind": "uniform_int", "min": 7400, "max": 9800},
                                "mid": {"kind": "uniform_int", "min": 4600, "max": 7300},
                                "entry": {"kind": "uniform_int", "min": 2000, "max": 4500},
                            },
                        },
                        {
                            "name": "reservation_wage",
                            "parent": "skill_tier",
                            "kind": "uniform_int",
                            "min": minimum_wage_cent,
                            "max": max(minimum_wage_cent + 120_000, 185_000),
                            "by_parent": {
                                "high": {"kind": "uniform_int", "min": max(minimum_wage_cent + 60_000, 135_000), "max": max(minimum_wage_cent + 120_000, 185_000)},
                                "mid": {"kind": "uniform_int", "min": max(minimum_wage_cent + 20_000, 88_000), "max": max(minimum_wage_cent + 70_000, 130_000)},
                                "entry": {"kind": "uniform_int", "min": minimum_wage_cent, "max": max(minimum_wage_cent + 25_000, 85_000)},
                            },
                        },
                        {
                            "name": "sector",
                            "kind": "categorical",
                            "choices": ["tech", "finance", "manufacturing", "services"],
                            "weights": [0.25, 0.2, 0.3, 0.25],
                        },
                        {"name": "cash_init", "kind": "uniform_int", "min": 100_000, "max": 400_000},
                    ],
                    "ledger_mapping": {"cash_init": "cash"},
                },
                {"mode": "explicit_manifest", "entities": employers_manifest},
            ],
        },
        "resources": {
            "cash": {"name": "cash", "asset": "cash", "kind": "CONSERVED", "unit": "CNY_cent", "scale": 2, "allow_negative": False},
        },
        "public_state": {
            "market_id": "regional_labor_market",
            "minimum_wage_cent": minimum_wage_cent,
            "clearing_cycle": "monthly",
        },
        "clock": {
            "unit": "hiring_cycle",
            "total_ticks": total_ticks,
            "phases": ["activate", "observe", "decide", "admit", "resolve", "settle", "publish"],
            "max_microsteps": 8,
            "start_tick": 0,
        },
        "communication": {
            "layers": {
                "job_board_broadcast": {
                    "layer_id": "job_board_broadcast",
                    "generator": "broadcast",
                    "representation": "IMPLICIT_DESCRIPTOR",
                    "directed": True,
                    "source_roles": ["employer"],
                    "target_roles": ["job_seeker"],
                    "p_deliver_bp": 10_000,
                    "delay_ticks": 0,
                    "weight_bp": 8000,
                },
                "referral_network": referral_layer,
            }
        },
        "observations": {
            "job_seeker": {
                "view_id": "job_seeker",
                "role": "job_seeker",
                "public_fields": ["market_id", "minimum_wage_cent"],
                "self_fields": ["skill", "education_level", "reservation_wage", "sector", "side"],
                "ledgers": ["cash"],
                "layers": ["job_board_broadcast", "referral_network"],
                "public_directory_roles": {"employer": ["offered_wage", "job_slots", "min_skill", "sector", "quality"]},
            },
            "employer": {
                "view_id": "employer",
                "role": "employer",
                "public_fields": ["market_id", "minimum_wage_cent"],
                "self_fields": ["name", "sector", "job_slots", "offered_wage", "min_skill", "quality", "side"],
                "ledgers": ["cash"],
                "layers": ["job_board_broadcast"],
                "public_directory_roles": {"job_seeker": ["skill", "education_level", "sector"]},
            },
        },
        "intents": {
            "submit_preferences": {
                "intent_type": "submit_preferences",
                "allowed_roles": ["job_seeker", "employer"],
                "fields": {
                    "side": {"type": "enum", "enum": ["PROPOSER", "RECEIVER"], "required": True},
                    "preferences": {"type": "array", "required": True},
                    "capacity": {"type": "int", "min": 0, "required": False},
                    "wage": {"type": "fixed", "unit": "CNY_cent", "min": 0, "required": False},
                },
            }
        },
        "decisions": {
            "job_seeker_ranking": {
                "decision_id": "job_seeker_ranking",
                "role": "job_seeker",
                "cognitive_mode": "rule_based",
                "observation_view": "job_seeker",
                "allowed_intents": ["submit_preferences"],
                "policy_binding": {
                    "domain": "bilateral_matching",
                    "side": "PROPOSER",
                    "max_rank": num_employers,
                    "sector_bonus": 15_000.0,
                    "attribute_weights": {"offered_wage": 1.0, "quality": 250.0},
                },
            },
            "employer_ranking": {
                "decision_id": "employer_ranking",
                "role": "employer",
                "cognitive_mode": "rule_based",
                "observation_view": "employer",
                "allowed_intents": ["submit_preferences"],
                "policy_binding": {
                    "domain": "bilateral_matching",
                    "side": "RECEIVER",
                    "max_rank": seeker_count,
                    "sector_bonus": 900.0,
                    "attribute_weights": {"skill": 1.0, "education_level": 600.0},
                },
            },
        },
        "institutions": {
            "labor_clearinghouse": {
                "institution_id": "labor_clearinghouse",
                "version": 1,
                "kernel": "std.match.bilateral@1",
                "intent_types": ["submit_preferences"],
                "resource_scope": ["cash"],
                "params": {
                    "market_id": "regional_labor_market",
                    "method": matching_method,
                    "cash_asset": "cash",
                    "settle_contracts": True,
                    "payer_side": "RECEIVER",
                },
            }
        },
        "events": [],
        "settlement": {
            "mode": "double_entry_strict",
            "clearing_order": ["labor_clearinghouse"],
            "default_escrow_account": "@escrow",
            "default_treasury_account": "@treasury",
            "fail_on_invariant_violation": True,
            "atomic": True,
        },
        "invariants": [
            {"invariant_id": "inv_cash_balanced", "kind": "balanced_journal", "asset": "cash", "severity": "fatal"},
            {"invariant_id": "inv_cash_nonneg", "kind": "nonnegative", "resource": "cash", "asset": "cash", "severity": "fatal"},
        ],
        "evaluation": {
            "metrics": [
                {"metric_id": "minimum_wage_cent", "name": "minimum_wage_cent", "expr": "public.minimum_wage_cent"},
            ]
        },
    }


def _build_opinion_contagion_spec(params: dict[str, Any], prompt: str) -> dict[str, Any]:
    effective_n = int(params["effective_population_size"])
    requested_n = int(params["population_size"])
    total_ticks = int(params["total_ticks"])
    debunk_tick = int(params.get("event_day", 3))
    frac_thresh_bp = int(params.get("frac_thresh_bp", 2600))
    abs_thresh = int(params.get("abs_thresh", 2))
    conn_prob = float(params.get("connection_prob", 0.14))
    inter_p = round(max(0.002, conn_prob * 0.2), 6)
    root_seed = int(params["root_seed"])

    return {
        "ir_version": "1.0",
        "semantic_profile": {
            "profile_id": "societyir_core_v1",
            "strict_conservation": True,
            "allow_oracle": True,
            "version": "1.0",
        },
        "metadata": {
            "world_id": f"nl_opinion_contagion_{root_seed}",
            "title": "NL-Compiled Opinion & Complex Contagion Rumor vs Official Debunk World",
            "description": f"Grounded AGIL-L/G complex contagion benchmark compiled from NL prompt: {prompt[:200]}",
            "domain": "L/G",
            "version": "1.0.0",
            "authors": ["SocietyIR NL Compiler"],
            "tags": ["nl_compiled", "domain_L", "K8", "complex_contagion", "watts_strogatz", "debunk"],
            "root_seed": root_seed,
            "determinism_level": "R2_SEEDED_REEXEC",
            "fixed_point_scale": 10_000,
            "system_accounts": ["@treasury", "@sink", "@escrow", "@tax_pool", "@external_source", "@external_sink"],
            "requested_population_size": requested_n,
        },
        "types": {
            "attention_tokens": {"name": "attention_tokens", "kind": "count", "unit": "token", "scale": 0, "min_value": 0},
            "basis_points": {"name": "basis_points", "kind": "bp", "unit": "bp", "scale": 4, "min_value": 0, "max_value": 10_000},
            "debunk_reach_count": {"name": "debunk_reach_count", "kind": "count", "unit": "citizen", "scale": 0, "min_value": 0},
        },
        "population": {
            "mode": "exact_quota_stratified",
            "generator": "exact_quota_stratified",
            "size": effective_n,
            "total_agents": effective_n,
            "total": effective_n,
            "seed": root_seed,
            "roles": {
                "low_trust_conformist": {"role_id": "low_trust_conformist", "name": "Low-Trust High-Conformity Citizen", "weight_bp": 3400, "is_hub": False},
                "medium_trust_moderate": {"role_id": "medium_trust_moderate", "name": "Medium-Trust Moderate Citizen", "weight_bp": 3400, "is_hub": False},
                "high_trust_skeptic": {"role_id": "high_trust_skeptic", "name": "High-Trust Analytic Skeptic", "weight_bp": 3000, "is_hub": False},
                "official_media": {"role_id": "official_media", "name": "Authoritative Official Media Hub", "weight_bp": 200, "is_hub": True},
            },
            "strata": [
                {
                    "name": "low_trust_conformist",
                    "role": "low_trust_conformist",
                    "prefix": "citizen_lt",
                    "weight": 3400,
                    "attributes": {
                        "authority_trust_bp": 2200,
                        "conformity_bp": 8200,
                        "frac_thresh_bp": max(1000, frac_thresh_bp - 600),
                        "abs_thresh": abs_thresh,
                        "rumor_believed": False,
                    },
                },
                {
                    "name": "medium_trust_moderate",
                    "role": "medium_trust_moderate",
                    "prefix": "citizen_mt",
                    "weight": 3400,
                    "attributes": {
                        "authority_trust_bp": 5500,
                        "conformity_bp": 5500,
                        "frac_thresh_bp": frac_thresh_bp,
                        "abs_thresh": abs_thresh,
                        "rumor_believed": False,
                    },
                },
                {
                    "name": "high_trust_skeptic",
                    "role": "high_trust_skeptic",
                    "prefix": "citizen_ht",
                    "weight": 3000,
                    "attributes": {
                        "authority_trust_bp": 8400,
                        "conformity_bp": 3200,
                        "frac_thresh_bp": min(9500, frac_thresh_bp + 800),
                        "abs_thresh": abs_thresh + 1,
                        "rumor_believed": False,
                    },
                },
                {
                    "name": "official_media",
                    "role": "official_media",
                    "prefix": "media_auth",
                    "weight": 200,
                    "attributes": {
                        "is_hub": True,
                        "authority_trust_bp": 9800,
                        "conformity_bp": 1000,
                        "frac_thresh_bp": 10_000,
                        "abs_thresh": 99,
                        "rumor_believed": False,
                    },
                },
            ],
            "default_ledgers": {"attention_tokens": 100},
            "role_relations": [
                {
                    "source_role": "official_media",
                    "target_role": "high_trust_skeptic",
                    "relation": "authoritative_debunk_channel",
                    "symmetric": False,
                    "layer_id": "official_media_broadcast",
                    "strength_bp": 9200,
                },
                {
                    "source_role": "low_trust_conformist",
                    "target_role": "medium_trust_moderate",
                    "relation": "small_world_peer_tie",
                    "symmetric": True,
                    "layer_id": "small_world_peers",
                    "strength_bp": 7500,
                },
            ],
        },
        "resources": {
            "attention_tokens": {"name": "attention_tokens", "asset": "attention_tokens", "kind": "CONSERVED", "unit": "token", "allow_negative": False},
            "debunk_reach": {"name": "debunk_reach", "asset": "debunk_reach_count", "kind": "MONOTONIC_COUNTER", "unit": "citizen"},
        },
        "public_state": {
            "rumor_topic": "unverified_public_alarm",
            "rumor_seeded": False,
            "rumor_seed_tick": 1,
            "official_debunk_active": False,
            "debunk_broadcast_tick": debunk_tick,
        },
        "clock": {
            "unit": "tick",
            "total_ticks": total_ticks,
            "step_minutes": 30,
            "phases": ["activate", "observe", "decide", "admit", "resolve", "settle", "publish"],
            "max_microsteps": 16,
            "start_tick": 0,
        },
        "communication": {
            "layers": {
                "small_world_peers": {
                    "layer_id": "small_world_peers",
                    "generator": "watts_strogatz_small_world",
                    "representation": "CSR_STATIC",
                    "directed": False,
                    "weight_bp": 7500,
                    "params": {"k": 6, "beta": 0.1},
                },
                "interest_communities": {
                    "layer_id": "interest_communities",
                    "generator": "sbm_community",
                    "representation": "CSR_STATIC",
                    "directed": False,
                    "weight_bp": 6000,
                    "params": {"intra_p": conn_prob, "inter_p": inter_p},
                },
                "official_media_broadcast": {
                    "layer_id": "official_media_broadcast",
                    "generator": "broadcast",
                    "representation": "IMPLICIT_DESCRIPTOR",
                    "directed": True,
                    "weight_bp": 9000,
                    "source_roles": ["official_media"],
                    "params": {"sender_roles": ["official_media"]},
                },
            },
            "default_delay": 0,
            "exposure_funnel": {"default_attention_slots": 6, "wearout_threshold": 3},
        },
        "observations": {
            "default": {
                "view_id": "default",
                "roles": ["low_trust_conformist", "medium_trust_moderate", "high_trust_skeptic", "official_media"],
                "public_fields": ["rumor_topic", "rumor_seeded", "official_debunk_active", "debunk_broadcast_tick"],
                "self_fields": ["agent_id", "role", "authority_trust_bp", "conformity_bp", "frac_thresh_bp", "abs_thresh", "rumor_believed"],
                "ledgers": ["attention_tokens"],
                "layers": ["small_world_peers", "interest_communities", "official_media_broadcast"],
                "snapshot_lag": 0,
            }
        },
        "intents": {
            "observe_signal": {
                "intent_type": "observe_signal",
                "allowed_roles": ["low_trust_conformist", "medium_trust_moderate", "high_trust_skeptic"],
                "fields": {
                    "action": {"type": "str", "default": "OBSERVE_SIGNAL"},
                    "rumor_believed": {"type": "bool", "default": False},
                },
            },
            "broadcast_debunk": {
                "intent_type": "broadcast_debunk",
                "allowed_roles": ["official_media"],
                "fields": {
                    "action": {"type": "str", "default": "OBSERVE_DEBUNK"},
                    "debunk_active": {"type": "bool", "default": False},
                },
            },
        },
        "decisions": {
            "citizen_contagion_decision": {
                "decision_id": "citizen_contagion_decision",
                "roles": ["low_trust_conformist", "medium_trust_moderate", "high_trust_skeptic"],
                "cognitive_mode": "rule_based",
                "observation_view": "default",
                "allowed_intents": ["observe_signal"],
                "priority": 10,
                "enabled": True,
            },
            "official_media_decision": {
                "decision_id": "official_media_decision",
                "roles": ["official_media"],
                "cognitive_mode": "rule_based",
                "observation_view": "default",
                "allowed_intents": ["broadcast_debunk"],
                "priority": 5,
                "enabled": True,
            },
        },
        "constraints": {
            "hard": [
                {
                    "id": "valid_tick_nonneg",
                    "kind": "hard",
                    "scope": "batch",
                    "expr": "tick >= 0",
                    "on_violation": "reject",
                    "message": "Logical tick must be non-negative.",
                }
            ]
        },
        "institutions": {
            "rumor_complex_contagion": {
                "institution_id": "rumor_complex_contagion",
                "version": 1,
                "phase": "resolve",
                "priority": 10,
                "kernel": "std.flow.contagion@1",
                "intent_types": ["observe_signal", "broadcast_debunk"],
                "input_intents": ["observe_signal", "broadcast_debunk"],
                "staleness_class": "DYNAMIC_TIGHTEN",
                "params": {
                    "mode": "complex_contagion",
                    "contagion_mode": "complex",
                    "rule": "AND",
                    "state_field": "rumor_believed",
                    "default_frac_thresh_bp": frac_thresh_bp,
                    "default_abs_thresh": abs_thresh,
                    "graph_layer": "small_world_peers",
                },
            }
        },
        "events": [
            {
                "event_id": "ev_rumor_seed_tick1",
                "kind": "emit",
                "topic": "exogenous_emit",
                "tick": 1,
                "phase": 0,
                "payload": {
                    "public_state": {"rumor_seeded": True, "rumor_seed_tick": 1},
                    "agent_patch": {
                        "citizen_lt_0000": {"rumor_believed": True},
                        "citizen_lt_0001": {"rumor_believed": True},
                    },
                },
            },
            {
                "event_id": f"ev_official_debunk_tick{debunk_tick}",
                "kind": "emit",
                "topic": "broadcast",
                "tick": debunk_tick,
                "target_phase": 1,
                "payload": {
                    "sender_id": "media_auth_0000",
                    "layer_id": "official_media_broadcast",
                    "msg_topic": "official_debunk",
                    "stance_bp": -8500,
                    "urgency_bp": 9500,
                    "public_state": {"official_debunk_active": True},
                },
            },
        ],
        "settlement": {
            "mode": "double_entry_strict",
            "clearing_order": ["rumor_complex_contagion"],
            "default_escrow_account": "@escrow",
            "default_sink_account": "@sink",
            "default_treasury_account": "@treasury",
            "fail_on_invariant_violation": True,
            "atomic": True,
        },
        "invariants": [
            {"invariant_id": "inv_attention_balanced", "kind": "balanced_journal", "asset": "attention_tokens", "severity": "fatal"},
            {"invariant_id": "inv_attention_nonneg", "kind": "nonnegative", "resource": "attention_tokens", "asset": "attention_tokens", "severity": "fatal"},
        ],
        "evaluation": {
            "metrics": [
                {"metric_id": "debunk_active", "name": "debunk_active", "expr": "1 if public.official_debunk_active else 0"},
            ]
        },
    }


_ARCHETYPE_BUILDERS: dict[str, Callable[[dict[str, Any], str], dict[str, Any]]] = {
    "stock_exchange": _build_stock_exchange_spec,
    "medical_insurance": _build_medical_insurance_spec,
    "xiaohongshu_media": _build_xiaohongshu_media_spec,
    "collective_governance": _build_collective_governance_spec,
    "labor_matching": _build_labor_matching_spec,
    "opinion_contagion": _build_opinion_contagion_spec,
}


def build_grounded_spec(
    archetype: str,
    extracted_params: dict[str, Any],
    prompt: str = "",
) -> dict[str, Any]:
    """Deterministically lower an archetype + extracted parameters into SocietyIR v1.0 JSON."""
    builder = _ARCHETYPE_BUILDERS.get(archetype)
    if builder is None:
        raise ValueError(
            f"Unsupported domain archetype '{archetype}'. Supported: {SUPPORTED_ARCHETYPES}"
        )
    return builder(extracted_params, prompt)


# ---------------------------------------------------------------------------
# Static + Dynamic Verification Gate
# ---------------------------------------------------------------------------


def verify_and_dry_run(
    spec: dict[str, Any],
    dry_run_ticks: int = 3,
) -> tuple[CompiledWorld, str]:
    """Run the full 8-stage static compiler AND a real multi-tick ReferenceEngine smoke test.

    Guarantees:
    1. Stage 1-8 static verification via ``compile_world(spec)`` (Draft 2020-12
       JSON Schema, Reference Resolution, Hygienic Macro Desugaring, Dimensional
       Unit Typechecking, Compiler-Inferred Effects & Capabilities, Resource
       Write-Skew Conflict Detection, Tarjan Causal Cycle Audit, Automatic
       Obligation Attachment, RFC 8785 JCS SHA-256 Digest).
    2. Real ``dry_run_ticks``-tick execution on ``ReferenceEngine`` with
       ``fail_fast_invariants=True`` verifying **0 invariant violations**.

    Returns:
        ``(compiled_world, dry_run_merkle_root)``

    Raises:
        CompileError: On any static compilation error.
        InvariantViolationError: If any runtime conservation/assert invariant fails.
    """
    if not isinstance(dry_run_ticks, int) or isinstance(dry_run_ticks, bool) or dry_run_ticks < 0:
        raise ValueError(f"dry_run_ticks must be a non-negative integer, got {dry_run_ticks!r}")

    # Full 8-stage static verification
    compiled_world = compile_world(spec)

    # Real dynamic smoke simulation on ReferenceEngine
    engine = ReferenceEngine(
        compiled_world,
        fail_fast_invariants=True,
        save_fork_states=False,
    )
    sim_result = engine.run(dry_run_ticks)
    if sim_result.invariant_violations:
        raise InvariantViolationError(dry_run_ticks, sim_result.invariant_violations)

    return compiled_world, sim_result.merkle_root


# ---------------------------------------------------------------------------
# Main Entrypoint: NL-to-SocietyIR Compiler & Pluggable LLM Repair Loop
# ---------------------------------------------------------------------------


def _format_repair_feedback(attempt: CompilationAttempt) -> str:
    """Format a pinpoint structured diagnostic message for the next LLM repair round."""
    lines = [
        f"SocietyIR verification gate rejected attempt {attempt.attempt_idx}:",
        f"error_code: {attempt.error_code}",
        f"error_path: {attempt.error_path}",
        f"error_message: {attempt.error_message}",
    ]
    if attempt.invariant_violations:
        lines.append("invariant_violations: " + "; ".join(attempt.invariant_violations))
    lines.append(
        "Please fix this exact violation and return a complete, schema-valid SocietyIR v1.0 JSON dict."
    )
    return "\n".join(lines)


def _evaluate_candidate(
    attempt_idx: int,
    raw_candidate: Any,
    dry_run_ticks: int,
) -> tuple[CompilationAttempt, CompiledWorld | None, str | None]:
    """Run static compilation + dynamic dry-run on one candidate spec safely."""
    spec_obj: Any = raw_candidate
    if isinstance(spec_obj, str):
        try:
            spec_obj = json.loads(spec_obj)
        except json.JSONDecodeError as exc:
            attempt = CompilationAttempt(
                attempt_idx=attempt_idx,
                raw_spec={},
                compiled_ok=False,
                error_code="SCHEMA_VALIDATION_ERROR",
                error_path="$",
                error_message=f"Candidate output is not valid JSON: {exc}",
                dry_run_ok=False,
                invariant_violations=(),
            )
            return attempt, None, None

    if not isinstance(spec_obj, dict):
        attempt = CompilationAttempt(
            attempt_idx=attempt_idx,
            raw_spec={},
            compiled_ok=False,
            error_code="SCHEMA_VALIDATION_ERROR",
            error_path="$",
            error_message=f"Candidate SocietyIR spec must be a dict, got {type(spec_obj).__name__}.",
            dry_run_ok=False,
            invariant_violations=(),
        )
        return attempt, None, None

    raw_snapshot = copy.deepcopy(spec_obj)

    # Stage 1-8 Static Compilation
    try:
        compiled_world = compile_world(spec_obj)
    except CompileError as exc:
        attempt = CompilationAttempt(
            attempt_idx=attempt_idx,
            raw_spec=raw_snapshot,
            compiled_ok=False,
            error_code=exc.code,
            error_path=exc.path,
            error_message=exc.message,
            dry_run_ok=False,
            invariant_violations=(),
        )
        return attempt, None, None

    # Dynamic Smoke Simulation
    try:
        engine = ReferenceEngine(
            compiled_world,
            fail_fast_invariants=True,
            save_fork_states=False,
        )
        sim_result = engine.run(dry_run_ticks)
        if sim_result.invariant_violations:
            raise InvariantViolationError(dry_run_ticks, sim_result.invariant_violations)
    except InvariantViolationError as exc:
        attempt = CompilationAttempt(
            attempt_idx=attempt_idx,
            raw_spec=raw_snapshot,
            compiled_ok=True,
            error_code="INVARIANT_VIOLATION",
            error_path=f"$.runtime.tick[{exc.tick}]",
            error_message=str(exc),
            dry_run_ok=False,
            invariant_violations=tuple(exc.violations),
        )
        return attempt, None, None
    except Exception as exc:
        attempt = CompilationAttempt(
            attempt_idx=attempt_idx,
            raw_spec=raw_snapshot,
            compiled_ok=True,
            error_code="DRY_RUN_ERROR",
            error_path="$.runtime",
            error_message=f"{type(exc).__name__}: {exc}",
            dry_run_ok=False,
            invariant_violations=(f"{type(exc).__name__}: {exc}",),
        )
        return attempt, None, None

    attempt = CompilationAttempt(
        attempt_idx=attempt_idx,
        raw_spec=raw_snapshot,
        compiled_ok=True,
        error_code=None,
        error_path=None,
        error_message=None,
        dry_run_ok=True,
        invariant_violations=(),
    )
    return attempt, compiled_world, sim_result.merkle_root


def compile_from_nl(
    prompt: str,
    llm_callable: Callable[[str, str], dict[str, Any]] | None = None,
    max_repair_rounds: int = 3,
    dry_run_ticks: int = 3,
) -> NLCompileResult:
    """Compile a natural-language experiment prompt into a verified SocietyIR v1.0 world.

    Modes:
    - **Offline Grounded Lowering** (``llm_callable is None``): Extracts domain
      archetype & institutional parameters directly from Chinese or English text,
      lowers to a complete schema-valid SocietyIR v1.0 JSON targeting real K1..K8
      kernels / L1 macros, and verifies via ``verify_and_dry_run``.
    - **Pluggable LLM Compile-Verify-Repair Loop** (``llm_callable is not None``):
      Invokes ``llm_callable(prompt, feedback_from_prev_error)`` for up to
      ``max_repair_rounds`` attempts, passing exact structured diagnostics
      ``(error_code, error_path, error_message)`` back on any static or dynamic
      verification failure until a candidate passes clean with 0 invariant violations.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty natural-language string")
    if not isinstance(max_repair_rounds, int) or isinstance(max_repair_rounds, bool) or max_repair_rounds < 1:
        raise ValueError(f"max_repair_rounds must be an integer >= 1, got {max_repair_rounds!r}")
    if not isinstance(dry_run_ticks, int) or isinstance(dry_run_ticks, bool) or dry_run_ticks < 0:
        raise ValueError(f"dry_run_ticks must be an integer >= 0, got {dry_run_ticks!r}")

    archetype, extracted_params = extract_nl_parameters(prompt)

    if llm_callable is None:
        raw_spec = build_grounded_spec(archetype, extracted_params, prompt)
        attempt, compiled_world, merkle_root = _evaluate_candidate(1, raw_spec, dry_run_ticks)
        return NLCompileResult(
            prompt=prompt,
            domain_archetype=archetype,
            compiled_world=compiled_world,
            attempts=(attempt,),
            verified_dry_run=attempt.compiled_ok and attempt.dry_run_ok,
            dry_run_merkle_root=merkle_root,
            extracted_params=extracted_params,
        )

    attempts: list[CompilationAttempt] = []
    feedback = ""
    for attempt_idx in range(1, max_repair_rounds + 1):
        candidate_spec = llm_callable(prompt, feedback)
        attempt, compiled_world, merkle_root = _evaluate_candidate(
            attempt_idx, candidate_spec, dry_run_ticks
        )
        attempts.append(attempt)
        if attempt.compiled_ok and attempt.dry_run_ok and compiled_world is not None:
            return NLCompileResult(
                prompt=prompt,
                domain_archetype=archetype,
                compiled_world=compiled_world,
                attempts=tuple(attempts),
                verified_dry_run=True,
                dry_run_merkle_root=merkle_root,
                extracted_params=extracted_params,
            )
        feedback = _format_repair_feedback(attempt)

    return NLCompileResult(
        prompt=prompt,
        domain_archetype=archetype,
        compiled_world=None,
        attempts=tuple(attempts),
        verified_dry_run=False,
        dry_run_merkle_root=None,
        extracted_params=extracted_params,
    )


__all__ = [
    "CompilationAttempt",
    "DEFAULT_DRY_RUN_POPULATION_CAP",
    "NLCompileResult",
    "SUPPORTED_ARCHETYPES",
    "build_grounded_spec",
    "classify_domain_archetype",
    "compile_from_nl",
    "extract_nl_parameters",
    "verify_and_dry_run",
]
