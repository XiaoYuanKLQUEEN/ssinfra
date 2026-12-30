"""Natural-Language-to-SocietyIR Auto-Compiler for Zero-JSON Experiment Authoring.

Translates free-form Chinese/English experiment descriptions (`nl_prompt`) AND
per-field natural-language inputs (`nl_fields`) directly into schema-validated
SocietyIR v1.3 / v1.2 / v1.0 JSON specifications without requiring researchers
to edit raw JSON. Never injects fake ``cash`` into zero-asset social worlds.

Public API:
  - ``compile_nl_to_societyir(payload: dict) -> dict``
  - ``translate_nl_field_value(field_path: str, nl_text: str) -> dict``
"""

from __future__ import annotations

import copy
import hashlib
import re
from typing import Any, Mapping

from societyir.benchmarks import BENCHMARKS_DIR, load_benchmark_spec
from societyir.compiler.nl_compiler import (
    _NUMBER_TOKEN_PATTERN,
    _parse_number_token,
    compile_from_nl,
)
from societyir.compiler.validator import compile_world
from societyir.schema.hierarchical_catalog import CHART_CATALOG

# ---------------------------------------------------------------------------
# Domain Routing Keywords
# ---------------------------------------------------------------------------

_MACRO_KEYWORDS: tuple[str, ...] = (
    "加息",
    "降息",
    "央行",
    "人行",
    "基准利率",
    "政策利率",
    "利率",
    "宏观",
    "个税",
    "个人所得税",
    "消费税",
    "增值税",
    "企业所得税",
    "通胀",
    "通货膨胀",
    "gdp",
    "wonderecon",
    "bp",
    "基点",
    "普通家庭",
    "商业银行",
    "必需品",
    "奢侈品",
    "财政",
    "货币政策",
    "rate hike",
    "rate cut",
    "interest rate",
    "policy rate",
    "central bank",
    "pboc",
    "macro",
    "inflation",
    "pit",
    "vat",
    "cit",
    "households",
    "monetary",
    "fiscal",
    "basis point",
)

_NON_MACRO_DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "medical_insurance": (
        "医院",
        "门诊",
        "医保",
        "患者",
        "就医",
        "看病",
        "分级诊疗",
        "排队分流",
        "报销",
        "三甲",
        "诊所",
        "hospital",
        "clinic",
        "patient",
        "medical",
        "healthcare",
        "triage",
        "reimbursement",
        "copay",
    ),
    "xiaohongshu_media": (
        "小红书",
        "微博",
        "种草",
        "信息流",
        "算法推荐",
        "博主",
        "笔记",
        "爆款",
        "流量池",
        "社交平台",
        "xiaohongshu",
        "social media",
        "algo feed",
        "feed ranking",
        "influencer",
        "kol",
    ),
    "collective_governance": (
        "公地",
        "奥斯特罗姆",
        "公投",
        "算力池",
        "集体治理",
        "开源治理",
        "搭便车",
        "罚金",
        "commons",
        "ostrom",
        "governance",
        "referendum",
        "collective action",
        "sanctions",
    ),
    "labor_matching": (
        "租房",
        "双边匹配",
        "求职匹配",
        "招聘匹配",
        "stable matching",
        "deferred acceptance",
        "housing match",
    ),
    "opinion_contagion": (
        "谣言",
        "辟谣",
        "舆情",
        "观点传播",
        "复杂传染",
        "rumor",
        "debunk",
        "misinformation",
        "opinion contagion",
    ),
}

_ZERO_ASSET_DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "epidemic_npi": (
        "疫情",
        "传染病",
        "疫苗",
        "疫苗犹豫",
        "口罩",
        "防疫",
        "隔离",
        "公卫",
        "epidemic",
        "pandemic",
        "vaccine",
        "hesitancy",
        "npi",
        "mask",
    ),
    "academic_review": (
        "同行评审",
        "审稿",
        "论文评审",
        "学术跟风",
        "研究热点",
        "学术评审",
        "peer review",
        "manuscript",
        "academic",
        "bandwagon",
        "reviewer",
    ),
    "oss_governance": (
        "开源社区",
        "开源治理",
        "维护者",
        "rfc",
        "开源投票",
        "open-source",
        "open source",
        "maintainer",
        "pull request",
        "oss governance",
    ),
    "flood_evacuation": (
        "洪水",
        "内涝",
        "暴雨",
        "避难所",
        "疏散",
        "撤离",
        "防汛",
        "flood",
        "evacuation",
        "shelter",
        "emergency routing",
    ),
    "advisor_matching": (
        "导师",
        "研究生",
        "博士生",
        "硕士生",
        "双向选择",
        "双选",
        "advisor",
        "graduate student",
        "supervisor",
        "mentorship",
        "phd match",
    ),
    "campus_rumor": (
        "校园谣言",
        "谣言",
        "传言",
        "辟谣",
        "舆情",
        "信任流失",
        "信任崩塌",
        "观点传播",
        "复杂传染",
        "rumor",
        "trust erosion",
        "debunk",
        "misinformation",
        "opinion contagion",
    ),
}

_MONEY_KEYWORDS: tuple[str, ...] = (
    "现金",
    "货币",
    "资金",
    "钱",
    "人民币",
    "美元",
    "预算",
    "税",
    "补贴",
    "佣金",
    "薪资",
    "工资",
    "股价",
    "股票",
    "银行",
    "利率",
    "cash",
    "money",
    "currency",
    "budget",
    "tax",
    "subsidy",
    "wage",
    "salary",
    "commission",
    "stock",
    "bank",
    "interest rate",
)


def _has_money_signal(text: str) -> bool:
    low = (text or "").lower()
    if any(neg in low for neg in _NO_MONEY_NEGATIONS):
        return False
    return any(kw in low for kw in _MONEY_KEYWORDS)


_NO_MONEY_NEGATIONS: tuple[str, ...] = (
    "无金钱",
    "无现金",
    "不涉及金钱",
    "没有金钱",
    "无需金钱",
    "无货币",
    "零现金",
    "no money",
    "no cash",
    "without money",
    "non-monetary",
    "zero cash",
)

_VALID_GRAPH_GENERATORS: dict[str, str] = {
    "broadcast": "broadcast",
    "cliques": "cliques",
    "clique": "cliques",
    "sparse_erdos_renyi": "sparse_erdos_renyi",
    "erdos_renyi": "sparse_erdos_renyi",
    "random": "sparse_erdos_renyi",
    "sbm_community": "sbm_community",
    "sbm": "sbm_community",
    "community": "sbm_community",
    "power_law_hub": "power_law_hub",
    "power_law": "power_law_hub",
    "barabasi_albert": "power_law_hub",
    "scale_free": "power_law_hub",
    "kol_hub": "power_law_hub",
    "watts_strogatz_small_world": "watts_strogatz_small_world",
    "watts_strogatz": "watts_strogatz_small_world",
    "small_world": "watts_strogatz_small_world",
    "dynamic_rank_exposure": "dynamic_rank_exposure",
}

_CHART_CATALOG: dict[str, dict[str, str]] = {
    ch["chart_id"]: {
        "name": ch["label_zh"],
        "label_en": ch["label_en"],
        "group_id": grp["group_id"],
        "aggregation": ch["aggregation"],
        "description": ch["description_en"],
        "description_zh": ch["description_zh"],
    }
    for grp in CHART_CATALOG
    for ch in grp["charts"]
}


def _slugify_id(raw: Any, fallback: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw or "").strip().lower()).strip("_")
    if not s:
        return fallback
    if s[0].isdigit():
        s = f"c_{s}"
    return s[:48]


def _parse_amount_cny(raw_num: str, unit_suffix: str) -> int | None:
    val = _float_from_str(raw_num)
    if val is None or val <= 0:
        return None
    u = (unit_suffix or "").lower()
    if "亿" in u:
        val *= 100_000_000
    elif "万" in u:
        val *= 10_000
    elif "千" in u or u == "k":
        val *= 1_000
    return int(round(val))


def _parse_resources_nl(text: str) -> dict[str, Any]:
    """Parse plain-language resources_nl into capacitated quotas, cash, points, and taxes."""
    raw = str(text or "").strip()
    low = raw.lower()
    no_money = any(neg in low for neg in _NO_MONEY_NEGATIONS)
    resources: dict[str, dict[str, Any]] = {}
    capacitated_ids: list[str] = []
    initial_cash_cny: int | None = None

    if not raw:
        return {
            "resources": resources,
            "capacitated_ids": capacitated_ids,
            "no_money": False,
            "has_money": False,
            "initial_cash_cny": None,
            "taxes": {},
        }

    # 1. Capacitated non-monetary quotas (e.g., "三甲医院每日限号30个", "shelter beds 50")
    cap_patterns: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
        (
            "clinic_slots",
            "医院每日门诊号源",
            "slot",
            (
                rf"(?:医院|三甲|诊所|门诊)?\s*(?:每日|每天|每期)?\s*(?:限号|放号|挂号上限|门诊号源|号源)\s*[=:：为]?\s*({_NUMBER_TOKEN_PATTERN})\s*(?:个|张|名|位)?",
                rf"({_NUMBER_TOKEN_PATTERN})\s*(?:个|张)?\s*(?:门诊号|号源|daily\s+clinic\s+slots?|clinic\s+slots?)",
                rf"(?:clinic|hospital|triage)\s+(?:slots?|quota)\s*[=:：]?\s*({_NUMBER_TOKEN_PATTERN})",
            ),
        ),
        (
            "shelter_beds",
            "避难所床位配额",
            "bed",
            (
                rf"(?:避难所|应急)?\s*(?:每日|每期)?\s*(?:床位|容积|安置上限)\s*[=:：为]?\s*({_NUMBER_TOKEN_PATTERN})\s*(?:个|张|位)?",
                rf"(?:shelter\s+beds?|beds?)\s*[=:：]?\s*({_NUMBER_TOKEN_PATTERN})",
            ),
        ),
        (
            "quota_slots",
            "有限名额池",
            "slot",
            (
                rf"(?:每日|每天|每期|总计)?\s*(?:限额|名额|配额|席位)\s*[=:：为]?\s*({_NUMBER_TOKEN_PATTERN})\s*(?:个|名|位|席)?",
                rf"({_NUMBER_TOKEN_PATTERN})\s*(?:个|名|位)?\s*(?:有限)?(?:名额|席位|slots?|quotas?)",
            ),
        ),
    )
    for res_id, label_zh, unit, pats in cap_patterns:
        if res_id == "quota_slots" and capacitated_ids:
            continue
        for pat in pats:
            m = re.search(pat, raw, flags=re.IGNORECASE)
            if m:
                cap_n = _num_from_str(m.group(1))
                if cap_n is not None and cap_n > 0:
                    cap_n = _clamp_int(cap_n, 1, 100000)
                    resources[res_id] = {
                        "name": label_zh,
                        "asset": unit,
                        "kind": "CAPACITATED",
                        "unit": unit,
                        "scale": 0,
                        "capacity": cap_n,
                        "reset_each_tick": True,
                        "description": raw[:120],
                    }
                    capacitated_ids.append(res_id)
                    break

    # 2. Monetary cash (only if NOT explicitly negated)
    has_money_word = any(kw in low for kw in ("现金", "钱", "人民币", "元", "预算", "美元", "cash", "money", "cny", "usd", "budget"))
    if has_money_word and not no_money:
        m_amt = re.search(
            r"(?:每人)?\s*(?:初始|开局|起始)?\s*(?:现金|资金|预算|cash|budget)\s*(?:为|是|=|:|：)?\s*(?:¥|￥|\$)?\s*(\d+(?:\.\d+)?)\s*(亿|万|千|k)?\s*(?:元|块|cny|usd)?",
            raw,
            flags=re.IGNORECASE,
        )
        if m_amt:
            initial_cash_cny = _parse_amount_cny(m_amt.group(1), m_amt.group(2) or "")
        cash_spec = copy.deepcopy(_RESOURCE_CATALOG["cash"]["spec"])
        if initial_cash_cny is not None:
            cash_spec["initial_per_agent_cny"] = initial_cash_cny
            cash_spec["initial_per_agent_minor"] = initial_cash_cny * 100
        resources["cash"] = cash_spec

    # 3. Points / tokens (non-fiat conserved credits)
    if any(k in low for k in ("积分", "信用分", "points", "point", "代币", "token", "tokens")):
        resources["points"] = {
            "name": "积分/代币",
            "asset": "points",
            "kind": "CONSERVED",
            "unit": "point",
            "scale": 0,
            "allow_negative": False,
            "system_accounts": {"@treasury": 0, "@sink": 0},
        }

    # 4. Other conserved catalog items (bonds, stocks, carbon, compute, goods)
    extra_cat = _parse_resources_list(raw)
    for k, v in extra_cat.items():
        if k == "cash" and no_money:
            continue
        if k not in resources:
            resources[k] = v

    taxes = _parse_tax_and_constraints(raw)
    return {
        "resources": resources,
        "capacitated_ids": capacitated_ids,
        "no_money": no_money,
        "has_money": "cash" in resources,
        "initial_cash_cny": initial_cash_cny,
        "taxes": taxes,
    }


def _normalize_social_circles(raw_circles: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_circles, list):
        return []
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_circles):
        if not isinstance(item, Mapping):
            continue
        cid = _slugify_id(item.get("circle_id") or item.get("id") or item.get("name"), f"circle_{idx + 1}")
        if cid in seen_ids:
            cid = f"{cid}_{idx + 1}"
        seen_ids.add(cid)
        raw_topo = str(item.get("topology") or item.get("generator") or "watts_strogatz_small_world").strip().lower()
        topo = _VALID_GRAPH_GENERATORS.get(raw_topo, "watts_strogatz_small_world")
        intra_pct = _clamp_int(int(round(float(item.get("intra_density_pct", 50)))), 0, 100)
        delay_t = _clamp_int(int(item.get("delay_ticks", item.get("delay", 0))), 0, 12)
        fid_pct = _clamp_int(int(round(float(item.get("fidelity_pct", 90)))), 0, 100)
        out.append(
            {
                "circle_id": cid,
                "name": str(item.get("name") or cid).strip(),
                "member_rule_nl": str(item.get("member_rule_nl") or "").strip(),
                "topology": topo,
                "intra_density_pct": intra_pct,
                "delay_ticks": delay_t,
                "fidelity_pct": fid_pct,
            }
        )
    return out


def _normalize_cross_circle_density(raw_matrix: Any) -> dict[str, int]:
    if not isinstance(raw_matrix, Mapping):
        return {}
    out: dict[str, int] = {}
    for k, v in raw_matrix.items():
        key = str(k or "").strip()
        if not key:
            continue
        try:
            pct = _clamp_int(int(round(float(v))), 0, 100)
        except (TypeError, ValueError):
            continue
        out[key] = pct
    return out


def _normalize_custom_rules(raw_rules: Any) -> list[dict[str, str]]:
    if not isinstance(raw_rules, list):
        return []
    out: list[dict[str, str]] = []
    for idx, item in enumerate(raw_rules):
        if isinstance(item, str) and item.strip():
            out.append({"rule_id": f"r{idx + 1}", "title": f"规则 {idx + 1}", "rule_nl": item.strip()})
        elif isinstance(item, Mapping):
            rule_nl = str(item.get("rule_nl") or item.get("text") or item.get("description") or "").strip()
            title = str(item.get("title") or f"规则 {idx + 1}").strip()
            rid = _slugify_id(item.get("rule_id") or item.get("id"), f"r{idx + 1}")
            if rule_nl:
                out.append({"rule_id": rid, "title": title, "rule_nl": rule_nl})
    return out


def _normalize_custom_mechanisms(raw_mechs: Any) -> list[dict[str, str]]:
    if not isinstance(raw_mechs, list):
        return []
    out: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_mechs):
        if not isinstance(item, Mapping):
            continue
        raw_name = str(item.get("name") or item.get("title") or "").strip()
        trigger_nl = str(item.get("trigger_nl") or item.get("trigger") or "").strip()
        logic_nl = str(
            item.get("interaction_logic_nl")
            or item.get("logic_nl")
            or item.get("interaction_nl")
            or item.get("description")
            or ""
        ).strip()
        effect_nl = str(
            item.get("effect_nl") or item.get("effect") or item.get("outcome_nl") or ""
        ).strip()
        if not (raw_name or trigger_nl or logic_nl or effect_nl):
            continue
        mid = _slugify_id(item.get("mech_id") or item.get("id"), f"m_custom_{idx + 1}")
        if mid in seen_ids:
            mid = f"{mid}_{idx + 1}"
        seen_ids.add(mid)
        out.append(
            {
                "mech_id": mid,
                "name": raw_name or f"自定义机制 {idx + 1}",
                "trigger_nl": trigger_nl,
                "interaction_logic_nl": logic_nl,
                "effect_nl": effect_nl,
            }
        )
    return out


def _normalize_output_charts(raw_charts: Any) -> list[str]:
    if isinstance(raw_charts, str):
        items = [x.strip() for x in re.split(r"[,，、;；\s]+", raw_charts) if x.strip()]
    elif isinstance(raw_charts, list):
        items = [str(x).strip() for x in raw_charts if str(x).strip()]
    else:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for cid in items:
        if cid in _CHART_CATALOG and cid not in seen:
            out.append(cid)
            seen.add(cid)
    return out


def _normalize_custom_charts_nl(raw_charts: Any) -> list[str]:
    if isinstance(raw_charts, str):
        items = [x.strip() for x in re.split(r"[\r\n;；]+", raw_charts) if x.strip()]
    elif isinstance(raw_charts, list):
        items = []
        for x in raw_charts:
            if isinstance(x, str) and x.strip():
                items.append(x.strip())
            elif isinstance(x, Mapping):
                val = str(
                    x.get("text")
                    or x.get("name")
                    or x.get("label")
                    or x.get("description")
                    or ""
                ).strip()
                if val:
                    items.append(val)
    else:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for text in items:
        if text not in seen:
            out.append(text)
            seen.add(text)
    return out


def _normalize_ab_parallel_world(raw_ab: Any) -> dict[str, Any] | None:
    if raw_ab is None:
        return None
    if isinstance(raw_ab, Mapping):
        enabled = bool(raw_ab.get("enabled", False))
        b_change = str(raw_ab.get("b_world_change_nl") or raw_ab.get("intervention_nl") or "").strip()
        if not enabled and b_change and "enabled" not in raw_ab:
            enabled = True
        return {"enabled": enabled, "b_world_change_nl": b_change}
    if isinstance(raw_ab, bool):
        return {"enabled": raw_ab, "b_world_change_nl": ""}
    if isinstance(raw_ab, str) and raw_ab.strip():
        return {"enabled": True, "b_world_change_nl": raw_ab.strip()}
    return None


def _collect_spec_roles(spec: Mapping[str, Any]) -> list[str]:
    roles: list[str] = []
    pop = spec.get("population")
    if isinstance(pop, Mapping):
        raw_roles = pop.get("roles")
        if isinstance(raw_roles, Mapping):
            roles.extend(str(k) for k in raw_roles.keys())
        elif isinstance(raw_roles, list):
            for r in raw_roles:
                if isinstance(r, Mapping) and (r.get("role_id") or r.get("name")):
                    roles.append(str(r.get("role_id") or r.get("name")))
        if not roles:
            for st in pop.get("strata") or []:
                if isinstance(st, Mapping) and st.get("role"):
                    rn = str(st["role"])
                    if rn not in roles:
                        roles.append(rn)
    return roles


def _apply_research_grade_config(
    spec: dict[str, Any],
    data: Mapping[str, Any],
    nl_fields: Mapping[str, Any],
    *,
    summary_zh: list[str],
    summary_en: list[str],
    field_updates: dict[str, Any],
    warnings: list[str],
) -> None:
    """Apply Step 3/4/5 research-grade config cleanly onto ANY SocietyIR v1.3 spec."""
    touched_v13 = False

    # 1. PersonDB source metadata & filter_rule preservation
    persondb_src = data.get("persondb_source") or nl_fields.get("population.persondb_source")
    filter_rule = (
        nl_fields.get("population.persondb_source.filter_rule")
        or nl_fields.get("population.persondb_source.filter_rule_nl")
        or data.get("filter_rule")
    )
    if isinstance(persondb_src, Mapping) or filter_rule:
        touched_v13 = True
        pop = spec.setdefault("population", {})
        pdb = dict(pop.get("persondb_source") or {})
        if isinstance(persondb_src, Mapping):
            pdb.update(dict(persondb_src))
        if filter_rule:
            pdb["filter_rule"] = str(filter_rule).strip()
        if pdb:
            pop["persondb_source"] = pdb
            field_updates["population.persondb_source"] = pdb

    # 2. Multi-circle social_circles[] -> communication.layers[]
    raw_circles = (
        data.get("social_circles")
        if data.get("social_circles") is not None
        else (
            nl_fields.get("social_circles")
            if nl_fields.get("social_circles") is not None
            else nl_fields.get("communication.social_circles")
        )
    )
    circles = _normalize_social_circles(raw_circles)
    if circles:
        touched_v13 = True
        comm = spec.get("communication")
        if isinstance(comm, list):
            comm_dict: dict[str, Any] = {
                "layers": {
                    str(lyr.get("layer_id") or lyr.get("name") or f"layer_{i}"): copy.deepcopy(lyr)
                    for i, lyr in enumerate(comm)
                    if isinstance(lyr, Mapping)
                }
            }
            spec["communication"] = comm_dict
        elif isinstance(comm, dict):
            comm_dict = comm
            if isinstance(comm_dict.get("layers"), list):
                comm_dict["layers"] = {
                    str(lyr.get("layer_id") or lyr.get("name") or f"layer_{i}"): copy.deepcopy(lyr)
                    for i, lyr in enumerate(comm_dict["layers"])
                    if isinstance(lyr, Mapping)
                }
            elif not isinstance(comm_dict.get("layers"), dict):
                comm_dict["layers"] = {}
        else:
            comm_dict = {"layers": {}}
            spec["communication"] = comm_dict

        layers_map = comm_dict["layers"]
        for c in circles:
            cid = c["circle_id"]
            layers_map[cid] = {
                "layer_id": cid,
                "name": c["name"],
                "generator": c["topology"],
                "topology": c["topology"],
                "representation": "CSR_STATIC",
                "directed": c["topology"] in ("power_law_hub", "broadcast"),
                "params": {
                    "intra_density_bp": c["intra_density_pct"] * 100,
                    "intra_density_pct": c["intra_density_pct"],
                    "member_rule_nl": c["member_rule_nl"],
                },
                "delay": c["delay_ticks"],
                "delay_ticks": c["delay_ticks"],
                "fidelity_bp": c["fidelity_pct"] * 100,
                "p_deliver_bp": max(1000, min(10000, c["intra_density_pct"] * 100)),
            }
        field_updates["communication.social_circles"] = circles
        summary_zh.append(f"配置社会圈层: {len(circles)} 个 ({'、'.join(c['name'] for c in circles[:5])})")
        summary_en.append(f"Social circles configured: {len(circles)} ({', '.join(c['circle_id'] for c in circles[:5])})")

    # 3. cross_circle_density matrix -> communication.cross_circle_density & population.role_relations[]
    raw_matrix = (
        data.get("cross_circle_density")
        if data.get("cross_circle_density") is not None
        else (
            nl_fields.get("cross_circle_density")
            if nl_fields.get("cross_circle_density") is not None
            else nl_fields.get("communication.cross_circle_density")
        )
    )
    matrix = _normalize_cross_circle_density(raw_matrix)
    if matrix:
        touched_v13 = True
        comm = spec.setdefault("communication", {"layers": {}})
        if isinstance(comm, dict):
            comm["cross_circle_density"] = matrix
        declared_layers: set[str] = set()
        if isinstance(comm, dict) and isinstance(comm.get("layers"), Mapping):
            declared_layers.update(str(k) for k in comm["layers"].keys())
        elif isinstance(comm, dict) and isinstance(comm.get("layers"), list):
            for lyr in comm["layers"]:
                if isinstance(lyr, Mapping) and lyr.get("layer_id"):
                    declared_layers.add(str(lyr["layer_id"]))

        roles = _collect_spec_roles(spec)
        pop = spec.setdefault("population", {})
        role_rels = list(pop.get("role_relations") or [])
        # Drop any previously generated cross_circle_bridge entries to stay idempotent
        role_rels = [
            rr for rr in role_rels
            if not (isinstance(rr, Mapping) and str(rr.get("relation", "")).startswith("cross_circle_bridge:"))
        ]
        for pair_key, pct in matrix.items():
            if "__" in pair_key:
                c_a, c_b = pair_key.split("__", 1)
            elif "->" in pair_key:
                c_a, c_b = pair_key.split("->", 1)
            elif ":" in pair_key:
                c_a, c_b = pair_key.split(":", 1)
            else:
                continue
            c_a = c_a.strip()
            c_b = c_b.strip()
            rr_entry: dict[str, Any] = {
                "relation": f"cross_circle_bridge:{c_a}__{c_b}",
                "symmetric": True,
                "strength_bp": pct * 100,
                "density_pct": pct,
                "source_circle": c_a,
                "target_circle": c_b,
            }
            if roles:
                rr_entry["source_role"] = roles[0]
                rr_entry["target_role"] = roles[1] if len(roles) > 1 else roles[0]
            if c_a in declared_layers:
                rr_entry["layer_id"] = c_a
            elif c_b in declared_layers:
                rr_entry["layer_id"] = c_b
            role_rels.append(rr_entry)
        pop["role_relations"] = role_rels
        field_updates["communication.cross_circle_density"] = matrix
        summary_zh.append(f"跨圈交流密度矩阵: {len(matrix)} 条桥接关系")
        summary_en.append(f"Cross-circle density matrix: {len(matrix)} bridges")

    # 4. Attention slots & snapshot lag
    raw_slots = data.get("default_attention_slots", nl_fields.get("communication.exposure_funnel.default_attention_slots"))
    if raw_slots is not None and str(raw_slots).strip() != "":
        try:
            slots_n = _clamp_int(int(raw_slots), 1, 50)
            comm = spec.setdefault("communication", {})
            if isinstance(comm, dict):
                comm.setdefault("exposure_funnel", {})["default_attention_slots"] = slots_n
                field_updates["communication.exposure_funnel.default_attention_slots"] = slots_n
        except (TypeError, ValueError):
            pass

    raw_lag = data.get("snapshot_lag", nl_fields.get("observations.default.snapshot_lag"))
    if raw_lag is not None and str(raw_lag).strip() != "":
        try:
            lag_n = _clamp_int(int(raw_lag), 0, 12)
            obs = spec.get("observations")
            if isinstance(obs, dict):
                for ov in obs.values():
                    if isinstance(ov, dict):
                        ov["snapshot_lag"] = lag_n
            elif isinstance(obs, list):
                for ov in obs:
                    if isinstance(ov, dict):
                        ov["snapshot_lag"] = lag_n
            field_updates["observations.default.snapshot_lag"] = lag_n
        except (TypeError, ValueError):
            pass

    # 5. custom_mechanisms[] + custom_rules_nl[] + agent_prompt_instruction -> decisions & constraints.meta_rules
    raw_mechs = (
        data.get("custom_mechanisms")
        if data.get("custom_mechanisms") is not None
        else (
            nl_fields.get("custom_mechanisms")
            if nl_fields.get("custom_mechanisms") is not None
            else (
                nl_fields.get("institutions.custom_mechanisms")
                if nl_fields.get("institutions.custom_mechanisms") is not None
                else nl_fields.get("decisions.custom_mechanisms")
            )
        )
    )
    custom_mechanisms = _normalize_custom_mechanisms(raw_mechs)
    raw_rules = (
        data.get("custom_rules_nl")
        if data.get("custom_rules_nl") is not None
        else (
            nl_fields.get("custom_rules_nl")
            if nl_fields.get("custom_rules_nl") is not None
            else nl_fields.get("decisions.custom_rules_nl")
        )
    )
    custom_rules = _normalize_custom_rules(raw_rules)
    agent_prompt_instruction = str(
        data.get("agent_prompt_instruction")
        or nl_fields.get("agent_prompt_instruction")
        or nl_fields.get("decisions.agent_prompt_instruction")
        or ""
    ).strip()

    if custom_mechanisms or custom_rules or agent_prompt_instruction:
        touched_v13 = True
        decisions = spec.get("decisions")
        dec_targets: list[dict[str, Any]] = []
        if isinstance(decisions, dict):
            dec_targets = [v for v in decisions.values() if isinstance(v, dict)]
        elif isinstance(decisions, list):
            dec_targets = [v for v in decisions if isinstance(v, dict)]
        for dec in dec_targets:
            if custom_mechanisms:
                dec["custom_mechanisms"] = copy.deepcopy(custom_mechanisms)
            if custom_rules:
                dec["custom_rules_nl"] = copy.deepcopy(custom_rules)
            if agent_prompt_instruction:
                dec["agent_prompt_instruction"] = agent_prompt_instruction

        if custom_mechanisms or custom_rules:
            constraints = spec.get("constraints")
            if isinstance(constraints, list):
                meta_bucket = constraints
            elif isinstance(constraints, dict):
                meta_bucket = constraints.setdefault("meta_rules", [])
            else:
                spec["constraints"] = {"meta_rules": []}
                meta_bucket = spec["constraints"]["meta_rules"]
            existing_ids = {str(m.get("rule_id") or m.get("id")) for m in meta_bucket if isinstance(m, Mapping)}
            for mech in custom_mechanisms:
                rid = f"nl_mech_{mech['mech_id']}"
                if rid in existing_ids:
                    continue
                existing_ids.add(rid)
                meta_bucket.append(
                    {
                        "rule_id": rid,
                        "kind": "meta_rule",
                        "version": 1,
                        "effective_tick": 0,
                        "enacted_by": "researcher_custom_mechanism",
                        "mech_id": mech["mech_id"],
                        "name": mech["name"],
                        "title": mech["name"],
                        "trigger_nl": mech["trigger_nl"],
                        "interaction_logic_nl": mech["interaction_logic_nl"],
                        "effect_nl": mech["effect_nl"],
                        "description": (
                            f"[自定义核心机制:{mech['name']}] "
                            f"触发条件：{mech['trigger_nl']}；"
                            f"交互逻辑：{mech['interaction_logic_nl']}；"
                            f"状态影响：{mech['effect_nl']}"
                        ),
                    }
                )
            for r in custom_rules:
                rid = f"nl_{r['rule_id']}"
                if rid in existing_ids:
                    continue
                existing_ids.add(rid)
                meta_bucket.append(
                    {
                        "rule_id": rid,
                        "kind": "meta_rule",
                        "version": 1,
                        "effective_tick": 0,
                        "enacted_by": "researcher_nl",
                        "title": r["title"],
                        "rule_nl": r["rule_nl"],
                        "description": f"{r['title']}: {r['rule_nl']}",
                    }
                )
        if custom_mechanisms:
            field_updates["institutions.custom_mechanisms"] = custom_mechanisms
            summary_zh.append(f"写入自定义核心机制: {len(custom_mechanisms)} 个")
            summary_en.append(f"Custom core mechanisms recorded: {len(custom_mechanisms)}")
        if custom_rules:
            field_updates["decisions.custom_rules_nl"] = custom_rules
            summary_zh.append(f"写入自定义规则: {len(custom_rules)} 条")
            summary_en.append(f"Custom NL rules recorded: {len(custom_rules)}")
        if agent_prompt_instruction:
            field_updates["decisions.agent_prompt_instruction"] = agent_prompt_instruction
            summary_zh.append("已附加自定义 AI 市民决策提示词")
            summary_en.append("Attached custom AI citizen prompt addendum")

    # 6. resources_nl (only when enable_resources is True)
    enable_res = data.get("enable_resources", nl_fields.get("enable_resources"))
    resources_nl = str(data.get("resources_nl") or nl_fields.get("resources_nl") or "").strip()
    if enable_res is True and resources_nl:
        touched_v13 = True
        parsed_r = _parse_resources_nl(resources_nl)
        parsed_res_map: dict[str, dict[str, Any]] = parsed_r["resources"]
        if parsed_res_map:
            existing_res = spec.setdefault("resources", {})
            if isinstance(existing_res, list):
                existing_res = {str(x.get("name") or f"res_{i}"): x for i, x in enumerate(existing_res) if isinstance(x, dict)}
                spec["resources"] = existing_res
            fp_raw = spec.setdefault("metadata", {}).get("fixed_point_scale")
            if isinstance(fp_raw, dict):
                fp_scale = fp_raw
            else:
                fp_scale = {"default": int(fp_raw)} if isinstance(fp_raw, int) else {}
                spec["metadata"]["fixed_point_scale"] = fp_scale
            invariants = spec.setdefault("invariants", [])
            inv_assets = {str(inv.get("asset")) for inv in invariants if isinstance(inv, Mapping)}
            for r_id, r_spec in parsed_res_map.items():
                if r_id == "cash" and parsed_r["no_money"]:
                    continue
                if r_id not in existing_res:
                    existing_res[r_id] = copy.deepcopy(r_spec)
                    if r_spec.get("kind") == "CONSERVED":
                        fp_scale[r_id] = int(r_spec.get("scale", 0))
                        if r_id not in inv_assets:
                            invariants.append({"invariant_id": f"bal_{r_id}", "kind": "balanced_journal", "asset": r_id})
                            inv_assets.add(r_id)
                        for st in (spec.get("population") or {}).get("strata") or []:
                            if isinstance(st, dict):
                                st.setdefault("ledgers", {}).setdefault(r_id, 0)
                elif r_id == "cash" and parsed_r["initial_cash_cny"] is not None:
                    existing_res[r_id]["initial_per_agent_cny"] = parsed_r["initial_cash_cny"]
                    existing_res[r_id]["initial_per_agent_minor"] = parsed_r["initial_cash_cny"] * 100
            if parsed_r["taxes"]:
                insts = spec.get("institutions") or {}
                if isinstance(insts, dict):
                    bs_p = (insts.get("inst_balance_sheet") or {}).get("params")
                    if isinstance(bs_p, dict):
                        for tk in ("pit_bp", "cit_bp"):
                            if tk in parsed_r["taxes"]:
                                bs_p[tk] = parsed_r["taxes"][tk]
                    if "vat_bp" in parsed_r["taxes"]:
                        for gi in ("inst_goods_necessity", "inst_goods_luxury"):
                            gp = (insts.get(gi) or {}).get("params")
                            if isinstance(gp, dict):
                                gp["vat_bp"] = parsed_r["taxes"]["vat_bp"]
                spec.setdefault("public_state", {}).update(parsed_r["taxes"])
            # Update capacity allocation institution if matching capacitated resource was added
            if parsed_r["capacitated_ids"]:
                cid = parsed_r["capacitated_ids"][0]
                cap_val = int(parsed_res_map[cid]["capacity"])
                for idef in (spec.get("institutions") or {}).values() if isinstance(spec.get("institutions"), dict) else []:
                    if isinstance(idef, dict) and idef.get("kernel") == "std.allocate.capacity@1":
                        scope = list(idef.get("resource_scope") or [])
                        if cid not in scope and scope == ["shelter_spots"]:
                            idef["resource_scope"] = [cid]
                            idef.setdefault("params", {})["resource_id"] = cid
                            idef["params"]["capacity"] = cap_val
                            idef["params"]["collect_fee"] = not parsed_r["no_money"]
            field_updates["resources_nl"] = resources_nl
            field_updates["resources"] = list(parsed_res_map.keys())
            summary_zh.append(f"解析自然语言资源规则: {', '.join(parsed_res_map.keys())}")
            summary_en.append(f"Parsed resources_nl: {', '.join(parsed_res_map.keys())}")
        if parsed_r["no_money"] and isinstance(spec.get("resources"), dict) and "cash" in spec["resources"]:
            warnings.append("模板自带 cash 账本；若需完全无金钱实验，请切换零资产/容量机制。")

    # 7. output_charts[], custom_charts_nl[] & ab_parallel_world -> evaluation
    raw_charts = (
        data.get("output_charts")
        if data.get("output_charts") is not None
        else (
            nl_fields.get("output_charts")
            if nl_fields.get("output_charts") is not None
            else nl_fields.get("evaluation.metrics")
        )
    )
    output_charts = _normalize_output_charts(raw_charts)
    raw_custom_charts = (
        data.get("custom_charts_nl")
        if data.get("custom_charts_nl") is not None
        else (
            nl_fields.get("custom_charts_nl")
            if nl_fields.get("custom_charts_nl") is not None
            else nl_fields.get("evaluation.custom_charts_nl")
        )
    )
    custom_charts_nl = _normalize_custom_charts_nl(raw_custom_charts)
    raw_ab = (
        data.get("ab_parallel_world")
        if data.get("ab_parallel_world") is not None
        else (
            nl_fields.get("ab_parallel_world")
            if nl_fields.get("ab_parallel_world") is not None
            else (
                nl_fields.get("evaluation.counterfactual_branch")
                if nl_fields.get("evaluation.counterfactual_branch") is not None
                else nl_fields.get("counterfactual_branch")
            )
        )
    )
    ab_spec = _normalize_ab_parallel_world(raw_ab)

    if output_charts or custom_charts_nl or ab_spec is not None:
        touched_v13 = True
        eval_spec = spec.setdefault("evaluation", {})
        if output_charts or custom_charts_nl:
            custom_metric_specs = [
                {
                    "metric_id": f"custom_chart_{idx + 1}",
                    "name": text[:80],
                    "kind": "custom_chart",
                    "aggregation": "custom",
                    "description": text,
                    "prompt_nl": text,
                }
                for idx, text in enumerate(custom_charts_nl)
            ]
            if output_charts:
                eval_spec["output_charts"] = output_charts
                chart_metric_specs = [
                    {
                        "metric_id": cid,
                        "name": _CHART_CATALOG[cid]["name"],
                        "kind": "chart",
                        "group_id": _CHART_CATALOG[cid]["group_id"],
                        "aggregation": _CHART_CATALOG[cid]["aggregation"],
                        "description": _CHART_CATALOG[cid]["description"],
                    }
                    for cid in output_charts
                ]
                eval_spec["metrics"] = chart_metric_specs + custom_metric_specs
                field_updates["evaluation.metrics"] = output_charts
                summary_zh.append(f"输出图表配置: {len(output_charts)} 张")
                summary_en.append(f"Output charts selected: {len(output_charts)}")
            if custom_charts_nl:
                eval_spec["custom_charts_nl"] = custom_charts_nl
                if not output_charts:
                    existing_metrics = eval_spec.get("metrics")
                    if isinstance(existing_metrics, dict):
                        base_metrics = [
                            copy.deepcopy(v)
                            for k, v in existing_metrics.items()
                            if isinstance(v, Mapping) and not str(k).startswith("custom_chart_")
                        ]
                    elif isinstance(existing_metrics, list):
                        base_metrics = [
                            copy.deepcopy(m)
                            for m in existing_metrics
                            if isinstance(m, Mapping) and not str(m.get("metric_id") or "").startswith("custom_chart_")
                        ]
                    else:
                        base_metrics = []
                    eval_spec["metrics"] = base_metrics + custom_metric_specs
                field_updates["evaluation.custom_charts_nl"] = custom_charts_nl
                summary_zh.append(f"自定义结果图表: {len(custom_charts_nl)} 张")
                summary_en.append(f"Custom chart requests: {len(custom_charts_nl)}")

        if ab_spec is not None:
            seed_val = int((spec.get("metadata") or {}).get("root_seed", 202601))
            ab_record = {
                "enabled": bool(ab_spec["enabled"]),
                "same_cohort": True,
                "same_seed": seed_val,
                "world_a_label": "A 世界（维持现状 / Control）",
                "world_b_label": "B 世界（施加干预 / Treatment）",
                "b_world_change_nl": ab_spec["b_world_change_nl"],
            }
            eval_spec["ab_parallel_world"] = ab_record
            if ab_spec["enabled"]:
                cfs = list(eval_spec.get("counterfactuals") or [])
                cfs = [c for c in cfs if not (isinstance(c, Mapping) and c.get("name") == "parallel_ab_world_b")]
                cfs.append(
                    {
                        "name": "parallel_ab_world_b",
                        "control_world": "world_a_status_quo",
                        "treatment_world": "world_b_intervention",
                        "shared_seed": seed_val,
                        "same_cohort": True,
                        "intervention_nl": ab_spec["b_world_change_nl"] or "施加实验干预政策",
                    }
                )
                eval_spec["counterfactuals"] = cfs
                summary_zh.append(f"启用平行 A/B 对照实验（同种子 {seed_val}）")
                summary_en.append(f"Enabled parallel A/B control world (shared seed {seed_val})")
            field_updates["evaluation.counterfactual_branch"] = ab_record

    # 8. Reproducibility manifest & v1.3 upgrade flag
    if touched_v13:
        spec["ir_version"] = "1.3"
        if isinstance(spec.get("semantic_profile"), dict):
            spec["semantic_profile"]["version"] = "1.3"
        meta = spec.setdefault("metadata", {})
        meta["reproducibility_manifest"] = {
            "catalog_version": "1.3",
            "root_seed": int(meta.get("root_seed", 202601)),
            "enable_resources": enable_res if isinstance(enable_res, bool) else bool(spec.get("resources")),
            "persondb_source": (spec.get("population") or {}).get("persondb_source"),
            "social_circles": circles,
            "cross_circle_density": matrix,
            "custom_mechanisms": custom_mechanisms,
            "custom_rules_nl": custom_rules,
            "agent_prompt_instruction": agent_prompt_instruction,
            "resources_nl": resources_nl,
            "output_charts": output_charts,
            "custom_charts_nl": custom_charts_nl,
            "ab_parallel_world": (spec.get("evaluation") or {}).get("ab_parallel_world"),
        }


def _build_zero_asset_nl_spec(
    domain_id: str,
    *,
    title: str,
    total_agents: int,
    total_ticks: int,
    clock_unit: str,
    root_seed: int,
    prompt: str,
    persondb_source: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a pure-declarative SocietyIR v1.3 zero-money world spec (no fake cash injected)."""
    n = _clamp_int(total_agents, 12, 500)
    ticks = _clamp_int(total_ticks, 2, 48)
    base_pop: dict[str, Any] = {
        "mode": "exact_quota_stratified",
        "total_agents": n,
    }
    if isinstance(persondb_source, Mapping) and persondb_source:
        base_pop["persondb_source"] = dict(persondb_source)

    if domain_id == "campus_rumor":
        n_src = 2
        n_stu = max(10, n - n_src)
        base_pop["total_agents"] = n_stu + n_src
        base_pop["roles"] = {
            "student": {"role_id": "student", "name": "在校学生", "quota": n_stu},
            "rumor_source": {"role_id": "rumor_source", "name": "消息源", "quota": n_src, "is_hub": True},
        }
        base_pop["strata"] = [
            {"name": "student_stratum", "role": "student", "prefix": "stu", "weight": n_stu, "attributes": {"believes_rumor": False, "frac_thresh_bp": 2000, "abs_thresh": 2, "trust_bp": 6500}},
            {"name": "source_stratum", "role": "rumor_source", "prefix": "src", "weight": n_src, "attributes": {"believes_rumor": True, "frac_thresh_bp": 0, "abs_thresh": 0, "trust_bp": 2000}},
        ]
        return {
            "ir_version": "1.3",
            "metadata": {"world_id": "nl_campus_rumor_v13", "title": title, "description": prompt, "domain": "L", "root_seed": root_seed, "determinism_level": "R2_SEEDED_REEXEC"},
            "population": base_pop,
            "resources": {},
            "public_state": {"debunk_issued": False, "adopted_fraction_bp": 0},
            "clock": {"unit": clock_unit, "total_ticks": ticks, "max_microsteps": 16},
            "communication": {
                "layers": {
                    "campus_chat": {"layer_id": "campus_chat", "generator": "watts_strogatz_small_world", "representation": "CSR_STATIC", "directed": False, "params": {"k": 6, "p_rewire": 0.15}, "p_deliver_bp": 9500}
                },
                "exposure_funnel": {"default_attention_slots": 5},
            },
            "observations": {
                "student_view": {"view_id": "student_view", "roles": ["student", "rumor_source"], "public_fields": ["debunk_issued", "adopted_fraction_bp"], "self_fields": ["believes_rumor", "trust_bp"], "layers": ["campus_chat"]},
            },
            "intents": {
                "share_signal": {"intent_type": "share_signal", "allowed_roles": ["student", "rumor_source"]},
            },
            "decisions": {
                "rumor_stance": {
                    "decision_id": "rumor_stance",
                    "roles": ["student", "rumor_source"],
                    "cognitive_mode": "declarative_algebra",
                    "observation_view": "student_view",
                    "allowed_intents": ["share_signal"],
                    "action_space": {"generator": "static_list", "candidates": [{"action_id": "observe", "intent_type": "share_signal", "payload": {"action": "OBSERVE"}}]},
                    "strategy": {"op": "preset.social_conformity@1", "choice": "argmax", "private_belief_expr": "0.5", "observed_majority_expr": "0.5"},
                }
            },
            "institutions": {
                "rumor_spread": {
                    "institution_id": "rumor_spread",
                    "kernel": "std.flow.contagion@1",
                    "intent_types": ["share_signal"],
                    "resource_scope": [],
                    "params": {"mode": "complex_contagion", "layer_id": "campus_chat", "state_field": "believes_rumor", "rule": "OR", "default_frac_thresh_bp": 2000, "default_abs_thresh": 1},
                }
            },
            "events": [{"event_id": "official_debunk", "kind": "emit", "topic": "public_patch", "tick": min(3, max(1, ticks - 1)), "payload": {"public_state": {"debunk_issued": True}}}],
        }

    if domain_id == "epidemic_npi":
        n_seed = max(2, n // 20)
        n_res = max(10, n - n_seed)
        base_pop["total_agents"] = n_res + n_seed
        base_pop["roles"] = {
            "resident": {"role_id": "resident", "name": "社区居民", "quota": n_res},
            "early_adopter": {"role_id": "early_adopter", "name": "早期防护/接种者", "quota": n_seed},
        }
        base_pop["strata"] = [
            {"name": "resident_stratum", "role": "resident", "prefix": "res", "weight": n_res, "attributes": {"npi_adopted": False, "frac_thresh_bp": 2500, "abs_thresh": 2}},
            {"name": "adopter_stratum", "role": "early_adopter", "prefix": "ea", "weight": n_seed, "attributes": {"npi_adopted": True, "frac_thresh_bp": 0, "abs_thresh": 0}},
        ]
        return {
            "ir_version": "1.3",
            "metadata": {"world_id": "nl_epidemic_npi_v13", "title": title, "description": prompt, "domain": "I", "root_seed": root_seed, "determinism_level": "R2_SEEDED_REEXEC"},
            "population": base_pop,
            "resources": {},
            "public_state": {"health_alert_level": 1, "adopted_fraction_bp": 0},
            "clock": {"unit": clock_unit, "total_ticks": ticks, "max_microsteps": 16},
            "communication": {
                "layers": {
                    "household_and_peer": {"layer_id": "household_and_peer", "generator": "watts_strogatz_small_world", "representation": "CSR_STATIC", "directed": False, "params": {"k": 6, "p_rewire": 0.2}, "p_deliver_bp": 9800}
                }
            },
            "observations": {
                "resident_view": {"view_id": "resident_view", "roles": ["resident", "early_adopter"], "public_fields": ["health_alert_level", "adopted_fraction_bp"], "self_fields": ["npi_adopted"], "layers": ["household_and_peer"]},
            },
            "intents": {"adopt_npi": {"intent_type": "adopt_npi", "allowed_roles": ["resident", "early_adopter"]}},
            "decisions": {
                "npi_choice": {
                    "decision_id": "npi_choice",
                    "roles": ["resident", "early_adopter"],
                    "cognitive_mode": "declarative_algebra",
                    "observation_view": "resident_view",
                    "allowed_intents": ["adopt_npi"],
                    "action_space": {"generator": "static_list", "candidates": [{"action_id": "check_peers", "intent_type": "adopt_npi", "payload": {"action": "CHECK"}}]},
                    "strategy": {"op": "preset.planned_behavior@1", "choice": "argmax"},
                }
            },
            "institutions": {
                "npi_contagion": {
                    "institution_id": "npi_contagion",
                    "kernel": "std.flow.contagion@1",
                    "intent_types": ["adopt_npi"],
                    "resource_scope": [],
                    "params": {"mode": "complex_contagion", "layer_id": "household_and_peer", "state_field": "npi_adopted", "rule": "OR", "default_frac_thresh_bp": 2500, "default_abs_thresh": 1},
                }
            },
            "events": [{"event_id": "cdc_broadcast", "kind": "emit", "topic": "public_patch", "tick": min(2, max(1, ticks - 1)), "payload": {"public_state": {"health_alert_level": 3}}}],
        }

    if domain_id == "academic_review":
        n_author = max(4, n // 4)
        n_rev = max(8, n - n_author)
        base_pop["total_agents"] = n_author + n_rev
        base_pop["roles"] = {
            "author": {"role_id": "author", "name": "论文作者", "quota": n_author},
            "reviewer": {"role_id": "reviewer", "name": "评审专家", "quota": n_rev},
        }
        base_pop["strata"] = [
            {"name": "author_stratum", "role": "author", "prefix": "auth", "weight": n_author, "attributes": {"quality_bp": 7800}},
            {"name": "reviewer_stratum", "role": "reviewer", "prefix": "rev", "weight": n_rev, "attributes": {"expertise_bp": 7000}},
        ]
        return {
            "ir_version": "1.3",
            "metadata": {"world_id": "nl_academic_review_v13", "title": title, "description": prompt, "domain": "L", "root_seed": root_seed, "determinism_level": "R2_SEEDED_REEXEC"},
            "population": base_pop,
            "resources": {},
            "public_state": {
                "contents": {
                    "paper_01": {"content_id": "paper_01", "author_id": "auth_0000", "quality_bp": 8400, "engagement_bp": 5500, "tags": ["nlp"], "created_tick": 0, "traffic_tier": "tier0"},
                    "paper_02": {"content_id": "paper_02", "author_id": "auth_0001", "quality_bp": 6200, "engagement_bp": 8200, "tags": ["trend"], "created_tick": 0, "traffic_tier": "tier0"},
                }
            },
            "clock": {"unit": clock_unit, "total_ticks": ticks, "max_microsteps": 16},
            "intents": {
                "browse_papers": {"intent_type": "browse_papers", "allowed_roles": ["reviewer", "author"]},
                "cast_review_vote": {"intent_type": "cast_review_vote", "allowed_roles": ["reviewer"]},
            },
            "decisions": {
                "browse_decision": {
                    "decision_id": "browse_decision",
                    "roles": ["reviewer", "author"],
                    "cognitive_mode": "declarative_algebra",
                    "allowed_intents": ["browse_papers"],
                    "action_space": {"generator": "static_list", "candidates": [{"action_id": "browse", "intent_type": "browse_papers", "payload": {"action": "BROWSE", "k": 2}, "outcomes": [{"prob": 1.0, "payoff": 1.0}]}]},
                    "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
                },
                "vote_decision": {
                    "decision_id": "vote_decision",
                    "roles": ["reviewer"],
                    "cognitive_mode": "declarative_algebra",
                    "allowed_intents": ["cast_review_vote"],
                    "action_space": {"generator": "static_list", "candidates": [
                        {"action_id": "accept", "intent_type": "cast_review_vote", "payload": {"proposal_id": "spotlight_rfc", "choice": "YES"}, "outcomes": [{"prob": 1.0, "payoff": 1.0}]},
                        {"action_id": "reject", "intent_type": "cast_review_vote", "payload": {"proposal_id": "spotlight_rfc", "choice": "NO"}, "outcomes": [{"prob": 1.0, "payoff": 0.4}]},
                    ]},
                    "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
                },
            },
            "institutions": {
                "paper_feed": {"institution_id": "paper_feed", "kernel": "std.rank.feed_exposure@1", "order": 1, "intent_types": ["browse_papers"], "resource_scope": [], "params": {"default_k": 2}},
                "review_panel": {"institution_id": "review_panel", "kernel": "std.vote.collective@1", "order": 2, "intent_types": ["cast_review_vote"], "resource_scope": [], "params": {"proposal_id": "spotlight_rfc", "quorum_bp": 5000, "threshold_bp": 5000}},
            },
        }

    if domain_id == "oss_governance":
        base_pop["roles"] = {"maintainer": {"role_id": "maintainer", "name": "社区维护者", "quota": n}}
        base_pop["strata"] = [{"name": "maintainer_stratum", "role": "maintainer", "prefix": "mnt", "weight": n, "attributes": {"merit_score": 70}}]
        return {
            "ir_version": "1.3",
            "metadata": {"world_id": "nl_oss_governance_v13", "title": title, "description": prompt, "domain": "G", "root_seed": root_seed, "determinism_level": "R2_SEEDED_REEXEC"},
            "population": base_pop,
            "resources": {},
            "public_state": {"rfc_status": "OPEN"},
            "clock": {"unit": clock_unit, "total_ticks": ticks, "max_microsteps": 16},
            "intents": {"rfc_ballot": {"intent_type": "rfc_ballot", "allowed_roles": ["maintainer"]}},
            "decisions": {
                "vote_rfc": {
                    "decision_id": "vote_rfc",
                    "roles": ["maintainer"],
                    "cognitive_mode": "declarative_algebra",
                    "allowed_intents": ["rfc_ballot"],
                    "action_space": {"generator": "static_list", "candidates": [
                        {"action_id": "yes", "intent_type": "rfc_ballot", "payload": {"proposal_id": "rfc_042", "choice": "YES"}, "outcomes": [{"prob": 1.0, "payoff": 1.0}]},
                        {"action_id": "no", "intent_type": "rfc_ballot", "payload": {"proposal_id": "rfc_042", "choice": "NO"}, "outcomes": [{"prob": 1.0, "payoff": 0.2}]},
                    ]},
                    "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
                }
            },
            "institutions": {
                "rfc_vote": {"institution_id": "rfc_vote", "kernel": "std.vote.collective@1", "intent_types": ["rfc_ballot"], "resource_scope": [], "params": {"proposal_id": "rfc_042", "quorum_bp": 5000, "threshold_bp": 6000}},
            },
        }

    if domain_id == "flood_evacuation":
        cap = max(5, n // 2)
        base_pop["roles"] = {"citizen": {"role_id": "citizen", "name": "待疏散居民", "quota": n}}
        base_pop["strata"] = [{"name": "citizen_stratum", "role": "citizen", "prefix": "cit", "weight": n, "attributes": {"vulnerability": 60}}]
        return {
            "ir_version": "1.3",
            "metadata": {"world_id": "nl_flood_evacuation_v13", "title": title, "description": prompt, "domain": "I", "root_seed": root_seed, "determinism_level": "R2_SEEDED_REEXEC"},
            "population": base_pop,
            "resources": {
                "shelter_spots": {"name": "shelter_spots", "asset": "spot", "kind": "CAPACITATED", "unit": "spot", "capacity": cap, "reset_each_tick": True}
            },
            "public_state": {"flood_warning": True},
            "clock": {"unit": clock_unit, "total_ticks": ticks, "max_microsteps": 16},
            "intents": {"request_shelter": {"intent_type": "request_shelter", "allowed_roles": ["citizen"]}},
            "decisions": {
                "evacuate": {
                    "decision_id": "evacuate",
                    "roles": ["citizen"],
                    "cognitive_mode": "declarative_algebra",
                    "allowed_intents": ["request_shelter"],
                    "action_space": {"generator": "static_list", "candidates": [{"action_id": "go_shelter", "intent_type": "request_shelter", "payload": {"qty": 1, "vulnerability": 60}, "outcomes": [{"prob": 1.0, "payoff": 1.0}]}]},
                    "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
                }
            },
            "institutions": {
                "shelter_dispatch": {
                    "institution_id": "shelter_dispatch",
                    "kernel": "std.allocate.capacity@1",
                    "intent_types": ["request_shelter"],
                    "resource_scope": ["shelter_spots"],
                    "params": {"resource_id": "shelter_spots", "capacity": cap, "method": "priority_score", "score_field": "vulnerability", "collect_fee": False},
                }
            },
        }

    # advisor_matching
    n_adv = max(3, n // 4)
    n_stu = max(6, n - n_adv)
    base_pop["total_agents"] = n_stu + n_adv
    base_pop["roles"] = {
        "grad_student": {"role_id": "grad_student", "name": "研究生", "quota": n_stu},
        "advisor": {"role_id": "advisor", "name": "导师", "quota": n_adv, "is_hub": True},
    }
    base_pop["strata"] = [
        {"name": "grad_stratum", "role": "grad_student", "prefix": "gs", "weight": n_stu, "attributes": {"side": "PROPOSER"}},
        {"name": "adv_stratum", "role": "advisor", "prefix": "adv", "weight": n_adv, "attributes": {"side": "RECEIVER", "capacity": 2}},
    ]
    adv_ids = [f"adv_{i:04d}" for i in range(n_adv)]
    stu_ids = [f"gs_{i:04d}" for i in range(n_stu)]
    return {
        "ir_version": "1.3",
        "metadata": {"world_id": "nl_advisor_matching_v13", "title": title, "description": prompt, "domain": "I", "root_seed": root_seed, "determinism_level": "R2_SEEDED_REEXEC"},
        "population": base_pop,
        "resources": {},
        "public_state": {"matching_cycle": "fall"},
        "clock": {"unit": clock_unit, "total_ticks": ticks, "max_microsteps": 16},
        "intents": {"submit_pref": {"intent_type": "submit_pref", "allowed_roles": ["grad_student", "advisor"]}},
        "decisions": {
            "student_pref": {
                "decision_id": "student_pref",
                "roles": ["grad_student"],
                "cognitive_mode": "declarative_algebra",
                "allowed_intents": ["submit_pref"],
                "action_space": {"generator": "static_list", "candidates": [{"action_id": "rank_adv", "intent_type": "submit_pref", "payload": {"side": "PROPOSER", "preferences": adv_ids}, "outcomes": [{"prob": 1.0, "payoff": 1.0}]}]},
                "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
            },
            "advisor_pref": {
                "decision_id": "advisor_pref",
                "roles": ["advisor"],
                "cognitive_mode": "declarative_algebra",
                "allowed_intents": ["submit_pref"],
                "action_space": {"generator": "static_list", "candidates": [{"action_id": "rank_stu", "intent_type": "submit_pref", "payload": {"side": "RECEIVER", "capacity": 2, "preferences": stu_ids}, "outcomes": [{"prob": 1.0, "payoff": 1.0}]}]},
                "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
            },
        },
        "institutions": {
            "advisor_match": {
                "institution_id": "advisor_match",
                "kernel": "std.match.bilateral@1",
                "intent_types": ["submit_pref"],
                "resource_scope": [],
                "params": {"market_id": "grad_advisor", "method": "deferred_acceptance", "settle_contracts": False},
            }
        },
    }


_TEMPLATE_BENCHMARK_FILES: dict[str, str] = {
    "wonderecon_macro": "wonderecon_macroeconomy.societyir.json",
    "custom_macro": "wonderecon_macroeconomy.societyir.json",
    "wonderecon_macroeconomy": "wonderecon_macroeconomy.societyir.json",
    "medical_insurance": "medical_insurance_reform.societyir.json",
    "xiaohongshu_feed": "xiaohongshu_media_feed.societyir.json",
    "collective_governance": "collective_governance_ostrom.societyir.json",
}

_RESOURCE_CATALOG: dict[str, dict[str, Any]] = {
    "cash": {
        "aliases": ("现金", "货币", "资金", "人民币", "cash", "money", "currency", "cny"),
        "spec": {
            "name": "cash",
            "asset": "cash",
            "kind": "CONSERVED",
            "unit": "CNY_cent",
            "scale": 2,
            "allow_negative": False,
            "system_accounts": {"@treasury": 0, "@tax_pool": 0, "@sink": 0},
        },
        "label_zh": "现金",
        "label_en": "Cash",
    },
    "goods_necessity": {
        "aliases": ("必需品", "日用品", "生活用品", "民生商品", "necessity", "staples", "necessities"),
        "spec": {
            "name": "goods_necessity",
            "asset": "goods_necessity",
            "kind": "CONSERVED",
            "unit": "unit",
            "scale": 0,
            "allow_negative": False,
            "system_accounts": {"@production_mint": 0},
        },
        "label_zh": "必需品",
        "label_en": "Necessity Goods",
    },
    "goods_luxury": {
        "aliases": ("奢侈品", "高端消费品", "可选消费", "高端商品", "luxury", "discretionary"),
        "spec": {
            "name": "goods_luxury",
            "asset": "goods_luxury",
            "kind": "CONSERVED",
            "unit": "unit",
            "scale": 0,
            "allow_negative": False,
            "system_accounts": {"@production_mint": 0},
        },
        "label_zh": "奢侈品",
        "label_en": "Luxury Goods",
    },
    "stock_necessity": {
        "aliases": ("股票", "权益", "股份", "必需品股票", "stock", "stocks", "equity", "equities", "shares"),
        "spec": {
            "name": "stock_necessity",
            "asset": "stock_necessity",
            "kind": "CONSERVED",
            "unit": "share",
            "scale": 0,
            "allow_negative": False,
        },
        "label_zh": "必需品股票",
        "label_en": "Necessity Equity",
    },
    "stock_luxury": {
        "aliases": ("股票", "权益", "高端股票", "奢侈品股票", "stock", "stocks", "equity", "equities", "shares"),
        "spec": {
            "name": "stock_luxury",
            "asset": "stock_luxury",
            "kind": "CONSERVED",
            "unit": "share",
            "scale": 0,
            "allow_negative": False,
        },
        "label_zh": "高端消费股票",
        "label_en": "Luxury Equity",
    },
    "gov_bond": {
        "aliases": ("国债", "债券", "公债", "bond", "bonds", "treasury bond"),
        "spec": {
            "name": "gov_bond",
            "asset": "gov_bond",
            "kind": "CONSERVED",
            "unit": "unit",
            "scale": 0,
            "allow_negative": False,
            "system_accounts": {"@treasury": 0},
        },
        "label_zh": "国债/债券",
        "label_en": "Government Bonds",
    },
    "carbon_credit": {
        "aliases": ("碳配额", "碳积分", "碳排放权", "carbon", "carbon credit"),
        "spec": {
            "name": "carbon_credit",
            "asset": "carbon_credit",
            "kind": "CONSERVED",
            "unit": "unit",
            "scale": 0,
            "allow_negative": False,
            "system_accounts": {"@treasury": 0},
        },
        "label_zh": "碳配额",
        "label_en": "Carbon Credits",
    },
    "compute_gpu": {
        "aliases": ("算力", "gpu", "算力配额", "compute"),
        "spec": {
            "name": "compute_gpu",
            "asset": "compute_gpu",
            "kind": "CONSERVED",
            "unit": "unit",
            "scale": 0,
            "allow_negative": False,
            "system_accounts": {"@treasury": 0},
        },
        "label_zh": "公共算力",
        "label_en": "Compute GPU",
    },
}


# ---------------------------------------------------------------------------
# Low-Level Extraction Helpers
# ---------------------------------------------------------------------------


def _clamp_int(val: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(val)))


def _num_from_str(token: str) -> int | None:
    if not token:
        return None
    return _parse_number_token(token)


def _float_from_str(token: str) -> float | None:
    cleaned = token.strip().replace(",", "")
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        ival = _parse_number_token(cleaned)
        return float(ival) if ival is not None else None


def _parse_ticks_and_unit(text: str) -> tuple[int | None, str | None]:
    """Extract (total_ticks, clock_unit) from Chinese or English NL text."""
    s = str(text or "").strip()
    if not s:
        return None, None

    # Direct integer input (e.g., from single field "16")
    if re.fullmatch(r"\d+", s):
        return _clamp_int(int(s), 1, 48), None

    patterns: tuple[tuple[str, str | None], ...] = (
        (rf"(?:连续|共|总计|模拟|运行|跑|仿真|持续)?\s*({_NUMBER_TOKEN_PATTERN})\s*(?:个)?月", "month"),
        (rf"(?:连续|共|总计|模拟|运行|跑|仿真|持续)?\s*({_NUMBER_TOKEN_PATTERN})\s*(?:天|日|个交易日)", "day"),
        (rf"(?:连续|共|总计|模拟|运行|跑|仿真|持续)?\s*({_NUMBER_TOKEN_PATTERN})\s*(?:周|星期)", "week"),
        (rf"(?:连续|共|总计|模拟|运行|跑|仿真|持续)?\s*({_NUMBER_TOKEN_PATTERN})\s*(?:期|步|轮|回合)", None),
        (rf"(?:for|run|simulate|over|total)?\s*({_NUMBER_TOKEN_PATTERN})\s*months?\b", "month"),
        (rf"(?:for|run|simulate|over|total)?\s*({_NUMBER_TOKEN_PATTERN})\s*days?\b", "day"),
        (rf"(?:for|run|simulate|over|total)?\s*({_NUMBER_TOKEN_PATTERN})\s*weeks?\b", "week"),
        (rf"(?:for|run|simulate|over|total)?\s*({_NUMBER_TOKEN_PATTERN})\s*(?:ticks?|steps?|periods?|rounds?|cycles?)\b", None),
    )

    # Guard against matching shock timings like "第5个月" or "month 4"
    cleaned = re.sub(r"第\s*(?:\d+|[一二两三四五六七八九十百]+)\s*(?:个)?(?:月|天|日|期|步|轮|周)", " ", s)
    cleaned = re.sub(r"\b(?:in|at|on)\s+(?:month|day|tick|step|period)\s+\d+\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:month|day|tick|step|period)\s+\d+\b", " ", cleaned, flags=re.IGNORECASE)

    for pat, unit in patterns:
        m = re.search(pat, cleaned, flags=re.IGNORECASE)
        if m:
            n = _num_from_str(m.group(1))
            if n is not None and n >= 1:
                return _clamp_int(n, 1, 48), unit
    return None, None


def _parse_seed(text: str) -> int | None:
    s = str(text or "").strip()
    if not s:
        return None
    if re.fullmatch(r"\d+", s):
        return int(s)
    m = re.search(r"(?:随机种子|种子|seed)\s*[=:：为]?\s*(\d+)", s, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None


def _parse_role_counts(text: str) -> dict[str, int]:
    """Extract macro role counts from natural language (e.g., '120个普通家庭、15家企业、2家银行和1家央行')."""
    s = str(text or "").strip()
    if not s:
        return {}

    counts: dict[str, int] = {}

    def _find_first(patterns: tuple[str, ...]) -> int | None:
        for pat in patterns:
            m = re.search(pat, s, flags=re.IGNORECASE)
            if m:
                v = _num_from_str(m.group(1))
                if v is not None and v > 0:
                    return v
        return None

    hh_lf = _find_first(
        (
            rf"({_NUMBER_TOKEN_PATTERN})\s*(?:个|户|名|位)?\s*(?:在职家庭|劳动力家庭|工薪家庭|上班族家庭|labor[- ]?force\s+households?)",
            rf"hh_lf\s*[=:：]\s*(\d+)",
        )
    )
    hh_nlf = _find_first(
        (
            rf"({_NUMBER_TOKEN_PATTERN})\s*(?:个|户|名|位)?\s*(?:非劳动力家庭|退休家庭|非劳动家庭|non[- ]?labor[- ]?force\s+households?)",
            rf"hh_nlf\s*[=:：]\s*(\d+)",
        )
    )
    hh_all = _find_first(
        (
            rf"({_NUMBER_TOKEN_PATTERN})\s*(?:个|户|名|位)?\s*(?:普通家庭|居民家庭|家庭|居民户|households?|families)",
        )
    )

    firm_nec = _find_first(
        (
            rf"({_NUMBER_TOKEN_PATTERN})\s*(?:家|个)?\s*(?:必需品企业|民生企业|日用品企业|基础消费企业|necessity\s+firms?|staples?\s+firms?)",
            rf"firm_nec\s*[=:：]\s*(\d+)",
        )
    )
    firm_lux = _find_first(
        (
            rf"({_NUMBER_TOKEN_PATTERN})\s*(?:家|个)?\s*(?:奢侈品企业|高端企业|高端消费企业|luxury\s+firms?)",
            rf"firm_lux\s*[=:：]\s*(\d+)",
        )
    )
    firm_all = _find_first(
        (
            rf"({_NUMBER_TOKEN_PATTERN})\s*(?:家|个)?\s*(?:企业|公司|厂商|工厂|firms?|companies|manufacturers?)",
        )
    )

    banks = _find_first(
        (
            rf"({_NUMBER_TOKEN_PATTERN})\s*(?:家|个)?\s*(?:商业银行|银行|commercial\s+banks?|banks?)",
            rf"\bbank\s*[=:：]\s*(\d+)",
        )
    )
    cb = _find_first(
        (
            rf"({_NUMBER_TOKEN_PATTERN})\s*(?:家|个)?\s*(?:央行|中央银行|人民银行|central\s+banks?|pboc)",
            rf"central_bank\s*[=:：]\s*(\d+)",
        )
    )
    gov = _find_first(
        (
            rf"({_NUMBER_TOKEN_PATTERN})\s*(?:家|个)?\s*(?:政府|财政署|财政部|税务局|governments?|treasury)",
            rf"government\s*[=:：]\s*(\d+)",
        )
    )

    if hh_lf is not None:
        counts["hh_lf"] = hh_lf
    if hh_nlf is not None:
        counts["hh_nlf"] = hh_nlf
    if hh_all is not None and hh_lf is None and hh_nlf is None:
        lf_n = max(1, int(round(hh_all * 0.72)))
        nlf_n = max(1, hh_all - lf_n) if hh_all >= 2 else 0
        if lf_n + nlf_n > hh_all and hh_all >= 2:
            lf_n = hh_all - nlf_n
        counts["hh_lf"] = lf_n
        if nlf_n > 0:
            counts["hh_nlf"] = nlf_n

    if firm_nec is not None:
        counts["firm_nec"] = firm_nec
    if firm_lux is not None:
        counts["firm_lux"] = firm_lux
    if firm_all is not None and firm_nec is None and firm_lux is None:
        if firm_all >= 2:
            lux_n = max(1, int(round(firm_all * 0.2)))
            nec_n = max(1, firm_all - lux_n)
            counts["firm_nec"] = nec_n
            counts["firm_lux"] = lux_n
        else:
            counts["firm_nec"] = firm_all

    if banks is not None:
        counts["bank"] = banks
    if cb is not None:
        counts["central_bank"] = cb
    if gov is not None:
        counts["government"] = gov

    return counts


def _parse_total_population(text: str) -> int | None:
    """Extract total population size N from Chinese or English NL text."""
    s = str(text or "").strip()
    if not s:
        return None
    if re.fullmatch(r"\d+", s):
        return _clamp_int(int(s), 16, 1000)

    patterns = (
        rf"(?:模拟|仿真|包含|共|总计|规模为?|人口|总人数)\s*({_NUMBER_TOKEN_PATTERN})\s*(?:名|个|位)?\s*(?:人|主体|居民|市民|参与者|代理|agents?|citizens?|residents?|people|participants?)?",
        rf"({_NUMBER_TOKEN_PATTERN})\s*(?:名|个|位)?\s*(?:人|主体|居民|市民|参与者|agents?|citizens?|residents?|people|participants?)",
        r"\b[nN]\s*=\s*(\d[\d,]*)",
    )
    for pat in patterns:
        m = re.search(pat, s, flags=re.IGNORECASE)
        if m:
            val = _num_from_str(m.group(1))
            if val is not None and val >= 10:
                return _clamp_int(val, 16, 1000)
    return None


def _parse_initial_rate_bp(text: str) -> int | None:
    """Extract baseline/initial policy rate in basis points."""
    s = str(text or "").strip()
    if not s:
        return None
    # Single-field percentage or bp value like "4.5%" or "450bp" or "450"
    m_single_pct = re.fullmatch(r"(\d+(?:\.\d+)?)\s*%", s)
    if m_single_pct:
        return _clamp_int(int(round(float(m_single_pct.group(1)) * 100)), 50, 2000)
    m_single_bp = re.fullmatch(r"(\d+)\s*(?:bp|bps|基点|个基点)?", s, flags=re.IGNORECASE)
    if m_single_bp:
        val = int(m_single_bp.group(1))
        return _clamp_int(val if val >= 25 else val * 100, 50, 2000)

    patterns_pct = (
        r"(?:初始|基准|政策|起始)(?:利率|贷款利率)(?:为|设为|调至|是|=|:|：)?\s*(\d+(?:\.\d+)?)\s*%",
        r"(?:initial|baseline|policy|starting)\s+(?:interest\s+)?rate(?:\s+of|\s+at|\s*=)?\s*(\d+(?:\.\d+)?)\s*%",
    )
    for pat in patterns_pct:
        m = re.search(pat, s, flags=re.IGNORECASE)
        if m:
            return _clamp_int(int(round(float(m.group(1)) * 100)), 50, 2000)

    patterns_bp = (
        r"(?:初始|基准|政策)(?:利率)(?:为|设为|=|:|：)?\s*(\d+)\s*(?:bp|bps|个?基点)",
        r"(?:initial|baseline|policy)\s+rate(?:\s+of|\s+at|\s*=)?\s*(\d+)\s*(?:bp|bps)",
    )
    for pat in patterns_bp:
        m = re.search(pat, s, flags=re.IGNORECASE)
        if m:
            return _clamp_int(int(m.group(1)), 50, 2000)
    return None


def _parse_rate_shocks(text: str) -> list[dict[str, Any]]:
    """Extract all monetary rate hike/cut shocks with (tick, delta_bp, direction)."""
    s = str(text or "").strip()
    if not s:
        return []

    shocks: list[dict[str, Any]] = []
    seen_spans: set[tuple[int, int]] = set()

    def _add_shock(tick_val: int | None, dir_sign: int, mag_raw: str, unit: str, span: tuple[int, int]) -> None:
        if tick_val is None or tick_val < 0:
            return
        if any(not (span[1] <= a or span[0] >= b) for a, b in seen_spans):
            return
        mag_f = _float_from_str(mag_raw)
        if mag_f is None or mag_f <= 0:
            return
        u = (unit or "").lower()
        if "%" in u or "百分" in u or "pct" in u or "percent" in u:
            bp = int(round(mag_f * 100))
        else:
            bp = int(round(mag_f)) if mag_f >= 5 else int(round(mag_f * 100))
        bp = _clamp_int(bp, 5, 1000)
        delta_bp = dir_sign * bp
        seen_spans.add(span)
        shocks.append(
            {
                "tick": tick_val,
                "delta_bp": delta_bp,
                "direction": "hike" if delta_bp >= 0 else "cut",
                "magnitude_bp": abs(delta_bp),
            }
        )

    # Pattern 1 (Chinese): 第4个月央行加息75个基点 / 第8个月再加息50bp / 第5个月降息0.5%
    zh_pat = re.compile(
        rf"第\s*({_NUMBER_TOKEN_PATTERN})\s*(?:个)?(?:月|期|步|天|日|轮)\s*"
        r"(?:央行|人行|政策|再|继续|紧急|再次|又|将|突然)?\s*"
        r"(?:央行|人行|政策|再|继续|紧急|再次|又|将|突然)?\s*"
        r"(加息|升息|上调利率|提息|降息|减息|下调利率)\s*"
        r"(?:了|约|至多)?\s*(\d+(?:\.\d+)?)\s*(?:个)?(bp|bps|基点|%|百分点)",
        flags=re.IGNORECASE,
    )
    for m in zh_pat.finditer(s):
        tk = _num_from_str(m.group(1))
        verb = m.group(2)
        sign = -1 if any(k in verb for k in ("降", "减", "下调")) else 1
        _add_shock(tk, sign, m.group(3), m.group(4), m.span())

    # Pattern 2 (Chinese): 第5个月加息 (without explicit magnitude -> default 50bp)
    zh_no_mag_pat = re.compile(
        rf"第\s*({_NUMBER_TOKEN_PATTERN})\s*(?:个)?(?:月|期|步|天|日|轮)\s*"
        r"(?:央行|人行|再|继续|紧急|再次)?\s*(加息|升息|降息|减息)(?!\s*\d)",
        flags=re.IGNORECASE,
    )
    for m in zh_no_mag_pat.finditer(s):
        tk = _num_from_str(m.group(1))
        verb = m.group(2)
        sign = -1 if any(k in verb for k in ("降", "减")) else 1
        _add_shock(tk, sign, "50", "bp", m.span())

    # Pattern 3 (English): "75bp rate hike in month 4" / "hike 50bp at month 8" / "cut 0.5% in tick 6"
    en_pat_a = re.compile(
        r"(\d+(?:\.\d+)?)\s*(bp|bps|%|percent(?:age)?\s*points?)\s*"
        r"(?:rate\s+)?(hike|raise|increase|tightening|cut|reduction|decrease)\s*"
        r"(?:in|at|on)\s+(?:month|tick|step|period|day)\s*(\d+)",
        flags=re.IGNORECASE,
    )
    for m in en_pat_a.finditer(s):
        verb = m.group(3).lower()
        sign = -1 if verb in ("cut", "reduction", "decrease") else 1
        _add_shock(int(m.group(4)), sign, m.group(1), m.group(2), m.span())

    # Pattern 4 (English): "month 4 rate hike 75bp" / "at tick 8 hike rates by 50 bps"
    en_pat_b = re.compile(
        r"(?:in|at|on)?\s*(?:month|tick|step|period|day)\s*(\d+)\s*[,:]?\s*"
        r"(?:central\s+bank\s+|pboc\s+)?(?:rate\s+)?(hike|raise|raises|increase|cut|cuts|lower|decrease)s?\s*"
        r"(?:rates?\s*)?(?:by\s+)?(\d+(?:\.\d+)?)\s*(bp|bps|%|percent(?:age)?\s*points?)",
        flags=re.IGNORECASE,
    )
    for m in en_pat_b.finditer(s):
        verb = m.group(2).lower()
        sign = -1 if any(k in verb for k in ("cut", "lower", "decrease")) else 1
        _add_shock(int(m.group(1)), sign, m.group(3), m.group(4), m.span())

    # Pattern 5 (English): "hike 75bp at month 4" / "rate cut 50 bps in tick 6"
    en_pat_c = re.compile(
        r"(?:rate\s+)?(hike|raise|increase|cut|lower|decrease)s?\s*(?:rates?\s*)?(?:by\s+)?"
        r"(\d+(?:\.\d+)?)\s*(bp|bps|%|percent(?:age)?\s*points?)\s*"
        r"(?:in|at|on)\s+(?:month|tick|step|period|day)\s*(\d+)",
        flags=re.IGNORECASE,
    )
    for m in en_pat_c.finditer(s):
        verb = m.group(1).lower()
        sign = -1 if any(k in verb for k in ("cut", "lower", "decrease")) else 1
        _add_shock(int(m.group(4)), sign, m.group(2), m.group(3), m.span())

    shocks.sort(key=lambda x: x["tick"])
    return shocks


def _parse_tax_and_constraints(text: str) -> dict[str, int]:
    """Extract tax rates (PIT, VAT, CIT) and policy clamp limits in bp."""
    s = str(text or "").strip()
    if not s:
        return {}

    out: dict[str, int] = {}

    def _extract_pct_bp(patterns: tuple[str, ...], lo: int = 0, hi: int = 6000) -> int | None:
        for pat in patterns:
            m = re.search(pat, s, flags=re.IGNORECASE)
            if m:
                val = _float_from_str(m.group(1))
                if val is not None:
                    return _clamp_int(int(round(val * 100)), lo, hi)
        return None

    pit_bp = _extract_pct_bp(
        (
            r"(?:个税|个人所得税)(?:降到|降至|调至|调到|提高到|升至|设为|为|率)?\s*(\d+(?:\.\d+)?)\s*%",
            r"\b(?:pit|personal\s+income\s+tax|income\s+tax)\s*(?:to|at|of|=|:)?\s*(\d+(?:\.\d+)?)\s*%",
        )
    )
    if pit_bp is not None:
        out["pit_bp"] = pit_bp

    vat_bp = _extract_pct_bp(
        (
            r"(?:消费税|增值税|流转税)(?:降到|降至|调至|调到|提高到|升至|设为|为|率)?\s*(\d+(?:\.\d+)?)\s*%",
            r"\b(?:vat|consumption\s+tax|sales\s+tax)\s*(?:to|at|of|=|:)?\s*(\d+(?:\.\d+)?)\s*%",
        )
    )
    if vat_bp is not None:
        out["vat_bp"] = vat_bp

    cit_bp = _extract_pct_bp(
        (
            r"(?:企业所得税|公司税)(?:降到|降至|调至|调到|提高到|升至|设为|为|率)?\s*(\d+(?:\.\d+)?)\s*%",
            r"\b(?:cit|corporate\s+(?:income\s+)?tax)\s*(?:to|at|of|=|:)?\s*(\d+(?:\.\d+)?)\s*%",
        )
    )
    if cit_bp is not None:
        out["cit_bp"] = cit_bp

    m_liq = re.search(
        r"(?:流动性上限|流动性限额|liquidity\s*(?:clamp|limit|cap))\s*[=:：为至到]?\s*(\d+)\s*(?:bp|bps|基点)?",
        s,
        flags=re.IGNORECASE,
    )
    if m_liq:
        out["cb_liquidity_clamp_bp"] = _clamp_int(int(m_liq.group(1)), 50, 1000)

    return out


def _parse_resources_list(text: str) -> dict[str, dict[str, Any]]:
    """Parse NL resource list like '现金、必需品、奢侈品、股票' into conserved SocietyIR resources."""
    s = str(text or "").strip().lower()
    if not s:
        return {}

    matched: dict[str, dict[str, Any]] = {}
    for res_id, info in _RESOURCE_CATALOG.items():
        if any(alias.lower() in s for alias in info["aliases"]):
            matched[res_id] = copy.deepcopy(info["spec"])
    return matched


def _build_macro_rate_events(
    shocks: list[dict[str, Any]],
    *,
    base_rate_bp: int = 510,
    total_ticks: int = 13,
) -> list[dict[str, Any]]:
    """Convert extracted rate shocks into canonical SocietyIR `public_patch` events."""
    events: list[dict[str, Any]] = []
    cur_rate = _clamp_int(base_rate_bp, 50, 1500)
    has_tick0 = any(sh["tick"] == 0 for sh in shocks)

    if not has_tick0:
        cur_dep = max(25, cur_rate - 275)
        events.append(
            {
                "event_id": "nl_policy_baseline_tick_0",
                "kind": "emit",
                "topic": "public_patch",
                "tick": 0,
                "payload": {
                    "public_state": {
                        "policy_rate_bp": cur_rate,
                        "loan_rate_bp": cur_rate,
                        "deposit_rate_bp": cur_dep,
                        "mortgage_rate_bp": cur_rate + 20,
                    },
                    "label_zh": f"初始基准利率设定 {cur_rate / 100:.2f}%",
                    "label_en": f"Baseline Policy Rate {cur_rate / 100:.2f}%",
                },
            }
        )

    for idx, sh in enumerate(shocks):
        tk = _clamp_int(int(sh["tick"]), 0, max(0, total_ticks - 1))
        delta = int(sh["delta_bp"])
        cur_rate = _clamp_int(cur_rate + delta, 50, 1500)
        cur_dep = max(25, cur_rate - 275)
        cur_mort = cur_rate + 20
        act_zh = f"加息{abs(delta)}bp" if delta >= 0 else f"降息{abs(delta)}bp"
        act_en = f"Rate Hike +{abs(delta)}bp" if delta >= 0 else f"Rate Cut -{abs(delta)}bp"
        events.append(
            {
                "event_id": f"nl_rate_shock_{idx}_tick_{tk}",
                "kind": "emit",
                "topic": "public_patch",
                "tick": tk,
                "payload": {
                    "public_state": {
                        "policy_rate_bp": cur_rate,
                        "loan_rate_bp": cur_rate,
                        "deposit_rate_bp": cur_dep,
                        "mortgage_rate_bp": cur_mort,
                    },
                    "label_zh": f"第{tk}月央行{act_zh}至 {cur_rate / 100:.2f}%",
                    "label_en": f"Month {tk} {act_en} to {cur_rate / 100:.2f}%",
                },
            }
        )
    return events


def _scale_wonderecon_strata(
    spec: dict[str, Any],
    *,
    role_counts: dict[str, int] | None = None,
    total_agents_target: int | None = None,
) -> dict[str, int]:
    """Safely update WonderEcon strata weights while keeping exact quota balance and all core roles."""
    pop = spec.setdefault("population", {})
    strata = pop.get("strata") or []
    by_role: dict[str, dict[str, Any]] = {
        str(st.get("role")): st for st in strata if isinstance(st, dict) and st.get("role")
    }

    current_weights = {r: int(st.get("weight", 1)) for r, st in by_role.items()}
    new_weights = dict(current_weights)

    if role_counts:
        for role_id, cnt in role_counts.items():
            if role_id in new_weights:
                new_weights[role_id] = max(1, int(cnt))
        # Ensure institutional nodes stay >= 1 so all 10 WonderEcon stages execute cleanly
        for req_role in ("central_bank", "government", "bank", "firm_nec", "hh_lf"):
            if req_role in new_weights:
                new_weights[req_role] = max(1, new_weights[req_role])
    elif total_agents_target is not None:
        target = _clamp_int(total_agents_target, 16, 1000)
        fixed_inst = {
            "central_bank": 1,
            "government": 1,
            "bank": max(2, int(round(target * 2 / 156))) if target >= 40 else 1,
            "firm_lux": max(2, int(round(target * 2 / 156))) if target >= 40 else 1,
            "firm_nec": max(4, int(round(target * 10 / 156))) if target >= 30 else 2,
        }
        inst_sum = sum(v for k, v in fixed_inst.items() if k in new_weights)
        hh_budget = max(4, target - inst_sum)
        lf_n = max(2, int(round(hh_budget * 100 / 140)))
        nlf_n = max(1, hh_budget - lf_n)
        # Reconcile exact total
        diff = target - (inst_sum + lf_n + nlf_n)
        lf_n = max(1, lf_n + diff)
        for k, v in fixed_inst.items():
            if k in new_weights:
                new_weights[k] = v
        if "hh_lf" in new_weights:
            new_weights["hh_lf"] = lf_n
        if "hh_nlf" in new_weights:
            new_weights["hh_nlf"] = nlf_n

    total = 0
    for r, st in by_role.items():
        w = max(1, int(new_weights.get(r, 1)))
        st["weight"] = w
        total += w

    pop["size"] = total
    pop["total_agents"] = total
    return {r: int(st["weight"]) for r, st in by_role.items()}


def _detect_zero_asset_domain(
    nl_prompt: str,
    nl_fields: Mapping[str, Any],
    base_template: str,
    enable_resources: Any,
) -> str | None:
    """Detect pure zero-asset social simulation domains when no money/macro signals exist."""
    tpl = (base_template or "").strip().lower()
    if tpl in ("wonderecon_macro", "custom_macro", "wonderecon_macroeconomy", "medical_insurance", "xiaohongshu_feed", "collective_governance"):
        return None
    if tpl in _ZERO_ASSET_DOMAIN_KEYWORDS:
        return tpl

    combined = " ".join(
        str(x)
        for x in (
            nl_prompt,
            nl_fields.get("metadata.title"),
            nl_fields.get("metadata.description"),
            nl_fields.get("events.shocks_nl"),
            nl_fields.get("institutions.primary_mechanism"),
        )
        if x
    ).strip()
    low = combined.lower()
    if not low:
        return None

    macro_hits = sum(1 for kw in _MACRO_KEYWORDS if kw in low)
    if macro_hits > 0 and enable_resources is not False:
        return None
    if _has_money_signal(low) and enable_resources is not False:
        return None

    # Score zero-asset domains (check specific domains before generic campus_rumor)
    best_dom: str | None = None
    best_score = 0
    for dom, kws in _ZERO_ASSET_DOMAIN_KEYWORDS.items():
        score = sum(1 for kw in kws if kw in low)
        if score > best_score:
            best_score = score
            best_dom = dom
    if best_dom is not None and best_score >= 1:
        return best_dom

    # Explicit enable_resources=False without matching macro/money defaults to a zero-asset social template
    if enable_resources is False:
        mech = str(nl_fields.get("institutions.primary_mechanism") or "").upper()
        if "K7" in mech:
            return "oss_governance"
        if "K5" in mech:
            return "advisor_matching"
        if "K2" in mech:
            return "flood_evacuation"
        if "K6" in mech:
            return "academic_review"
        return "campus_rumor"
    return None


def _should_use_macro_template(
    nl_prompt: str,
    base_template: str,
    nl_fields: Mapping[str, Any],
) -> tuple[bool, str]:
    """Decide whether to build atop WonderEcon macro template or route to non-macro compile_from_nl."""
    tpl = (base_template or "").strip().lower()
    prompt_low = (nl_prompt or "").lower()

    # Explicit non-macro benchmark template
    if tpl in ("medical_insurance", "xiaohongshu_feed", "collective_governance"):
        return False, tpl

    macro_hits = sum(1 for kw in _MACRO_KEYWORDS if kw in prompt_low)
    non_macro_scores: dict[str, int] = {
        arch: sum(1 for kw in kws if kw in prompt_low)
        for arch, kws in _NON_MACRO_DOMAIN_KEYWORDS.items()
    }
    best_non_macro = max(non_macro_scores, key=lambda k: non_macro_scores[k])
    best_non_macro_score = non_macro_scores[best_non_macro]

    # If the prompt strongly names a non-macro domain (e.g., hospital triage, xiaohongshu feed,
    # ostrom commons, rumor debunking) and has NO macro signals, route to compile_from_nl!
    if best_non_macro_score >= 1 and macro_hits == 0 and tpl != "custom_macro":
        return False, best_non_macro

    # If user explicitly asked for macro template or provided macro signals / macro nl_fields
    if tpl in ("wonderecon_macro", "custom_macro", "wonderecon_macroeconomy") or macro_hits > 0:
        return True, "wonderecon_macro"

    # If prompt is empty and nl_fields exist, default to universal macro template
    if not prompt_low.strip():
        return True, "wonderecon_macro"

    return False, best_non_macro if best_non_macro_score > 0 else "auto"


def _apply_custom_personas(spec: dict[str, Any], custom_personas: Any) -> int:
    if not isinstance(custom_personas, list) or not custom_personas:
        return 0
    valid = [p for p in custom_personas if isinstance(p, Mapping)]
    if not valid:
        return 0
    pop = spec.get("population")
    if not isinstance(pop, dict):
        return 0
    avg_s2 = sum(float(p.get("s2_deliberation_rate", 0.52)) for p in valid) / len(valid)
    avg_ra = sum(float(p.get("risk_aversion", 0.55)) for p in valid) / len(valid)
    inst_roles = {"central_bank", "government", "bank", "hospital", "regulator", "platform", "platform_algo", "official_media"}
    strata = pop.get("strata")
    if isinstance(strata, list):
        for st in strata:
            if isinstance(st, dict) and str(st.get("role", "")) not in inst_roles:
                attrs = st.setdefault("attributes", {})
                attrs["cohort_s2_rate"] = round(avg_s2, 3)
                attrs["cohort_risk_aversion"] = round(avg_ra, 3)
                attrs["custom_persona_count"] = len(valid)
    return len(valid)


def _derive_title(nl_prompt: str, default_title: str) -> str:
    text = re.sub(r"\s+", " ", (nl_prompt or "").strip())
    if not text:
        return default_title
    # Strip trailing punctuation and keep concise human title
    title = text[:64].rstrip("，。,.；; ")
    return title if len(title) >= 4 else default_title


# ---------------------------------------------------------------------------
# Public API 1: Single-Field Live NL-to-JSON Translation
# ---------------------------------------------------------------------------


def translate_nl_field_value(field_path: str, nl_text: str) -> dict[str, Any]:
    """Translate a single natural-language field input into structured SocietyIR JSON."""
    path = str(field_path or "").strip()
    raw = str(nl_text or "").strip()
    warnings: list[str] = []

    if not path:
        return {
            "ok": False,
            "field_path": path,
            "nl_text": raw,
            "parsed_value": None,
            "summary_zh": "缺少字段路径 field_path",
            "summary_en": "Missing field_path",
            "warnings": ["Empty field_path"],
        }

    # 1. clock.total_ticks
    if path in ("clock.total_ticks", "total_ticks", "clock"):
        ticks, unit = _parse_ticks_and_unit(raw)
        if ticks is None:
            ticks = 13
            warnings.append("未能解析步数，已回退默认值 13")
        unit_zh = {"month": "个月", "day": "天", "week": "周"}.get(unit or "", "期")
        val: Any = ticks if path != "clock" else {"unit": unit or "month", "total_ticks": ticks}
        return {
            "ok": True,
            "field_path": path,
            "nl_text": raw,
            "parsed_value": val,
            "unit": unit,
            "summary_zh": f"识别期数: {ticks}{unit_zh}",
            "summary_en": f"Parsed horizon: {ticks} {unit or 'ticks'}",
            "warnings": warnings,
        }

    # 2. metadata.root_seed
    if path in ("metadata.root_seed", "root_seed"):
        seed = _parse_seed(raw)
        if seed is None:
            seed = 100000 + int(hashlib.sha256(raw.encode("utf-8")).hexdigest()[:6], 16) % 899999
            warnings.append("未找到显式数字种子，已按文本哈希生成确定性种子")
        return {
            "ok": True,
            "field_path": path,
            "nl_text": raw,
            "parsed_value": seed,
            "summary_zh": f"识别随机种子: {seed}",
            "summary_en": f"Parsed root seed: {seed}",
            "warnings": warnings,
        }

    # 3. metadata.title / metadata.description
    if path in ("metadata.title", "metadata.description", "title"):
        val_str = raw or "Custom SocietyIR World"
        return {
            "ok": True,
            "field_path": path,
            "nl_text": raw,
            "parsed_value": val_str,
            "summary_zh": f"识别标题/说明: {val_str[:32]}",
            "summary_en": f"Parsed title/description: {val_str[:48]}",
            "warnings": warnings,
        }

    # 4. population.roles / population.total_agents / population.strata
    if path in ("population.roles", "population.strata", "population", "population.total_agents"):
        role_counts = _parse_role_counts(raw)
        total_n = _parse_total_population(raw)
        if path == "population.total_agents" and total_n is not None and not role_counts:
            return {
                "ok": True,
                "field_path": path,
                "nl_text": raw,
                "parsed_value": total_n,
                "summary_zh": f"识别总人口: {total_n}人",
                "summary_en": f"Parsed total population: {total_n} agents",
                "warnings": warnings,
            }
        if role_counts:
            role_names = {
                "hh_lf": "Labor-Force Household",
                "hh_nlf": "Non-Labor-Force Household",
                "firm_nec": "Necessity Firm",
                "firm_lux": "Luxury Firm",
                "bank": "Commercial Bank",
                "central_bank": "Central Bank",
                "government": "Government",
            }
            roles_spec = {
                r: {
                    "role_id": r,
                    "name": role_names.get(r, r),
                    **({"is_hub": True} if r in ("bank", "central_bank", "government") else {}),
                    "count": cnt,
                }
                for r, cnt in role_counts.items()
            }
            tot = sum(role_counts.values())
            zh_parts = [f"{r}={cnt}" for r, cnt in role_counts.items()]
            return {
                "ok": True,
                "field_path": path,
                "nl_text": raw,
                "parsed_value": roles_spec,
                "strata_weights": role_counts,
                "total_agents": tot,
                "summary_zh": f"识别角色结构: 共{tot}人 ({', '.join(zh_parts)})",
                "summary_en": f"Parsed role roster: {tot} agents ({', '.join(zh_parts)})",
                "warnings": warnings,
            }
        if total_n is not None:
            return {
                "ok": True,
                "field_path": path,
                "nl_text": raw,
                "parsed_value": {"total_agents": total_n},
                "total_agents": total_n,
                "summary_zh": f"识别人口规模: {total_n}人",
                "summary_en": f"Parsed population size: {total_n} agents",
                "warnings": warnings,
            }
        warnings.append("未识别出具体人数或角色，保持默认人口配置")
        return {
            "ok": True,
            "field_path": path,
            "nl_text": raw,
            "parsed_value": {},
            "summary_zh": "沿用默认人口结构",
            "summary_en": "Keeping default population structure",
            "warnings": warnings,
        }

    # 5. events / events.emit
    if path in ("events", "events.emit", "shocks"):
        base_r = _parse_initial_rate_bp(raw) or 510
        shocks = _parse_rate_shocks(raw)
        if shocks:
            max_t = max(sh["tick"] for sh in shocks)
            ev_list = _build_macro_rate_events(shocks, base_rate_bp=base_r, total_ticks=max(13, max_t + 2))
            ticks_str = "/".join(str(sh["tick"]) for sh in shocks)
            details_zh = "、".join(
                f"第{sh['tick']}月{'加息' if sh['delta_bp'] >= 0 else '降息'}{abs(sh['delta_bp'])}bp"
                for sh in shocks
            )
            details_en = ", ".join(
                f"M{sh['tick']} {'+' if sh['delta_bp'] >= 0 else '-'}{abs(sh['delta_bp'])}bp"
                for sh in shocks
            )
            return {
                "ok": True,
                "field_path": path,
                "nl_text": raw,
                "parsed_value": ev_list,
                "shocks": shocks,
                "summary_zh": f"识别冲击 ({ticks_str}月): {details_zh}",
                "summary_en": f"Parsed shocks: {details_en}",
                "warnings": warnings,
            }
        warnings.append("未识别出具体利率冲击条款，保留基准冲击日程")
        return {
            "ok": True,
            "field_path": path,
            "nl_text": raw,
            "parsed_value": [],
            "shocks": [],
            "summary_zh": "未检测到自定义冲击，使用默认日程",
            "summary_en": "No custom shocks detected; keeping default schedule",
            "warnings": warnings,
        }

    # 6. resources / resources_nl
    if path in ("resources", "resources_nl") or path.startswith("resources."):
        low_raw = raw.lower()
        if low_raw in ("无", "无资源", "零资产", "不需要", "none", "zero", "zero assets", "no resources", "{}", "[]"):
            return {
                "ok": True,
                "field_path": path,
                "nl_text": raw,
                "parsed_value": {},
                "summary_zh": "零资产模式：不启用货币或资源账本",
                "summary_en": "Zero-asset mode: no currency or ledger resources enabled",
                "warnings": warnings,
            }
        if path == "resources_nl":
            parsed_nl = _parse_resources_nl(raw)
            res_map = parsed_nl["resources"]
            return {
                "ok": True,
                "field_path": path,
                "nl_text": raw,
                "parsed_value": res_map,
                "no_money": parsed_nl["no_money"],
                "taxes": parsed_nl["taxes"],
                "summary_zh": f"解析有限资源规则: {', '.join(res_map.keys())}" if res_map else "未识别出有限资源",
                "summary_en": f"Parsed resource rules: {', '.join(res_map.keys())}" if res_map else "No scarce resources parsed",
                "warnings": warnings,
            }
        res_map = _parse_resources_list(raw)
        if not res_map:
            warnings.append("未识别出已知守恒资产，保留默认设置")
            return {
                "ok": True,
                "field_path": path,
                "nl_text": raw,
                "parsed_value": {},
                "summary_zh": "未启用额外资源账本",
                "summary_en": "No extra ledger resources enabled",
                "warnings": warnings,
            }
        zh_names = [_RESOURCE_CATALOG[k]["label_zh"] for k in res_map if k in _RESOURCE_CATALOG]
        en_names = [_RESOURCE_CATALOG[k]["label_en"] for k in res_map if k in _RESOURCE_CATALOG]
        return {
            "ok": True,
            "field_path": path,
            "nl_text": raw,
            "parsed_value": res_map,
            "summary_zh": f"识别守恒资源: {'、'.join(zh_names)}",
            "summary_en": f"Parsed conserved resources: {', '.join(en_names)}",
            "warnings": warnings,
        }

    # 7. constraints / taxes
    if path in ("constraints", "constraints.hard", "taxes") or "pit_bp" in path or "vat_bp" in path or "cit_bp" in path:
        parsed_tax = _parse_tax_and_constraints(raw)
        if not parsed_tax and re.fullmatch(r"\d+(?:\.\d+)?\s*%?", raw):
            v = _float_from_str(raw.rstrip("%"))
            if v is not None:
                bp_v = _clamp_int(int(round(v * 100)) if "%" in raw or v <= 60 else int(round(v)), 0, 6000)
                if "pit" in path:
                    parsed_tax["pit_bp"] = bp_v
                elif "vat" in path:
                    parsed_tax["vat_bp"] = bp_v
                elif "cit" in path:
                    parsed_tax["cit_bp"] = bp_v
        parts_zh = []
        parts_en = []
        if "pit_bp" in parsed_tax:
            parts_zh.append(f"个税 {parsed_tax['pit_bp'] / 100:.1f}%")
            parts_en.append(f"PIT {parsed_tax['pit_bp'] / 100:.1f}%")
        if "vat_bp" in parsed_tax:
            parts_zh.append(f"消费/增值税 {parsed_tax['vat_bp'] / 100:.1f}%")
            parts_en.append(f"VAT {parsed_tax['vat_bp'] / 100:.1f}%")
        if "cit_bp" in parsed_tax:
            parts_zh.append(f"企业所得税 {parsed_tax['cit_bp'] / 100:.1f}%")
            parts_en.append(f"CIT {parsed_tax['cit_bp'] / 100:.1f}%")
        if "cb_liquidity_clamp_bp" in parsed_tax:
            parts_zh.append(f"流动性限额 ±{parsed_tax['cb_liquidity_clamp_bp']}bp")
            parts_en.append(f"Liquidity clamp ±{parsed_tax['cb_liquidity_clamp_bp']}bp")
        return {
            "ok": True,
            "field_path": path,
            "nl_text": raw,
            "parsed_value": parsed_tax,
            "summary_zh": f"识别税制/约束: {'，'.join(parts_zh)}" if parts_zh else "保持默认约束与税率",
            "summary_en": f"Parsed tax/constraints: {', '.join(parts_en)}" if parts_en else "Keeping default constraints",
            "warnings": warnings,
        }

    # 8. public_state / policy_rate_bp
    if path.startswith("public_state") or "policy_rate" in path:
        rate_bp = _parse_initial_rate_bp(raw)
        if rate_bp is not None:
            ps_patch = {
                "policy_rate_bp": rate_bp,
                "loan_rate_bp": rate_bp,
                "deposit_rate_bp": max(25, rate_bp - 275),
                "mortgage_rate_bp": rate_bp + 20,
            }
            val_out: Any = rate_bp if path.endswith("policy_rate_bp") else ps_patch
            return {
                "ok": True,
                "field_path": path,
                "nl_text": raw,
                "parsed_value": val_out,
                "summary_zh": f"识别初始利率: {rate_bp / 100:.2f}%",
                "summary_en": f"Parsed initial policy rate: {rate_bp / 100:.2f}%",
                "warnings": warnings,
            }

    # Generic fallback: numeric or literal string
    if re.fullmatch(r"-?\d+", raw):
        num_v = int(raw)
        return {
            "ok": True,
            "field_path": path,
            "nl_text": raw,
            "parsed_value": num_v,
            "summary_zh": f"设置 {path} = {num_v}",
            "summary_en": f"Set {path} = {num_v}",
            "warnings": warnings,
        }

    return {
        "ok": True,
        "field_path": path,
        "nl_text": raw,
        "parsed_value": raw,
        "summary_zh": f"设置 {path} = {raw[:40]}",
        "summary_en": f"Set {path} = {raw[:40]}",
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Public API 2: Full NL-to-SocietyIR Compilation
# ---------------------------------------------------------------------------


def compile_nl_to_societyir(payload: Mapping[str, Any] | str | None) -> dict[str, Any]:
    """Compile natural-language prompt & field inputs into a validated SocietyIR JSON spec."""
    if isinstance(payload, str):
        data: dict[str, Any] = {"nl_prompt": payload}
    else:
        data = dict(payload or {})

    nl_prompt = str(data.get("nl_prompt") or data.get("prompt") or "").strip()
    base_template = str(data.get("base_template") or data.get("preset_id") or "").strip()
    raw_nl_fields = data.get("nl_fields")
    nl_fields: dict[str, Any] = dict(raw_nl_fields) if isinstance(raw_nl_fields, Mapping) else {}
    custom_personas = data.get("custom_personas") or data.get("personas") or []

    warnings: list[str] = []
    summary_zh: list[str] = []
    summary_en: list[str] = []
    field_updates: dict[str, Any] = {}

    enable_resources_flag = data.get("enable_resources", nl_fields.get("enable_resources"))
    resources_nl_text = str(data.get("resources_nl") or nl_fields.get("resources_nl") or "").strip()
    zero_asset_domain = _detect_zero_asset_domain(
        nl_prompt, nl_fields, base_template, enable_resources_flag
    )
    # If caller enabled resources solely for a non-monetary capacitated quota (e.g. "三甲医院每日限号30个"),
    # route cleanly to a zero-cash capacitated v1.3 spec instead of injecting macro cash!
    if zero_asset_domain is None and enable_resources_flag is True and resources_nl_text:
        parsed_r_probe = _parse_resources_nl(resources_nl_text)
        macro_hits_probe = sum(1 for kw in _MACRO_KEYWORDS if kw in nl_prompt.lower())
        if parsed_r_probe["capacitated_ids"] and (parsed_r_probe["no_money"] or (not parsed_r_probe["has_money"] and macro_hits_probe == 0)):
            zero_asset_domain = "flood_evacuation"

    # ------------------------------------------------------------------
    # Branch 0: Zero-Asset Social Worlds (SocietyIR v1.3, NO fake cash!)
    # ------------------------------------------------------------------
    if zero_asset_domain is not None:
        ticks_from_field, unit_from_field = _parse_ticks_and_unit(str(nl_fields.get("clock.total_ticks") or ""))
        ticks_from_prompt, unit_from_prompt = _parse_ticks_and_unit(nl_prompt)
        ticks_n = (
            _clamp_int(int(data["total_ticks"]), 2, 48)
            if data.get("total_ticks") is not None
            else (ticks_from_field or ticks_from_prompt or 8)
        )
        unit_n = str(
            nl_fields.get("clock.unit")
            or unit_from_field
            or unit_from_prompt
            or "day"
        )
        pop_n = (
            _parse_total_population(str(nl_fields.get("population.persondb_source.sample_size") or nl_fields.get("population.total_agents") or nl_fields.get("population") or ""))
            or (int(data["population_size"]) if data.get("population_size") is not None else None)
            or _parse_total_population(nl_prompt)
            or 40
        )
        seed_val = (
            int(data["root_seed"])
            if data.get("root_seed") is not None
            else (_parse_seed(str(nl_fields.get("metadata.root_seed") or "")) or _parse_seed(nl_prompt) or 202601)
        )
        title_val = str(nl_fields.get("metadata.title") or "").strip() or _derive_title(nl_prompt, zero_asset_domain)
        persondb_src = data.get("persondb_source") or nl_fields.get("population.persondb_source")

        spec = _build_zero_asset_nl_spec(
            zero_asset_domain,
            title=title_val,
            total_agents=pop_n,
            total_ticks=ticks_n,
            clock_unit=unit_n,
            root_seed=seed_val,
            prompt=nl_prompt or title_val,
            persondb_source=persondb_src if isinstance(persondb_src, Mapping) else None,
        )
        # If this is a non-monetary clinic/quota world via resources_nl, cleanly swap placeholder shelter_spots
        if enable_resources_flag is True and resources_nl_text:
            pr = _parse_resources_nl(resources_nl_text)
            if pr["capacitated_ids"] and pr["capacitated_ids"][0] != "shelter_spots" and "shelter_spots" in spec.get("resources", {}):
                cid = pr["capacitated_ids"][0]
                cspec = pr["resources"][cid]
                spec["resources"] = {cid: cspec}
                spec["metadata"]["world_id"] = f"nl_{cid}_v13"
                for idef in spec.get("institutions", {}).values():
                    if idef.get("kernel") == "std.allocate.capacity@1":
                        idef["resource_scope"] = [cid]
                        idef["params"]["resource_id"] = cid
                        idef["params"]["capacity"] = int(cspec["capacity"])
                        idef["params"]["collect_fee"] = False
        za_zh_labels = {
            "campus_rumor": "校园谣言与信任流失（零资产 K8）",
            "epidemic_npi": "疫情防护行为与疫苗犹豫（零资产 K8）",
            "academic_review": "学术同行评审与研究跟风（零资产 K6+K7）",
            "oss_governance": "开源社区维护者 RFC 投票（零资产 K7）",
            "flood_evacuation": "有限名额容量分配（无现金 K2 容量）",
            "advisor_matching": "研究生导师稳定双选匹配（零资产 K5）",
        }
        actual_n = int(spec["population"]["total_agents"])
        summary_zh = [
            f"识别零资产社会领域: {za_zh_labels.get(zero_asset_domain, zero_asset_domain)}",
            f"识别人口: {actual_n}人（未注入虚拟现金）",
            f"识别期数: {ticks_n} ({unit_n})",
        ]
        summary_en = [
            f"Detected zero-asset domain: {zero_asset_domain}",
            f"Population: {actual_n} agents (no fake cash injected)",
            f"Horizon: {ticks_n} {unit_n}s",
        ]
        field_updates = {
            "metadata.title": title_val,
            "metadata.root_seed": seed_val,
            "clock.total_ticks": ticks_n,
            "clock.unit": unit_n,
            "population.total_agents": actual_n,
            "domain_archetype": zero_asset_domain,
            "enable_resources": bool(enable_resources_flag) if isinstance(enable_resources_flag, bool) else False,
        }
        _apply_research_grade_config(
            spec,
            data,
            nl_fields,
            summary_zh=summary_zh,
            summary_en=summary_en,
            field_updates=field_updates,
            warnings=warnings,
        )
        compiled = compile_world(spec)
        return {
            "ok": True,
            "world_spec": compiled.raw_spec,
            "base_template": zero_asset_domain,
            "domain_archetype": zero_asset_domain,
            "extracted_summary_zh": summary_zh,
            "extracted_summary_en": summary_en,
            "field_updates": field_updates,
            "valid": True,
            "ir_digest": compiled.ir_digest,
            "warnings": warnings,
        }

    use_macro, routed_domain = _should_use_macro_template(nl_prompt, base_template, nl_fields)

    # ------------------------------------------------------------------
    # Branch A: Non-Macro Custom Prompt -> societyir.compiler.nl_compiler
    # ------------------------------------------------------------------
    if not use_macro:
        effective_prompt = nl_prompt or " ".join(str(v) for v in nl_fields.values() if v)
        if not effective_prompt.strip():
            effective_prompt = "模拟医院门诊改革与患者排队分流"

        nl_res = compile_from_nl(effective_prompt, dry_run_ticks=0)
        if nl_res.compiled_world is not None:
            spec = copy.deepcopy(nl_res.compiled_world.raw_spec)
        else:
            # Fallback to canonical benchmark matching domain
            bench = _TEMPLATE_BENCHMARK_FILES.get(routed_domain, "medical_insurance_reform.societyir.json")
            spec = load_benchmark_spec(bench)
            warnings.append("已回退至最匹配的领域标准基准模板")

        archetype = nl_res.domain_archetype
        extracted_params = dict(nl_res.extracted_params)

        # Apply explicit nl_fields overrides on non-macro spec
        if "metadata.title" in nl_fields and str(nl_fields["metadata.title"]).strip():
            title_val = str(nl_fields["metadata.title"]).strip()
            spec.setdefault("metadata", {})["title"] = title_val
            field_updates["metadata.title"] = title_val
        elif nl_prompt:
            derived_t = _derive_title(nl_prompt, str(spec.get("metadata", {}).get("title", archetype)))
            spec.setdefault("metadata", {})["title"] = derived_t
            field_updates["metadata.title"] = derived_t

        if "clock.total_ticks" in nl_fields:
            t_res = translate_nl_field_value("clock.total_ticks", str(nl_fields["clock.total_ticks"]))
            if isinstance(t_res.get("parsed_value"), int):
                spec.setdefault("clock", {})["total_ticks"] = t_res["parsed_value"]
                field_updates["clock.total_ticks"] = t_res["parsed_value"]
        elif data.get("total_ticks") is not None:
            tk = _clamp_int(int(data["total_ticks"]), 1, 48)
            spec.setdefault("clock", {})["total_ticks"] = tk
            field_updates["clock.total_ticks"] = tk

        if "metadata.root_seed" in nl_fields:
            s_res = translate_nl_field_value("metadata.root_seed", str(nl_fields["metadata.root_seed"]))
            if isinstance(s_res.get("parsed_value"), int):
                spec.setdefault("metadata", {})["root_seed"] = s_res["parsed_value"]
                field_updates["metadata.root_seed"] = s_res["parsed_value"]
        elif data.get("root_seed") is not None:
            sd = int(data["root_seed"])
            spec.setdefault("metadata", {})["root_seed"] = sd
            field_updates["metadata.root_seed"] = sd

        n_pers = _apply_custom_personas(spec, custom_personas)
        _apply_research_grade_config(
            spec,
            data,
            nl_fields,
            summary_zh=summary_zh,
            summary_en=summary_en,
            field_updates=field_updates,
            warnings=warnings,
        )
        compiled = compile_world(spec)

        pop_n = int((spec.get("population") or {}).get("total_agents", (spec.get("population") or {}).get("size", 0)))
        ticks_n = int((spec.get("clock") or {}).get("total_ticks", 10))
        field_updates.setdefault("clock.total_ticks", ticks_n)
        field_updates.setdefault("population.total_agents", pop_n)
        field_updates["domain_archetype"] = archetype

        arch_zh_map = {
            "medical_insurance": "医疗保险与门诊分流",
            "xiaohongshu_media": "社交平台算法信息流",
            "collective_governance": "公共资源与集体治理",
            "labor_matching": "劳动力/住房双边匹配",
            "opinion_contagion": "舆论扩散与辟谣机制",
            "stock_exchange": "证券撮合交易市场",
        }
        summary_zh.append(f"识别领域: {arch_zh_map.get(archetype, archetype)}")
        summary_en.append(f"Detected domain: {archetype}")
        if pop_n > 0:
            summary_zh.append(f"识别人口: {pop_n}人")
            summary_en.append(f"Population: {pop_n} agents")
        summary_zh.append(f"识别期数: {ticks_n}期")
        summary_en.append(f"Horizon: {ticks_n} ticks")
        if extracted_params.get("event_day") is not None:
            ed = extracted_params["event_day"]
            summary_zh.append(f"识别政策/冲击节点: 第{ed}期")
            summary_en.append(f"Policy/event trigger: tick {ed}")
        if n_pers > 0:
            summary_zh.append(f"注入自定义人格: {n_pers}位")
            summary_en.append(f"Injected custom personas: {n_pers}")

        return {
            "ok": True,
            "world_spec": compiled.raw_spec,
            "base_template": archetype,
            "domain_archetype": archetype,
            "extracted_summary_zh": summary_zh,
            "extracted_summary_en": summary_en,
            "field_updates": field_updates,
            "valid": True,
            "ir_digest": compiled.ir_digest,
            "warnings": warnings,
        }

    # ------------------------------------------------------------------
    # Branch B: Universal Macro Template (WonderEcon SocietyIR v1.2)
    # ------------------------------------------------------------------
    spec = load_benchmark_spec("wonderecon_macroeconomy.societyir.json")
    resolved_template = "custom_macro" if base_template == "custom_macro" else "wonderecon_macro"

    # 1. Title & description
    title_raw = str(nl_fields.get("metadata.title") or "").strip()
    if title_raw:
        spec["metadata"]["title"] = title_raw
        field_updates["metadata.title"] = title_raw
        summary_zh.append(f"实验名称: {title_raw}")
        summary_en.append(f"Title: {title_raw}")
    elif nl_prompt:
        derived_title = _derive_title(nl_prompt, spec["metadata"]["title"])
        spec["metadata"]["title"] = derived_title
        spec["metadata"]["description"] = f"NL-compiled SocietyIR v1.2 macro world: {nl_prompt}"
        field_updates["metadata.title"] = derived_title

    # 2. Seed
    seed_val = _parse_seed(str(nl_fields.get("metadata.root_seed") or "")) or _parse_seed(nl_prompt)
    if data.get("root_seed") is not None:
        seed_val = int(data["root_seed"])
    if seed_val is not None:
        spec["metadata"]["root_seed"] = seed_val
        field_updates["metadata.root_seed"] = seed_val

    # 3. Clock (total_ticks & unit)
    ticks_from_field, unit_from_field = _parse_ticks_and_unit(str(nl_fields.get("clock.total_ticks") or ""))
    ticks_from_prompt, unit_from_prompt = _parse_ticks_and_unit(nl_prompt)
    explicit_ticks = (
        _clamp_int(int(data["total_ticks"]), 1, 48)
        if data.get("total_ticks") is not None
        else (ticks_from_field or ticks_from_prompt)
    )
    clock_unit = unit_from_field or unit_from_prompt or str(spec["clock"].get("unit", "month"))
    total_ticks = explicit_ticks if explicit_ticks is not None else int(spec["clock"]["total_ticks"])
    spec["clock"]["unit"] = clock_unit
    spec["clock"]["total_ticks"] = total_ticks
    field_updates["clock.total_ticks"] = total_ticks
    if clock_unit != "month":
        field_updates["clock.unit"] = clock_unit

    # 4. Population (roles breakdown OR total population scaling)
    roles_field_text = str(nl_fields.get("population.roles") or nl_fields.get("population.strata") or "")
    pop_field_text = str(nl_fields.get("population.total_agents") or nl_fields.get("population") or "")

    role_counts = _parse_role_counts(roles_field_text) or _parse_role_counts(nl_prompt)
    total_pop_req = (
        _parse_total_population(pop_field_text)
        or (int(data["population_size"]) if data.get("population_size") is not None else None)
        or (_parse_total_population(nl_prompt) if not role_counts else None)
    )

    if role_counts:
        final_weights = _scale_wonderecon_strata(spec, role_counts=role_counts)
        field_updates["population.roles"] = final_weights
        field_updates["population.total_agents"] = spec["population"]["total_agents"]
    elif total_pop_req is not None:
        final_weights = _scale_wonderecon_strata(spec, total_agents_target=total_pop_req)
        field_updates["population.total_agents"] = spec["population"]["total_agents"]
        field_updates["population.roles"] = final_weights
    else:
        final_weights = {
            str(st["role"]): int(st["weight"])
            for st in spec["population"]["strata"]
            if isinstance(st, Mapping)
        }

    pop_total = int(spec["population"]["total_agents"])
    hh_sum = final_weights.get("hh_lf", 0) + final_weights.get("hh_nlf", 0)
    firm_sum = final_weights.get("firm_nec", 0) + final_weights.get("firm_lux", 0)
    bank_sum = final_weights.get("bank", 0)
    summary_zh.append(f"识别人口: {pop_total}人 ({hh_sum}家庭 / {firm_sum}企业 / {bank_sum}银行 / 央行+财政)")
    summary_en.append(f"Population: {pop_total} agents ({hh_sum} HH / {firm_sum} firms / {bank_sum} banks / CB+Gov)")

    unit_zh = {"month": "个月", "day": "天", "week": "周"}.get(clock_unit, "期")
    summary_zh.append(f"识别期数: {total_ticks}{unit_zh}")
    summary_en.append(f"Horizon: {total_ticks} {clock_unit}s")

    # 5. Initial policy rate & public_state
    rate_field_text = str(nl_fields.get("public_state.policy_rate_bp") or nl_fields.get("public_state") or "")
    init_rate_bp = _parse_initial_rate_bp(rate_field_text) or _parse_initial_rate_bp(nl_prompt)
    base_rate_bp = init_rate_bp if init_rate_bp is not None else 510
    if init_rate_bp is not None:
        spec["public_state"]["policy_rate_bp"] = init_rate_bp
        spec["public_state"]["loan_rate_bp"] = init_rate_bp
        spec["public_state"]["deposit_rate_bp"] = max(25, init_rate_bp - 275)
        spec["public_state"]["mortgage_rate_bp"] = init_rate_bp + 20
        field_updates["public_state.policy_rate_bp"] = init_rate_bp
        summary_zh.append(f"识别初始利率: {init_rate_bp / 100:.2f}%")
        summary_en.append(f"Initial policy rate: {init_rate_bp / 100:.2f}%")

    # 6. Events / Rate shocks
    events_field_text = str(nl_fields.get("events.emit") or nl_fields.get("events") or "")
    shocks = _parse_rate_shocks(events_field_text) or _parse_rate_shocks(nl_prompt)
    if shocks:
        max_shock_tick = max(sh["tick"] for sh in shocks)
        if explicit_ticks is None and max_shock_tick >= total_ticks:
            total_ticks = _clamp_int(max_shock_tick + 3, 1, 48)
            spec["clock"]["total_ticks"] = total_ticks
            field_updates["clock.total_ticks"] = total_ticks
        ev_list = _build_macro_rate_events(shocks, base_rate_bp=base_rate_bp, total_ticks=total_ticks)
        spec["events"] = ev_list
        field_updates["events"] = ev_list
        shock_desc_zh = "、".join(
            f"第{sh['tick']}月{'加息' if sh['delta_bp'] >= 0 else '降息'}{abs(sh['delta_bp'])}bp"
            for sh in shocks
        )
        shock_desc_en = ", ".join(
            f"M{sh['tick']} {'+' if sh['delta_bp'] >= 0 else '-'}{abs(sh['delta_bp'])}bp"
            for sh in shocks
        )
        summary_zh.append(f"识别冲击: {shock_desc_zh}")
        summary_en.append(f"Rate shocks: {shock_desc_en}")
    else:
        # Keep default PBOC schedule (trim events beyond total_ticks)
        kept = [ev for ev in spec.get("events", []) if int(ev.get("tick", 0)) < total_ticks]
        if init_rate_bp is not None and kept and int(kept[0].get("tick", -1)) == 0:
            ps0 = kept[0].setdefault("payload", {}).setdefault("public_state", {})
            ps0["policy_rate_bp"] = init_rate_bp
            ps0["loan_rate_bp"] = init_rate_bp
            ps0["deposit_rate_bp"] = max(25, init_rate_bp - 275)
            ps0["mortgage_rate_bp"] = init_rate_bp + 20
        spec["events"] = kept
        hike_ticks = [str(ev["tick"]) for ev in kept if int(ev.get("tick", 0)) > 0]
        if hike_ticks:
            summary_zh.append(f"沿用基准冲击: 第{'/'.join(hike_ticks)}月加息")
            summary_en.append(f"Default PBOC hikes at months {'/'.join(hike_ticks)}")

    # 7. Constraints & taxes (PIT, VAT, CIT, liquidity clamp)
    constraints_text = " ".join(
        str(x)
        for x in (
            nl_fields.get("constraints"),
            nl_fields.get("constraints.hard"),
            nl_fields.get("taxes"),
            nl_prompt,
        )
        if x
    )
    tax_updates = _parse_tax_and_constraints(constraints_text)
    if tax_updates:
        insts = spec.get("institutions") or {}
        bs_params = (insts.get("inst_balance_sheet") or {}).get("params")
        if isinstance(bs_params, dict):
            if "pit_bp" in tax_updates:
                bs_params["pit_bp"] = tax_updates["pit_bp"]
                field_updates["institutions.inst_balance_sheet.params.pit_bp"] = tax_updates["pit_bp"]
            if "cit_bp" in tax_updates:
                bs_params["cit_bp"] = tax_updates["cit_bp"]
                field_updates["institutions.inst_balance_sheet.params.cit_bp"] = tax_updates["cit_bp"]
        if "vat_bp" in tax_updates:
            for g_inst in ("inst_goods_necessity", "inst_goods_luxury"):
                gp = (insts.get(g_inst) or {}).get("params")
                if isinstance(gp, dict):
                    gp["vat_bp"] = tax_updates["vat_bp"]
            field_updates["institutions.inst_goods_necessity.params.vat_bp"] = tax_updates["vat_bp"]
            field_updates["institutions.inst_goods_luxury.params.vat_bp"] = tax_updates["vat_bp"]
        if "cb_liquidity_clamp_bp" in tax_updates:
            lim = tax_updates["cb_liquidity_clamp_bp"]
            for hc in (spec.get("constraints") or {}).get("hard", []):
                if isinstance(hc, dict) and hc.get("id") == "cb_liquidity_clamp":
                    hc["expr"] = f"intent.liquidity_bp >= -{lim} and intent.liquidity_bp <= {lim}"
                    hc["min_expr"] = str(-lim)
                    hc["max_expr"] = str(lim)
            field_updates["constraints.cb_liquidity_clamp_bp"] = lim

        tx_zh: list[str] = []
        tx_en: list[str] = []
        if "pit_bp" in tax_updates:
            tx_zh.append(f"个税 {tax_updates['pit_bp'] / 100:.1f}%")
            tx_en.append(f"PIT {tax_updates['pit_bp'] / 100:.1f}%")
        if "vat_bp" in tax_updates:
            tx_zh.append(f"消费/增值税 {tax_updates['vat_bp'] / 100:.1f}%")
            tx_en.append(f"VAT {tax_updates['vat_bp'] / 100:.1f}%")
        if "cit_bp" in tax_updates:
            tx_zh.append(f"企业税 {tax_updates['cit_bp'] / 100:.1f}%")
            tx_en.append(f"CIT {tax_updates['cit_bp'] / 100:.1f}%")
        if "cb_liquidity_clamp_bp" in tax_updates:
            tx_zh.append(f"流动性限额 ±{tax_updates['cb_liquidity_clamp_bp']}bp")
            tx_en.append(f"Liquidity clamp ±{tax_updates['cb_liquidity_clamp_bp']}bp")
        summary_zh.append(f"识别税制/约束: {'，'.join(tx_zh)}")
        summary_en.append(f"Tax/constraints: {', '.join(tx_en)}")

    # 8. Resources (conserved assets)
    res_field_text = str(nl_fields.get("resources") or "")
    if res_field_text.strip():
        parsed_res = _parse_resources_list(res_field_text)
        if parsed_res:
            existing_res = spec.setdefault("resources", {})
            fp_raw = spec.setdefault("metadata", {}).get("fixed_point_scale")
            if isinstance(fp_raw, dict):
                fp_scale = fp_raw
            else:
                fp_scale = {"default": int(fp_raw)} if isinstance(fp_raw, int) else {}
                spec["metadata"]["fixed_point_scale"] = fp_scale
            invariants = spec.setdefault("invariants", [])
            inv_assets = {str(inv.get("asset")) for inv in invariants if isinstance(inv, Mapping)}
            added_extra: list[str] = []
            for r_id, r_spec in parsed_res.items():
                if r_id not in existing_res:
                    existing_res[r_id] = copy.deepcopy(r_spec)
                    fp_scale[r_id] = int(r_spec.get("scale", 0))
                    if r_id not in inv_assets:
                        invariants.append({"invariant_id": f"bal_{r_id}", "kind": "balanced_journal", "asset": r_id})
                        inv_assets.add(r_id)
                    # Ensure every stratum ledger initializes the new conserved asset to 0
                    for st in spec["population"]["strata"]:
                        if isinstance(st, dict):
                            st.setdefault("ledgers", {}).setdefault(r_id, 0)
                    added_extra.append(r_id)
            field_updates["resources"] = list(parsed_res.keys())
            res_zh = [_RESOURCE_CATALOG[k]["label_zh"] for k in parsed_res if k in _RESOURCE_CATALOG]
            res_en = [_RESOURCE_CATALOG[k]["label_en"] for k in parsed_res if k in _RESOURCE_CATALOG]
            summary_zh.append(f"识别守恒资源: {'、'.join(res_zh)}")
            summary_en.append(f"Conserved resources: {', '.join(res_en)}")
            if added_extra:
                summary_zh.append(f"扩展账本资产: {', '.join(added_extra)}")
                summary_en.append(f"Extended ledger assets: {', '.join(added_extra)}")

    # 9. Custom personas
    n_pers = _apply_custom_personas(spec, custom_personas)
    if n_pers > 0:
        summary_zh.append(f"注入自定义人格: {n_pers}位")
        summary_en.append(f"Injected custom personas: {n_pers}")

    # 9b. Research-grade Step 3/4/5 config (social_circles, cross_circle_density, rules, charts, A/B)
    _apply_research_grade_config(
        spec,
        data,
        nl_fields,
        summary_zh=summary_zh,
        summary_en=summary_en,
        field_updates=field_updates,
        warnings=warnings,
    )

    # 10. Validate through real SocietyIR v1.3 compiler!
    compiled = compile_world(spec)

    return {
        "ok": True,
        "world_spec": compiled.raw_spec,
        "base_template": resolved_template,
        "domain_archetype": "wonderecon_macro",
        "extracted_summary_zh": summary_zh,
        "extracted_summary_en": summary_en,
        "field_updates": field_updates,
        "valid": True,
        "ir_digest": compiled.ir_digest,
        "warnings": warnings,
    }


__all__ = [
    "compile_nl_to_societyir",
    "translate_nl_field_value",
]
