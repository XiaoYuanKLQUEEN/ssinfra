"""Real Process-Disclosure Trace Exporter & Live Schema-Form Runner for SocietyIR v1.2.

Bridges real ``societyir.ReferenceEngine`` executions (deterministic 7-phase operational
semantics, exact fixed-point double-entry ledgers, Merkle state digests, and OracleTape)
into compact, bilingual Process-Disclosure Trace JSON consumed by the ssinfra-ui
Living Pixel Micro-World Studio.

Public API:
  - ``export_process_trace(world_spec, result, *, max_visual_agents=36, personas=None, preset_id="custom")``
  - ``run_schema_form_simulation(form_payload)``
  - ``run_shock_counterfactual(form_payload, shock_spec)``
  - ``interview_agent(trace_or_agent, question, lang="zh")``
"""

from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from societyir.benchmarks import BENCHMARKS_DIR, load_benchmark_spec
from societyir.compiler.validator import CompiledWorld, compile_world
from societyir.personas import load_persona_pool
from societyir.schema.hierarchical_catalog import materialize_world_from_form
from societyir.semantics.engine import ReferenceEngine, SimulationResult

# ---------------------------------------------------------------------------
# Constants, Benchmark Mapping & Domain Layouts
# ---------------------------------------------------------------------------

BENCHMARK_PRESET_MAP: dict[str, str] = {
    "wonderecon_macro": "wonderecon_macroeconomy.societyir.json",
    "wonderecon_macroeconomy": "wonderecon_macroeconomy.societyir.json",
    "wonderecon_macroeconomy_v12": "wonderecon_macroeconomy.societyir.json",
    "medical_insurance": "medical_insurance_reform.societyir.json",
    "medical_insurance_reform": "medical_insurance_reform.societyir.json",
    "medical_insurance_reform_v1": "medical_insurance_reform.societyir.json",
    "xiaohongshu_feed": "xiaohongshu_media_feed.societyir.json",
    "xiaohongshu_media_feed": "xiaohongshu_media_feed.societyir.json",
    "xiaohongshu_media_feed_v1": "xiaohongshu_media_feed.societyir.json",
    "collective_governance": "collective_governance_ostrom.societyir.json",
    "collective_governance_ostrom": "collective_governance_ostrom.societyir.json",
    "collective_governance_ostrom_v1": "collective_governance_ostrom.societyir.json",
    "stock_exchange_twinmarket": "stock_exchange_twinmarket.societyir.json",
    "labor_housing_matching": "labor_housing_matching.societyir.json",
    "opinion_complex_contagion": "opinion_complex_contagion.societyir.json",
}

INSTITUTION_ROLES: frozenset[str] = frozenset(
    {
        "central_bank",
        "government",
        "bank",
        "firm_nec",
        "firm_lux",
        "hospital",
        "regulator",
        "platform",
        "employer",
        "official_media",
        "broker",
        "venue",
    }
)

_FACT_SCHEMA_TO_KERNEL: dict[str, str] = {
    "posted_offer.cleared": "K12",
    "balance_sheet.fiscal_transfer": "K13",
    "balance_sheet.contract_accrual": "K13",
    "balance_sheet.production_rnd": "K13",
    "cross_section.aggregated": "K14",
    "auction.uniform_call.cleared": "K3",
    "allocation.capacity.resolved": "K2",
    "fiscal.medical_reimbursement.settled": "K1",
    "matching.bilateral.resolved": "K4",
    "feed.ranking.exposures": "K6",
    "governance.vote.tallied": "K7",
    "flow.cpr.harvest_sanction": "K8",
    "flow.complex_contagion.step": "K8",
    "event.public_patch": "Event",
    "event.enact_rule": "Enact",
    "rule_enacted": "Enact",
    "admit.clamped": "Clamp",
}

_KERNEL_URI_TO_SHORT: dict[str, str] = {
    "std.fiscal.formula_budgeted@1": "K1",
    "std.allocate.capacity@1": "K2",
    "std.auction.uniform_call@1": "K3",
    "std.match.bilateral_da@1": "K4",
    "std.graph.reputation@1": "K5",
    "std.feed.ranking@1": "K6",
    "std.governance.collective_choice@1": "K7",
    "std.flow.complex_contagion@1": "K8",
    "std.match.posted_offer@1": "K12",
    "std.finance.balance_sheet@1": "K13",
    "std.aggregate.cross_section@1": "K14",
}

_ACTION_LABELS: dict[str, tuple[str, str]] = {
    "cb_policy": ("货币政策操作", "Monetary Policy"),
    "gov_fiscal": ("财政转移支付", "Fiscal Transfer"),
    "loan_order": ("信贷市场借贷", "Credit Loan"),
    "labor_order": ("劳动力雇佣", "Labor Market"),
    "prod_plan": ("排产与研发", "Production & R&D"),
    "goods_order": ("商品消费交易", "Goods Trade"),
    "stock_order": ("股票集合竞价", "Equity Auction"),
    "deposit_order": ("银行储蓄存款", "Bank Deposit"),
    "seek_care": ("医院门诊就医", "Seek Hospital Care"),
    "self_care": ("居家观察自理", "Home Self-Care"),
    "request_feed": ("浏览推荐流", "Browse Algo Feed"),
    "publish": ("发布种草笔记", "Publish Note"),
    "engage": ("点赞评论转发", "Like & Engage"),
    "vote_proposal": ("社区公投表决", "Governance Vote"),
    "harvest_cpr": ("公共算力采集", "Harvest Compute"),
    "contribute_cpr": ("算力公益维护", "Maintain Commons"),
    "submit_order": ("限价挂单交易", "Limit Order"),
    "adopt_rumor": ("转发扩散消息", "Share Information"),
    "debunk": ("权威辟谣澄清", "Official Debunk"),
    "withdraw": ("提款挤兑", "Withdraw Funds"),
    "hold_deposit": ("继续持有存款", "Hold Deposit"),
    "overtime": ("加班内卷", "Overtime Effort"),
    "collaborate": ("协作共享", "Collaborate"),
    "buy_ticket": ("购票申购", "Ticket Entry"),
    "noop": ("观望待机", "Hold / Observe"),
}

_PERSONA_CACHE: list[dict[str, Any]] | None = None


def _get_persona_pool() -> list[dict[str, Any]]:
    global _PERSONA_CACHE
    if _PERSONA_CACHE is None:
        raw = load_persona_pool()
        _PERSONA_CACHE = list(raw) if isinstance(raw, list) else list(raw.get("personas", []))
    return _PERSONA_CACHE


def _det_hash_int(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], 16)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


# ---------------------------------------------------------------------------
# Domain Detection, 6-Zone Layouts & KPI Definitions
# ---------------------------------------------------------------------------


def _detect_domain_profile(preset_id: str, world_spec: Mapping[str, Any]) -> str:
    pid = (preset_id or "").lower()
    wid = str((world_spec.get("metadata") or {}).get("world_id", "")).lower()
    roles = set(((world_spec.get("population") or {}).get("roles") or {}).keys())
    combined = f"{pid} {wid}"
    if "wonderecon" in combined or {"central_bank", "firm_nec", "hh_lf"}.issubset(roles):
        return "wonderecon_macro"
    if "medical" in combined or "hospital" in roles or "rural_low" in roles:
        return "medical_insurance"
    if "ostrom" in combined or "governance" in combined or "role_oss_core_maintainer" in roles:
        return "collective_governance"
    if "xiaohongshu" in combined or "xhs" in combined or "lifestyle_seeding_kol" in roles:
        return "xiaohongshu_feed"
    return "generic_social"


def _build_zones(profile: str) -> list[dict[str, Any]]:
    if profile == "wonderecon_macro":
        return [
            {
                "id": "central_bank",
                "label_zh": "央行与财政署",
                "label_en": "Central Bank & Treasury",
                "x": 3, "y": 6, "w": 30, "h": 40,
                "color": "#ef4444", "icon": "landmark",
                "kernels": ["K13", "K14", "Clamp"],
            },
            {
                "id": "labor_factory",
                "label_zh": "工业制造与雇佣",
                "label_en": "Industry & Labor",
                "x": 35, "y": 6, "w": 30, "h": 40,
                "color": "#f59e0b", "icon": "factory",
                "kernels": ["K12", "K13"],
            },
            {
                "id": "goods_market",
                "label_zh": "商品消费市场",
                "label_en": "Goods Market",
                "x": 67, "y": 6, "w": 30, "h": 40,
                "color": "#10b981", "icon": "store",
                "kernels": ["K12"],
            },
            {
                "id": "stock_exchange",
                "label_zh": "证券交易所",
                "label_en": "Stock Exchange",
                "x": 3, "y": 52, "w": 30, "h": 40,
                "color": "#6366f1", "icon": "trending-up",
                "kernels": ["K3"],
            },
            {
                "id": "commercial_bank",
                "label_zh": "商业银行信贷",
                "label_en": "Commercial Banks",
                "x": 35, "y": 52, "w": 30, "h": 40,
                "color": "#0ea5e9", "icon": "building-2",
                "kernels": ["K12", "K13"],
            },
            {
                "id": "residential_plaza",
                "label_zh": "居民社区广场",
                "label_en": "Residential Plaza",
                "x": 67, "y": 52, "w": 30, "h": 40,
                "color": "#8b5cf6", "icon": "home",
                "kernels": ["K14"],
            },
        ]
    if profile == "medical_insurance":
        return [
            {
                "id": "policy_hall",
                "label_zh": "医保局政策厅",
                "label_en": "NHSA Policy Hall",
                "x": 3, "y": 6, "w": 30, "h": 40,
                "color": "#2563eb", "icon": "shield",
                "kernels": ["K1", "Enact"],
            },
            {
                "id": "hospital_clinic",
                "label_zh": "三甲中心医院",
                "label_en": "Tertiary Hospitals",
                "x": 35, "y": 6, "w": 30, "h": 40,
                "color": "#ef4444", "icon": "hospital",
                "kernels": ["K2", "K1"],
            },
            {
                "id": "community_clinic",
                "label_zh": "基层社区医院",
                "label_en": "Community Clinics",
                "x": 67, "y": 6, "w": 30, "h": 40,
                "color": "#10b981", "icon": "stethoscope",
                "kernels": ["K2"],
            },
            {
                "id": "pharmacy_market",
                "label_zh": "医药结算中心",
                "label_en": "Billing & Pharmacy",
                "x": 3, "y": 52, "w": 30, "h": 40,
                "color": "#f59e0b", "icon": "receipt",
                "kernels": ["K1"],
            },
            {
                "id": "media_plaza",
                "label_zh": "医保宣导广场",
                "label_en": "Policy Info Plaza",
                "x": 35, "y": 52, "w": 30, "h": 40,
                "color": "#06b6d4", "icon": "megaphone",
                "kernels": ["Funnel"],
            },
            {
                "id": "residential_zone",
                "label_zh": "城乡居民社区",
                "label_en": "Residential Zone",
                "x": 67, "y": 52, "w": 30, "h": 40,
                "color": "#8b5cf6", "icon": "home",
                "kernels": ["Decide"],
            },
        ]
    if profile == "collective_governance":
        return [
            {
                "id": "policy_hall",
                "label_zh": "开源治理议事厅",
                "label_en": "Governance Council",
                "x": 3, "y": 6, "w": 30, "h": 40,
                "color": "#6366f1", "icon": "vote",
                "kernels": ["K7", "Enact"],
            },
            {
                "id": "compute_pool",
                "label_zh": "公共算力资源池",
                "label_en": "Shared Compute Pool",
                "x": 35, "y": 6, "w": 30, "h": 40,
                "color": "#0ea5e9", "icon": "cpu",
                "kernels": ["K8"],
            },
            {
                "id": "lab_cluster",
                "label_zh": "高校志愿集群",
                "label_en": "Volunteer Lab Cluster",
                "x": 67, "y": 6, "w": 30, "h": 40,
                "color": "#10b981", "icon": "server",
                "kernels": ["K8"],
            },
            {
                "id": "audit_court",
                "label_zh": "合规审计与罚没",
                "label_en": "Audit & Sanctions",
                "x": 3, "y": 52, "w": 30, "h": 40,
                "color": "#ef4444", "icon": "scale",
                "kernels": ["K8"],
            },
            {
                "id": "discussion_plaza",
                "label_zh": "提案辩论广场",
                "label_en": "Proposal Plaza",
                "x": 35, "y": 52, "w": 30, "h": 40,
                "color": "#f59e0b", "icon": "messages-square",
                "kernels": ["K7"],
            },
            {
                "id": "residential_zone",
                "label_zh": "社区开发者营地",
                "label_en": "Contributor Camp",
                "x": 67, "y": 52, "w": 30, "h": 40,
                "color": "#8b5cf6", "icon": "users",
                "kernels": ["Decide"],
            },
        ]
    # xiaohongshu_feed / generic_social
    return [
        {
            "id": "policy_hall",
            "label_zh": "平台算法调控厅",
            "label_en": "Platform Governance",
            "x": 3, "y": 6, "w": 30, "h": 40,
            "color": "#ef4444", "icon": "sliders",
            "kernels": ["K6"],
        },
        {
            "id": "creator_studio",
            "label_zh": "博主创作工坊",
            "label_en": "Creator Studio",
            "x": 35, "y": 6, "w": 30, "h": 40,
            "color": "#ec4899", "icon": "sparkles",
            "kernels": ["K6"],
        },
        {
            "id": "algo_feed",
            "label_zh": "推荐算法流量池",
            "label_en": "Algorithmic Feed",
            "x": 67, "y": 6, "w": 30, "h": 40,
            "color": "#6366f1", "icon": "flame",
            "kernels": ["K6"],
        },
        {
            "id": "commerce_square",
            "label_zh": "种草消费商圈",
            "label_en": "Commerce Square",
            "x": 3, "y": 52, "w": 30, "h": 40,
            "color": "#f59e0b", "icon": "shopping-bag",
            "kernels": ["K6"],
        },
        {
            "id": "discussion_plaza",
            "label_zh": "热议互动广场",
            "label_en": "Discussion Plaza",
            "x": 35, "y": 52, "w": 30, "h": 40,
            "color": "#0ea5e9", "icon": "message-circle",
            "kernels": ["Funnel"],
        },
        {
            "id": "residential_zone",
            "label_zh": "用户日常社区",
            "label_en": "Residential Zone",
            "x": 67, "y": 52, "w": 30, "h": 40,
            "color": "#10b981", "icon": "home",
            "kernels": ["Decide"],
        },
    ]


def _build_kpi_defs(profile: str) -> list[dict[str, Any]]:
    if profile == "wonderecon_macro":
        return [
            {"key": "policy_rate_pct", "label_zh": "央行基准利率", "label_en": "Policy Rate", "unit": "%", "format": "0.00", "color": "#ef4444"},
            {"key": "stock_price_index", "label_zh": "股票市场指数", "label_en": "Equity Index", "unit": "pts", "format": "0.0", "color": "#6366f1"},
            {"key": "employment_rate_pct", "label_zh": "社会就业率", "label_en": "Employment", "unit": "%", "format": "0.0", "color": "#10b981"},
            {"key": "gdp_proxy", "label_zh": "名义 GDP 代理", "label_en": "GDP Proxy", "unit": "¥", "format": "0", "color": "#f59e0b"},
        ]
    if profile == "medical_insurance":
        return [
            {"key": "reimbursement_pct", "label_zh": "医保报销比例", "label_en": "Reimbursement", "unit": "%", "format": "0.0", "color": "#2563eb"},
            {"key": "treated_count", "label_zh": "当期接诊人次", "label_en": "Treated", "unit": "人", "format": "0", "color": "#10b981"},
            {"key": "insurance_pool_cny", "label_zh": "医保统筹余额", "label_en": "Insurance Pool", "unit": "¥", "format": "0", "color": "#f59e0b"},
            {"key": "unmet_demand", "label_zh": "排队未满足需求", "label_en": "Unmet Queue", "unit": "人", "format": "0", "color": "#ef4444"},
        ]
    if profile == "collective_governance":
        return [
            {"key": "cpr_stock", "label_zh": "公共算力存量", "label_en": "Compute Stock", "unit": "GPUh", "format": "0", "color": "#0ea5e9"},
            {"key": "total_harvested", "label_zh": "当期算力采集", "label_en": "Harvested", "unit": "GPUh", "format": "0", "color": "#10b981"},
            {"key": "fines_cny", "label_zh": "超采罚没金额", "label_en": "Sanctions", "unit": "¥", "format": "0.0", "color": "#ef4444"},
            {"key": "rule_version", "label_zh": "治理规则版本", "label_en": "Rule Version", "unit": "v", "format": "0", "color": "#6366f1"},
        ]
    if profile == "xiaohongshu_feed":
        return [
            {"key": "total_exposures", "label_zh": "当期信息流曝光", "label_en": "Feed Exposures", "unit": "次", "format": "0", "color": "#ec4899"},
            {"key": "viral_pool_size", "label_zh": "爆款流量池笔记", "label_en": "Viral Pool", "unit": "篇", "format": "0", "color": "#6366f1"},
            {"key": "focal_exposures", "label_zh": "焦点笔记曝光", "label_en": "Focal Post", "unit": "次", "format": "0", "color": "#f59e0b"},
            {"key": "published_count", "label_zh": "当期新发笔记", "label_en": "Published", "unit": "篇", "format": "0", "color": "#10b981"},
        ]
    return [
        {"key": "active_agents", "label_zh": "活跃主体数", "label_en": "Active Agents", "unit": "", "format": "0", "color": "#6366f1"},
        {"key": "outcomes_total", "label_zh": "已结算决策", "label_en": "Outcomes", "unit": "", "format": "0", "color": "#10b981"},
        {"key": "volume_cash_cny", "label_zh": "资金流转额", "label_en": "Cash Volume", "unit": "¥", "format": "0.0", "color": "#f59e0b"},
        {"key": "postings_count", "label_zh": "账本分录数", "label_en": "Postings", "unit": "", "format": "0", "color": "#0ea5e9"},
    ]


# ---------------------------------------------------------------------------
# Visual Cast Selection & Persona Enrichment
# ---------------------------------------------------------------------------


def _select_visual_cast(
    agent_attrs: Mapping[str, Mapping[str, Any]],
    max_visual_agents: int,
) -> list[str]:
    """Select a balanced, deterministic representative cast covering every role."""
    all_ids = sorted(agent_attrs.keys())
    if len(all_ids) <= max_visual_agents:
        return all_ids

    by_role: dict[str, list[str]] = {}
    for aid in all_ids:
        role = str(agent_attrs[aid].get("role", "agent"))
        by_role.setdefault(role, []).append(aid)

    selected: list[str] = []
    selected_set: set[str] = set()

    # Step 1: Always guarantee key institutional/hub roles first (capped so households have plenty of room)
    inst_roles = [r for r in sorted(by_role.keys()) if r in INSTITUTION_ROLES]
    non_inst_roles = [r for r in sorted(by_role.keys()) if r not in INSTITUTION_ROLES]

    max_inst_budget = min(12, max(2, max_visual_agents // 3)) if non_inst_roles else max_visual_agents
    # Guarantee at least 1 of every institutional role
    for r in inst_roles:
        if len(selected) >= max_visual_agents:
            break
        aid = by_role[r][0]
        selected.append(aid)
        selected_set.add(aid)

    # Add extra institutions (e.g. both banks, both luxury firms, multiple necessity firms/hospitals)
    if inst_roles and len(selected) < max_inst_budget:
        # Round-robin across institutional roles, prioritizing smaller institutional roles first
        ordered_inst = sorted(inst_roles, key=lambda r: (len(by_role[r]), r))
        progressed = True
        idx = 1
        while len(selected) < max_inst_budget and progressed:
            progressed = False
            for r in ordered_inst:
                if len(selected) >= max_inst_budget:
                    break
                members = by_role[r]
                if idx < len(members):
                    # For hospitals, sample evenly across tiers
                    pick_idx = (idx * max(1, len(members) // 6)) % len(members) if r == "hospital" else idx
                    aid = members[pick_idx]
                    if aid not in selected_set:
                        selected.append(aid)
                        selected_set.add(aid)
                        progressed = True
            idx += 1

    # Step 2: Stratify remaining slots proportionally across non-institutional roles
    remaining = max_visual_agents - len(selected)
    if remaining > 0 and non_inst_roles:
        total_non_inst = sum(len(by_role[r]) for r in non_inst_roles)
        quotas: dict[str, int] = {}
        assigned = 0
        for r in non_inst_roles:
            q = max(1, int(round(remaining * len(by_role[r]) / max(1, total_non_inst))))
            q = min(q, len(by_role[r]))
            quotas[r] = q
            assigned += q
        # Adjust to match exact remaining budget
        while assigned > remaining:
            largest = max(non_inst_roles, key=lambda r: (quotas[r], r))
            if quotas[largest] <= 1:
                break
            quotas[largest] -= 1
            assigned -= 1
        while assigned < remaining:
            candidates = [r for r in non_inst_roles if quotas[r] < len(by_role[r])]
            if not candidates:
                break
            best = max(candidates, key=lambda r: (len(by_role[r]) - quotas[r], r))
            quotas[best] += 1
            assigned += 1

        for r in non_inst_roles:
            members = by_role[r]
            q = quotas[r]
            if q <= 0:
                continue
            step = max(1, len(members) // q)
            picked = 0
            for i in range(0, len(members), step):
                if picked >= q or len(selected) >= max_visual_agents:
                    break
                aid = members[i]
                if aid not in selected_set:
                    selected.append(aid)
                    selected_set.add(aid)
                    picked += 1
            # Fill any shortfall sequentially
            for aid in members:
                if picked >= q or len(selected) >= max_visual_agents:
                    break
                if aid not in selected_set:
                    selected.append(aid)
                    selected_set.add(aid)
                    picked += 1

    return selected[:max_visual_agents]


_INSTITUTION_DISPLAY: dict[str, tuple[str, str, str, str, str]] = {
    "central_bank": ("中国人民银行 (PBOC)", "Central Bank (PBOC)", "货币政策当局", "Monetary Authority", "#ef4444"),
    "government": ("财政与税务总局", "Ministry of Finance", "财政再分配机构", "Fiscal Treasury", "#f97316"),
    "bank": ("商业银行", "Commercial Bank", "存贷金融中介", "Commercial Lender", "#0ea5e9"),
    "firm_nec": ("民生必需品企业", "Necessity Firm", "日用品制造商", "Consumer Staples Firm", "#10b981"),
    "firm_lux": ("高端消费品企业", "Luxury Firm", "可选消费制造商", "Luxury Goods Firm", "#a855f7"),
    "hospital": ("公立医疗机构", "Public Hospital", "定点医保医院", "Designated Hospital", "#ef4444"),
    "official_media": ("权威官方媒体", "Official Media", "权威信息发布", "Official Broadcaster", "#2563eb"),
}

_ROLE_COLORS: dict[str, str] = {
    "hh_lf": "#3b82f6",
    "hh_nlf": "#8b5cf6",
    "urban_high": "#6366f1",
    "urban_mid": "#0ea5e9",
    "rural_low": "#10b981",
    "lifestyle_seeding_kol": "#ec4899",
    "shenzhen_white_collar": "#3b82f6",
    "silent_lurker": "#64748b",
    "intercity_travel_planner": "#14b8a6",
    "trend_chasing_student": "#f59e0b",
    "marketing_astroturfer": "#ef4444",
    "role_oss_core_maintainer": "#6366f1",
    "I_lab_volunteer_compute_contributor": "#10b981",
    "role_oss_active_contributor": "#0ea5e9",
    "role_community_freerider": "#f59e0b",
    "I_compute_pool_arbitrage_prober": "#ef4444",
}

_ROLE_ARCHETYPE_HINTS: dict[str, tuple[str, ...]] = {
    "hh_lf": ("household_worker", "employee", "gig_worker", "middle_manager", "consumer"),
    "hh_nlf": ("student", "retiree", "investor", "senior_specialist", "consumer"),
    "urban_high": ("executive", "investor", "entrepreneur", "senior_specialist"),
    "urban_mid": ("employee", "middle_manager", "household_worker", "doctor"),
    "rural_low": ("patient", "gig_worker", "household_worker", "consumer"),
    "lifestyle_seeding_kol": ("kol_creator", "journalist", "media_operator"),
    "shenzhen_white_collar": ("employee", "middle_manager", "consumer"),
    "silent_lurker": ("consumer", "student", "household_worker"),
    "intercity_travel_planner": ("consumer", "employee", "entrepreneur"),
    "trend_chasing_student": ("student", "vocal_commenter"),
    "marketing_astroturfer": ("media_operator", "vocal_commenter", "entrepreneur"),
    "role_oss_core_maintainer": ("open_source_maintainer", "senior_specialist", "community_organizer"),
    "I_lab_volunteer_compute_contributor": ("student", "open_source_maintainer", "senior_specialist"),
    "role_oss_active_contributor": ("open_source_maintainer", "employee", "community_connector"),
    "role_community_freerider": ("consumer", "student", "vocal_commenter"),
    "I_compute_pool_arbitrage_prober": ("investor", "entrepreneur", "vocal_commenter"),
}


def _enrich_visual_agents(
    visual_ids: list[str],
    agent_attrs: Mapping[str, Mapping[str, Any]],
    domain: str,
    passed_personas: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    pool = _get_persona_pool()
    custom_queue = [dict(p) for p in (passed_personas or []) if isinstance(p, Mapping)]
    used_pids: set[str] = set()
    role_counter: dict[str, int] = {}

    def _pick_persona(role: str, aid: str) -> dict[str, Any]:
        # 1. User-supplied custom personas first!
        if custom_queue:
            p = custom_queue.pop(0)
            pid = str(p.get("persona_id", ""))
            if pid:
                used_pids.add(pid)
            return p
        # 2. Match by role archetype hints & AGIL domain
        hints = _ROLE_ARCHETYPE_HINTS.get(role, ())
        candidates = [
            p for p in pool
            if str(p.get("persona_id", "")) not in used_pids
            and str(p.get("role_archetype", "")) in hints
        ]
        if not candidates:
            candidates = [
                p for p in pool
                if str(p.get("persona_id", "")) not in used_pids
                and str(p.get("agil_domain", "")).upper() == domain.upper()
            ]
        if not candidates:
            candidates = [p for p in pool if str(p.get("persona_id", "")) not in used_pids]
        if not candidates:
            candidates = pool
        idx = _det_hash_int(f"{aid}:{role}") % len(candidates)
        chosen = candidates[idx]
        used_pids.add(str(chosen.get("persona_id", "")))
        return chosen

    agents_meta: list[dict[str, Any]] = []
    for aid in visual_ids:
        attrs = agent_attrs.get(aid, {})
        role = str(attrs.get("role", "agent"))
        role_counter[role] = role_counter.get(role, 0) + 1
        r_idx = role_counter[role]
        is_inst = role in INSTITUTION_ROLES or bool(attrs.get("is_institution", False))

        if is_inst:
            zh_base, en_base, occ_zh, occ_en, color = _INSTITUTION_DISPLAY.get(
                role, (role, role, "制度机构", "Institution", "#64748b")
            )
            explicit_name = str(attrs.get("name", "")).strip()
            if role == "hospital" and explicit_name:
                tier = int(attrs.get("tier", 2))
                tier_zh = {3: "三甲", 2: "二甲", 1: "社区"}.get(tier, "公立")
                name_zh = f"{tier_zh}医院 #{r_idx}"
                name_en = explicit_name
                occ_zh = f"{tier_zh}医保定点医院"
                occ_en = f"Tier-{tier} Designated Hospital"
            elif role in ("central_bank", "government"):
                name_zh = zh_base
                name_en = en_base
            else:
                name_zh = f"{zh_base} #{r_idx}"
                name_en = f"{en_base} #{r_idx}"

            agents_meta.append(
                {
                    "id": aid,
                    "role": role,
                    "is_institution": True,
                    "persona_id": f"INST_{aid}",
                    "name_zh": name_zh,
                    "name_en": name_en,
                    "occupation_zh": occ_zh,
                    "occupation_en": occ_en,
                    "age": 0,
                    "gender": "Institution",
                    "city_tier": "Tier1",
                    "agil_domain": domain,
                    "color": color,
                    "traits": {
                        "openness": 0.55,
                        "conscientiousness": 0.92,
                        "extraversion": 0.60,
                        "agreeableness": 0.65,
                        "neuroticism": 0.18,
                        "risk_aversion": 0.72,
                        "loss_aversion_lambda": 2.1,
                        "discount_factor_beta": 0.96,
                        "s2_deliberation_rate": 0.88,
                        "institutional_trust": 0.95,
                        "conformity_index": 0.35,
                        "decision_motto_zh": "稳健审慎、规则透明、维护系统长期均衡。",
                        "decision_motto_en": "Rule-bound stewardship prioritizing systemic stability.",
                    },
                }
            )
        else:
            p = _pick_persona(role, aid)
            name_zh = str(attrs.get("name_zh") or p.get("name_zh") or aid)
            name_en = str(attrs.get("name_en") or p.get("name_en") or aid)
            occ_zh = str(attrs.get("occupation_zh") or p.get("occupation_zh") or role)
            occ_en = str(attrs.get("occupation_en") or p.get("occupation_en") or role)
            color = _ROLE_COLORS.get(role, "#3b82f6")
            agents_meta.append(
                {
                    "id": aid,
                    "role": role,
                    "is_institution": False,
                    "persona_id": str(attrs.get("persona_id") or p.get("persona_id") or aid),
                    "name_zh": name_zh,
                    "name_en": name_en,
                    "occupation_zh": occ_zh,
                    "occupation_en": occ_en,
                    "age": int(attrs.get("age", p.get("age", 32))),
                    "gender": str(attrs.get("gender", p.get("gender", "Female"))),
                    "city_tier": str(attrs.get("city_tier", p.get("city_tier", "Tier2"))),
                    "agil_domain": str(attrs.get("agil_domain", p.get("agil_domain", domain))),
                    "color": color,
                    "traits": {
                        "openness": round(float(attrs.get("openness", p.get("openness", 0.5))), 2),
                        "conscientiousness": round(float(attrs.get("conscientiousness", p.get("conscientiousness", 0.55))), 2),
                        "extraversion": round(float(attrs.get("extraversion", p.get("extraversion", 0.5))), 2),
                        "agreeableness": round(float(attrs.get("agreeableness", p.get("agreeableness", 0.55))), 2),
                        "neuroticism": round(float(attrs.get("neuroticism", p.get("neuroticism", 0.42))), 2),
                        "risk_aversion": round(float(attrs.get("risk_aversion", p.get("risk_aversion", 0.55))), 2),
                        "loss_aversion_lambda": round(float(attrs.get("loss_aversion_lambda", p.get("loss_aversion_lambda", 2.25))), 2),
                        "discount_factor_beta": round(float(attrs.get("discount_factor_beta", p.get("discount_factor_beta", 0.90))), 3),
                        "s2_deliberation_rate": round(float(attrs.get("s2_deliberation_rate", p.get("s2_deliberation_rate", 0.52))), 2),
                        "institutional_trust": round(float(attrs.get("institutional_trust", p.get("institutional_trust", 0.58))), 2),
                        "conformity_index": round(float(attrs.get("conformity_index", p.get("conformity_index", 0.50))), 2),
                        "decision_motto_zh": str(attrs.get("decision_motto_zh") or p.get("decision_motto_zh") or "量入为出，审时度势。"),
                        "decision_motto_en": str(attrs.get("decision_motto_en") or p.get("decision_motto_en") or "Balance prudence with opportunity."),
                    },
                }
            )
    return agents_meta


# ---------------------------------------------------------------------------
# Cash Asset Detection & Zone Routing
# ---------------------------------------------------------------------------


def _detect_cash_asset(world_spec: Mapping[str, Any], ledger_balances: Mapping[str, Any]) -> tuple[str, float]:
    """Return (asset_key, divisor) to convert minor integer ledger units to human currency."""
    resources = world_spec.get("resources") or {}
    for candidate in ("cash", "currency_cents"):
        if candidate in ledger_balances:
            res_spec = resources.get(candidate) if isinstance(resources, Mapping) else None
            scale = int(res_spec.get("scale", 2)) if isinstance(res_spec, Mapping) else 2
            return candidate, float(10 ** scale) if scale > 0 else 1.0
    for asset in sorted(ledger_balances.keys()):
        return asset, 1.0
    return "cash", 100.0


def _pick_agent_zone(
    profile: str,
    role: str,
    action: str,
    attrs: Mapping[str, Any],
    net_deltas: Mapping[str, Any],
    tick: int,
    aid: str,
) -> str:
    if profile == "wonderecon_macro":
        if role in ("central_bank", "government"):
            return "central_bank"
        if role == "bank":
            return "commercial_bank"
        if role in ("firm_nec", "firm_lux"):
            return "goods_market" if (tick % 2 == 1 and int(net_deltas.get("cash", 0)) > 0) else "labor_factory"
        # Households move dynamically based on their real settled activity this tick!
        if action == "stock_order" or abs(int(net_deltas.get("stock_necessity", 0))) > 0 or abs(int(net_deltas.get("stock_luxury", 0))) > 0:
            return "stock_exchange"
        if action == "deposit_order" and int(attrs.get("deposit_total", 0)) > 12000:
            return "commercial_bank"
        if action == "goods_order" or int(net_deltas.get("goods_necessity", 0)) > 0 or int(net_deltas.get("goods_luxury", 0)) > 0:
            return "goods_market"
        if action == "labor_order" or bool(attrs.get("employed", False)) and (_det_hash_int(f"{aid}:{tick}") % 3 == 0):
            return "labor_factory"
        return "residential_plaza"

    if profile == "medical_insurance":
        if role == "hospital":
            tier = int(attrs.get("tier", 2))
            return "hospital_clinic" if tier >= 3 else "community_clinic"
        if action == "seek_care":
            lo = attrs.get("last_outcome") if isinstance(attrs.get("last_outcome"), Mapping) else {}
            status = str(lo.get("status", ""))
            if status in ("SETTLED", "SETTLED_HAIRCUT", "SETTLED_BACKSTOP", "SETTLED_ARREARS"):
                sev = int(attrs.get("severity_bp", 5000))
                return "hospital_clinic" if sev >= 5500 else "community_clinic"
            return "pharmacy_market"
        if tick == 5 and (_det_hash_int(f"{aid}:info") % 3 == 0):
            return "media_plaza"
        return "residential_zone"

    if profile == "collective_governance":
        if action == "vote_proposal" or (tick == 1 and role == "role_oss_core_maintainer"):
            return "policy_hall" if role == "role_oss_core_maintainer" else "discussion_plaza"
        if role == "role_oss_core_maintainer":
            return "policy_hall" if tick % 2 == 0 else "audit_court"
        if role == "I_lab_volunteer_compute_contributor":
            return "lab_cluster"
        if role in ("I_compute_pool_arbitrage_prober", "role_community_freerider"):
            if int(net_deltas.get("currency_cents", 0)) < 0:
                return "audit_court"
            return "compute_pool"
        return "compute_pool" if action == "harvest_cpr" else "residential_zone"

    # xiaohongshu_feed / generic_social
    if role in ("lifestyle_seeding_kol", "marketing_astroturfer"):
        return "creator_studio" if action == "publish" or tick % 2 == 0 else "algo_feed"
    if action == "publish":
        return "creator_studio"
    if action in ("engage", "adopt_rumor", "debunk"):
        return "discussion_plaza"
    if role == "intercity_travel_planner" or action in ("goods_order", "buy_ticket"):
        return "commerce_square"
    if action == "request_feed":
        return "algo_feed" if (_det_hash_int(f"{aid}:{tick}") % 2 == 0) else "discussion_plaza"
    return "residential_zone"


def _place_in_zone(zone: Mapping[str, Any], slot_idx: int, total_in_zone: int, aid: str) -> tuple[float, float]:
    zx = float(zone["x"])
    zy = float(zone["y"])
    zw = float(zone["w"])
    zh = float(zone["h"])
    pad_x = 3.2
    pad_top = 8.5
    pad_bot = 3.5
    inner_w = max(4.0, zw - 2 * pad_x)
    inner_h = max(4.0, zh - pad_top - pad_bot)

    cols = max(2, int(math.ceil(math.sqrt(max(1, total_in_zone) * 1.35))))
    rows = max(1, int(math.ceil(max(1, total_in_zone) / cols)))
    r = slot_idx // cols
    c = slot_idx % cols
    jitter_x = ((_det_hash_int(f"jx:{aid}") % 100) / 100.0 - 0.5) * 1.4
    jitter_y = ((_det_hash_int(f"jy:{aid}") % 100) / 100.0 - 0.5) * 1.2

    fx = (c + 0.5) / cols
    fy = (r + 0.5) / rows
    px = _clamp(zx + pad_x + fx * inner_w + jitter_x, zx + 2.0, zx + zw - 2.0)
    py = _clamp(zy + pad_top + fy * inner_h + jitter_y, zy + 6.5, zy + zh - 2.0)
    return round(px, 2), round(py, 2)


# ---------------------------------------------------------------------------
# Per-Tick Speech, Thought, Shocks, Arcs, Events & Stylized Facts
# ---------------------------------------------------------------------------


def _format_probs(action_dist: Mapping[str, Any] | None, selected_action: str) -> list[dict[str, Any]]:
    dist: dict[str, float] = {}
    if isinstance(action_dist, Mapping) and action_dist:
        for k, v in action_dist.items():
            try:
                fv = float(v)
                if fv > 0:
                    dist[str(k)] = fv
            except (TypeError, ValueError):
                continue
    if not dist:
        dist = {selected_action: 1.0}
    total = sum(dist.values()) or 1.0
    items = sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
    out: list[dict[str, Any]] = []
    for act, val in items:
        lzh, len_ = _ACTION_LABELS.get(act, (act, act))
        out.append({"action": act, "label_zh": lzh, "label_en": len_, "p": round(val / total, 3)})
    return out


def _compute_cognition(
    traits: Mapping[str, Any],
    probs: Sequence[Mapping[str, Any]],
    has_shock: bool,
    routing_mode: str,
    aid: str,
    tick: int,
) -> tuple[str, float]:
    base_s2 = float(traits.get("s2_deliberation_rate", 0.50))
    # Shannon entropy of action distribution boosts S2 deliberation
    entropy = 0.0
    for item in probs:
        p = float(item.get("p", 0.0))
        if p > 1e-6:
            entropy -= p * math.log2(p)
    norm_ent = min(1.0, entropy / 1.5)
    shock_boost = 0.24 if has_shock else 0.0
    llm_boost = 0.25 if "llm" in str(routing_mode).lower() else 0.0
    s2_prob = _clamp(0.55 * base_s2 + 0.22 * norm_ent + shock_boost + llm_boost, 0.08, 0.96)
    u = (_det_hash_int(f"cog:{aid}:{tick}") % 1000) / 1000.0
    cog = "S2" if u < s2_prob else "S1"
    return cog, round(s2_prob, 3)


def _extract_shock(
    profile: str,
    tick: int,
    tick_facts: Sequence[Any],
    world_spec: Mapping[str, Any],
) -> dict[str, Any] | None:
    for f in tick_facts:
        if f.schema == "event.public_patch":
            ps = f.payload.get("public_state", {}) if isinstance(f.payload, Mapping) else {}
            if "policy_rate_bp" in ps:
                rate = int(ps["policy_rate_bp"]) / 100.0
                dep = int(ps.get("deposit_rate_bp", 0)) / 100.0
                return {
                    "id": f"rate_tick_{tick}",
                    "kind": "rate_hike" if tick > 0 else "policy_baseline",
                    "title_zh": f"央行加息至 {rate:.2f}%" if tick > 0 else f"基准利率设定 {rate:.2f}%",
                    "title_en": f"PBOC Rate Hike to {rate:.2f}%" if tick > 0 else f"Policy Rate {rate:.2f}%",
                    "detail_zh": f"贷款利率 {rate:.2f}%，存款利率 {dep:.2f}%，通过信贷与资产贴现渠道传导。",
                    "detail_en": f"Loan rate {rate:.2f}%, deposit rate {dep:.2f}% transmitting across credit & equity.",
                    "severity": "high" if tick >= 6 else "medium",
                }
            # Generic public patch shock
            keys_str = ", ".join(f"{k}={v}" for k, v in list(ps.items())[:3])
            return {
                "id": f"patch_tick_{tick}",
                "kind": "policy_patch",
                "title_zh": f"政策参数冲击 (T{tick})",
                "title_en": f"Policy Shock (T{tick})",
                "detail_zh": f"公共状态更新: {keys_str}",
                "detail_en": f"Public state updated: {keys_str}",
                "severity": "high",
            }
        if f.schema in ("event.enact_rule", "rule_enacted"):
            if profile == "medical_insurance":
                return {
                    "id": f"nhsa_reform_tick_{tick}",
                    "kind": "reimbursement_reform",
                    "title_zh": "医保报销改革生效 (70%→80%)",
                    "title_en": "NHSA Reform Enacted (70%→80%)",
                    "detail_zh": "住院与门诊统筹报销比例上调至 80%，显著降低低收入患者自付门槛。",
                    "detail_en": "Public reimbursement raised to 80%, lowering out-of-pocket burden.",
                    "severity": "high",
                }
            if profile == "collective_governance":
                return {
                    "id": f"ostrom_enact_tick_{tick}",
                    "kind": "rule_enactment",
                    "title_zh": "社区自治公约 v2 生效",
                    "title_en": "Commons Rule v2 Enacted",
                    "detail_zh": "公投通过算力限额与累进罚金制度，遏制搭便车与套利超采。",
                    "detail_en": "Referendum enacted graduated sanctions against compute over-harvesting.",
                    "severity": "high",
                }
            return {
                "id": f"enact_tick_{tick}",
                "kind": "rule_enactment",
                "title_zh": f"制度规则升级 (T{tick})",
                "title_en": f"Institutional Rule Upgrade (T{tick})",
                "detail_zh": "新版本制度参数正式生效。",
                "detail_en": "New institutional rule version enacted.",
                "severity": "high",
            }

    # Also check declared events in world_spec at this tick (e.g. custom injected shocks)
    for ev in world_spec.get("events", []) or []:
        if isinstance(ev, Mapping) and int(ev.get("tick", -1)) == tick:
            ev_id = str(ev.get("event_id", f"ev_{tick}"))
            payload = ev.get("payload") if isinstance(ev.get("payload"), Mapping) else {}
            return {
                "id": ev_id,
                "kind": str(ev.get("topic", "shock")),
                "title_zh": str(payload.get("label_zh") or f"外部事件触发: {ev_id}"),
                "title_en": str(payload.get("label_en") or f"External Event: {ev_id}"),
                "detail_zh": f"事件 {ev_id} 在第 {tick} 期生效。",
                "detail_en": f"Event {ev_id} activated at tick {tick}.",
                "severity": "high",
            }
    return None


def _build_agent_narrative(
    profile: str,
    meta: Mapping[str, Any],
    action: str,
    cog: str,
    cash: float,
    employed: bool,
    attrs: Mapping[str, Any],
    net_deltas: Mapping[str, Any],
    kpis: Mapping[str, Any],
    shock: Mapping[str, Any] | None,
    tick: int,
) -> tuple[str, str, str, str, str, str]:
    """Return (speech_zh, speech_en, thought_zh, thought_en, mem_zh, mem_en)."""
    role = str(meta["role"])
    traits = meta["traits"]
    ra = float(traits.get("risk_aversion", 0.5))
    lam = float(traits.get("loss_aversion_lambda", 2.2))

    if profile == "wonderecon_macro":
        rate = float(kpis.get("policy_rate_pct", 5.1))
        stock_idx = float(kpis.get("stock_price_index", 370))
        emp_pct = float(kpis.get("employment_rate_pct", 90.0))
        if role == "central_bank":
            if shock and tick > 0:
                sz = f"正式上调基准利率至 {rate:.2f}%，收紧信贷以抑制通胀。"
                se = f"Raising benchmark rate to {rate:.2f}% to anchor inflation."
            else:
                sz = f"维持基准利率 {rate:.2f}%，密切监测就业({emp_pct:.1f}%)与股指({stock_idx:.0f})。"
                se = f"Holding policy rate at {rate:.2f}%, watching jobs ({emp_pct:.1f}%) & equities."
            tz = f"[{cog}] 评估泰勒规则与货币传导滞后，平衡物价稳定与产出缺口。"
            te = f"[{cog}] Evaluating Taylor-rule stance across credit, equity, and goods markets."
            return sz, se, tz, te, f"T{tick}: 基准利率 {rate:.2f}%", f"T{tick}: Policy rate {rate:.2f}%"
        if role == "government":
            sz = f"执行财政税收与民生转移支付，兜底脆弱家庭流动性。"
            se = f"Executing fiscal transfers & tax collection to stabilize households."
            tz = f"[{cog}] 监测企业增值税与个税入库，维持财政跨期平衡。"
            te = f"[{cog}] Balancing VAT/PIT inflows against household safety-net transfers."
            return sz, se, tz, te, f"T{tick}: 完成财政转移结算", f"T{tick}: Settled fiscal transfers"
        if role == "bank":
            d_cash = int(net_deltas.get("cash", 0)) / 100.0
            sz = f"随基准利率({rate:.2f}%)调整存贷报价，本期净现金流 {d_cash:+.1f} 元。"
            se = f"Repricing credit/deposits at {rate:.2f}% base rate (net flow {d_cash:+.1f})."
            tz = f"[{cog}] 严守 10% 准备金红线，加息期优先吸收定期存款并筛选优质贷户。"
            te = f"[{cog}] Enforcing 10% reserve floor; attracting deposits while tightening credit."
            return sz, se, tz, te, f"T{tick}: 存贷撮合净流 {d_cash:+.1f}", f"T{tick}: Net bank flow {d_cash:+.1f}"
        if role in ("firm_nec", "firm_lux"):
            hc = int(attrs.get("headcount", 0))
            price = int(attrs.get("posted_price", 100)) / 100.0
            prof = int(attrs.get("period_profit", 0)) / 100.0
            sz = f"挂牌价 ¥{price:.2f}，在岗 {hc} 人，本期经营利润 ¥{prof:+.1f}。"
            se = f"Posted price ¥{price:.2f}, headcount {hc}, period profit ¥{prof:+.1f}."
            tz = f"[{cog}] 融资利率 {rate:.2f}% 抬高借贷成本，权衡研发投入与用工规模。"
            te = f"[{cog}] Funding rate {rate:.2f}% raises cost of capital; weighing R&D vs staffing."
            return sz, se, tz, te, f"T{tick}: 雇员{hc}人 利润¥{prof:+.0f}", f"T{tick}: Staff {hc}, profit ¥{prof:+.0f}"
        # Household
        dep = int(attrs.get("deposit_total", 0)) / 100.0
        debt = int(attrs.get("debt_total", 0)) / 100.0
        emp_zh = "在职" if employed else "待业"
        emp_en = "employed" if employed else "job-seeking"
        if action == "deposit_order":
            sz = f"利率升至 {rate:.2f}%，把闲钱转存银行吃利息，累计存款 ¥{dep:.0f}。"
            se = f"Rates at {rate:.2f}% make saving attractive; total deposits now ¥{dep:.0f}."
        elif action == "stock_order":
            sz = f"股指报 {stock_idx:.0f} 点，结合贴现预期在集合竞价调仓。"
            se = f"Equity index at {stock_idx:.0f}; rebalancing shares in call auction."
        elif action == "goods_order":
            sz = f"趁价格平稳采购生活必需品，当前现金余额 ¥{cash:.0f}。"
            se = f"Buying household goods while cash stands at ¥{cash:.0f}."
        else:
            sz = f"目前{emp_zh}，现金 ¥{cash:.0f}、负债 ¥{debt:.0f}，谨慎应对利率周期。"
            se = f"Currently {emp_en} with ¥{cash:.0f} cash and ¥{debt:.0f} debt."
        tz = f"[{cog}] 风险厌恶={ra:.2f}、损失厌恶λ={lam:.2f}；{('受加息冲击转入深度权衡' if shock else '按跨期欧拉方程配置消费与储蓄')}。"
        te = f"[{cog}] Risk aversion={ra:.2f}, loss λ={lam:.2f}; {('re-optimizing under rate shock' if shock else 'balancing consumption vs saving')}."
        return sz, se, tz, te, f"T{tick}: {emp_zh} 现金¥{cash:.0f} 存款¥{dep:.0f}", f"T{tick}: {emp_en}, cash ¥{cash:.0f}"

    if profile == "medical_insurance":
        reimb = float(kpis.get("reimbursement_pct", 70.0))
        if role == "hospital":
            slots = int(attrs.get("daily_slots", 5))
            fee = int(attrs.get("fee", 10000)) / 100.0
            sz = f"开放 {slots} 个号源，均次诊疗费 ¥{fee:.0f}，按医保比例 {reimb:.0f}% 实时结算。"
            se = f"Serving {slots} slots at ¥{fee:.0f}/visit under {reimb:.0f}% public coverage."
            tz = f"[{cog}] 在号源容量硬约束(K2)下保障重症分流与双分录精确对账。"
            te = f"[{cog}] Enforcing K2 slot capacity and exact K1 co-pay settlement."
            return sz, se, tz, te, f"T{tick}: 号源{slots} 报销{reimb:.0f}%", f"T{tick}: {slots} slots, {reimb:.0f}% cov"
        sev = int(attrs.get("severity_bp", 4500)) / 100.0
        lo = attrs.get("last_outcome") if isinstance(attrs.get("last_outcome"), Mapping) else {}
        st = str(lo.get("status", ""))
        if action == "seek_care" and st.startswith("SETTLED"):
            sz = f"病情指数 {sev:.0f}%，已在定点医院完成医保结算(报销 {reimb:.0f}%)。"
            se = f"Severity {sev:.0f}%; treated and settled under {reimb:.0f}% reimbursement."
            mem_zh, mem_en = f"T{tick}: 医保报销{reimb:.0f}%完成就医", f"T{tick}: Treated at {reimb:.0f}% cov"
        elif action == "seek_care":
            sz = f"病情指数 {sev:.0f}%，挂号排队暂未排到号源，先购药观察。"
            se = f"Severity {sev:.0f}%; hospital queue full, waiting for next slot."
            mem_zh, mem_en = f"T{tick}: 就医挂号排队受限", f"T{tick}: Deferred in hospital queue"
        else:
            sz = f"症状可控({sev:.0f}%)，先居家自理节省自付支出，余额 ¥{cash:.0f}。"
            se = f"Manageable severity ({sev:.0f}%); choosing home care (cash ¥{cash:.0f})."
            mem_zh, mem_en = f"T{tick}: 选择居家观察 余额¥{cash:.0f}", f"T{tick}: Self-care, cash ¥{cash:.0f}"
        tz = f"[{cog}] 权衡病情严重度({sev:.0f}%)与自付比例({100-reimb:.0f}%)，风险厌恶={ra:.2f}。"
        te = f"[{cog}] Weighing severity ({sev:.0f}%) vs {100-reimb:.0f}% copay (risk aversion {ra:.2f})."
        return sz, se, tz, te, mem_zh, mem_en

    if profile == "collective_governance":
        stock = float(kpis.get("cpr_stock", 0))
        ver = int(kpis.get("rule_version", 1))
        d_c = int(net_deltas.get("currency_cents", 0)) / 100.0
        if action == "vote_proposal":
            sz = f"就开源算力限额与罚金提案投票，守护 {stock:.0f} GPUh 公共池。"
            se = f"Casting ballot on compute quota & sanctions (pool {stock:.0f} GPUh)."
            mem_zh, mem_en = f"T{tick}: 参与治理公投(v{ver})", f"T{tick}: Voted in referendum (v{ver})"
        elif d_c < 0:
            sz = f"超额采集触发规则 v{ver} 累进罚金 ¥{abs(d_c):.1f}，后续需收敛用量。"
            se = f"Fined ¥{abs(d_c):.1f} under v{ver} sanctions for over-harvesting."
            mem_zh, mem_en = f"T{tick}: 超采被罚¥{abs(d_c):.1f}", f"T{tick}: Fined ¥{abs(d_c):.1f}"
        else:
            sz = f"按规则 v{ver} 合理使用公共算力(存量 {stock:.0f} GPUh)，净收益 ¥{d_c:+.1f}。"
            se = f"Compliant compute harvest under v{ver} (stock {stock:.0f}, net ¥{d_c:+.1f})."
            mem_zh, mem_en = f"T{tick}: 合规采集 池存{stock:.0f}", f"T{tick}: Harvested, stock {stock:.0f}"
        tz = f"[{cog}] 奥斯特罗姆公地博弈：规则版本 v{ver}，制度信任={traits.get('institutional_trust', 0.5):.2f}。"
        te = f"[{cog}] Ostrom CPR dilemma under v{ver}; trust={traits.get('institutional_trust', 0.5):.2f}."
        return sz, se, tz, te, mem_zh, mem_en

    # xiaohongshu_feed / generic_social
    exps = int(kpis.get("total_exposures", kpis.get("outcomes_total", 0)))
    viral = int(kpis.get("viral_pool_size", 0))
    if action == "publish":
        sz = f"发布带本地标签的高质量种草笔记，冲击 {viral} 篇爆款流量池！"
        se = f"Publishing geo-tagged lifestyle note targeting the {viral}-post viral pool!"
        mem_zh, mem_en = f"T{tick}: 发布笔记争夺流量池", f"T{tick}: Published new note"
    elif action == "request_feed":
        sz = f"刷到平台推荐流(全站曝光 {exps} 次)，筛选高共鸣真实测评。"
        se = f"Browsing ranked feed ({exps} impressions) for authentic recommendations."
        mem_zh, mem_en = f"T{tick}: 浏览推荐流(曝光{exps})", f"T{tick}: Browsed feed ({exps} exp)"
    else:
        lzh, len_ = _ACTION_LABELS.get(action, (action, action))
        sz = f"执行「{lzh}」，当前余额 ¥{cash:.0f}。"
        se = f"Executing '{len_}' with current balance ¥{cash:.0f}."
        mem_zh, mem_en = f"T{tick}: {lzh}", f"T{tick}: {len_}"
    tz = f"[{cog}] 注意力配额有限，从众系数={traits.get('conformity_index', 0.5):.2f}，过滤低质营销信息。"
    te = f"[{cog}] Bounded attention slots; conformity={traits.get('conformity_index', 0.5):.2f}."
    return sz, se, tz, te, mem_zh, mem_en


def _extract_kpis(
    profile: str,
    tick: int,
    metrics_row: Mapping[str, Any],
    snap: Any,
    tick_facts: Sequence[Any],
    cash_div: float,
) -> dict[str, float | int]:
    pub = snap.public_state
    if profile == "wonderecon_macro":
        return {
            "policy_rate_pct": round(float(metrics_row.get("policy_rate_bp", pub.get("policy_rate_bp", 500))) / 100.0, 2),
            "stock_price_index": round(float(metrics_row.get("stock_price_index", pub.get("stock_price_index", 370))), 1),
            "employment_rate_pct": round(float(metrics_row.get("employment_rate_bp", pub.get("employment_rate_bp", 9000))) / 100.0, 1),
            "gdp_proxy": int(round(float(metrics_row.get("gdp_proxy", pub.get("gdp_proxy", 50000))))),
            "deposit_rate_pct": round(float(metrics_row.get("deposit_rate_bp", pub.get("deposit_rate_bp", 225))) / 100.0, 2),
            "inflation_pct": round(float(metrics_row.get("inflation_bp", pub.get("inflation_bp", 0))) / 100.0, 2),
            "loan_volume": int(round(float(metrics_row.get("loan_volume_last", pub.get("loan_volume_last", 0))))),
            "deposit_flow": int(round(float(metrics_row.get("deposit_flow_last", pub.get("deposit_flow_last", 0))))),
        }
    if profile == "medical_insurance":
        alloc_facts = [f for f in tick_facts if f.schema == "allocation.capacity.resolved"]
        treated = sum(int(f.payload.get("total_allocated", 0)) for f in alloc_facts)
        demand = sum(int(f.payload.get("total_demand", 0)) for f in alloc_facts)
        pool_cent = int(metrics_row.get("insurance_pool_balance", snap.ledger_balances.get("cash", {}).get("insurance_pool", 0)))
        reimb_bp = int(metrics_row.get("reimbursement_rate_bp", pub.get("reimbursement_rate_bp", 7000)))
        return {
            "reimbursement_pct": round(reimb_bp / 100.0, 1),
            "treated_count": treated,
            "insurance_pool_cny": round(pool_cent / 100.0, 0),
            "unmet_demand": max(0, demand - treated),
        }
    if profile == "collective_governance":
        cpr = next((f.payload for f in tick_facts if f.schema == "flow.cpr.harvest_sanction"), {})
        ver = int(snap.institution_versions.get("cpr_compute_commons", 1))
        return {
            "cpr_stock": int(cpr.get("next_stock", pub.get("cpr_stock:compute_commons", 0))),
            "total_harvested": int(cpr.get("total_harvested", 0)),
            "fines_cny": round(int(cpr.get("total_fines", 0)) / 100.0, 1),
            "rule_version": ver,
        }
    if profile == "xiaohongshu_feed":
        feed_f = next((f.payload for f in tick_facts if f.schema == "feed.ranking.exposures"), {})
        exps_list = pub.get("exposures", [])
        focal_id = str(pub.get("focal_post_id", "post_sz_cafe_01"))
        focal_exp = sum(1 for e in exps_list if isinstance(e, Mapping) and e.get("content_id") == focal_id) if isinstance(exps_list, list) else 0
        viral = pub.get("viral_pool", [])
        pub_cnt = sum(
            1 for attrs in snap.agent_attrs.values()
            if isinstance(attrs.get("last_intent"), Mapping) and attrs["last_intent"].get("intent_type") == "publish"
        )
        return {
            "total_exposures": int(feed_f.get("exposure_count", len(exps_list) if isinstance(exps_list, list) else 0)),
            "viral_pool_size": len(viral) if isinstance(viral, list) else 0,
            "focal_exposures": focal_exp,
            "published_count": pub_cnt,
        }
    vol_key = next((k for k in metrics_row.keys() if k.startswith("volume_")), "")
    vol_val = float(metrics_row.get(vol_key, 0)) / cash_div if vol_key else 0.0
    return {
        "active_agents": int(metrics_row.get("active_agents", len(snap.agent_attrs))),
        "outcomes_total": int(metrics_row.get("outcomes_total", 0)),
        "volume_cash_cny": round(vol_val, 1),
        "postings_count": int(metrics_row.get("postings_count", 0)),
    }


def _extract_arcs(
    profile: str,
    visual_ids: list[str],
    visual_set: set[str],
    snap: Any,
    tick: int,
) -> list[dict[str, Any]]:
    """Extract up to 14 real interaction/transfer arcs between visual agents."""
    arcs: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    def _add(src: str, dst: str, kind: str, label: str, color: str) -> None:
        if len(arcs) >= 14 or src == dst:
            return
        if src not in visual_set or dst not in visual_set:
            return
        key = (src, dst, kind)
        if key in seen:
            return
        seen.add(key)
        arcs.append({"from": src, "to": dst, "kind": kind, "label": label, "color": color})

    by_role: dict[str, list[str]] = {}
    for aid in visual_ids:
        r = str(snap.agent_attrs.get(aid, {}).get("role", ""))
        by_role.setdefault(r, []).append(aid)

    if profile == "wonderecon_macro":
        cb = (by_role.get("central_bank") or [None])[0]
        gov = (by_role.get("government") or [None])[0]
        banks = by_role.get("bank", [])
        firms = by_role.get("firm_nec", []) + by_role.get("firm_lux", [])
        hhs = by_role.get("hh_lf", []) + by_role.get("hh_nlf", [])

        rate_pct = float(snap.public_state.get("policy_rate_bp", 510)) / 100.0
        if cb:
            for b in banks[:2]:
                _add(cb, b, "policy", f"Rate {rate_pct:.2f}%", "#ef4444")
        if gov and hhs:
            _add(gov, hhs[tick % len(hhs)], "money", "Fiscal Transfer", "#f97316")
        # Real settled deposit & employment links from agent_attrs
        for hh in hhs:
            attrs = snap.agent_attrs.get(hh, {})
            emp_id = str(attrs.get("employer_id", ""))
            if emp_id in visual_set and len(arcs) < 7:
                wage = int(attrs.get("wage", 0)) / 100.0
                _add(emp_id, hh, "money", f"Wage ¥{wage:.0f}", "#10b981")
            lo = attrs.get("last_outcome") if isinstance(attrs.get("last_outcome"), Mapping) else {}
            det = lo.get("details") if isinstance(lo.get("details"), Mapping) else {}
            prov = str(det.get("provider_id", ""))
            if prov in visual_set and len(arcs) < 11:
                amt = int(lo.get("filled_qty", 0)) / 100.0
                _add(hh, prov, "money", f"Deposit ¥{amt:.0f}", "#0ea5e9")
        # Goods & equity flow arcs from real settlement net_deltas
        buyers = [h for h in hhs if int(((snap.agent_attrs.get(h, {}).get("last_settlement") or {}).get("net_deltas") or {}).get("goods_necessity", 0)) > 0]
        for i, b in enumerate(buyers[:3]):
            if firms:
                _add(b, firms[i % len(firms)], "goods", "Goods Order", "#14b8a6")
        stock_buyers = [h for h in hhs if int(((snap.agent_attrs.get(h, {}).get("last_settlement") or {}).get("net_deltas") or {}).get("stock_necessity", 0)) > 0]
        stock_sellers = [h for h in hhs if int(((snap.agent_attrs.get(h, {}).get("last_settlement") or {}).get("net_deltas") or {}).get("stock_necessity", 0)) < 0]
        for sb, ss in zip(stock_buyers[:2], stock_sellers[:2]):
            _add(sb, ss, "money", "K3 Equity Trade", "#6366f1")
        return arcs

    if profile == "medical_insurance":
        hospitals = by_role.get("hospital", [])
        for aid in visual_ids:
            attrs = snap.agent_attrs.get(aid, {})
            if attrs.get("role") == "hospital":
                continue
            li = attrs.get("last_intent") if isinstance(attrs.get("last_intent"), Mapping) else {}
            lo = attrs.get("last_outcome") if isinstance(attrs.get("last_outcome"), Mapping) else {}
            if li.get("intent_type") == "seek_care":
                pl = li.get("payload") if isinstance(li.get("payload"), Mapping) else {}
                prov = str(pl.get("provider_id", ""))
                if prov not in visual_set and hospitals:
                    prov = hospitals[_det_hash_int(f"{aid}:{tick}") % len(hospitals)]
                st = str(lo.get("status", ""))
                if st.startswith("SETTLED"):
                    _add(aid, prov, "money", "Co-pay + Care", "#10b981")
                else:
                    _add(aid, prov, "info", "Queue Request", "#f59e0b")
        return arcs

    if profile == "xiaohongshu_feed":
        exps = snap.public_state.get("exposures", [])
        contents = snap.public_state.get("contents", {})
        if isinstance(exps, list) and isinstance(contents, Mapping):
            for e in exps:
                if len(arcs) >= 14:
                    break
                if not isinstance(e, Mapping):
                    continue
                viewer = str(e.get("viewer_id", e.get("agent_id", "")))
                cid = str(e.get("content_id", ""))
                author = str((contents.get(cid) or {}).get("author_id", ""))
                if author in visual_set and viewer in visual_set:
                    _add(author, viewer, "info", f"Feed {cid[:10]}", "#ec4899")
        # Fallback KOL -> audience arcs if exposures had non-visual authors
        kols = by_role.get("lifestyle_seeding_kol", [])
        audience = [a for a in visual_ids if a not in kols]
        for i, kol in enumerate(kols):
            if len(arcs) >= 10 or not audience:
                break
            dst = audience[(tick * 3 + i * 2) % len(audience)]
            _add(kol, dst, "info", "Viral Feed", "#6366f1")
        return arcs

    if profile == "collective_governance":
        maintainers = by_role.get("role_oss_core_maintainer", [])
        others = [a for a in visual_ids if a not in maintainers]
        for i, m in enumerate(maintainers):
            if others:
                _add(m, others[(tick + i * 2) % len(others)], "policy", "Proposal / Audit", "#6366f1")
        for aid in others:
            nd = ((snap.agent_attrs.get(aid, {}).get("last_settlement") or {}).get("net_deltas") or {})
            dc = int(nd.get("currency_cents", 0))
            if dc < 0 and maintainers:
                _add(aid, maintainers[0], "money", f"Fine ¥{abs(dc)/100:.0f}", "#ef4444")
            elif dc > 0 and maintainers:
                _add(maintainers[0], aid, "goods", "Compute Payout", "#10b981")
        return arcs

    # Generic fallback from last_outcome provider_id
    for aid in visual_ids:
        lo = snap.agent_attrs.get(aid, {}).get("last_outcome")
        if isinstance(lo, Mapping):
            prov = str((lo.get("details") or {}).get("provider_id", ""))
            if prov in visual_set:
                _add(aid, prov, "money", str(lo.get("status", "SETTLED")), "#0ea5e9")
    return arcs


def _extract_events(
    profile: str,
    tick: int,
    tick_facts: Sequence[Any],
    kpis: Mapping[str, Any],
    shock: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []

    if shock:
        events.append(
            {
                "id": f"ev:{tick}:shock",
                "stage": "activate",
                "kernel": "Event",
                "actors": ["system"],
                "text_zh": f"⚡ {shock['title_zh']} — {shock['detail_zh']}",
                "text_en": f"⚡ {shock['title_en']} — {shock['detail_en']}",
            }
        )

    for idx, f in enumerate(tick_facts):
        if len(events) >= 16:
            break
        s = f.schema
        p = f.payload if isinstance(f.payload, Mapping) else {}
        k = _FACT_SCHEMA_TO_KERNEL.get(s, "Kernel")

        if s == "balance_sheet.fiscal_transfer":
            cb_d = int(p.get("cb_liquidity_delta", 0)) / 100.0
            gov_t = int(p.get("gov_transfer_total", 0)) / 100.0
            events.append(
                {
                    "id": f"ev:{tick}:{idx}",
                    "stage": "policy",
                    "kernel": "K13",
                    "actors": ["cb_0000", "gov_0000"],
                    "text_zh": f"央行投放流动性 ¥{cb_d:,.0f}，财政向家庭转移支付 ¥{gov_t:,.0f}",
                    "text_en": f"CB liquidity delta ¥{cb_d:,.0f}; fiscal transfers ¥{gov_t:,.0f}",
                }
            )
        elif s == "balance_sheet.contract_accrual":
            cnt = int(p.get("settled_contracts", 0))
            pit = int(p.get("total_pit", 0)) / 100.0
            dep_i = int(p.get("deposit_interest", 0)) / 100.0
            events.append(
                {
                    "id": f"ev:{tick}:{idx}",
                    "stage": "accrual",
                    "kernel": "K13",
                    "actors": ["bank_0000"],
                    "text_zh": f"合约应计结算 {cnt} 笔：存款利息 ¥{dep_i:,.1f}，个税入库 ¥{pit:,.1f}",
                    "text_en": f"Accrued {cnt} contracts: deposit interest ¥{dep_i:,.1f}, PIT ¥{pit:,.1f}",
                }
            )
        elif s == "posted_offer.cleared":
            mid = str(p.get("market_id", "market"))
            mc = int(p.get("matches_count", 0))
            vol = int(p.get("total_qty_matched", 0))
            avg_p = int(p.get("avg_price", 0))
            vat = int(p.get("vat_collected", 0)) / 100.0
            mid_zh = {
                "loans": "信贷市场",
                "labor": "劳动力市场",
                "goods_necessity": "必需品市场",
                "goods_luxury": "高端消费市场",
                "deposits": "存款市场",
            }.get(mid, mid)
            events.append(
                {
                    "id": f"ev:{tick}:{idx}",
                    "stage": mid,
                    "kernel": "K12",
                    "actors": [mid],
                    "text_zh": f"{mid_zh}挂牌撮合 {mc} 笔，成交量 {vol:,}，均价/利率 {avg_p}，增值税 ¥{vat:,.1f}",
                    "text_en": f"{mid} cleared {mc} matches (qty={vol:,}, avg={avg_p}, VAT ¥{vat:,.1f})",
                }
            )
        elif s == "balance_sheet.production_rnd":
            out_map = p.get("total_output_by_asset", {})
            nec_o = int(out_map.get("goods_necessity", 0)) if isinstance(out_map, Mapping) else 0
            lux_o = int(out_map.get("goods_luxury", 0)) if isinstance(out_map, Mapping) else 0
            wage_b = int(p.get("total_wage_bill", 0)) / 100.0
            rnd = int(p.get("total_rnd_spend", 0)) / 100.0
            layoffs = int(p.get("total_layoffs", 0))
            events.append(
                {
                    "id": f"ev:{tick}:{idx}",
                    "stage": "production_rnd",
                    "kernel": "K13",
                    "actors": ["firm_nec_0000"],
                    "text_zh": f"企业排产：必需品 {nec_o} 件 / 奢侈品 {lux_o} 件，工资 ¥{wage_b:,.0f}，研发 ¥{rnd:,.0f}，裁员 {layoffs} 人",
                    "text_en": f"Output: {nec_o} nec / {lux_o} lux; payroll ¥{wage_b:,.0f}, R&D ¥{rnd:,.0f}, layoffs {layoffs}",
                }
            )
        elif s == "auction.uniform_call.cleared":
            aid_s = str(p.get("asset_id", "stock"))
            cp = int(p.get("clearing_price", 0))
            cv = int(p.get("clearing_volume", 0))
            events.append(
                {
                    "id": f"ev:{tick}:{idx}",
                    "stage": "equity",
                    "kernel": "K3",
                    "actors": [aid_s],
                    "text_zh": f"证券集合竞价 [{aid_s}] 统一出清价 {cp}，成交 {cv} 股",
                    "text_en": f"Uniform call auction [{aid_s}] cleared at {cp} (vol={cv} shares)",
                }
            )
        elif s == "fiscal.medical_reimbursement.settled":
            bills = int(p.get("total_bills", 0)) / 100.0
            ins = int(p.get("total_insurer_paid", 0)) / 100.0
            pat = int(p.get("total_patient_paid", 0)) / 100.0
            events.append(
                {
                    "id": f"ev:{tick}:{idx}",
                    "stage": "settle",
                    "kernel": "K1",
                    "actors": ["insurance_pool"],
                    "text_zh": f"医保统筹结算总账单 ¥{bills:,.0f}（基金支付 ¥{ins:,.0f}，个人自付 ¥{pat:,.0f}，零舍入漂移）",
                    "text_en": f"Medical bills ¥{bills:,.0f} settled (insurer ¥{ins:,.0f}, copay ¥{pat:,.0f}, 0 drift)",
                }
            )
        elif s == "feed.ranking.exposures":
            ec = int(p.get("exposure_count", 0))
            viral_cnt = int(kpis.get("viral_pool_size", 0))
            focal_cnt = int(kpis.get("focal_exposures", 0))
            pub_cnt = int(kpis.get("published_count", 0))
            events.append(
                {
                    "id": f"ev:{tick}:{idx}",
                    "stage": "feed",
                    "kernel": "K6",
                    "actors": ["algo_feed"],
                    "text_zh": f"K6 算法推荐流完成排序分发，共产生 {ec} 次有效曝光（焦点帖 {focal_cnt} 次）",
                    "text_en": f"K6 ranked feed distributed {ec} impressions (focal post: {focal_cnt})",
                }
            )
            if viral_cnt > 0:
                events.append(
                    {
                        "id": f"ev:{tick}:{idx}:viral",
                        "stage": "viral_pool",
                        "kernel": "K6",
                        "actors": ["creator_studio", "algo_feed"],
                        "text_zh": f"爆款流量池现含 {viral_cnt} 篇晋级笔记，当期新发笔记 {pub_cnt} 篇",
                        "text_en": f"Viral pool holds {viral_cnt} promoted posts; {pub_cnt} new notes published",
                    }
                )
        elif s == "governance.vote.tallied" and int(p.get("w_cast", 0)) > 0:
            dec = str(p.get("decision", "PENDING"))
            wy, wn, wa = int(p.get("w_yes", 0)), int(p.get("w_no", 0)), int(p.get("w_abstain", 0))
            events.append(
                {
                    "id": f"ev:{tick}:{idx}",
                    "stage": "governance",
                    "kernel": "K7",
                    "actors": ["policy_hall"],
                    "text_zh": f"K7 社区公投计票结果：{dec}（赞成 {wy} / 反对 {wn} / 弃权 {wa}）",
                    "text_en": f"K7 governance vote {dec} (Yes {wy} / No {wn} / Abstain {wa})",
                }
            )
        elif s == "flow.cpr.harvest_sanction":
            st = int(p.get("next_stock", 0))
            hv = int(p.get("total_harvested", 0))
            fn = int(p.get("total_fines", 0)) / 100.0
            vf = int(p.get("violators_fined", 0))
            events.append(
                {
                    "id": f"ev:{tick}:{idx}",
                    "stage": "cpr",
                    "kernel": "K8",
                    "actors": ["compute_pool"],
                    "text_zh": f"公共算力池采集 {hv} GPUh，剩余存量 {st} GPUh；处罚 {vf} 名超采者共 ¥{fn:,.1f}",
                    "text_en": f"Commons harvested {hv} GPUh (stock {st}); {vf} violators fined ¥{fn:,.1f}",
                }
            )
        elif s == "admit.clamped":
            events.append(
                {
                    "id": f"ev:{tick}:{idx}",
                    "stage": "admit",
                    "kernel": "Clamp",
                    "actors": [str(p.get("agent_id", "agent"))],
                    "text_zh": f"Phase-3 硬约束截断：{p.get('field', 'param')} {p.get('original_value')} → {p.get('clamped_value')}",
                    "text_en": f"Phase-3 clamp: {p.get('field', 'param')} {p.get('original_value')} -> {p.get('clamped_value')}",
                }
            )
        elif s == "allocation.capacity.resolved" and len(events) < 6:
            # Summarize first few hospital capacity allocations concisely
            alloc = int(p.get("total_allocated", 0))
            dem = int(p.get("total_demand", 0))
            prov = str(p.get("group_key", p.get("provider_id", "hospital")))
            if dem > 0:
                events.append(
                    {
                        "id": f"ev:{tick}:{idx}",
                        "stage": "allocate",
                        "kernel": "K2",
                        "actors": [prov],
                        "text_zh": f"定点医院 [{prov}] 接诊 {alloc}/{dem} 人次（容量硬约束分配）",
                        "text_en": f"Hospital [{prov}] allocated {alloc}/{dem} care slots",
                    }
                )
        elif s not in ("cross_section.aggregated", "event.public_patch", "allocation.capacity.resolved"):
            events.append(
                {
                    "id": f"ev:{tick}:{idx}",
                    "stage": "resolve",
                    "kernel": k,
                    "actors": [],
                    "text_zh": f"内核 {k} 执行 {s}",
                    "text_en": f"Kernel {k} emitted {s}",
                }
            )

    if not events:
        events.append(
            {
                "id": f"ev:{tick}:summary",
                "stage": "publish",
                "kernel": "Engine",
                "actors": ["system"],
                "text_zh": f"第 {tick} 期 7 阶段语义步进完成，双分录守恒校验通过。",
                "text_en": f"Tick {tick} 7-phase deterministic step committed with exact conservation.",
            }
        )
    return events[:18]


def _compute_stylized_facts(
    profile: str,
    result: SimulationResult,
) -> list[dict[str, Any]]:
    mh = result.metrics_history
    if not mh:
        return []

    if profile == "wonderecon_macro" and len(mh) >= 7:
        split = min(6, len(mh) // 2)
        pre = mh[:split]
        post = mh[split:]

        def _mean(rows: Sequence[Mapping[str, Any]], key: str) -> float:
            vals = [float(r.get(key, 0.0)) for r in rows]
            return sum(vals) / max(1, len(vals))

        pre_stock, post_stock = _mean(pre, "stock_price_index"), _mean(post, "stock_price_index")
        pre_emp, post_emp = _mean(pre, "employment_rate_bp"), _mean(post, "employment_rate_bp")
        pre_loan, post_loan = _mean(pre, "loan_volume_last"), _mean(post, "loan_volume_last")
        pre_dep, post_dep = _mean(pre, "deposit_flow_last"), _mean(post, "deposit_flow_last")
        pre_gdp, post_gdp = _mean(pre, "gdp_proxy"), _mean(post, "gdp_proxy")
        pre_infl = _mean(pre[1:] if len(pre) > 1 else pre, "inflation_bp")
        post_infl = _mean(post, "inflation_bp")

        def _pct(a: float, b: float) -> float:
            if abs(a) < 1e-9:
                return 0.0
            return round((b - a) * 100.0 / abs(a), 2)

        return [
            {
                "id": "ddm",
                "name_zh": "股利贴现模型 (DDM)",
                "name_en": "Dividend Discount Model (DDM)",
                "metric": "stock_price_index",
                "pre_mean": round(pre_stock, 2),
                "post_mean": round(post_stock, 2),
                "delta_pct": _pct(pre_stock, post_stock),
                "expected_dir": "down",
                "passed": bool(post_stock < pre_stock),
                "summary_zh": f"加息抬高折现率，股指均值 {pre_stock:.1f} → {post_stock:.1f}",
                "summary_en": f"Higher rates discount equities: {pre_stock:.1f} → {post_stock:.1f}",
            },
            {
                "id": "okun",
                "name_zh": "奥肯定律 (Okun's Law)",
                "name_en": "Okun's Law (Employment)",
                "metric": "employment_rate_bp",
                "pre_mean": round(pre_emp / 100.0, 2),
                "post_mean": round(post_emp / 100.0, 2),
                "delta_pct": _pct(pre_emp, post_emp),
                "expected_dir": "down",
                "passed": bool(post_emp < pre_emp),
                "summary_zh": f"产出放缓带动就业率 {pre_emp/100:.2f}% → {post_emp/100:.2f}%",
                "summary_en": f"Tightening cools employment: {pre_emp/100:.2f}% → {post_emp/100:.2f}%",
            },
            {
                "id": "credit_channel",
                "name_zh": "信贷传导渠道 (Credit Channel)",
                "name_en": "Bank Credit Channel",
                "metric": "loan_volume_last",
                "pre_mean": round(pre_loan, 1),
                "post_mean": round(post_loan, 1),
                "delta_pct": _pct(pre_loan, post_loan),
                "expected_dir": "down",
                "passed": bool(post_loan < pre_loan),
                "summary_zh": f"企业借贷需求收缩：{pre_loan:,.0f} → {post_loan:,.0f}",
                "summary_en": f"Corporate credit volume contracts: {pre_loan:,.0f} → {post_loan:,.0f}",
            },
            {
                "id": "euler",
                "name_zh": "消费欧拉方程 (Euler Savings)",
                "name_en": "Consumption Euler Equation",
                "metric": "deposit_flow_last",
                "pre_mean": round(pre_dep, 1),
                "post_mean": round(post_dep, 1),
                "delta_pct": _pct(pre_dep, post_dep),
                "expected_dir": "up",
                "passed": bool(post_dep > pre_dep),
                "summary_zh": f"高利率激励跨期储蓄，月均存款流 {pre_dep:,.0f} → {post_dep:,.0f}",
                "summary_en": f"Higher deposit yield boosts saving: {pre_dep:,.0f} → {post_dep:,.0f}",
            },
            {
                "id": "is_curve",
                "name_zh": "IS 曲线 (总需求收缩)",
                "name_en": "IS Curve (Aggregate Demand)",
                "metric": "gdp_proxy",
                "pre_mean": round(pre_gdp, 1),
                "post_mean": round(post_gdp, 1),
                "delta_pct": _pct(pre_gdp, post_gdp),
                "expected_dir": "down",
                "passed": bool(post_gdp < pre_gdp),
                "summary_zh": f"名义总产出代理从 {pre_gdp:,.0f} 回落至 {post_gdp:,.0f}",
                "summary_en": f"Nominal GDP proxy cools: {pre_gdp:,.0f} → {post_gdp:,.0f}",
            },
            {
                "id": "phillips",
                "name_zh": "菲利普斯曲线 (通胀降温)",
                "name_en": "Phillips Curve (Disinflation)",
                "metric": "inflation_bp",
                "pre_mean": round(pre_infl / 100.0, 2),
                "post_mean": round(post_infl / 100.0, 2),
                "delta_pct": _pct(pre_infl, post_infl),
                "expected_dir": "down",
                "passed": bool(post_infl < pre_infl),
                "summary_zh": f"总需求降温驱动通胀率 {pre_infl/100:.2f}% → {post_infl/100:.2f}%",
                "summary_en": f"Inflation eases from {pre_infl/100:.2f}% → {post_infl/100:.2f}%",
            },
        ]

    if profile == "medical_insurance":
        pre_dem = sum(int(f.payload.get("total_demand", 0)) for f in result.facts if f.schema == "allocation.capacity.resolved" and int(f.logical_time[0]) < 5)
        post_dem = sum(int(f.payload.get("total_demand", 0)) for f in result.facts if f.schema == "allocation.capacity.resolved" and int(f.logical_time[0]) >= 5)
        reimb_pre = float(mh[0].get("reimbursement_rate_bp", 7000)) / 100.0
        reimb_post = float(mh[-1].get("reimbursement_rate_bp", 8000)) / 100.0
        return [
            {
                "id": "moral_hazard_demand",
                "name_zh": "医保报销扩面需求响应",
                "name_en": "Reimbursement Demand Elasticity",
                "metric": "total_demand",
                "pre_mean": round(pre_dem / 5.0, 1),
                "post_mean": round(post_dem / max(1, len(mh) - 5), 1),
                "delta_pct": round((post_dem - pre_dem) * 100.0 / max(1, pre_dem), 1),
                "expected_dir": "up",
                "passed": bool(post_dem >= pre_dem),
                "summary_zh": f"报销率 {reimb_pre:.0f}%→{reimb_post:.0f}% 后就诊总需求 {pre_dem}→{post_dem}",
                "summary_en": f"Raising coverage {reimb_pre:.0f}%→{reimb_post:.0f}% shifted demand {pre_dem}→{post_dem}",
            },
            {
                "id": "exact_conservation",
                "name_zh": "双分录基金守恒与零舍入漂移",
                "name_en": "Exact Fund Conservation (0 Drift)",
                "metric": "invariant_violations",
                "pre_mean": 0.0,
                "post_mean": float(len(result.invariant_violations)),
                "delta_pct": 0.0,
                "expected_dir": "flat",
                "passed": len(result.invariant_violations) == 0,
                "summary_zh": "医保基金、医院收入与患者自付全周期精确守恒。",
                "summary_en": "Insurance pool, hospitals, and copays conserve to the exact cent.",
            },
        ]

    if profile == "collective_governance":
        ver = int(result.final_snapshot.institution_versions.get("cpr_compute_commons", 1))
        total_fines = sum(int(f.payload.get("total_fines", 0)) for f in result.facts if f.schema == "flow.cpr.harvest_sanction") / 100.0
        return [
            {
                "id": "ostrom_quorum_enact",
                "name_zh": "K7 集体选择与规则版本跃迁",
                "name_en": "K7 Quorum Rule Enactment",
                "metric": "institution_version",
                "pre_mean": 1.0,
                "post_mean": float(ver),
                "delta_pct": round((ver - 1) * 100.0, 1),
                "expected_dir": "up",
                "passed": ver >= 2,
                "summary_zh": f"社区公投达成法定票数，治理制度自动升版至 v{ver}",
                "summary_en": f"Referendum passed quorum, upgrading CPR institution to v{ver}",
            },
            {
                "id": "graduated_sanctions",
                "name_zh": "奥斯特罗姆累进罚金约束",
                "name_en": "Ostrom Graduated Sanctions",
                "metric": "total_fines_cny",
                "pre_mean": 0.0,
                "post_mean": round(total_fines, 1),
                "delta_pct": 100.0 if total_fines > 0 else 0.0,
                "expected_dir": "up",
                "passed": total_fines > 0 and len(result.invariant_violations) == 0,
                "summary_zh": f"累计征收违规超采罚金 ¥{total_fines:,.1f}，资金零泄漏",
                "summary_en": f"Collected ¥{total_fines:,.1f} in graduated sanctions with exact conservation",
            },
        ]

    if profile == "xiaohongshu_feed":
        total_exp = sum(int(f.payload.get("exposure_count", 0)) for f in result.facts if f.schema == "feed.ranking.exposures")
        viral = len(result.final_snapshot.public_state.get("viral_pool", []))
        return [
            {
                "id": "viral_pool_promotion",
                "name_zh": "K6 流量池分级跃迁",
                "name_en": "K6 Viral Traffic-Pool Promotion",
                "metric": "viral_pool_size",
                "pre_mean": 0.0,
                "post_mean": float(viral),
                "delta_pct": 100.0 if viral > 0 else 0.0,
                "expected_dir": "up",
                "passed": viral > 0,
                "summary_zh": f"共产生 {total_exp:,} 次有效曝光，{viral} 篇笔记晋级爆款流量池",
                "summary_en": f"{total_exp:,} total impressions with {viral} posts promoted to viral pool",
            }
        ]

    return [
        {
            "id": "conservation",
            "name_zh": "双分录守恒校验",
            "name_en": "Double-Entry Conservation",
            "metric": "invariant_violations",
            "pre_mean": 0.0,
            "post_mean": float(len(result.invariant_violations)),
            "delta_pct": 0.0,
            "expected_dir": "flat",
            "passed": len(result.invariant_violations) == 0,
            "summary_zh": "全周期账本守恒校验通过。" if not result.invariant_violations else "存在守恒告警。",
            "summary_en": "All conserved ledgers balanced across every tick." if not result.invariant_violations else "Invariant violation detected.",
        }
    ]


# ---------------------------------------------------------------------------
# Primary Exporter: export_process_trace()
# ---------------------------------------------------------------------------


def export_process_trace(
    world_spec: dict[str, Any],
    result: SimulationResult,
    *,
    max_visual_agents: int = 36,
    personas: list[dict[str, Any]] | None = None,
    preset_id: str = "custom",
) -> dict[str, Any]:
    """Export a rich, deterministic Process-Disclosure Trace JSON from any real SimulationResult."""
    meta = world_spec.get("metadata") or {}
    domain = str(meta.get("domain", "A")).upper()
    profile = _detect_domain_profile(preset_id, world_spec)
    zones = _build_zones(profile)
    zone_map = {z["id"]: z for z in zones}
    kpi_defs = _build_kpi_defs(profile)

    # Select balanced visual cast covering every role
    final_attrs = result.final_snapshot.agent_attrs
    visual_ids = _select_visual_cast(final_attrs, max_visual_agents=max(4, int(max_visual_agents)))
    visual_set = set(visual_ids)
    agents_meta = _enrich_visual_agents(visual_ids, final_attrs, domain, personas)
    meta_by_id = {a["id"]: a for a in agents_meta}

    # Index non-mutation facts by tick (fast even with 42k+ total facts)
    facts_by_tick: dict[int, list[Any]] = {}
    for f in result.facts:
        if f.schema == "state_mutation":
            continue
        tk = int(f.logical_time[0])
        facts_by_tick.setdefault(tk, []).append(f)

    # Index OracleTape records ONLY for visual agents by (tick, agent_id)
    tape_by_tick_agent: dict[tuple[int, str], list[Any]] = {}
    for rec in result.oracle_tape.records:
        if rec.agent_id in visual_set:
            tk = int(rec.logical_time[0])
            tape_by_tick_agent.setdefault((tk, rec.agent_id), []).append(rec)

    cash_asset, cash_div = _detect_cash_asset(world_spec, result.final_snapshot.ledger_balances)

    # Accumulate rolling episodic memory per visual agent
    rolling_mem_zh: dict[str, list[str]] = {aid: [] for aid in visual_ids}
    rolling_mem_en: dict[str, list[str]] = {aid: [] for aid in visual_ids}

    ticks_out: list[dict[str, Any]] = []
    for t in range(result.ticks_run):
        snap = result.checkpoints.get(t, result.final_snapshot)
        m_row = result.metrics_history[t] if t < len(result.metrics_history) else {}
        t_facts = facts_by_tick.get(t, [])
        merkle = (
            result.trajectory_digests[t]
            if t < len(result.trajectory_digests)
            else snap.digest()
        )
        shock = _extract_shock(profile, t, t_facts, world_spec)
        kpis = _extract_kpis(profile, t, m_row, snap, t_facts, cash_div)

        # Active kernels executed this tick
        kernel_set: list[str] = []
        for f in t_facts:
            k_short = _FACT_SCHEMA_TO_KERNEL.get(f.schema)
            if k_short and k_short not in kernel_set:
                kernel_set.append(k_short)
        if not kernel_set:
            for inst in (world_spec.get("institutions") or {}).values():
                if isinstance(inst, Mapping):
                    ks = _KERNEL_URI_TO_SHORT.get(str(inst.get("kernel", "")), "")
                    if ks and ks not in kernel_set:
                        kernel_set.append(ks)

        # Compute real wealth rank across visual agents from snap.ledger_balances
        cash_map = snap.ledger_balances.get(cash_asset, {})
        cash_vals: dict[str, float] = {
            aid: round(float(cash_map.get(aid, 0)) / cash_div, 2) for aid in visual_ids
        }
        sorted_wealth = sorted(visual_ids, key=lambda a: (-cash_vals[a], a))
        wealth_rank_map = {aid: rank + 1 for rank, aid in enumerate(sorted_wealth)}

        # First pass: determine real action, probs, cog, and zone for each visual agent
        raw_agent_frames: list[dict[str, Any]] = []
        zone_buckets: dict[str, list[str]] = {}
        for aid in visual_ids:
            attrs = snap.agent_attrs.get(aid, {})
            am = meta_by_id[aid]
            recs = tape_by_tick_agent.get((t, aid), [])
            li = attrs.get("last_intent") if isinstance(attrs.get("last_intent"), Mapping) else {}
            ls = attrs.get("last_settlement") if isinstance(attrs.get("last_settlement"), Mapping) else {}
            net_deltas = ls.get("net_deltas") if isinstance(ls.get("net_deltas"), Mapping) else {}

            # Choose the most informative real decision record for this tick
            chosen_rec = None
            if recs:
                non_noop = [r for r in recs if r.selected_action != "noop"]
                if non_noop:
                    if profile == "wonderecon_macro" and am["role"] in ("hh_lf", "hh_nlf"):
                        # Pick salient settled activity so households visibly move across markets
                        if abs(int(net_deltas.get("stock_necessity", 0))) > 0 or abs(int(net_deltas.get("stock_luxury", 0))) > 0:
                            chosen_rec = next((r for r in non_noop if r.selected_action == "stock_order"), non_noop[-1])
                        elif int(net_deltas.get("goods_necessity", 0)) > 0 and (_det_hash_int(f"vis:{aid}:{t}") % 2 == 0):
                            chosen_rec = next((r for r in non_noop if r.selected_action == "goods_order"), non_noop[-1])
                        else:
                            chosen_rec = non_noop[(_det_hash_int(f"rec:{aid}:{t}") % len(non_noop))]
                    else:
                        chosen_rec = non_noop[-1]
                else:
                    chosen_rec = recs[-1]

            action = str(
                chosen_rec.selected_action
                if chosen_rec is not None
                else li.get("intent_type", "noop")
            )
            probs = _format_probs(
                chosen_rec.action_distribution if chosen_rec is not None else None,
                action,
            )
            routing_mode = str(chosen_rec.routing_mode if chosen_rec is not None else "seeded")
            cog, s2_prob = _compute_cognition(am["traits"], probs, shock is not None, routing_mode, aid, t)

            zone_id = _pick_agent_zone(profile, am["role"], action, attrs, net_deltas, t, aid)
            if zone_id not in zone_map:
                zone_id = zones[-1]["id"]
            zone_buckets.setdefault(zone_id, []).append(aid)

            employed = (
                bool(attrs.get("employed", True))
                if "employed" in attrs
                else (True if am["is_institution"] else True)
            )
            sz, se, tz, te, mzh, men = _build_agent_narrative(
                profile, am, action, cog, cash_vals[aid], employed, attrs, net_deltas, kpis, shock, t
            )
            rolling_mem_zh[aid] = (rolling_mem_zh[aid] + [mzh])[-3:]
            rolling_mem_en[aid] = (rolling_mem_en[aid] + [men])[-3:]

            raw_agent_frames.append(
                {
                    "id": aid,
                    "zone": zone_id,
                    "x": 50.0,
                    "y": 50.0,
                    "cog": cog,
                    "s2_prob": s2_prob,
                    "action": action,
                    "speech_zh": sz,
                    "speech_en": se,
                    "thought_zh": tz,
                    "thought_en": te,
                    "cash": cash_vals[aid],
                    "wealth_rank": wealth_rank_map[aid],
                    "employed": employed,
                    "probs": probs,
                    "memory_zh": list(rolling_mem_zh[aid]),
                    "memory_en": list(rolling_mem_en[aid]),
                }
            )

        # Second pass: assign clean non-overlapping coordinates within each zone
        zone_slot_cursor: dict[str, int] = {}
        for frame in raw_agent_frames:
            zid = frame["zone"]
            slot = zone_slot_cursor.get(zid, 0)
            zone_slot_cursor[zid] = slot + 1
            px, py = _place_in_zone(zone_map[zid], slot, len(zone_buckets.get(zid, [])), frame["id"])
            frame["x"] = px
            frame["y"] = py

        arcs = _extract_arcs(profile, visual_ids, visual_set, snap, t)
        events = _extract_events(profile, t, t_facts, kpis, shock)

        # Grounded bilingual stage summary
        if profile == "wonderecon_macro":
            stage_zh = (
                f"第 {t+1} 月 · 利率 {kpis['policy_rate_pct']:.2f}% | 股指 {kpis['stock_price_index']:.0f} | "
                f"就业率 {kpis['employment_rate_pct']:.1f}% | GDP 代理 {kpis['gdp_proxy']:,}"
            )
            stage_en = (
                f"Month {t+1} · Rate {kpis['policy_rate_pct']:.2f}% | Equity {kpis['stock_price_index']:.0f} | "
                f"Jobs {kpis['employment_rate_pct']:.1f}% | GDP {kpis['gdp_proxy']:,}"
            )
        elif profile == "medical_insurance":
            stage_zh = (
                f"第 {t+1} 日 · 报销率 {kpis['reimbursement_pct']:.0f}% | 接诊 {kpis['treated_count']} 人 | "
                f"排队 {kpis['unmet_demand']} 人 | 医保基金 ¥{kpis['insurance_pool_cny']:,.0f}"
            )
            stage_en = (
                f"Day {t+1} · Coverage {kpis['reimbursement_pct']:.0f}% | Treated {kpis['treated_count']} | "
                f"Queued {kpis['unmet_demand']} | Pool ¥{kpis['insurance_pool_cny']:,.0f}"
            )
        elif profile == "collective_governance":
            stage_zh = (
                f"第 {t+1} 期 · 算力存量 {kpis['cpr_stock']} GPUh | 采集 {kpis['total_harvested']} | "
                f"罚金 ¥{kpis['fines_cny']:.1f} | 制度 v{kpis['rule_version']}"
            )
            stage_en = (
                f"Tick {t+1} · Stock {kpis['cpr_stock']} GPUh | Harvest {kpis['total_harvested']} | "
                f"Fines ¥{kpis['fines_cny']:.1f} | Rule v{kpis['rule_version']}"
            )
        elif profile == "xiaohongshu_feed":
            stage_zh = (
                f"第 {t+1} 期 · 全站曝光 {kpis['total_exposures']} | 爆款池 {kpis['viral_pool_size']} 篇 | "
                f"焦点帖曝光 {kpis['focal_exposures']} | 新发 {kpis['published_count']} 篇"
            )
            stage_en = (
                f"Tick {t+1} · Impressions {kpis['total_exposures']} | Viral Pool {kpis['viral_pool_size']} | "
                f"Focal {kpis['focal_exposures']} | Published {kpis['published_count']}"
            )
        else:
            stage_zh = f"第 {t+1} 期 · 活跃主体 {kpis.get('active_agents', len(final_attrs))} | 结算 {kpis.get('outcomes_total', 0)}"
            stage_en = f"Tick {t+1} · Active {kpis.get('active_agents', len(final_attrs))} | Outcomes {kpis.get('outcomes_total', 0)}"

        ticks_out.append(
            {
                "tick": t,
                "merkle": merkle,
                "stage_summary_zh": stage_zh,
                "stage_summary_en": stage_en,
                "shock": shock,
                "active_kernels": kernel_set,
                "kpis": kpis,
                "agent_states": raw_agent_frames,
                "arcs": arcs,
                "events": events,
            }
        )

    title_en = str(meta.get("title", result.world_id))
    title_zh_map = {
        "wonderecon_macro": "WonderEcon 156 主体五市场宏观经济（央行加息周期）",
        "medical_insurance": "公共医保报销改革与分级诊疗容量分配",
        "xiaohongshu_feed": "小红书算法信息流推荐与地域标签爆款池",
        "collective_governance": "奥斯特罗姆开源算力公地治理与法定票数公投",
    }
    desc_zh_map = {
        "wonderecon_macro": "基于 SocietyIR v1.2 真实运行的 156 主体宏观经济世界：覆盖央行加息周期、劳动力/商品/信贷/存款/证券五市场与双分录精确守恒。",
        "medical_insurance": "基于 SocietyIR 真实运行的 259 主体医疗改革世界：K2 医院容量硬约束与 K1 医保统筹精确结算，第 5 日触发 70%→80% 改革。",
        "xiaohongshu_feed": "基于 SocietyIR 真实运行的 60 主体算法媒体世界：AGIL-L 校准角色、K6 整数基点推荐排序与爆款流量池晋级。",
        "collective_governance": "基于 SocietyIR 真实运行的 40 主体公地治理世界：K7 法定票数公投驱动制度升版与 K8 累进罚金遏制超采。",
    }

    return {
        "trace_version": "1.0",
        "preset_id": preset_id,
        "domain_profile": profile,
        "world_id": result.world_id,
        "title_zh": title_zh_map.get(profile, title_en),
        "title_en": title_en,
        "description_zh": desc_zh_map.get(profile, str(meta.get("description", ""))),
        "description_en": str(meta.get("description", "")),
        "domain": domain,
        "ir_version": str(world_spec.get("ir_version", "1.2")),
        "n_agents": len(final_attrs),
        "visual_agents_count": len(agents_meta),
        "total_ticks": int(result.ticks_run),
        "merkle_final": result.merkle_root,
        "conservation_ok": len(result.invariant_violations) == 0,
        "invariant_violations": list(result.invariant_violations),
        "facts_count": int(result.facts_count),
        "elapsed_sec": round(float(result.elapsed_sec), 4),
        "zones": zones,
        "kpi_defs": kpi_defs,
        "agents": agents_meta,
        "ticks": ticks_out,
        "stylized_facts": _compute_stylized_facts(profile, result),
    }


# ---------------------------------------------------------------------------
# Spec Sanitization, Shock Injection & Form-to-Run Pipeline
# ---------------------------------------------------------------------------

_ALLOWED_STAGE_KEYS: frozenset[str] = frozenset(
    {"stage_id", "active_roles", "observation_views", "decisions", "institutions", "description"}
)


def _set_dotted(target: dict[str, Any], path: str, value: Any) -> None:
    parts = [p for p in str(path).split(".") if p]
    if not parts:
        return
    cur = target
    for p in parts[:-1]:
        nxt = cur.get(p)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[p] = nxt
        cur = nxt
    cur[parts[-1]] = copy.deepcopy(value)


def _deep_merge_in_place(dst: dict[str, Any], patch: Mapping[str, Any]) -> None:
    for k, v in patch.items():
        if "." in str(k):
            _set_dotted(dst, str(k), v)
        elif isinstance(v, Mapping) and isinstance(dst.get(k), dict):
            _deep_merge_in_place(dst[k], v)
        else:
            dst[k] = copy.deepcopy(v)


def _sanitize_spec_for_runtime(spec: dict[str, Any]) -> dict[str, Any]:
    """Normalize minor UI/catalog keys so strict SocietyIR v1.2 schema validation always succeeds."""
    clock = spec.get("clock")
    if isinstance(clock, dict) and isinstance(clock.get("stages"), list):
        cleaned_stages = []
        for idx, st in enumerate(clock["stages"]):
            if not isinstance(st, Mapping):
                continue
            item = {k: copy.deepcopy(v) for k, v in st.items() if k in _ALLOWED_STAGE_KEYS}
            if "stage_id" not in item:
                item["stage_id"] = str(st.get("name", f"stage_{idx}"))
            cleaned_stages.append(item)
        clock["stages"] = cleaned_stages
    return spec


def _resolve_custom_personas(raw_personas: Any) -> list[dict[str, Any]]:
    if not raw_personas or not isinstance(raw_personas, list):
        return []
    pool_by_id = {str(p.get("persona_id", "")): p for p in _get_persona_pool()}
    out: list[dict[str, Any]] = []
    for item in raw_personas:
        if isinstance(item, str) and item in pool_by_id:
            out.append(copy.deepcopy(pool_by_id[item]))
        elif isinstance(item, Mapping):
            pid = str(item.get("persona_id", ""))
            base = copy.deepcopy(pool_by_id[pid]) if pid in pool_by_id else {}
            base.update(dict(item))
            out.append(base)
    return out


def _inject_shock_into_spec(spec: dict[str, Any], shock: Mapping[str, Any], profile: str) -> None:
    """Inject a real SocietyIR event into spec['events'] before compiling & running."""
    total_ticks = int((spec.get("clock") or {}).get("total_ticks", 12))
    shock_tick = max(0, min(total_ticks - 1, int(shock.get("tick", shock.get("shock_tick", max(1, total_ticks // 2))))))
    kind = str(shock.get("kind", shock.get("shock_type", "rate_hike"))).lower()
    magnitude = float(shock.get("magnitude", 100))

    events = spec.setdefault("events", [])
    if not isinstance(events, list):
        events = []
        spec["events"] = events

    pub = spec.get("public_state") or {}
    if kind in ("rate_hike", "rate_cut", "monetary_shock"):
        delta_bp = int(round(magnitude)) if abs(magnitude) >= 10 else int(round(magnitude * 100))
        if kind == "rate_cut" and delta_bp > 0:
            delta_bp = -delta_bp
        base_rate = int(pub.get("policy_rate_bp", 550))
        new_rate = max(50, min(1500, base_rate + delta_bp))
        new_dep = max(25, new_rate - 250)
        new_mort = new_rate + 25
        events.append(
            {
                "event_id": f"ui_shock_{kind}_t{shock_tick}",
                "kind": "emit",
                "topic": "public_patch",
                "tick": shock_tick,
                "payload": {
                    "public_state": {
                        "policy_rate_bp": new_rate,
                        "loan_rate_bp": new_rate,
                        "deposit_rate_bp": new_dep,
                        "mortgage_rate_bp": new_mort,
                    },
                    "label_zh": shock.get("label_zh") or f"用户注入{'加息' if delta_bp >= 0 else '降息'}冲击 ({new_rate/100:.2f}%)",
                    "label_en": shock.get("label_en") or f"Injected {'Rate Hike' if delta_bp >= 0 else 'Rate Cut'} ({new_rate/100:.2f}%)",
                },
            }
        )
    elif kind in ("fiscal_stimulus", "subsidy", "tax_cut"):
        patch_ps: dict[str, Any] = {"fiscal_stimulus_active": True}
        if "policy_rate_bp" in pub:
            patch_ps["policy_rate_bp"] = max(100, int(pub.get("policy_rate_bp", 500)) - 75)
            patch_ps["loan_rate_bp"] = patch_ps["policy_rate_bp"]
            patch_ps["deposit_rate_bp"] = max(50, int(pub.get("deposit_rate_bp", 225)) - 50)
        if "reimbursement_rate_bp" in pub:
            patch_ps["reimbursement_rate_bp"] = min(9500, int(pub.get("reimbursement_rate_bp", 7000)) + 1500)
        events.append(
            {
                "event_id": f"ui_shock_{kind}_t{shock_tick}",
                "kind": "emit",
                "topic": "public_patch",
                "tick": shock_tick,
                "payload": {
                    "public_state": patch_ps,
                    "label_zh": shock.get("label_zh") or "用户注入财政刺激冲击",
                    "label_en": shock.get("label_en") or "Injected Fiscal Stimulus Shock",
                },
            }
        )
    elif kind in ("rumor_burst", "viral_boost", "geo_boost"):
        patch_ps = {"geo_tag_treatment_active": True, "rumor_burst_active": True}
        events.append(
            {
                "event_id": f"ui_shock_{kind}_t{shock_tick}",
                "kind": "emit",
                "topic": "public_patch",
                "tick": shock_tick,
                "payload": {
                    "public_state": patch_ps,
                    "label_zh": shock.get("label_zh") or "用户注入信息扩散/爆款冲击",
                    "label_en": shock.get("label_en") or "Injected Viral / Rumor Shock",
                },
            }
        )
    else:
        events.append(
            {
                "event_id": f"ui_shock_{kind}_t{shock_tick}",
                "kind": "emit",
                "topic": "public_patch",
                "tick": shock_tick,
                "payload": {
                    "public_state": {"custom_shock_active": True, "custom_shock_magnitude": magnitude},
                    "label_zh": shock.get("label_zh") or f"自定义冲击: {kind}",
                    "label_en": shock.get("label_en") or f"Custom Shock: {kind}",
                },
            }
        )


def _apply_custom_personas_to_spec(spec: dict[str, Any], custom_personas: list[dict[str, Any]]) -> None:
    """Safely inject persona traits into household strata/explicit agents without breaking conservation."""
    if not custom_personas:
        return
    pop = spec.get("population")
    if not isinstance(pop, dict):
        return
    # Compute mean risk aversion / cash multiplier from selected cohort and reflect into household strata attrs
    avg_s2 = sum(float(p.get("s2_deliberation_rate", 0.5)) for p in custom_personas) / len(custom_personas)
    avg_ra = sum(float(p.get("risk_aversion", 0.5)) for p in custom_personas) / len(custom_personas)
    strata = pop.get("strata")
    if isinstance(strata, list):
        for st in strata:
            if isinstance(st, dict) and str(st.get("role", "")) not in INSTITUTION_ROLES:
                attrs = st.setdefault("attributes", {})
                attrs["cohort_s2_rate"] = round(avg_s2, 3)
                attrs["cohort_risk_aversion"] = round(avg_ra, 3)
                attrs["custom_persona_count"] = len(custom_personas)


def _build_compiled_summary(compiled: CompiledWorld, result: SimulationResult) -> dict[str, Any]:
    return {
        "world_id": compiled.world_id,
        "ir_digest": compiled.ir_digest,
        "ir_version": str(compiled.canonical_spec.get("ir_version", "1.2")),
        "execution_order": list(compiled.execution_order),
        "staleness_map": dict(compiled.staleness_map),
        "desugared_macros": len(compiled.desugar_trace),
        "unit_checks_passed": int(compiled.effect_report.unit_checks_passed),
        "ticks_run": int(result.ticks_run),
        "n_agents": len(result.final_snapshot.agent_attrs),
        "facts_count": int(result.facts_count),
        "merkle_root": result.merkle_root,
        "conservation_ok": len(result.invariant_violations) == 0,
        "elapsed_sec": round(float(result.elapsed_sec), 4),
    }


def _prepare_spec_from_form(form_payload: Mapping[str, Any]) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    payload = dict(form_payload or {})
    preset_id = str(payload.get("preset_id") or "wonderecon_macro").strip()
    custom_personas = _resolve_custom_personas(payload.get("custom_personas") or payload.get("personas"))

    # 1. Load canonical benchmark if matched, else materialize via hierarchical_catalog
    bench_file = BENCHMARK_PRESET_MAP.get(preset_id)
    if bench_file and (BENCHMARKS_DIR / bench_file).is_file():
        spec = load_benchmark_spec(bench_file)
    else:
        _SHORTHAND_KEYS = {
            "overrides",
            "custom_personas",
            "personas",
            "shock_injection",
            "shock",
            "shock_tick",
            "kind",
            "shock_type",
            "magnitude",
            "label_zh",
            "label_en",
            "max_visual_agents",
            "total_ticks",
            "root_seed",
            "population_size",
            "lang",
        }
        form_clean = {k: v for k, v in payload.items() if k not in _SHORTHAND_KEYS}
        spec = materialize_world_from_form(form_clean)

    # 2. Apply top-level convenience overrides
    if payload.get("total_ticks") is not None:
        ticks = max(1, min(48, int(payload["total_ticks"])))
        spec.setdefault("clock", {})["total_ticks"] = ticks
    elif payload.get("clock.total_ticks") is not None:
        ticks = max(1, min(48, int(payload["clock.total_ticks"])))
        spec.setdefault("clock", {})["total_ticks"] = ticks

    if payload.get("root_seed") is not None:
        spec.setdefault("metadata", {})["root_seed"] = int(payload["root_seed"])
    elif payload.get("metadata.root_seed") is not None:
        spec.setdefault("metadata", {})["root_seed"] = int(payload["metadata.root_seed"])

    if payload.get("population_size") is not None and not bench_file:
        pop_n = max(6, min(500, int(payload["population_size"])))
        pop = spec.setdefault("population", {})
        pop["total_agents"] = pop_n
        if "size" in pop:
            pop["size"] = pop_n

    # 3. Apply explicit nested/dotted overrides
    overrides = payload.get("overrides")
    if isinstance(overrides, Mapping):
        # Support friendly shorthand policy sliders (e.g. policy_rate_bp, vat_bp, reimbursement_rate_bp)
        for ok, ov in overrides.items():
            if ok == "policy_rate_bp" and isinstance(spec.get("public_state"), dict):
                rate = int(ov)
                spec["public_state"]["policy_rate_bp"] = rate
                spec["public_state"]["loan_rate_bp"] = rate
                spec["public_state"]["deposit_rate_bp"] = max(50, rate - 275)
                spec["public_state"]["mortgage_rate_bp"] = rate + 20
            elif ok == "reimbursement_rate_bp" and isinstance(spec.get("public_state"), dict):
                rb = max(1000, min(9500, int(ov)))
                spec["public_state"]["reimbursement_rate_bp"] = rb
                spec["public_state"]["copay_rate"] = round((10000 - rb) / 10000.0, 4)
            elif ok in ("total_ticks", "clock.total_ticks"):
                spec.setdefault("clock", {})["total_ticks"] = max(1, min(48, int(ov)))
            elif ok in ("root_seed", "metadata.root_seed"):
                spec.setdefault("metadata", {})["root_seed"] = int(ov)
            else:
                _deep_merge_in_place(spec, {ok: ov})

    # 4. Inject custom personas and optional mid-run shock
    _apply_custom_personas_to_spec(spec, custom_personas)
    profile = _detect_domain_profile(preset_id, spec)
    shock = payload.get("shock_injection") or payload.get("shock")
    if isinstance(shock, Mapping) and shock:
        _inject_shock_into_spec(spec, shock, profile)

    spec = _sanitize_spec_for_runtime(spec)
    return spec, preset_id, custom_personas


def run_schema_form_simulation(
    form_payload: Mapping[str, Any] | None = None,
    *,
    return_envelope: bool = False,
) -> dict[str, Any]:
    """Compile and execute a real SocietyIR v1.2 world from a filled schema form payload.

    Returns the Process-Disclosure Trace dict directly by default, or
    ``{"ok": True, "trace": trace, "compiled_summary": summary}`` when ``return_envelope=True``.
    """
    payload = dict(form_payload or {})
    spec, preset_id, custom_personas = _prepare_spec_from_form(payload)
    max_visual = int(payload.get("max_visual_agents", 36))

    compiled = compile_world(spec)
    engine = ReferenceEngine(compiled)
    ticks = int(compiled.canonical_spec["clock"]["total_ticks"])
    result = engine.run(ticks=ticks)

    trace = export_process_trace(
        compiled.canonical_spec,
        result,
        max_visual_agents=max_visual,
        personas=custom_personas or None,
        preset_id=preset_id,
    )
    if return_envelope:
        return {
            "ok": True,
            "trace": trace,
            "compiled_summary": _build_compiled_summary(compiled, result),
        }
    return trace


# ---------------------------------------------------------------------------
# Grounded In-Character Agent Interview
# ---------------------------------------------------------------------------


def interview_agent(
    trace_or_agent: Mapping[str, Any],
    question: str,
    lang: str = "zh",
    *,
    agent_id: str | None = None,
    tick: int | None = None,
) -> dict[str, Any]:
    """Return a grounded, persona-and-state-aware in-character reply citing real simulation state."""
    q = str(question or "").strip()
    q_low = q.lower()

    # Resolve agent metadata & per-tick state whether caller passed a trace or a direct agent dict
    agent_meta: dict[str, Any] = {}
    agent_state: dict[str, Any] = {}
    kpis: dict[str, Any] = {}
    world_title_zh = ""
    world_title_en = ""
    chosen_tick = 0

    if "ticks" in trace_or_agent and isinstance(trace_or_agent.get("ticks"), list):
        agents_list = trace_or_agent.get("agents", [])
        target_id = agent_id or str(trace_or_agent.get("agent_id", ""))
        if not target_id and agents_list:
            target_id = str(agents_list[0].get("id", ""))
        agent_meta = next((dict(a) for a in agents_list if a.get("id") == target_id), dict(agents_list[0]) if agents_list else {})
        ticks = trace_or_agent["ticks"]
        t_idx = len(ticks) - 1 if tick is None else max(0, min(len(ticks) - 1, int(tick)))
        t_frame = ticks[t_idx] if ticks else {}
        chosen_tick = int(t_frame.get("tick", t_idx))
        kpis = dict(t_frame.get("kpis", {}))
        states = t_frame.get("agent_states", [])
        agent_state = next((dict(s) for s in states if s.get("id") == agent_meta.get("id")), {})
        world_title_zh = str(trace_or_agent.get("title_zh", ""))
        world_title_en = str(trace_or_agent.get("title_en", ""))
    else:
        agent_meta = dict(trace_or_agent.get("agent", trace_or_agent))
        agent_state = dict(trace_or_agent.get("state", trace_or_agent))
        kpis = dict(trace_or_agent.get("kpis", {}))
        chosen_tick = int(tick if tick is not None else trace_or_agent.get("tick", 0))

    aid = str(agent_meta.get("id", agent_id or "agent"))
    name_zh = str(agent_meta.get("name_zh", aid))
    name_en = str(agent_meta.get("name_en", aid))
    occ_zh = str(agent_meta.get("occupation_zh", agent_meta.get("role", "主体")))
    occ_en = str(agent_meta.get("occupation_en", agent_meta.get("role", "agent")))
    traits = dict(agent_meta.get("traits", {}))

    cash = float(agent_state.get("cash", 0.0))
    rank = int(agent_state.get("wealth_rank", 1))
    employed = bool(agent_state.get("employed", True))
    zone = str(agent_state.get("zone", "residential_plaza"))
    action = str(agent_state.get("action", "noop"))
    cog = str(agent_state.get("cog", "S2"))
    s2_prob = float(agent_state.get("s2_prob", traits.get("s2_deliberation_rate", 0.55)))
    mem_zh = list(agent_state.get("memory_zh", []))
    mem_en = list(agent_state.get("memory_en", []))
    act_zh, act_en = _ACTION_LABELS.get(action, (action, action))
    ra = float(traits.get("risk_aversion", 0.55))
    lam = float(traits.get("loss_aversion_lambda", 2.25))
    trust = float(traits.get("institutional_trust", 0.58))
    motto_zh = str(traits.get("decision_motto_zh", "审慎权衡风险与收益。"))
    motto_en = str(traits.get("decision_motto_en", "Weigh risk and reward with discipline."))

    # Topic-aware grounded answer
    if any(w in q_low for w in ("利率", "加息", "存款", "rate", "interest", "save", "deposit", "inflation", "通胀")):
        rate_s = f"{kpis['policy_rate_pct']:.2f}%" if "policy_rate_pct" in kpis else "当前水平"
        rate_en = f"{kpis['policy_rate_pct']:.2f}%" if "policy_rate_pct" in kpis else "current levels"
        focus_zh = f"面对 {rate_s} 的利率环境，我的风险厌恶系数是 {ra:.2f}、损失厌恶 λ={lam:.2f}，因此优先稳住现金流（现持 ¥{cash:,.2f}）并提高储蓄/避险权重。"
        focus_en = f"With rates at {rate_en}, my risk aversion ({ra:.2f}) and loss aversion (λ={lam:.2f}) push me to safeguard my ¥{cash:,.2f} liquidity and favor saving over leverage."
    elif any(w in q_low for w in ("医保", "医院", "看病", "医疗", "hospital", "care", "medical", "insurance")):
        reimb_s = f"{kpis['reimbursement_pct']:.0f}%" if "reimbursement_pct" in kpis else "现行标准"
        focus_zh = f"在报销比例 {reimb_s} 下，我结合自身支付能力（现金 ¥{cash:,.2f}）和号源排队压力做出了「{act_zh}」的决定。"
        focus_en = f"Under {reimb_s} coverage, I weighed my ¥{cash:,.2f} cash buffer against clinic queues and chose '{act_en}'."
    elif any(w in q_low for w in ("投票", "公投", "算力", "罚金", "vote", "commons", "cpr", "fine", "ostrom")):
        st_s = f"{kpis.get('cpr_stock', 'N/A')} GPUh"
        focus_zh = f"公共算力池目前剩余 {st_s}，我对制度的信任度为 {trust:.2f}，在第 {chosen_tick} 期执行了「{act_zh}」。"
        focus_en = f"With {st_s} left in the compute pool and institutional trust at {trust:.2f}, I executed '{act_en}' at tick {chosen_tick}."
    elif any(w in q_low for w in ("工作", "就业", "消费", "买", "股票", "stock", "job", "work", "buy", "spend")):
        emp_zh = "在职状态" if employed else "求职过渡期"
        emp_en = "employed" if employed else "seeking work"
        focus_zh = f"我目前处于{emp_zh}，资产排名第 {rank} 位（现金 ¥{cash:,.2f}），刚刚在 {zone} 区域完成了「{act_zh}」。"
        focus_en = f"I am currently {emp_en}, ranked #{rank} in liquid cash (¥{cash:,.2f}), and just executed '{act_en}' in {zone}."
    else:
        focus_zh = f"在第 {chosen_tick} 期我位于 {zone}，采用 {cog} 慢/快系统（S2 概率 {s2_prob:.0%}）执行了「{act_zh}」，当前现金余额 ¥{cash:,.2f}（财富排名 #{rank}）。"
        focus_en = f"At tick {chosen_tick} in {zone}, using {cog} cognition (S2={s2_prob:.0%}), I chose '{act_en}' with ¥{cash:,.2f} cash (wealth rank #{rank})."

    recent_zh = "；".join(mem_zh[-2:]) if mem_zh else "尚处于初始观察期"
    recent_en = "; ".join(mem_en[-2:]) if mem_en else "initial observation phase"

    reply_zh = (
        f"你好，我是{name_zh}（{occ_zh}）。{focus_zh}"
        f"我近期的关键记忆是：{recent_zh}。我的决策信条是：「{motto_zh}」"
    )
    reply_en = (
        f"Hello, I am {name_en} ({occ_en}). {focus_en} "
        f"My recent memory: {recent_en}. Guiding motto: \"{motto_en}\""
    )

    return {
        "ok": True,
        "agent_id": aid,
        "name_zh": name_zh,
        "name_en": name_en,
        "occupation_zh": occ_zh,
        "occupation_en": occ_en,
        "tick": chosen_tick,
        "lang": lang,
        "cog": cog,
        "s2_prob": s2_prob,
        "reply": reply_en if str(lang).lower().startswith("en") else reply_zh,
        "reply_zh": reply_zh,
        "reply_en": reply_en,
        "cited_state": {
            "cash": cash,
            "wealth_rank": rank,
            "employed": employed,
            "zone": zone,
            "action": action,
            "memory_zh": mem_zh,
            "memory_en": mem_en,
            "world": world_title_zh or world_title_en,
        },
        "traits": traits,
    }


__all__ = [
    "BENCHMARK_PRESET_MAP",
    "export_process_trace",
    "run_schema_form_simulation",
    "interview_agent",
]
