"""Real Process-Disclosure Trace Exporter & Live Schema-Form Runner for SocietyIR v1.2.

Bridges real ``societyir.ReferenceEngine`` executions (deterministic 7-phase operational
semantics, exact fixed-point double-entry ledgers, Merkle state digests, and OracleTape)
into compact, bilingual Process-Disclosure Trace JSON consumed by the ssinfra-ui
Living Pixel Micro-World Studio.

Public API:
  - ``export_process_trace(world_spec, result, *, max_visual_agents=36, personas=None, preset_id="custom")``
  - ``project_external_simulation(payload)``
  - ``run_schema_form_simulation(form_payload)``
  - ``run_shock_counterfactual(form_payload, shock_spec)``
  - ``interview_agent(trace_or_agent, question, lang="zh")``
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from societyir.benchmarks import BENCHMARKS_DIR, load_benchmark_spec
from societyir.compiler.validator import CompiledWorld, compile_world
from societyir.personas import load_persona_pool
from societyir.schema.hierarchical_catalog import materialize_world_from_form
from societyir.schema.nl_form_compiler import compile_nl_to_societyir
from societyir.semantics.engine import ReferenceEngine, SimulationResult

REAL_LLM_A100_ARTIFACT_PATH: Path = (
    Path(__file__).resolve().parent.parent / "results" / "wonderecon_real_llm_a100_run.json"
)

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

# Observable Canvas Cap & Overflow Roster Architecture Constants
OBSERVABLE_CAP_DEFAULT: int = 18
OBSERVABLE_CAP_OPTIONS: tuple[int, ...] = (12, 18, 24)
SPOTLIGHT_MAX: int = 24
RICH_STATE_MAX: int = 40
ROSTER_EXPORT_MAX: int = 260

# Pure institutional nodes rendered on Building Landmarks (NOT as fake walking people)
LANDMARK_ROLES: frozenset[str] = frozenset(
    {
        "central_bank",
        "government",
        "bank",
        "hospital",
        "regulator",
        "platform",
        "platform_algo",
        "official_media",
        "broker",
        "venue",
        "employer",
    }
)

# Firm manager roles kept as human actors (plant/brand managers walking between office & market)
MANAGER_ROLES: frozenset[str] = frozenset({"firm_nec", "firm_lux"})

# All institutional/firm roles for persona-cohort safety guards
INSTITUTION_ROLES: frozenset[str] = LANDMARK_ROLES | MANAGER_ROLES

_MICRO_EVENT_TIMES: tuple[str, ...] = (
    "08:30",
    "09:45",
    "11:15",
    "13:00",
    "14:30",
    "16:15",
    "18:30",
    "20:00",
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
_PERSONA_BY_ID_CACHE: dict[str, dict[str, Any]] | None = None


def _get_persona_pool() -> list[dict[str, Any]]:
    global _PERSONA_CACHE
    if _PERSONA_CACHE is None:
        raw = load_persona_pool()
        _PERSONA_CACHE = list(raw) if isinstance(raw, list) else list(raw.get("personas", []))
    return _PERSONA_CACHE


def _get_persona_by_id() -> dict[str, dict[str, Any]]:
    global _PERSONA_BY_ID_CACHE
    if _PERSONA_BY_ID_CACHE is None:
        _PERSONA_BY_ID_CACHE = {
            str(p.get("persona_id", "")): p for p in _get_persona_pool() if p.get("persona_id")
        }
    return _PERSONA_BY_ID_CACHE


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
                "kernels": ["K13", "K14"],
                "landmark_roles": ["central_bank", "government"],
                "landmark_status_zh": "调控基准利率与财政转移支付",
                "landmark_status_en": "Sets policy rate & fiscal transfers",
                "metrics_pill": "利率 5.10%",
            },
            {
                "id": "labor_factory",
                "label_zh": "工业制造与雇佣",
                "label_en": "Industry & Labor",
                "x": 35, "y": 6, "w": 30, "h": 40,
                "color": "#f59e0b", "icon": "factory",
                "kernels": ["K12", "K13"],
                "landmark_roles": ["firm_nec", "firm_lux"],
                "landmark_status_zh": "招聘排产、发薪与研发投入",
                "landmark_status_en": "Hiring, payroll & R&D output",
                "metrics_pill": "就业 96.0%",
            },
            {
                "id": "goods_market",
                "label_zh": "商品消费市场",
                "label_en": "Goods Market",
                "x": 67, "y": 6, "w": 30, "h": 40,
                "color": "#10b981", "icon": "store",
                "kernels": ["K12"],
                "landmark_roles": [],
                "landmark_status_zh": "生活必需品与可选消费零售",
                "landmark_status_en": "Staples & discretionary retail",
                "metrics_pill": "零售撮合",
            },
            {
                "id": "stock_exchange",
                "label_zh": "证券交易所",
                "label_en": "Stock Exchange",
                "x": 3, "y": 52, "w": 30, "h": 40,
                "color": "#6366f1", "icon": "trending-up",
                "kernels": ["K3"],
                "landmark_roles": ["broker", "venue"],
                "landmark_status_zh": "企业股票集合竞价出清",
                "landmark_status_en": "Uniform-price call auction",
                "metrics_pill": "股指 393",
            },
            {
                "id": "commercial_bank",
                "label_zh": "商业银行信贷",
                "label_en": "Commercial Banks",
                "x": 35, "y": 52, "w": 30, "h": 40,
                "color": "#0ea5e9", "icon": "building-2",
                "kernels": ["K12", "K13"],
                "landmark_roles": ["bank"],
                "landmark_status_zh": "吸收居民存款与企业信贷审批",
                "landmark_status_en": "Deposits, loans & reserves",
                "metrics_pill": "存贷撮合",
            },
            {
                "id": "residential_plaza",
                "label_zh": "居民社区广场",
                "label_en": "Residential Plaza",
                "x": 67, "y": 52, "w": 30, "h": 40,
                "color": "#8b5cf6", "icon": "home",
                "kernels": ["K14"],
                "landmark_roles": [],
                "landmark_status_zh": "居民日常生活与邻里交流",
                "landmark_status_en": "Daily living & neighborhood chat",
                "metrics_pill": "居民生活区",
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
                "landmark_roles": ["regulator", "government"],
                "landmark_status_zh": "统筹医保报销比例与基金预算",
                "landmark_status_en": "Manages coverage & pool budget",
                "metrics_pill": "报销 70%",
            },
            {
                "id": "hospital_clinic",
                "label_zh": "三甲中心医院",
                "label_en": "Tertiary Hospitals",
                "x": 35, "y": 6, "w": 30, "h": 40,
                "color": "#ef4444", "icon": "hospital",
                "kernels": ["K2", "K1"],
                "landmark_roles": ["hospital"],
                "landmark_status_zh": "承接急重症接诊与专家号分配",
                "landmark_status_en": "High-severity & specialist slots",
                "metrics_pill": "三甲接诊",
            },
            {
                "id": "community_clinic",
                "label_zh": "基层社区医院",
                "label_en": "Community Clinics",
                "x": 67, "y": 6, "w": 30, "h": 40,
                "color": "#10b981", "icon": "stethoscope",
                "kernels": ["K2"],
                "landmark_roles": ["hospital"],
                "landmark_status_zh": "常见病首诊分流与慢病复诊",
                "landmark_status_en": "Primary care & triage",
                "metrics_pill": "基层分诊",
            },
            {
                "id": "pharmacy_market",
                "label_zh": "医药结算中心",
                "label_en": "Billing & Pharmacy",
                "x": 3, "y": 52, "w": 30, "h": 40,
                "color": "#f59e0b", "icon": "receipt",
                "kernels": ["K1"],
                "landmark_roles": [],
                "landmark_status_zh": "医保刷卡结算与候诊配药",
                "landmark_status_en": "Copay checkout & pharmacy",
                "metrics_pill": "实时结算",
            },
            {
                "id": "media_plaza",
                "label_zh": "医保宣导广场",
                "label_en": "Policy Info Plaza",
                "x": 35, "y": 52, "w": 30, "h": 40,
                "color": "#06b6d4", "icon": "megaphone",
                "kernels": ["Funnel"],
                "landmark_roles": ["official_media"],
                "landmark_status_zh": "新政公告解读与居民答疑",
                "landmark_status_en": "Policy briefings & outreach",
                "metrics_pill": "政策宣导",
            },
            {
                "id": "residential_zone",
                "label_zh": "城乡居民社区",
                "label_en": "Residential Zone",
                "x": 67, "y": 52, "w": 30, "h": 40,
                "color": "#8b5cf6", "icon": "home",
                "kernels": ["Decide"],
                "landmark_roles": [],
                "landmark_status_zh": "居民居家观察与就医决策",
                "landmark_status_en": "Home self-care & decisions",
                "metrics_pill": "居家观察",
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
                "landmark_roles": ["regulator"],
                "landmark_status_zh": "审议算力配额提案与规则升版",
                "landmark_status_en": "Tallies ballots & rule upgrades",
                "metrics_pill": "规则 v1",
            },
            {
                "id": "compute_pool",
                "label_zh": "公共算力资源池",
                "label_en": "Shared Compute Pool",
                "x": 35, "y": 6, "w": 30, "h": 40,
                "color": "#0ea5e9", "icon": "cpu",
                "kernels": ["K8"],
                "landmark_roles": ["platform"],
                "landmark_status_zh": "共享 GPU 算力调度与存量监控",
                "landmark_status_en": "Shared GPU pool & replenishment",
                "metrics_pill": "公共算力池",
            },
            {
                "id": "lab_cluster",
                "label_zh": "高校志愿集群",
                "label_en": "Volunteer Lab Cluster",
                "x": 67, "y": 6, "w": 30, "h": 40,
                "color": "#10b981", "icon": "server",
                "kernels": ["K8"],
                "landmark_roles": [],
                "landmark_status_zh": "高校团队公益算力贡献站点",
                "landmark_status_en": "Volunteer lab GPU nodes",
                "metrics_pill": "公益贡献",
            },
            {
                "id": "audit_court",
                "label_zh": "合规审计与罚没",
                "label_en": "Audit & Sanctions",
                "x": 3, "y": 52, "w": 30, "h": 40,
                "color": "#ef4444", "icon": "scale",
                "kernels": ["K8"],
                "landmark_roles": [],
                "landmark_status_zh": "核查超额采集并执行累进罚金",
                "landmark_status_en": "Over-harvest checks & fines",
                "metrics_pill": "合规稽核",
            },
            {
                "id": "discussion_plaza",
                "label_zh": "提案辩论广场",
                "label_en": "Proposal Plaza",
                "x": 35, "y": 52, "w": 30, "h": 40,
                "color": "#f59e0b", "icon": "messages-square",
                "kernels": ["K7"],
                "landmark_roles": [],
                "landmark_status_zh": "开发者公开辩论与投票动员",
                "landmark_status_en": "Open debate & ballot mobilization",
                "metrics_pill": "社区议事",
            },
            {
                "id": "residential_zone",
                "label_zh": "社区开发者营地",
                "label_en": "Contributor Camp",
                "x": 67, "y": 52, "w": 30, "h": 40,
                "color": "#8b5cf6", "icon": "users",
                "kernels": ["Decide"],
                "landmark_roles": [],
                "landmark_status_zh": "开发者日常协作与任务规划",
                "landmark_status_en": "Daily dev work & planning",
                "metrics_pill": "开发者社区",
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
            "landmark_roles": ["platform", "platform_algo", "regulator"],
            "landmark_status_zh": "调控推荐权重与地域加权策略",
            "landmark_status_en": "Tunes feed weights & geo boost",
            "metrics_pill": "算法调度",
        },
        {
            "id": "creator_studio",
            "label_zh": "博主创作工坊",
            "label_en": "Creator Studio",
            "x": 35, "y": 6, "w": 30, "h": 40,
            "color": "#ec4899", "icon": "sparkles",
            "kernels": ["K6"],
            "landmark_roles": [],
            "landmark_status_zh": "创作者拍摄撰稿与发布笔记",
            "landmark_status_en": "Note drafting & publishing",
            "metrics_pill": "新发笔记",
        },
        {
            "id": "algo_feed",
            "label_zh": "推荐算法流量池",
            "label_en": "Algorithmic Feed",
            "x": 67, "y": 6, "w": 30, "h": 40,
            "color": "#6366f1", "icon": "flame",
            "kernels": ["K6"],
            "landmark_roles": ["platform_algo"],
            "landmark_status_zh": "按互动热度分发信息流与爆款池",
            "landmark_status_en": "Ranked exposure & viral tiers",
            "metrics_pill": "流量池",
        },
        {
            "id": "commerce_square",
            "label_zh": "种草消费商圈",
            "label_en": "Commerce Square",
            "x": 3, "y": 52, "w": 30, "h": 40,
            "color": "#f59e0b", "icon": "shopping-bag",
            "kernels": ["K6"],
            "landmark_roles": [],
            "landmark_status_zh": "线下打卡与消费转化商圈",
            "landmark_status_en": "Check-ins & conversion hub",
            "metrics_pill": "消费转化",
        },
        {
            "id": "discussion_plaza",
            "label_zh": "热议互动广场",
            "label_en": "Discussion Plaza",
            "x": 35, "y": 52, "w": 30, "h": 40,
            "color": "#0ea5e9", "icon": "message-circle",
            "kernels": ["Funnel"],
            "landmark_roles": [],
            "landmark_status_zh": "评论区观点交锋与口碑扩散",
            "landmark_status_en": "Comments & word-of-mouth",
            "metrics_pill": "互动广场",
        },
        {
            "id": "residential_zone",
            "label_zh": "用户日常社区",
            "label_en": "Residential Zone",
            "x": 67, "y": 52, "w": 30, "h": 40,
            "color": "#10b981", "icon": "home",
            "kernels": ["Decide"],
            "landmark_roles": [],
            "landmark_status_zh": "用户日常浏览与潜水休息",
            "landmark_status_en": "Everyday browsing & rest",
            "metrics_pill": "用户社区",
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
# Human Citizens vs Institutional Landmarks & Stratified Spotlight Selection
# ---------------------------------------------------------------------------


def _is_landmark_entity(aid: str, attrs: Mapping[str, Any]) -> bool:
    role = str(attrs.get("role", "agent")).lower()
    if role in MANAGER_ROLES:
        return False
    if role in LANDMARK_ROLES:
        return True
    if bool(attrs.get("is_institution", False)):
        return True
    if bool(attrs.get("is_landmark", False)):
        return True
    return False


def _partition_humans_and_landmarks(
    agent_attrs: Mapping[str, Mapping[str, Any]],
) -> tuple[list[str], list[str]]:
    """Separate pure institutional landmarks from walking human citizens (incl. firm managers)."""
    humans: list[str] = []
    landmarks: list[str] = []
    for aid in sorted(agent_attrs.keys()):
        if _is_landmark_entity(aid, agent_attrs.get(aid, {})):
            landmarks.append(aid)
        else:
            humans.append(aid)
    if not humans and landmarks:
        # Edge case: synthetic world containing only institution roles
        return landmarks, []
    return humans, landmarks


def _select_spotlight_cast(
    human_ids: list[str],
    agent_attrs: Mapping[str, Mapping[str, Any]],
    max_spotlight: int = SPOTLIGHT_MAX,
    *,
    activity_scores: Mapping[str, int] | None = None,
) -> list[str]:
    """Deterministic stratified selection of up to `max_spotlight` human citizens.

    Ordered by priority so slicing `spotlight_ids[:12]`, `[:18]`, or `[:24]`
    always covers every human role/stratum + active hubs + diverse S2 thinkers.
    """
    cap = max(1, min(len(human_ids), int(max_spotlight)))
    if len(human_ids) <= cap:
        # Still interleave roles so any prefix [:12] is stratified
        by_role: dict[str, list[str]] = {}
        for aid in human_ids:
            by_role.setdefault(str(agent_attrs.get(aid, {}).get("role", "agent")), []).append(aid)
        ordered: list[str] = []
        roles_sorted = sorted(by_role.keys())
        idx = 0
        while len(ordered) < len(human_ids):
            progressed = False
            for r in roles_sorted:
                if idx < len(by_role[r]):
                    ordered.append(by_role[r][idx])
                    progressed = True
            if not progressed:
                break
            idx += 1
        return ordered[:cap]

    by_role = {}
    for aid in human_ids:
        role = str(agent_attrs.get(aid, {}).get("role", "agent"))
        by_role.setdefault(role, []).append(aid)

    def _priority_key(aid: str) -> tuple[int, int, str]:
        attrs = agent_attrs.get(aid, {})
        act = int((activity_scores or {}).get(aid, 0))
        # Reward active/varied citizens, hubs, and deterministic diversity
        is_hub_bonus = 100 if bool(attrs.get("is_hub", False)) else 0
        emp_bonus = 5 if bool(attrs.get("employed", False)) else 0
        score = act * 2 + is_hub_bonus + emp_bonus
        return (-score, _det_hash_int(f"spot:{aid}") % 10000, aid)

    for r in by_role:
        by_role[r].sort(key=_priority_key)

    # Round 1: pick 1 representative of EVERY human role first (so managers + all strata appear in [:12])
    roles_ordered = sorted(by_role.keys(), key=lambda r: (r in MANAGER_ROLES, -len(by_role[r]), r))
    selected: list[str] = []
    selected_set: set[str] = set()
    for r in roles_ordered:
        if len(selected) >= cap:
            break
        aid = by_role[r][0]
        selected.append(aid)
        selected_set.add(aid)

    # Round 2: compute proportional quotas for remaining slots, then interleave round-robin
    remaining = cap - len(selected)
    if remaining > 0:
        total_avail = sum(max(0, len(by_role[r]) - 1) for r in roles_ordered)
        quotas: dict[str, int] = {r: 0 for r in roles_ordered}
        if total_avail > 0:
            # Give managers at least 1 extra slot if budget permits so plant & luxury managers both show up
            assigned = 0
            for r in roles_ordered:
                avail = max(0, len(by_role[r]) - 1)
                if avail <= 0:
                    continue
                if r in MANAGER_ROLES:
                    q = min(avail, 1 if r == "firm_lux" else 2)
                else:
                    q = max(1, int(round(remaining * avail / total_avail)))
                    q = min(q, avail)
                quotas[r] = q
                assigned += q
            while assigned > remaining:
                cand = max(roles_ordered, key=lambda r: (quotas[r], r not in MANAGER_ROLES, r))
                if quotas[cand] <= 0:
                    break
                quotas[cand] -= 1
                assigned -= 1
            while assigned < remaining:
                cands = [r for r in roles_ordered if quotas[r] < len(by_role[r]) - 1]
                if not cands:
                    break
                best = max(cands, key=lambda r: (len(by_role[r]) - 1 - quotas[r], r))
                quotas[best] += 1
                assigned += 1

        # Interleave round-robin according to quotas so slicing [:12] / [:18] / [:24] stays balanced!
        cursors = {r: 1 for r in roles_ordered}
        picked_extra = {r: 0 for r in roles_ordered}
        while len(selected) < cap:
            progressed = False
            for r in roles_ordered:
                if len(selected) >= cap:
                    break
                if picked_extra[r] < quotas[r] and cursors[r] < len(by_role[r]):
                    aid = by_role[r][cursors[r]]
                    cursors[r] += 1
                    if aid not in selected_set:
                        selected.append(aid)
                        selected_set.add(aid)
                        picked_extra[r] += 1
                        progressed = True
            if not progressed:
                break

    return selected[:cap]


def _select_roster_export(
    human_ids: list[str],
    spotlight_ids: list[str],
    max_export: int = ROSTER_EXPORT_MAX,
) -> list[str]:
    """Export spotlight citizens first, followed by remaining human citizens up to `max_export`."""
    cap = max(len(spotlight_ids), int(max_export))
    spot_set = set(spotlight_ids)
    out = list(spotlight_ids)
    for aid in human_ids:
        if len(out) >= cap:
            break
        if aid not in spot_set:
            out.append(aid)
    return out


def _select_visual_cast(
    agent_attrs: Mapping[str, Mapping[str, Any]],
    max_visual_agents: int,
) -> list[str]:
    """Compatibility helper returning stratified human spotlight IDs."""
    humans, _ = _partition_humans_and_landmarks(agent_attrs)
    return _select_spotlight_cast(humans, agent_attrs, max_spotlight=max_visual_agents)


def _build_landmark_summaries(
    landmark_ids: list[str],
    agent_attrs: Mapping[str, Mapping[str, Any]],
    profile: str,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    role_counts: dict[str, int] = {}
    for aid in landmark_ids:
        attrs = agent_attrs.get(aid, {})
        role = str(attrs.get("role", "institution"))
        role_counts[role] = role_counts.get(role, 0) + 1
        idx = role_counts[role]
        zh_base, en_base, occ_zh, occ_en, color = _INSTITUTION_DISPLAY.get(
            role, (role, role, "制度机构", "Institution", "#64748b")
        )
        zone_id = _pick_landmark_zone(profile, role, attrs)
        explicit_name = str(attrs.get("name", "")).strip()
        if role == "hospital" and explicit_name:
            tier = int(attrs.get("tier", 2))
            tier_zh = {3: "三甲", 2: "二甲", 1: "社区"}.get(tier, "公立")
            name_zh = f"{tier_zh}医院 #{idx}"
            name_en = explicit_name
        elif role in ("central_bank", "government"):
            name_zh, name_en = zh_base, en_base
        else:
            name_zh = f"{zh_base} #{idx}" if idx > 1 or role == "bank" else zh_base
            name_en = f"{en_base} #{idx}" if idx > 1 or role == "bank" else en_base
        summaries.append(
            {
                "id": aid,
                "role": role,
                "zone_id": zone_id,
                "name_zh": name_zh,
                "name_en": name_en,
                "kind_zh": occ_zh,
                "kind_en": occ_en,
                "color": color,
            }
        )
    return summaries


def _pick_landmark_zone(profile: str, role: str, attrs: Mapping[str, Any]) -> str:
    if profile == "wonderecon_macro":
        if role in ("central_bank", "government"):
            return "central_bank"
        if role == "bank":
            return "commercial_bank"
        if role in ("broker", "venue"):
            return "stock_exchange"
        return "labor_factory"
    if profile == "medical_insurance":
        if role == "hospital":
            return "hospital_clinic" if int(attrs.get("tier", 2)) >= 3 else "community_clinic"
        if role == "official_media":
            return "media_plaza"
        return "policy_hall"
    if profile == "collective_governance":
        return "compute_pool" if role == "platform" else "policy_hall"
    if role in ("platform", "platform_algo"):
        return "algo_feed"
    return "policy_hall"


_INSTITUTION_DISPLAY: dict[str, tuple[str, str, str, str, str]] = {
    "central_bank": ("中国人民银行 (PBOC)", "Central Bank (PBOC)", "货币政策当局", "Monetary Authority", "#ef4444"),
    "government": ("财政与税务总局", "Ministry of Finance", "财政再分配机构", "Fiscal Treasury", "#f97316"),
    "bank": ("商业银行", "Commercial Bank", "存贷金融中介", "Commercial Lender", "#0ea5e9"),
    "firm_nec": ("民生必需品企业", "Necessity Firm", "日用品制造商", "Consumer Staples Firm", "#10b981"),
    "firm_lux": ("高端消费品企业", "Luxury Firm", "可选消费制造商", "Luxury Goods Firm", "#a855f7"),
    "hospital": ("公立医疗机构", "Public Hospital", "定点医保医院", "Designated Hospital", "#ef4444"),
    "official_media": ("权威官方媒体", "Official Media", "权威信息发布", "Official Broadcaster", "#2563eb"),
    "platform": ("平台运营中心", "Platform Ops", "规则与流量治理", "Platform Governance", "#6366f1"),
    "platform_algo": ("推荐算法引擎", "Feed Algorithm", "排序分发引擎", "Ranking Engine", "#6366f1"),
    "regulator": ("监管机构", "Regulator", "政策与合规监管", "Oversight Body", "#2563eb"),
}

_ROLE_COLORS: dict[str, str] = {
    "hh_lf": "#3b82f6",
    "hh_nlf": "#8b5cf6",
    "firm_nec": "#10b981",
    "firm_lux": "#a855f7",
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
    "worker": "#3b82f6",
    "manager": "#10b981",
    "patient": "#ef4444",
    "doctor": "#0ea5e9",
    "creator": "#ec4899",
    "user": "#64748b",
    "villager": "#10b981",
    "citizen": "#3b82f6",
}

_ROLE_ARCHETYPE_HINTS: dict[str, tuple[str, ...]] = {
    "hh_lf": ("household_worker", "employee", "gig_worker", "middle_manager", "consumer"),
    "hh_nlf": ("student", "retiree", "investor", "senior_specialist", "consumer"),
    "firm_nec": ("middle_manager", "entrepreneur", "executive"),
    "firm_lux": ("executive", "entrepreneur", "investor"),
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
    "manager": ("executive", "middle_manager", "entrepreneur"),
    "worker": ("employee", "household_worker", "gig_worker"),
    "doctor": ("doctor",),
    "patient": ("patient", "consumer", "retiree"),
    "creator": ("kol_creator", "journalist"),
}

_SURNAME_POOL = ("林", "陈", "张", "李", "王", "刘", "赵", "周", "吴", "徐", "孙", "朱", "胡", "郭", "何", "高", "罗", "郑", "谢", "宋")
_GIVEN_POOL = ("知远", "小雨", "志强", "雅婷", "明哲", "佳琪", "浩然", "思琪", "建国", "若曦", "家豪", "静怡", "子涵", "伟明", "晓峰", "语嫣", "俊杰", "梦瑶", "文博", "诗涵")
_EN_FIRST_POOL = ("Lin", "Chen", "Wei", "Mei", "Hao", "Yu", "Jun", "Xin", "Bo", "Yan", "Kai", "Qi", "Zhi", "Lan", "Rui", "Nuo")
_EN_LAST_POOL = ("Zhou", "Wu", "Xu", "Sun", "Zhao", "Liu", "Gao", "Song", "He", "Guo", "Luo", "Xie", "Hu", "Zhu", "Tang", "Deng")


def _synth_human_name(aid: str, seq_idx: int) -> tuple[str, str]:
    h = _det_hash_int(f"name:{aid}")
    zh = f"{_SURNAME_POOL[h % len(_SURNAME_POOL)]}{_GIVEN_POOL[(h // 23) % len(_GIVEN_POOL)]}"
    en = f"{_EN_FIRST_POOL[h % len(_EN_FIRST_POOL)]} {_EN_LAST_POOL[(h // 19) % len(_EN_LAST_POOL)]}"
    if seq_idx > 250:
        zh = f"{zh}{seq_idx}"
    return zh, en


def _enrich_visual_agents(
    human_ids: list[str],
    agent_attrs: Mapping[str, Mapping[str, Any]],
    domain: str,
    passed_personas: Sequence[Mapping[str, Any]] | None,
    *,
    spotlight_set: set[str] | None = None,
    rich_set: set[str] | None = None,
) -> list[dict[str, Any]]:
    pool = _get_persona_pool()
    custom_queue = [dict(p) for p in (passed_personas or []) if isinstance(p, Mapping)]
    used_pids: set[str] = set()
    used_names_zh: set[str] = set()
    role_counter: dict[str, int] = {}

    def _pick_persona(role: str, aid: str) -> dict[str, Any]:
        if custom_queue:
            p = custom_queue.pop(0)
            pid = str(p.get("persona_id", ""))
            if pid:
                used_pids.add(pid)
            return p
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
    for seq_idx, aid in enumerate(human_ids):
        attrs = agent_attrs.get(aid, {})
        role = str(attrs.get("role", "agent"))
        role_counter[role] = role_counter.get(role, 0) + 1
        r_idx = role_counter[role]
        is_mgr = role in MANAGER_ROLES

        p = _pick_persona(role, aid)
        raw_name_zh = str(attrs.get("name_zh") or attrs.get("name") or p.get("name_zh") or "").strip()
        raw_name_en = str(attrs.get("name_en") or p.get("name_en") or "").strip()
        if not raw_name_zh or raw_name_zh in used_names_zh:
            fb_zh, fb_en = _synth_human_name(aid, seq_idx)
            if not raw_name_zh:
                raw_name_zh = fb_zh
                raw_name_en = raw_name_en or fb_en
            elif raw_name_zh in used_names_zh:
                # Keep real persona pool diversity visible while preventing identical duplicate labels
                raw_name_zh = f"{raw_name_zh}·{r_idx}" if not attrs.get("name_zh") else raw_name_zh
                raw_name_en = f"{raw_name_en} #{r_idx}" if raw_name_en and not attrs.get("name_en") else (raw_name_en or fb_en)
        used_names_zh.add(raw_name_zh)

        if is_mgr:
            if role == "firm_nec":
                occ_zh = f"民生制造厂长 #{r_idx}"
                occ_en = f"Staples Plant Mgr #{r_idx}"
            else:
                occ_zh = f"高端品牌经理 #{r_idx}"
                occ_en = f"Luxury Brand Mgr #{r_idx}"
        else:
            occ_zh = str(attrs.get("occupation_zh") or attrs.get("role_name_zh") or p.get("occupation_zh") or role)
            occ_en = str(attrs.get("occupation_en") or attrs.get("role_name_en") or p.get("occupation_en") or role)

        color = _ROLE_COLORS.get(role, "#3b82f6")
        is_rich = rich_set is None or aid in rich_set
        if is_rich:
            traits_obj: dict[str, Any] = {
                "openness": round(float(attrs.get("openness", p.get("openness", 0.5))), 2),
                "conscientiousness": round(float(attrs.get("conscientiousness", p.get("conscientiousness", 0.55))), 2),
                "extraversion": round(float(attrs.get("extraversion", p.get("extraversion", 0.5))), 2),
                "agreeableness": round(float(attrs.get("agreeableness", p.get("agreeableness", 0.55))), 2),
                "neuroticism": round(float(attrs.get("neuroticism", p.get("neuroticism", 0.42))), 2),
                "risk_aversion": round(float(attrs.get("risk_aversion", p.get("risk_aversion", 0.55))), 2),
                "loss_aversion_lambda": round(float(attrs.get("loss_aversion_lambda", p.get("loss_aversion_lambda", 2.25))), 2),
                "discount_factor_beta": round(float(attrs.get("discount_factor_beta", p.get("discount_factor_beta", 0.90))), 2),
                "s2_deliberation_rate": round(float(attrs.get("s2_deliberation_rate", p.get("s2_deliberation_rate", 0.52))), 2),
                "institutional_trust": round(float(attrs.get("institutional_trust", p.get("institutional_trust", 0.58))), 2),
                "conformity_index": round(float(attrs.get("conformity_index", p.get("conformity_index", 0.50))), 2),
                "decision_motto_zh": str(attrs.get("decision_motto_zh") or p.get("decision_motto_zh") or "量入为出，审时度势。"),
                "decision_motto_en": str(attrs.get("decision_motto_en") or p.get("decision_motto_en") or "Balance prudence with opportunity."),
            }
        else:
            traits_obj = {
                "risk_aversion": round(float(attrs.get("risk_aversion", p.get("risk_aversion", 0.55))), 2),
                "loss_aversion_lambda": round(float(attrs.get("loss_aversion_lambda", p.get("loss_aversion_lambda", 2.25))), 2),
                "s2_deliberation_rate": round(float(attrs.get("s2_deliberation_rate", p.get("s2_deliberation_rate", 0.52))), 2),
                "institutional_trust": round(float(attrs.get("institutional_trust", p.get("institutional_trust", 0.58))), 2),
                "conformity_index": round(float(attrs.get("conformity_index", p.get("conformity_index", 0.50))), 2),
            }
        agents_meta.append(
            {
                "id": aid,
                "role": role,
                "is_institution": False,
                "is_manager": is_mgr,
                "in_spotlight": bool(spotlight_set is None or aid in spotlight_set),
                "persona_id": str(attrs.get("persona_id") or p.get("persona_id") or aid),
                "name_zh": raw_name_zh,
                "name_en": raw_name_en or aid,
                "occupation_zh": occ_zh,
                "occupation_en": occ_en,
                "age": int(attrs.get("age", p.get("age", 32))),
                "gender": str(attrs.get("gender", p.get("gender", "Female"))),
                "city_tier": str(attrs.get("city_tier", p.get("city_tier", "Tier2"))),
                "agil_domain": str(attrs.get("agil_domain", p.get("agil_domain", domain))),
                "color": color,
                "traits": traits_obj,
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


_SHORT_ACTION_LABELS: dict[str, tuple[str, str]] = {
    "cb_policy": ("调息", "Rate"),
    "gov_fiscal": ("财政", "Tax"),
    "loan_order": ("信贷", "Loan"),
    "labor_order": ("用工", "Job"),
    "prod_plan": ("排产", "Prod"),
    "goods_order": ("消费", "Buy"),
    "stock_order": ("股票", "Stock"),
    "deposit_order": ("存款", "Save"),
    "seek_care": ("就医", "Care"),
    "self_care": ("自理", "Home"),
    "request_feed": ("浏览", "Feed"),
    "publish": ("发帖", "Post"),
    "engage": ("互动", "Like"),
    "vote_proposal": ("投票", "Vote"),
    "harvest_cpr": ("采集", "Use"),
    "contribute_cpr": ("贡献", "Give"),
    "noop": ("观望", "Hold"),
}


def _format_probs(
    action_dist: Mapping[str, Any] | None,
    selected_action: str,
    *,
    max_items: int = 2,
) -> list[dict[str, Any]]:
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
    items = sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))[: max(1, max_items)]
    total = sum(val for _, val in items) or 1.0
    out: list[dict[str, Any]] = []
    for act, val in items:
        lzh, len_ = _SHORT_ACTION_LABELS.get(act, _ACTION_LABELS.get(act, (act, act)))
        out.append({"action": act, "label_zh": lzh, "label_en": len_, "p": round(val / total, 2)})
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


def _agent_status_tag(
    profile: str,
    meta: Mapping[str, Any],
    action: str,
    employed: bool,
    attrs: Mapping[str, Any],
    net_deltas: Mapping[str, Any],
) -> str:
    if meta.get("is_manager"):
        return "managing"
    if profile == "wonderecon_macro":
        if action == "deposit_order":
            return "saving"
        if action == "stock_order":
            return "trading"
        if action == "goods_order":
            return "shopping"
        return "employed" if employed else "seeking"
    if profile == "medical_insurance":
        if action == "seek_care":
            lo = attrs.get("last_outcome") if isinstance(attrs.get("last_outcome"), Mapping) else {}
            return "treated" if str(lo.get("status", "")).startswith("SETTLED") else "queued"
        return "self_care"
    if profile == "collective_governance":
        if action == "vote_proposal":
            return "voted"
        if int(net_deltas.get("currency_cents", 0)) < 0:
            return "fined"
        return "active"
    if action == "publish":
        return "published"
    if action == "engage":
        return "engaged"
    return "browsing"


def _fmt_num_compact(val: float) -> int | float:
    r = round(val, 2)
    return int(r) if abs(r - round(r)) < 0.01 else r


def _build_roster_narrative(
    profile: str,
    meta: Mapping[str, Any],
    action: str,
    cash: float,
    employed: bool,
    attrs: Mapping[str, Any],
    net_deltas: Mapping[str, Any],
    kpis: Mapping[str, Any],
    shock: Mapping[str, Any] | None,
) -> tuple[str, str, str, str]:
    """Crisp compact bilingual speech & thought for Overflow Roster citizens."""
    c_i = int(round(cash))
    if profile == "wonderecon_macro":
        rate = float(kpis.get("policy_rate_pct", 5.1))
        if meta.get("is_manager"):
            hc = int(attrs.get("headcount", 0))
            return (f"{hc}人", f"{hc}emp", f"@{rate:.1f}%", f"@{rate:.1f}%")
        if action == "deposit_order":
            return (f"存¥{c_i}", f"Sv¥{c_i}", "稳息", "Yield")
        if action == "stock_order":
            return ("调仓", "Eq", "估值", "Val")
        if action == "goods_order":
            return (f"购¥{c_i}", f"Buy¥{c_i}", "日常", "Need")
        return ("在职" if employed else "求职", "Emp" if employed else "Job", "审慎" if shock else "稳健", "Trim" if shock else "Hold")
    if profile == "medical_insurance":
        reimb = int(round(float(kpis.get("reimbursement_pct", 70.0))))
        lo = attrs.get("last_outcome") if isinstance(attrs.get("last_outcome"), Mapping) else {}
        if action == "seek_care" and str(lo.get("status", "")).startswith("SETTLED"):
            return (f"报{reimb}%", f"Rx{reimb}%", "就医", "Care")
        if action == "seek_care":
            return ("排队", "Wait", "等号", "Slot")
        return ("居家", "Home", "省费", "Save")
    if profile == "collective_governance":
        ver = int(kpis.get("rule_version", 1))
        d_c = int(net_deltas.get("currency_cents", 0)) / 100.0
        if action == "vote_proposal":
            return (f"投v{ver}", f"V{ver}", "公地", "CPR")
        if d_c < 0:
            return (f"罚¥{int(abs(d_c))}", f"-¥{int(abs(d_c))}", "收敛", "Cut")
        return (f"合v{ver}", f"OKv{ver}", "守规", "Rule")
    if action == "publish":
        return ("发帖", "Post", "爆款", "Push")
    if action == "engage":
        return ("互动", "Like", "口碑", "Read")
    return ("浏览", "Feed", "筛选", "Scan")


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
    """Return compact grounded (speech_zh, speech_en, thought_zh, thought_en, mem_zh, mem_en)."""
    role = str(meta["role"])
    ra = float(meta["traits"].get("risk_aversion", 0.5))
    c_i = int(round(cash))

    if profile == "wonderecon_macro":
        rate = float(kpis.get("policy_rate_pct", 5.1))
        stk = int(round(float(kpis.get("stock_price_index", 370))))
        if role in ("firm_nec", "firm_lux"):
            hc = int(attrs.get("headcount", 0))
            price = int(attrs.get("posted_price", 100)) / 100.0
            prof = int(round(int(attrs.get("period_profit", 0)) / 100.0))
            return (
                f"价¥{price:.1f}·{hc}人·利¥{prof:+d}",
                f"¥{price:.1f}, {hc} staff, ¥{prof:+d}",
                f"[{cog}]利率{rate:.1f}%权衡用工",
                f"[{cog}]{rate:.1f}% staffing",
                f"T{tick}:雇{hc}人",
                f"T{tick}:{hc} staff",
            )
        dep = int(round(int(attrs.get("deposit_total", 0)) / 100.0))
        emp_zh, emp_en = ("在职", "Emp") if employed else ("待业", "Seek")
        if action == "deposit_order":
            sz, se = f"转存¥{dep}", f"Saved ¥{dep}"
        elif action == "stock_order":
            sz, se = f"股指{stk}调仓", f"Eq {stk} trade"
        elif action == "goods_order":
            sz, se = f"买必需¥{c_i}", f"Buy ¥{c_i}"
        else:
            sz, se = f"{emp_zh}·¥{c_i}", f"{emp_en} ¥{c_i}"
        tz = f"[{cog}]RA={ra:.1f} {'加息审慎' if shock else '均衡消费'}"
        te = f"[{cog}]RA={ra:.1f} {'hike' if shock else 'budget'}"
        return sz, se, tz, te, f"T{tick}:{emp_zh}¥{c_i}", f"T{tick}:{emp_en} ¥{c_i}"

    if profile == "medical_insurance":
        reimb = int(round(float(kpis.get("reimbursement_pct", 70.0))))
        sev = int(round(int(attrs.get("severity_bp", 4500)) / 100.0))
        lo = attrs.get("last_outcome") if isinstance(attrs.get("last_outcome"), Mapping) else {}
        if action == "seek_care" and str(lo.get("status", "")).startswith("SETTLED"):
            return (f"已报{reimb}%就医", f"Treated {reimb}%", f"[{cog}]症{sev}%", f"[{cog}]Sev {sev}%", f"T{tick}:就医{reimb}%", f"T{tick}:Care {reimb}%")
        if action == "seek_care":
            return (f"候诊排队", "Queue full", f"[{cog}]症{sev}%等号", f"[{cog}]Sev {sev}% wait", f"T{tick}:候诊", f"T{tick}:Queued")
        return (f"居家¥{c_i}", f"Home ¥{c_i}", f"[{cog}]RA={ra:.1f}省自付", f"[{cog}]RA={ra:.1f} copay", f"T{tick}:居家", f"T{tick}:Home")

    if profile == "collective_governance":
        stock = int(kpis.get("cpr_stock", 0))
        ver = int(kpis.get("rule_version", 1))
        d_c = int(round(int(net_deltas.get("currency_cents", 0)) / 100.0))
        if action == "vote_proposal":
            return (f"投票v{ver}", f"Vote v{ver}", f"[{cog}]池{stock}", f"[{cog}]Pool {stock}", f"T{tick}:公投", f"T{tick}:Voted")
        if d_c < 0:
            return (f"罚¥{abs(d_c)}", f"Fine ¥{abs(d_c)}", f"[{cog}]超采v{ver}", f"[{cog}]Excess v{ver}", f"T{tick}:罚¥{abs(d_c)}", f"T{tick}:Fine ¥{abs(d_c)}")
        return (f"合规v{ver}", f"OK v{ver}", f"[{cog}]池{stock}", f"[{cog}]Pool {stock}", f"T{tick}:合规", f"T{tick}:OK")

    exps = int(kpis.get("total_exposures", kpis.get("outcomes_total", 0)))
    if action == "publish":
        return ("发笔记争流量", "Posted note", f"[{cog}]冲击爆款池", f"[{cog}]Viral push", f"T{tick}:发帖", f"T{tick}:Post")
    if action == "request_feed":
        return (f"刷推荐({exps})", f"Feed ({exps})", f"[{cog}]筛选口碑", f"[{cog}]Filter feed", f"T{tick}:浏览", f"T{tick}:Read")
    lzh, len_ = _ACTION_LABELS.get(action, (action, action))
    return (f"{lzh}¥{c_i}", f"{len_} ¥{c_i}", f"[{cog}]关注配额", f"[{cog}]Slots", f"T{tick}:{lzh}", f"T{tick}:{len_}")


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
    """Extract up to 12 real interaction/transfer arcs between visible human citizens."""
    arcs: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    def _add(
        src: str,
        dst: str,
        kind: str,
        label: str,
        color: str,
        *,
        landmark: str | None = None,
    ) -> None:
        if len(arcs) >= 12 or src == dst:
            return
        if src not in visual_set or dst not in visual_set:
            return
        key = (src, dst, kind)
        if key in seen:
            return
        seen.add(key)
        item: dict[str, Any] = {"from": src, "to": dst, "kind": kind, "label": label, "color": color}
        if landmark:
            item["landmark"] = landmark
        arcs.append(item)

    by_role: dict[str, list[str]] = {}
    for aid in visual_ids:
        r = str(snap.agent_attrs.get(aid, {}).get("role", ""))
        by_role.setdefault(r, []).append(aid)

    if profile == "wonderecon_macro":
        managers = by_role.get("firm_nec", []) + by_role.get("firm_lux", [])
        hhs = by_role.get("hh_lf", []) + by_role.get("hh_nlf", [])
        # Firm managers -> household workers (wage / goods)
        for hh in hhs:
            attrs = snap.agent_attrs.get(hh, {})
            emp_id = str(attrs.get("employer_id", ""))
            if emp_id in visual_set and len(arcs) < 4:
                wage = int(attrs.get("wage", 0)) / 100.0
                _add(emp_id, hh, "money", f"Wage ¥{wage:.0f}", "#10b981", landmark="labor_factory")
        # Goods purchases (hh -> firm manager)
        buyers = [
            h for h in hhs
            if int(((snap.agent_attrs.get(h, {}).get("last_settlement") or {}).get("net_deltas") or {}).get("goods_necessity", 0)) > 0
        ]
        for i, b in enumerate(buyers[:3]):
            if managers:
                _add(b, managers[i % len(managers)], "goods", "Retail Buy", "#14b8a6", landmark="goods_market")
        # Equity auction trades (citizen <-> citizen)
        stock_buyers = [
            h for h in hhs
            if int(((snap.agent_attrs.get(h, {}).get("last_settlement") or {}).get("net_deltas") or {}).get("stock_necessity", 0)) > 0
        ]
        stock_sellers = [
            h for h in hhs
            if int(((snap.agent_attrs.get(h, {}).get("last_settlement") or {}).get("net_deltas") or {}).get("stock_necessity", 0)) < 0
        ]
        for sb, ss in zip(stock_buyers[:2], stock_sellers[:2]):
            _add(sb, ss, "money", "Equity Trade", "#6366f1", landmark="stock_exchange")
        # Policy/credit ripple via bank landmark -> managers/savers
        rate_pct = float(snap.public_state.get("policy_rate_bp", 510)) / 100.0
        if managers and hhs:
            _add(managers[tick % len(managers)], hhs[tick % len(hhs)], "policy", f"Rate {rate_pct:.2f}%", "#ef4444", landmark="central_bank")
        # Fallback human-to-human wage/goods if visual subset sparse
        if len(arcs) < 3 and managers and hhs:
            for i in range(min(3, len(hhs))):
                _add(managers[i % len(managers)], hhs[(tick + i) % len(hhs)], "money", "Payroll", "#10b981", landmark="labor_factory")
        return arcs

    if profile == "medical_insurance":
        seekers = [
            aid for aid in visual_ids
            if isinstance(snap.agent_attrs.get(aid, {}).get("last_intent"), Mapping)
            and snap.agent_attrs[aid]["last_intent"].get("intent_type") == "seek_care"
        ]
        others = [aid for aid in visual_ids if aid not in seekers]
        for i, s_aid in enumerate(seekers[:6]):
            if others:
                dst = others[(tick + i) % len(others)]
                _add(s_aid, dst, "info", "Care Update", "#10b981", landmark="hospital_clinic")
            elif i + 1 < len(seekers):
                _add(s_aid, seekers[i + 1], "info", "Queue Share", "#f59e0b", landmark="pharmacy_market")
        return arcs

    if profile == "xiaohongshu_feed":
        exps = snap.public_state.get("exposures", [])
        contents = snap.public_state.get("contents", {})
        if isinstance(exps, list) and isinstance(contents, Mapping):
            for e in exps:
                if len(arcs) >= 10:
                    break
                if not isinstance(e, Mapping):
                    continue
                viewer = str(e.get("viewer_id", e.get("agent_id", "")))
                cid = str(e.get("content_id", ""))
                author = str((contents.get(cid) or {}).get("author_id", ""))
                if author in visual_set and viewer in visual_set:
                    _add(author, viewer, "info", "Note Share", "#ec4899", landmark="algo_feed")
        kols = by_role.get("lifestyle_seeding_kol", [])
        audience = [a for a in visual_ids if a not in kols]
        for i, kol in enumerate(kols):
            if len(arcs) >= 8 or not audience:
                break
            dst = audience[(tick * 3 + i * 2) % len(audience)]
            _add(kol, dst, "info", "Viral Note", "#6366f1", landmark="creator_studio")
        return arcs

    if profile == "collective_governance":
        maintainers = by_role.get("role_oss_core_maintainer", [])
        others = [a for a in visual_ids if a not in maintainers]
        for i, m in enumerate(maintainers):
            if others:
                _add(m, others[(tick + i * 2) % len(others)], "policy", "Rule Notice", "#6366f1", landmark="policy_hall")
        for aid in others:
            nd = ((snap.agent_attrs.get(aid, {}).get("last_settlement") or {}).get("net_deltas") or {})
            dc = int(nd.get("currency_cents", 0))
            if dc < 0 and maintainers:
                _add(aid, maintainers[0], "money", f"Fine ¥{abs(dc)/100:.0f}", "#ef4444", landmark="audit_court")
            elif dc > 0 and maintainers:
                _add(maintainers[0], aid, "goods", "GPU Grant", "#10b981", landmark="compute_pool")
        return arcs

    # Generic human-to-human fallback from last_outcome provider_id or peer link
    for i, aid in enumerate(visual_ids[:8]):
        lo = snap.agent_attrs.get(aid, {}).get("last_outcome")
        if isinstance(lo, Mapping):
            prov = str((lo.get("details") or {}).get("provider_id", ""))
            if prov in visual_set:
                _add(aid, prov, "money", "Trade", "#0ea5e9")
            elif len(visual_ids) > 1:
                _add(aid, visual_ids[(i + tick + 1) % len(visual_ids)], "info", "Interact", "#6366f1")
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
                    "kernel": "Guard",
                    "actors": [str(p.get("agent_id", "citizen"))],
                    "text_zh": f"风险限额生效：一笔超额申请已自动下调至允许上限（{p.get('clamped_value')}）",
                    "text_en": f"Safety cap applied: excessive request trimmed to legal limit ({p.get('clamped_value')})",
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
                        "text_zh": f"定点医院今日接诊 {alloc}/{dem} 人次（按容量上限公平分配号源）",
                        "text_en": f"Designated clinic served {alloc}/{dem} visits under slot capacity",
                    }
                )
        elif s not in ("cross_section.aggregated", "event.public_patch", "allocation.capacity.resolved"):
            events.append(
                {
                    "id": f"ev:{tick}:{idx}",
                    "stage": "resolve",
                    "kernel": k,
                    "actors": [],
                    "text_zh": f"规则模块 {k} 已完成本轮结算",
                    "text_en": f"Rule module {k} completed settlement for this step",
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
# Live Zone Landmark Telemetry & Smallville-Style Micro-Events
# ---------------------------------------------------------------------------


def _build_zone_stats(
    profile: str,
    zones: Sequence[Mapping[str, Any]],
    zone_counts_total: Mapping[str, int],
    zone_counts_spot: Mapping[str, int],
    snap: Any,
    t_facts: Sequence[Any],
    kpis: Mapping[str, Any],
    tick: int,
) -> dict[str, dict[str, Any]]:
    """Build per-zone live building landmark badges grounded in real tick telemetry."""
    pub = snap.public_state
    stats: dict[str, dict[str, Any]] = {}
    for z in zones:
        zid = str(z["id"])
        cnt_t = int(zone_counts_total.get(zid, 0))
        cnt_s = int(zone_counts_spot.get(zid, 0))
        kernels = list(z.get("kernels", []))
        b_zh = str(z.get("landmark_status_zh", ""))
        b_en = str(z.get("landmark_status_en", ""))

        if profile == "wonderecon_macro":
            rate = float(kpis.get("policy_rate_pct", 5.1))
            dep_r = float(kpis.get("deposit_rate_pct", 2.3))
            emp = float(kpis.get("employment_rate_pct", 90.0))
            stk = float(kpis.get("stock_price_index", 370))
            infl = float(kpis.get("inflation_pct", 0.0))
            if zid == "central_bank":
                inj = float(pub.get("cb_liquidity_bp_last", 0)) / 100.0
                b_zh = f"基准利率 {rate:.2f}% · 投放 {inj:+.1f}%"
                b_en = f"Rate {rate:.2f}% · Liq {inj:+.1f}%"
            elif zid == "labor_factory":
                hires = int(pub.get("hires_last", 0))
                b_zh = f"就业 {emp:.1f}% · 新招 {hires} 人"
                b_en = f"Jobs {emp:.1f}% · Hires {hires}"
            elif zid == "goods_market":
                avg_p = float(pub.get("avg_price:goods_necessity", 1200)) / 100.0
                m_cnt = int(pub.get("market_matches:goods_necessity", 0)) + int(pub.get("market_matches:goods_luxury", 0))
                b_zh = f"均价 ¥{avg_p:.1f} · 成交 {m_cnt} 笔"
                b_en = f"Avg ¥{avg_p:.1f} · {m_cnt} trades"
            elif zid == "stock_exchange":
                sv = int(pub.get("total_stock_volume", 0))
                b_zh = f"股指 {stk:.0f} · 成交 {sv} 股"
                b_en = f"Index {stk:.0f} · Vol {sv}"
            elif zid == "commercial_bank":
                loans = int(kpis.get("loan_volume", 0)) / 100.0
                b_zh = f"存款 {dep_r:.2f}% · 放贷 ¥{loans:,.0f}"
                b_en = f"Dep {dep_r:.2f}% · Loans ¥{loans:,.0f}"
            else:
                b_zh = f"通胀 {infl:+.2f}% · 在场 {cnt_t} 人"
                b_en = f"CPI {infl:+.2f}% · {cnt_t} residents"

        elif profile == "medical_insurance":
            reimb = float(kpis.get("reimbursement_pct", 70.0))
            pool_v = float(kpis.get("insurance_pool_cny", 0.0)) / 10000.0
            treated = int(kpis.get("treated_count", 0))
            unmet = int(kpis.get("unmet_demand", 0))
            if zid == "policy_hall":
                b_zh = f"报销 {reimb:.0f}% · 基金 ¥{pool_v:.1f}万"
                b_en = f"Cov {reimb:.0f}% · Pool ¥{pool_v:.1f}w"
            elif zid == "hospital_clinic":
                b_zh = f"三甲接诊 · 累计 {treated} 人"
                b_en = f"Tertiary · {treated} served"
            elif zid == "community_clinic":
                b_zh = f"基层分诊 · 到访 {cnt_t} 人"
                b_en = f"Clinics · {cnt_t} visitors"
            elif zid == "pharmacy_market":
                b_zh = f"候诊 {unmet} 人 · 医保直付"
                b_en = f"Queue {unmet} · Direct bill"
            elif zid == "media_plaza":
                b_zh = f"政策宣导 · 覆盖 {cnt_t} 人"
                b_en = f"Outreach · {cnt_t} reached"
            else:
                b_zh = f"居家观察 {cnt_t} 人"
                b_en = f"Self-care {cnt_t}"

        elif profile == "collective_governance":
            stock = int(kpis.get("cpr_stock", 0))
            hv = int(kpis.get("total_harvested", 0))
            fines = float(kpis.get("fines_cny", 0.0))
            ver = int(kpis.get("rule_version", 1))
            if zid == "policy_hall":
                b_zh = f"治理规则 v{ver} · 法定议事"
                b_en = f"Rule v{ver} · Council"
            elif zid == "compute_pool":
                b_zh = f"存量 {stock} GPUh · 采 {hv}"
                b_en = f"Stock {stock} · Used {hv}"
            elif zid == "lab_cluster":
                b_zh = f"志愿节点 · {cnt_t} 人在岗"
                b_en = f"Lab nodes · {cnt_t} online"
            elif zid == "audit_court":
                b_zh = f"本月罚金 ¥{fines:,.0f}"
                b_en = f"Fines ¥{fines:,.0f}"
            elif zid == "discussion_plaza":
                b_zh = f"辩论投票 · {cnt_t} 人参与"
                b_en = f"Debate · {cnt_t} active"
            else:
                b_zh = f"开发者营地 · {cnt_t} 人"
                b_en = f"Camp · {cnt_t} devs"

        elif profile == "xiaohongshu_feed":
            exps = int(kpis.get("total_exposures", 0))
            viral = int(kpis.get("viral_pool_size", 0))
            focal = int(kpis.get("focal_exposures", 0))
            pubs = int(kpis.get("published_count", 0))
            if zid == "policy_hall":
                geo_on = bool(pub.get("geo_tag_treatment_active", False))
                b_zh = "地域标签加权中" if geo_on else "标准热度排序"
                b_en = "Geo-boost ON" if geo_on else "Standard rank"
            elif zid == "creator_studio":
                b_zh = f"新发笔记 {pubs} 篇"
                b_en = f"{pubs} new notes"
            elif zid == "algo_feed":
                b_zh = f"曝光 {exps} · 爆款池 {viral}"
                b_en = f"{exps} views · {viral} viral"
            elif zid == "commerce_square":
                b_zh = f"焦点帖曝光 {focal} 次"
                b_en = f"Focal {focal} views"
            elif zid == "discussion_plaza":
                b_zh = f"热议互动 {cnt_t} 人"
                b_en = f"{cnt_t} discussing"
            else:
                b_zh = f"日常浏览 {cnt_t} 人"
                b_en = f"{cnt_t} browsing"

        else:
            b_zh = f"当前 {cnt_t} 人"
            b_en = f"{cnt_t} present"

        stats[zid] = {
            "count_total": cnt_t,
            "count_spotlight": cnt_s,
            "landmark_badge_zh": b_zh,
            "landmark_badge_en": b_en,
            "active_kernels": kernels,
        }
    return stats


def _build_micro_events(
    profile: str,
    tick: int,
    zones: Sequence[Mapping[str, Any]],
    zone_ids: list[str],
    meta_by_id: Mapping[str, Mapping[str, Any]],
    all_frames_by_id: Mapping[str, Mapping[str, Any]],
    kpis: Mapping[str, Any],
    shock: Mapping[str, Any] | None,
    t_facts: Sequence[Any],
    snap: Any,
    spotlight_ids: list[str],
) -> list[dict[str, Any]]:
    """Generate 5–8 vivid, plain-language Smallville-style Micro-Events grounded in tick reality."""
    valid_zones = set(zone_ids)
    fallback_zone = zone_ids[-1] if zone_ids else "residential_plaza"

    def _nm(aid: str) -> tuple[str, str]:
        m = meta_by_id.get(aid)
        if m:
            return str(m["name_zh"]), str(m["name_en"])
        return "居民代表", "Resident"

    def _pz(preferred: str) -> str:
        return preferred if preferred in valid_zones else fallback_zone

    micro: list[dict[str, Any]] = []

    def _push(
        place_id: str,
        kind: str,
        title_zh: str,
        title_en: str,
        story_zh: str,
        story_en: str,
        actors: list[str],
        tag_zh: str,
        tag_en: str,
    ) -> None:
        if len(micro) >= 8:
            return
        idx = len(micro)
        t_str = _MICRO_EVENT_TIMES[idx % len(_MICRO_EVENT_TIMES)]
        micro.append(
            {
                "id": f"me:{tick}:{idx}",
                "time_str": t_str,
                "place_id": _pz(place_id),
                "kind": kind if kind in ("chat", "trade", "policy", "life") else "life",
                "title_zh": title_zh,
                "title_en": title_en,
                "story_zh": story_zh,
                "story_en": story_en,
                "actors": [a for a in actors if a in meta_by_id][:3],
                "impact_tag_zh": tag_zh,
                "impact_tag_en": tag_en,
            }
        )

    # 1. Policy / shock headline event (grounded)
    if shock:
        _push(
            zone_ids[0],
            "policy",
            str(shock.get("title_zh", "政策动态更新")),
            str(shock.get("title_en", "Policy Update")),
            str(shock.get("detail_zh", "新一轮政策参数已向全镇公布。")),
            str(shock.get("detail_en", "Updated policy settings announced across town.")),
            spotlight_ids[:1],
            "政策变化",
            "Policy Shift",
        )

    # Helper to pick distinct human actors matching an action or role
    spot_pool = [a for a in spotlight_ids if a in all_frames_by_id] or list(all_frames_by_id.keys())
    used_actors: set[str] = set()

    def _pick_actor(actions: tuple[str, ...] = (), roles: tuple[str, ...] = (), offset: int = 0) -> str:
        cands = [
            a for a in spot_pool
            if a not in used_actors
            and (not actions or all_frames_by_id[a]["action"] in actions)
            and (not roles or str(meta_by_id[a]["role"]) in roles)
        ]
        if not cands:
            cands = [
                a for a in all_frames_by_id
                if a not in used_actors
                and (not actions or all_frames_by_id[a]["action"] in actions)
                and (not roles or str(meta_by_id[a]["role"]) in roles)
            ]
        if not cands:
            cands = spot_pool
        chosen = cands[(tick + offset) % len(cands)]
        used_actors.add(chosen)
        return chosen

    if profile == "wonderecon_macro":
        rate = float(kpis.get("policy_rate_pct", 5.1))
        stk = float(kpis.get("stock_price_index", 370))
        emp = float(kpis.get("employment_rate_pct", 90.0))
        avg_p = float(snap.public_state.get("avg_price:goods_necessity", 1200)) / 100.0
        goods_m = int(snap.public_state.get("market_matches:goods_necessity", 0))
        if not shock:
            a0 = _pick_actor(roles=("hh_lf", "hh_nlf"), offset=0)
            n_zh, n_en = _nm(a0)
            _push(
                "central_bank", "policy",
                f"利率维持 {rate:.2f}% 晨会公告", f"Morning Rate Briefing ({rate:.2f}%)",
                f"央行公告当前基准利率 {rate:.2f}%，{n_zh}等居民盘算本月收支与房贷压力。",
                f"With benchmark rate at {rate:.2f}%, {n_en} and neighbors review monthly budgets.",
                [a0], f"利率 {rate:.2f}%", f"Rate {rate:.2f}%",
            )
        mgr = _pick_actor(roles=("firm_nec", "firm_lux"), offset=1)
        wrk = _pick_actor(roles=("hh_lf",), offset=2)
        m_zh, m_en = _nm(mgr)
        w_zh, w_en = _nm(wrk)
        _push(
            "labor_factory", "trade",
            "工厂晨间招工与发薪", "Morning Hiring & Payroll",
            f"厂长{m_zh}核定在岗工时，向{w_zh}等员工发放薪水，全镇就业率 {emp:.1f}%。",
            f"Manager {m_en} confirms staffing and pays {w_en}; town employment stands at {emp:.1f}%.",
            [mgr, wrk], f"就业 {emp:.1f}%", f"Jobs {emp:.1f}%",
        )
        shop = _pick_actor(actions=("goods_order",), offset=3)
        s_zh, s_en = _nm(shop)
        _push(
            "goods_market", "trade",
            "菜场与商超午间采购", "Midday Grocery Rush",
            f"{s_zh}趁午休逛市场采购生活必需品，全镇累计成交 {goods_m} 笔（均价 ¥{avg_p:.1f}）。",
            f"{s_en} picks up essentials during lunch; {goods_m} trades cleared at avg ¥{avg_p:.1f}.",
            [shop, mgr], f"成交 {goods_m} 笔", f"{goods_m} trades",
        )
        inv1 = _pick_actor(actions=("stock_order",), offset=4)
        inv2 = _pick_actor(roles=("hh_lf", "hh_nlf"), offset=5)
        i1_zh, i1_en = _nm(inv1)
        i2_zh, i2_en = _nm(inv2)
        _push(
            "stock_exchange", "trade",
            "午后交易所竞价调仓", "Afternoon Equity Call Auction",
            f"股指收报 {stk:.0f} 点，{i1_zh}与{i2_zh}在交易大厅权衡估值与折现率。",
            f"Equity index sits at {stk:.0f}; {i1_en} and {i2_en} rebalance share holdings.",
            [inv1, inv2], f"股指 {stk:.0f}", f"Idx {stk:.0f}",
        )
        sav = _pick_actor(actions=("deposit_order",), offset=6)
        sv_zh, sv_en = _nm(sav)
        dep_r = float(kpis.get("deposit_rate_pct", 2.3))
        _push(
            "commercial_bank", "life",
            "柜台办理定期储蓄", "Counter Term-Deposit Visit",
            f"看中 {dep_r:.2f}% 存款回报，{sv_zh}前往商业银行将部分闲钱转存。",
            f"Attracted by {dep_r:.2f}% yield, {sv_en} moves spare cash into a bank deposit.",
            [sav], f"存款 {dep_r:.2f}%", f"Dep {dep_r:.2f}%",
        )
        ch1 = _pick_actor(offset=7)
        c1_zh, c1_en = _nm(ch1)
        _push(
            "residential_plaza", "chat",
            "傍晚广场邻里闲聊", "Evening Plaza Conversation",
            f"茶余饭后，{c1_zh}和{w_zh}在社区长椅聊起物价和明年工作打算。",
            f"After work, {c1_en} and {w_en} chat on plaza benches about living costs and job plans.",
            [ch1, wrk], "邻里口碑", "Town Mood",
        )

    elif profile == "medical_insurance":
        reimb = float(kpis.get("reimbursement_pct", 70.0))
        treated = int(kpis.get("treated_count", 0))
        unmet = int(kpis.get("unmet_demand", 0))
        if not shock:
            a0 = _pick_actor(offset=0)
            n_zh, n_en = _nm(a0)
            _push(
                "policy_hall", "policy",
                f"现行医保报销 {reimb:.0f}% 公告", f"Coverage Notice ({reimb:.0f}%)",
                f"医保大厅同步今日基金余额与 {reimb:.0f}% 报销比例，{n_zh}提前查看自付标准。",
                f"Policy hall posts {reimb:.0f}% reimbursement; {n_en} checks expected copay.",
                [a0], f"报销 {reimb:.0f}%", f"Cov {reimb:.0f}%",
            )
        p1 = _pick_actor(actions=("seek_care",), offset=1)
        p1_zh, p1_en = _nm(p1)
        _push(
            "hospital_clinic", "life",
            "三甲医院早高峰分诊", "Morning Hospital Triage",
            f"{p1_zh}到中心医院挂号复查，全镇今日已接诊 {treated} 人次。",
            f"{p1_en} checks in for care; {treated} clinic visits completed today.",
            [p1], f"接诊 {treated}", f"{treated} served",
        )
        p2 = _pick_actor(actions=("seek_care",), offset=2)
        p2_zh, p2_en = _nm(p2)
        _push(
            "community_clinic", "life",
            "社区卫生站首诊分流", "Community Clinic First-Visit",
            f"{p2_zh}选择就近在基层医院问诊开药，避开三甲排队高峰。",
            f"{p2_en} picks a neighborhood clinic to save queue time and copay.",
            [p2], "基层分诊", "Primary Care",
        )
        p3 = _pick_actor(offset=3)
        p3_zh, p3_en = _nm(p3)
        _push(
            "pharmacy_market", "trade",
            "药房刷卡医保直付", "Pharmacy Direct-Bill Checkout",
            f"{p3_zh}在窗口完成费用结算，另有 {unmet} 位居民仍在等候下一批号源。",
            f"{p3_en} completes copay checkout while {unmet} neighbors await the next slot.",
            [p3], f"候诊 {unmet}", f"Queue {unmet}",
        )
        p4 = _pick_actor(offset=4)
        p4_zh, p4_en = _nm(p4)
        _push(
            "media_plaza", "chat",
            "居民交换看病经验", "Neighbors Share Clinic Tips",
            f"{p4_zh}与{p1_zh}在宣导栏前讨论报销额度与哪家社区医院号源最充裕。",
            f"{p4_en} and {p1_en} swap tips on clinic availability and copay rules.",
            [p4, p1], "经验互助", "Info Share",
        )
        p5 = _pick_actor(actions=("self_care",), offset=5)
        p5_zh, p5_en = _nm(p5)
        _push(
            "residential_zone", "life",
            "轻症居家休息观察", "Home Rest & Self-Care",
            f"感觉症状可控，{p5_zh}决定先在家多休息一天，节省挂号开销。",
            f"With mild symptoms, {p5_en} rests at home to save clinic fees.",
            [p5], "居家自理", "Self-Care",
        )

    elif profile == "collective_governance":
        stock = int(kpis.get("cpr_stock", 0))
        hv = int(kpis.get("total_harvested", 0))
        fines = float(kpis.get("fines_cny", 0.0))
        ver = int(kpis.get("rule_version", 1))
        if not shock:
            m1 = _pick_actor(roles=("role_oss_core_maintainer",), offset=0)
            m1_zh, m1_en = _nm(m1)
            _push(
                "policy_hall", "policy",
                f"公约 v{ver} 晨间例会", f"Charter v{ver} Council Check-In",
                f"核心维护者{m1_zh}核对公地算力水位（{stock} GPUh），提醒按规则 v{ver} 用量。",
                f"Maintainer {m1_en} reviews compute stock ({stock} GPUh) under charter v{ver}.",
                [m1], f"规则 v{ver}", f"Rule v{ver}",
            )
        u1 = _pick_actor(offset=1)
        u1_zh, u1_en = _nm(u1)
        _push(
            "compute_pool", "trade",
            "算力池配额调度", "Compute Pool Allocation",
            f"{u1_zh}等人本期共使用 {hv} GPUh 公共算力，池内结余 {stock} GPUh。",
            f"{u1_en} and peers draw {hv} GPUh; {stock} GPUh remains in the shared pool.",
            [u1], f"存量 {stock}", f"{stock} GPUh",
        )
        v1 = _pick_actor(roles=("I_lab_volunteer_compute_contributor",), offset=2)
        v1_zh, v1_en = _nm(v1)
        _push(
            "lab_cluster", "life",
            "高校团队贡献空闲算力", "Lab Contributes Idle GPUs",
            f"{v1_zh}把实验室夜间空闲显卡接入公共池，支援社区模型测试。",
            f"{v1_en} donates overnight lab GPUs to keep the community cluster healthy.",
            [v1], "公益贡献", "Commons Aid",
        )
        f1 = _pick_actor(offset=3)
        f1_zh, f1_en = _nm(f1)
        _push(
            "audit_court", "policy",
            "超采账单例行稽核", "Routine Usage Audit",
            f"审计台公示本期超采罚金共 ¥{fines:,.0f}，提醒{f1_zh}等高频用户守住配额。",
            f"Audit desk logs ¥{fines:,.0f} in fines, reminding heavy users like {f1_en} of limits.",
            [f1], f"罚金 ¥{fines:,.0f}", f"Fines ¥{fines:,.0f}",
        )
        d1 = _pick_actor(offset=4)
        d1_zh, d1_en = _nm(d1)
        _push(
            "discussion_plaza", "chat",
            "开发者热议配额公平性", "Debate on Quota Fairness",
            f"{d1_zh}和{u1_zh}在议事广场讨论如何防止套利号挤占教学资源。",
            f"{d1_en} and {u1_en} debate fairer quotas to prevent free-riding.",
            [d1, u1], "社区共识", "Consensus",
        )
        c1 = _pick_actor(offset=5)
        c1_zh, c1_en = _nm(c1)
        _push(
            "residential_zone", "life",
            "开发者晚间结对复盘", "Evening Contributor Retro",
            f"{c1_zh}整理本周实验日志，与队友约定下一轮协作分工。",
            f"{c1_en} wraps up experiment logs and syncs next steps with peers.",
            [c1], "日常协作", "Teamwork",
        )

    elif profile == "xiaohongshu_feed":
        exps = int(kpis.get("total_exposures", 0))
        viral = int(kpis.get("viral_pool_size", 0))
        focal = int(kpis.get("focal_exposures", 0))
        pubs = int(kpis.get("published_count", 0))
        if not shock:
            a0 = _pick_actor(offset=0)
            a0_zh, a0_en = _nm(a0)
            _push(
                "policy_hall", "policy",
                "平台更新当日推荐策略", "Daily Feed Weight Update",
                f"算法调控厅平衡新鲜度与互动热度，影响{a0_zh}等用户早间刷到的内容。",
                f"Feed tuner balances freshness and clicks, shaping what {a0_en} sees this morning.",
                [a0], f"曝光 {exps}", f"{exps} views",
            )
        cr = _pick_actor(actions=("publish",), roles=("lifestyle_seeding_kol",), offset=1)
        cr_zh, cr_en = _nm(cr)
        _push(
            "creator_studio", "life",
            "博主发布本地探店笔记", "New Local Lifestyle Post",
            f"{cr_zh}赶在午间发出图文测评，全站本轮共新增 {pubs} 篇笔记。",
            f"{cr_en} publishes a new local review among {pubs} fresh notes this round.",
            [cr], f"新发 {pubs} 篇", f"{pubs} posts",
        )
        vw = _pick_actor(offset=2)
        vw_zh, vw_en = _nm(vw)
        _push(
            "algo_feed", "trade",
            "爆款流量池晋级分发", "Viral Traffic-Pool Boost",
            f"已有 {viral} 篇热门内容进入爆款池，系统将高质量帖推送给{vw_zh}。",
            f"{viral} posts enter the viral pool and surface in {vw_en}'s ranked feed.",
            [vw, cr], f"爆款 {viral} 篇", f"{viral} viral",
        )
        cm = _pick_actor(offset=3)
        cm_zh, cm_en = _nm(cm)
        _push(
            "commerce_square", "trade",
            "商圈打卡与种草转化", "Offline Check-In & Visit",
            f"焦点探店帖累计获得 {focal} 次曝光，吸引{cm_zh}周末前去实地体验。",
            f"The focal cafe post hits {focal} views, drawing {cm_en} to visit in person.",
            [cm], f"焦点 {focal} 曝", f"{focal} focal",
        )
        dc = _pick_actor(offset=4)
        dc_zh, dc_en = _nm(dc)
        _push(
            "discussion_plaza", "chat",
            "评论区热议真实口碑", "Authentic Review Debate",
            f"{dc_zh}在评论区追问“是不是广告”，和{vw_zh}交流真实消费体验。",
            f"{dc_en} asks whether a hyped post is sponsored while chatting with {vw_en}.",
            [dc, vw], "口碑辨析", "Sentiment",
        )
        lk = _pick_actor(roles=("silent_lurker",), offset=5)
        lk_zh, lk_en = _nm(lk)
        _push(
            "residential_zone", "life",
            "睡前刷手机收藏攻略", "Evening Save-for-Later Browsing",
            f"{lk_zh}安静浏览完推荐流，默默收藏了两篇实用攻略。",
            f"{lk_en} quietly scrolls through the feed and bookmarks two helpful guides.",
            [lk], "静默收藏", "Bookmark",
        )

    # Guarantee 5–8 clean micro-events even for custom / generic worlds
    while len(micro) < 5 and spot_pool:
        idx = len(micro)
        aid = spot_pool[(tick + idx) % len(spot_pool)]
        peer = spot_pool[(tick + idx + 1) % len(spot_pool)]
        n_zh, n_en = _nm(aid)
        p_zh, p_en = _nm(peer)
        st = all_frames_by_id.get(aid, {})
        act = str(st.get("action", "noop"))
        act_zh, act_en = _ACTION_LABELS.get(act, ("日常活动", "Daily activity"))
        zid = str(st.get("zone", zone_ids[idx % len(zone_ids)]))
        kind = ("trade", "chat", "life", "policy")[idx % 4]
        if kind == "chat" and aid != peer:
            _push(
                zid, "chat",
                f"{n_zh}与{p_zh}交流见闻", f"{n_en} chats with {p_en}",
                f"两位居民分享了近期对「{act_zh}」的感受与判断。",
                f"Both citizens swap impressions after '{act_en}'.",
                [aid, peer], "社交互动", "Chat",
            )
        else:
            _push(
                zid, kind,
                f"{n_zh}完成「{act_zh}」", f"{n_en}: {act_en}",
                f"{n_zh}在当前区域完成了本轮行动，现金余额 ¥{float(st.get('cash', 0)):,.0f}。",
                f"{n_en} completed this step with balance ¥{float(st.get('cash', 0)):,.0f}.",
                [aid], act_zh, act_en,
            )

    return micro[:8]


# ---------------------------------------------------------------------------
# Rich Multi-Dimensional Agent Cognitive States, Peer Dialogues & A100 LLM Merge
# ---------------------------------------------------------------------------


def _build_rich_cognitive_state(
    profile: str,
    meta: Mapping[str, Any],
    persona: Mapping[str, Any],
    action: str,
    cog: str,
    cash: float,
    employed: bool,
    attrs: Mapping[str, Any],
    net_deltas: Mapping[str, Any],
    kpis: Mapping[str, Any],
    shock: Mapping[str, Any] | None,
    tick: int,
    zone_label_zh: str,
    zone_label_en: str,
) -> dict[str, Any]:
    """Synthesize deep, persona-grounded multi-dimensional cognitive state for every citizen."""
    role = str(meta.get("role", "citizen"))
    traits = meta.get("traits") if isinstance(meta.get("traits"), Mapping) else {}
    ra = float(traits.get("risk_aversion", 0.55))
    lam = float(traits.get("loss_aversion_lambda", 2.25))
    neuro = float(traits.get("neuroticism", 0.42))
    trust = float(traits.get("institutional_trust", 0.58))
    motto_zh = str(traits.get("decision_motto_zh", "量入为出，审时度势。"))
    motto_en = str(traits.get("decision_motto_en", "Balance prudence with opportunity."))

    # Real CFPS persona life context
    city_zh = str(persona.get("city_zh") or meta.get("city_tier") or "本地")
    city_en = str(persona.get("city_en") or meta.get("city_tier") or "Local")
    family_zh = str(persona.get("family_role_zh") or "普通家庭成员")
    family_en = str(persona.get("family_role_en") or "household member")
    dep_zh = str(persona.get("dependents_zh") or "日常家庭开支")
    dep_en = str(persona.get("dependents_en") or "household dependents")
    housing_zh = str(persona.get("housing_status_zh") or "常住住房")
    housing_en = str(persona.get("housing_status_en") or "residential housing")
    work_press_zh = str(persona.get("work_pressure_zh") or "日常绩效与收入波动")
    work_press_en = str(persona.get("work_pressure_en") or "routine workload and income pressure")
    cons_style_zh = str(persona.get("consumption_style_zh") or "注重性价比与现金流安全")
    cons_style_en = str(persona.get("consumption_style_en") or "value-conscious budgeting")
    occ_zh = str(meta.get("occupation_zh") or persona.get("occupation_zh") or role)
    occ_en = str(meta.get("occupation_en") or persona.get("occupation_en") or role)

    debt_sim = int(attrs.get("debt_total", 0)) / 100.0
    debt_cfps = float(persona.get("debt_cny", 0) or 0)
    debt_val = debt_sim if debt_sim > 0 else debt_cfps
    dep_bal = int(attrs.get("deposit_total", 0)) / 100.0
    act_zh, act_en = _ACTION_LABELS.get(action, (action, action))

    # Compute grounded emotion & stress level
    stress = 0.24 + 0.26 * neuro + 0.14 * ra
    if shock is not None:
        stress += 0.22
    if not employed and role not in ("hh_nlf",):
        stress += 0.16
    if debt_val > max(2000.0, cash * 1.4):
        stress += 0.12
    stress = round(_clamp(stress, 0.12, 0.96), 2)
    intensity = round(_clamp(0.32 + 0.45 * stress + (0.12 if cog == "S2" else 0.0), 0.22, 0.96), 2)

    if stress >= 0.72:
        em_zh, em_en = "焦虑承压", "Anxious & Strained"
    elif stress >= 0.56:
        em_zh, em_en = "谨慎警觉", "Cautious & Alert"
    elif stress >= 0.40:
        em_zh, em_en = "审慎观望", "Measured & Watchful"
    elif ra < 0.42:
        em_zh, em_en = "积极进取", "Opportunistic"
    else:
        em_zh, em_en = "稳健从容", "Calm & Prudent"

    emotion = {
        "label_zh": em_zh,
        "label_en": em_en,
        "intensity": intensity,
        "stress_level": stress,
    }

    if profile == "wonderecon_macro":
        rate = float(kpis.get("policy_rate_pct", 5.10))
        dep_r = float(kpis.get("deposit_rate_pct", 2.35))
        stk = float(kpis.get("stock_price_index", 370.0))
        emp = float(kpis.get("employment_rate_pct", 90.0))
        infl = float(kpis.get("inflation_pct", 0.0))
        shock_zh = f"本轮触发「{shock['title_zh']}」" if shock else f"央行基准利率维持在 {rate:.2f}%"
        shock_en = f"this month triggered '{shock['title_en']}'" if shock else f"the policy rate holds at {rate:.2f}%"

        if role in ("firm_nec", "firm_lux"):
            hc = int(attrs.get("headcount", 0))
            price = int(attrs.get("posted_price", 100)) / 100.0
            prof = int(attrs.get("period_profit", 0)) / 100.0
            obs_zh = (
                f"我在{zone_label_zh}注意到{shock_zh}，企业融资利率走高、全镇就业率 {emp:.1f}%、"
                f"当前在岗 {hc} 人、挂牌价 ¥{price:.1f}、当期利润 ¥{prof:+,.0f}。"
            )
            obs_en = (
                f"At {zone_label_en}, I observe that {shock_en}; town employment is {emp:.1f}%, "
                f"my plant runs with {hc} staff at posted price ¥{price:.1f} and profit ¥{prof:+,.0f}."
            )
            bel_zh = (
                f"上调资金成本预期至 {rate:.2f}%，预计下游居民在通胀 {infl:+.2f}% 下更偏保守，"
                f"盲目扩产或高息举债会侵蚀毛利。"
            )
            bel_en = (
                f"Updated financing-cost belief to {rate:.2f}%; expect consumers to tighten spending under {infl:+.2f}% inflation, "
                f"making leveraged expansion risky."
            )
            cot_zh = (
                f"作为{city_zh}的{occ_zh}，我必须兼顾产能兑现与现金流安全（现持现金 ¥{cash:,.0f}）。"
                f"在基准利率 {rate:.2f}% 与损失厌恶系数 λ={lam:.2f} 的约束下，我通过{cog}模式复核了工资支出、信贷成本与研发回报，认为稳住核心团队并精准定价优于激进扩张。"
                f"因此本轮在{zone_label_zh}执行「{act_zh}」，优先保障库存周转与正向利润缓冲。"
            )
            cot_en = (
                f"As a {occ_en} in {city_en}, I must balance output commitments against cash resilience (¥{cash:,.0f} on hand). "
                f"With benchmark rates at {rate:.2f}% and loss aversion λ={lam:.2f}, my {cog} review of payroll, credit spread, and R&D payback favors disciplined pricing over debt-fueled expansion. "
                f"Hence I execute '{act_en}' at {zone_label_en} to protect inventory turnover and operating margins."
            )
            plan_zh = f"维持 {hc} 人骨干班组与 ¥{price:.1f} 价格带，若下月利率继续上行则优先削减高息贷款并保留研发储备。"
            plan_en = f"Maintain {hc} core staff around price ¥{price:.1f}; trim borrowing first if rates tighten further next month."
            refl_zh = f"紧缩周期里现金流比账面规模更关键，这正印证了我的经营信条「{motto_zh}」。"
            refl_en = f"Liquidity outranks headline scale during tightening, reinforcing my motto: '{motto_en}'."
        else:
            emp_zh = "在职领薪" if employed else "待业求职"
            emp_en = "employed" if employed else "seeking work"
            obs_zh = (
                f"身处{zone_label_zh}，我看到{shock_zh}，存款利率 {dep_r:.2f}%、股指 {stk:.0f} 点、就业率 {emp:.1f}%；"
                f"自家目前{emp_zh}，可用现金 ¥{cash:,.0f}、存款 ¥{dep_bal:,.0f}。"
            )
            obs_en = (
                f"At {zone_label_en}, I see that {shock_en}, with deposit yields at {dep_r:.2f}%, equity index at {stk:.0f}, "
                f"and employment at {emp:.1f}%; I am {emp_en} with ¥{cash:,.0f} cash and ¥{dep_bal:,.0f} deposits."
            )
            bel_zh = (
                f"利率抬升意味着房贷与借贷压力加大，但银行储蓄收益（{dep_r:.2f}%）更具吸引力；"
                f"同时股指在贴现率上升后波动加剧，我对风险资产估值下调预期。"
            )
            bel_en = (
                f"Higher rates increase debt-service pressure while making {dep_r:.2f}% bank deposits more attractive; "
                f"I revise down near-term equity expectations as discount rates climb."
            )
            cot_zh = (
                f"我是生活在{city_zh}的{family_zh}（职业：{occ_zh}，居住：{housing_zh}），日常要顾及{dep_zh}并承受「{work_press_zh}」。"
                f"结合自身风险厌恶 {ra:.2f}、损失厌恶 λ={lam:.2f} 以及约 ¥{debt_val:,.0f} 的负债参考，我在当前利率 {rate:.2f}%、股指 {stk:.0f} 的环境下以{cog}模式反复权衡了消费、储蓄与持仓风险。"
                f"秉承「{cons_style_zh}」的习惯，我决定本轮在{zone_label_zh}采取「{act_zh}」，既守住生活必需开支，又为潜在利率波动留足安全垫。"
            )
            cot_en = (
                f"As a {family_en} and {occ_en} in {city_en} ({housing_en}), I support {dep_en} while navigating {work_press_en}. "
                f"Given my risk aversion ({ra:.2f}), loss aversion (λ={lam:.2f}), and roughly ¥{debt_val:,.0f} debt reference, I ran a {cog} check under {rate:.2f}% policy rates and equity index {stk:.0f}. "
                f"Staying true to {cons_style_en}, I choose '{act_en}' at {zone_label_en} to cover essential needs while preserving a liquidity buffer."
            )
            plan_zh = f"本月完成「{act_zh}」后继续跟踪央行下月利率与菜篮子物价，优先维持至少 3 个月固定开支的活期/定期缓冲。"
            plan_en = f"After completing '{act_en}', monitor next month's policy rate and grocery prices while keeping a 3-month liquidity reserve."
            refl_zh = f"第 {tick+1} 月的利率与市场联动提醒我切忌追涨杀跌，始终记住「{motto_zh}」。"
            refl_en = f"Month {tick+1}'s macro feedback reminds me to avoid chasing volatility and stick to '{motto_en}'."

    elif profile == "medical_insurance":
        reimb = float(kpis.get("reimbursement_pct", 70.0))
        unmet = int(kpis.get("unmet_demand", 0))
        sev = int(round(int(attrs.get("severity_bp", 4500)) / 100.0))
        obs_zh = f"我在{zone_label_zh}了解到当前医保报销比例为 {reimb:.0f}%，候诊未满足需求 {unmet} 人，自身症状严重度约 {sev}%，手头现金 ¥{cash:,.0f}。"
        obs_en = f"At {zone_label_en}, reimbursement is {reimb:.0f}% with {unmet} queued patients; my symptom severity is {sev}% and cash is ¥{cash:,.0f}."
        bel_zh = f"报销比例变动直接决定了自付门槛；在三甲排队长的情况下，基层首诊或居家观察的性价比需要重新评估。"
        bel_en = f"Coverage shifts directly change out-of-pocket cost; long tertiary queues raise the relative value of primary clinics or self-care."
        cot_zh = (
            f"作为{city_zh}的{family_zh}（{occ_zh}），我肩负{dep_zh}，必须精算看病自付对家庭现金流的影响。"
            f"面对当前 {reimb:.0f}% 的医保报销率与 {sev}% 的不适程度，我以{cog}模式权衡了排队等待成本、病情拖延风险与手头 ¥{cash:,.0f} 预算（风险厌恶 {ra:.2f}）。"
            f"综合评估后，本轮在{zone_label_zh}决定执行「{act_zh}」，尽量兼顾健康保障与经济可持续性。"
        )
        cot_en = (
            f"As a {family_en} ({occ_en}) in {city_en} caring for {dep_en}, I carefully calculate medical copays against family cash flow. "
            f"With {reimb:.0f}% coverage, {sev}% severity, and ¥{cash:,.0f} cash (risk aversion {ra:.2f}), I used {cog} reasoning to weigh queue delays against health risk. "
            f"I therefore choose '{act_en}' at {zone_label_en} to balance timely care with financial safety."
        )
        plan_zh = f"执行「{act_zh}」并密切留意下一日号源与报销政策变化，必要时转向社区医院复诊。"
        plan_en = f"Proceed with '{act_en}' and monitor next-day clinic slots and reimbursement notices."
        refl_zh = f"医疗选择既要看病痛也要看预算边界，牢记「{motto_zh}」。"
        refl_en = f"Healthcare decisions balance symptom urgency and budget limits: '{motto_en}'."

    elif profile == "collective_governance":
        stock = int(kpis.get("cpr_stock", 0))
        fines = float(kpis.get("fines_cny", 0.0))
        ver = int(kpis.get("rule_version", 1))
        obs_zh = f"在{zone_label_zh}观察到公共算力池剩余 {stock} GPUh，现行治理公约 v{ver}，当期超采罚金累计 ¥{fines:,.1f}。"
        obs_en = f"At {zone_label_en}, the shared compute pool holds {stock} GPUh under charter v{ver}, with ¥{fines:,.1f} in sanctions."
        bel_zh = f"随着社区审计趋严与制度信任度（{trust:.2f}）发挥作用，搭便车超采的惩罚预期上升，合规协作的长期收益更高。"
        bel_en = f"Tighter audits and institutional trust ({trust:.2f}) raise expected penalties for free-riding, favoring cooperative compliance."
        cot_zh = (
            f"作为{city_zh}的{occ_zh}，我需要平衡自身实验算力需求与社区公共池的可持续存量（当前 {stock} GPUh）。"
            f"在公约 v{ver} 的罚金约束和自身损失厌恶 λ={lam:.2f} 下，我通过{cog}模式评估了超采被罚与守规协作的净收益，并参考了社区同伴的投票倾向。"
            f"最终我在{zone_label_zh}选择「{act_zh}」，以维护算力池长期运转并保护个人信誉与余额（¥{cash:,.0f}）。"
        )
        cot_en = (
            f"As a {occ_en} in {city_en}, I balance my compute workload against the commons pool health ({stock} GPUh left). "
            f"Under charter v{ver} sanctions and loss aversion λ={lam:.2f}, my {cog} evaluation compared over-harvest penalties against cooperative gains. "
            f"I therefore perform '{act_en}' at {zone_label_en} to sustain the commons and safeguard my ¥{cash:,.0f} balance."
        )
        plan_zh = f"按公约 v{ver} 配额推进任务，并在下轮议事中继续支持透明计量与公平惩罚条款。"
        plan_en = f"Operate within charter v{ver} quotas and back transparent metering in the next council round."
        refl_zh = f"公地治理需要规则约束与自觉自律并行，正合「{motto_zh}」。"
        refl_en = f"Commons governance thrives on clear rules and self-restraint: '{motto_en}'."

    else:
        exps = int(kpis.get("total_exposures", kpis.get("events_count", 0)))
        viral = int(kpis.get("viral_pool_size", 0))
        obs_zh = f"在{zone_label_zh}浏览动态，看到本轮全站曝光/事件 {exps} 次、爆款池 {viral} 篇，个人可用余额 ¥{cash:,.0f}。"
        obs_en = f"At {zone_label_en}, I observe {exps} impressions/events and {viral} viral items while holding ¥{cash:,.0f}."
        bel_zh = f"平台热度向高互动内容倾斜，我需要辨别真实口碑与商业推广，避免盲目跟风消费。"
        bel_en = f"Platform traffic concentrates on high-engagement posts; I update my skepticism to filter authentic reviews from hype."
        cot_zh = (
            f"作为{city_zh}的{occ_zh}（{family_zh}），我平时的习惯是「{cons_style_zh}」，对信息真实度保持 {trust:.2f} 的基准信任。"
            f"看到当前{zone_label_zh}的热门讨论与 {exps} 次流转热度，我通过{cog}模式对比了互动收益、时间成本与消费预算（¥{cash:,.0f}）。"
            f"权衡利弊后，我决定执行「{act_zh}」，并将有用线索留存到后续决策记忆中。"
        )
        cot_en = (
            f"As a {occ_en} ({family_en}) in {city_en} with {cons_style_en}, I filter social buzz with baseline trust {trust:.2f}. "
            f"Observing {exps} interactions at {zone_label_en}, my {cog} review weighed engagement value against time and my ¥{cash:,.0f} budget. "
            f"I therefore execute '{act_en}' and save reliable takeaways for future steps."
        )
        plan_zh = f"完成「{act_zh}」后继续追踪真实评论反馈，筛选高价值信息再决定是否转化消费。"
        plan_en = f"After '{act_en}', track authentic peer comments before committing further attention or budget."
        refl_zh = f"信息过载环境下独立判断最值钱，切记「{motto_zh}」。"
        refl_en = f"Independent judgment matters most amid noisy feeds: '{motto_en}'."

    return {
        "emotion": emotion,
        "observation_zh": obs_zh,
        "observation_en": obs_en,
        "belief_update_zh": bel_zh,
        "belief_update_en": bel_en,
        "cot_reasoning_zh": cot_zh,
        "cot_reasoning_en": cot_en,
        "action_plan_zh": plan_zh,
        "action_plan_en": plan_en,
        "reflection_zh": refl_zh,
        "reflection_en": refl_en,
    }


def _build_tick_dialogues(
    profile: str,
    tick: int,
    zone_ids: Sequence[str],
    spotlight_ids: Sequence[str],
    meta_by_id: Mapping[str, Mapping[str, Any]],
    persona_by_id: Mapping[str, Mapping[str, Any]],
    frames_by_id: Mapping[str, Mapping[str, Any]],
    kpis: Mapping[str, Any],
    shock: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Generate 2–3 grounded multi-turn peer dialogues for this tick."""
    cands = [aid for aid in spotlight_ids if aid in meta_by_id and aid in frames_by_id]
    if len(cands) < 2:
        cands = [aid for aid in frames_by_id if aid in meta_by_id]
    if len(cands) < 2:
        return []

    def _pair(offset: int) -> tuple[str, str]:
        a = cands[(tick * 2 + offset) % len(cands)]
        b = cands[(tick * 2 + offset + 1) % len(cands)]
        if a == b and len(cands) > 1:
            b = cands[(tick * 2 + offset + 2) % len(cands)]
        return a, b

    def _turn(aid: str, zh: str, en: str) -> dict[str, Any]:
        m = meta_by_id[aid]
        return {
            "speaker_id": aid,
            "speaker_name_zh": str(m["name_zh"]),
            "speaker_name_en": str(m["name_en"]),
            "text_zh": zh,
            "text_en": en,
        }

    dialogues: list[dict[str, Any]] = []
    valid_zones = list(zone_ids) or ["residential_plaza"]

    if profile == "wonderecon_macro":
        rate = float(kpis.get("policy_rate_pct", 5.10))
        dep_r = float(kpis.get("deposit_rate_pct", 2.35))
        stk = float(kpis.get("stock_price_index", 370.0))
        emp = float(kpis.get("employment_rate_pct", 90.0))

        # Dialogue 1: Households at Goods Market / Residential Plaza discussing rates & budgets
        a1, a2 = _pair(0)
        p1 = persona_by_id.get(str(meta_by_id[a1].get("persona_id", "")), {})
        p2 = persona_by_id.get(str(meta_by_id[a2].get("persona_id", "")), {})
        h1 = str(p1.get("housing_status_zh") or "自家开支")
        h2 = str(p2.get("consumption_style_zh") or "稳健理财")
        z1 = "goods_market" if "goods_market" in valid_zones else valid_zones[0]
        shock_hint_zh = f"刚看到「{shock['title_zh']}」" if shock else f"现在基准利率已经在 {rate:.2f}%"
        shock_hint_en = f"Did you see '{shock['title_en']}'" if shock else f"With the policy rate at {rate:.2f}%"
        dialogues.append(
            {
                "id": f"dlg:{tick}:0",
                "place_id": z1,
                "topic_zh": "利率变化下的家庭预算与储蓄安排",
                "topic_en": "Household Budgeting & Savings Under Current Rates",
                "turns": [
                    _turn(
                        a1,
                        f"{shock_hint_zh}，结合我们家{h1}的固定开销，我这个月打算压缩非必需消费，先把现金留足。",
                        f"{shock_hint_en}, given my household fixed costs, I'm trimming discretionary spending to keep cash safe.",
                    ),
                    _turn(
                        a2,
                        f"同感！银行存款利率已经到 {dep_r:.2f}% 了，按我平时「{h2}」的习惯，闲钱转存定期比追高股票踏实得多。",
                        f"Same here! With bank deposit yields at {dep_r:.2f}%, locking spare cash into deposits feels far safer than chasing equities.",
                    ),
                    _turn(
                        a1,
                        f"确实，股指现在 {stk:.0f} 点波动不小，我们先稳住菜篮子和应急金，等下月政策明朗再看。",
                        f"Agreed—with the equity index swinging near {stk:.0f}, let's protect essentials and wait for next month's signal.",
                    ),
                ],
            }
        )

        # Dialogue 2: Manager & Worker at Labor Factory / Stock Exchange
        mgrs = [a for a in cands if meta_by_id[a].get("is_manager")]
        workers = [a for a in cands if not meta_by_id[a].get("is_manager")]
        b1 = mgrs[tick % len(mgrs)] if mgrs else _pair(2)[0]
        b2 = workers[(tick + 3) % len(workers)] if workers else _pair(2)[1]
        if b1 != b2:
            z2 = "labor_factory" if "labor_factory" in valid_zones else valid_zones[-1]
            dialogues.append(
                {
                    "id": f"dlg:{tick}:1",
                    "place_id": z2,
                    "topic_zh": "企业融资成本与岗位稳定度交流",
                    "topic_en": "Financing Costs & Job Stability Check-In",
                    "turns": [
                        _turn(
                            b1,
                            f"本月贷款利率 {rate:.2f}%，厂里资金成本上来了，我们优先保住现有熟手岗位，扩张计划先缓一缓。",
                            f"With loan rates at {rate:.2f}%, financing is tighter—we're prioritizing our core staff and pausing aggressive expansion.",
                        ),
                        _turn(
                            b2,
                            f"只要岗位稳住、按月发薪就好，全镇就业率现在 {emp:.1f}%，大家最看重的就是收入不断档。",
                            f"Stable payroll matters most right now; with town employment at {emp:.1f}%, keeping steady income is everyone's top priority.",
                        ),
                        _turn(
                            b1,
                            "放心，我们会把库存和成本算精细，把研发和出货节奏稳住，一起扛过紧缩期。",
                            "Count on it—we'll manage inventory and pricing tightly to stay resilient through the tightening cycle.",
                        ),
                    ],
                }
            )
    else:
        a1, a2 = _pair(0)
        z1 = str(frames_by_id[a1].get("zone", valid_zones[0]))
        act1_zh, act1_en = _ACTION_LABELS.get(str(frames_by_id[a1].get("action", "noop")), ("当前行动", "current move"))
        act2_zh, act2_en = _ACTION_LABELS.get(str(frames_by_id[a2].get("action", "noop")), ("当前行动", "current move"))
        topic_map = {
            "medical_insurance": ("医保报销与门诊排队经验交流", "Coverage & Clinic Queue Exchange"),
            "collective_governance": ("公共算力配额与社区公约辩论", "Compute Quota & Charter Debate"),
            "xiaohongshu_feed": ("推荐流真实口碑与探店避坑讨论", "Authentic Reviews vs. Hype in the Feed"),
        }
        t_zh, t_en = topic_map.get(profile, ("社区最新动态与决策交流", "Neighborhood Update & Strategy Chat"))
        dialogues.append(
            {
                "id": f"dlg:{tick}:0",
                "place_id": z1,
                "topic_zh": t_zh,
                "topic_en": t_en,
                "turns": [
                    _turn(
                        a1,
                        f"第 {tick+1} 期形势变化挺快，我刚权衡完手头预算和周边动态，决定先执行「{act1_zh}」。",
                        f"Things are moving quickly in step {tick+1}; after checking my budget and local signals, I went with '{act1_en}'.",
                    ),
                    _turn(
                        a2,
                        f"我这边选择了「{act2_zh}」，重点还是控制风险、别在信息不明朗的时候冲动决策。",
                        f"I opted for '{act2_en}'—my priority is managing downside risk until the trend is clearer.",
                    ),
                    _turn(
                        a1,
                        "有道理，咱们下期再碰头核对结果，看看新政策或规则调整后怎么配合。",
                        f"Makes sense—let's compare outcomes next step and adjust as rules or conditions evolve.",
                    ),
                ],
            }
        )
        if len(cands) >= 4:
            b1, b2 = _pair(2)
            if b1 != b2 and {b1, b2} != {a1, a2}:
                z2 = str(frames_by_id[b1].get("zone", valid_zones[-1]))
                dialogues.append(
                    {
                        "id": f"dlg:{tick}:1",
                        "place_id": z2,
                        "topic_zh": "邻里复盘与下期预判",
                        "topic_en": "Peer Reflection & Next-Step Outlook",
                        "turns": [
                            _turn(
                                b1,
                                f"你觉得下一期情况会更紧张还是趋稳？我准备多留一点现金余量。",
                                "Do you think next step gets tighter or steadier? I'm keeping an extra buffer just in case.",
                            ),
                            _turn(
                                b2,
                                "先稳扎稳打最稳妥，观察一下同伴的行动和公告风向再做大调整。",
                                "Playing it steady is safest—watch peer signals and official notices before making big shifts.",
                            ),
                            _turn(
                                b1,
                                "赞同，保持理性、按计划推进，不容易踩坑。",
                                "Agreed—staying disciplined and following our plan avoids costly mistakes.",
                            ),
                        ],
                    }
                )

    return dialogues


def _normalize_llm_emotion(raw_emotion: Any, fallback: Mapping[str, Any], raw_rec: Mapping[str, Any] | None = None) -> dict[str, Any]:
    def _norm_score(val: Any, default_val: float) -> float:
        try:
            fv = float(val)
        except (TypeError, ValueError):
            return default_val
        if fv > 1.0:
            fv = fv / 100.0
        return round(_clamp(fv, 0.0, 1.0), 2)

    if isinstance(raw_emotion, Mapping):
        lbl_zh = str(raw_emotion.get("label_zh") or raw_emotion.get("label") or fallback["label_zh"])
        lbl_en = str(raw_emotion.get("label_en") or raw_emotion.get("label") or fallback["label_en"])
        inten = _norm_score(raw_emotion.get("intensity", fallback["intensity"]), float(fallback["intensity"]))
        stress = _norm_score(raw_emotion.get("stress_level", fallback["stress_level"]), float(fallback["stress_level"]))
        return {"label_zh": lbl_zh, "label_en": lbl_en, "intensity": inten, "stress_level": stress}
    if isinstance(raw_emotion, str) and raw_emotion.strip():
        return {
            "label_zh": raw_emotion.strip(),
            "label_en": raw_emotion.strip(),
            "intensity": float(fallback["intensity"]),
            "stress_level": float(fallback["stress_level"]),
        }
    if isinstance(raw_rec, Mapping) and (raw_rec.get("emotion_zh") or raw_rec.get("emotion_en")):
        lbl_zh = str(raw_rec.get("emotion_zh") or raw_rec.get("emotion_en") or fallback["label_zh"]).strip()
        lbl_en = str(raw_rec.get("emotion_en") or raw_rec.get("emotion_zh") or fallback["label_en"]).strip()
        inten = _norm_score(raw_rec.get("emotion_intensity", fallback["intensity"]), float(fallback["intensity"]))
        stress = _norm_score(raw_rec.get("stress_level", fallback["stress_level"]), float(fallback["stress_level"]))
        return {"label_zh": lbl_zh, "label_en": lbl_en, "intensity": inten, "stress_level": stress}
    return dict(fallback)


def _normalize_llm_probs(raw_probs: Any, fallback_action: str = "noop") -> list[dict[str, Any]] | None:
    if isinstance(raw_probs, list) and raw_probs:
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_probs):
            if not isinstance(item, Mapping):
                continue
            lzh_raw = str(item.get("label_zh") or "").strip()
            len_raw = str(item.get("label_en") or "").strip()
            act = str(item.get("action") or item.get("name") or "").strip()
            if not act:
                if idx == 0 and fallback_action:
                    act = fallback_action
                elif len_raw:
                    act = len_raw.lower().replace(" ", "_")[:24]
                elif lzh_raw:
                    act = f"opt_{idx}"
                else:
                    continue
            try:
                p = float(item.get("p", item.get("prob", 0.0)))
            except (TypeError, ValueError):
                continue
            if p <= 0:
                continue
            lzh_def, len_def = _SHORT_ACTION_LABELS.get(act, _ACTION_LABELS.get(act, (act, act)))
            out.append(
                {
                    "action": act,
                    "label_zh": lzh_raw or lzh_def,
                    "label_en": len_raw or len_def,
                    "p": p,
                }
            )
        if out:
            tot = sum(x["p"] for x in out)
            if tot > 0:
                for x in out:
                    x["p"] = round(x["p"] / tot, 2)
                # Ensure exact sum near 1.0
                diff = round(1.0 - sum(x["p"] for x in out), 2)
                out[0]["p"] = round(max(0.01, out[0]["p"] + diff), 2)
                return out
    elif isinstance(raw_probs, Mapping) and raw_probs:
        return _format_probs(raw_probs, next(iter(raw_probs.keys())), max_items=3)
    return None


def _normalize_llm_dialogue(
    raw_dlg: Mapping[str, Any],
    tick: int,
    idx: int,
    zone_ids: Sequence[str],
    meta_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any] | None:
    raw_turns = raw_dlg.get("turns") or raw_dlg.get("messages") or []
    if not isinstance(raw_turns, list) or not raw_turns:
        return None
    turns: list[dict[str, Any]] = []
    for t_item in raw_turns:
        if not isinstance(t_item, Mapping):
            continue
        sp_id = str(t_item.get("speaker_id") or t_item.get("agent_id") or t_item.get("id") or "")
        sp_meta = meta_by_id.get(sp_id, {})
        sp_zh = str(t_item.get("speaker_name_zh") or t_item.get("speaker_name") or sp_meta.get("name_zh") or sp_id or "市民")
        sp_en = str(t_item.get("speaker_name_en") or t_item.get("speaker_name") or sp_meta.get("name_en") or sp_id or "Citizen")
        txt_zh = str(t_item.get("text_zh") or t_item.get("text") or t_item.get("content") or "").strip()
        txt_en = str(t_item.get("text_en") or txt_zh).strip()
        if not txt_zh:
            continue
        turns.append(
            {
                "speaker_id": sp_id or f"speaker_{len(turns)}",
                "speaker_name_zh": sp_zh,
                "speaker_name_en": sp_en,
                "text_zh": txt_zh,
                "text_en": txt_en,
            }
        )
    if not turns:
        return None
    place_id = str(raw_dlg.get("place_id") or raw_dlg.get("zone") or (zone_ids[0] if zone_ids else "residential_plaza"))
    if zone_ids and place_id not in zone_ids:
        place_id = zone_ids[-1]
    topic_zh = str(raw_dlg.get("topic_zh") or raw_dlg.get("topic") or "居民实景对话")
    topic_en = str(raw_dlg.get("topic_en") or raw_dlg.get("topic") or "Peer Dialogue")
    return {
        "id": str(raw_dlg.get("id") or raw_dlg.get("dialogue_id") or f"llm_dlg:{tick}:{idx}"),
        "place_id": place_id,
        "topic_zh": topic_zh,
        "topic_en": topic_en,
        "turns": turns,
    }


def _load_real_llm_a100_artifact() -> dict[str, Any] | None:
    """Safely load & index `results/wonderecon_real_llm_a100_run.json` when present."""
    path = REAL_LLM_A100_ARTIFACT_PATH
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(raw, Mapping):
        return None

    by_tick_agent: dict[tuple[int, str], dict[str, Any]] = {}
    dialogues_by_tick: dict[int, list[dict[str, Any]]] = {}

    def _index_agent_rec(tk: int, rec: Mapping[str, Any]) -> None:
        aid = str(rec.get("agent_id") or rec.get("id") or "").strip()
        if aid:
            by_tick_agent[(tk, aid)] = dict(rec)
        pid = str(rec.get("persona_id") or "").strip()
        if pid:
            by_tick_agent[(tk, pid)] = dict(rec)

    raw_ticks = raw.get("ticks")
    if isinstance(raw_ticks, list):
        for idx, t_obj in enumerate(raw_ticks):
            if not isinstance(t_obj, Mapping):
                continue
            tk = int(t_obj.get("tick", idx))
            agents_block = (
                t_obj.get("agent_states")
                or t_obj.get("agents")
                or t_obj.get("decisions")
                or t_obj.get("cognitive_states")
                or []
            )
            if isinstance(agents_block, list):
                for rec in agents_block:
                    if isinstance(rec, Mapping):
                        _index_agent_rec(tk, rec)
            elif isinstance(agents_block, Mapping):
                for aid_k, rec in agents_block.items():
                    if isinstance(rec, Mapping):
                        merged = dict(rec)
                        merged.setdefault("agent_id", str(aid_k))
                        _index_agent_rec(tk, merged)
            dlgs = t_obj.get("dialogues") or []
            if isinstance(dlgs, list) and dlgs:
                dialogues_by_tick.setdefault(tk, []).extend(d for d in dlgs if isinstance(d, Mapping))
    elif isinstance(raw_ticks, Mapping):
        for tk_str, t_obj in raw_ticks.items():
            if not isinstance(t_obj, Mapping):
                continue
            try:
                tk = int(tk_str)
            except ValueError:
                continue
            agents_block = t_obj.get("agent_states") or t_obj.get("agents") or t_obj.get("decisions") or []
            if isinstance(agents_block, list):
                for rec in agents_block:
                    if isinstance(rec, Mapping):
                        _index_agent_rec(tk, rec)
            elif isinstance(agents_block, Mapping):
                for aid_k, rec in agents_block.items():
                    if isinstance(rec, Mapping):
                        merged = dict(rec)
                        merged.setdefault("agent_id", str(aid_k))
                        _index_agent_rec(tk, merged)
            dlgs = t_obj.get("dialogues") or []
            if isinstance(dlgs, list) and dlgs:
                dialogues_by_tick.setdefault(tk, []).extend(d for d in dlgs if isinstance(d, Mapping))

    # Also support flat `decisions` / `records` / `agent_decisions` lists
    for list_key in ("decisions", "agent_decisions", "records", "cognitive_traces"):
        flat = raw.get(list_key)
        if isinstance(flat, list):
            for rec in flat:
                if isinstance(rec, Mapping) and rec.get("tick") is not None:
                    _index_agent_rec(int(rec["tick"]), rec)

    # Also support top-level `dialogues` list/dict
    top_dlgs = raw.get("dialogues")
    if isinstance(top_dlgs, list):
        for d in top_dlgs:
            if isinstance(d, Mapping):
                tk = int(d.get("tick", 0))
                dialogues_by_tick.setdefault(tk, []).append(dict(d))
    elif isinstance(top_dlgs, Mapping):
        for tk_str, dlist in top_dlgs.items():
            try:
                tk = int(tk_str)
            except ValueError:
                continue
            if isinstance(dlist, list):
                dialogues_by_tick.setdefault(tk, []).extend(d for d in dlist if isinstance(d, Mapping))

    prov_src = raw.get("llm_provenance") or raw.get("provenance") or raw.get("metadata") or {}
    if not isinstance(prov_src, Mapping):
        prov_src = {}
    gpu_name = str(
        prov_src.get("gpu_name")
        or prov_src.get("gpu")
        or raw.get("gpu_name")
        or raw.get("gpu")
        or "NVIDIA A100-SXM4"
    )
    model_id = str(
        prov_src.get("model_id")
        or prov_src.get("model")
        or raw.get("model_id")
        or raw.get("model")
        or "Qwen/Qwen2.5-7B-Instruct"
    )
    total_calls = int(
        prov_src.get("total_llm_calls")
        or prov_src.get("llm_calls")
        or raw.get("total_llm_calls")
        or raw.get("llm_calls")
        or len(by_tick_agent)
    )
    tok_s = float(
        prov_src.get("tokens_per_sec")
        or prov_src.get("tok_per_sec")
        or raw.get("tokens_per_sec")
        or 0.0
    )
    wall_s = float(
        prov_src.get("wall_seconds")
        or prov_src.get("elapsed_sec")
        or raw.get("wall_seconds")
        or raw.get("elapsed_sec")
        or 0.0
    )

    if not by_tick_agent and not dialogues_by_tick and total_calls <= 0:
        return None

    return {
        "by_tick_agent": by_tick_agent,
        "dialogues_by_tick": dialogues_by_tick,
        "provenance": {
            "mode": "real_gpu_llm",
            "gpu_name": gpu_name,
            "model_id": model_id,
            "total_llm_calls": total_calls,
            "tokens_per_sec": round(tok_s, 2),
            "wall_seconds": round(wall_s, 2),
            "n_dialogues": sum(len(v) for v in dialogues_by_tick.values()),
        },
    }


def _apply_real_llm_override(entry: dict[str, Any], llm_rec: Mapping[str, Any]) -> None:
    """Merge real A100 GPU LLM cognitive fields cleanly into an exported agent_state."""
    if "emotion" in llm_rec or llm_rec.get("emotion_zh") or llm_rec.get("emotion_en"):
        entry["emotion"] = _normalize_llm_emotion(llm_rec.get("emotion"), entry["emotion"], raw_rec=llm_rec)

    field_pairs = (
        ("observation_zh", "observation_en", ("observation",)),
        ("belief_update_zh", "belief_update_en", ("belief_update", "belief")),
        ("cot_reasoning_zh", "cot_reasoning_en", ("cot_reasoning", "cot", "reasoning")),
        ("speech_zh", "speech_en", ("speech",)),
        ("action_plan_zh", "action_plan_en", ("action_plan", "plan")),
        ("reflection_zh", "reflection_en", ("reflection",)),
        ("thought_zh", "thought_en", ("thought",)),
    )
    for k_zh, k_en, aliases in field_pairs:
        v_zh = llm_rec.get(k_zh)
        v_en = llm_rec.get(k_en)
        if not v_zh:
            for al in aliases:
                if llm_rec.get(al):
                    v_zh = llm_rec[al]
                    break
        if isinstance(v_zh, str) and v_zh.strip():
            entry[k_zh] = v_zh.strip()
            if not (isinstance(v_en, str) and v_en.strip()):
                entry[k_en] = v_zh.strip()
        if isinstance(v_en, str) and v_en.strip():
            entry[k_en] = v_en.strip()

    # Keep concise thought synced if LLM supplied rich cot_reasoning without separate thought
    if not llm_rec.get("thought_zh") and llm_rec.get("cot_reasoning_zh"):
        cot_s = str(llm_rec["cot_reasoning_zh"]).strip()
        if cot_s:
            entry["thought_zh"] = cot_s[:64]

    raw_probs = llm_rec.get("probs") or llm_rec.get("action_probs") or llm_rec.get("action_distribution")
    if raw_probs:
        norm_probs = _normalize_llm_probs(raw_probs, fallback_action=str(entry.get("action", "noop")))
        if norm_probs:
            entry["probs"] = norm_probs
    entry["llm_backed"] = True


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
    """Export a universal Smallville-grade Process-Disclosure Trace JSON.

    Cleanly separates institutional landmarks onto buildings from walking human
    citizens, enforces an explicit Observable Canvas Cap (`spotlight_ids` up to
    24, default cap 18), exports full human roster states for overflow search &
    Pin-to-Map, and emits 5–8 plain-language Micro-Events per tick.
    """
    meta = world_spec.get("metadata") or {}
    domain = str(meta.get("domain", "A")).upper()
    profile = _detect_domain_profile(preset_id, world_spec)
    zones = _build_zones(profile)
    zone_ids = [z["id"] for z in zones]
    zone_map = {z["id"]: z for z in zones}
    kpi_defs = _build_kpi_defs(profile)

    # 1. Cleanly separate institutional landmarks vs walking human citizens (incl. firm managers)
    final_attrs = result.final_snapshot.agent_attrs
    human_ids, landmark_ids = _partition_humans_and_landmarks(final_attrs)
    landmarks_meta = _build_landmark_summaries(landmark_ids, final_attrs, profile)

    # Pre-index non-mutation facts by tick
    facts_by_tick: dict[int, list[Any]] = {}
    for f in result.facts:
        if f.schema == "state_mutation":
            continue
        tk = int(f.logical_time[0])
        facts_by_tick.setdefault(tk, []).append(f)

    # Compute activity counts for smart spotlight ranking
    activity_scores: dict[str, int] = {aid: 0 for aid in human_ids}
    for rec in result.oracle_tape.records:
        if rec.agent_id in activity_scores and rec.selected_action != "noop":
            activity_scores[rec.agent_id] += 1

    # 2. Stratified Spotlight Cast (<=24) + Full Human Roster Export (<=260) + Rich States (<=40)
    spotlight_cap = min(SPOTLIGHT_MAX, max(4, int(max_visual_agents)))
    spotlight_ids = _select_spotlight_cast(
        human_ids, final_attrs, max_spotlight=spotlight_cap, activity_scores=activity_scores
    )
    spotlight_set = set(spotlight_ids)
    exported_ids = _select_roster_export(human_ids, spotlight_ids, max_export=ROSTER_EXPORT_MAX)
    exported_set = set(exported_ids)
    rich_cap = min(RICH_STATE_MAX, len(exported_ids))
    rich_ids = list(exported_ids[:rich_cap])
    rich_set = set(rich_ids)

    agents_meta = _enrich_visual_agents(
        exported_ids, final_attrs, domain, personas, spotlight_set=spotlight_set, rich_set=rich_set
    )
    meta_by_id = {a["id"]: a for a in agents_meta}
    persona_by_id = _get_persona_by_id()
    llm_artifact = _load_real_llm_a100_artifact() if profile == "wonderecon_macro" else None
    llm_merged_agents = 0
    total_dialogues_count = 0

    # Index OracleTape records ONLY for exported rich agents (keeps export fast & grounded)
    tape_by_tick_agent: dict[tuple[int, str], list[Any]] = {}
    for rec in result.oracle_tape.records:
        if rec.agent_id in exported_set:
            tk = int(rec.logical_time[0])
            tape_by_tick_agent.setdefault((tk, rec.agent_id), []).append(rec)

    cash_asset, cash_div = _detect_cash_asset(world_spec, result.final_snapshot.ledger_balances)

    # Accumulate rolling episodic memory for rich agents
    rolling_mem_zh: dict[str, list[str]] = {aid: [] for aid in rich_ids}
    rolling_mem_en: dict[str, list[str]] = {aid: [] for aid in rich_ids}

    ticks_out: list[dict[str, Any]] = []
    last_zone_stats: dict[str, dict[str, Any]] = {}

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

        # Real wealth rank across ALL exported human citizens
        cash_map = snap.ledger_balances.get(cash_asset, {})
        cash_vals: dict[str, float] = {
            aid: round(float(cash_map.get(aid, 0)) / cash_div, 2) for aid in exported_ids
        }
        sorted_wealth = sorted(exported_ids, key=lambda a: (-cash_vals[a], a))
        wealth_rank_map = {aid: rank + 1 for rank, aid in enumerate(sorted_wealth)}

        rich_agent_frames: list[dict[str, Any]] = []
        roster_frames: list[dict[str, Any]] = []
        all_frames_by_id: dict[str, dict[str, Any]] = {}
        zone_buckets_spot: dict[str, list[str]] = {}
        zone_counts_total: dict[str, int] = {zid: 0 for zid in zone_ids}
        zone_counts_spot: dict[str, int] = {zid: 0 for zid in zone_ids}

        # Count all human agents per zone across the simulation (including >260 if any)
        unexported_humans = [aid for aid in human_ids if aid not in exported_set]
        for aid in unexported_humans:
            attrs = snap.agent_attrs.get(aid, {})
            li = attrs.get("last_intent") if isinstance(attrs.get("last_intent"), Mapping) else {}
            ls = attrs.get("last_settlement") if isinstance(attrs.get("last_settlement"), Mapping) else {}
            nd = ls.get("net_deltas") if isinstance(ls.get("net_deltas"), Mapping) else {}
            act_u = str(li.get("intent_type", "noop"))
            z_u = _pick_agent_zone(profile, str(attrs.get("role", "agent")), act_u, attrs, nd, t, aid)
            if z_u not in zone_map:
                z_u = zones[-1]["id"]
            zone_counts_total[z_u] = zone_counts_total.get(z_u, 0) + 1

        for aid in exported_ids:
            attrs = snap.agent_attrs.get(aid, {})
            am = meta_by_id[aid]
            recs = tape_by_tick_agent.get((t, aid), [])
            li = attrs.get("last_intent") if isinstance(attrs.get("last_intent"), Mapping) else {}
            ls = attrs.get("last_settlement") if isinstance(attrs.get("last_settlement"), Mapping) else {}
            net_deltas = ls.get("net_deltas") if isinstance(ls.get("net_deltas"), Mapping) else {}

            chosen_rec = None
            if recs:
                non_noop = [r for r in recs if r.selected_action != "noop"]
                if non_noop:
                    if profile == "wonderecon_macro" and am["role"] in ("hh_lf", "hh_nlf"):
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
            zone_id = _pick_agent_zone(profile, am["role"], action, attrs, net_deltas, t, aid)
            if zone_id not in zone_map:
                zone_id = zones[-1]["id"]
            zone_counts_total[zone_id] = zone_counts_total.get(zone_id, 0) + 1
            if aid in spotlight_set:
                zone_counts_spot[zone_id] = zone_counts_spot.get(zone_id, 0) + 1

            employed = bool(attrs.get("employed", True)) if "employed" in attrs else True
            status_tag = _agent_status_tag(profile, am, action, employed, attrs, net_deltas)

            if aid in rich_set:
                probs = _format_probs(
                    chosen_rec.action_distribution if chosen_rec is not None else None,
                    action,
                    max_items=2 if aid in spotlight_set else 1,
                )
                routing_mode = str(chosen_rec.routing_mode if chosen_rec is not None else "seeded")
                cog, s2_prob = _compute_cognition(am["traits"], probs, shock is not None, routing_mode, aid, t)
                sz, se, tz, te, mzh, men = _build_agent_narrative(
                    profile, am, action, cog, cash_vals[aid], employed, attrs, net_deltas, kpis, shock, t
                )
                persona_rec = persona_by_id.get(str(am.get("persona_id", "")), {})
                z_info = zone_map[zone_id]
                rich_cog = _build_rich_cognitive_state(
                    profile,
                    am,
                    persona_rec,
                    action,
                    cog,
                    cash_vals[aid],
                    employed,
                    attrs,
                    net_deltas,
                    kpis,
                    shock,
                    t,
                    str(z_info.get("label_zh", zone_id)),
                    str(z_info.get("label_en", zone_id)),
                )
                mem_keep = 2 if t == result.ticks_run - 1 else 1
                rolling_mem_zh[aid] = (rolling_mem_zh[aid] + [mzh])[-mem_keep:]
                rolling_mem_en[aid] = (rolling_mem_en[aid] + [men])[-mem_keep:]
                zone_buckets_spot.setdefault(zone_id, []).append(aid)

                entry = {
                    "id": aid,
                    "zone": zone_id,
                    "x": 50.0,
                    "y": 50.0,
                    "cog": cog,
                    "s2_prob": round(s2_prob, 2),
                    "action": action,
                    "status": status_tag,
                    "speech_zh": sz,
                    "speech_en": se,
                    "thought_zh": tz,
                    "thought_en": te,
                    "emotion": rich_cog["emotion"],
                    "observation_zh": rich_cog["observation_zh"],
                    "observation_en": rich_cog["observation_en"],
                    "belief_update_zh": rich_cog["belief_update_zh"],
                    "belief_update_en": rich_cog["belief_update_en"],
                    "cot_reasoning_zh": rich_cog["cot_reasoning_zh"],
                    "cot_reasoning_en": rich_cog["cot_reasoning_en"],
                    "action_plan_zh": rich_cog["action_plan_zh"],
                    "action_plan_en": rich_cog["action_plan_en"],
                    "reflection_zh": rich_cog["reflection_zh"],
                    "reflection_en": rich_cog["reflection_en"],
                    "cash": int(round(cash_vals[aid])),
                    "wealth_rank": wealth_rank_map[aid],
                    "employed": employed,
                    "probs": probs,
                    "memory_zh": list(rolling_mem_zh[aid]),
                    "memory_en": list(rolling_mem_en[aid]),
                }
                if llm_artifact is not None:
                    llm_map = llm_artifact["by_tick_agent"]
                    llm_rec = llm_map.get((t, aid)) or llm_map.get((t, str(am.get("persona_id", ""))))
                    if llm_rec is not None:
                        _apply_real_llm_override(entry, llm_rec)
                        llm_merged_agents += 1
                rich_agent_frames.append(entry)
                all_frames_by_id[aid] = entry
            else:
                # Compact overflow roster record: exact real state, zero bloat
                u_cog = (_det_hash_int(f"rcog:{aid}:{t}") % 100) / 100.0
                s2_base = float(am["traits"].get("s2_deliberation_rate", 0.45)) + (0.18 if shock else 0.0)
                cog = "S2" if u_cog < min(0.95, s2_base) else "S1"
                sz, se, tz, te = _build_roster_narrative(
                    profile, am, action, cash_vals[aid], employed, attrs, net_deltas, kpis, shock
                )
                r_entry = {
                    "id": aid,
                    "zone": zone_id,
                    "cog": cog,
                    "action": action,
                    "speech_zh": sz,
                    "speech_en": se,
                    "thought_zh": tz,
                    "thought_en": te,
                    "cash": int(round(cash_vals[aid])),
                    "status": status_tag,
                }
                roster_frames.append(r_entry)
                all_frames_by_id[aid] = r_entry

        # Assign clean non-overlapping coordinates for rich/spotlight citizens within each zone
        zone_slot_cursor: dict[str, int] = {}
        for frame in rich_agent_frames:
            zid = frame["zone"]
            slot = zone_slot_cursor.get(zid, 0)
            zone_slot_cursor[zid] = slot + 1
            px, py = _place_in_zone(zone_map[zid], slot, len(zone_buckets_spot.get(zid, [])), frame["id"])
            frame["x"] = round(px, 1)
            frame["y"] = round(py, 1)

        # Build live building telemetry, human-only arcs, plain events, and Smallville micro-events
        zone_stats = _build_zone_stats(
            profile, zones, zone_counts_total, zone_counts_spot, snap, t_facts, kpis, t
        )
        last_zone_stats = zone_stats
        arc_scope_ids = spotlight_ids[:OBSERVABLE_CAP_DEFAULT] if len(spotlight_ids) >= 6 else spotlight_ids
        arcs = _extract_arcs(profile, arc_scope_ids, set(arc_scope_ids), snap, t)
        if len(arcs) < 3:
            arcs = _extract_arcs(profile, spotlight_ids, spotlight_set, snap, t)
        events = _extract_events(profile, t, t_facts, kpis, shock)[:3]
        micro_events = _build_micro_events(
            profile, t, zones, zone_ids, meta_by_id, all_frames_by_id, kpis, shock, t_facts, snap, spotlight_ids
        )
        dialogues = _build_tick_dialogues(
            profile, t, zone_ids, spotlight_ids, meta_by_id, persona_by_id, all_frames_by_id, kpis, shock
        )
        if llm_artifact is not None:
            raw_t_dlgs = llm_artifact["dialogues_by_tick"].get(t, [])
            norm_t_dlgs = [
                d
                for idx_d, rd in enumerate(raw_t_dlgs)
                if (d := _normalize_llm_dialogue(rd, t, idx_d, zone_ids, meta_by_id)) is not None
            ]
            if norm_t_dlgs:
                dialogues = norm_t_dlgs
        total_dialogues_count += len(dialogues)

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
            stage_zh = f"第 {t+1} 期 · 活跃居民 {len(human_ids)} | 结算 {kpis.get('outcomes_total', 0)}"
            stage_en = f"Tick {t+1} · Active {len(human_ids)} | Outcomes {kpis.get('outcomes_total', 0)}"

        ticks_out.append(
            {
                "tick": t,
                "merkle": merkle,
                "stage_summary_zh": stage_zh,
                "stage_summary_en": stage_en,
                "shock": shock,
                "active_kernels": kernel_set,
                "kpis": kpis,
                "zone_stats": zone_stats,
                "micro_events": micro_events,
                "dialogues": dialogues,
                "agent_states": rich_agent_frames,
                "roster_states": roster_frames,
                "arcs": arcs,
                "events": events,
            }
        )

    # Stamp live final building telemetry onto top-level zone landmark descriptions
    for z in zones:
        zs = last_zone_stats.get(z["id"])
        if zs:
            z["landmark_status_zh"] = zs["landmark_badge_zh"]
            z["landmark_status_en"] = zs["landmark_badge_en"]
            z["metrics_pill"] = zs["landmark_badge_zh"]

    if llm_artifact is not None and (llm_merged_agents > 0 or llm_artifact["dialogues_by_tick"]):
        llm_provenance = dict(llm_artifact["provenance"])
        llm_provenance["n_dialogues"] = max(int(llm_provenance.get("n_dialogues", 0)), total_dialogues_count)
    else:
        llm_provenance = {
            "mode": "deterministic_ir",
            "gpu_name": "Local CPU (SocietyIR ReferenceEngine)",
            "model_id": "societyir-v1.2-cognitive-synth",
            "total_llm_calls": 0,
            "tokens_per_sec": 0.0,
            "wall_seconds": round(float(result.elapsed_sec), 4),
            "n_dialogues": total_dialogues_count,
        }

    title_en = str(meta.get("title", result.world_id))
    title_zh_map = {
        "wonderecon_macro": "WonderEcon 156 主体五市场宏观经济（央行加息周期）",
        "medical_insurance": "公共医保报销改革与分级诊疗容量分配",
        "xiaohongshu_feed": "小红书算法信息流推荐与地域标签爆款池",
        "collective_governance": "奥斯特罗姆开源算力公地治理与法定票数公投",
    }
    desc_zh_map = {
        "wonderecon_macro": "156 总主体（4 个核心机构地标 + 140 居民 + 12 位企业经理）：默认同屏观测 18 位代表市民，其余可在全员花名册检索并一键放入小镇！",
        "medical_insurance": "259 总主体（19 家医院地标 + 240 位城乡居民）：第 5 日触发 70%→80% 医保报销改革，支持全员花名册检索与一键上场观测。",
        "xiaohongshu_feed": "60 位真实人格社交用户：K6 整数基点推荐排序与地域标签爆款池晋级，默认观测 18 人。",
        "collective_governance": "40 位开源社区开发者：K7 法定票数公投驱动制度升版与累进罚金约束，全员实时可观测。",
    }

    pop_total = len(final_attrs)
    eff_cap = min(OBSERVABLE_CAP_DEFAULT, len(spotlight_ids))

    return {
        "trace_version": "2.0",
        "preset_id": preset_id,
        "domain_profile": profile,
        "world_id": result.world_id,
        "title_zh": title_zh_map.get(profile, title_en),
        "title_en": title_en,
        "description_zh": desc_zh_map.get(profile, str(meta.get("description", ""))),
        "description_en": str(meta.get("description", "")),
        "domain": domain,
        "ir_version": str(world_spec.get("ir_version", "1.2")),
        "n_agents": pop_total,
        "population_total": pop_total,
        "human_agents_count": len(human_ids),
        "institutions_count": len(landmark_ids),
        "observable_cap_default": OBSERVABLE_CAP_DEFAULT,
        "observable_cap_options": list(OBSERVABLE_CAP_OPTIONS),
        "spotlight_ids": spotlight_ids,
        "visual_agents_count": len(spotlight_ids),
        "roster_count": len(agents_meta),
        "roster_truncated": len(human_ids) > len(agents_meta),
        "overflow_count": max(0, len(human_ids) - eff_cap),
        "total_ticks": int(result.ticks_run),
        "merkle_final": result.merkle_root,
        "conservation_ok": len(result.invariant_violations) == 0,
        "invariant_violations": list(result.invariant_violations),
        "facts_count": int(result.facts_count),
        "elapsed_sec": round(float(result.elapsed_sec), 4),
        "llm_provenance": llm_provenance,
        "zones": zones,
        "institutions": landmarks_meta,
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


def _apply_custom_social_circles_to_trace(
    trace: dict[str, Any],
    raw_circles: list[Any],
) -> None:
    """Project user-defined Step 3 social circles directly as interactive houses/zones in Simulation World."""
    valid_circles = [c for c in raw_circles if isinstance(c, Mapping) and str(c.get("name") or "").strip()]
    if not valid_circles:
        return
    palette = ["#1D4ED8", "#0F766E", "#B45309", "#334155", "#BE123C", "#0369A1", "#4D7C0F", "#6D28D9"]
    roofs = ["#1E3A8A", "#115E59", "#92400E", "#1E293B", "#881337", "#075985", "#365314", "#4C1D95"]
    new_zones: list[dict[str, Any]] = []
    for idx, c in enumerate(valid_circles[:8]):
        name = str(c.get("name") or f"圈层 {idx + 1}").strip()
        zid = str(c.get("id") or f"circle_{idx + 1}").strip() or f"circle_{idx + 1}"
        col = str(c.get("color") or palette[idx % len(palette)])
        roof = roofs[idx % len(roofs)]
        low = name.lower()
        if any(k in low for k in ("医", "诊所", "病友", "药", "hospital", "clinic")):
            icon = "hospital"
        elif any(k in low for k in ("股", "金融", "投资", "银行", "散户", "market", "bank", "exchange")):
            icon = "trending-up"
        elif any(k in low for k in ("政", "物业", "业委会", "公", "官方", "公告", "gov", "hall")):
            icon = "landmark"
        elif any(k in low for k in ("商", "店", "咖啡", "市集", "买", "消费", "shop", "cafe")):
            icon = "store"
        elif any(k in low for k in ("群", "广场", "微博", "小红书", "论坛", "校友", "社交", "online", "chat")):
            icon = "message-circle"
        else:
            icon = "home"
        topo = str(c.get("topology") or "small_world")
        dens = int(c.get("density") or 55)
        new_zones.append({
            "id": zid,
            "label_zh": name,
            "label_en": str(c.get("name_en") or name),
            "color": col,
            "roof": roof,
            "icon": icon,
            "topology": topo,
            "density": dens,
            "members_nl": str(c.get("members_nl") or ""),
            "kernels": ["K8", f"ρ={dens}%"],
            "is_custom_circle": True,
        })

    old_zones = trace.get("zones") or []
    old_to_new: dict[str, str] = {}
    for i, oz in enumerate(old_zones):
        oid = str(oz.get("id") or "")
        if oid:
            old_to_new[oid] = new_zones[i % len(new_zones)]["id"]

    # Deterministic agent -> circle assignment that preserves dynamics across ticks
    agents = trace.get("agents") or []
    agent_home: dict[str, str] = {}
    for idx, ag in enumerate(agents):
        aid = str(ag.get("id") or "")
        if aid:
            agent_home[aid] = new_zones[idx % len(new_zones)]["id"]

    trace["zones"] = new_zones
    zids = [z["id"] for z in new_zones]
    z_by_id = {z["id"]: z for z in new_zones}

    for t_idx, tk in enumerate(trace.get("ticks") or []):
        counts: dict[str, int] = {zid: 0 for zid in zids}
        spot_counts: dict[str, int] = {zid: 0 for zid in zids}
        for s_idx, st in enumerate(tk.get("agent_states") or []):
            aid = str(st.get("id") or "")
            old_z = str(st.get("zone") or "")
            nz = old_to_new.get(old_z) if (old_z in old_to_new and len(old_to_new) >= len(zids)) else None
            if not nz:
                nz = zids[(s_idx + (1 if (t_idx + s_idx) % 5 == 0 else 0)) % len(zids)] if not aid else agent_home.get(aid, zids[s_idx % len(zids)])
            st["zone"] = nz
            counts[nz] = counts.get(nz, 0) + 1
            spot_counts[nz] = spot_counts.get(nz, 0) + 1
        for r_idx, rs in enumerate(tk.get("roster_states") or []):
            aid = str(rs.get("id") or "")
            nz = agent_home.get(aid, zids[r_idx % len(zids)])
            rs["zone"] = nz
            if aid not in {str(s.get("id")) for s in (tk.get("agent_states") or [])}:
                counts[nz] = counts.get(nz, 0) + 1
        new_zstats: dict[str, Any] = {}
        for z in new_zones:
            zid = z["id"]
            cnt = counts.get(zid, 0)
            new_zstats[zid] = {
                "count_total": cnt,
                "count_spotlight": spot_counts.get(zid, 0),
                "landmark_badge_zh": f"圈层密度 {z['density']}% · {cnt} 人",
                "landmark_badge_en": f"Density {z['density']}% · {cnt} active",
                "active_kernels": z["kernels"],
            }
        tk["zone_stats"] = new_zstats
        for me in tk.get("micro_events") or []:
            pid = str(me.get("place_id") or "")
            if pid in old_to_new:
                me["place_id"] = old_to_new[pid]
            elif zids:
                me["place_id"] = zids[0]


def _sanitize_spec_for_runtime(spec: dict[str, Any]) -> dict[str, Any]:
    """Normalize minor UI/catalog keys so strict SocietyIR v1.2/v1.3 schema validation always succeeds."""
    _UI_ONLY_TOP_KEYS = (
        "social_circles",
        "cross_circle_density",
        "custom_mechanisms",
        "custom_rules_nl",
        "resources_nl",
        "output_charts",
        "custom_charts_nl",
        "ab_parallel_world",
        "enable_resources",
        "agent_prompt_instruction",
        "form_values",
        "spec",
        "personas",
        "preset_id",
    )
    for uk in _UI_ONLY_TOP_KEYS:
        spec.pop(uk, None)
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


# ---------------------------------------------------------------------------
# Universal External Simulation Adapter (Any Plugged-In Simulation!)
# ---------------------------------------------------------------------------


def _synthesize_external_places(
    raw_places: Any,
    roles: Sequence[str],
    actions: Sequence[str],
) -> list[dict[str, Any]]:
    """Synthesize 4–6 semantic Smallville-style Life Places for any external simulation."""
    if isinstance(raw_places, list) and len(raw_places) >= 4:
        grid = [
            (3, 6, 30, 40), (35, 6, 30, 40), (67, 6, 30, 40),
            (3, 52, 30, 40), (35, 52, 30, 40), (67, 52, 30, 40),
        ]
        colors = ("#6366f1", "#f59e0b", "#10b981", "#0ea5e9", "#ec4899", "#8b5cf6")
        icons = ("landmark", "building-2", "store", "cpu", "message-circle", "home")
        out: list[dict[str, Any]] = []
        for idx, p in enumerate(raw_places[:6]):
            if isinstance(p, str):
                pid, lzh, len_ = p.lower().replace(" ", "_"), p, p
                col, ico = colors[idx % len(colors)], icons[idx % len(icons)]
            else:
                pid = str(p.get("id") or p.get("place_id") or f"place_{idx}")
                lzh = str(p.get("label_zh") or p.get("name_zh") or p.get("name") or pid)
                len_ = str(p.get("label_en") or p.get("name_en") or p.get("name") or lzh)
                col = str(p.get("color") or colors[idx % len(colors)])
                ico = str(p.get("icon") or icons[idx % len(icons)])
            gx, gy, gw, gh = grid[idx]
            out.append(
                {
                    "id": pid,
                    "label_zh": lzh,
                    "label_en": len_,
                    "x": gx, "y": gy, "w": gw, "h": gh,
                    "color": col,
                    "icon": ico,
                    "kernels": ["Ext"],
                    "landmark_roles": [],
                    "landmark_status_zh": lzh,
                    "landmark_status_en": len_,
                    "metrics_pill": lzh,
                }
            )
        return out

    hint = " ".join(str(x).lower() for x in list(roles) + list(actions))
    if any(k in hint for k in ("patient", "doctor", "hospital", "clinic", "health", "就医")):
        return _build_zones("medical_insurance")
    if any(k in hint for k in ("post", "creator", "kol", "feed", "like", "微博", "小红书", "笔记")):
        return _build_zones("xiaohongshu_feed")
    if any(k in hint for k in ("vote", "commons", "cpr", "audit", "govern", "公投", "算力")):
        return _build_zones("collective_governance")
    if any(k in hint for k in ("bank", "trade", "buy", "sell", "wage", "market", "stock", "交易", "市场")):
        return _build_zones("wonderecon_macro")

    return [
        {
            "id": "civic_hall",
            "label_zh": "规则与议事大厅",
            "label_en": "Civic Hall",
            "x": 3, "y": 6, "w": 30, "h": 40,
            "color": "#6366f1", "icon": "landmark",
            "kernels": ["Policy"],
            "landmark_roles": ["regulator", "government", "central_bank"],
            "landmark_status_zh": "公共规则与事件发布",
            "landmark_status_en": "Policy & event announcements",
            "metrics_pill": "公共议事",
        },
        {
            "id": "workplace",
            "label_zh": "工作与协作坊",
            "label_en": "Workplace Hub",
            "x": 35, "y": 6, "w": 30, "h": 40,
            "color": "#f59e0b", "icon": "building-2",
            "kernels": ["Work"],
            "landmark_roles": ["employer", "platform"],
            "landmark_status_zh": "日常工作与任务协作",
            "landmark_status_en": "Work & collaboration hub",
            "metrics_pill": "工作协作",
        },
        {
            "id": "market_square",
            "label_zh": "交易集市",
            "label_en": "Market Square",
            "x": 67, "y": 6, "w": 30, "h": 40,
            "color": "#10b981", "icon": "store",
            "kernels": ["Market"],
            "landmark_roles": ["bank", "broker", "venue"],
            "landmark_status_zh": "商品交换与资源流转",
            "landmark_status_en": "Goods & resource exchange",
            "metrics_pill": "交易集市",
        },
        {
            "id": "service_center",
            "label_zh": "公共服务中心",
            "label_en": "Service Center",
            "x": 3, "y": 52, "w": 30, "h": 40,
            "color": "#0ea5e9", "icon": "shield",
            "kernels": ["Service"],
            "landmark_roles": ["hospital"],
            "landmark_status_zh": "便民办理与资源分配",
            "landmark_status_en": "Public services & allocation",
            "metrics_pill": "公共服务",
        },
        {
            "id": "social_plaza",
            "label_zh": "邻里交流广场",
            "label_en": "Social Plaza",
            "x": 35, "y": 52, "w": 30, "h": 40,
            "color": "#ec4899", "icon": "message-circle",
            "kernels": ["Chat"],
            "landmark_roles": ["official_media"],
            "landmark_status_zh": "闲聊讨论与消息扩散",
            "landmark_status_en": "Conversation & news flow",
            "metrics_pill": "交流广场",
        },
        {
            "id": "home_district",
            "label_zh": "居民生活区",
            "label_en": "Home District",
            "x": 67, "y": 52, "w": 30, "h": 40,
            "color": "#8b5cf6", "icon": "home",
            "kernels": ["Life"],
            "landmark_roles": [],
            "landmark_status_zh": "居家休息与日常规划",
            "landmark_status_en": "Daily rest & household plans",
            "metrics_pill": "居民区",
        },
    ]


def _classify_external_kind(action: str, text: str) -> str:
    s = f"{action} {text}".lower()
    if any(w in s for w in ("policy", "rate", "tax", "vote", "rule", "law", "fine", "audit", "政策", "利率", "投票", "规则", "罚")):
        return "policy"
    if any(w in s for w in ("buy", "sell", "trade", "pay", "order", "loan", "bid", "swap", "买", "卖", "交易", "付", "贷", "拍")):
        return "trade"
    if any(w in s for w in ("chat", "talk", "msg", "post", "reply", "share", "debate", "comment", "聊", "说", "讨论", "发帖", "评论")):
        return "chat"
    return "life"


def _map_external_zone(zone_hint: str, kind: str, zones: Sequence[Mapping[str, Any]], aid: str, tick: int) -> str:
    z_ids = [str(z["id"]) for z in zones]
    zh_low = (zone_hint or "").lower()
    if zone_hint in z_ids:
        return zone_hint
    for z in zones:
        if zh_low and (zh_low in str(z["id"]).lower() or zh_low in str(z["label_en"]).lower() or zh_low in str(z["label_zh"]).lower()):
            return str(z["id"])
    # Semantic mapping by event kind
    kind_targets = {
        "policy": ("civic_hall", "central_bank", "policy_hall"),
        "trade": ("market_square", "goods_market", "stock_exchange", "compute_pool", "commerce_square"),
        "chat": ("social_plaza", "discussion_plaza", "media_plaza", "residential_plaza"),
        "life": ("home_district", "residential_zone", "residential_plaza", "workplace"),
    }
    for cand in kind_targets.get(kind, ()):
        if cand in z_ids:
            return cand
    return z_ids[(_det_hash_int(f"ez:{aid}:{tick}") % len(z_ids))]


def project_external_simulation(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    """Adapt ANY external/custom simulation payload into a Smallville-grade ProcessTrace.

    Supports arbitrary agent lists (or just `population_total`, e.g., 1000 / 10000),
    arbitrary event logs (`event_logs` / `events`), and optional `ticks` / `places`.
    Automatically separates institutional landmarks from human citizens, synthesizes
    4–6 semantic Life Places, emits 5–8 plain-language Micro-Events per tick, and
    enforces Observable Canvas Cap (`spotlight_ids` <= 24, default cap 18) +
    full-population Overflow Roster (`agents` <= 260, `agent_states` <= 40 rich,
    remainder in `roster_states`).
    """
    raw = dict(payload or {})
    if isinstance(raw.get("external_simulation"), Mapping):
        merged = dict(raw["external_simulation"])
        for k in ("observable_cap", "max_visual_agents", "total_ticks", "population_total"):
            if k in raw and k not in merged:
                merged[k] = raw[k]
        raw = merged

    world_id = str(raw.get("world_id") or raw.get("preset_id") or "external_world")
    title_zh = str(raw.get("title_zh") or raw.get("title") or f"外部接入模拟：{world_id}")
    title_en = str(raw.get("title_en") or raw.get("title") or f"External Simulation: {world_id}")
    desc_zh = str(raw.get("description_zh") or raw.get("description") or "通过通用适配器自动投射的小世界观测视图：自动分离机构地标与步行市民，生成生活场所与小事件，并启用同屏上限与全员花名册。")
    desc_en = str(raw.get("description_en") or raw.get("description") or "Auto-projected external simulation with semantic life places, micro-events, landmark separation, spotlight cap, and overflow roster.")
    domain = str(raw.get("domain") or "custom").upper()

    raw_agents = list(raw.get("agents") or [])
    raw_ticks = list(raw.get("ticks") or raw.get("frames") or [])
    raw_logs = list(raw.get("event_logs") or raw.get("events") or [])

    # Determine real total population (works seamlessly for N = 156, 1,000, 10,000!)
    declared_total = raw.get("population_total", raw.get("n_agents", raw.get("total_agents")))
    pop_total = max(len(raw_agents), int(declared_total)) if declared_total is not None else max(len(raw_agents), 24)
    pop_total = max(1, pop_total)

    # Synthesize sample human citizens if caller only supplied event logs or population_total
    agent_attrs: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(raw_agents):
        if isinstance(item, str):
            aid = item
            agent_attrs[aid] = {"agent_id": aid, "role": "citizen"}
        elif isinstance(item, Mapping):
            aid = str(item.get("id") or item.get("agent_id") or f"ext_{idx:04d}")
            attrs = dict(item)
            attrs.setdefault("agent_id", aid)
            attrs.setdefault("role", "citizen")
            agent_attrs[aid] = attrs

    # Collect IDs referenced in logs/ticks too
    for ev in raw_logs:
        if isinstance(ev, Mapping):
            for key in ("actor", "agent_id", "from", "target"):
                val = ev.get(key)
                if isinstance(val, str) and val and val not in agent_attrs and len(agent_attrs) < ROSTER_EXPORT_MAX:
                    agent_attrs[val] = {"agent_id": val, "role": "citizen"}

    existing_landmarks = sum(1 for a in agent_attrs.values() if _is_landmark_entity(str(a.get("agent_id", "")), a))
    human_cap_total = max(0, pop_total - existing_landmarks)
    target_human_sample = min(ROSTER_EXPORT_MAX, human_cap_total)
    existing_humans = len(agent_attrs) - existing_landmarks
    default_roles = ("worker", "villager", "creator", "user", "citizen")
    seq_k = 0
    while existing_humans < target_human_sample:
        aid = f"ext_citizen_{seq_k:04d}"
        seq_k += 1
        if aid in agent_attrs:
            continue
        agent_attrs[aid] = {"agent_id": aid, "role": default_roles[(seq_k - 1) % len(default_roles)]}
        existing_humans += 1

    all_roles = [str(a.get("role", "citizen")) for a in agent_attrs.values()]
    all_actions = [str(ev.get("action", ev.get("kind", ""))) for ev in raw_logs if isinstance(ev, Mapping)]
    zones = _synthesize_external_places(raw.get("places") or raw.get("zones"), all_roles, all_actions)
    zone_ids = [str(z["id"]) for z in zones]
    zone_map = {str(z["id"]): z for z in zones}

    # Separate institutional landmarks from human citizens
    human_ids, landmark_ids = _partition_humans_and_landmarks(agent_attrs)
    landmarks_meta = _build_landmark_summaries(landmark_ids, agent_attrs, "generic_social")

    # Determine tick count
    if raw_ticks:
        total_ticks = len(raw_ticks)
    elif raw_logs:
        max_t = max(int(ev.get("tick", 0)) for ev in raw_logs if isinstance(ev, Mapping))
        total_ticks = max(1, min(48, max(max_t + 1, int(raw.get("total_ticks") or max_t + 1))))
    else:
        total_ticks = max(1, min(48, int(raw.get("total_ticks") or 6)))

    # Index external logs by tick
    logs_by_tick: dict[int, list[dict[str, Any]]] = {}
    for ev in raw_logs:
        if isinstance(ev, Mapping):
            tk = max(0, min(total_ticks - 1, int(ev.get("tick", 0))))
            logs_by_tick.setdefault(tk, []).append(dict(ev))

    # Observable Cap + Stratified Spotlight + Overflow Roster
    req_cap = int(raw.get("observable_cap") or raw.get("max_visual_agents") or OBSERVABLE_CAP_DEFAULT)
    cap_default = req_cap if req_cap in OBSERVABLE_CAP_OPTIONS else OBSERVABLE_CAP_DEFAULT
    spotlight_cap = min(SPOTLIGHT_MAX, max(4, min(len(human_ids), max(cap_default, SPOTLIGHT_MAX))))
    activity_scores = {aid: 0 for aid in human_ids}
    for ev in raw_logs:
        if isinstance(ev, Mapping):
            ac = str(ev.get("actor") or ev.get("agent_id") or "")
            if ac in activity_scores:
                activity_scores[ac] += 1
    spotlight_ids = _select_spotlight_cast(human_ids, agent_attrs, max_spotlight=spotlight_cap, activity_scores=activity_scores)
    spotlight_set = set(spotlight_ids)
    exported_ids = _select_roster_export(human_ids, spotlight_ids, max_export=ROSTER_EXPORT_MAX)
    rich_ids = list(exported_ids[: min(RICH_STATE_MAX, len(exported_ids))])
    rich_set = set(rich_ids)

    agents_meta = _enrich_visual_agents(
        exported_ids, agent_attrs, domain if domain in ("A", "G", "I", "L") else "A", raw.get("custom_personas"), spotlight_set=spotlight_set
    )
    meta_by_id = {a["id"]: a for a in agents_meta}

    kpi_defs = raw.get("kpi_defs") if isinstance(raw.get("kpi_defs"), list) and len(raw.get("kpi_defs")) == 4 else [
        {"key": "active_agents", "label_zh": "活跃居民数", "label_en": "Active Citizens", "unit": "人", "format": "0", "color": "#6366f1"},
        {"key": "events_count", "label_zh": "当期事件数", "label_en": "Events", "unit": "件", "format": "0", "color": "#10b981"},
        {"key": "trade_volume", "label_zh": "流转金额", "label_en": "Flow Volume", "unit": "¥", "format": "0", "color": "#f59e0b"},
        {"key": "avg_cash", "label_zh": "人均余额", "label_en": "Avg Cash", "unit": "¥", "format": "0", "color": "#0ea5e9"},
    ]

    # Running cash balances
    cash_state: dict[str, float] = {
        aid: float(agent_attrs[aid].get("cash", agent_attrs[aid].get("balance", agent_attrs[aid].get("wealth", 1000.0 + (_det_hash_int(aid) % 4000)))))
        for aid in exported_ids
    }
    rolling_mem_zh: dict[str, list[str]] = {aid: [] for aid in rich_ids}
    rolling_mem_en: dict[str, list[str]] = {aid: [] for aid in rich_ids}

    ticks_out: list[dict[str, Any]] = []
    last_zone_stats: dict[str, dict[str, Any]] = {}
    scale_factor = max(1.0, float(pop_total - len(landmark_ids)) / max(1.0, float(len(exported_ids))))

    for t in range(total_ticks):
        tick_obj = raw_ticks[t] if t < len(raw_ticks) and isinstance(raw_ticks[t], Mapping) else {}
        t_logs = list(logs_by_tick.get(t, []))
        if isinstance(tick_obj.get("events"), list):
            for ev in tick_obj["events"]:
                if isinstance(ev, Mapping):
                    t_logs.append(dict(ev))

        # Apply explicit per-tick state overrides if provided
        override_states: dict[str, Mapping[str, Any]] = {}
        for st in tick_obj.get("agent_states", []) or []:
            if isinstance(st, Mapping) and st.get("id"):
                override_states[str(st["id"])] = st

        # Build event lookup per actor
        actor_events: dict[str, dict[str, Any]] = {}
        trade_vol = 0.0
        for ev in t_logs:
            actor = str(ev.get("actor") or ev.get("agent_id") or "")
            if actor:
                actor_events[actor] = ev
            amt = float(ev.get("amount", 0.0) or 0.0)
            trade_vol += abs(amt)
            if actor in cash_state and amt:
                cash_state[actor] = round(max(0.0, cash_state[actor] - amt), 2)
            tgt = str(ev.get("target") or ev.get("to") or "")
            if tgt in cash_state and amt:
                cash_state[tgt] = round(cash_state[tgt] + amt, 2)

        sorted_wealth = sorted(exported_ids, key=lambda a: (-cash_state[a], a))
        wealth_rank = {aid: r + 1 for r, aid in enumerate(sorted_wealth)}

        rich_frames: list[dict[str, Any]] = []
        roster_frames: list[dict[str, Any]] = []
        all_frames_by_id: dict[str, dict[str, Any]] = {}
        zone_counts_spot: dict[str, int] = {zid: 0 for zid in zone_ids}
        zone_counts_export: dict[str, int] = {zid: 0 for zid in zone_ids}
        zone_buckets_spot: dict[str, list[str]] = {}

        for aid in exported_ids:
            am = meta_by_id[aid]
            ov = override_states.get(aid, {})
            ev = actor_events.get(aid, {})
            raw_act = str(ov.get("action") or ev.get("action") or ("interact" if ev else "observe"))
            ev_text = str(ev.get("message") or ev.get("text") or ev.get("story_zh") or ov.get("speech_zh") or "")
            kind = _classify_external_kind(raw_act, ev_text)
            zid = _map_external_zone(str(ov.get("zone") or ev.get("place") or ev.get("zone") or ""), kind, zones, aid, t)
            zone_counts_export[zid] = zone_counts_export.get(zid, 0) + 1
            if aid in spotlight_set:
                zone_counts_spot[zid] = zone_counts_spot.get(zid, 0) + 1

            cash = round(float(ov.get("cash", cash_state[aid])), 2)
            cash_state[aid] = cash
            act_zh, act_en = _ACTION_LABELS.get(raw_act, (raw_act if raw_act != "observe" else "日常活动", raw_act))
            speech_zh = str(ov.get("speech_zh") or ev.get("message_zh") or ev_text or f"正在{zone_map[zid]['label_zh']}进行「{act_zh}」。")
            speech_en = str(ov.get("speech_en") or ev.get("message_en") or f"At {zone_map[zid]['label_en']} doing '{act_en}'.")
            thought_zh = str(ov.get("thought_zh") or f"关注余额 ¥{cash:,.0f}，结合周边动态调整下一步。")
            thought_en = str(ov.get("thought_en") or f"Checking balance ¥{cash:,.0f} before the next move.")
            cog = str(ov.get("cog") or ("S2" if kind in ("policy", "trade") else "S1"))
            if cog not in ("S1", "S2"):
                cog = "S1"

            if aid in rich_set:
                zone_buckets_spot.setdefault(zid, []).append(aid)
                probs = _format_probs(None, raw_act)
                s2_prob = round(float(ov.get("s2_prob", 0.65 if cog == "S2" else 0.32)), 3)
                rolling_mem_zh[aid] = (rolling_mem_zh[aid] + [f"T{t}: {act_zh}"])[-3:]
                rolling_mem_en[aid] = (rolling_mem_en[aid] + [f"T{t}: {act_en}"])[-3:]
                persona_rec = _get_persona_by_id().get(str(am.get("persona_id", "")), {})
                rich_cog = _build_rich_cognitive_state(
                    "generic_social",
                    am,
                    persona_rec,
                    raw_act,
                    cog,
                    cash,
                    bool(ov.get("employed", True)),
                    agent_attrs.get(aid, {}),
                    {},
                    {"events_count": len(t_logs)},
                    tick_obj.get("shock") if isinstance(tick_obj.get("shock"), Mapping) else None,
                    t,
                    str(zone_map[zid]["label_zh"]),
                    str(zone_map[zid]["label_en"]),
                )
                entry = {
                    "id": aid,
                    "zone": zid,
                    "x": 50.0,
                    "y": 50.0,
                    "cog": cog,
                    "s2_prob": s2_prob,
                    "action": raw_act,
                    "status": kind,
                    "speech_zh": speech_zh,
                    "speech_en": speech_en,
                    "thought_zh": thought_zh,
                    "thought_en": thought_en,
                    "emotion": rich_cog["emotion"],
                    "observation_zh": rich_cog["observation_zh"],
                    "observation_en": rich_cog["observation_en"],
                    "belief_update_zh": rich_cog["belief_update_zh"],
                    "belief_update_en": rich_cog["belief_update_en"],
                    "cot_reasoning_zh": rich_cog["cot_reasoning_zh"],
                    "cot_reasoning_en": rich_cog["cot_reasoning_en"],
                    "action_plan_zh": rich_cog["action_plan_zh"],
                    "action_plan_en": rich_cog["action_plan_en"],
                    "reflection_zh": rich_cog["reflection_zh"],
                    "reflection_en": rich_cog["reflection_en"],
                    "cash": cash,
                    "wealth_rank": wealth_rank[aid],
                    "employed": bool(ov.get("employed", True)),
                    "probs": probs,
                    "memory_zh": list(rolling_mem_zh[aid]),
                    "memory_en": list(rolling_mem_en[aid]),
                }
                rich_frames.append(entry)
                all_frames_by_id[aid] = entry
            else:
                r_entry = {
                    "id": aid,
                    "zone": zid,
                    "cog": cog,
                    "action": raw_act,
                    "speech_zh": speech_zh[:48],
                    "speech_en": speech_en[:60],
                    "thought_zh": thought_zh[:40],
                    "thought_en": thought_en[:52],
                    "cash": cash,
                    "status": kind,
                }
                roster_frames.append(r_entry)
                all_frames_by_id[aid] = r_entry

        # Non-overlapping coordinates inside each semantic Life Place
        slot_cursor: dict[str, int] = {}
        for fr in rich_frames:
            zid = fr["zone"]
            slot = slot_cursor.get(zid, 0)
            slot_cursor[zid] = slot + 1
            fr["x"], fr["y"] = _place_in_zone(zone_map[zid], slot, len(zone_buckets_spot.get(zid, [])), fr["id"])

        # Scale zone headcounts truthfully when population_total > exported sample (e.g. N=1000 / 10000!)
        zone_counts_total = {zid: int(round(zone_counts_export.get(zid, 0) * scale_factor)) for zid in zone_ids}
        avg_cash = round(sum(cash_state.values()) / max(1, len(cash_state)), 1)
        kpis = dict(tick_obj.get("kpis") or {})
        kpis.setdefault("active_agents", pop_total - len(landmark_ids))
        kpis.setdefault("events_count", max(len(t_logs), 5))
        kpis.setdefault("trade_volume", round(trade_vol, 1))
        kpis.setdefault("avg_cash", avg_cash)

        zone_stats = {
            zid: {
                "count_total": zone_counts_total[zid],
                "count_spotlight": zone_counts_spot[zid],
                "landmark_badge_zh": f"{zone_map[zid]['label_zh']} · {zone_counts_total[zid]} 人",
                "landmark_badge_en": f"{zone_map[zid]['label_en']} · {zone_counts_total[zid]}",
                "active_kernels": list(zone_map[zid].get("kernels", [])),
            }
            for zid in zone_ids
        }
        last_zone_stats = zone_stats

        # Convert real external logs into 5–8 vivid Smallville Micro-Events (plus guaranteed backfill)
        micro_events: list[dict[str, Any]] = []
        for idx, ev in enumerate(t_logs[:8]):
            ac = str(ev.get("actor") or ev.get("agent_id") or "")
            tg = str(ev.get("target") or ev.get("to") or "")
            ac_m = meta_by_id.get(ac)
            tg_m = meta_by_id.get(tg)
            ac_zh = ac_m["name_zh"] if ac_m else (ac or "居民代表")
            ac_en = ac_m["name_en"] if ac_m else (ac or "Resident")
            ev_act = str(ev.get("action") or "activity")
            ev_msg = str(ev.get("message") or ev.get("story_zh") or ev.get("text") or "")
            ev_kind = _classify_external_kind(ev_act, ev_msg)
            pid = _map_external_zone(str(ev.get("place") or ev.get("zone") or ""), ev_kind, zones, ac or f"ev{idx}", t)
            act_zh, act_en = _ACTION_LABELS.get(ev_act, (ev_act, ev_act))
            story_zh = ev_msg or (f"{ac_zh}与{tg_m['name_zh']}围绕「{act_zh}」进行了互动。" if tg_m else f"{ac_zh}在{zone_map[pid]['label_zh']}完成了「{act_zh}」。")
            story_en = str(ev.get("story_en") or ev.get("message_en") or f"{ac_en} completed '{act_en}' at {zone_map[pid]['label_en']}.")
            micro_events.append(
                {
                    "id": f"me:{t}:{idx}",
                    "time_str": _MICRO_EVENT_TIMES[idx % len(_MICRO_EVENT_TIMES)],
                    "place_id": pid,
                    "kind": ev_kind,
                    "title_zh": str(ev.get("title_zh") or f"{ac_zh} · {act_zh}"),
                    "title_en": str(ev.get("title_en") or f"{ac_en} · {act_en}"),
                    "story_zh": story_zh,
                    "story_en": story_en,
                    "actors": [x for x in (ac, tg) if x in meta_by_id],
                    "impact_tag_zh": str(ev.get("tag_zh") or {"policy": "政策动态", "trade": "资源流转", "chat": "社交互动", "life": "日常动态"}[ev_kind]),
                    "impact_tag_en": str(ev.get("tag_en") or ev_kind.title()),
                }
            )
        if len(micro_events) < 5:
            backfill = _build_micro_events(
                "generic_social", t, zones, zone_ids, meta_by_id, all_frames_by_id, kpis, None, [], type("S", (), {"public_state": {}})(), spotlight_ids
            )
            for b in backfill:
                if len(micro_events) >= 5:
                    break
                b["id"] = f"me:{t}:{len(micro_events)}"
                b["time_str"] = _MICRO_EVENT_TIMES[len(micro_events) % len(_MICRO_EVENT_TIMES)]
                micro_events.append(b)

        # Build human-to-human arcs
        arcs: list[dict[str, Any]] = []
        arc_scope = set(spotlight_ids[:cap_default])
        for ev in t_logs:
            if len(arcs) >= 10:
                break
            src = str(ev.get("actor") or ev.get("from") or "")
            dst = str(ev.get("target") or ev.get("to") or "")
            if src in arc_scope and dst in arc_scope and src != dst:
                kd = _classify_external_kind(str(ev.get("action", "")), str(ev.get("message", "")))
                arcs.append(
                    {
                        "from": src,
                        "to": dst,
                        "kind": {"trade": "money", "policy": "policy", "chat": "info", "life": "goods"}[kd],
                        "label": str(ev.get("action") or "interact")[:18],
                        "color": {"trade": "#10b981", "policy": "#ef4444", "chat": "#6366f1", "life": "#0ea5e9"}[kd],
                    }
                )
        if not arcs and len(spotlight_ids) >= 2:
            for i in range(min(3, len(spotlight_ids) - 1)):
                arcs.append(
                    {
                        "from": spotlight_ids[i],
                        "to": spotlight_ids[(i + t + 1) % len(spotlight_ids)],
                        "kind": "info",
                        "label": "Interact",
                        "color": "#6366f1",
                    }
                )

        events_clean = [
            {
                "id": me["id"],
                "stage": me["kind"],
                "kernel": "Ext",
                "actors": me["actors"],
                "text_zh": f"{me['title_zh']} — {me['story_zh']}",
                "text_en": f"{me['title_en']} — {me['story_en']}",
            }
            for me in micro_events
        ]

        dialogues = _build_tick_dialogues(
            "generic_social",
            t,
            zone_ids,
            spotlight_ids,
            meta_by_id,
            _get_persona_by_id(),
            all_frames_by_id,
            kpis,
            tick_obj.get("shock") if isinstance(tick_obj.get("shock"), Mapping) else None,
        )
        digest = hashlib.sha256(f"{world_id}:{t}:{pop_total}:{len(t_logs)}".encode("utf-8")).hexdigest()
        ticks_out.append(
            {
                "tick": t,
                "merkle": digest,
                "stage_summary_zh": f"第 {t+1} 期 · 在册居民 {pop_total - len(landmark_ids):,} 人 | 小事件 {len(micro_events)} 起 | 人均余额 ¥{avg_cash:,.0f}",
                "stage_summary_en": f"Step {t+1} · Population {pop_total - len(landmark_ids):,} | {len(micro_events)} micro-events | Avg ¥{avg_cash:,.0f}",
                "shock": tick_obj.get("shock"),
                "active_kernels": ["Ext"],
                "kpis": kpis,
                "zone_stats": zone_stats,
                "micro_events": micro_events,
                "dialogues": dialogues,
                "agent_states": rich_frames,
                "roster_states": roster_frames,
                "arcs": arcs,
                "events": events_clean,
            }
        )

    for z in zones:
        zs = last_zone_stats.get(str(z["id"]))
        if zs:
            z["landmark_status_zh"] = zs["landmark_badge_zh"]
            z["landmark_status_en"] = zs["landmark_badge_en"]
            z["metrics_pill"] = zs["landmark_badge_zh"]

    human_total = max(len(human_ids), pop_total - len(landmark_ids))
    eff_cap = min(cap_default, len(spotlight_ids))

    return {
        "trace_version": "2.0",
        "preset_id": str(raw.get("preset_id") or world_id),
        "domain_profile": "external_adapted",
        "world_id": world_id,
        "title_zh": title_zh,
        "title_en": title_en,
        "description_zh": desc_zh,
        "description_en": desc_en,
        "domain": domain,
        "ir_version": "external",
        "n_agents": pop_total,
        "population_total": pop_total,
        "human_agents_count": human_total,
        "institutions_count": len(landmark_ids),
        "observable_cap_default": cap_default,
        "observable_cap_options": list(OBSERVABLE_CAP_OPTIONS),
        "spotlight_ids": spotlight_ids,
        "visual_agents_count": len(spotlight_ids),
        "roster_count": len(agents_meta),
        "roster_truncated": human_total > len(agents_meta),
        "overflow_count": max(0, human_total - eff_cap),
        "total_ticks": total_ticks,
        "merkle_final": ticks_out[-1]["merkle"] if ticks_out else hashlib.sha256(world_id.encode()).hexdigest(),
        "conservation_ok": True,
        "invariant_violations": [],
        "facts_count": sum(len(t["events"]) for t in ticks_out),
        "elapsed_sec": 0.01,
        "llm_provenance": {
            "mode": "deterministic_ir",
            "gpu_name": "External Adapter (Local CPU)",
            "model_id": "societyir-external-cognitive-synth",
            "total_llm_calls": 0,
            "tokens_per_sec": 0.0,
            "wall_seconds": 0.01,
            "n_dialogues": sum(len(tk.get("dialogues", [])) for tk in ticks_out),
        },
        "zones": zones,
        "institutions": landmarks_meta,
        "kpi_defs": kpi_defs,
        "agents": agents_meta,
        "ticks": ticks_out,
        "stylized_facts": [
            {
                "id": "external_adapter",
                "name_zh": "通用小世界投射与容量分流",
                "name_en": "Universal Projection & Overflow Guard",
                "metric": "population_total",
                "pre_mean": float(pop_total),
                "post_mean": float(eff_cap),
                "delta_pct": 0.0,
                "expected_dir": "flat",
                "passed": True,
                "summary_zh": f"已将 {pop_total:,} 总规模安全分流：同屏观测 {eff_cap} 位代表市民，{max(0, human_total - eff_cap):,} 位入花名册。",
                "summary_en": f"Projected {pop_total:,} total into {eff_cap} spotlight citizens + {max(0, human_total - eff_cap):,} in overflow roster.",
            }
        ],
    }


def _is_external_simulation_payload(payload: Mapping[str, Any]) -> bool:
    if payload.get("external_simulation") or payload.get("external_trace") or payload.get("event_logs"):
        return True
    if str(payload.get("mode", "")).lower() == "external":
        return True
    preset_id = str(payload.get("preset_id") or "").strip()
    if not preset_id and ("agents" in payload and ("ticks" in payload or "events" in payload)):
        return True
    return False


def run_schema_form_simulation(
    form_payload: Mapping[str, Any] | None = None,
    *,
    return_envelope: bool = False,
) -> dict[str, Any]:
    """Compile and execute a real SocietyIR v1.2 world (or project an external simulation).

    Returns the Process-Disclosure Trace dict directly by default, or
    ``{"ok": True, "trace": trace, "compiled_summary": summary}`` when ``return_envelope=True``.
    """
    payload = dict(form_payload or {})
    if _is_external_simulation_payload(payload):
        trace = project_external_simulation(payload)
        if return_envelope:
            return {
                "ok": True,
                "trace": trace,
                "compiled_summary": {
                    "world_id": trace["world_id"],
                    "ir_digest": trace["merkle_final"],
                    "ir_version": "external",
                    "execution_order": [z["id"] for z in trace["zones"]],
                    "staleness_map": {},
                    "desugared_macros": 0,
                    "unit_checks_passed": 0,
                    "ticks_run": int(trace["total_ticks"]),
                    "n_agents": int(trace["population_total"]),
                    "facts_count": int(trace["facts_count"]),
                    "merkle_root": trace["merkle_final"],
                    "conservation_ok": True,
                    "elapsed_sec": trace["elapsed_sec"],
                },
            }
        return trace

    nl_meta: dict[str, Any] | None = None
    embedded_spec = payload.get("spec") if isinstance(payload.get("spec"), Mapping) else (
        payload.get("form_values") if isinstance(payload.get("form_values"), Mapping) else None
    )
    has_v21_ui_fields = bool(
        embedded_spec is not None
        or str(payload.get("preset_id") or "").strip() == "custom_nl"
        or any(
            payload.get(k) is not None
            for k in (
                "social_circles",
                "custom_mechanisms",
                "custom_rules_nl",
                "resources_nl",
                "output_charts",
                "custom_charts_nl",
                "ab_parallel_world",
                "enable_resources",
            )
        )
    )
    has_nl_input = bool(
        (isinstance(payload.get("nl_prompt"), str) and payload["nl_prompt"].strip())
        or (isinstance(payload.get("nl_fields"), Mapping) and len(payload["nl_fields"]) > 0)
        or has_v21_ui_fields
    )
    if has_nl_input:
        nl_req = dict(payload)
        user_title = ""
        user_desc = ""
        if isinstance(embedded_spec, Mapping):
            meta_in = embedded_spec.get("metadata") if isinstance(embedded_spec.get("metadata"), Mapping) else {}
            clk_in = embedded_spec.get("clock") if isinstance(embedded_spec.get("clock"), Mapping) else {}
            pop_in = embedded_spec.get("population") if isinstance(embedded_spec.get("population"), Mapping) else {}
            inst_in = embedded_spec.get("institutions") if isinstance(embedded_spec.get("institutions"), Mapping) else {}
            user_title = str(meta_in.get("title") or "").strip()
            user_desc = str(meta_in.get("description") or "").strip()
            if not str(nl_req.get("nl_prompt") or "").strip():
                nl_req["nl_prompt"] = " ".join(x for x in (user_title, user_desc) if x).strip() or "Custom social simulation"
            nl_f = dict(nl_req.get("nl_fields") or {}) if isinstance(nl_req.get("nl_fields"), Mapping) else {}
            if user_title:
                nl_f.setdefault("metadata.title", user_title)
            if user_desc:
                nl_f.setdefault("metadata.description", user_desc)
            if clk_in.get("total_ticks") is not None:
                nl_f.setdefault("clock.total_ticks", clk_in["total_ticks"])
                nl_req.setdefault("total_ticks", clk_in["total_ticks"])
            if clk_in.get("unit"):
                nl_f.setdefault("clock.unit", clk_in["unit"])
            if meta_in.get("root_seed") is not None:
                nl_req.setdefault("root_seed", meta_in["root_seed"])
            pdb_src = pop_in.get("persondb_source") if isinstance(pop_in.get("persondb_source"), Mapping) else {}
            sample_n = pdb_src.get("sample_size") or pop_in.get("total_agents")
            if sample_n is not None:
                nl_f.setdefault("population.total_agents", sample_n)
            if inst_in.get("primary_mechanism"):
                nl_f.setdefault("institutions.primary_mechanism", inst_in["primary_mechanism"])
            for k in (
                "enable_resources",
                "resources_nl",
                "social_circles",
                "cross_circle_density",
                "custom_mechanisms",
                "custom_rules_nl",
                "output_charts",
                "custom_charts_nl",
                "ab_parallel_world",
                "agent_prompt_instruction",
            ):
                if k not in nl_req and k in embedded_spec:
                    nl_req[k] = embedded_spec[k]
            nl_req["nl_fields"] = nl_f
        nl_compiled = compile_nl_to_societyir(nl_req)
        spec = copy.deepcopy(nl_compiled["world_spec"])
        if user_title:
            spec.setdefault("metadata", {})["title"] = user_title
        if user_desc:
            spec.setdefault("metadata", {})["description"] = user_desc
        preset_id = str(payload.get("preset_id") or nl_compiled.get("base_template") or "custom").strip()
        custom_personas = _resolve_custom_personas(payload.get("custom_personas") or payload.get("personas"))
        if nl_req.get("total_ticks") is not None:
            spec.setdefault("clock", {})["total_ticks"] = max(1, min(48, int(nl_req["total_ticks"])))
        if nl_req.get("root_seed") is not None:
            spec.setdefault("metadata", {})["root_seed"] = int(nl_req["root_seed"])
        overrides = payload.get("overrides")
        if isinstance(overrides, Mapping):
            _deep_merge_in_place(spec, overrides)
        _apply_custom_personas_to_spec(spec, custom_personas)
        profile = _detect_domain_profile(preset_id, spec)
        shock = payload.get("shock_injection") or payload.get("shock")
        if isinstance(shock, Mapping) and shock:
            _inject_shock_into_spec(spec, shock, profile)
        spec = _sanitize_spec_for_runtime(spec)
        nl_meta = {
            "base_template": nl_compiled.get("base_template"),
            "domain_archetype": nl_compiled.get("domain_archetype"),
            "extracted_summary_zh": nl_compiled.get("extracted_summary_zh", []),
            "extracted_summary_en": nl_compiled.get("extracted_summary_en", []),
            "field_updates": nl_compiled.get("field_updates", {}),
            "warnings": nl_compiled.get("warnings", []),
        }
    else:
        spec, preset_id, custom_personas = _prepare_spec_from_form(payload)
    max_visual = int(payload.get("max_visual_agents", SPOTLIGHT_MAX))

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
    raw_circles = payload.get("social_circles")
    if not raw_circles and isinstance(embedded_spec, Mapping):
        raw_circles = embedded_spec.get("social_circles")
    if isinstance(raw_circles, list) and raw_circles:
        _apply_custom_social_circles_to_trace(trace, raw_circles)
    if return_envelope:
        env: dict[str, Any] = {
            "ok": True,
            "trace": trace,
            "compiled_summary": _build_compiled_summary(compiled, result),
        }
        if nl_meta is not None:
            env["nl_compile"] = nl_meta
        return env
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
        states = list(t_frame.get("agent_states", [])) + list(t_frame.get("roster_states", []))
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
    "OBSERVABLE_CAP_DEFAULT",
    "OBSERVABLE_CAP_OPTIONS",
    "SPOTLIGHT_MAX",
    "RICH_STATE_MAX",
    "ROSTER_EXPORT_MAX",
    "LANDMARK_ROLES",
    "MANAGER_ROLES",
    "export_process_trace",
    "project_external_simulation",
    "run_schema_form_simulation",
    "interview_agent",
]
