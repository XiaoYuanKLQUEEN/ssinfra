"""Standalone Pluggable External PersonDB Protocol for ssinfra & SocietyIR.

Defines a simple, researcher-friendly interchange contract:
  - Column 1 / ID key : ``pid`` (auto-aliases ``id``, ``persona_id``, ``user_id``, ``agent_id``)
  - Context column    : ``context`` (auto-synthesized from facet columns if omitted)
  - Arbitrary facets  : any number of custom demographic/behavioral/survey columns

Any researcher can upload a CSV or JSON file matching this protocol and sample
cohorts strictly by ``pid`` or via filtered / stratified random sampling without
modifying SocietyIR core schemas or engine code.
"""

from __future__ import annotations

import copy
import csv
import io
import json
import random
import re
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from societyir.experiment.population import hamilton_quotas as _hamilton_quotas
except Exception:  # pragma: no cover - standalone fallback

    def _hamilton_quotas(total: int, weights: list[tuple[str, int]]) -> dict[str, int]:
        pos = [(k, max(0, int(w))) for k, w in weights if w > 0]
        if total <= 0 or not pos:
            return {k: 0 for k, _ in weights}
        wsum = sum(w for _, w in pos)
        exacts = [(k, (total * w) / wsum) for k, w in pos]
        floors = {k: int(v) for k, v in exacts}
        rem = total - sum(floors.values())
        ranked = sorted(exacts, key=lambda kv: (-(kv[1] - int(kv[1])), kv[0]))
        for k, _ in ranked[:rem]:
            floors[k] += 1
        return floors


BUILTIN_DATASET_ID = "china_census_cfps_10000"
LEGACY_BUILTIN_DATASET_IDS: tuple[str, ...] = ("china_census_cfps_1000",)
DATASET_ID_ALIASES: dict[str, str] = {
    "china_census_cfps_1000": BUILTIN_DATASET_ID,
}
DEFAULT_PERSONA_POOL_PATH: Path = Path(__file__).resolve().parent / "persona_pool.json"


def resolve_dataset_id(dataset_id: str | None) -> str:
    """Resolve empty or legacy built-in dataset IDs to their canonical ID."""
    ds_id = str(dataset_id or BUILTIN_DATASET_ID).strip() or BUILTIN_DATASET_ID
    return DATASET_ID_ALIASES.get(ds_id, ds_id)


def decode_columnar_bundle(bundle: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Transparently decode both ``columnar_v4`` (``columns`` + ``rows``) and legacy ``personas`` bundles."""
    if bundle.get("format") == "columnar_v4" and isinstance(bundle.get("columns"), list) and isinstance(bundle.get("rows"), list):
        cols = [str(c) for c in bundle["columns"]]
        rows = bundle["rows"]
        n_cols = len(cols)
        out: list[dict[str, Any]] = []
        for row in rows:
            if isinstance(row, list):
                if len(row) == n_cols:
                    out.append(dict(zip(cols, row)))
                else:
                    rec = {cols[i]: (row[i] if i < len(row) else None) for i in range(n_cols)}
                    out.append(rec)
            elif isinstance(row, Mapping):
                out.append(dict(row))
        return out
    raw_personas = bundle.get("personas")
    if isinstance(raw_personas, list):
        return [dict(p) for p in raw_personas if isinstance(p, Mapping)]
    return []

ID_ALIASES: tuple[str, ...] = ("pid", "persona_id", "id", "user_id", "agent_id", "subject_id")
CONTEXT_ALIASES: tuple[str, ...] = (
    "context",
    "context_zh",
    "context_en",
    "bio_zh",
    "bio_en",
    "profile",
    "description",
    "summary",
)

DATABASE_BENCHMARKS: list[dict[str, Any]] = [
    {
        "dataset": "Stanford 1,000-People (Park et al., 2024)",
        "scale": "1,052",
        "numeric_scale": 1052,
        "population_frame": "US GSS-stratified real interviews",
        "interchange_format": "Interview transcripts + JSON agent profiles",
        "notes_zh": "斯坦福千人生成式代理基准（N=1,052），本库规模已升级至其约 9.5 倍。",
        "notes_en": "Reference generative-agent survey benchmark (N=1,052); ssinfra built-in panel is ~9.5x larger.",
    },
    {
        "dataset": "CGSS Single Wave (RUC / HKUST)",
        "scale": "~10,000",
        "numeric_scale": 10000,
        "population_frame": "China national probability sample (single wave)",
        "interchange_format": "Tabular survey microdata (CSV/Stata/SPSS)",
        "notes_zh": "中国人民大学综合社会调查单波样本（~10,000），本库内置规模与其持平。",
        "notes_en": "Chinese General Social Survey single-wave benchmark (~10,000); matched by ssinfra built-in N=10,000.",
    },
    {
        "dataset": "AgentSociety (Piao et al., 2025)",
        "scale": "10,000+",
        "numeric_scale": 10000,
        "population_frame": "Urban synthetic LLM agents",
        "interchange_format": "City simulator profile store",
        "notes_zh": "大规模城市社会模拟基准（10,000+），本库内置规模已直接对标。",
        "notes_en": "Large-scale urban LLM simulation benchmark (10,000+); matched directly by ssinfra built-in N=10,000.",
    },
    {
        "dataset": "CFPS (PKU ISSS)",
        "scale": "~33,000",
        "numeric_scale": 33000,
        "population_frame": "China national longitudinal household panel (~15k households)",
        "interchange_format": "Relational household + individual microdata",
        "notes_zh": "北京大学中国家庭追踪调查（家庭结构、生活满意度与 CES-D-8 相关性参考）。",
        "notes_en": "China Family Panel Studies; published correlation reference for households, life satisfaction & CES-D-8.",
    },
    {
        "dataset": "NVIDIA Nemotron-Personas (USA / Japan / Singapore, 2025–2026)",
        "scale": "888K–3M / country (No Mainland China)",
        "numeric_scale": 1000000,
        "population_frame": "Census/labor-grounded synthetic personas across 12 countries (omits Mainland China)",
        "interchange_format": "Parquet / HF Dataset Card (22–38 fields, 6 multi-angle narrative slices)",
        "notes_zh": "全球权威合成画像架构标准（6 视角叙事 + 技能/兴趣/目标结构），但尚无中国大陆版；本库 v5.0.0 已对其架构完整对齐并补齐定量行为参数与家庭拓扑。",
        "notes_en": "Authoritative synthetic persona architecture standard (6 narrative slices + structured skills/hobbies/goals), omitting Mainland China; ssinfra v5.0.0 aligns with this architecture while adding quantitative behavioral priors and relational households.",
    },
    {
        "dataset": "SocioVerse (Zhang et al., 2025)",
        "scale": "10,000,000",
        "numeric_scale": 10000000,
        "population_frame": "Large-scale real-world social media user pool",
        "interchange_format": "Distributed user feature database",
        "notes_zh": "千万级真实用户池参考规模；研究团队可通过 pid 协议按需接入自有授权样本。",
        "notes_en": "Web-scale real-user pool; connect custom licensed cohorts via the pid plug-in protocol.",
    },
    {
        "dataset": "ssinfra Built-in Panel (`SSInfra-CN-Personas-2026` v5.0.0) + External Unlimited CSV/JSON",
        "scale": "10,000 + External Unlimited",
        "numeric_scale": 10000,
        "population_frame": "Self-curated 2026 synthetic benchmark aligned with NVIDIA Nemotron-Personas + 7th Census (31 provinces GB/T 2260) + NBS 2025 + NHSA 2025 + GB/T 4754-2017",
        "interchange_format": "Columnar JSON v4 / CSV (pid + context + 10 facets, 135 fields, 6 narrative slices)",
        "notes_zh": "ssinfra 自主构建的 2026 版 N=10,000 中国权威合成人口基准库（v5.0.0，对标 Nemotron-Personas 6 视角叙事 + 全 31 省 GB/T 2260 + GB/T 4754-2017 行业 + 行为经济学参数），并支持外部 CSV/JSON 即插即用。",
        "notes_en": "ssinfra self-curated 2026 Edition N=10,000 China synthetic benchmark (v5.0.0, Nemotron-Personas 6-slice aligned + 31 provinces GB/T 2260 + GB/T 4754-2017 + behavioral priors) plus unlimited external CSV/JSON plug-in.",
    },
]

BUILTIN_FACET_METADATA: list[dict[str, str]] = [
    {"id": "identity", "label_zh": "基础人口与行政区划", "label_en": "Identity, Province (GB/T 2260) & Culture", "source_standard": "七普 (2020) / GB/T 2260 / CFPS"},
    {"id": "family", "label_zh": "家庭生活", "label_en": "Family Life", "source_standard": "CFPS (PKU) / PSID (Michigan)"},
    {"id": "school", "label_zh": "学校与学习", "label_en": "School & Learning", "source_standard": "CFPS Education / GSS"},
    {"id": "work", "label_zh": "职场与国标行业", "label_en": "Work & GB/T 4754-2017 Industry", "source_standard": "CGSS / ISCO-08 / GB/T 4754-2017"},
    {"id": "finance", "label_zh": "消费与财务", "label_en": "Finance & Consumption", "source_standard": "NBS 2025 (2026发布) / CHFS (SWUFE)"},
    {"id": "social", "label_zh": "社交与媒介", "label_en": "Social Circles & Media", "source_standard": "SocioVerse / AgentSociety"},
    {"id": "health_routine", "label_zh": "健康与作息", "label_en": "Health & Daily Routine", "source_standard": "ATUS (BLS) / AgentSociety"},
    {"id": "civic_wellbeing", "label_zh": "社会保障与观念", "label_en": "Civic, Insurance & Well-being", "source_standard": "NHSA 2025 (2026发布) / CGSS / CFPS CES-D-8"},
    {"id": "psych", "label_zh": "心理与行为参数", "label_en": "Psych & Behavioral Priors", "source_standard": "Big Five / Prospect Theory / Bourdieu"},
    {"id": "nemotron_narratives", "label_zh": "多视角叙事与能力目标", "label_en": "Multi-Angle Personas & Goals (Nemotron-Aligned)", "source_standard": "NVIDIA Nemotron-Personas Architecture (6-Slice + Structured Goals)"},
]

NEMOTRON_ALIGNMENT_SCHEMA: dict[str, Any] = {
    "architecture_reference": "NVIDIA Nemotron-Personas (USA/Japan/Singapore)",
    "dataset_edition": "SSInfra-CN-Personas-2026",
    "version": "5.0.0",
    "multi_angle_slices": 6,
    "slice_columns": [
        "persona_general_zh", "persona_general_en",
        "persona_professional_zh", "persona_professional_en",
        "persona_family_social_zh", "persona_family_social_en",
        "persona_consumption_finance_zh", "persona_consumption_finance_en",
        "persona_digital_media_zh", "persona_digital_media_en",
        "persona_lifestyle_wellness_zh", "persona_lifestyle_wellness_en",
    ],
    "structured_capability_columns": [
        "skills_and_expertise_zh", "skills_and_expertise_en",
        "hobbies_and_interests_zh", "hobbies_and_interests_en",
        "career_goals_and_ambitions_zh", "career_goals_and_ambitions_en",
        "cultural_background_zh", "cultural_background_en",
    ],
    "china_standards_columns": [
        "province_zh", "province_en", "province_code_gb2260",
        "gb4754_industry_code", "gb4754_industry_zh", "gb4754_industry_en",
    ],
    "standards": ["GB/T 2260", "GB/T 4754-2017", "NBS 2025", "NHSA 2025", "7th Census"],
}

_SUMMARY_BREAKDOWN_COLS: tuple[str, ...] = (
    "gender",
    "city_tier",
    "province_region_zh",
    "province_zh",
    "province_code_gb2260",
    "hukou_type_zh",
    "age_band",
    "education",
    "gb4754_industry_code",
    "social_insurance_zh",
    "civic_value_stance_zh",
    "agil_domain",
    "household_type",
    "employment_status_zh",
    "network_tier",
)


def _slugify(name: str) -> str:
    raw = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]+", "_", name.strip()).strip("_").lower()
    ascii_only = re.sub(r"[^a-z0-9_]+", "", raw).strip("_")
    return ascii_only[:48] if ascii_only else "custom_persondb"


def _try_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().replace(",", "")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _age_band(age_val: Any) -> str | None:
    f = _try_float(age_val)
    if f is None:
        return None
    a = int(f)
    if a < 18:
        return "<18"
    if a <= 29:
        return "18-29"
    if a <= 44:
        return "30-44"
    if a <= 59:
        return "45-59"
    return "60+"


def _clean_cell_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, list):
        return "|".join(str(x) for x in val)
    if isinstance(val, dict):
        return json.dumps(val, ensure_ascii=False, separators=(",", ":"))
    return str(val).strip()


def _synthesize_context(row: Mapping[str, Any], id_col: str, excluded: set[str]) -> str:
    parts: list[str] = []
    for k, v in row.items():
        if k == id_col or k in excluded:
            continue
        txt = _clean_cell_text(v)
        if txt:
            parts.append(f"{k}: {txt}")
    return "; ".join(parts) if parts else f"Person {row.get(id_col, '')}".strip()


def _detect_id_column(headers: Sequence[str]) -> tuple[str, bool]:
    """Return ``(source_id_col, was_aliased)``. Prefers column 1 if it matches an alias."""
    lower_map = {h.strip().lower(): h for h in headers if h and h.strip()}
    first = headers[0].strip() if headers else ""
    if first and first.lower() == "pid":
        return first, False
    if first and first.lower() in ID_ALIASES:
        return first, True
    for alias in ID_ALIASES:
        if alias in lower_map:
            return lower_map[alias], alias != "pid"
    raise ValueError(
        "Missing required ID column. Place 'pid' as column 1 (or use an alias: "
        + ", ".join(ID_ALIASES)
        + "). Download /api/persondb/template.csv for an example."
    )


def _detect_context_column(headers: Sequence[str], id_col: str) -> str | None:
    lower_map = {h.strip().lower(): h for h in headers if h and h.strip() and h != id_col}
    for alias in CONTEXT_ALIASES:
        if alias in lower_map:
            return lower_map[alias]
    return None


def parse_persondb_file(content: str, *, name: str, fmt: str = "csv") -> dict[str, Any]:
    """Parse and validate an external PersonDB file (CSV or JSON).

    - Validates ID column (``pid`` preferred as Column 1; auto-aliases ``id``,
      ``persona_id``, ``user_id``, ``agent_id``, ``subject_id``).
    - Rejects empty files, blank IDs, and duplicate ``pid`` values.
    - Detects all custom facet columns automatically.
    - Auto-synthesizes ``context`` from remaining facet columns when absent or blank.
    """
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Uploaded PersonDB content is empty.")
    text = content.lstrip("\ufeff")
    clean_name = str(name or "custom_persondb").strip() or "custom_persondb"

    norm_fmt = str(fmt or "csv").strip().lower()
    if norm_fmt == "auto":
        stripped = text.lstrip()
        norm_fmt = "json" if stripped.startswith(("{", "[")) else "csv"
    if norm_fmt not in ("csv", "json"):
        raise ValueError(f"Unsupported PersonDB format '{fmt}'. Expected 'csv' or 'json'.")

    warnings: list[str] = []
    raw_rows: list[dict[str, Any]] = []
    headers: list[str] = []

    if norm_fmt == "csv":
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames:
            raise ValueError("CSV file has no header row.")
        headers = [h.strip() for h in reader.fieldnames if h is not None]
        if not headers or any(h == "" for h in headers):
            headers = [h for h in headers if h != ""]
        if not headers:
            raise ValueError("CSV header row contains no valid column names.")
        for raw_row in reader:
            # Skip completely empty trailing lines
            cleaned = {
                (k.strip() if isinstance(k, str) else ""): (v.strip() if isinstance(v, str) else v)
                for k, v in raw_row.items()
                if k is not None and k.strip() != ""
            }
            if not any(_clean_cell_text(v) for v in cleaned.values()):
                continue
            raw_rows.append(cleaned)
    else:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON PersonDB file: {exc}") from exc
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict):
            if payload.get("format") == "columnar_v4" and isinstance(payload.get("columns"), list) and isinstance(payload.get("rows"), list):
                items = decode_columnar_bundle(payload)
            else:
                for key in ("personas", "records", "rows", "data"):
                    if isinstance(payload.get(key), list):
                        items = payload[key]
                        break
                else:
                    raise ValueError(
                        "JSON object must contain a list under 'personas', 'records', 'rows', or 'data', "
                        "use columnar_v4 ('columns' + 'rows'), or be a top-level JSON array of objects."
                    )
        else:
            raise ValueError("JSON PersonDB root must be an array of objects or a bundle dict.")
        if not items:
            raise ValueError("JSON PersonDB contains zero records.")
        seen_headers: set[str] = set()
        for idx, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"Row {idx} in JSON PersonDB must be an object/dict.")
            raw_rows.append(dict(item))
            for k in item.keys():
                ks = str(k).strip()
                if ks and ks not in seen_headers:
                    seen_headers.add(ks)
                    headers.append(ks)

    if not raw_rows:
        raise ValueError("PersonDB file contains header only and zero person rows.")

    id_col, id_aliased = _detect_id_column(headers)
    if id_aliased:
        warnings.append(f"Auto-aliased ID column '{id_col}' to canonical 'pid'.")
    if headers[0] != id_col:
        warnings.append(f"ID column '{id_col}' was found at column {headers.index(id_col) + 1}; normalized to column 1 ('pid').")

    ctx_col = _detect_context_column(headers, id_col)
    if ctx_col is None:
        warnings.append("No 'context' column found; auto-synthesized 'context' from facet columns.")
    elif ctx_col != "context":
        warnings.append(f"Using '{ctx_col}' as source for canonical 'context' column.")

    # Preserve all custom columns other than canonical pid/context
    facet_columns: list[str] = [
        h for h in headers if h not in (id_col, "pid") and h != "context"
    ]
    canonical_columns: list[str] = ["pid", "context"] + facet_columns

    seen_pids: dict[str, int] = {}
    duplicates: list[str] = []
    records: list[dict[str, Any]] = []
    synth_count = 0

    for idx, row in enumerate(raw_rows, start=1):
        pid_val = _clean_cell_text(row.get(id_col, ""))
        if not pid_val:
            raise ValueError(f"Row {idx} is missing a non-empty '{id_col}' value.")
        if pid_val in seen_pids:
            duplicates.append(pid_val)
        else:
            seen_pids[pid_val] = idx

        ctx_raw = _clean_cell_text(row.get(ctx_col, "")) if ctx_col else ""
        if not ctx_raw:
            ctx_val = _synthesize_context(row, id_col, {"pid", "context"})
            synth_count += 1
        else:
            ctx_val = ctx_raw

        rec: dict[str, Any] = {"pid": pid_val, "context": ctx_val}
        for col in facet_columns:
            if col in row:
                rec[col] = row[col]
            else:
                rec[col] = ""
        records.append(rec)

    if duplicates:
        sample_dups = ", ".join(dict.fromkeys(duplicates[:10]))
        raise ValueError(
            f"Duplicate pid values detected ({len(duplicates)} duplicate row(s)): {sample_dups}. "
            "Every person must have a unique pid."
        )

    if ctx_col is not None and synth_count > 0:
        warnings.append(f"Auto-synthesized blank 'context' on {synth_count} row(s).")

    return {
        "dataset_id": _slugify(clean_name),
        "name": clean_name,
        "format": norm_fmt,
        "n_rows": len(records),
        "columns": canonical_columns,
        "facet_columns": facet_columns,
        "id_column_source": id_col,
        "context_column_source": ctx_col,
        "context_synthesized_count": synth_count,
        "warnings": warnings,
        "preview_rows": [copy.deepcopy(r) for r in records[:5]],
        "records": records,
    }


def generate_template_csv() -> str:
    """Return a clean 5-row downloadable CSV template demonstrating the plug-in protocol."""
    buf = io.StringIO()
    fieldnames = ["pid", "name", "age", "gender", "city", "family_role", "school_or_work", "context"]
    rows = [
        {
            "pid": "EXT001",
            "name": "陈明远",
            "age": 34,
            "gender": "Male",
            "city": "上海",
            "family_role": "三口之家父亲·按揭供房",
            "school_or_work": "新能源电池制造厂研发主管",
            "context": "34岁上海已婚男性，硕士学历，育有1名学前子女，每月房贷刚性支出较高，注重现金流安全与性价比。",
        },
        {
            "pid": "EXT002",
            "name": "林知夏",
            "age": 23,
            "gender": "Female",
            "city": "成都",
            "family_role": "独居高校在读",
            "school_or_work": "传播学硕士研究生",
            "context": "23岁成都独居在读研究生，活跃于小红书和B站，生活费预算紧张，对校园公平与新品口碑非常敏感。",
        },
        {
            "pid": "EXT003",
            "name": "王建国",
            "age": 66,
            "gender": "Male",
            "city": "洛阳",
            "family_role": "空巢退休老人·全款自有房",
            "school_or_work": "国企退休机械技工",
            "context": "66岁洛阳退休工人，高中/中专文化，定期到社区医院复诊开药，偏爱银行定期存款，极度厌恶本金损失。",
        },
        {
            "pid": "EXT004",
            "name": "周雪芹",
            "age": 48,
            "gender": "Female",
            "city": "皖南县城",
            "family_role": "三代同堂母亲·乡镇自建房",
            "school_or_work": "县域农产品合作社种植户",
            "context": "48岁县镇已婚女性，初中及以下学历，常在家族群和村务群转发民生提醒，消费精打细算、看重熟人信誉。",
        },
        {
            "pid": "EXT005",
            "name": "Alex Rivera",
            "age": 29,
            "gender": "Male",
            "city": "Shenzhen",
            "family_role": "Single urban renter",
            "school_or_work": "Cross-border e-commerce product analyst",
            "context": "29yo Shenzhen renter working in tech; compares total fees carefully, follows podcasts and data-driven reviews.",
        },
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buf.getvalue()


def _matches_filters(record: Mapping[str, Any], filters: Mapping[str, Any] | None) -> bool:
    if not filters:
        return True
    for raw_key, cond in filters.items():
        if cond is None or cond == "":
            continue
        key = str(raw_key).strip()
        if key in ("search", "q", "search_query"):
            q = str(cond).strip().lower()
            if q:
                hay = " ".join(_clean_cell_text(v) for v in record.values()).lower()
                if q not in hay:
                    return False
            continue
        val = record.get(key)
        if isinstance(cond, Mapping):
            if "min" in cond and cond["min"] is not None:
                fv = _try_float(val)
                fm = _try_float(cond["min"])
                if fv is None or fm is None or fv < fm:
                    return False
            if "max" in cond and cond["max"] is not None:
                fv = _try_float(val)
                fx = _try_float(cond["max"])
                if fv is None or fx is None or fv > fx:
                    return False
            if "in" in cond and cond["in"] is not None:
                allowed = {str(x).strip().lower() for x in cond["in"]}
                if _clean_cell_text(val).lower() not in allowed:
                    return False
            if "contains" in cond and cond["contains"] is not None:
                needle = str(cond["contains"]).strip().lower()
                if needle and needle not in _clean_cell_text(val).lower():
                    return False
        elif isinstance(cond, (list, tuple, set)):
            allowed = {str(x).strip().lower() for x in cond}
            if allowed and _clean_cell_text(val).lower() not in allowed:
                return False
        else:
            if _clean_cell_text(val).lower() != str(cond).strip().lower():
                return False
    return True


def _compute_breakdown(records: Sequence[Mapping[str, Any]], *, extra_col: str | None = None) -> dict[str, Any]:
    if not records:
        return {"count": 0}
    out: dict[str, Any] = {"count": len(records)}
    keys = set(records[0].keys())
    for col in _SUMMARY_BREAKDOWN_COLS:
        if col == "age_band" and "age" in keys:
            bands = [_age_band(r.get("age")) for r in records]
            valid = [b for b in bands if b is not None]
            if valid:
                out["age_band"] = dict(sorted(Counter(valid).items()))
        elif col in keys:
            counts = Counter(_clean_cell_text(r.get(col, "")) or "(empty)" for r in records)
            out[col] = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    if extra_col and extra_col in keys and extra_col not in out:
        counts = Counter(_clean_cell_text(r.get(extra_col, "")) or "(empty)" for r in records)
        out[extra_col] = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    if "age" in keys:
        ages = [f for r in records if (f := _try_float(r.get("age"))) is not None]
        if ages:
            out["mean_age"] = round(sum(ages) / len(ages), 1)
    if "monthly_income_cny" in keys:
        incs = sorted(f for r in records if (f := _try_float(r.get("monthly_income_cny"))) is not None)
        if incs:
            mid = len(incs) // 2
            median = (incs[mid - 1] + incs[mid]) / 2.0 if len(incs) % 2 == 0 else incs[mid]
            out["mean_monthly_income_cny"] = round(sum(incs) / len(incs), 1)
            out["median_monthly_income_cny"] = round(median, 1)
    return out


def _normalize_builtin_record(raw: Mapping[str, Any]) -> dict[str, Any]:
    rec = dict(raw)
    pid = str(rec.get("pid") or rec.get("persona_id") or "").strip()
    ctx = str(rec.get("context") or rec.get("context_zh") or rec.get("bio_zh") or "").strip()
    if not ctx:
        ctx = _synthesize_context(rec, "pid", {"pid", "context"})
    if "pid" in rec and "context" in rec and rec["pid"] == pid and rec["context"] == ctx:
        if "persona_id" not in rec:
            rec["persona_id"] = pid
        return rec
    ordered: dict[str, Any] = {"pid": pid, "context": ctx}
    for k, v in rec.items():
        if k not in ("pid", "context"):
            ordered[k] = v
    if "persona_id" not in ordered:
        ordered["persona_id"] = pid
    return ordered


class PersonDBRegistry:
    """Thread-safe registry managing the built-in census panel and custom external CSV/JSON DBs."""

    def __init__(self, builtin_path: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        self._builtin_path = Path(builtin_path) if builtin_path is not None else DEFAULT_PERSONA_POOL_PATH
        self._builtin_bundle: dict[str, Any] | None = None
        self._builtin_entry: dict[str, Any] | None = None
        self._custom: dict[str, dict[str, Any]] = {}

    def _ensure_builtin_loaded(self) -> dict[str, Any]:
        with self._lock:
            if self._builtin_entry is not None:
                return self._builtin_entry
            if not self._builtin_path.is_file():
                raise FileNotFoundError(
                    f"Built-in persona pool not found at '{self._builtin_path}'. "
                    "Run `python scripts/build_persona_pool.py` first."
                )
            bundle = json.loads(self._builtin_path.read_text(encoding="utf-8"))
            self._builtin_bundle = bundle
            raw_personas = decode_columnar_bundle(bundle)
            records = [_normalize_builtin_record(p) for p in raw_personas]
            cols = list(records[0].keys()) if records else ["pid", "context"]
            facet_cols = [c for c in cols if c not in ("pid", "context")]
            meta = bundle.get("metadata", {})
            self._builtin_entry = {
                "dataset_id": BUILTIN_DATASET_ID,
                "aliases": list(LEGACY_BUILTIN_DATASET_IDS),
                "name": meta.get("title_en") or "SSInfra-CN-Personas-2026 (Nemotron-Aligned · N=10,000)",
                "name_zh": meta.get("title_zh") or "SSInfra-CN-Personas-2026 中国权威合成人口基准库（v5.0.0 · 10,000 人）",
                "builtin": True,
                "format": str(bundle.get("format") or "json"),
                "version": meta.get("version", "5.0.0"),
                "n_rows": len(records),
                "columns": cols,
                "facet_columns": facet_cols,
                "facet_groups": copy.deepcopy(bundle.get("facet_groups", BUILTIN_FACET_METADATA)),
                "nemotron_alignment": copy.deepcopy(meta.get("nemotron_alignment", NEMOTRON_ALIGNMENT_SCHEMA)),
                "warnings": [],
                "description_zh": meta.get("description_zh", ""),
                "description_en": meta.get("description_en", ""),
                "provenance_statement_zh": meta.get("provenance_statement_zh", ""),
                "provenance_statement_en": meta.get("provenance_statement_en", ""),
                "records": records,
                "by_pid": {r["pid"]: r for r in records},
            }
            return self._builtin_entry

    def reload_builtin(self) -> None:
        with self._lock:
            self._builtin_bundle = None
            self._builtin_entry = None

    def register_dataset(
        self,
        content: str,
        *,
        name: str,
        fmt: str = "csv",
    ) -> dict[str, Any]:
        """Parse, validate, and register an external CSV/JSON PersonDB."""
        parsed = parse_persondb_file(content, name=name, fmt=fmt)
        base_id = parsed["dataset_id"]
        with self._lock:
            ds_id = base_id
            if ds_id == BUILTIN_DATASET_ID or ds_id in DATASET_ID_ALIASES:
                ds_id = f"custom_{ds_id}"
            suffix = 2
            while ds_id in self._custom:
                ds_id = f"{base_id}_{suffix}"
                suffix += 1
            entry = {
                "dataset_id": ds_id,
                "name": parsed["name"],
                "name_zh": parsed["name"],
                "builtin": False,
                "format": parsed["format"],
                "version": "external-1.0",
                "n_rows": parsed["n_rows"],
                "columns": parsed["columns"],
                "facet_columns": parsed["facet_columns"],
                "warnings": parsed["warnings"],
                "description_zh": f"用户上传的外部 PersonDB（{parsed['format'].upper()}，{parsed['n_rows']} 人，{len(parsed['facet_columns'])} 个自定义切面字段）。",
                "description_en": f"External uploaded PersonDB ({parsed['format'].upper()}, {parsed['n_rows']} rows, {len(parsed['facet_columns'])} facet columns).",
                "records": parsed["records"],
                "by_pid": {r["pid"]: r for r in parsed["records"]},
            }
            self._custom[ds_id] = entry
        return {
            "ok": True,
            "dataset_id": ds_id,
            "name": parsed["name"],
            "format": parsed["format"],
            "n_rows": parsed["n_rows"],
            "columns": parsed["columns"],
            "facet_columns": parsed["facet_columns"],
            "preview_rows": parsed["preview_rows"],
            "warnings": parsed["warnings"],
        }

    def get_dataset(self, dataset_id: str) -> dict[str, Any]:
        ds_id = resolve_dataset_id(dataset_id)
        if ds_id == BUILTIN_DATASET_ID:
            return self._ensure_builtin_loaded()
        with self._lock:
            entry = self._custom.get(ds_id)
        if entry is None:
            raise KeyError(f"Unknown PersonDB dataset_id: '{dataset_id}'")
        return entry

    def delete_dataset(self, dataset_id: str) -> bool:
        ds_id = resolve_dataset_id(dataset_id)
        if ds_id == BUILTIN_DATASET_ID:
            raise ValueError("Cannot delete the built-in PersonDB dataset.")
        with self._lock:
            return self._custom.pop(ds_id, None) is not None

    def list_datasets(self) -> dict[str, Any]:
        builtin = self._ensure_builtin_loaded()
        with self._lock:
            bundle_meta = (self._builtin_bundle or {}).get("metadata", {})
            entries = [builtin] + list(self._custom.values())
        summaries = [
            {
                "dataset_id": e["dataset_id"],
                "aliases": list(e.get("aliases", [])),
                "name": e["name"],
                "name_zh": e.get("name_zh", e["name"]),
                "builtin": bool(e["builtin"]),
                "format": e["format"],
                "version": e.get("version", ""),
                "n_rows": e["n_rows"],
                "columns": list(e["columns"]),
                "facet_columns": list(e["facet_columns"]),
                "warnings": list(e.get("warnings", [])),
                "description_zh": e.get("description_zh", ""),
                "description_en": e.get("description_en", ""),
                "provenance_statement_zh": e.get("provenance_statement_zh", ""),
                "provenance_statement_en": e.get("provenance_statement_en", ""),
            }
            for e in entries
        ]
        return {
            "datasets": summaries,
            "calibration_report": copy.deepcopy(bundle_meta.get("calibration_report", [])),
            "database_benchmarks": copy.deepcopy(
                bundle_meta.get("database_benchmarks", DATABASE_BENCHMARKS)
            ),
            "nemotron_alignment": copy.deepcopy(
                bundle_meta.get("nemotron_alignment", NEMOTRON_ALIGNMENT_SCHEMA)
            ),
            "facet_groups": copy.deepcopy(
                (self._builtin_bundle or {}).get("facet_groups", BUILTIN_FACET_METADATA)
            ),
            "provenance_statement_zh": bundle_meta.get("provenance_statement_zh", ""),
            "provenance_statement_en": bundle_meta.get("provenance_statement_en", ""),
        }

    def sample_persondb(
        self,
        dataset_id: str,
        *,
        n: int = 50,
        selected_pids: Sequence[str] | None = None,
        filters: Mapping[str, Any] | None = None,
        stratify_by: str | None = None,
        seed: int = 2026,
    ) -> dict[str, Any]:
        entry = self.get_dataset(dataset_id)
        warnings: list[str] = []

        # Mode 1: Exact pid lookup
        if selected_pids is not None and len(selected_pids) > 0:
            by_pid = entry["by_pid"]
            matched: list[dict[str, Any]] = []
            missing_pids: list[str] = []
            seen: set[str] = set()
            for raw_pid in selected_pids:
                pid_str = str(raw_pid).strip()
                if not pid_str or pid_str in seen:
                    continue
                seen.add(pid_str)
                rec = by_pid.get(pid_str)
                if rec is None:
                    missing_pids.append(pid_str)
                else:
                    matched.append(copy.deepcopy(rec))
            if missing_pids:
                warnings.append(f"{len(missing_pids)} requested pid(s) not found: {', '.join(missing_pids[:10])}")
            return {
                "ok": True,
                "dataset_id": entry["dataset_id"],
                "mode": "exact_pid",
                "count": len(matched),
                "pids": [r["pid"] for r in matched],
                "records": matched,
                "missing_pids": missing_pids,
                "breakdown": _compute_breakdown(matched, extra_col=stratify_by),
                "warnings": warnings,
            }

        # Mode 2: Filtered / stratified deterministic random sampling
        if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
            raise ValueError(f"Sample size n must be a positive integer, got {n!r}")

        eligible = [r for r in entry["records"] if _matches_filters(r, filters)]
        if not eligible:
            return {
                "ok": True,
                "dataset_id": entry["dataset_id"],
                "mode": "filtered_empty",
                "count": 0,
                "pids": [],
                "records": [],
                "missing_pids": [],
                "breakdown": {"count": 0},
                "warnings": ["No records matched the supplied filters."],
            }

        target_n = n
        if target_n > len(eligible):
            warnings.append(
                f"Requested n={n}, but only {len(eligible)} eligible record(s) exist; returned all {len(eligible)}."
            )
            target_n = len(eligible)

        rng = random.Random(seed)
        sampled: list[dict[str, Any]] = []
        mode = "random"

        if stratify_by:
            col = str(stratify_by).strip()
            if col == "age_band" and "age" in entry["columns"]:
                buckets: dict[str, list[dict[str, Any]]] = {}
                for r in eligible:
                    b = _age_band(r.get("age")) or "(unknown)"
                    buckets.setdefault(b, []).append(r)
            elif col in entry["columns"]:
                buckets = {}
                for r in eligible:
                    b = _clean_cell_text(r.get(col, "")) or "(empty)"
                    buckets.setdefault(b, []).append(r)
            else:
                raise ValueError(
                    f"Cannot stratify by unknown column '{col}'. Available: {', '.join(entry['columns'])}"
                )
            weights = [(k, len(v)) for k, v in sorted(buckets.items())]
            quotas = _hamilton_quotas(target_n, weights)
            # Guarantee no bucket exceeds its actual count
            for k in sorted(quotas.keys()):
                q = min(quotas[k], len(buckets[k]))
                if q > 0:
                    sampled.extend(copy.deepcopy(r) for r in rng.sample(buckets[k], q))
            if len(sampled) < target_n:
                picked_ids = {r["pid"] for r in sampled}
                leftover = [r for r in eligible if r["pid"] not in picked_ids]
                sampled.extend(copy.deepcopy(r) for r in rng.sample(leftover, target_n - len(sampled)))
            mode = f"stratified:{col}"
        else:
            sampled = [copy.deepcopy(r) for r in rng.sample(eligible, target_n)]

        return {
            "ok": True,
            "dataset_id": entry["dataset_id"],
            "mode": mode,
            "count": len(sampled),
            "pids": [r["pid"] for r in sampled],
            "records": sampled,
            "missing_pids": [],
            "breakdown": _compute_breakdown(sampled, extra_col=stratify_by),
            "warnings": warnings,
        }


_DEFAULT_REGISTRY = PersonDBRegistry()


def get_default_registry() -> PersonDBRegistry:
    """Return the process-wide default ``PersonDBRegistry`` singleton."""
    return _DEFAULT_REGISTRY


def sample_persondb(
    dataset_id: str,
    *,
    n: int = 50,
    selected_pids: list[str] | None = None,
    filters: dict[str, Any] | None = None,
    stratify_by: str | None = None,
    seed: int = 2026,
    registry: PersonDBRegistry | None = None,
) -> dict[str, Any]:
    """Sample records from any registered PersonDB strictly by ``pid`` or filters/stratification."""
    reg = registry if registry is not None else _DEFAULT_REGISTRY
    return reg.sample_persondb(
        dataset_id,
        n=n,
        selected_pids=selected_pids,
        filters=filters,
        stratify_by=stratify_by,
        seed=seed,
    )


__all__ = [
    "BUILTIN_DATASET_ID",
    "LEGACY_BUILTIN_DATASET_IDS",
    "DATASET_ID_ALIASES",
    "DATABASE_BENCHMARKS",
    "BUILTIN_FACET_METADATA",
    "NEMOTRON_ALIGNMENT_SCHEMA",
    "ID_ALIASES",
    "CONTEXT_ALIASES",
    "resolve_dataset_id",
    "decode_columnar_bundle",
    "PersonDBRegistry",
    "get_default_registry",
    "parse_persondb_file",
    "sample_persondb",
    "generate_template_csv",
]
