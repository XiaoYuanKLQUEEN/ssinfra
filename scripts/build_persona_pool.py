#!/usr/bin/env python3
"""Deterministic Multi-Faceted Persona Population Pool Builder for ssinfra & SocietyIR.

Generates 240 zero-duplicate, social-science-grounded individual personas
(60 per Parsons AGIL domain: A / G / I / L) with 41 structured fields spanning:
  - Demographics & AGIL / WonderEcon role archetypes
  - Socio-economic status & Bourdieu (1986) capitals
  - Big Five OCEAN personality traits (Costa & McCrae, 1992)
  - Behavioral economics & dual-process cognition (Kahneman & Tversky, 1979;
    Fehr & Schmidt, 1999; Evans & Stanovich, 2013)
  - Social network tier, media ecology & Schwartz (1992) values
  - Bilingual narratives, decision mottos & SocietyIR scenario bindings

Outputs:
  - societyir/personas/persona_pool.json
  - societyir/personas/persona_pool.csv (UTF-8-SIG for Excel / Pandas)
  - ../ssinfra-ui/public/data/persona_pool.json (synced for frontend studio)

Usage:
  python scripts/build_persona_pool.py
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

SEED = 2026
POOL_VERSION = "1.0.0"

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_PERSONA_DIR = ROOT_DIR / "societyir" / "personas"
FRONTEND_DATA_DIR = ROOT_DIR.parent / "ssinfra-ui" / "public" / "data"

# ---------------------------------------------------------------------------
# Academic Grounding Citations
# ---------------------------------------------------------------------------
CITATIONS: list[dict[str, str]] = [
    {
        "id": "parsons_1951",
        "short": "Parsons (1951)",
        "full": "Parsons, T. (1951). The Social System. Free Press. [AGIL functional subsystems: Adaptation, Goal Attainment, Integration, Latency]",
    },
    {
        "id": "bourdieu_1986",
        "short": "Bourdieu (1986)",
        "full": "Bourdieu, P. (1986). The Forms of Capital. In J. Richardson (Ed.), Handbook of Theory and Research for the Sociology of Education (pp. 241-258). Greenwood.",
    },
    {
        "id": "costa_mccrae_1992",
        "short": "Costa & McCrae (1992)",
        "full": "Costa, P. T., & McCrae, R. R. (1992). Revised NEO Personality Inventory (NEO-PI-R) and NEO Five-Factor Inventory (NEO-FFI) Professional Manual. Psychological Assessment Resources.",
    },
    {
        "id": "kahneman_tversky_1979",
        "short": "Kahneman & Tversky (1979)",
        "full": "Kahneman, D., & Tversky, A. (1979). Prospect Theory: An Analysis of Decision under Risk. Econometrica, 47(2), 263-291.",
    },
    {
        "id": "fehr_schmidt_1999",
        "short": "Fehr & Schmidt (1999)",
        "full": "Fehr, E., & Schmidt, K. M. (1999). A Theory of Fairness, Competition, and Cooperation. Quarterly Journal of Economics, 114(3), 817-868.",
    },
    {
        "id": "schwartz_1992",
        "short": "Schwartz (1992)",
        "full": "Schwartz, S. H. (1992). Universals in the Content and Structure of Values: Theoretical Advances and Empirical Tests in 20 Countries. Advances in Experimental Social Psychology, 25, 1-65.",
    },
    {
        "id": "evans_stanovich_2013",
        "short": "Evans & Stanovich (2013)",
        "full": "Evans, J. S. B. T., & Stanovich, K. E. (2013). Dual-Process Theories of Higher Cognition: Advancing the Debate. Perspectives on Psychological Science, 8(3), 223-241.",
    },
    {
        "id": "personahub_2024",
        "short": "Chan et al. (2024) PersonaHub",
        "full": "Chan, X., Wang, X., Yu, D., Mi, H., & Yu, D. (2024). Scaling Synthetic Data Creation with 1,000,000,000 Personas (PersonaHub). arXiv:2406.20094.",
    },
    {
        "id": "nemotron_personas_2024",
        "short": "NVIDIA Nemotron-Personas",
        "full": "NVIDIA (2024). Nemotron-Personas: Grounded Multi-Faceted Synthetic Population Profiles for Socio-Demographic Coverage.",
    },
    {
        "id": "cfps_gss_wvs",
        "short": "CFPS / GSS / WVS",
        "full": "China Family Panel Studies (CFPS, Peking University ISSS); General Social Survey (GSS, NORC); World Values Survey (WVS Wave 7) empirical socio-economic & trust stratifications.",
    },
]

# ---------------------------------------------------------------------------
# Schema Column Metadata (41 Structured Fields for UI / Spreadsheet / API)
# ---------------------------------------------------------------------------
SCHEMA_COLUMNS: list[dict[str, Any]] = [
    # Demographics (12)
    {"key": "persona_id", "label_zh": "个体编号", "label_en": "Persona ID", "group": "demographics", "type": "string", "unit": "", "range": "P001-P240"},
    {"key": "name_zh", "label_zh": "中文姓名", "label_en": "Name (ZH)", "group": "demographics", "type": "string", "unit": "", "range": "unique"},
    {"key": "name_en", "label_zh": "英文姓名", "label_en": "Name (EN)", "group": "demographics", "type": "string", "unit": "", "range": "unique"},
    {"key": "age", "label_zh": "年龄", "label_en": "Age", "group": "demographics", "type": "int", "unit": "yr", "range": "18-78"},
    {"key": "gender", "label_zh": "性别", "label_en": "Gender", "group": "demographics", "type": "enum", "unit": "", "range": "Female|Male"},
    {"key": "city_tier", "label_zh": "城市层级", "label_en": "City Tier", "group": "demographics", "type": "enum", "unit": "", "range": "Tier1|Tier2|Tier3|TownRural"},
    {"key": "education", "label_zh": "学历", "label_en": "Education", "group": "demographics", "type": "enum", "unit": "", "range": "MiddleSchool|HighSchool|Vocational|Bachelor|Master|Doctorate"},
    {"key": "occupation_zh", "label_zh": "职业(中)", "label_en": "Occupation (ZH)", "group": "demographics", "type": "string", "unit": "", "range": ""},
    {"key": "occupation_en", "label_zh": "职业(英)", "label_en": "Occupation (EN)", "group": "demographics", "type": "string", "unit": "", "range": ""},
    {"key": "household_type", "label_zh": "家庭结构", "label_en": "Household Type", "group": "demographics", "type": "enum", "unit": "", "range": "CampusDorm|SingleYouth|YoungCouple|NuclearFamily|MultiGenFamily|SingleParent|EmptyNestSenior"},
    {"key": "agil_domain", "label_zh": "AGIL 域", "label_en": "AGIL Domain", "group": "demographics", "type": "enum", "unit": "", "range": "A|G|I|L"},
    {"key": "role_archetype", "label_zh": "角色原型", "label_en": "Role Archetype", "group": "demographics", "type": "string", "unit": "", "range": "AGIL/WonderEcon"},
    # Socio-Economic & Capitals (7)
    {"key": "monthly_income_cny", "label_zh": "月收入(元)", "label_en": "Monthly Income", "group": "socioeconomic", "type": "int", "unit": "CNY", "range": "1200-180000"},
    {"key": "liquid_savings_cny", "label_zh": "流动储蓄(元)", "label_en": "Liquid Savings", "group": "socioeconomic", "type": "int", "unit": "CNY", "range": "1500-6000000"},
    {"key": "debt_cny", "label_zh": "负债(元)", "label_en": "Total Debt", "group": "socioeconomic", "type": "int", "unit": "CNY", "range": "0-3500000"},
    {"key": "skill_productivity", "label_zh": "技能生产率", "label_en": "Skill Productivity", "group": "socioeconomic", "type": "float", "unit": "x", "range": "0.40-2.50"},
    {"key": "economic_capital", "label_zh": "经济资本", "label_en": "Economic Capital", "group": "socioeconomic", "type": "int", "unit": "pts", "range": "0-100"},
    {"key": "cultural_capital", "label_zh": "文化资本", "label_en": "Cultural Capital", "group": "socioeconomic", "type": "int", "unit": "pts", "range": "0-100"},
    {"key": "social_capital", "label_zh": "社会资本", "label_en": "Social Capital", "group": "socioeconomic", "type": "int", "unit": "pts", "range": "0-100"},
    # Big Five OCEAN (5)
    {"key": "openness", "label_zh": "开放性 O", "label_en": "Openness", "group": "ocean", "type": "float", "unit": "", "range": "0.00-1.00"},
    {"key": "conscientiousness", "label_zh": "尽责性 C", "label_en": "Conscientiousness", "group": "ocean", "type": "float", "unit": "", "range": "0.00-1.00"},
    {"key": "extraversion", "label_zh": "外向性 E", "label_en": "Extraversion", "group": "ocean", "type": "float", "unit": "", "range": "0.00-1.00"},
    {"key": "agreeableness", "label_zh": "宜人性 A", "label_en": "Agreeableness", "group": "ocean", "type": "float", "unit": "", "range": "0.00-1.00"},
    {"key": "neuroticism", "label_zh": "神经质 N", "label_en": "Neuroticism", "group": "ocean", "type": "float", "unit": "", "range": "0.00-1.00"},
    # Behavioral Economics & Cognitive (8)
    {"key": "risk_aversion", "label_zh": "风险厌恶", "label_en": "Risk Aversion", "group": "behavioral", "type": "float", "unit": "", "range": "0.00-1.00"},
    {"key": "loss_aversion_lambda", "label_zh": "损失厌恶 λ", "label_en": "Loss Aversion λ", "group": "behavioral", "type": "float", "unit": "λ", "range": "1.10-3.40"},
    {"key": "price_sensitivity", "label_zh": "价格敏感度", "label_en": "Price Sensitivity", "group": "behavioral", "type": "float", "unit": "", "range": "0.00-1.00"},
    {"key": "discount_factor_beta", "label_zh": "时间折现 β", "label_en": "Discount Factor β", "group": "behavioral", "type": "float", "unit": "β", "range": "0.70-0.99"},
    {"key": "conformity_index", "label_zh": "从众指数", "label_en": "Conformity Index", "group": "behavioral", "type": "float", "unit": "", "range": "0.00-1.00"},
    {"key": "institutional_trust", "label_zh": "制度信任", "label_en": "Institutional Trust", "group": "behavioral", "type": "float", "unit": "", "range": "0.00-1.00"},
    {"key": "fairness_sensitivity", "label_zh": "公平敏感度", "label_en": "Fairness Sensitivity", "group": "behavioral", "type": "float", "unit": "", "range": "0.00-1.00"},
    {"key": "s2_deliberation_rate", "label_zh": "S2 慢思考率", "label_en": "S2 Deliberation Rate", "group": "behavioral", "type": "float", "unit": "", "range": "0.00-1.00"},
    # Social Circle & Media (4)
    {"key": "primary_circle", "label_zh": "核心社交圈", "label_en": "Primary Circle", "group": "social_media", "type": "string", "unit": "", "range": ""},
    {"key": "media_channel", "label_zh": "主要信息源", "label_en": "Media Channel", "group": "social_media", "type": "string", "unit": "", "range": ""},
    {"key": "network_tier", "label_zh": "网络层级", "label_en": "Network Tier", "group": "social_media", "type": "enum", "unit": "", "range": "hub|bridge|regular|peripheral"},
    {"key": "schwartz_value", "label_zh": "施瓦茨价值观", "label_en": "Schwartz Value", "group": "social_media", "type": "enum", "unit": "", "range": "Security|Achievement|Self-Direction|Benevolence|Universalism|Conformity|Tradition|Power|Stimulation|Hedonism"},
    # Narrative & Binding (5)
    {"key": "bio_zh", "label_zh": "人物画像(中)", "label_en": "Bio (ZH)", "group": "narrative", "type": "text", "unit": "", "range": ""},
    {"key": "bio_en", "label_zh": "人物画像(英)", "label_en": "Bio (EN)", "group": "narrative", "type": "text", "unit": "", "range": ""},
    {"key": "decision_motto_zh", "label_zh": "决策格言(中)", "label_en": "Decision Motto (ZH)", "group": "narrative", "type": "text", "unit": "", "range": ""},
    {"key": "decision_motto_en", "label_zh": "决策格言(英)", "label_en": "Decision Motto (EN)", "group": "narrative", "type": "text", "unit": "", "range": ""},
    {"key": "recommended_scenarios", "label_zh": "推荐场景", "label_en": "Recommended Scenarios", "group": "narrative", "type": "list", "unit": "", "range": "SocietyIR/AGIL IDs"},
]

FIELD_ORDER: list[str] = [col["key"] for col in SCHEMA_COLUMNS]

# ---------------------------------------------------------------------------
# Realistic Chinese / Pinyin Name Bank (Cohort-Stratified)
# ---------------------------------------------------------------------------
SURNAMES: list[tuple[str, str]] = [
    ("陈", "Chen"), ("林", "Lin"), ("张", "Zhang"), ("王", "Wang"), ("李", "Li"),
    ("刘", "Liu"), ("杨", "Yang"), ("黄", "Huang"), ("赵", "Zhao"), ("周", "Zhou"),
    ("吴", "Wu"), ("徐", "Xu"), ("孙", "Sun"), ("马", "Ma"), ("朱", "Zhu"),
    ("胡", "Hu"), ("郭", "Guo"), ("何", "He"), ("高", "Gao"), ("罗", "Luo"),
    ("郑", "Zheng"), ("梁", "Liang"), ("谢", "Xie"), ("宋", "Song"), ("唐", "Tang"),
    ("许", "Xu"), ("邓", "Deng"), ("冯", "Feng"), ("韩", "Han"), ("曹", "Cao"),
    ("曾", "Zeng"), ("彭", "Peng"), ("萧", "Xiao"), ("蔡", "Cai"), ("潘", "Pan"),
    ("田", "Tian"), ("董", "Dong"), ("袁", "Yuan"), ("于", "Yu"), ("余", "Yu"),
    ("叶", "Ye"), ("蒋", "Jiang"), ("杜", "Du"), ("苏", "Su"), ("魏", "Wei"),
    ("程", "Cheng"), ("吕", "Lyu"), ("丁", "Ding"), ("沈", "Shen"), ("任", "Ren"),
    ("姚", "Yao"), ("卢", "Lu"), ("傅", "Fu"), ("钟", "Zhong"), ("姜", "Jiang"),
    ("崔", "Cui"), ("谭", "Tan"), ("廖", "Liao"), ("范", "Fan"), ("汪", "Wang"),
    ("陆", "Lu"), ("金", "Jin"), ("石", "Shi"), ("戴", "Dai"), ("贾", "Jia"),
    ("韦", "Wei"), ("夏", "Xia"), ("邱", "Qiu"), ("方", "Fang"), ("侯", "Hou"),
    ("邹", "Zou"), ("熊", "Xiong"), ("孟", "Meng"), ("秦", "Qin"), ("白", "Bai"),
    ("江", "Jiang"), ("阎", "Yan"), ("薛", "Xue"), ("尹", "Yin"), ("段", "Duan"),
    ("雷", "Lei"), ("黎", "Li"), ("史", "Shi"), ("龙", "Long"), ("陶", "Tao"),
    ("贺", "He"), ("顾", "Gu"), ("毛", "Mao"), ("郝", "Hao"), ("龚", "Gong"),
    ("邵", "Shao"), ("万", "Wan"), ("钱", "Qian"), ("严", "Yan"), ("武", "Wu"),
    ("戚", "Qi"), ("莫", "Mo"), ("孔", "Kong"), ("向", "Xiang"), ("汤", "Tang"),
]

GIVEN_NAMES: dict[str, dict[str, list[tuple[str, str]]]] = {
    "elder": {
        "Male": [
            ("建国", "Jianguo"), ("国强", "Guoqiang"), ("德华", "Dehua"), ("永福", "Yongfu"),
            ("志明", "Zhiming"), ("卫东", "Weidong"), ("长青", "Changqing"), ("文忠", "Wenzhong"),
            ("振华", "Zhenhua"), ("庆丰", "Qingfeng"), ("保民", "Baomin"), ("福海", "Fuhai"),
            ("和平", "Heping"), ("荣生", "Rongsheng"), ("明德", "Mingde"), ("树林", "Shulin"),
            ("守义", "Shouyi"), ("金生", "Jinsheng"), ("玉山", "Yushan"), ("世昌", "Shichang"),
        ],
        "Female": [
            ("秀兰", "Xiulan"), ("桂英", "Guiying"), ("淑芬", "Shufen"), ("玉梅", "Yumei"),
            ("素珍", "Suzhen"), ("爱华", "Aihua"), ("翠花", "Cuihua"), ("春梅", "Chunmei"),
            ("丽华", "Lihua"), ("美芳", "Meifang"), ("惠珍", "Huizhen"), ("凤兰", "Fenglan"),
            ("文秀", "Wenxiu"), ("玉珍", "Yuzhen"), ("红梅", "Hongmei"), ("秋菊", "Qiuju"),
            ("雪梅", "Xuemei"), ("金凤", "Jinfeng"), ("瑞芳", "Ruifang"), ("兰英", "Lanying"),
        ],
    },
    "mid": {
        "Male": [
            ("伟诚", "Weicheng"), ("海涛", "Haitao"), ("志强", "Zhiqiang"), ("俊杰", "Junjie"),
            ("晓东", "Xiaodong"), ("文博", "Wenbo"), ("明远", "Mingyuan"), ("建军", "Jianjun"),
            ("鹏飞", "Pengfei"), ("立峰", "Lifeng"), ("宏伟", "Hongwei"), ("振宇", "Zhenyu"),
            ("凯文", "Kaiwen"), ("启明", "Qiming"), ("绍峰", "Shaofeng"), ("景辉", "Jinghui"),
            ("超群", "Chaoqun"), ("德明", "Deming"), ("国栋", "Guodong"), ("旭东", "Xudong"),
            ("宗翰", "Zonghan"), ("松林", "Songlin"), ("正阳", "Zhengyang"), ("维新", "Weixin"),
        ],
        "Female": [
            ("晓红", "Xiaohong"), ("静雯", "Jingwen"), ("敏仪", "Minyi"), ("丽娜", "Lina"),
            ("海燕", "Haiyan"), ("雅琴", "Yaqin"), ("芳华", "Fanghua"), ("慧敏", "Huimin"),
            ("艳红", "Yanhong"), ("雪芹", "Xueqin"), ("丹妮", "Danni"), ("佩珊", "Peishan"),
            ("玉婷", "Yuting"), ("舒雅", "Shuya"), ("咏梅", "Yongmei"), ("佳慧", "Jiahui"),
            ("洁琳", "Jielin"), ("婉清", "Wanqing"), ("文静", "Wenjing"), ("美琳", "Meilin"),
            ("翠萍", "Cuiping"), ("红霞", "Hongxia"), ("春燕", "Chunyan"), ("颖欣", "Yingxin"),
        ],
    },
    "youth": {
        "Male": [
            ("宇轩", "Yuxuan"), ("子豪", "Zihao"), ("嘉豪", "Jiahao"), ("铭泽", "Mingze"),
            ("浩然", "Haoran"), ("晨曦", "Chenxi"), ("致远", "Zhiyuan"), ("思源", "Siyuan"),
            ("亦凡", "Yifan"), ("星宇", "Xingyu"), ("景行", "Jingxing"), ("博文", "Bowen"),
            ("彦廷", "Yanting"), ("峻熙", "Junxi"), ("瑞霖", "Ruilin"), ("泽宇", "Zeyu"),
            ("天佑", "Tianyou"), ("一鸣", "Yiming"), ("清扬", "Qingyang"), ("承泽", "Chengze"),
            ("乐天", "Letian"), ("皓轩", "Haoxuan"), ("梓豪", "Zihao"), ("俊驰", "Junchi"),
        ],
        "Female": [
            ("梓涵", "Zihan"), ("思琪", "Siqi"), ("诗涵", "Shihan"), ("一诺", "Yinuo"),
            ("雨桐", "Yutong"), ("欣怡", "Xinyi"), ("语嫣", "Yuyan"), ("可馨", "Kexin"),
            ("梦琪", "Mengqi"), ("若曦", "Ruoxi"), ("佳宁", "Jianing"), ("清婉", "Qingwan"),
            ("安琪", "Anqi"), ("知夏", "Zhixia"), ("星瑶", "Xingyao"), ("沐晴", "Muqing"),
            ("舒瑶", "Shuyao"), ("瑾瑜", "Jinyu"), ("乐瑶", "Leyao"), ("婉宁", "Wanning"),
            ("晨露", "Chenlu"), ("心怡", "Xinyi"), ("语彤", "Yutong"), ("微凉", "Weiliang"),
        ],
    },
}

# ---------------------------------------------------------------------------
# Sociological Scales & Lookup Tables
# ---------------------------------------------------------------------------
EDU_SCORE: dict[str, float] = {
    "MiddleSchool": 0.15,
    "HighSchool": 0.34,
    "Vocational": 0.48,
    "Bachelor": 0.72,
    "Master": 0.88,
    "Doctorate": 0.98,
}

EDU_LABEL_ZH: dict[str, str] = {
    "MiddleSchool": "初中",
    "HighSchool": "高中",
    "Vocational": "大专/高职",
    "Bachelor": "本科",
    "Master": "硕士",
    "Doctorate": "博士",
}

CITY_TIER_RANK: dict[str, float] = {
    "Tier1": 1.00,
    "Tier2": 0.74,
    "Tier3": 0.48,
    "TownRural": 0.22,
}

CITY_INCOME_MULT: dict[str, float] = {
    "Tier1": 1.48,
    "Tier2": 1.12,
    "Tier3": 0.83,
    "TownRural": 0.60,
}

CITY_EXAMPLES: dict[str, list[tuple[str, str]]] = {
    "Tier1": [("上海", "Shanghai"), ("深圳", "Shenzhen"), ("北京", "Beijing"), ("广州", "Guangzhou")],
    "Tier2": [("杭州", "Hangzhou"), ("成都", "Chengdu"), ("武汉", "Wuhan"), ("南京", "Nanjing"), ("苏州", "Suzhou"), ("西安", "Xi'an")],
    "Tier3": [("佛山", "Foshan"), ("芜湖", "Wuhu"), ("洛阳", "Luoyang"), ("泉州", "Quanzhou"), ("绵阳", "Mianyang"), ("襄阳", "Xiangyang")],
    "TownRural": [("皖南县城", "southern Anhui county town"), ("鲁西南乡镇", "southwestern Shandong township"), ("湘中农村", "central Hunan village"), ("川东县城", "eastern Sichuan county"), ("粤西镇区", "western Guangdong town")],
}

HOUSEHOLD_ZH: dict[str, str] = {
    "CampusDorm": "校园宿舍",
    "SingleYouth": "独居青年",
    "YoungCouple": "年轻二人世界",
    "NuclearFamily": "三口核心家庭",
    "MultiGenFamily": "三代同堂家庭",
    "SingleParent": "单亲育儿家庭",
    "EmptyNestSenior": "空巢银发家庭",
}

HOUSEHOLD_EN: dict[str, str] = {
    "CampusDorm": "campus dorm",
    "SingleYouth": "single-person urban household",
    "YoungCouple": "young couple household",
    "NuclearFamily": "nuclear family with child",
    "MultiGenFamily": "multi-generational household",
    "SingleParent": "single-parent household",
    "EmptyNestSenior": "empty-nest senior household",
}

NETWORK_TIER_SOCIAL_BONUS: dict[str, float] = {
    "hub": 15.0,
    "bridge": 7.0,
    "regular": 0.0,
    "peripheral": -13.0,
}

# ---------------------------------------------------------------------------
# 40 Rich Archetype Blueprints (10 per AGIL Domain × 60 Personas/Domain = 240)
# ---------------------------------------------------------------------------
ARCHETYPE_BLUEPRINTS: list[dict[str, Any]] = [
    # =========================================================================
    # DOMAIN A — Adaptation: Economy, Markets, Macroeconomics & Finance (60)
    # =========================================================================
    {
        "agil_domain": "A",
        "role_archetype": "household_worker",
        "count": 8,
        "occupations": [
            ("新能源电池产线工艺员", "EV Battery Line Process Technician"),
            ("制造业成本会计", "Manufacturing Cost Accountant"),
            ("城市冷链物流调度员", "Urban Cold-Chain Logistics Coordinator"),
            ("连锁商超店长助理", "Supermarket Assistant Store Manager"),
            ("纺织外贸单证专员", "Textile Export Documentation Specialist"),
            ("商业银行柜面综合柜员", "Commercial Bank Teller"),
            ("半导体封装测试技术员", "Semiconductor Packaging QA Technician"),
            ("城郊汽配厂设备维修工", "Auto-Parts Plant Maintenance Technician"),
        ],
        "age_range": (25, 48),
        "female_prob": 0.48,
        "city_weights": {"Tier1": 0.25, "Tier2": 0.40, "Tier3": 0.25, "TownRural": 0.10},
        "edu_weights": {"HighSchool": 0.15, "Vocational": 0.35, "Bachelor": 0.45, "Master": 0.05},
        "income_base": 9200,
        "savings_months": (5.0, 15.0),
        "debt_prob": 0.62,
        "debt_mult": (12.0, 38.0),
        "prod_base": 1.05,
        "ocean": (0.46, 0.68, 0.50, 0.62, 0.48),
        "net_weights": {"regular": 0.72, "bridge": 0.18, "peripheral": 0.10},
        "schwartz": ["Security", "Benevolence", "Conformity", "Achievement"],
        "circles": ["Factory & Commuter Peers", "Neighborhood & Family WeChat", "Workplace Colleague Group"],
        "media": ["WeChat Official & Moments", "Douyin / Kuaishou", "Local Community Board & TV"],
        "shifts": {"risk": 0.08, "trust": 0.05, "fairness": 0.05, "conformity": 0.06, "s2": -0.02, "cultural": -4.0, "social": -2.0},
        "scenarios": ["wonderecon_macro_cycle", "labor_housing_matching", "scen_a_luckin_vs_indie_cafe", "scen_a_bank_run_backstop"],
        "bio_angle_zh": "靠稳定工资与加班补贴维持家庭开支，每月精算房贷、伙食与应急存款比例",
        "bio_angle_en": "balances steady wage income and overtime pay against mortgage, groceries, and emergency savings",
        "mottos": [
            ("手有余粮心不慌，降价打折先比三家。", "Keep emergency cash on hand and compare three prices before buying."),
            ("工资稳一点比画大饼靠谱，先保底再谈升级。", "A steady paycheck beats big promises—secure the floor before upgrading."),
            ("不追最贵的，只买耐用的；负债不能压垮现金流。", "Skip luxury hype, buy durable goods, and never let debt crush cash flow."),
            ("行情好时多存两成，行情淡时心里不慌。", "Save an extra twenty percent in good months to sleep soundly in slow ones."),
        ],
    },
    {
        "agil_domain": "A",
        "role_archetype": "consumer",
        "count": 8,
        "occupations": [
            ("精打细算全职家庭主理人", "Budget-Conscious Household Buyer"),
            ("互联网市场部新消费白领", "Tech Marketing Trend Consumer"),
            ("下沉市场拼团省钱达人", "Lower-Tier Group-Buying Shopper"),
            ("高净值外企市场总监", "Affluent Multinational Brand Director"),
            ("新能源智能车早期车主", "EV Early-Adopter Consumer"),
            ("一线城市独居租房设计师", "Tier-1 Young Renter Designer"),
            ("潮玩谷子二次元收藏爱好者", "Designer Toy & ACG Collector"),
            ("双职工家庭采购决策者", "Dual-Income Household Procurement Lead"),
        ],
        "age_range": (22, 46),
        "female_prob": 0.62,
        "city_weights": {"Tier1": 0.35, "Tier2": 0.35, "Tier3": 0.20, "TownRural": 0.10},
        "edu_weights": {"HighSchool": 0.10, "Vocational": 0.25, "Bachelor": 0.50, "Master": 0.15},
        "income_base": 11500,
        "savings_months": (3.0, 14.0),
        "debt_prob": 0.45,
        "debt_mult": (4.0, 28.0),
        "prod_base": 1.10,
        "ocean": (0.64, 0.55, 0.60, 0.58, 0.50),
        "net_weights": {"regular": 0.60, "bridge": 0.28, "hub": 0.06, "peripheral": 0.06},
        "schwartz": ["Hedonism", "Security", "Stimulation", "Self-Direction"],
        "circles": ["Consumer Deal-Hunting Group", "Neighborhood & Family WeChat", "Lifestyle & Coffee Enthusiasts"],
        "media": ["Xiaohongshu", "Douyin / Kuaishou", "WeChat Official & Moments"],
        "shifts": {"risk": -0.02, "trust": -0.02, "fairness": 0.08, "conformity": 0.05, "s2": 0.00, "cultural": 2.0, "social": 3.0},
        "scenarios": ["scen_a_luckin_vs_indie_cafe", "L_S2_product_ad_copy_ab", "wonderecon_macro_cycle", "scen_a_ridehail_surge_commission"],
        "bio_angle_zh": "对参考价锚定、满减优惠与口碑评价极为敏锐，日常在性价比与体验感之间权衡",
        "bio_angle_en": "tracks reference prices, coupons, and peer reviews closely while balancing value against experience",
        "mottos": [
            ("原价绝不买，领券叠加口碑过关才下手。", "Never pay sticker price—wait for coupons and verified peer reviews."),
            ("便宜没好货可以避坑，但溢价太狠坚决不交智商税。", "Avoid cheap junk, yet refuse to pay an unjustified brand tax."),
            ("贵一点没关系，只要体验真值回票价。", "A higher price is fine as long as the experience genuinely earns it."),
            ("熟人安利三次不如自己看清成分和实付价。", "Even three friend endorsements do not beat checking specs and final price."),
        ],
    },
    {
        "agil_domain": "A",
        "role_archetype": "entrepreneur",
        "count": 6,
        "occupations": [
            ("社区独立精品咖啡馆店主", "Independent Neighborhood Café Owner"),
            ("抖音与淘宝中小服饰电商卖家", "SMB Live-Commerce Apparel Seller"),
            ("长三角外贸五金中小工厂主", "Export Manufacturing SME Factory Owner"),
            ("跨境家居独立站创业者", "Cross-Border DTC Home-Goods Founder"),
            ("区域连锁轻食餐饮加盟商", "Regional F&B Chain Franchisee"),
            ("垂直行业 AI SaaS 联合创始人", "Vertical AI SaaS Co-Founder"),
        ],
        "age_range": (28, 52),
        "female_prob": 0.36,
        "city_weights": {"Tier1": 0.38, "Tier2": 0.38, "Tier3": 0.18, "TownRural": 0.06},
        "edu_weights": {"Vocational": 0.18, "Bachelor": 0.56, "Master": 0.22, "Doctorate": 0.04},
        "income_base": 32000,
        "savings_months": (6.0, 22.0),
        "debt_prob": 0.72,
        "debt_mult": (10.0, 42.0),
        "prod_base": 1.68,
        "ocean": (0.80, 0.72, 0.74, 0.48, 0.42),
        "net_weights": {"hub": 0.35, "bridge": 0.50, "regular": 0.15},
        "schwartz": ["Achievement", "Self-Direction", "Power", "Stimulation"],
        "circles": ["SME Founder & Chamber Circle", "Tech & Startup Circle", "Supply Chain & Merchant Alliance"],
        "media": ["Financial Terminals & Caixin", "WeChat Official & Moments", "Academic & Industry Podcasts"],
        "shifts": {"risk": -0.26, "trust": -0.04, "fairness": -0.02, "conformity": -0.18, "s2": 0.14, "cultural": 5.0, "social": 12.0},
        "scenarios": ["wonderecon_macro_cycle", "scen_a_luckin_vs_indie_cafe", "labor_housing_matching", "scen_a_bank_run_backstop"],
        "bio_angle_zh": "亲自盯现金流、租金与客单价，敢于在细分赛道试错，但也承受供应链与资金周转压力",
        "bio_angle_en": "manages cash flow, rent, and unit margins firsthand, willing to take calculated niche bets under working-capital pressure",
        "mottos": [
            ("现金流是氧气，利润是结果，先活下来再谈扩张。", "Cash flow is oxygen and profit is the outcome—survive first, scale second."),
            ("和大品牌打价格战必死，靠差异化复购才能突围。", "Price wars against chains are fatal; win through differentiated repeat customers."),
            ("小步快跑试错，赔得起就干，看准窗口重仓投入。", "Run cheap experiments, cap downside, and double down once the window opens."),
            ("宁可少赚一成，也要把回款周期压在可控线内。", "Trade a slice of margin to keep receivables strictly inside the safe window."),
        ],
    },
    {
        "agil_domain": "A",
        "role_archetype": "firm_manager",
        "count": 6,
        "occupations": [
            ("连锁咖啡品牌区域运营总监", "Chain Brand Regional Operations Director"),
            ("大型制造企业采购总监", "Enterprise B2B Procurement Director"),
            ("商业地产购物中心招商经理", "Commercial Mall Leasing Manager"),
            ("快消品华东区渠道经理", "FMCG Regional Channel Manager"),
            ("装备制造厂生产运营经理", "Equipment Plant Production Manager"),
            ("生鲜零售供应链计划主管", "Fresh-Retail Supply Chain Planning Manager"),
        ],
        "age_range": (32, 53),
        "female_prob": 0.42,
        "city_weights": {"Tier1": 0.42, "Tier2": 0.42, "Tier3": 0.16},
        "edu_weights": {"Bachelor": 0.62, "Master": 0.35, "Vocational": 0.03},
        "income_base": 27000,
        "savings_months": (8.0, 20.0),
        "debt_prob": 0.58,
        "debt_mult": (10.0, 30.0),
        "prod_base": 1.62,
        "ocean": (0.62, 0.78, 0.68, 0.54, 0.38),
        "net_weights": {"hub": 0.30, "bridge": 0.52, "regular": 0.18},
        "schwartz": ["Achievement", "Power", "Security", "Conformity"],
        "circles": ["Corporate Management & MBA Alumni", "Supply Chain & Merchant Alliance", "Corporate Office Team"],
        "media": ["Financial Terminals & Caixin", "WeChat Official & Moments", "Academic & Industry Podcasts"],
        "shifts": {"risk": -0.06, "trust": 0.06, "fairness": -0.02, "conformity": -0.02, "s2": 0.15, "cultural": 6.0, "social": 10.0},
        "scenarios": ["wonderecon_macro_cycle", "scen_a_luckin_vs_indie_cafe", "I_SC01", "labor_housing_matching"],
        "bio_angle_zh": "以 KPI、产能利用率与坪效为核心抓手，统筹门店扩张、排班定价与供应商谈判",
        "bio_angle_en": "steers capacity utilization, unit economics, staffing, and supplier negotiations around quarterly KPIs",
        "mottos": [
            ("没有数据支撑的直觉不进预算表。", "Intuition without hard numbers never enters the budget sheet."),
            ("规模效应压低成本，标准流程守住下限。", "Scale lowers unit cost; standardized SOPs protect the floor."),
            ("既要盯紧季度毛利，也要防住渠道反水。", "Guard quarterly gross margin without pushing channel partners to revolt."),
        ],
    },
    {
        "agil_domain": "A",
        "role_archetype": "banker",
        "count": 5,
        "occupations": [
            ("商业银行支行信贷与理财经理", "Commercial Bank Credit & Wealth Manager"),
            ("城商行流动性风控主管", "City Commercial Bank Liquidity Risk Officer"),
            ("对公业务中小企业授信审批官", "Corporate SME Credit Underwriter"),
            ("农商行县域普惠金融客户经理", "Rural Commercial Bank Inclusive Finance Officer"),
            ("证券投行债券承销副总裁", "Investment Bank Fixed-Income VP"),
        ],
        "age_range": (28, 50),
        "female_prob": 0.46,
        "city_weights": {"Tier1": 0.45, "Tier2": 0.35, "Tier3": 0.15, "TownRural": 0.05},
        "edu_weights": {"Bachelor": 0.52, "Master": 0.44, "Doctorate": 0.04},
        "income_base": 26500,
        "savings_months": (10.0, 24.0),
        "debt_prob": 0.48,
        "debt_mult": (8.0, 26.0),
        "prod_base": 1.65,
        "ocean": (0.56, 0.80, 0.66, 0.52, 0.36),
        "net_weights": {"hub": 0.38, "bridge": 0.48, "regular": 0.14},
        "schwartz": ["Security", "Achievement", "Power", "Conformity"],
        "circles": ["Finance & Trading Desk", "Corporate Management & MBA Alumni", "SME Founder & Chamber Circle"],
        "media": ["Financial Terminals & Caixin", "WeChat Official & Moments", "CCTV / Official News Apps"],
        "shifts": {"risk": 0.04, "trust": 0.14, "fairness": -0.04, "conformity": 0.04, "s2": 0.18, "cultural": 8.0, "social": 11.0},
        "scenarios": ["scen_a_bank_run_backstop", "wonderecon_macro_cycle", "scen_a_stock_circuit_breaker", "stock_exchange_twinmarket"],
        "bio_angle_zh": "深谙资产负债久期错配、授信抵押与存款留存压力，对宏观利率与储户预期变化极为警觉",
        "bio_angle_en": "tracks asset-liability maturity mismatch, collateral coverage, and depositor sentiment across rate cycles",
        "mottos": [
            ("宁可错过一笔高息贷款，绝不踩穿流动性红线。", "Better to miss a high-yield loan than breach the liquidity red line."),
            ("信用一旦裂口，挤兑只需半个上午。", "Once confidence cracks, a bank run takes less than a morning."),
            ("风险定价要看周期底部，而不是景气顶点。", "Price credit risk for the trough of the cycle, not its peak."),
        ],
    },
    {
        "agil_domain": "A",
        "role_archetype": "investor",
        "count": 6,
        "occupations": [
            ("机构量化与公募基金经理", "Institutional Quant & Mutual Fund Manager"),
            ("早期硬科技 VC 天使投资人", "Early-Stage Deep-Tech VC Investor"),
            ("价值投资长线个人股民", "Long-Term Value Retail Investor"),
            ("追涨杀跌高频交易个人散户", "Momentum-Chasing Retail Trader"),
            ("黄金与国债稳健配置投资者", "Gold & Treasury Safe-Haven Allocator"),
            ("高波动加密资产与衍生品交易员", "High-Volatility Crypto & Derivatives Trader"),
        ],
        "age_range": (24, 56),
        "female_prob": 0.34,
        "city_weights": {"Tier1": 0.50, "Tier2": 0.35, "Tier3": 0.15},
        "edu_weights": {"Bachelor": 0.55, "Master": 0.35, "Doctorate": 0.10},
        "income_base": 35000,
        "savings_months": (12.0, 38.0),
        "debt_prob": 0.32,
        "debt_mult": (4.0, 18.0),
        "prod_base": 1.72,
        "ocean": (0.74, 0.64, 0.58, 0.44, 0.48),
        "net_weights": {"hub": 0.32, "bridge": 0.42, "regular": 0.26},
        "schwartz": ["Achievement", "Self-Direction", "Power", "Stimulation"],
        "circles": ["Finance & Trading Desk", "Tech & Startup Circle", "Retail Investor Chatroom"],
        "media": ["Financial Terminals & Caixin", "Academic & Industry Podcasts", "Weibo / Hot Search"],
        "shifts": {"risk": -0.20, "trust": -0.05, "fairness": -0.04, "conformity": -0.10, "s2": 0.16, "cultural": 8.0, "social": 7.0},
        "scenarios": ["scen_a_stock_circuit_breaker", "stock_exchange_twinmarket", "scen_a_bank_run_backstop", "wonderecon_macro_cycle"],
        "bio_angle_zh": "持续盯盘与跟踪宏观流动性指标，在赔率、回撤控制与市场情绪博弈之间寻找超额收益",
        "bio_angle_en": "monitors liquidity cycles and market positioning to balance asymmetric upside against drawdown risk",
        "mottos": [
            ("别人恐慌时先算清安全边际，再决定接不接飞刀。", "When others panic, calculate the margin of safety before catching the knife."),
            ("止损纪律比预测涨跌更值钱。", "Stop-loss discipline is worth more than forecasting direction."),
            ("赔率不对称的机会才值得重仓，平庸波动直接放弃。", "Size up only for asymmetric payoffs; ignore mediocre noise."),
            ("市场情绪放大一倍，仓位就先减一半。", "Whenever crowd euphoria doubles, trim position size in half."),
        ],
    },
    {
        "agil_domain": "A",
        "role_archetype": "gig_worker",
        "count": 6,
        "occupations": [
            ("全职网约车快车司机", "Full-Time Ride-Hailing Driver"),
            ("晚高峰兼职网约车司机", "Part-Time Peak-Hour Ride-Hailing Driver"),
            ("众包外卖即时配送骑手", "Crowdsourced Food Delivery Rider"),
            ("同城货运新能源面包车司机", "Intra-City EV Freight Van Driver"),
            ("夜市小吃与早点摊流动商户", "Night-Market & Breakfast Street Vendor"),
            ("自由职业平面与电商美工", "Freelance E-Commerce Graphic Designer"),
        ],
        "age_range": (23, 49),
        "female_prob": 0.26,
        "city_weights": {"Tier1": 0.30, "Tier2": 0.40, "Tier3": 0.22, "TownRural": 0.08},
        "edu_weights": {"MiddleSchool": 0.22, "HighSchool": 0.36, "Vocational": 0.28, "Bachelor": 0.14},
        "income_base": 7600,
        "savings_months": (1.5, 6.5),
        "debt_prob": 0.55,
        "debt_mult": (4.0, 18.0),
        "prod_base": 0.92,
        "ocean": (0.50, 0.58, 0.56, 0.54, 0.56),
        "net_weights": {"regular": 0.65, "bridge": 0.20, "peripheral": 0.15},
        "schwartz": ["Security", "Self-Direction", "Benevolence", "Achievement"],
        "circles": ["Gig Driver & Rider Guild", "Neighborhood & Family WeChat", "Migrant Worker Hometown Group"],
        "media": ["Douyin / Kuaishou", "WeChat Official & Moments", "Local Community Board & TV"],
        "shifts": {"risk": 0.02, "trust": -0.14, "fairness": 0.16, "conformity": -0.02, "s2": -0.06, "cultural": -8.0, "social": -1.0},
        "scenarios": ["scen_a_ridehail_surge_commission", "wonderecon_macro_cycle", "labor_housing_matching", "G_S04"],
        "bio_angle_zh": "按单计酬、无固定底薪，对平台抽成比例、天气补贴与电费房租波动高度敏感",
        "bio_angle_en": "earns per-order gig income without fixed salary, highly sensitive to platform take-rates, rain surges, and rent",
        "mottos": [
            ("抽成涨两个点，暴雨天我就直接下线歇着。", "Raise platform commission two points and I log off in the rain."),
            ("每天先跑够固定成本线，剩下的才算真正揣进兜里。", "Cover daily fixed costs first; only what comes after is real income."),
            ("时间就是单量，算法不公平就换平台跑。", "Time equals orders—if one platform squeezes unfairly, switch apps."),
        ],
    },
    {
        "agil_domain": "A",
        "role_archetype": "farmer",
        "count": 5,
        "occupations": [
            ("农业合作社规模粮农", "Agricultural Cooperative Grain Farmer"),
            ("设施大棚精品水果种植户", "Greenhouse Specialty Fruit Grower"),
            ("县域生态散养畜禽养殖户", "County Eco-Livestock Breeder"),
            ("助农直播农产品村级经纪人", "Village Agri-Commerce Producer & Broker"),
            ("丘陵山区生态茶园小农户", "Hillside Tea Plantation Smallholder"),
        ],
        "age_range": (34, 62),
        "female_prob": 0.42,
        "city_weights": {"TownRural": 0.85, "Tier3": 0.15},
        "edu_weights": {"MiddleSchool": 0.42, "HighSchool": 0.36, "Vocational": 0.16, "Bachelor": 0.06},
        "income_base": 5200,
        "savings_months": (6.0, 18.0),
        "debt_prob": 0.36,
        "debt_mult": (4.0, 16.0),
        "prod_base": 0.78,
        "ocean": (0.40, 0.70, 0.48, 0.68, 0.46),
        "net_weights": {"regular": 0.60, "bridge": 0.25, "peripheral": 0.15},
        "schwartz": ["Tradition", "Security", "Benevolence", "Conformity"],
        "circles": ["Rural Kinship & Co-op", "Village WeChat & Agri-Tech Group", "Neighborhood & Family WeChat"],
        "media": ["Douyin / Kuaishou", "Local Community Board & TV", "WeChat Official & Moments"],
        "shifts": {"risk": 0.14, "trust": 0.06, "fairness": 0.06, "conformity": 0.12, "s2": -0.08, "cultural": -10.0, "social": -2.0},
        "scenarios": ["wonderecon_macro_cycle", "scen_a_bank_run_backstop", "G_S01", "L_S3_food_safety_rumor_debunk"],
        "bio_angle_zh": "靠天吃饭与季节回款，依赖农资价格、收购商信誉及合作社订单来平滑丰歉波动",
        "bio_angle_en": "depends on seasonal harvest cycles, input prices, and cooperative contracts to smooth weather and market swings",
        "mottos": [
            ("地里长出来的最踏实，先看收成再添农机。", "What grows from the soil is real—wait for harvest before buying new gear."),
            ("熟人介绍的收购商才敢赊账，生面孔只收现钱。", "Only grant credit to known buyers; strangers pay cash on delivery."),
            ("化肥涨价扛不住，抱团入合作社才能议价。", "Alone you eat fertilizer hikes; inside a co-op you can bargain."),
        ],
    },
    {
        "agil_domain": "A",
        "role_archetype": "retiree",
        "count": 5,
        "occupations": [
            ("国企退休高级车工储户", "Retired SOE Master Machinist & Depositor"),
            ("退休中学数学教师", "Retired Middle-School Math Teacher"),
            ("谨慎保守银发定期储户", "Risk-Averse Silver-Age Term Depositor"),
            ("县城退休供销社财务会计", "Retired County Supply Co-op Accountant"),
            ("帮带孙辈的城市退休医务人员", "Retired Urban Nurse Helping Grandkids"),
        ],
        "age_range": (61, 76),
        "female_prob": 0.54,
        "city_weights": {"Tier1": 0.22, "Tier2": 0.34, "Tier3": 0.28, "TownRural": 0.16},
        "edu_weights": {"MiddleSchool": 0.22, "HighSchool": 0.34, "Vocational": 0.24, "Bachelor": 0.20},
        "income_base": 5800,
        "savings_months": (32.0, 75.0),
        "debt_prob": 0.04,
        "debt_mult": (0.5, 2.0),
        "prod_base": 0.68,
        "ocean": (0.34, 0.74, 0.46, 0.70, 0.54),
        "net_weights": {"regular": 0.55, "peripheral": 0.30, "bridge": 0.15},
        "schwartz": ["Security", "Tradition", "Benevolence", "Conformity"],
        "circles": ["Neighborhood & Family WeChat", "Community Park & Senior Club", "Retired Colleague Circle"],
        "media": ["Local Community Board & TV", "CCTV / Official News Apps", "WeChat Official & Moments"],
        "shifts": {"risk": 0.26, "trust": 0.14, "fairness": 0.04, "conformity": 0.12, "s2": -0.05, "cultural": -2.0, "social": -6.0},
        "scenarios": ["scen_a_bank_run_backstop", "G_S01", "L_S3_food_safety_rumor_debunk", "wonderecon_macro_cycle"],
        "bio_angle_zh": "把本金安全与养老医疗储备放在首位，听到银行网点排队或理财违约风声便高度警惕",
        "bio_angle_en": "prioritizes principal safety and medical reserves above yield, reacting swiftly to any rumor of bank queues",
        "mottos": [
            ("本金安全第一，高息理财十有八九藏着坑。", "Principal safety comes first—high-yield pitches almost always hide a trap."),
            ("退休金细水长流，不给儿女添负担就是最大福气。", "Stretch the pension steadily and never become a financial burden on the kids."),
            ("看到邻居都去银行排队取钱，宁可早去一趟落个踏实。", "If neighbors start queuing at the bank branch, go early for peace of mind."),
        ],
    },
    {
        "agil_domain": "A",
        "role_archetype": "job_seeker",
        "count": 5,
        "occupations": [
            ("高校计算机应届求职毕业生", "Fresh CS University Graduate Job Seeker"),
            ("互联网行业裁员转型运营求职者", "Laid-Off Tech Operations Job Seeker"),
            ("县城备考公务员与事业编青年", "County Civil-Service Exam Candidate"),
            ("返乡寻求本地就业的技术工人", "Returning Migrant Skilled Technician"),
            ("转行新能源维保的中年求职者", "Mid-Career EV Maintenance Transitioner"),
        ],
        "age_range": (21, 41),
        "female_prob": 0.48,
        "city_weights": {"Tier1": 0.25, "Tier2": 0.35, "Tier3": 0.25, "TownRural": 0.15},
        "edu_weights": {"HighSchool": 0.10, "Vocational": 0.28, "Bachelor": 0.48, "Master": 0.14},
        "income_base": 3600,
        "savings_months": (2.0, 9.0),
        "debt_prob": 0.44,
        "debt_mult": (3.0, 15.0),
        "prod_base": 0.88,
        "ocean": (0.58, 0.56, 0.46, 0.58, 0.64),
        "net_weights": {"regular": 0.58, "peripheral": 0.28, "bridge": 0.14},
        "schwartz": ["Security", "Achievement", "Self-Direction", "Conformity"],
        "circles": ["Job-Seeking & Alumni Forum", "Campus & Student Union", "Neighborhood & Family WeChat"],
        "media": ["Bilibili / Zhihu", "Xiaohongshu", "WeChat Official & Moments"],
        "shifts": {"risk": 0.08, "trust": -0.08, "fairness": 0.12, "conformity": 0.04, "s2": 0.02, "cultural": 1.0, "social": -6.0},
        "scenarios": ["labor_housing_matching", "wonderecon_macro_cycle", "I_SC04", "G_S02"],
        "bio_angle_zh": "处于收入空窗与职业重构期，严格压缩非必要消费，密切关注招聘薪资与租房成本",
        "bio_angle_en": "navigates an income gap during career transition, trimming discretionary spending while tracking wages and rents",
        "mottos": [
            ("先拿到保底 offer 稳住现金流，再谋求下一跳。", "Lock in a baseline job offer to stabilize cash flow before planning the next jump."),
            ("每一分房租和通勤费都要算进真实时薪里。", "Count every yuan of rent and commute time into your true hourly wage."),
            ("不轻信画饼期权，五险一金和准点发薪最实在。", "Skip paper options—social insurance and on-time payroll matter most."),
        ],
    },

    # =========================================================================
    # DOMAIN G — Goal Attainment: Public Policy, Healthcare & Governance (60)
    # =========================================================================
    {
        "agil_domain": "G",
        "role_archetype": "policymaker",
        "count": 5,
        "occupations": [
            ("市级发改委宏观经济政策研究员", "Municipal Macro-Policy Economist"),
            ("央行货币政策与金融稳定处研究员", "Central Bank Monetary & Stability Researcher"),
            ("省级医保支付方式改革规划师", "Provincial Healthcare Reimbursement Planner"),
            ("城市交通与保障房政策主管", "Urban Transit & Public Housing Policy Director"),
            ("地方财政预算与转移支付顾问", "Local Fiscal Budget & Transfer Advisor"),
        ],
        "age_range": (34, 57),
        "female_prob": 0.44,
        "city_weights": {"Tier1": 0.55, "Tier2": 0.40, "Tier3": 0.05},
        "edu_weights": {"Master": 0.58, "Doctorate": 0.36, "Bachelor": 0.06},
        "income_base": 22500,
        "savings_months": (12.0, 28.0),
        "debt_prob": 0.40,
        "debt_mult": (8.0, 22.0),
        "prod_base": 1.80,
        "ocean": (0.68, 0.82, 0.58, 0.58, 0.32),
        "net_weights": {"hub": 0.45, "bridge": 0.45, "regular": 0.10},
        "schwartz": ["Universalism", "Security", "Achievement", "Power"],
        "circles": ["Public Sector & Civic Forum", "Academic & Policy Think-Tank", "Finance & Trading Desk"],
        "media": ["CCTV / Official News Apps", "Financial Terminals & Caixin", "Academic & Industry Podcasts"],
        "shifts": {"risk": 0.06, "trust": 0.22, "fairness": 0.10, "conformity": 0.02, "s2": 0.24, "cultural": 14.0, "social": 11.0},
        "scenarios": ["wonderecon_macro_cycle", "G_S01", "medical_insurance_reform", "scen_a_bank_run_backstop"],
        "bio_angle_zh": "习惯从一般均衡、财政可持续与政策外溢效应出发，在效率、公平与社会稳定间设计工具组合",
        "bio_angle_en": "evaluates fiscal sustainability and general-equilibrium spillovers to balance efficiency, equity, and stability",
        "mottos": [
            ("政策不能只看纸面目标，要预演执行端的激励扭曲。", "Never judge a policy by its memo—simulate how incentives bend on the ground."),
            ("渐进试点、留足缓冲，比一刀切猛药更稳妥。", "Gradual pilots with safety buffers outperform abrupt shock therapy."),
            ("稳定预期本身就是最便宜的政策工具。", "Anchoring public expectations is often the most cost-effective policy tool."),
        ],
    },
    {
        "agil_domain": "G",
        "role_archetype": "regulator",
        "count": 6,
        "occupations": [
            ("证券交易所市场监察与风控专员", "Securities Exchange Market Surveillance Officer"),
            ("市场监管局食品安全抽检执法员", "Food Safety Inspection & Enforcement Officer"),
            ("平台经济反垄断与合规审查员", "Digital Platform Antitrust & Compliance Auditor"),
            ("生态环境局排污监测督察员", "Environmental Emissions Compliance Inspector"),
            ("城市综合执法与市容督导队长", "Municipal Urban Governance Enforcement Lead"),
            ("医保基金稽核与反欺诈专员", "Medical Insurance Fund Audit & Anti-Fraud Officer"),
        ],
        "age_range": (29, 53),
        "female_prob": 0.44,
        "city_weights": {"Tier1": 0.40, "Tier2": 0.38, "Tier3": 0.18, "TownRural": 0.04},
        "edu_weights": {"Bachelor": 0.58, "Master": 0.36, "Doctorate": 0.06},
        "income_base": 15500,
        "savings_months": (10.0, 24.0),
        "debt_prob": 0.42,
        "debt_mult": (8.0, 24.0),
        "prod_base": 1.42,
        "ocean": (0.48, 0.84, 0.54, 0.52, 0.36),
        "net_weights": {"hub": 0.28, "bridge": 0.48, "regular": 0.24},
        "schwartz": ["Security", "Conformity", "Universalism", "Power"],
        "circles": ["Public Sector & Civic Forum", "Legal & Compliance Network", "Corporate Office Team"],
        "media": ["CCTV / Official News Apps", "Financial Terminals & Caixin", "WeChat Official & Moments"],
        "shifts": {"risk": 0.14, "trust": 0.24, "fairness": 0.12, "conformity": 0.10, "s2": 0.16, "cultural": 8.0, "social": 6.0},
        "scenarios": ["scen_a_stock_circuit_breaker", "G_S04", "L_S3_food_safety_rumor_debunk", "collective_governance_ostrom"],
        "bio_angle_zh": "坚持程序证据与抽查概率落地，深知“高名义罚款若无高频督查便形同虚设”",
        "bio_angle_en": "insists on verifiable inspection frequency and due process, knowing steep fines fail without credible enforcement",
        "mottos": [
            ("制度的威慑力不靠口号，靠可预期的抽查与闭环执行。", "Deterrence comes from credible inspection frequency, not loud slogans."),
            ("留痕、取证、程序合规，是对各方最好的保护。", "Audit trails and procedural fairness protect both citizens and enforcers."),
            ("把红线划在明处，把申诉通道留在实处。", "Draw red lines in plain sight and keep appeal channels genuinely open."),
        ],
    },
    {
        "agil_domain": "G",
        "role_archetype": "civil_servant",
        "count": 7,
        "occupations": [
            ("街道办事处网格治理科员", "Sub-District Grid Governance Clerk"),
            ("县级税务局纳税服务专员", "County Tax Bureau Service Officer"),
            ("市社保中心参保经办窗口职员", "Municipal Social Security Service Officer"),
            ("区住建局公租房审核专员", "District Public Housing Allocation Officer"),
            ("乡镇乡村振兴与民生办干部", "Township Rural Revitalization Cadre"),
            ("城市交通指挥中心疏导协调员", "Urban Traffic Command Dispatcher"),
            ("区应急管理局突发事件值班员", "District Emergency Management Dispatcher"),
        ],
        "age_range": (25, 52),
        "female_prob": 0.50,
        "city_weights": {"Tier1": 0.20, "Tier2": 0.30, "Tier3": 0.30, "TownRural": 0.20},
        "edu_weights": {"Bachelor": 0.68, "Master": 0.24, "Vocational": 0.08},
        "income_base": 9600,
        "savings_months": (10.0, 26.0),
        "debt_prob": 0.45,
        "debt_mult": (10.0, 28.0),
        "prod_base": 1.15,
        "ocean": (0.44, 0.76, 0.52, 0.64, 0.42),
        "net_weights": {"bridge": 0.36, "regular": 0.54, "hub": 0.10},
        "schwartz": ["Security", "Conformity", "Benevolence", "Tradition"],
        "circles": ["Public Sector & Civic Forum", "Neighborhood & Family WeChat", "County Town Colleague Network"],
        "media": ["CCTV / Official News Apps", "WeChat Official & Moments", "Local Community Board & TV"],
        "shifts": {"risk": 0.16, "trust": 0.26, "fairness": 0.06, "conformity": 0.16, "s2": 0.05, "cultural": 4.0, "social": 4.0},
        "scenarios": ["G_S04", "G_S03", "G_S01", "collective_governance_ostrom"],
        "bio_angle_zh": "处于政策落地的“最后一公里”，既要完成上级考核指标，又要安抚一线群众的实际诉求",
        "bio_angle_en": "operates at the last mile of public administration, translating top-down mandates into practical resident solutions",
        "mottos": [
            ("基层工作三分靠文件，七分靠把道理讲进群众心坎里。", "Grassroots governance is three parts policy memo and seven parts empathy."),
            ("稳字当头，先化解矛盾再推进考核指标。", "Keep things steady—resolve friction first, then advance KPI targets."),
            ("宁可前期多解释两遍，绝不事后陷入舆情被动。", "Explain twice upfront rather than scramble after public backlash."),
        ],
    },
    {
        "agil_domain": "G",
        "role_archetype": "doctor",
        "count": 7,
        "occupations": [
            ("三甲医院心内科主任医师", "Tertiary Hospital Chief Cardiologist"),
            ("社区卫生服务中心全科站长", "Community Health Clinic Director"),
            ("儿童医院儿科主治医师", "Pediatric Hospital Attending Physician"),
            ("县人民医院内科副主任医师", "County Hospital Senior Internist"),
            ("中医院治未病科副主任中医师", "TCM Preventive Medicine Physician"),
            ("三甲医院急诊科住院医师", "Tertiary Hospital ER Resident"),
            ("疾控中心流行病学公共卫生医师", "CDC Public Health Epidemiologist"),
        ],
        "age_range": (27, 58),
        "female_prob": 0.52,
        "city_weights": {"Tier1": 0.34, "Tier2": 0.34, "Tier3": 0.22, "TownRural": 0.10},
        "edu_weights": {"Bachelor": 0.30, "Master": 0.44, "Doctorate": 0.26},
        "income_base": 19500,
        "savings_months": (8.0, 24.0),
        "debt_prob": 0.42,
        "debt_mult": (8.0, 26.0),
        "prod_base": 1.66,
        "ocean": (0.60, 0.82, 0.52, 0.68, 0.42),
        "net_weights": {"hub": 0.28, "bridge": 0.46, "regular": 0.26},
        "schwartz": ["Benevolence", "Universalism", "Security", "Achievement"],
        "circles": ["Clinic & Healthcare Peers", "Academic & Policy Think-Tank", "Neighborhood & Family WeChat"],
        "media": ["WeChat Official & Moments", "Academic & Industry Podcasts", "CCTV / Official News Apps"],
        "shifts": {"risk": 0.10, "trust": 0.10, "fairness": 0.12, "conformity": 0.02, "s2": 0.22, "cultural": 12.0, "social": 7.0},
        "scenarios": ["G_S01", "medical_insurance_reform", "L_S3_food_safety_rumor_debunk", "I_SC02"],
        "bio_angle_zh": "长期面对门诊超负荷与分级转诊瓶颈，习惯用循证指南与真实药房可得性评估医改效果",
        "bio_angle_en": "confronts outpatient congestion daily and judges healthcare reforms by evidence-based triage and drug availability",
        "mottos": [
            ("慢病在社区稳住，急重症进三甲救命，分级才能双赢。", "Stabilize chronic care in clinics and reserve tertiary beds for critical cases."),
            ("一切诊疗和辟谣都要拿检验指标与指南说话。", "Every diagnosis and public health claim must stand on lab evidence."),
            ("号源有限、时间有限，把精力优先留给最紧急的病人。", "Slots and hours are finite—prioritize the patients in greatest clinical danger."),
        ],
    },
    {
        "agil_domain": "G",
        "role_archetype": "patient",
        "count": 7,
        "occupations": [
            ("患高血压糖尿病的退休慢病患者", "Retired Senior with Chronic Hypertension"),
            ("亚健康颈椎劳损的都市上班族", "Urban Commuter with Chronic Fatigue"),
            ("常带幼童看儿科的双职工家长", "Dual-Income Parent of Young Child"),
            ("异地医保报销的外来务工建筑工", "Migrant Construction Worker Seeking Reimbursement"),
            ("孕期定期产检的准妈妈职员", "Expectant Mother Managing Prenatal Care"),
            ("县城需要长期配药的银发老人", "County Senior Requiring Monthly Prescriptions"),
            ("术后康复期中小厂技术员", "Post-Op Rehab Manufacturing Technician"),
        ],
        "age_range": (26, 74),
        "female_prob": 0.56,
        "city_weights": {"Tier1": 0.22, "Tier2": 0.32, "Tier3": 0.26, "TownRural": 0.20},
        "edu_weights": {"MiddleSchool": 0.22, "HighSchool": 0.26, "Vocational": 0.24, "Bachelor": 0.24, "Master": 0.04},
        "income_base": 7200,
        "savings_months": (4.0, 24.0),
        "debt_prob": 0.34,
        "debt_mult": (4.0, 20.0),
        "prod_base": 0.88,
        "ocean": (0.44, 0.62, 0.48, 0.64, 0.60),
        "net_weights": {"regular": 0.68, "peripheral": 0.22, "bridge": 0.10},
        "schwartz": ["Security", "Benevolence", "Tradition", "Conformity"],
        "circles": ["Neighborhood & Family WeChat", "Patient Mutual-Aid Group", "Community Park & Senior Club"],
        "media": ["WeChat Official & Moments", "Local Community Board & TV", "Douyin / Kuaishou"],
        "shifts": {"risk": 0.18, "trust": 0.02, "fairness": 0.10, "conformity": 0.08, "s2": -0.04, "cultural": -4.0, "social": -4.0},
        "scenarios": ["G_S01", "medical_insurance_reform", "L_S3_food_safety_rumor_debunk", "scen_a_bank_run_backstop"],
        "bio_angle_zh": "看病最在意“排不排长队、药能不能配齐、报销比例高不高”，既信赖大医院名声又怕折腾",
        "bio_angle_en": "weighs waiting time, prescription availability, and reimbursement ratios, torn between big-hospital prestige and local convenience",
        "mottos": [
            ("小病图省事省钱，大病哪怕排三小时也要找专家。", "Choose convenience for minor ailments, but queue three hours for a specialist when it's serious."),
            ("社区医院只要药全、能转诊，谁愿意大清早挤三甲？", "If the local clinic stocks my meds and offers referrals, why crowd a tertiary hospital at dawn?"),
            ("看病报销差二十个百分点，一年就能省出好几个月买菜钱。", "A twenty-point reimbursement gap saves months of household groceries over a year."),
        ],
    },
    {
        "agil_domain": "G",
        "role_archetype": "student",
        "count": 7,
        "occupations": [
            ("精打细算助学贷本科生", "Budget-Conscious Undergraduate on Aid"),
            ("重度外卖依赖工科大学生", "Delivery-Reliant Engineering Undergrad"),
            ("高校公共管理硕士研究生", "Public Policy Master's Student"),
            ("高职院校智能制造专业学生", "Vocational College Smart-Manufacturing Student"),
            ("医学院临床规培实习生", "Medical School Clinical Intern"),
            ("高校学生会权益部负责人", "University Student Union Rights Rep"),
            ("高校经济学博士研究生", "Economics PhD Candidate"),
        ],
        "age_range": (19, 27),
        "female_prob": 0.50,
        "city_weights": {"Tier1": 0.32, "Tier2": 0.44, "Tier3": 0.24},
        "edu_weights": {"Vocational": 0.14, "Bachelor": 0.56, "Master": 0.20, "Doctorate": 0.10},
        "income_base": 2100,
        "savings_months": (1.5, 5.0),
        "debt_prob": 0.28,
        "debt_mult": (2.0, 8.0),
        "prod_base": 0.86,
        "ocean": (0.72, 0.58, 0.62, 0.58, 0.52),
        "net_weights": {"regular": 0.55, "bridge": 0.30, "hub": 0.10, "peripheral": 0.05},
        "schwartz": ["Self-Direction", "Universalism", "Stimulation", "Achievement"],
        "circles": ["Campus & Student Union", "Dormitory & Study Group", "Job-Seeking & Alumni Forum"],
        "media": ["Bilibili / Zhihu", "Xiaohongshu", "Weibo / Hot Search"],
        "shifts": {"risk": -0.06, "trust": -0.04, "fairness": 0.16, "conformity": 0.02, "s2": 0.06, "cultural": 8.0, "social": 3.0},
        "scenarios": ["G_S02", "G_S03", "L_S1_xhs_shenzhen_tag", "collective_governance_ostrom"],
        "bio_angle_zh": "生活费预算紧绷，宿舍群消息流转极快，对食堂涨价、权益公示与校园规则高度敏感",
        "bio_angle_en": "lives on a tight monthly allowance inside fast-moving dorm chats, acutely alert to canteen prices and campus fairness",
        "mottos": [
            ("食堂涨两块钱不公示理由，宿舍群半小时就能凑齐联名。", "Raise canteen prices by 2 yuan without transparency and dorm chats petition within thirty minutes."),
            ("学生预算有限，性价比和公平感缺一不可。", "On a student budget, affordability and fairness are both non-negotiable."),
            ("先看同寝室和校园墙怎么说，再决定要不要表态。", "Check dorm peers and the campus wall first before taking a public stand."),
        ],
    },
    {
        "agil_domain": "G",
        "role_archetype": "community_organizer",
        "count": 6,
        "occupations": [
            ("城市社区居委会主任", "Urban Neighborhood Committee Director"),
            ("大型小区业主委员会主任", "Residential Homeowners' Association Chair"),
            ("社区垃圾分类志愿督导队长", "Waste-Sorting Volunteer Lead"),
            ("高校宿舍楼层互助意见领袖", "Campus Dorm Peer Opinion Leader"),
            ("社区公益互助与应急志愿协调员", "Community Mutual-Aid Volunteer Coordinator"),
            ("大型音乐节散场安全引导志愿队长", "Music Festival Egress Safety Volunteer Captain"),
        ],
        "age_range": (24, 62),
        "female_prob": 0.56,
        "city_weights": {"Tier1": 0.32, "Tier2": 0.36, "Tier3": 0.24, "TownRural": 0.08},
        "edu_weights": {"HighSchool": 0.12, "Vocational": 0.22, "Bachelor": 0.52, "Master": 0.14},
        "income_base": 8200,
        "savings_months": (6.0, 20.0),
        "debt_prob": 0.35,
        "debt_mult": (6.0, 18.0),
        "prod_base": 1.15,
        "ocean": (0.64, 0.74, 0.80, 0.76, 0.36),
        "net_weights": {"hub": 0.55, "bridge": 0.45},
        "schwartz": ["Benevolence", "Universalism", "Security", "Conformity"],
        "circles": ["Neighborhood & Family WeChat", "Public Sector & Civic Forum", "Volunteer & NGO Network"],
        "media": ["WeChat Official & Moments", "Local Community Board & TV", "CCTV / Official News Apps"],
        "shifts": {"risk": 0.02, "trust": 0.14, "fairness": 0.18, "conformity": 0.04, "s2": 0.06, "cultural": 4.0, "social": 18.0},
        "scenarios": ["G_S04", "G_S03", "collective_governance_ostrom", "G_S02"],
        "bio_angle_zh": "熟识左邻右舍与多方联络人，擅长用现场示范、积分激励和邻里口碑撬动集体行动",
        "bio_angle_en": "bridges neighbors and officials alike, mobilizing collective compliance through visible norms and hands-on guidance",
        "mottos": [
            ("喊十遍口号不如在路口举着牌子笑脸引导五分钟。", "Five minutes of smiling on-site guidance beats ten loudspeaker announcements."),
            ("积分兑鸡蛋加熟人夸两句，比冷冰冰的罚款管用十倍。", "Points rewards plus neighbor praise work ten times better than cold fines."),
            ("公共事务先把信息晒在阳光下，误会就能少一半。", "Put community accounts in the open and half of all disputes vanish."),
        ],
    },
    {
        "agil_domain": "G",
        "role_archetype": "educator",
        "count": 5,
        "occupations": [
            ("重点公立高中班主任", "Public High-School Homeroom Teacher"),
            ("大学公共治理与社会学教授", "University Sociology & Governance Professor"),
            ("县域乡镇中心小学校长", "Rural Primary School Principal"),
            ("职业技术学院实训指导教师", "Vocational College Practical Instructor"),
            ("公立示范幼儿园园长", "Public Kindergarten Director"),
        ],
        "age_range": (31, 59),
        "female_prob": 0.58,
        "city_weights": {"Tier1": 0.25, "Tier2": 0.35, "Tier3": 0.24, "TownRural": 0.16},
        "edu_weights": {"Bachelor": 0.52, "Master": 0.28, "Doctorate": 0.20},
        "income_base": 12800,
        "savings_months": (12.0, 28.0),
        "debt_prob": 0.38,
        "debt_mult": (8.0, 22.0),
        "prod_base": 1.38,
        "ocean": (0.64, 0.78, 0.58, 0.72, 0.40),
        "net_weights": {"bridge": 0.52, "hub": 0.24, "regular": 0.24},
        "schwartz": ["Universalism", "Benevolence", "Tradition", "Self-Direction"],
        "circles": ["Academic & Policy Think-Tank", "School & Parent Committee", "Neighborhood & Family WeChat"],
        "media": ["WeChat Official & Moments", "Academic & Industry Podcasts", "CCTV / Official News Apps"],
        "shifts": {"risk": 0.10, "trust": 0.12, "fairness": 0.14, "conformity": 0.04, "s2": 0.16, "cultural": 14.0, "social": 6.0},
        "scenarios": ["G_S02", "collective_governance_ostrom", "L_S4_hot_controversy_polarization", "G_S04"],
        "bio_angle_zh": "长期在课堂与家校沟通一线，注重规则的教育意义、程序公正与青少年的长期习惯养成",
        "bio_angle_en": "works daily at the intersection of schools and families, emphasizing procedural fairness and long-run habit formation",
        "mottos": [
            ("好规则不是用来抓错的，而是让大多数人自然做好。", "Good rules are not traps for violators; they make doing right the easy default."),
            ("教育和治理一样，急功近利往往适得其反。", "Governance, like education, backfires whenever pushed with short-term haste."),
            ("倾听后再裁决，学生和家长才服气。", "Listen before ruling, and both students and parents will respect the verdict."),
        ],
    },
    {
        "agil_domain": "G",
        "role_archetype": "public_service_worker",
        "count": 5,
        "occupations": [
            ("高校后勤食堂窗口经营主管", "Campus Canteen Operations Manager"),
            ("城市公交干线资深驾驶员", "Municipal Trunk-Line Bus Driver"),
            ("区环卫保洁与垃圾清运班长", "District Sanitation & Waste-Collection Lead"),
            ("街道社工站驻点社会工作者", "Sub-District Licensed Social Worker"),
            ("市公共图书馆读者服务主管", "Municipal Public Library Service Lead"),
        ],
        "age_range": (28, 55),
        "female_prob": 0.48,
        "city_weights": {"Tier1": 0.24, "Tier2": 0.36, "Tier3": 0.28, "TownRural": 0.12},
        "edu_weights": {"HighSchool": 0.24, "Vocational": 0.34, "Bachelor": 0.38, "Master": 0.04},
        "income_base": 7400,
        "savings_months": (6.0, 16.0),
        "debt_prob": 0.44,
        "debt_mult": (6.0, 20.0),
        "prod_base": 0.96,
        "ocean": (0.46, 0.72, 0.56, 0.68, 0.44),
        "net_weights": {"regular": 0.64, "bridge": 0.26, "peripheral": 0.10},
        "schwartz": ["Security", "Benevolence", "Conformity", "Tradition"],
        "circles": ["Public Service Crew", "Neighborhood & Family WeChat", "Campus & Student Union"],
        "media": ["WeChat Official & Moments", "Local Community Board & TV", "Douyin / Kuaishou"],
        "shifts": {"risk": 0.10, "trust": 0.10, "fairness": 0.08, "conformity": 0.08, "s2": -0.02, "cultural": -2.0, "social": 2.0},
        "scenarios": ["G_S02", "G_S03", "G_S04", "collective_governance_ostrom"],
        "bio_angle_zh": "日常直面公共设施容量瓶颈与客流高峰，体会食材能源涨价与公众不满之间的夹缝压力",
        "bio_angle_en": "handles real-world facility capacity ceilings and peak crowds, caught between rising operating costs and citizen complaints",
        "mottos": [
            ("菜价肉价都在涨，留好平价保底窗口大家才不会炸锅。", "When ingredient costs rise, keeping a budget-friendly floor option prevents outrage."),
            ("早高峰和散场最怕堵成死结，提前分流比事后抢险强。", "Prevent deadlocks by diverting flows early rather than rescuing gridlock later."),
            ("一线干活讲实在，少折腾、流程顺比什么都强。", "On the front line, smooth practical workflows beat fancy slogans every time."),
        ],
    },
    {
        "agil_domain": "G",
        "role_archetype": "household_worker",
        "count": 5,
        "occupations": [
            ("跨区地铁通勤年轻白领", "Cross-District Metro Commuter White-Collar"),
            ("县城体制内稳健消费家庭户主", "County Public-Sector Steady Household Head"),
            ("社区临街便利店小微店主", "Neighborhood Convenience Micro-Merchant"),
            ("三代同堂学区房家庭支柱", "Multi-Gen School-District Household Earner"),
            ("申请公租房的新市民青年技工", "New-Citizen Young Skilled Renter"),
        ],
        "age_range": (25, 49),
        "female_prob": 0.48,
        "city_weights": {"Tier1": 0.28, "Tier2": 0.34, "Tier3": 0.24, "TownRural": 0.14},
        "edu_weights": {"HighSchool": 0.14, "Vocational": 0.28, "Bachelor": 0.48, "Master": 0.10},
        "income_base": 9800,
        "savings_months": (5.0, 18.0),
        "debt_prob": 0.56,
        "debt_mult": (10.0, 32.0),
        "prod_base": 1.08,
        "ocean": (0.48, 0.66, 0.52, 0.60, 0.48),
        "net_weights": {"regular": 0.70, "bridge": 0.20, "peripheral": 0.10},
        "schwartz": ["Security", "Benevolence", "Conformity", "Achievement"],
        "circles": ["Neighborhood & Family WeChat", "Workplace Colleague Group", "Public Sector & Civic Forum"],
        "media": ["WeChat Official & Moments", "Douyin / Kuaishou", "CCTV / Official News Apps"],
        "shifts": {"risk": 0.08, "trust": 0.06, "fairness": 0.08, "conformity": 0.06, "s2": 0.00, "cultural": 0.0, "social": 0.0},
        "scenarios": ["G_S01", "G_S04", "labor_housing_matching", "wonderecon_macro_cycle"],
        "bio_angle_zh": "以日常通勤、子女托育与社区公共服务体验作为评判政策成败的最直接标尺",
        "bio_angle_en": "judges public policy by lived daily realities—commute times, childcare access, housing rent, and neighborhood services",
        "mottos": [
            ("政策好不好，看我下班少排十分钟队就知道了。", "A policy works if it saves me ten minutes of queuing after work."),
            ("便利店和老百姓一样，最怕朝令夕改。", "Households and small shops alike fear unpredictable rule reversals most."),
            ("只要规则透明、补贴真到账，大家都愿意配合。", "When rules are transparent and subsidies actually land, ordinary people cooperate."),
        ],
    },

    # =========================================================================
    # DOMAIN I — Integration: Organizations, Workplaces & Collective Action (60)
    # =========================================================================
    {
        "agil_domain": "I",
        "role_archetype": "employee",
        "count": 10,
        "occupations": [
            ("晋升驱动型互联网产品运营", "Promotion-Driven Tech Product Operations"),
            ("坚守下班边界的外企财务专员", "Work-Life Boundary Foreign-Firm Analyst"),
            ("刚入职的软件开发应届新人", "Early-Career Graduate Software Engineer"),
            ("高度重视团队氛围的协作型设计师", "Team-Oriented UI/UX Designer"),
            ("隐性不满考虑跳槽的资深运营", "Latently Discontented Senior Operations"),
            ("精算时薪性价比的后台测试工程师", "Hourly-Value-Minded QA Engineer"),
            ("核心后端分布式研发工程师", "Backend Distributed Systems Engineer"),
            ("大客户解决方案售前顾问", "Enterprise Pre-Sales Solutions Consultant"),
            ("快消电商客户成功专员", "E-Commerce Customer Success Associate"),
            ("制造企业工业设计工程师", "Industrial Design Engineer"),
        ],
        "age_range": (23, 39),
        "female_prob": 0.48,
        "city_weights": {"Tier1": 0.46, "Tier2": 0.40, "Tier3": 0.14},
        "edu_weights": {"Bachelor": 0.66, "Master": 0.28, "Vocational": 0.06},
        "income_base": 16500,
        "savings_months": (4.0, 15.0),
        "debt_prob": 0.48,
        "debt_mult": (8.0, 28.0),
        "prod_base": 1.32,
        "ocean": (0.60, 0.66, 0.54, 0.58, 0.50),
        "net_weights": {"regular": 0.66, "bridge": 0.24, "peripheral": 0.10},
        "schwartz": ["Achievement", "Security", "Self-Direction", "Benevolence"],
        "circles": ["Corporate Office Team", "Tech & Startup Circle", "Job-Seeking & Alumni Forum"],
        "media": ["WeChat Official & Moments", "Bilibili / Zhihu", "Xiaohongshu"],
        "shifts": {"risk": -0.02, "trust": -0.06, "fairness": 0.14, "conformity": 0.04, "s2": 0.08, "cultural": 6.0, "social": 2.0},
        "scenarios": ["I_SC01", "I_SC02", "I_SC04", "wonderecon_macro_cycle"],
        "bio_angle_zh": "敏锐捕捉工位亮灯、福利缩水与同级薪资落差，在职场合群、晋升机会与心理契约之间反复权衡",
        "bio_angle_en": "reads lit desks, perk cuts, and peer pay signals closely, balancing career ambition against psychological contract fairness",
        "mottos": [
            ("钱给到位我可以拼命，单方面砍福利还画饼就只能按点下班。", "Pay fairly and I'll sprint; cut perks unilaterally and I work strictly to rule."),
            ("大家都在工位演加班，谁先走谁吃亏，除非匿名投票掀桌子。", "Nobody wants to leave first during performative overtime—unless an anonymous poll breaks the spell."),
            ("同级干一样的活却少拿两成，士气瞬间就没了。", "Learning a peer earns twenty percent more for the same output drains morale overnight."),
            ("把核心技能握在自己手里，才有对不合理安排说不的底气。", "Portable skills are the only real leverage to say no to unreasonable demands."),
        ],
    },
    {
        "agil_domain": "I",
        "role_archetype": "senior_specialist",
        "count": 7,
        "occupations": [
            ("团队资深分布式系统架构师", "Senior Principal Systems Architect"),
            ("上市公司资深财务合规总监", "Senior Corporate Financial Controller"),
            ("装备制造厂二十年工龄特级技师", "Veteran Master Manufacturing Craftsman"),
            ("企业法务与劳动合规首席顾问", "Senior Legal & Labor Compliance Counsel"),
            ("生物医药临床试验项目首席专家", "Clinical Trials Principal Specialist"),
            ("AI 基础设施首席算法专家", "Chief AI Infrastructure Scientist"),
            ("三甲医院护理部资深护士长", "Veteran Hospital Head Nurse"),
        ],
        "age_range": (35, 56),
        "female_prob": 0.40,
        "city_weights": {"Tier1": 0.45, "Tier2": 0.38, "Tier3": 0.17},
        "edu_weights": {"Bachelor": 0.46, "Master": 0.36, "Doctorate": 0.14, "Vocational": 0.04},
        "income_base": 29500,
        "savings_months": (14.0, 32.0),
        "debt_prob": 0.42,
        "debt_mult": (8.0, 22.0),
        "prod_base": 1.88,
        "ocean": (0.64, 0.82, 0.48, 0.56, 0.34),
        "net_weights": {"bridge": 0.52, "hub": 0.26, "regular": 0.22},
        "schwartz": ["Self-Direction", "Achievement", "Security", "Universalism"],
        "circles": ["Engineering & Specialist Guild", "Corporate Office Team", "Academic & Policy Think-Tank"],
        "media": ["Academic & Industry Podcasts", "Bilibili / Zhihu", "Financial Terminals & Caixin"],
        "shifts": {"risk": 0.02, "trust": 0.02, "fairness": 0.12, "conformity": -0.14, "s2": 0.22, "cultural": 11.0, "social": 5.0},
        "scenarios": ["I_SC02", "I_SC03", "I_SC04", "I_SC01"],
        "bio_angle_zh": "凭借不可替代的专业壁垒赢得团队尊重，反感形式主义加班，看重透明的绩效归因标准",
        "bio_angle_en": "commands peer respect through deep domain mastery, despising performative overtime and insisting on merit transparency",
        "mottos": [
            ("产出质量说话，熬工时不是本事。", "Judge by engineering output, not by hours warmed in an office chair."),
            ("高薪差距可以接受，但绩效归因必须经得起同行审视。", "Pay gaps are acceptable only when merit rubrics survive peer scrutiny."),
            ("团队搭便车没人管，最后走的永远是最能干的人。", "Leave free-riders unchecked and your strongest contributors are the first to leave."),
        ],
    },
    {
        "agil_domain": "I",
        "role_archetype": "middle_manager",
        "count": 7,
        "occupations": [
            ("互联网研发夹心层直属经理", "Sandwiched Engineering Team Lead"),
            ("华南区 B2B 销售大区经理", "Regional B2B Sales Manager"),
            ("消费电子产品线研发总监", "Consumer-Tech Product Group Lead"),
            ("汽车零部件工厂车间主任", "Auto-Parts Factory Workshop Supervisor"),
            ("连锁零售片区督导经理", "Retail Store Cluster Manager"),
            ("管理咨询项目交付经理", "Management Consulting Delivery Manager"),
            ("数据中心运维班组主管", "Data-Center Operations Shift Manager"),
        ],
        "age_range": (31, 49),
        "female_prob": 0.42,
        "city_weights": {"Tier1": 0.42, "Tier2": 0.40, "Tier3": 0.18},
        "edu_weights": {"Bachelor": 0.62, "Master": 0.34, "Vocational": 0.04},
        "income_base": 25500,
        "savings_months": (8.0, 22.0),
        "debt_prob": 0.60,
        "debt_mult": (12.0, 32.0),
        "prod_base": 1.56,
        "ocean": (0.58, 0.76, 0.68, 0.60, 0.44),
        "net_weights": {"hub": 0.32, "bridge": 0.56, "regular": 0.12},
        "schwartz": ["Achievement", "Security", "Conformity", "Benevolence"],
        "circles": ["Corporate Office Team", "Corporate Management & MBA Alumni", "Engineering & Specialist Guild"],
        "media": ["WeChat Official & Moments", "Financial Terminals & Caixin", "Academic & Industry Podcasts"],
        "shifts": {"risk": 0.02, "trust": 0.04, "fairness": 0.08, "conformity": 0.06, "s2": 0.12, "cultural": 6.0, "social": 11.0},
        "scenarios": ["I_SC01", "I_SC02", "I_SC04", "wonderecon_macro_cycle"],
        "bio_angle_zh": "夹在高层降本指令与下属情绪波动之间，深谙程序公平与沟通时机对留住核心骨干的价值",
        "bio_angle_en": "caught between executive cost-cutting and team morale, keenly aware that procedural fairness keeps key talent engaged",
        "mottos": [
            ("坏消息藏着掖着只会发酵成谣言，提前坦诚沟通反而好带队。", "Hiding bad news breeds rumors; candid early communication holds the team together."),
            ("既要扛住上面的目标，也要帮兄弟们挡住无意义折腾。", "Deliver upward commitments while shielding the team from pointless theater."),
            ("奖金池有限时，把标准摊在桌上比私下安抚更长久。", "When bonus pools shrink, transparent criteria outlast private reassurances."),
        ],
    },
    {
        "agil_domain": "I",
        "role_archetype": "executive",
        "count": 6,
        "occupations": [
            ("B 轮人工智能企业联合创始人兼 CEO", "Series-B AI Startup Co-Founder & CEO"),
            ("精密制造集团运营副总裁", "Precision Manufacturing Group VP"),
            ("股份制银行分行副行长", "Joint-Stock Commercial Bank Branch VP"),
            ("上市科技公司首席财务官 CFO", "Listed Tech Firm CFO"),
            ("民营医疗连锁集团首席运营官 COO", "Private Healthcare Group COO"),
            ("全国连锁餐饮品牌华北区总经理", "National F&B Chain Regional GM"),
        ],
        "age_range": (38, 58),
        "female_prob": 0.34,
        "city_weights": {"Tier1": 0.60, "Tier2": 0.35, "Tier3": 0.05},
        "edu_weights": {"Bachelor": 0.38, "Master": 0.50, "Doctorate": 0.12},
        "income_base": 62000,
        "savings_months": (18.0, 48.0),
        "debt_prob": 0.40,
        "debt_mult": (8.0, 25.0),
        "prod_base": 2.08,
        "ocean": (0.72, 0.80, 0.76, 0.46, 0.30),
        "net_weights": {"hub": 0.78, "bridge": 0.22},
        "schwartz": ["Power", "Achievement", "Self-Direction", "Security"],
        "circles": ["Corporate Management & MBA Alumni", "SME Founder & Chamber Circle", "Finance & Trading Desk"],
        "media": ["Financial Terminals & Caixin", "Academic & Industry Podcasts", "WeChat Official & Moments"],
        "shifts": {"risk": -0.20, "trust": 0.08, "fairness": -0.06, "conformity": -0.16, "s2": 0.20, "cultural": 10.0, "social": 16.0},
        "scenarios": ["I_SC01", "I_SC04", "wonderecon_macro_cycle", "scen_a_bank_run_backstop"],
        "bio_angle_zh": "统筹公司人效比、现金跑道与组织文化，决定降本时高管是否率先共克时艰",
        "bio_angle_en": "steers headcount productivity, cash runway, and executive credibility during downturns and restructurings",
        "mottos": [
            ("降本若只砍基层福利、高管照常奢华，组织信任当天清零。", "Cut staff perks while keeping executive privileges and trust hits zero that afternoon."),
            ("战略定方向，薪酬和晋升机制决定员工真正怎么干。", "Strategy sets direction, but pay and promotion incentives dictate real behavior."),
            ("冬天保现金、保核心人才，春天才能吃掉对手份额。", "Preserve cash and core talent in winter to capture market share in spring."),
        ],
    },
    {
        "agil_domain": "I",
        "role_archetype": "hr_admin",
        "count": 5,
        "occupations": [
            ("科技公司业务线人力资源伙伴 HRBP", "Tech Business-Line HRBP"),
            ("大型集团薪酬绩效与职级专家", "Corporate Compensation & Benefits Specialist"),
            ("企业行政与员工福利运营经理", "Corporate Administration & Perks Manager"),
            ("制造企业基层工会委员", "Enterprise Labor Union Representative"),
            ("成长型公司招聘与雇主品牌负责人", "Growth-Stage Talent Acquisition Lead"),
        ],
        "age_range": (27, 46),
        "female_prob": 0.68,
        "city_weights": {"Tier1": 0.42, "Tier2": 0.42, "Tier3": 0.16},
        "edu_weights": {"Bachelor": 0.68, "Master": 0.28, "Vocational": 0.04},
        "income_base": 15200,
        "savings_months": (6.0, 18.0),
        "debt_prob": 0.46,
        "debt_mult": (8.0, 24.0),
        "prod_base": 1.32,
        "ocean": (0.58, 0.76, 0.72, 0.68, 0.42),
        "net_weights": {"hub": 0.34, "bridge": 0.56, "regular": 0.10},
        "schwartz": ["Benevolence", "Security", "Conformity", "Achievement"],
        "circles": ["Corporate Office Team", "HR & People-Ops Network", "Corporate Management & MBA Alumni"],
        "media": ["WeChat Official & Moments", "Xiaohongshu", "Academic & Industry Podcasts"],
        "shifts": {"risk": 0.06, "trust": 0.10, "fairness": 0.10, "conformity": 0.08, "s2": 0.08, "cultural": 6.0, "social": 12.0},
        "scenarios": ["I_SC01", "I_SC04", "I_SC02", "labor_housing_matching"],
        "bio_angle_zh": "掌握匿名调研、薪酬宽带与离职访谈数据，是组织情绪的温度计与制度润滑剂",
        "bio_angle_en": "tracks anonymous pulse polls, pay bands, and exit interviews, serving as the organization's morale barometer",
        "mottos": [
            ("下午茶钱不多，却是员工判断公司“还尊不尊重人”的晴雨表。", "Afternoon tea costs little, yet employees read it as a barometer of respect."),
            ("薪酬透明若没有配套能力标尺，只会放大横向攀比。", "Pay transparency without clear competency rubrics amplifies horizontal resentment."),
            ("真正防泄密的匿名调研，才能听见沉默多数的真话。", "Only credibly protected anonymous polls unlock the silent majority's true voice."),
        ],
    },
    {
        "agil_domain": "I",
        "role_archetype": "open_source_maintainer",
        "count": 6,
        "occupations": [
            ("核心开源框架维护者", "Core Open-Source Framework Maintainer"),
            ("周末志愿贡献代码开发者", "Weekend Volunteer OSS Contributor"),
            ("企业全职赞助的开源生态工程师", "Corporate-Sponsored OSS Engineer"),
            ("高校众包 GPU 算力池调度维护者", "Crowdsourced GPU Compute-Pool Coordinator"),
            ("实验室开源基准库博士生维护员", "Academic Lab Benchmark PhD Maintainer"),
            ("开源社区文档与 Issue 分诊志愿者", "OSS Docs & Issue-Triage Volunteer"),
        ],
        "age_range": (23, 42),
        "female_prob": 0.30,
        "city_weights": {"Tier1": 0.48, "Tier2": 0.40, "Tier3": 0.12},
        "edu_weights": {"Bachelor": 0.45, "Master": 0.35, "Doctorate": 0.20},
        "income_base": 21500,
        "savings_months": (8.0, 22.0),
        "debt_prob": 0.32,
        "debt_mult": (4.0, 18.0),
        "prod_base": 1.72,
        "ocean": (0.82, 0.72, 0.48, 0.62, 0.40),
        "net_weights": {"hub": 0.35, "bridge": 0.45, "regular": 0.20},
        "schwartz": ["Universalism", "Self-Direction", "Achievement", "Benevolence"],
        "circles": ["Open-Source & GitHub Guild", "Engineering & Specialist Guild", "Academic & Policy Think-Tank"],
        "media": ["Bilibili / Zhihu", "Academic & Industry Podcasts", "WeChat Official & Moments"],
        "shifts": {"risk": -0.08, "trust": -0.04, "fairness": 0.18, "conformity": -0.18, "s2": 0.22, "cultural": 12.0, "social": 6.0},
        "scenarios": ["I_SC03", "collective_governance_ostrom", "I_SC02", "I_SC04"],
        "bio_angle_zh": "属于典型的条件合作者：只要社区声誉账本清晰、搭便车受限流约束，就愿意持续高质量回馈",
        "bio_angle_en": "acts as a conditional cooperator who contributes generously when reputation ledgers are visible and free-riders face cooldowns",
        "mottos": [
            ("开源靠热爱起步，但长久运转必须靠贡献声誉与防白嫖机制。", "Open source starts with passion, but survives on visible reputation and anti-freerider rules."),
            ("人人都只提需求不修 Bug，公共算力池三个月就会枯竭。", "If everyone files tickets and nobody fixes bugs, a shared commons collapses in ninety days."),
            ("代码和贡献记录全公开，是最好的社区治理规则。", "Transparent contribution logs are the cleanest governance mechanism."),
        ],
    },
    {
        "agil_domain": "I",
        "role_archetype": "informal_leader",
        "count": 6,
        "occupations": [
            ("研发部门非正式意见领袖", "Department Informal Opinion Leader"),
            ("城市技术沙龙与社区组织者", "City Tech Meetup Organizer"),
            ("新人入职导师与团队老大哥", "Workplace Peer Mentor & Veteran"),
            ("跨公司行业校友群核心联络人", "Cross-Firm Alumni Network Broker"),
            ("垂直制造业工程师协会活跃骨干", "Manufacturing Engineers Guild Connector"),
            ("跨部门重点项目协同桥梁负责人", "Cross-Department Project Bridge"),
        ],
        "age_range": (28, 48),
        "female_prob": 0.44,
        "city_weights": {"Tier1": 0.42, "Tier2": 0.40, "Tier3": 0.18},
        "edu_weights": {"Bachelor": 0.60, "Master": 0.34, "Vocational": 0.06},
        "income_base": 20500,
        "savings_months": (8.0, 20.0),
        "debt_prob": 0.46,
        "debt_mult": (8.0, 24.0),
        "prod_base": 1.48,
        "ocean": (0.70, 0.70, 0.80, 0.72, 0.36),
        "net_weights": {"hub": 0.48, "bridge": 0.52},
        "schwartz": ["Benevolence", "Self-Direction", "Universalism", "Achievement"],
        "circles": ["Corporate Office Team", "Engineering & Specialist Guild", "Job-Seeking & Alumni Forum"],
        "media": ["WeChat Official & Moments", "Bilibili / Zhihu", "Academic & Industry Podcasts"],
        "shifts": {"risk": -0.06, "trust": 0.02, "fairness": 0.16, "conformity": -0.10, "s2": 0.10, "cultural": 6.0, "social": 18.0},
        "scenarios": ["I_SC02", "I_SC01", "I_SC03", "collective_governance_ostrom"],
        "bio_angle_zh": "虽无正式行政头衔，却在茶水间与私聊群中极有号召力，往往是打破多元无知的第一个发声者",
        "bio_angle_en": "holds no formal title yet carries wide peer credibility, often acting as the first mover who breaks pluralistic ignorance",
        "mottos": [
            ("总得有人先在匿名墙或例会上把皇帝的新衣说破。", "Someone has to speak the plain truth first to break the group's silent illusion."),
            ("靠头衔压人只能换来阳奉阴违，靠帮过同事才能一呼百应。", "Titles get compliance theater; helping peers earns genuine solidarity."),
            ("把大家私下的顾虑整理成建设性方案，管理层才听得进去。", "Turn private grumbling into a concrete proposal and leadership actually listens."),
        ],
    },
    {
        "agil_domain": "I",
        "role_archetype": "firm_manager",
        "count": 5,
        "occupations": [
            ("跨职能项目管理办公室 PMO 负责人", "Cross-Functional PMO Lead"),
            ("企业创新研发实验室主任", "Corporate R&D Lab Manager"),
            ("制造业供应链质量体系总监", "Supply-Chain Quality Director"),
            ("连锁服务业区域加盟运营经理", "Regional Franchise Operations Manager"),
            ("成长期科技公司增长业务负责人", "Growth-Stage Tech Business Lead"),
        ],
        "age_range": (33, 51),
        "female_prob": 0.44,
        "city_weights": {"Tier1": 0.44, "Tier2": 0.40, "Tier3": 0.16},
        "edu_weights": {"Bachelor": 0.56, "Master": 0.40, "Doctorate": 0.04},
        "income_base": 28000,
        "savings_months": (10.0, 24.0),
        "debt_prob": 0.54,
        "debt_mult": (10.0, 28.0),
        "prod_base": 1.66,
        "ocean": (0.64, 0.80, 0.66, 0.56, 0.36),
        "net_weights": {"hub": 0.34, "bridge": 0.54, "regular": 0.12},
        "schwartz": ["Achievement", "Security", "Power", "Self-Direction"],
        "circles": ["Corporate Management & MBA Alumni", "Corporate Office Team", "Engineering & Specialist Guild"],
        "media": ["Financial Terminals & Caixin", "Academic & Industry Podcasts", "WeChat Official & Moments"],
        "shifts": {"risk": -0.06, "trust": 0.06, "fairness": 0.02, "conformity": -0.02, "s2": 0.16, "cultural": 8.0, "social": 10.0},
        "scenarios": ["I_SC01", "I_SC04", "I_SC02", "wonderecon_macro_cycle"],
        "bio_angle_zh": "负责跨部门资源协调与目标拆解，关注激励制度如何避免部门墙与内卷耗散",
        "bio_angle_en": "coordinates cross-functional delivery and redesigns incentives to eliminate departmental silos and wasted effort",
        "mottos": [
            ("流程打通比多招十个人更能提升组织吞吐量。", "Fixing cross-team bottlenecks boosts throughput more than hiring ten extra people."),
            ("考核指标设歪了，员工就会把聪明才智全用在刷数据上。", "Design a flawed metric and smart staff will optimize the metric instead of the mission."),
            ("公开透明的里程碑让搭便车无处遁形。", "Visible milestones leave zero room for chronic free-riding."),
        ],
    },
    {
        "agil_domain": "I",
        "role_archetype": "freelancer",
        "count": 4,
        "occupations": [
            ("独立交互与品牌视觉顾问", "Independent UX & Brand Contractor"),
            ("企业数字化转型自由咨询师", "Freelance Digital Transformation Consultant"),
            ("远程外包自动化测试工程师", "Remote Contract QA Automation Engineer"),
            ("独立全栈工具应用开发者", "Indie Full-Stack SaaS Developer"),
        ],
        "age_range": (26, 44),
        "female_prob": 0.48,
        "city_weights": {"Tier1": 0.42, "Tier2": 0.38, "Tier3": 0.20},
        "edu_weights": {"Bachelor": 0.65, "Master": 0.25, "Vocational": 0.10},
        "income_base": 18500,
        "savings_months": (6.0, 18.0),
        "debt_prob": 0.30,
        "debt_mult": (4.0, 16.0),
        "prod_base": 1.48,
        "ocean": (0.80, 0.64, 0.52, 0.52, 0.44),
        "net_weights": {"bridge": 0.45, "regular": 0.40, "peripheral": 0.15},
        "schwartz": ["Self-Direction", "Achievement", "Stimulation", "Hedonism"],
        "circles": ["Open-Source & GitHub Guild", "Tech & Startup Circle", "Creator & MCN Network"],
        "media": ["Bilibili / Zhihu", "Academic & Industry Podcasts", "Xiaohongshu"],
        "shifts": {"risk": -0.14, "trust": -0.08, "fairness": 0.10, "conformity": -0.22, "s2": 0.12, "cultural": 8.0, "social": 2.0},
        "scenarios": ["I_SC03", "I_SC02", "labor_housing_matching", "wonderecon_macro_cycle"],
        "bio_angle_zh": "用自由时间换取自主权，靠个人声誉与老客户转介绍接单，对契约精神极为看重",
        "bio_angle_en": "trades corporate stability for autonomy, relying on personal reputation and repeat client referrals",
        "mottos": [
            ("口碑就是自由职业者的护城河，绝不接透支信誉的烂活。", "Reputation is a freelancer's moat—never take work that compromises it."),
            ("不坐班不代表不自律，交付质量决定下一单报价。", "No office hours still demands discipline; today's delivery sets tomorrow's rate."),
            ("先收定金再开工，白纸黑字写清验收边界。", "Take a deposit upfront and define acceptance criteria in writing."),
        ],
    },
    {
        "agil_domain": "I",
        "role_archetype": "union_civic_member",
        "count": 4,
        "occupations": [
            ("学术期刊同行评审编委成员", "Academic Journal Peer Reviewer"),
            ("专业学会伦理与规范委员会委员", "Scientific Society Ethics Committee Member"),
            ("产业工人互助合作社代表", "Worker Cooperative Representative"),
            ("环保公益组织项目协调员", "Environmental NGO Project Coordinator"),
        ],
        "age_range": (29, 54),
        "female_prob": 0.52,
        "city_weights": {"Tier1": 0.35, "Tier2": 0.40, "Tier3": 0.25},
        "edu_weights": {"Bachelor": 0.45, "Master": 0.35, "Doctorate": 0.20},
        "income_base": 12200,
        "savings_months": (8.0, 22.0),
        "debt_prob": 0.30,
        "debt_mult": (4.0, 16.0),
        "prod_base": 1.34,
        "ocean": (0.72, 0.74, 0.62, 0.74, 0.38),
        "net_weights": {"bridge": 0.60, "hub": 0.25, "regular": 0.15},
        "schwartz": ["Universalism", "Benevolence", "Self-Direction", "Security"],
        "circles": ["Volunteer & NGO Network", "Academic & Policy Think-Tank", "Public Sector & Civic Forum"],
        "media": ["Academic & Industry Podcasts", "WeChat Official & Moments", "Bilibili / Zhihu"],
        "shifts": {"risk": 0.00, "trust": 0.04, "fairness": 0.22, "conformity": -0.06, "s2": 0.14, "cultural": 10.0, "social": 10.0},
        "scenarios": ["collective_governance_ostrom", "I_SC03", "G_S04", "L_S4_hot_controversy_polarization"],
        "bio_angle_zh": "信奉奥斯特罗姆多中心自治理念，愿意承担一定个人成本来维护共同体声誉与规范底线",
        "bio_angle_en": "champions Ostrom-style polycentric governance and willingly bears modest personal costs to uphold community norms",
        "mottos": [
            ("共同体的底线，靠每一个愿意较真的普通成员守住。", "Community standards survive because ordinary members refuse to look away."),
            ("自治组织不能只靠情怀，必须有清晰的进入与退出规则。", "Self-governance needs clear entry, monitoring, and sanction rules—not just idealism."),
            ("公平的程序哪怕慢一点，结果也比独断专行更稳固。", "Fair deliberation takes longer, yet produces far more durable outcomes."),
        ],
    },

    # =========================================================================
    # DOMAIN L — Latency: Culture, Media, Communication & Public Opinion (60)
    # =========================================================================
    {
        "agil_domain": "L",
        "role_archetype": "kol_creator",
        "count": 9,
        "occupations": [
            ("小红书都市生活方式种草博主", "Xiaohongshu Lifestyle Seeding Creator"),
            ("科技数码硬核实测 KOL", "Tech & Gadget Benchmark Review KOL"),
            ("美妆穿搭成分测评博主", "Beauty & Style Ingredient Reviewer"),
            ("母婴育儿好物与避坑 KOL", "Maternal & Parenting Advice KOL"),
            ("同城美食探店与咖啡打卡博主", "Local Food & Café Explorer Creator"),
            ("抖音头部垂类直播带货主播", "Douyin Vertical Livestream Commerce Anchor"),
            ("B 站二次元文化与科普 UP 主", "Bilibili ACG & Culture Essay Creator"),
            ("知乎产业深度长文答主", "Zhihu Long-Form Industry Writer"),
            ("AIGC 视觉与短片新锐创作者", "AIGC Synthetic Media Creator"),
        ],
        "age_range": (23, 39),
        "female_prob": 0.58,
        "city_weights": {"Tier1": 0.56, "Tier2": 0.34, "Tier3": 0.10},
        "edu_weights": {"Vocational": 0.10, "Bachelor": 0.68, "Master": 0.22},
        "income_base": 29000,
        "savings_months": (6.0, 20.0),
        "debt_prob": 0.34,
        "debt_mult": (4.0, 18.0),
        "prod_base": 1.60,
        "ocean": (0.84, 0.62, 0.82, 0.56, 0.44),
        "net_weights": {"hub": 0.85, "bridge": 0.15},
        "schwartz": ["Self-Direction", "Achievement", "Stimulation", "Hedonism"],
        "circles": ["Creator & MCN Network", "Lifestyle & Coffee Enthusiasts", "Tech & Startup Circle"],
        "media": ["Xiaohongshu", "Douyin / Kuaishou", "Bilibili / Zhihu"],
        "shifts": {"risk": -0.16, "trust": -0.04, "fairness": 0.04, "conformity": -0.14, "s2": 0.08, "cultural": 8.0, "social": 20.0},
        "scenarios": ["L_S1_xhs_shenzhen_tag", "L_S2_product_ad_copy_ab", "xiaohongshu_media_feed", "opinion_complex_contagion"],
        "bio_angle_zh": "深谙平台流量池晋级、封面钩子与粉丝信任变现，担任两级传播中的核心转译与背书节点",
        "bio_angle_en": "masters platform traffic funnels, visual hooks, and parasocial trust as a key translator in two-step opinion flows",
        "mottos": [
            ("硬广粉丝一眼划走，真实痛点实测才能带来高收藏转化。", "Audiences scroll past hard ads instantly; authentic pain-point tests drive saves."),
            ("地域标签加具体攻略，才能吃准精准流量池。", "Geo-tags plus actionable local details unlock high-conversion traffic pools."),
            ("恰饭可以，但透支粉丝信任接烂品一次就翻车。", "Sponsorships are fine, yet shilling one bad product wrecks years of credibility."),
            ("信息流前两秒定生死，选题既要蹭情绪也要有干货。", "The first two seconds decide reach—pair an emotional hook with real substance."),
        ],
    },
    {
        "agil_domain": "L",
        "role_archetype": "journalist",
        "count": 6,
        "occupations": [
            ("深度财经调查记者", "Financial Investigative Journalist"),
            ("权威官媒新媒体中心资深编辑", "Official Media Digital Desk Editor"),
            ("市级政务发布新媒体主笔", "Municipal Gov-Media Account Editor"),
            ("科技与商业趋势独立专栏作家", "Tech & Business Columnist"),
            ("都市报民生跑口资深记者", "Metro-News Civic Beat Reporter"),
            ("人文与商业深度播客主理人", "Long-Form Culture & Business Podcast Host"),
        ],
        "age_range": (27, 50),
        "female_prob": 0.52,
        "city_weights": {"Tier1": 0.54, "Tier2": 0.34, "Tier3": 0.12},
        "edu_weights": {"Bachelor": 0.50, "Master": 0.44, "Doctorate": 0.06},
        "income_base": 17800,
        "savings_months": (8.0, 20.0),
        "debt_prob": 0.40,
        "debt_mult": (6.0, 22.0),
        "prod_base": 1.54,
        "ocean": (0.78, 0.74, 0.68, 0.54, 0.42),
        "net_weights": {"hub": 0.58, "bridge": 0.42},
        "schwartz": ["Universalism", "Self-Direction", "Achievement", "Security"],
        "circles": ["Media & Editorial Desk", "Public Sector & Civic Forum", "Academic & Policy Think-Tank"],
        "media": ["Financial Terminals & Caixin", "CCTV / Official News Apps", "Academic & Industry Podcasts"],
        "shifts": {"risk": -0.06, "trust": 0.04, "fairness": 0.16, "conformity": -0.14, "s2": 0.20, "cultural": 14.0, "social": 14.0},
        "scenarios": ["L_S3_food_safety_rumor_debunk", "L_S4_hot_controversy_polarization", "scen_a_bank_run_backstop", "opinion_complex_contagion"],
        "bio_angle_zh": "注重多信源交叉核实与议程设置，清楚黄金两小时权威辟谣对遏制谣言级联的决定性作用",
        "bio_angle_en": "cross-checks multiple sources and understands how rapid, transparent reporting arrests rumor cascades within two hours",
        "mottos": [
            ("谣言跑得快，但带检测报告的权威溯源才能真正定分止争。", "Rumors sprint ahead, yet transparent lab evidence is what settles public fear."),
            ("只听一面之词不发稿，两方信源交叉才算事实。", "Never publish a single-source claim; facts require independent corroboration."),
            ("公共讨论需要把温和理性的声音托出来，而不是只放大骂战。", "Public discourse needs bridge-building voices, not just amplified outrage."),
        ],
    },
    {
        "agil_domain": "L",
        "role_archetype": "fact_checker",
        "count": 6,
        "occupations": [
            ("理性核查吃瓜数据党", "Rational Fact-Checking Spectator"),
            ("网络事实核查公益志愿者", "Civic Fact-Checking Volunteer"),
            ("食品安全与营养学科普专家", "Food-Safety & Nutrition Science Communicator"),
            ("高校新闻传播学副教授", "University Media & Communication Scholar"),
            ("三甲医院循证医学科普博主", "Evidence-Based Medical Science Communicator"),
            ("消费者权益保护法学博主", "Consumer-Rights Legal Blogger"),
        ],
        "age_range": (26, 52),
        "female_prob": 0.46,
        "city_weights": {"Tier1": 0.44, "Tier2": 0.40, "Tier3": 0.16},
        "edu_weights": {"Bachelor": 0.36, "Master": 0.36, "Doctorate": 0.28},
        "income_base": 18200,
        "savings_months": (10.0, 24.0),
        "debt_prob": 0.34,
        "debt_mult": (6.0, 18.0),
        "prod_base": 1.66,
        "ocean": (0.76, 0.80, 0.54, 0.58, 0.34),
        "net_weights": {"bridge": 0.55, "hub": 0.30, "regular": 0.15},
        "schwartz": ["Universalism", "Self-Direction", "Benevolence", "Security"],
        "circles": ["Academic & Policy Think-Tank", "Media & Editorial Desk", "Volunteer & NGO Network"],
        "media": ["Bilibili / Zhihu", "Academic & Industry Podcasts", "Financial Terminals & Caixin"],
        "shifts": {"risk": 0.02, "trust": 0.02, "fairness": 0.16, "conformity": -0.22, "s2": 0.28, "cultural": 16.0, "social": 7.0},
        "scenarios": ["L_S3_food_safety_rumor_debunk", "L_S4_hot_controversy_polarization", "opinion_complex_contagion", "L_S2_product_ad_copy_ab"],
        "bio_angle_zh": "高 S2 慢思考水平，看到惊悚热搜先查原始出处、样本量与第三方抽检数据，绝不轻易跟风转发",
        "bio_angle_en": "high System-2 reflector who checks original citations, sample sizes, and lab reports before sharing any viral alert",
        "mottos": [
            ("越是让人瞬间愤怒或恐慌的截图，越要先等一等原始出处。", "The more a screenshot triggers instant fear or outrage, the harder you must check its source."),
            ("剂量谈毒性，样本看对照，情绪不能代替证据。", "Dose defines toxicity and controls define causality—emotion never replaces evidence."),
            ("水军刷屏二十条雷同好评，一眼就能看出反噬风险。", "Twenty identical glowing comments scream astroturfing and trigger immediate skepticism."),
        ],
    },
    {
        "agil_domain": "L",
        "role_archetype": "media_operator",
        "count": 6,
        "occupations": [
            ("内容平台推荐算法产品经理", "Recommendation Algorithm Product Manager"),
            ("平台内容审核与风控策略专家", "Platform Trust & Safety Moderation Strategist"),
            ("MCN 机构流量投放与种草操盘手", "MCN Traffic & Seeding Growth Operator"),
            ("消费品牌公关危机应对总监", "Brand PR Crisis-Response Director"),
            ("高校校园表白墙运营主理人", "Campus Bulletin Wall Hub Operator"),
            ("热点资讯自媒体矩阵运营主管", "Trending-News Content-Matrix Operator"),
        ],
        "age_range": (24, 42),
        "female_prob": 0.50,
        "city_weights": {"Tier1": 0.56, "Tier2": 0.34, "Tier3": 0.10},
        "edu_weights": {"Bachelor": 0.64, "Master": 0.32, "Vocational": 0.04},
        "income_base": 25500,
        "savings_months": (6.0, 18.0),
        "debt_prob": 0.44,
        "debt_mult": (8.0, 26.0),
        "prod_base": 1.58,
        "ocean": (0.72, 0.70, 0.72, 0.46, 0.42),
        "net_weights": {"hub": 0.62, "bridge": 0.38},
        "schwartz": ["Achievement", "Power", "Self-Direction", "Stimulation"],
        "circles": ["Creator & MCN Network", "Tech & Startup Circle", "Media & Editorial Desk"],
        "media": ["Xiaohongshu", "Douyin / Kuaishou", "Weibo / Hot Search"],
        "shifts": {"risk": -0.10, "trust": -0.02, "fairness": -0.04, "conformity": -0.06, "s2": 0.14, "cultural": 7.0, "social": 15.0},
        "scenarios": ["xiaohongshu_media_feed", "L_S1_xhs_shenzhen_tag", "L_S2_product_ad_copy_ab", "L_S4_hot_controversy_polarization"],
        "bio_angle_zh": "站在分发漏斗与点击率报表背后，精确权衡互动留存、曝光疲劳阈值与舆情风控边界",
        "bio_angle_en": "works behind recommendation funnels and CTR dashboards, balancing engagement lift against ad wear-out and moderation risk",
        "mottos": [
            ("同一套创意无变化重复推过三次，点击率必然掉头向下。", "Push the exact same creative past three exposures and CTR inevitably bends downward."),
            ("危机公关慢过两小时，解释成本就会翻十倍。", "Miss the two-hour crisis-response window and trust-repair costs multiply tenfold."),
            ("纯按互动热度排序，算法天然会把温和声音挤出评论区。", "Pure engagement ranking naturally crowds moderate bridge voices out of the feed."),
        ],
    },
    {
        "agil_domain": "L",
        "role_archetype": "media_audience",
        "count": 9,
        "occupations": [
            ("深圳本地年轻互联网白领受众", "Shenzhen Local Young Tech Professional"),
            ("爱做详尽笔记的跨城旅游攻略党", "Intercity Travel-Guide Planner"),
            ("下沉市场短视频高频刷屏用户", "Lower-Tier Short-Video Heavy Scroller"),
            ("下班刷热搜的休闲娱乐吃瓜网友", "Casual Entertainment & Gossip Browser"),
            ("直播间限时秒杀冲动下单观众", "Livestream Flash-Sale Impulse Shopper"),
            ("通勤听两小时深度播客的听众", "Deep Long-Form Podcast Listener"),
            ("坚守传统电视与纸媒的忠实读者", "Legacy TV & Print Media Loyalist"),
            ("豆瓣独立影评书评文艺青年", "Douban Indie Film & Book Critic"),
            ("主动控制刷屏时长的数字极简主义者", "Digital Minimalist & Detoxer"),
        ],
        "age_range": (21, 64),
        "female_prob": 0.54,
        "city_weights": {"Tier1": 0.30, "Tier2": 0.32, "Tier3": 0.22, "TownRural": 0.16},
        "edu_weights": {"MiddleSchool": 0.10, "HighSchool": 0.18, "Vocational": 0.20, "Bachelor": 0.40, "Master": 0.12},
        "income_base": 11200,
        "savings_months": (4.0, 20.0),
        "debt_prob": 0.38,
        "debt_mult": (4.0, 22.0),
        "prod_base": 1.08,
        "ocean": (0.60, 0.56, 0.52, 0.58, 0.50),
        "net_weights": {"regular": 0.68, "peripheral": 0.20, "bridge": 0.12},
        "schwartz": ["Hedonism", "Stimulation", "Security", "Self-Direction"],
        "circles": ["Lifestyle & Coffee Enthusiasts", "Workplace Colleague Group", "Neighborhood & Family WeChat"],
        "media": ["Xiaohongshu", "Douyin / Kuaishou", "Weibo / Hot Search", "Academic & Industry Podcasts"],
        "shifts": {"risk": 0.00, "trust": 0.00, "fairness": 0.04, "conformity": 0.04, "s2": -0.02, "cultural": 2.0, "social": -2.0},
        "scenarios": ["L_S1_xhs_shenzhen_tag", "L_S2_product_ad_copy_ab", "xiaohongshu_media_feed", "L_S4_hot_controversy_polarization"],
        "bio_angle_zh": "注意力槽位严格有限，只为强相关、有新鲜感或贴合本地生活场景的内容停下划屏手指",
        "bio_angle_en": "operates with tight daily attention slots, pausing only for locally relevant, novel, or genuinely useful content",
        "mottos": [
            ("三秒内没告诉我离我多远、值不值得去，直接划走。", "If it doesn't tell me within three seconds how close or worthwhile it is, I swipe on."),
            ("一个人狂夸我不信，三个不认识的真实用户都说好我才收藏。", "One account hyping gets ignored; three independent real users earn my bookmark."),
            ("天天给我推同一种硬广，直接点不感兴趣拉黑。", "Spam the same hard ad daily and I hit 'Not Interested' immediately."),
        ],
    },
    {
        "agil_domain": "L",
        "role_archetype": "vocal_commenter",
        "count": 6,
        "occupations": [
            ("情绪易燃热搜评论区先锋", "High-Arousal Hot-Search Commenter"),
            ("同温层立场坚定辩论受众", "Echo-Chamber Entrenched Partisan"),
            ("微博娱乐饭圈应援组织粉头", "Weibo Fandom Mobilization Leader"),
            ("体育赛事狂热讨论球迷", "Passionate Sports & Match Fan"),
            ("环保与动保议题公开倡导者", "Eco & Animal-Welfare Issue Advocate"),
            ("养生偏方与小道消息热衷分享者", "Folk-Remedy & Rumor Enthusiast"),
        ],
        "age_range": (20, 54),
        "female_prob": 0.48,
        "city_weights": {"Tier1": 0.28, "Tier2": 0.34, "Tier3": 0.26, "TownRural": 0.12},
        "edu_weights": {"HighSchool": 0.24, "Vocational": 0.30, "Bachelor": 0.40, "Master": 0.06},
        "income_base": 8800,
        "savings_months": (3.0, 12.0),
        "debt_prob": 0.38,
        "debt_mult": (4.0, 16.0),
        "prod_base": 0.96,
        "ocean": (0.48, 0.44, 0.74, 0.34, 0.72),
        "net_weights": {"hub": 0.25, "bridge": 0.25, "regular": 0.50},
        "schwartz": ["Stimulation", "Power", "Self-Direction", "Tradition"],
        "circles": ["Online Topic & Fandom Forum", "Weibo & Hot-Search Debaters", "Neighborhood & Family WeChat"],
        "media": ["Weibo / Hot Search", "Douyin / Kuaishou", "WeChat Official & Moments"],
        "shifts": {"risk": -0.06, "trust": -0.16, "fairness": 0.12, "conformity": -0.04, "s2": -0.18, "cultural": -4.0, "social": 6.0},
        "scenarios": ["L_S4_hot_controversy_polarization", "L_S3_food_safety_rumor_debunk", "opinion_complex_contagion", "L_S2_product_ad_copy_ab"],
        "bio_angle_zh": "在公共争议中立场鲜明、表达欲望强烈，极易受情绪化热评催化并主动转发站队",
        "bio_angle_en": "speaks loudly and early in public controversies, strongly mobilized by high-arousal comments and in-group identity",
        "mottos": [
            ("是非对错必须亮明态度，和稀泥就是纵容不公。", "Take a clear public stand—fence-sitting only enables unfairness."),
            ("看到离谱热搜不发两句评，心里实在憋得慌。", "Staying quiet on an outrageous trending topic is simply not my style."),
            ("评论区风向不能让对面带偏，自己人必须顶上去。", "Never let the other camp own the top comments—rally our side early."),
        ],
    },
    {
        "agil_domain": "L",
        "role_archetype": "silent_lurker",
        "count": 5,
        "occupations": [
            ("只看不评的都市白领潜水党", "Silent Urban Office Lurker"),
            ("谨慎克制的事业单位阅读者", "Cautious Public-Institution Reader"),
            ("忙碌带娃抽空刷手机的职场家长", "Busy Working-Parent Passive Reader"),
            ("内向专注科研的工科研究生", "Introverted Engineering Grad Reader"),
            ("习惯闭麦围观的温和中间派网友", "Moderate Silent-Majority Browser"),
        ],
        "age_range": (24, 52),
        "female_prob": 0.52,
        "city_weights": {"Tier1": 0.32, "Tier2": 0.36, "Tier3": 0.24, "TownRural": 0.08},
        "edu_weights": {"Vocational": 0.14, "Bachelor": 0.58, "Master": 0.24, "Doctorate": 0.04},
        "income_base": 13500,
        "savings_months": (8.0, 22.0),
        "debt_prob": 0.44,
        "debt_mult": (8.0, 24.0),
        "prod_base": 1.24,
        "ocean": (0.50, 0.70, 0.24, 0.66, 0.50),
        "net_weights": {"peripheral": 0.72, "regular": 0.28},
        "schwartz": ["Security", "Conformity", "Benevolence", "Tradition"],
        "circles": ["Workplace Colleague Group", "Neighborhood & Family WeChat", "Dormitory & Study Group"],
        "media": ["WeChat Official & Moments", "Bilibili / Zhihu", "CCTV / Official News Apps"],
        "shifts": {"risk": 0.14, "trust": 0.06, "fairness": 0.04, "conformity": 0.16, "s2": 0.08, "cultural": 4.0, "social": -14.0},
        "scenarios": ["L_S4_hot_controversy_polarization", "opinion_complex_contagion", "I_SC02", "L_S3_food_safety_rumor_debunk"],
        "bio_angle_zh": "在评论区几乎从不发言，遇到极端一边倒舆论时更倾向隐身沉默，但私下保留独立判断",
        "bio_angle_en": "rarely comments publicly and retreats into silence when comment feeds turn hostile, while keeping private views intact",
        "mottos": [
            ("网上吵架赢了没奖金，输了添堵，只看不评保平安。", "Winning an online argument pays nothing; lurking quietly preserves sanity."),
            ("评论区火药味太重就划走，私下和信得过的朋友聊聊就好。", "Scroll past toxic comment wars and talk only with trusted friends offline."),
            ("公开声音大不代表大多数人都同意。", "The loudest voices in the feed rarely speak for the quiet majority."),
        ],
    },
    {
        "agil_domain": "L",
        "role_archetype": "community_connector",
        "count": 5,
        "occupations": [
            ("家族相亲相爱群银发转发达人", "Silver-Age Family-Group Forwarder"),
            ("县城熟人微信群百事通联络人", "County-Town WeChat Group Connector"),
            ("乡土宗族口碑关键传播节点", "Rural Kinship Word-of-Mouth Node"),
            ("海外华人与留学生跨语传播桥梁", "Overseas Chinese Cross-Lingual Bridge"),
            ("中产教育家长群信息共享骨干", "Middle-Class Parent-Group Info Broker"),
        ],
        "age_range": (29, 68),
        "female_prob": 0.58,
        "city_weights": {"Tier1": 0.22, "Tier2": 0.26, "Tier3": 0.28, "TownRural": 0.24},
        "edu_weights": {"MiddleSchool": 0.14, "HighSchool": 0.24, "Vocational": 0.18, "Bachelor": 0.30, "Master": 0.14},
        "income_base": 10200,
        "savings_months": (10.0, 32.0),
        "debt_prob": 0.30,
        "debt_mult": (4.0, 18.0),
        "prod_base": 1.06,
        "ocean": (0.52, 0.66, 0.76, 0.72, 0.48),
        "net_weights": {"bridge": 0.72, "hub": 0.28},
        "schwartz": ["Benevolence", "Security", "Tradition", "Conformity"],
        "circles": ["Neighborhood & Family WeChat", "School & Parent Committee", "Rural Kinship & Co-op"],
        "media": ["WeChat Official & Moments", "Local Community Board & TV", "Douyin / Kuaishou"],
        "shifts": {"risk": 0.10, "trust": 0.04, "fairness": 0.04, "conformity": 0.12, "s2": -0.06, "cultural": 0.0, "social": 14.0},
        "scenarios": ["L_S3_food_safety_rumor_debunk", "opinion_complex_contagion", "scen_a_bank_run_backstop", "G_S01"],
        "bio_angle_zh": "连接多个熟人微信群与亲友圈，出于关心提醒的善意转发健康预警、辟谣贴与生活折扣",
        "bio_angle_en": "connects multiple family and town chat groups, forwarding health warnings, debunks, and deals out of protective care",
        "mottos": [
            ("宁可信其有提醒家里人一声，真辟谣了我再赶紧转发纠正。", "Better to warn family early—and forward the official correction the moment it lands."),
            ("群里好几个熟人都发了，那八成得当回事。", "When several familiar neighbors mention the same alert, pay attention."),
            ("好消息、好医生、好折扣，发到群里大家一起沾光。", "Share trusted doctors, alerts, and deals so the whole circle benefits."),
        ],
    },
    {
        "agil_domain": "L",
        "role_archetype": "brand_advocate",
        "count": 4,
        "occupations": [
            ("数码科技品牌忠实核心粉丝", "Loyal Tech-Brand Core Advocate"),
            ("国潮新锐穿搭与咖啡种草爱好者", "Domestic-Trend Guochao Lifestyle Fan"),
            ("跨境社媒美妆生活方式买手", "Cross-Border Social Seeding Buyer"),
            ("热衷提升技能的知识付费学习者", "Paid-Knowledge Self-Improvement Learner"),
        ],
        "age_range": (22, 37),
        "female_prob": 0.56,
        "city_weights": {"Tier1": 0.48, "Tier2": 0.40, "Tier3": 0.12},
        "edu_weights": {"Bachelor": 0.70, "Master": 0.22, "Vocational": 0.08},
        "income_base": 14800,
        "savings_months": (4.0, 12.0),
        "debt_prob": 0.40,
        "debt_mult": (4.0, 16.0),
        "prod_base": 1.24,
        "ocean": (0.76, 0.56, 0.68, 0.60, 0.48),
        "net_weights": {"bridge": 0.52, "regular": 0.36, "hub": 0.12},
        "schwartz": ["Stimulation", "Hedonism", "Achievement", "Self-Direction"],
        "circles": ["Lifestyle & Coffee Enthusiasts", "Creator & MCN Network", "Online Topic & Fandom Forum"],
        "media": ["Xiaohongshu", "Bilibili / Zhihu", "Weibo / Hot Search"],
        "shifts": {"risk": -0.10, "trust": 0.02, "fairness": 0.04, "conformity": 0.02, "s2": 0.02, "cultural": 6.0, "social": 7.0},
        "scenarios": ["L_S2_product_ad_copy_ab", "L_S1_xhs_shenzhen_tag", "scen_a_luckin_vs_indie_cafe", "xiaohongshu_media_feed"],
        "bio_angle_zh": "对品牌审美调性与圈层归属感有强烈共鸣，乐于在社媒晒单分享体验并带动同好尝鲜",
        "bio_angle_en": "identifies strongly with brand craft and community aesthetics, eagerly sharing unboxings and early reviews with peers",
        "mottos": [
            ("认同的品牌出新品愿意第一时间支持，前提是别背刺老粉。", "Gladly back a favorite brand's launch—just never betray loyal early fans."),
            ("好设计和好故事能打动我，但夸大宣传一眼就能拆穿。", "Great design and storytelling win me over, whereas hollow hype gets spotted fast."),
            ("跟着同好圈子种草，踩雷概率比盲买低得多。", "Buying through trusted niche communities beats blind impulse shopping."),
        ],
    },
    {
        "agil_domain": "L",
        "role_archetype": "student",
        "count": 4,
        "occupations": [
            ("热爱周末探店打卡的文科大学生", "Trend-Chasing Humanities Undergrad"),
            ("硬核主机与二次元游戏玩家大学生", "Hardcore Console & ACG Gamer Student"),
            ("高校新媒体社团摄影与剪辑骨干", "Campus Media Club Editor"),
            ("兼职小红书图文种草探店大学生", "Part-Time Campus Seeding Creator"),
        ],
        "age_range": (19, 25),
        "female_prob": 0.54,
        "city_weights": {"Tier1": 0.36, "Tier2": 0.44, "Tier3": 0.20},
        "edu_weights": {"Bachelor": 0.75, "Master": 0.15, "Vocational": 0.10},
        "income_base": 2400,
        "savings_months": (1.5, 5.0),
        "debt_prob": 0.20,
        "debt_mult": (1.5, 6.0),
        "prod_base": 0.88,
        "ocean": (0.78, 0.52, 0.68, 0.58, 0.50),
        "net_weights": {"regular": 0.50, "bridge": 0.35, "hub": 0.15},
        "schwartz": ["Stimulation", "Hedonism", "Self-Direction", "Benevolence"],
        "circles": ["Campus & Student Union", "Lifestyle & Coffee Enthusiasts", "Online Topic & Fandom Forum"],
        "media": ["Xiaohongshu", "Bilibili / Zhihu", "Douyin / Kuaishou"],
        "shifts": {"risk": -0.08, "trust": -0.04, "fairness": 0.10, "conformity": 0.04, "s2": 0.00, "cultural": 6.0, "social": 6.0},
        "scenarios": ["L_S1_xhs_shenzhen_tag", "L_S2_product_ad_copy_ab", "G_S02", "xiaohongshu_media_feed"],
        "bio_angle_zh": "对潮流标签、出片打卡与高颜值平价新品反应极快，是校园口碑与年轻流量池的风向标",
        "bio_angle_en": "responds quickly to trending geo-tags, photo-worthy spots, and affordable launches, acting as a campus trend bellwether",
        "mottos": [
            ("周末逃离宿舍要兼顾出片、地铁直达和人均不超五十。", "Weekend outings must be photogenic, metro-accessible, and under 50 yuan."),
            ("小红书刷到三条同城实拍，周末就约室友去打卡。", "See three real local posts on Xiaohongshu and my roommates and I go that weekend."),
            ("好玩的梗和避雷帖第一时间转发给寝室群。", "Good memes and honest scam warnings go straight to the dorm chat."),
        ],
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def weighted_choice(rng: random.Random, weights_map: dict[str, float]) -> str:
    keys = list(weights_map.keys())
    weights = [float(weights_map[k]) for k in keys]
    return rng.choices(keys, weights=weights, k=1)[0]


def pick_household_type(rng: random.Random, age: int, role_archetype: str) -> str:
    if role_archetype == "student" and age <= 26:
        return rng.choices(["CampusDorm", "SingleYouth"], weights=[0.78, 0.22], k=1)[0]
    if age <= 25:
        return rng.choices(["SingleYouth", "YoungCouple", "MultiGenFamily"], weights=[0.66, 0.20, 0.14], k=1)[0]
    if age <= 33:
        return rng.choices(["SingleYouth", "YoungCouple", "NuclearFamily", "MultiGenFamily"], weights=[0.34, 0.34, 0.24, 0.08], k=1)[0]
    if age <= 50:
        return rng.choices(["NuclearFamily", "MultiGenFamily", "YoungCouple", "SingleParent", "SingleYouth"], weights=[0.50, 0.24, 0.10, 0.09, 0.07], k=1)[0]
    if age <= 60:
        return rng.choices(["NuclearFamily", "MultiGenFamily", "EmptyNestSenior"], weights=[0.35, 0.40, 0.25], k=1)[0]
    return rng.choices(["EmptyNestSenior", "MultiGenFamily"], weights=[0.64, 0.36], k=1)[0]


def pick_unique_name(
    rng: random.Random,
    age: int,
    gender: str,
    used_zh: set[str],
    used_en: set[str],
) -> tuple[str, str]:
    cohort = "elder" if age >= 55 else ("mid" if age >= 35 else "youth")
    given_pool = GIVEN_NAMES[cohort][gender]
    for _ in range(500):
        s_zh, s_en = rng.choice(SURNAMES)
        g_zh, g_en = rng.choice(given_pool)
        n_zh = f"{s_zh}{g_zh}"
        n_en = f"{s_en} {g_en}"
        if n_zh not in used_zh and n_en not in used_en:
            used_zh.add(n_zh)
            used_en.add(n_en)
            return n_zh, n_en
    raise RuntimeError("Exhausted unique name combinations")


def pearson_r(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def _round_clean_cny(val: float, step: int) -> int:
    return max(step, int(round(val / step) * step))


# ---------------------------------------------------------------------------
# Main Persona Generator
# ---------------------------------------------------------------------------
def build_personas(seed: int = SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    used_zh: set[str] = set()
    used_en: set[str] = set()
    used_bio_zh: set[str] = set()

    personas: list[dict[str, Any]] = []
    pid_counter = 1

    for bp in ARCHETYPE_BLUEPRINTS:
        agil = bp["agil_domain"]
        role = bp["role_archetype"]
        count = int(bp["count"])
        occs = bp["occupations"]
        mottos = bp["mottos"]
        shifts = bp["shifts"]

        for idx in range(count):
            persona_id = f"P{pid_counter:03d}"
            pid_counter += 1

            # 1. Core Demographics
            occ_zh, occ_en = occs[idx % len(occs)]
            age_lo, age_hi = bp["age_range"]
            if "退休" in occ_zh or "银发" in occ_zh or "老年" in occ_zh:
                age_lo = max(age_lo, 60)
                age_hi = max(age_hi, 72)
            elif "应届" in occ_zh or "大学生" in occ_zh or "实习生" in occ_zh:
                age_lo = min(age_lo, 22)
                age_hi = min(age_hi, 25)
            # Spread ages systematically across range with jitter for rich lifecycle coverage
            if count > 1:
                band_center = age_lo + (age_hi - age_lo) * ((idx + 0.5) / count)
                age = int(round(clamp(rng.gauss(band_center, max(1.8, (age_hi - age_lo) * 0.14)), age_lo, age_hi)))
            else:
                age = rng.randint(age_lo, age_hi)

            gender = "Female" if rng.random() < bp["female_prob"] else "Male"
            name_zh, name_en = pick_unique_name(rng, age, gender, used_zh, used_en)

            # Enforce realistic occupation × city_tier geographic coherence
            city_tier = weighted_choice(rng, bp["city_weights"])
            if any(k in occ_zh for k in ("深圳", "一线", "证券交易所", "央行", "投行", "VC", "上市公司", "外企", "跨区地铁")):
                city_tier = "Tier1"
            elif any(k in occ_zh for k in ("三甲医院", "省级", "市级", "长三角", "华东", "华南", "华北", "互联网", "AI", "B 轮", "大学", "高校", "都市报", "都市", "跨境")):
                if city_tier not in ("Tier1", "Tier2"):
                    city_tier = rng.choice(["Tier1", "Tier2"])
            elif any(k in occ_zh for k in ("乡镇", "农村", "乡土", "村级", "山区", "合作社", "大棚")):
                city_tier = "TownRural"
            elif any(k in occ_zh for k in ("县城", "县级", "县域", "县人民", "农商行", "下沉")):
                city_tier = rng.choice(["TownRural", "Tier3"])

            if "深圳" in occ_zh:
                city_zh, city_en = ("深圳", "Shenzhen")
            else:
                city_zh, city_en = rng.choice(CITY_EXAMPLES[city_tier])
            education = weighted_choice(rng, bp["edu_weights"])
            household_type = pick_household_type(rng, age, role)

            edu_s = EDU_SCORE[education]
            city_r = CITY_TIER_RANK[city_tier]
            age_norm = clamp((age - 18.0) / 60.0, 0.0, 1.0)

            # 2. Big Five OCEAN with realistic DeYoung (2006) Stability & Plasticity covariance
            o_mu, c_mu, e_mu, a_mu, n_mu = bp["ocean"]
            stability_latent = rng.gauss(0.0, 0.055)
            plasticity_latent = rng.gauss(0.0, 0.055)

            openness = round(clamp(o_mu + 0.7 * plasticity_latent - 0.06 * age_norm + 0.08 * (edu_s - 0.55) + rng.gauss(0.0, 0.07), 0.08, 0.96), 2)
            conscientiousness = round(clamp(c_mu + 0.75 * stability_latent + 0.08 * age_norm + rng.gauss(0.0, 0.07), 0.12, 0.96), 2)
            extraversion = round(clamp(e_mu + 0.65 * plasticity_latent + rng.gauss(0.0, 0.08), 0.08, 0.96), 2)
            agreeableness = round(clamp(a_mu + 0.65 * stability_latent + 0.05 * age_norm + rng.gauss(0.0, 0.07), 0.10, 0.96), 2)
            neuroticism = round(clamp(n_mu - 0.75 * stability_latent - 0.04 * age_norm + rng.gauss(0.0, 0.07), 0.08, 0.94), 2)

            # 3. Network Tier & Social / Media Profile
            network_tier = weighted_choice(rng, bp["net_weights"])
            # Harmonize extraversion slightly with hub/peripheral role
            if network_tier == "hub":
                extraversion = round(clamp(extraversion + 0.08, 0.15, 0.97), 2)
            elif network_tier == "peripheral":
                extraversion = round(clamp(extraversion - 0.10, 0.06, 0.85), 2)

            primary_circle = bp["circles"][idx % len(bp["circles"])]
            media_channel = bp["media"][idx % len(bp["media"])]
            schwartz_value = bp["schwartz"][idx % len(bp["schwartz"])]

            # 4. Skill Productivity (Mincer human capital: education + experience hump + C)
            exp_factor = 1.0 - 0.35 * ((age - 42.0) / 30.0) ** 2
            raw_prod = (
                bp["prod_base"]
                * (0.72 + 0.48 * edu_s)
                * clamp(exp_factor, 0.65, 1.08)
                * (0.86 + 0.28 * conscientiousness)
                + rng.gauss(0.0, 0.10)
            )
            skill_productivity = round(clamp(raw_prod, 0.40, 2.50), 2)

            # 5. Income, Liquid Savings & Debt (Empirical CFPS + Lifecycle Balance Sheet)
            # Normalize productivity relative to archetype baseline so we don't double-count high-skill roles
            rel_prod = clamp(skill_productivity / max(0.5, bp["prod_base"]), 0.65, 1.55)
            income_raw = (
                bp["income_base"]
                * CITY_INCOME_MULT[city_tier]
                * (rel_prod ** 0.65)
                * math.exp(rng.gauss(0.0, 0.22))
            )
            if role == "student":
                monthly_income_cny = _round_clean_cny(clamp(income_raw, 1400, 4800), 100)
            else:
                monthly_income_cny = _round_clean_cny(clamp(income_raw, 2200, 120000), 200)

            # Discount factor β (intertemporal patience: C + education + maturity - N)
            discount_factor_beta = round(
                clamp(
                    0.78
                    + 0.13 * conscientiousness
                    + 0.06 * edu_s
                    + 0.04 * age_norm
                    - 0.05 * neuroticism
                    + rng.gauss(0.0, 0.028),
                    0.70,
                    0.99,
                ),
                3,
            )

            # Lifecycle savings accumulation (older + patient + conscientious hold more liquid reserves)
            sav_lo, sav_hi = bp["savings_months"]
            sav_months = rng.uniform(sav_lo, sav_hi)
            age_sav_mult = 0.32 + 1.75 * (age_norm ** 1.15)
            patience_mult = 0.72 + 0.48 * conscientiousness + 0.30 * (discount_factor_beta - 0.70) / 0.29
            savings_raw = monthly_income_cny * sav_months * age_sav_mult * patience_mult * math.exp(rng.gauss(0.0, 0.24))
            # Retirees accumulate lifelong reserves beyond monthly pension
            if role == "retiree" or age >= 60:
                savings_raw = max(savings_raw, rng.uniform(180000, 720000) * (0.65 + 0.55 * city_r))
            if role == "student":
                liquid_savings_cny = _round_clean_cny(clamp(savings_raw, 2000, 26000), 500)
            elif age <= 25:
                liquid_savings_cny = _round_clean_cny(clamp(savings_raw, 3000, 85000), 1000)
            else:
                liquid_savings_cny = _round_clean_cny(clamp(savings_raw, 5000, 4800000), 1000)

            # Lifecycle debt (mortgage/business hump in ages 27-49; very low for seniors & students)
            age_debt_factor = 1.0
            if age >= 60 or role == "retiree":
                age_debt_factor = 0.08
            elif age <= 24 or role == "student":
                age_debt_factor = 0.28
            elif 27 <= age <= 48:
                age_debt_factor = 1.18

            effective_debt_prob = clamp(bp["debt_prob"] * age_debt_factor, 0.02, 0.90)
            if rng.random() < effective_debt_prob:
                d_lo, d_hi = bp["debt_mult"]
                debt_mult = rng.uniform(d_lo, d_hi) * (0.75 + 0.55 * city_r)
                debt_raw = monthly_income_cny * debt_mult * (1.15 if household_type in ("NuclearFamily", "MultiGenFamily", "YoungCouple") else 0.75)
                if role == "student":
                    debt_cny = _round_clean_cny(clamp(debt_raw, 4000, 32000), 1000)
                elif age >= 60:
                    debt_cny = _round_clean_cny(clamp(debt_raw * 0.25, 0, 45000), 1000)
                else:
                    debt_cny = _round_clean_cny(clamp(debt_raw, 8000, 2600000), 1000)
            else:
                debt_cny = 0

            # 6. Bourdieu (1986) Three Core Capitals (0-100)
            log_inc_norm = clamp((math.log10(max(1200, monthly_income_cny)) - 3.15) / 1.85, 0.0, 1.0)
            log_sav_norm = clamp((math.log10(max(1500, liquid_savings_cny)) - 3.25) / 3.30, 0.0, 1.0)
            debt_burden = clamp(debt_cny / max(1.0, liquid_savings_cny + monthly_income_cny * 12.0), 0.0, 1.5)
            economic_capital = int(
                round(
                    clamp(
                        10.0 + 44.0 * log_inc_norm + 30.0 * log_sav_norm + 10.0 * city_r - 7.0 * debt_burden + rng.gauss(0.0, 6.2),
                        8.0,
                        97.0,
                    )
                )
            )

            cultural_capital = int(
                round(
                    clamp(
                        14.0
                        + 52.0 * edu_s
                        + 14.0 * openness
                        + 7.0 * city_r
                        + 0.75 * shifts["cultural"]
                        + rng.gauss(0.0, 7.2),
                        10.0,
                        97.0,
                    )
                )
            )

            social_capital = int(
                round(
                    clamp(
                        24.0
                        + 28.0 * extraversion
                        + 11.0 * agreeableness
                        + 8.0 * (economic_capital / 100.0)
                        + NETWORK_TIER_SOCIAL_BONUS[network_tier]
                        + 0.65 * shifts["social"]
                        + rng.gauss(0.0, 6.8),
                        12.0,
                        96.0,
                    )
                )
            )

            # 7. Behavioral Economics & Dual-Process Cognitive Facets
            risk_aversion = round(
                clamp(
                    0.50
                    + 0.28 * age_norm
                    - 0.26 * (openness - 0.50)
                    + 0.20 * (neuroticism - 0.45)
                    - 0.08 * (economic_capital / 100.0 - 0.50)
                    + shifts["risk"]
                    + rng.gauss(0.0, 0.075),
                    0.08,
                    0.95,
                ),
                2,
            )

            loss_aversion_lambda = round(
                clamp(
                    2.05
                    + 0.72 * (neuroticism - 0.45)
                    + 0.52 * (risk_aversion - 0.50)
                    + 0.22 * clamp(debt_burden - 0.35, -0.3, 0.8)
                    - 0.22 * (openness - 0.55)
                    + rng.gauss(0.0, 0.17),
                    1.10,
                    3.40,
                ),
                2,
            )

            price_sensitivity = round(
                clamp(
                    0.86
                    - 0.58 * (economic_capital / 100.0)
                    + 0.10 * ((loss_aversion_lambda - 2.0) / 1.4)
                    + 0.08 * clamp(debt_burden - 0.3, 0.0, 0.8)
                    + rng.gauss(0.0, 0.085),
                    0.08,
                    0.96,
                ),
                2,
            )

            val_conf_bonus = 0.10 if schwartz_value in ("Conformity", "Tradition", "Security") else (-0.09 if schwartz_value in ("Self-Direction", "Stimulation") else 0.0)
            conformity_index = round(
                clamp(
                    0.48
                    + 0.22 * (agreeableness - 0.55)
                    - 0.26 * (openness - 0.55)
                    + 0.10 * age_norm
                    + val_conf_bonus
                    + shifts["conformity"]
                    + rng.gauss(0.0, 0.075),
                    0.06,
                    0.95,
                ),
                2,
            )

            institutional_trust = round(
                clamp(
                    0.52
                    + 0.16 * age_norm
                    + 0.14 * (agreeableness - 0.55)
                    - 0.12 * (neuroticism - 0.45)
                    + shifts["trust"]
                    + rng.gauss(0.0, 0.075),
                    0.08,
                    0.96,
                ),
                2,
            )

            val_fair_bonus = 0.08 if schwartz_value in ("Universalism", "Benevolence") else (-0.05 if schwartz_value == "Power" else 0.0)
            fairness_sensitivity = round(
                clamp(
                    0.58
                    + 0.24 * (agreeableness - 0.55)
                    + 0.08 * ((loss_aversion_lambda - 2.0) / 1.4)
                    + val_fair_bonus
                    + shifts["fairness"]
                    + rng.gauss(0.0, 0.07),
                    0.12,
                    0.96,
                ),
                2,
            )

            s2_deliberation_rate = round(
                clamp(
                    0.24
                    + 0.38 * (cultural_capital / 100.0)
                    + 0.20 * conscientiousness
                    + 0.12 * openness
                    - 0.14 * neuroticism
                    + shifts["s2"]
                    + rng.gauss(0.0, 0.07),
                    0.10,
                    0.95,
                ),
                2,
            )

            # 8. Contextual Recommended Scenarios (2-4 concrete SocietyIR / AGIL IDs)
            rec_scenarios = list(bp["scenarios"])
            if city_tier == "Tier1" and "L_S1_xhs_shenzhen_tag" not in rec_scenarios and agil in ("A", "L"):
                rec_scenarios.append("L_S1_xhs_shenzhen_tag")
            if age >= 58 and "G_S01" not in rec_scenarios:
                rec_scenarios.append("G_S01")
            if debt_cny >= 500000 and "labor_housing_matching" not in rec_scenarios:
                rec_scenarios.append("labor_housing_matching")
            rec_scenarios = rec_scenarios[:4]

            # 9. Individualized Bilingual Narrative & Decision Motto
            hh_zh = HOUSEHOLD_ZH[household_type]
            hh_en = HOUSEHOLD_EN[household_type]
            edu_zh = EDU_LABEL_ZH[education]

            # Individualized behavioral posture phrase
            if risk_aversion >= 0.72:
                posture_zh, posture_en = "决策极度谨慎稳健", "highly cautious and risk-averse"
            elif risk_aversion <= 0.34:
                posture_zh, posture_en = "敢于承担风险把握窗口", "risk-tolerant and opportunity-seeking"
            elif s2_deliberation_rate >= 0.72:
                posture_zh, posture_en = "习惯多方核实与理性推演", "analytical and deliberate in verification"
            elif price_sensitivity >= 0.72:
                posture_zh, posture_en = "对价格变动与预算红线极为敏感", "acutely sensitive to price changes and budgets"
            elif conformity_index >= 0.68:
                posture_zh, posture_en = "重视熟人圈口碑与群体风向", "attentive to peer norms and social proof"
            else:
                posture_zh, posture_en = "在理性权衡与日常经验间保持平衡", "pragmatic, balancing calculation with lived routine"

            debt_note_zh = f"背负约 {debt_cny // 10000} 万元负债" if debt_cny >= 20000 else ("基本无大额负债" if debt_cny == 0 else f"有约 {debt_cny:,} 元小额周转负债")
            debt_note_en = f"carrying ~¥{debt_cny:,} in debt" if debt_cny >= 10000 else "largely debt-free"

            bio_zh = (
                f"{age}岁，现居{city_zh}（{city_tier}），{edu_zh}学历，{hh_zh}，职业为{occ_zh}。"
                f"月入约 {monthly_income_cny:,} 元、{debt_note_zh}，{bp['bio_angle_zh']}，行事风格{posture_zh}。"
            )
            bio_en = (
                f"{age}-year-old {occ_en} living in {city_en} ({city_tier}, {education}, {hh_en}), "
                f"earning ~¥{monthly_income_cny:,}/mo and {debt_note_en}; {bp['bio_angle_en']}, typically {posture_en}."
            )
            # Guarantee strict uniqueness of bio_zh even in edge cases
            if bio_zh in used_bio_zh:
                bio_zh = f"{bio_zh[:-1]}，主要活跃于{primary_circle}。"
                bio_en = f"{bio_en[:-1]} within {primary_circle}."
            used_bio_zh.add(bio_zh)

            motto_zh, motto_en = mottos[idx % len(mottos)]

            persona: dict[str, Any] = {
                "persona_id": persona_id,
                "name_zh": name_zh,
                "name_en": name_en,
                "age": age,
                "gender": gender,
                "city_tier": city_tier,
                "education": education,
                "occupation_zh": occ_zh,
                "occupation_en": occ_en,
                "household_type": household_type,
                "agil_domain": agil,
                "role_archetype": role,
                "monthly_income_cny": monthly_income_cny,
                "liquid_savings_cny": liquid_savings_cny,
                "debt_cny": debt_cny,
                "skill_productivity": skill_productivity,
                "economic_capital": economic_capital,
                "cultural_capital": cultural_capital,
                "social_capital": social_capital,
                "openness": openness,
                "conscientiousness": conscientiousness,
                "extraversion": extraversion,
                "agreeableness": agreeableness,
                "neuroticism": neuroticism,
                "risk_aversion": risk_aversion,
                "loss_aversion_lambda": loss_aversion_lambda,
                "price_sensitivity": price_sensitivity,
                "discount_factor_beta": discount_factor_beta,
                "conformity_index": conformity_index,
                "institutional_trust": institutional_trust,
                "fairness_sensitivity": fairness_sensitivity,
                "s2_deliberation_rate": s2_deliberation_rate,
                "primary_circle": primary_circle,
                "media_channel": media_channel,
                "network_tier": network_tier,
                "schwartz_value": schwartz_value,
                "bio_zh": bio_zh,
                "bio_en": bio_en,
                "decision_motto_zh": motto_zh,
                "decision_motto_en": motto_en,
                "recommended_scenarios": rec_scenarios,
            }
            personas.append(persona)

    return personas


# ---------------------------------------------------------------------------
# Summary Statistics & Correlation Verification
# ---------------------------------------------------------------------------
def compute_summary_stats(personas: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(personas)
    by_domain = dict(sorted(Counter(p["agil_domain"] for p in personas).items()))
    by_city = dict(sorted(Counter(p["city_tier"] for p in personas).items()))
    by_edu = dict(sorted(Counter(p["education"] for p in personas).items()))
    by_gender = dict(sorted(Counter(p["gender"] for p in personas).items()))
    by_net = dict(sorted(Counter(p["network_tier"] for p in personas).items()))
    by_role = dict(sorted(Counter(p["role_archetype"] for p in personas).items(), key=lambda kv: (-kv[1], kv[0])))

    def _mean(key: str) -> float:
        return round(sum(float(p[key]) for p in personas) / n, 3)

    def _median(key: str) -> float:
        vals = sorted(float(p[key]) for p in personas)
        mid = n // 2
        return round((vals[mid - 1] + vals[mid]) / 2.0 if n % 2 == 0 else vals[mid], 3)

    edu_vec = [EDU_SCORE[p["education"]] for p in personas]
    city_vec = [CITY_TIER_RANK[p["city_tier"]] for p in personas]
    log_inc_vec = [math.log10(max(1, p["monthly_income_cny"])) for p in personas]
    log_sav_vec = [math.log10(max(1, p["liquid_savings_cny"])) for p in personas]

    verified_correlations = {
        "age_vs_risk_aversion": round(pearson_r([p["age"] for p in personas], [p["risk_aversion"] for p in personas]), 3),
        "age_vs_log_savings": round(pearson_r([p["age"] for p in personas], log_sav_vec), 3),
        "education_vs_cultural_capital": round(pearson_r(edu_vec, [p["cultural_capital"] for p in personas]), 3),
        "education_vs_skill_productivity": round(pearson_r(edu_vec, [p["skill_productivity"] for p in personas]), 3),
        "cultural_capital_vs_s2_deliberation": round(pearson_r([p["cultural_capital"] for p in personas], [p["s2_deliberation_rate"] for p in personas]), 3),
        "skill_productivity_vs_log_income": round(pearson_r([p["skill_productivity"] for p in personas], log_inc_vec), 3),
        "economic_capital_vs_price_sensitivity": round(pearson_r([p["economic_capital"] for p in personas], [p["price_sensitivity"] for p in personas]), 3),
        "openness_vs_risk_aversion": round(pearson_r([p["openness"] for p in personas], [p["risk_aversion"] for p in personas]), 3),
        "neuroticism_vs_loss_aversion_lambda": round(pearson_r([p["neuroticism"] for p in personas], [p["loss_aversion_lambda"] for p in personas]), 3),
        "conscientiousness_vs_discount_factor_beta": round(pearson_r([p["conscientiousness"] for p in personas], [p["discount_factor_beta"] for p in personas]), 3),
        "extraversion_vs_social_capital": round(pearson_r([p["extraversion"] for p in personas], [p["social_capital"] for p in personas]), 3),
        "city_tier_vs_log_income": round(pearson_r(city_vec, log_inc_vec), 3),
    }

    # Cohort contrasts for sanity checks
    hubs = [p["social_capital"] for p in personas if p["network_tier"] == "hub"]
    periphs = [p["social_capital"] for p in personas if p["network_tier"] == "peripheral"]
    seniors = [p for p in personas if p["age"] >= 60]
    youths = [p for p in personas if p["age"] <= 25]
    tier1 = [p["monthly_income_cny"] for p in personas if p["city_tier"] == "Tier1"]
    rural = [p["monthly_income_cny"] for p in personas if p["city_tier"] == "TownRural"]

    return {
        "total_personas": n,
        "field_count": len(FIELD_ORDER),
        "unique_role_archetypes": len(by_role),
        "by_agil_domain": by_domain,
        "by_city_tier": by_city,
        "by_education": by_edu,
        "by_gender": by_gender,
        "by_network_tier": by_net,
        "by_role_archetype": by_role,
        "numeric_means": {
            "age": _mean("age"),
            "monthly_income_cny": round(_mean("monthly_income_cny"), 1),
            "median_monthly_income_cny": round(_median("monthly_income_cny"), 1),
            "liquid_savings_cny": round(_mean("liquid_savings_cny"), 1),
            "median_liquid_savings_cny": round(_median("liquid_savings_cny"), 1),
            "debt_cny": round(_mean("debt_cny"), 1),
            "skill_productivity": _mean("skill_productivity"),
            "economic_capital": _mean("economic_capital"),
            "cultural_capital": _mean("cultural_capital"),
            "social_capital": _mean("social_capital"),
            "risk_aversion": _mean("risk_aversion"),
            "loss_aversion_lambda": _mean("loss_aversion_lambda"),
            "price_sensitivity": _mean("price_sensitivity"),
            "discount_factor_beta": _mean("discount_factor_beta"),
            "conformity_index": _mean("conformity_index"),
            "institutional_trust": _mean("institutional_trust"),
            "fairness_sensitivity": _mean("fairness_sensitivity"),
            "s2_deliberation_rate": _mean("s2_deliberation_rate"),
        },
        "verified_correlations": verified_correlations,
        "stratified_contrasts": {
            "hub_vs_peripheral_social_capital": [
                round(sum(hubs) / max(1, len(hubs)), 1),
                round(sum(periphs) / max(1, len(periphs)), 1),
            ],
            "senior60_vs_youth25_mean_savings_cny": [
                round(sum(p["liquid_savings_cny"] for p in seniors) / max(1, len(seniors)), 0),
                round(sum(p["liquid_savings_cny"] for p in youths) / max(1, len(youths)), 0),
            ],
            "senior60_vs_youth25_mean_risk_aversion": [
                round(sum(p["risk_aversion"] for p in seniors) / max(1, len(seniors)), 3),
                round(sum(p["risk_aversion"] for p in youths) / max(1, len(youths)), 3),
            ],
            "tier1_vs_townrural_mean_income_cny": [
                round(sum(tier1) / max(1, len(tier1)), 0),
                round(sum(rural) / max(1, len(rural)), 0),
            ],
        },
    }


def write_csv(personas: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELD_ORDER)
        writer.writeheader()
        for p in personas:
            row = dict(p)
            row["recommended_scenarios"] = "|".join(p.get("recommended_scenarios", []))
            writer.writerow(row)


def build_and_save_all(seed: int = SEED) -> dict[str, Any]:
    personas = build_personas(seed=seed)
    stats = compute_summary_stats(personas)

    bundle: dict[str, Any] = {
        "metadata": {
            "pool_id": "ssinfra_societyir_persona_pool_v1",
            "version": POOL_VERSION,
            "seed": seed,
            "title_zh": "SocietyIR · 多维社会科学人物画像人口池（240 人）",
            "title_en": "SocietyIR Multi-Faceted Social-Science Persona Population Pool (N=240)",
            "description_zh": "基于帕森斯 AGIL 四域、布迪厄三种资本、大五人格 OCEAN、前景理论与社会偏好实证分布构建的 240 位零重复立体个体画像库，支持筛选抽样、CSV/JSON 导出及一键注入 SocietyIR 仿真。",
            "description_en": "240 zero-duplicate multi-faceted individual personas grounded in Parsons AGIL, Bourdieu Capitals, Big Five OCEAN, Prospect Theory, and empirical CFPS/GSS/WVS stratifications—ready for cohort filtering, CSV/JSON export, and direct SocietyIR explicit_manifest compilation.",
            "total_personas": len(personas),
            "field_count": len(FIELD_ORDER),
            "agil_balance": stats["by_agil_domain"],
        },
        "schema_columns": SCHEMA_COLUMNS,
        "summary_stats": stats,
        "citations": CITATIONS,
        "personas": personas,
    }

    BACKEND_PERSONA_DIR.mkdir(parents=True, exist_ok=True)
    FRONTEND_DATA_DIR.mkdir(parents=True, exist_ok=True)

    json_payload = json.dumps(bundle, ensure_ascii=False, indent=2) + "\n"

    backend_json = BACKEND_PERSONA_DIR / "persona_pool.json"
    backend_csv = BACKEND_PERSONA_DIR / "persona_pool.csv"
    frontend_json = FRONTEND_DATA_DIR / "persona_pool.json"

    backend_json.write_text(json_payload, encoding="utf-8")
    write_csv(personas, backend_csv)
    frontend_json.write_text(json_payload, encoding="utf-8")

    return {
        "bundle": bundle,
        "backend_json": str(backend_json),
        "backend_csv": str(backend_csv),
        "frontend_json": str(frontend_json),
    }


def main() -> None:
    res = build_and_save_all(seed=SEED)
    stats = res["bundle"]["summary_stats"]
    print(f"[OK] Generated {stats['total_personas']} unique personas ({stats['field_count']} fields each, seed={SEED})")
    print(f"     AGIL domains : {stats['by_agil_domain']}")
    print(f"     City tiers   : {stats['by_city_tier']}")
    print(f"     Network tiers: {stats['by_network_tier']}")
    print(f"     Roles ({stats['unique_role_archetypes']}): {stats['by_role_archetype']}")
    print("     Verified Empirical Correlations:")
    for k, v in stats["verified_correlations"].items():
        print(f"       - {k:42s}: r = {v:+.3f}")
    print("     Stratified Contrasts:")
    for k, v in stats["stratified_contrasts"].items():
        print(f"       - {k:42s}: {v}")
    print(f"     Saved JSON (backend) : {res['backend_json']}")
    print(f"     Saved CSV  (backend) : {res['backend_csv']}")
    print(f"     Saved JSON (frontend): {res['frontend_json']}")


if __name__ == "__main__":
    main()
