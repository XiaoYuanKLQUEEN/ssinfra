---
license: cc-by-4.0
language:
  - zh
  - en
pretty_name: "SSInfra-CN-Personas-2026 (china_census_cfps_10000 v5.0.0)"
size_categories:
  - 10K<n<100K
task_categories:
  - tabular-classification
  - text-generation
tags:
  - synthetic-personas
  - computational-social-science
  - china-census
  - nemotron-personas-aligned
  - social-simulation
  - societyir
  - gb-t-2260
  - gb-t-4754-2017
  - zero-pii
---

# Dataset Card for `SSInfra-CN-Personas-2026` (`china_census_cfps_10000`, v5.0.0)

> **Self-Curated · Zero-PII · 31/31 Mainland Provinces (`GB/T 2260`) · `GB/T 4754-2017` Industries · 35/35 Official Calibration Checks `[OK]` · 0 Coherence Violations · NVIDIA Nemotron-Personas 6-Slice Architecture Aligned + Quantitative Behavioral Priors Enhanced**

---

## 1. Dataset Summary & Overview

`SSInfra-CN-Personas-2026` (`BUILTIN_DATASET_ID = "china_census_cfps_10000"`, `version = "5.0.0"`, `seed = 2026`) is an open, deterministic, zero-PII synthetic population benchmark of **10,000 mainland Chinese adults (ages 18–79)** grouped into **6,088 relational households** (`3,706` multi-member adult households, exact census mean `2.620` persons/household).

Each citizen is represented across **10 life-domain facets and 135 structured bilingual (`zh`/`en`) columns** stored in ultra-compact `columnar_v4` JSON and Excel/Pandas-ready UTF-8-SIG CSV:

| Metric | Measured Value (`v5.0.0`, `seed=2026`) |
| :--- | :--- |
| **Canonical Dataset ID / Edition / Version** | `china_census_cfps_10000` / `SSInfra-CN-Personas-2026` / `v5.0.0` |
| **Population Scale (`N`)** | `10,000` adults (`18–79` yrs, 100% unique `pid`, `name_zh`, `name_en`, `bio_zh`, `bio_en`) |
| **Relational Households** | `6,088` unique households (`3,706` with ≥2 sampled adult members; mean `2.620` ppl/HH) |
| **Provinces Covered (`GB/T 2260`)** | **`31 / 31`** all mainland provinces/municipalities/autonomous regions (`0` household province conflicts) |
| **Industry Coverage (`GB/T 4754-2017`)** | **`17`** active national sectors (`A, C, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S`) + `NONE` (`100%` valid) |
| **Schema Breadth** | **`10`** life-domain facets · **`135`** structured columns (`pid` col 1, `context` col 2) |
| **Nemotron Multi-Angle Narrative Slices** | **`6`** bilingual life-sphere slices (`12` columns), **10,000 / 10,000 (100%) unique** per slice |
| **Calibration & Coherence Gates** | **`35 / 35 [OK]`** official marginal & standard checks · **`0`** internal coherence violations |
| **Distribution Artifacts** | Backend JSON `80.90 MB` (`19.07 MB` gzip) · CSV `78.98 MB` · Frontend static preview `12.19 MB` (`1,500` stratified rows, all 31 provinces) |

---

## 2. Why We Learned From NVIDIA Nemotron-Personas & How We Extended It for Mainland China

NVIDIA's `Nemotron-Personas` series (USA, Japan, India, Singapore, Korea, UK, Germany, France, Brazil, Vietnam, Belgium, El Salvador) established an authoritative open-source blueprint for synthetic persona benchmarks through four design pillars:
1. **Official national census & labor statistical grounding** instead of uncalibrated web scraping;
2. **Multi-angle narrative persona organization** (distinct life-sphere perspectives per citizen instead of a single flat blurb);
3. **Structured capability, leisure, career-goal, and cultural-background fields** (`skills_and_expertise`, `hobbies_and_interests`, `career_goals_and_ambitions`, `cultural_background`);
4. **Transparent Dataset Card, zero-PII provenance, and open CC-BY-4.0 distribution**.

Crucially, **NVIDIA `Nemotron-Personas` has no Mainland China release**, while authoritative real Chinese microdata (`CFPS`, `CGSS`, `CHFS`) cannot be publicly redistributed due to respondent privacy agreements. `SSInfra-CN-Personas-2026 (v5.0.0)` adopts Nemotron-Personas' multi-angle narrative & structured-goal architecture and extends it specifically for computational social science and agent-based simulation in China:

| Capability Dimension | NVIDIA Nemotron-Personas (USA / JP / SG) | `SSInfra-CN-Personas-2026` (`v5.0.0`) |
| :--- | :--- | :--- |
| **Mainland China Official Coverage** | Not available | **All 31 mainland provinces (`GB/T 2260`)** + 4 NBS macro-regions + urban/rural + hukou migrant gap |
| **National Industry Standard** | Country-specific occupation labels | **Official `GB/T 4754-2017`** sector codes (`A`–`T` / `NONE`) + `ISCO-08` |
| **Multi-Angle Narrative Slices** | 6 life-sphere perspectives | **6 bilingual (`zh` + `en`) life-sphere slices** (100% unique across `N=10,000`) |
| **Structured Capabilities & Goals** | Skills, hobbies, career goals, cultural background | **Life-stage-verified** `skills_and_expertise`, `hobbies_and_interests`, `career_goals_and_ambitions`, `cultural_background` (0 age/retiree/student contradictions) |
| **Relational Multi-Member Households** | Individual rows (no cross-row household graph) | **`6,088` households (`3,706` multi-adult)** with `0` province/city/housing/size conflicts |
| **Quantitative Behavioral & Cognitive Priors** | Qualitative traits only | **Big Five OCEAN**, Prospect Theory (`risk_aversion`, `loss_aversion_lambda`, `discount_factor_beta`), **Bourdieu 3 Capitals**, `s2_deliberation_rate`, `price_sensitivity`, `fairness_sensitivity`, `conformity_index`, `institutional_trust`, `CES-D-8`, `life_satisfaction` |
| **Pluggable External Survey Protocol** | Separate pipeline | Native **`pid + context`** CSV/JSON plug-in (`persondb_protocol.py`) |

---

## 3. Official Statistical Grounding & Standards

All marginal quotas and joint tables are independently synthesized via **Iterative Stratified Marginals** (`scripts/build_persona_pool.py`, `seed=2026`) — **zero third-party microdata dumps are downloaded or redistributed**:

1. **China 7th National Population Census (`七普`, 2020)**:
   - Gender (`51.24%` Male / `48.76%` Female)
   - 4 NBS Macro-Regions (`Eastern 39.90%`, `Central 25.80%`, `Western 27.10%`, `Northeast 7.20%`)
   - All **31 Mainland Provinces** weighted to 7th Census provincial population shares
   - Adult 18+ age bands (`18–29: 18.20%`, `30–44: 28.40%`, `45–59: 29.60%`, `60+: 23.80%`)
   - Adult educational attainment (`MiddleSchool 46.0%`, `HighSchool 19.5%`, `Vocational 14.5%`, `Bachelor 17.0%`, `Master/PhD 3.0%`)
   - Average household size (`2.62` persons/household; achieved `2.620`)
2. **NBS 2025 Statistical Communiqué (`《2025 年国民经济和社会发展统计公报》`, published Feb 2026)**:
   - Urbanization rate (`67.89%` urban across Tier1 `8.70%` / Tier2 `23.30%` / Tier3 `35.89%`; `32.11%` town & rural)
   - Realistic Hukou-residence migrant gap (`46.00%` urban hukou vs `67.89%` urban residence)
   - Five-quintile per-capita disposable income targets (`¥10,150` / `¥22,702` / `¥35,536` / `¥55,586` / `¥103,778` per year; headline mean `¥43,377/yr`, median `¥36,231/yr`)
3. **NHSA 2025 Statistical Bulletin (`《2025 年全国医疗保障事业发展统计公报》`, published 2026)**:
   - `95.00%` basic medical insurance coverage (`27.70%` employee/gov+commercial supp., `67.30%` urban-rural resident, `5.00%` uninsured)
4. **Official National Classification Standards**:
   - **`GB/T 2260`**: Official 2-digit provincial administrative division codes (`11`–`65`, all 31 provinces)
   - **`GB/T 4754-2017`**: Industrial Classification for National Economic Activities (`A`–`T` + `NONE` for non-labor-force students/retirees/job-seekers/homemakers)
5. **Social Science Survey & Behavioral Frameworks**:
   - `CFPS` (household roster, life satisfaction, CES-D-8), `CGSS` (sector, work pressure, subjective social class, civic stance), `CHFS` (savings, mortgage debt, fixed costs), `ATUS` (4-stop time-anchored daily trajectories), `ISCO-08`, `Costa & McCrae (1992)` Big Five OCEAN, `Kahneman & Tversky (1979)` Prospect Theory, `Bourdieu (1986)` Capitals, `Schwartz (1992)` Values, `Evans & Stanovich (2013)` Dual-Process S2 Deliberation.

---

## 4. Complete Column Dictionary (10 Facets · 135 Columns)

| # | Facet ID | Chinese / English Label | Cols | Included Columns |
| :-: | :--- | :--- | :-: | :--- |
| 1 | `identity` | 基础人口与行政区划 / Identity, Province (GB/T 2260) & Culture | 29 | `pid`, `context`, `context_zh`, `context_en`, `persona_id`, `household_id`, `name_zh`, `name_en`, `gender`, `age`, `marital_status_zh`, `marital_status_en`, `city_tier`, `city_tier_zh`, `province_region_zh`, `province_region_en`, **`province_zh`**, **`province_en`**, **`province_code_gb2260`**, **`cultural_background_zh`**, **`cultural_background_en`**, `hukou_type_zh`, `hukou_type_en`, `city_zh`, `city_en`, `education`, `education_zh`, `agil_domain`, `role_archetype` |
| 2 | `family` | 家庭生活 / Family Life | 10 | `family_role_zh`, `family_role_en`, `household_type`, `household_size`, `dependents_zh`, `dependents_en`, `housing_status_zh`, `housing_status_en`, `family_decision_role_zh`, `family_decision_role_en` |
| 3 | `school` | 学校与学习 / School & Learning | 6 | `school_status_zh`, `school_status_en`, `major_background_zh`, `major_background_en`, `info_learning_habit_zh`, `info_learning_habit_en` |
| 4 | `work` | 职场与国标行业 / Work & GB/T 4754-2017 Industry | 15 | `employment_status_zh`, `employment_status_en`, `work_sector_zh`, `work_sector_en`, **`gb4754_industry_code`**, **`gb4754_industry_zh`**, **`gb4754_industry_en`**, `occupation_zh`, `occupation_en`, `isco_group_zh`, `isco_group_en`, `work_schedule_zh`, `work_schedule_en`, `work_pressure_zh`, `work_pressure_en` |
| 5 | `finance` | 消费与财务 / Finance & Consumption | 8 | `monthly_income_cny`, `liquid_savings_cny`, `debt_cny`, `monthly_fixed_cost_cny`, `consumption_style_zh`, `consumption_style_en`, `investment_habit_zh`, `investment_habit_en` |
| 6 | `social` | 社交与媒介 / Social Circles & Media | 11 | `primary_circle`, `offline_circles_zh`, `offline_circles_en`, `media_channel`, `online_platforms_zh`, `online_platforms_en`, `network_tier`, `community_role_zh`, `community_role_en`, `digital_literacy_zh`, `digital_literacy_en` |
| 7 | `health_routine` | 健康与作息 / Health & Daily Routine | 6 | `health_status_zh`, `health_status_en`, `mobility_commute_zh`, `mobility_commute_en`, `daily_routine_zh`, `daily_routine_en` |
| 8 | `civic_wellbeing` | 社会保障与观念 / Civic, Insurance & Well-being | 7 | `social_insurance_zh`, `social_insurance_en`, `subjective_class`, `civic_value_stance_zh`, `civic_value_stance_en`, `life_satisfaction`, `mental_distress_cesd` |
| 9 | `psych` | 心理与行为参数 / Psych & Calibration | 25 | `personality_summary_zh`, `personality_summary_en`, `schwartz_value`, `skill_productivity`, `economic_capital`, `cultural_capital`, `social_capital`, `openness`, `conscientiousness`, `extraversion`, `agreeableness`, `neuroticism`, `risk_aversion`, `loss_aversion_lambda`, `price_sensitivity`, `discount_factor_beta`, `conformity_index`, `institutional_trust`, `fairness_sensitivity`, `s2_deliberation_rate`, `bio_zh`, `bio_en`, `decision_motto_zh`, `decision_motto_en`, `recommended_scenarios` |
| 10 | `nemotron_narratives` | **多视角叙事与能力目标 / Multi-Angle Personas & Goals** | **18** | **`skills_and_expertise_zh/en`**, **`hobbies_and_interests_zh/en`**, **`career_goals_and_ambitions_zh/en`**, **`persona_general_zh/en`**, **`persona_professional_zh/en`**, **`persona_family_social_zh/en`**, **`persona_consumption_finance_zh/en`**, **`persona_digital_media_zh/en`**, **`persona_lifestyle_wellness_zh/en`** |

> **Academic Transparency Note**: Out of `135` physical columns, folding bilingual `_zh`/`_en` mirror pairs and `pid`/`persona_id`/`context` aliases yields **`~85` distinct semantic attributes**.

---

## 5. Empirical Validation Scorecard (`v5.0.0`, `seed=2026`)

### 5.1 Official Marginal & Standards Calibration (`35 / 35 [OK]`)

| Dimension | Category | Official Target | Achieved (`N=10,000`) | Status |
| :--- | :--- | :--- | :--- | :-: |
| Gender (7th Census) | Male / Female | `51.24%` / `48.76%` | `5,124 (51.24%)` / `4,876 (48.76%)` | `[OK]` |
| Urban–Rural (NBS 2025) | Urban / TownRural | `67.89%` / `32.11%` | `6,789 (67.89%)` / `3,211 (32.11%)` | `[OK]` |
| City Tier (NBS 2025) | Tier1 / Tier2 / Tier3 | `8.70%` / `23.30%` / `35.89%` | `870` / `2,330` / `3,589` | `[OK]` |
| Macro-Region (7th Census) | East / Central / West / NE | `39.90%` / `25.80%` / `27.10%` / `7.20%` | `3,990` / `2,580` / `2,710` / `720` | `[OK]` |
| Hukou Migrant Gap | Urban / Rural Hukou | `46.00%` / `54.00%` | `4,600 (46.00%)` / `5,400 (54.00%)` | `[OK]` |
| Adult Age 18+ | 18–29 / 30–44 / 45–59 / 60+ | `18.20%` / `28.40%` / `29.60%` / `23.80%` | `1,820` / `2,840` / `2,960` / `2,380` | `[OK]` |
| Education 18+ | Middle / High / Voc / Bach / Postgrad | `46.0%` / `19.5%` / `14.5%` / `17.0%` / `3.0%` | `4,600` / `1,950` / `1,450` / `1,700` / `300` | `[OK]` |
| NHSA 2025 Insurance | Insured (Emp+Gov / Res) / Uninsured | `95.00%` (`27.70%` / `67.30%`) / `5.00%` | `9,500` (`2,770` / `6,730`) / `500` | `[OK]` |
| Household Size (7th Census) | Mean across unique HH | `2.62 ± 0.03` | `2.620` (`6,088` HH, `3,706` multi-adult) | `[OK]` |
| Disposable Income Mean | Annualized Mean | `¥43,377/yr (±6%)` | `¥45,556/yr` (`¥3,796/mo`, `+5.02%`) | `[OK]` |
| Income Quintiles (Q1–Q5) | NBS 2025 Five Quintile Means | `¥10,150 / ¥22,702 / ¥35,536 / ¥55,586 / ¥103,778` | `¥10,152 / ¥22,704 / ¥35,532 / ¥55,584 / ¥103,809` (`-0.01%` to `+0.03%`) | `[OK]` |
| **31 Provinces (`GB/T 2260`)** | **All Mainland Provinces & HH Integrity** | **`31/31`, `0` HH conflicts** | **`31/31` (`0` HH conflicts; Top: Guangdong `906`, Henan `699`, Shandong `625`; Min: Tibet `42`)** | **`[OK]`** |
| **Industry (`GB/T 4754-2017`)** | **National Sector Mapping** | **`100%` valid (`≥15` sectors)** | **`100.0%` valid (`17` active sectors + `NONE`)** | **`[OK]`** |

### 5.2 Multi-Angle Narrative Uniqueness & Coherence

- **Internal Coherence Violations**: `0` (verified across student/retiree/mortgage/occupation-education/farmer-hukou/rural-no-metro/NHSA-eligibility/ATUS-routine/household-province/life-stage-career-goal rules).
- **100% Uniqueness Across `N=10,000`**: Every single one of the 12 narrative slice columns (`persona_general`, `persona_professional`, `persona_family_social`, `persona_consumption_finance`, `persona_digital_media`, `persona_lifestyle_wellness`, both `zh` and `en`) achieves **`10,000 / 10,000` unique texts**.

### 5.3 Verified Structural Correlations (`N=10,000`)

- `education ↔ cultural_capital`: `r = +0.907`
- `skill_productivity ↔ log10(income)`: `r = +0.841`
- `cultural_capital ↔ s2_deliberation_rate`: `r = +0.832`
- `openness ↔ risk_aversion`: `r = -0.815`
- `education ↔ skill_productivity`: `r = +0.776`
- `extraversion ↔ social_capital`: `r = +0.770`
- `age ↔ risk_aversion`: `r = +0.756`
- `life_satisfaction ↔ mental_distress_cesd`: `r = -0.737`
- `log10(income) ↔ subjective_class`: `r = +0.731`
- `economic_capital ↔ price_sensitivity`: `r = -0.675`
- `education ↔ subjective_class`: `r = +0.627`
- `conscientiousness ↔ discount_factor_beta`: `r = +0.603`
- `age ↔ log10(savings)`: `r = +0.508`
- `neuroticism ↔ loss_aversion_lambda`: `r = +0.448`
- `city_tier ↔ log10(income)`: `r = +0.420`

---

## 6. Privacy, Limitations & Open License

- **Zero-PII Guarantee**: 100% synthetically generated from published aggregate government communiqués and social-science survey frameworks (`seed=2026`). Contains zero real human respondent records, phone numbers, national IDs, addresses, or scraped personal social media posts.
- **Known Academic Limitations (Disclosed Transparently)**:
  1. Covers adults `18–79` only (`<18` minors appear indirectly via household size and `dependents_zh/en`).
  2. Structural correlations (`|r| ≈ 0.42–0.91`) reflect parameterized behavioral-prior synthesis and are cleaner than noisy real survey microdata (`|r| ≈ 0.15–0.45`).
  3. NBS 2025 per-capita disposable income (`¥43,377/yr`) is mapped onto adult individual records; researchers requiring strict household-pooled microdata can plug in licensed `CFPS`/`CHFS`/`CGSS` microdata via the `pid + context` protocol.
  4. Narrative slices are deterministic attribute-grounded templates rather than real 2-hour human interview transcripts (e.g., Park et al., 2024).
- **License**: Synthetic dataset released under **CC-BY-4.0**; generator & SocietyIR protocol code under **Apache-2.0**.

---

## 7. Quickstart

```python
from societyir.personas import (
    load_persona_pool_bundle,
    filter_personas,
    sample_cohort,
    personas_to_societyir_population,
)

# 1. Load full N=10,000 v5.0.0 bundle (cold decode ~0.55s, warm cache <1ms)
bundle = load_persona_pool_bundle()
print(bundle["metadata"]["version"], bundle["metadata"]["provinces_covered"])
# -> 5.0.0 31

# 2. Filter by GB/T 2260 province & GB/T 4754-2017 industry sector
sichuan_it = filter_personas(provinces=["四川省"], gb4754_industries=["I"])
print(sichuan_it[0]["persona_professional_zh"])
print(sichuan_it[0]["persona_consumption_finance_zh"])

# 3. Sample a stratified cohort and compile directly into SocietyIR PopulationSpec
cohort = sample_cohort(50, agil_domains=["A", "G", "I", "L"], seed=2026)
pop_spec = personas_to_societyir_population(cohort, include_narrative=True)
```
