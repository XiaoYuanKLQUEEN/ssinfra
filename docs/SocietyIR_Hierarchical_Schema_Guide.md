# SocietyIR v1.2 分级结构化 Schema 参考手册
# SocietyIR v1.2 Hierarchical Schema & Quickstart Guide

> **一站式双语参考**：面向社会科学初学者（仅填 **12 个 Quick 表单项** 即可开跑）到系统/机制设计研究者（全量 **196 个分级字段**、**K1–K14 制度核**、**v1.2 单周期多阶段 `clock.stages`**、**人格库绑定**与 **Phase-3 `clamp` 约束**）。
>
> - **目录版本 (Catalog Version)**: `1.2`
> - **字段总览 (Field Stats)**: 共 **196** 个字段（必填 **31** / 选填 **165** / 含缺省值 **194** / `v1.2` 新增 **21**）
> - **界面分级 (UI Tiers)**: `⚡Quick` **12** 项 · `Std` **89** 项 · `Exp` **95** 项
> - **内建资产**: **14** 个标准制度核（`K1`–`K14`）· **13** 个心理学预设（`B1`–`B13`）· **6** 个开箱即用世界模板
> - **机读 JSON 导出路径**: `societyir/schema/schema_catalog.json` & `ssinfra-ui/public/data/schema_catalog.json`

## 1. 七层分级树总览 (7-Layer Hierarchical Tree Overview)

```text
SocietyIR v1.2 World Specification
├── Layer 1: World Identity & Reproducibility          [18 fields | 5 req | 4 Quick]
│   ├── ir_version                                     ("1.0" | "1.1" | "1.2")
│   ├── metadata.*                                     (world_id⚡, title⚡, domain⚡, root_seed⚡, determinism_level, ...)
│   └── semantic_profile.*                             (strict_conservation, allow_oracle)
├── Layer 2: Clock & Intra-Tick Stages                 [14 fields | 3 req | 2 Quick | +7 v1.2]
│   └── clock.*                                        (unit⚡, total_ticks⚡, phases, max_microsteps)
│       └── clock.stages[]                             (v1.2: stage_id, active_roles, institutions, barrier)
├── Layer 3: Population, Roles & Personas              [28 fields | 5 req | 2 Quick | +7 v1.2]
│   └── population.*                                   (mode, total_agents⚡, roles⚡, strata, prior_dag, agents)
│       └── population.persona_pool_binding.*          (v1.2: enabled, pool_id, sampling_mode, inject_fields)
├── Layer 4: Conserved Resources, Public State & Units [19 fields | 5 req | 1 Quick]
│   ├── resources.*                                    (resources⚡: CONSERVED | CAPACITATED | MONOTONIC_COUNTER)
│   ├── public_state                                   (global policy rates, CPI/GDP, reference prices)
│   └── types.*                                        (dimensional unit & fixed-point scale registry)
├── Layer 5: Multiplex Networks & Observations         [32 fields | 3 req | 1 Quick]
│   ├── communication.layers.*                         (layers⚡: broadcast, cliques, SBM, power_law_hub, small_world)
│   ├── communication.exposure_funnel.*                (deliver -> attend -> absorb bounded-attention funnel)
│   └── observations.*                                 (role-scoped visibility whitelist & snapshot_lag)
├── Layer 6: Institutions (K1–K14) & Settlement        [52 fields | 6 req | 1 Quick | +7 v1.2]
│   ├── institutions.*                                 (institutions⚡: K1–K14, combinator, stage_id, resource_scope)
│   ├── constraints.{hard, soft, meta_rules}           (v1.2: Phase-3 on_violation='clamp' + clamp_min/max_expr)
│   ├── settlement.*                                   (double_entry_strict, clearing_order, atomic rollback)
│   └── invariants[]                                   (balanced_journal, nonnegative, capacity_bound, custom_assert)
└── Layer 7: Cognition, Shocks & Evaluation            [33 fields | 4 req | 1 Quick]
    ├── intents.*                                      (typed action contracts & allowed_roles)
    ├── decisions.*                                    (B1–B13 declarative presets, dual_system, llm_oracle)
    ├── events[]                                       (events⚡: scheduled Enact shocks, broadcasts, trigger_emit)
    └── evaluation.*                                   (metrics, zero-copy checkpoints, CRN counterfactuals)
```

## 2. 七层字段详细规范表 (Per-Layer Schema Reference Tables)

### 第 1 层：世界标识与可复现契约 / Layer 1: World Identity & Reproducibility

> 定义 IR 版本、世界唯一 ID、领域归属、随机种子与严格守恒语义配置文件。  
> *Defines IR version, world identity, AGIL domain, root seed, and strict conservation semantic profile.*  
> 字段数: **18**（必填 5 / 选填 13 / 含缺省 18 / Quick 4 / v1.2新增 0）

| 路径 (Path) | 类型 | 必填/选填 | 缺省值 (Default) | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `ir_version` | `enum` (`1.0`, `1.1`, `1.2`) | **必填 (Required)** · Std | `"1.2"` | **SocietyIR 版本** (IR Specification Version): 声明世界规范采用的 SocietyIR 版本；使用多阶段时钟或 K12–K14 宏观核时选择 1.2。 |
| `metadata` | `object` | **必填 (Required)** · Std | `{world_id, title, domain, ...}` | **世界元数据与复现锚点** (World Metadata & Reproducibility Anchor): 标识当前实验世界的元信息、固定随机根种子与系统内置守恒账户。 |
| ↳ `metadata.world_id` | `string` | **必填 (Required)** · ⚡Quick | `"my_society_world"` | **世界唯一标识** (World ID): 全局唯一标识符（建议英文小写+下划线），用于日志追踪与 Merkle 审计根。 |
| ↳ `metadata.title` | `string` | 选填 (Optional) · ⚡Quick | `"社会仿真实验世界"` | **实验标题** (Experiment Title): 面向人类阅读的实验名称，支持中英文。 |
| ↳ `metadata.description` | `string` | 选填 (Optional) · Std | `"基于 SocietyIR v1.2 构建的可复现社会仿真世界。"` | **实验研究说明** (Description): 描述研究问题、理论假设与政策反事实干预内容。 |
| ↳ `metadata.domain` | `enum` (6 options) | 选填 (Optional) · ⚡Quick | `"A"` | **社会系统领域（AGIL）** (Social Domain (AGIL)): 帕森斯 AGIL 功能分区：A 经济适应、G 政治/公共治理、I 社会整合、L 文化传播，或 macro 五市场宏观经济。 |
| ↳ `metadata.root_seed` | `integer` (≥0, ≤2147483647) | **必填 (Required)** · ⚡Quick | `202601` | **确定性根种子** (Deterministic Root Seed): AddressedRNG 寻址伪随机数的根种子；相同种子保证跨线程/跨机器逐位一致（CRN 反事实耦合）。 |
| ↳ `metadata.determinism_level` | `enum` (`R1_EXACT_REPLAY`, `R2_SEEDED_REEXEC`, `R3_DISTRIBUTIONAL`) | 选填 (Optional) · Std | `"R2_SEEDED_REEXEC"` | **可复现契约等级** (Determinism Contract Level): R1 逐位精确回放（录制 LLM 磁带），R2 同种子严格重跑，R3 分布统计一致。 |
| ↳ `metadata.version` | `string` | 选填 (Optional) · Exp | `"1.2.0"` | **实验版本号** (World Version): 当前实验世界配置语义版本（如 1.2.0）。 |
| ↳ `metadata.authors` | `array` | 选填 (Optional) · Exp | `["SocietyIR Researcher"]` | **作者列表** (Authors): 实验设计者或课题组署名列表。 |
| ↳ `metadata.tags` | `array` | 选填 (Optional) · Std | `["societyir", "v1.2"]` | **标签列表** (Tags): 便于检索与分类展示的关键词标签。 |
| ↳ `metadata.fixed_point_scale` | `object` | 选填 (Optional) · Exp | `{"cash": 2}` | **定点数精度映射** (Fixed-Point Scale Map): 各资源的小数位定标（例如 cash: 2 表示以“分”为最小精确整数单位，杜绝浮点误差）。 |
| ↳ `metadata.system_accounts` | `array` | 选填 (Optional) · Exp | `["@treasury", "@escrow", "@sink"]` | **系统记账对手账户** (System Counterparty Accounts): 以 @ 开头的系统对手方账户（如国库 @treasury、托管 @escrow、央行 @central_bank），确保复式记账恒为零和。 |
| `semantic_profile` | `object` | 选填 (Optional) · Exp | `{profile_id, strict_conservation, allow_oracle, ...}` | **语义配置文件** (Semantic Profile): 控制编译器是否强制开启零漂移复式守恒检查与 LLM Oracle 调用权限。 |
| ↳ `semantic_profile.profile_id` | `string` | **必填 (Required)** · Exp | `"societyir.strict_conservation.v1"` | **配置档 ID** (Profile ID): 语义校验配置档名称。 |
| ↳ `semantic_profile.strict_conservation` | `boolean` | 选填 (Optional) · Std | `true` | **强制账本严格守恒** (Strict Conservation): 开启后所有 CONSERVED 资产账本每步自动校验借贷平衡与非负约束。 |
| ↳ `semantic_profile.allow_oracle` | `boolean` | 选填 (Optional) · Exp | `true` | **允许 LLM 认知预言机** (Allow LLM Oracle): 允许智能体在 System-2 慢思考分支调用外部或本地大模型，并自动写入 OracleTape。 |
| ↳ `semantic_profile.version` | `string` | 选填 (Optional) · Exp | `"1.2"` | **配置档版本** (Profile Version): 语义配置档版本号。 |

### 第 2 层：逻辑时钟与单周期多阶段流水线 / Layer 2: Clock & Intra-Tick Stages

> 配置仿真总步数、时间粒度、7 阶段确定性步进与 v1.2 单周期子阶段编排（clock.stages）。  
> *Configures total ticks, time unit, 7-phase deterministic stepping, and v1.2 intra-tick stages.*  
> 字段数: **14**（必填 3 / 选填 11 / 含缺省 14 / Quick 2 / v1.2新增 7）

| 路径 (Path) | 类型 | 必填/选填 | 缺省值 (Default) | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `clock` | `object` | **必填 (Required)** · Std | `{unit, total_ticks, start_tick, ...}` | **逻辑时钟与阶段编排** (Logical Clock & Stage Schedule): 管理超致密逻辑时间 (tick, phase, microstep) 与同周期内的多市场先后因果顺序。 |
| ↳ `clock.unit` | `enum` (8 options) | 选填 (Optional) · ⚡Quick | `"day"` | **时间刻度单位** (Time Unit): 每个仿真 Tick 代表的现实时间粒度（如日、月、季度或交易轮次）。 |
| ↳ `clock.total_ticks` | `integer` (≥1, ≤10000) | **必填 (Required)** · ⚡Quick | `12` | **仿真总周期数** (Total Ticks): 仿真运行的总逻辑步数（建议快速验证填 6–20，宏观长周期填 24–120）。 |
| ↳ `clock.start_tick` | `integer` (≥0) | 选填 (Optional) · Exp | `0` | **起始刻度** (Start Tick): 起始逻辑刻编号（默认从 0 开始）。 |
| ↳ `clock.step_minutes` | `number` (≥0.01) | 选填 (Optional) · Exp | `1440` | **单步分钟折算** (Step Duration (Minutes)): 可选的物理时间换算值（如 1440 表示 1 天），用于时间轴可视化。 |
| ↳ `clock.phases` | `array` | 选填 (Optional) · Exp | `[...]` (7 items) | **标准 7 阶段执行序列** (7-Phase Execution Sequence): SocietyIR 固定 7 阶段确定性语义流水线，保证快照隔离与调度无关性。 |
| ↳ `clock.max_microsteps` | `integer` (≥1, ≤1024) | 选填 (Optional) · Exp | `64` | **最大微步上限** (Max Microsteps): 防止 fixpoint 不动点组合子或级联触发事件陷入无限循环的安全上界。 |
| ↳ `clock.stages` | `array` | 选填 (Optional) · Std `v1.2` | `[]` | **单周期多子阶段流水线（v1.2）** (Intra-Tick Stage Pipeline (v1.2)): v1.2 核心能力：将单个宏观 Tick 拆分为有序子阶段（如央行定息→劳动力市场→商品消费→金融信贷→宏观核算），阶段间原子提交快照。 |
| ↳ `clock.stages[].stage_id` | `string` | **必填 (Required)** · Std `v1.2` | `"stage_main"` | **子阶段 ID** (Stage ID): 子阶段唯一标识，供制度核与事件绑定。 |
| ↳ `clock.stages[].name` | `string` | 选填 (Optional) · Std `v1.2` | `"主清算阶段"` | **子阶段名称** (Stage Name): 子阶段展示标题（如“劳动力市场撮合”）。 |
| ↳ `clock.stages[].active_roles` | `array` | 选填 (Optional) · Std `v1.2` | `[]` | **参与角色列表** (Active Roles): 本子阶段激活决策的角色集合；留空则全部角色参与。 |
| ↳ `clock.stages[].institutions` | `array` | 选填 (Optional) · Std `v1.2` | `[]` | **本阶段制度核列表** (Stage Institutions): 按序在本子阶段结算的 institution_id 列表。 |
| ↳ `clock.stages[].decisions` | `array` | 选填 (Optional) · Exp `v1.2` | `[]` | **本阶段决策列表** (Stage Decisions): 限定仅在本子阶段触发的 decision_id 列表。 |
| ↳ `clock.stages[].barrier` | `enum` (`strict_commit`, `snapshot_refresh`, `none`) | 选填 (Optional) · Exp `v1.2` | `"strict_commit"` | **阶段提交屏障模式** (Stage Commit Barrier): strict_commit 表示本阶段账本与状态立即原子提交，下一阶段立即可见新工资/新利率。 |

### 第 3 层：人口结构、社会角色与人格库绑定 / Layer 3: Population, Roles & Personas

> 定义主体规模、分层抽样模式、角色配额、心理基线、布尔迪厄资本与 v1.2 真实人格库绑定。  
> *Configures agent count, stratified sampling, role quotas, psychological baselines, Bourdieu capitals, and v1.2 persona pool binding.*  
> 字段数: **28**（必填 5 / 选填 23 / 含缺省 28 / Quick 2 / v1.2新增 7）

| 路径 (Path) | 类型 | 必填/选填 | 缺省值 (Default) | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `population` | `object` | **必填 (Required)** · Std | `{mode, total_agents, roles, ...}` | **社会人口配置** (Population Specification): 以确定性方式生成全社会主体实例及其初始属性和资产分布。 |
| ↳ `population.mode` | `enum` (`exact_quota_stratified`, `conditional_prior_dag`, `explicit_manifest`, `agil_calibrated`) | **必填 (Required)** · Std | `"exact_quota_stratified"` | **人口生成模式** (Population Generator Mode): exact_quota_stratified 精确配额分层；conditional_prior_dag 条件属性 DAG；explicit_manifest 逐个点名；agil_calibrated 自动加载 AGIL 校准包。 |
| ↳ `population.total_agents` | `integer` (≥2, ≤1000000) | **必填 (Required)** · ⚡Quick | `100` | **智能体总规模** (Total Agents): 世界中的智能体总数（支持从 10 人教学原型到 100,000+ 规模混合仿真）。 |
| ↳ `population.id_prefix` | `string` | 选填 (Optional) · Exp | `"agent"` | **主体 ID 前缀** (Agent ID Prefix): 自动生成主体编号时的默认前缀（如 agent_0001）。 |
| ↳ `population.agil_domain` | `enum` (`A`, `G`, `I`, `L`) | 选填 (Optional) · Std | `"A"` | **AGIL 校准领域包** (AGIL Calibration Domain): 当 mode=agil_calibrated 时，指定加载哪一个帕森斯 AGIL 社会学人口分布包。 |
| ↳ `population.agil_pack_dir` | `string` | 选填 (Optional) · Exp | `"societyir/agil_packs"` | **AGIL 包目录路径** (AGIL Pack Directory): 存放 domain_A/G/I/L.json 校准包的目录路径。 |
| ↳ `population.roles` | `object` | **必填 (Required)** · ⚡Quick | `{resident, institution_hub, ...}` | **社会角色定义表** (Social Roles Registry): 按社会分工划分的角色表（如家庭、企业、商业银行、央行、医院、KOL 等），支持设置人数配额与初始资产。 |
| ↳ `population.roles.*.role_id` | `string` | **必填 (Required)** · Std | `"resident"` | **角色 ID** (Role ID): 角色唯一英文标识，供观测视图、意图权限与决策策略引用。 |
| ↳ `population.roles.*.name` | `string` | 选填 (Optional) · Std | `"普通居民"` | **角色名称** (Role Display Name): 界面展示的角色中文/英文名称。 |
| ↳ `population.roles.*.quota` | `integer` (≥0) | 选填 (Optional) · Std | `50` | **精确人数配额** (Exact Agent Quota): 该角色生成的精确主体数量；与 weight_bp 二选一。 |
| ↳ `population.roles.*.weight_bp` | `integer` (≥0, ≤10000) | 选填 (Optional) · Std | `5000` | **占比权重（基点）** (Role Share (bp)): 按万分比基点指定角色占总人口比例（10000 bp = 100%）。 |
| ↳ `population.roles.*.is_hub` | `boolean` | 选填 (Optional) · Std | `false` | **是否高阶枢纽/机构** (Is Hub / Institutional Actor): 标记为 True 的角色将优先接入广播网络枢纽与 System-2 慢思考层。 |
| ↳ `population.roles.*.initial_balances` | `object` | 选填 (Optional) · Std | `{"cash": 100000}` | **角色初始账本余额** (Role Initial Ledger Balances): 该角色每个主体的初始守恒资产（精确整数，如 cash: 100000 表示 1000.00 元）。 |
| ↳ `population.roles.*.psych_baseline` | `object` | 选填 (Optional) · Exp | `{authority_trust, risk_tolerance, loss_sensitivity, ...}` | **心理学参数基线** (Psychological Baseline): 权威信任、风险偏好、损失敏感、从众度与注意力槽位基线。 |
| ↳ `population.roles.*.capitals` | `object` | 选填 (Optional) · Exp | `{}` | **布尔迪厄四维资本** (Bourdieu 4-Form Capitals): 区分经济资本（守恒）、文化资本、社会关系资本与符号声望资本。 |
| ↳ `population.strata` | `array` | 选填 (Optional) · Std | `[]` | **分层抽样细则** (Stratification Strata): 在角色下进一步细分阶层、前缀、权重与静态属性。 |
| ↳ `population.prior_dag` | `array` | 选填 (Optional) · Exp | `[]` | **条件属性先验 DAG** (Conditional Attribute Prior DAG): 按因果依赖顺序从对数正态、均匀、基点正态等分布采样收入、技能或疾病严重度。 |
| ↳ `population.agents` | `array` | 选填 (Optional) · Exp | `[]` | **显式实体清单** (Explicit Agent Manifest): 逐一指定具名实体（如 19 家分级医院、央行、商业银行）及其精确属性与余额。 |
| ↳ `population.role_relations` | `array` | 选填 (Optional) · Exp | `[]` | **角色关系集合（Merton）** (Merton Role-Set Relations): 声明角色间的定向或对称制度关系（如关注、雇佣、存款、诊疗）。 |
| ↳ `population.functional_links` | `array` | 选填 (Optional) · Exp | `[]` | **AGIL 功能耦合链路** (AGIL Functional Links): 声明跨 A/G/I/L 子系统的媒介交换链路与耦合强度（bp）。 |
| ↳ `population.initial_balances` | `object` | 选填 (Optional) · Std | `{"cash": 100000}` | **全局默认初始余额** (Global Default Initial Balances): 未在角色或实体中单独覆写时使用的默认初始资产余额。 |
| ↳ `population.persona_pool_binding` | `object` | 选填 (Optional) · Std `v1.2` | `{enabled, pool_id, source_uri, ...}` | **真实人格库绑定（v1.2）** (Persona Pool Binding (v1.2)): v1.2 核心能力：将人口角色确定性绑定到真实社会调查/多维画像人格库，为每个智能体注入背景画像与心理特征。 |
| ↳ `population.persona_pool_binding.enabled` | `boolean` | 选填 (Optional) · Std `v1.2` | `false` | **启用人格库注入** (Enable Persona Binding): 是否启用外部/内置人格库自动配对。 |
| ↳ `population.persona_pool_binding.pool_id` | `string` | 选填 (Optional) · Std `v1.2` | `"agil_cn_2026_default"` | **人格库 ID** (Persona Pool ID): 选择绑定的人格画像数据集名称。 |
| ↳ `population.persona_pool_binding.source_uri` | `string` | 选填 (Optional) · Exp `v1.2` | `"societyir/personas/default_pool.jsonl"` | **人格库文件路径 / URI** (Persona Pool Source URI): 本地 JSONL/Parquet 路径或内置人格库 URI。 |
| ↳ `population.persona_pool_binding.sampling_mode` | `enum` (`stratified_quota`, `uniform_with_replacement`, `exact_id_match`, `nearest_embedding`) | 选填 (Optional) · Std `v1.2` | `"stratified_quota"` | **人格抽样匹配模式** (Persona Sampling Mode): 控制如何从人格库中按角色配额或语义相似度确定性抽样。 |
| ↳ `population.persona_pool_binding.role_archetype_map` | `object` | 选填 (Optional) · Exp `v1.2` | `{}` | **角色到人格原型映射** (Role-to-Archetype Map): 将 world 内 role_id 映射到人格库中的原型过滤标签。 |
| ↳ `population.persona_pool_binding.inject_fields` | `array` | 选填 (Optional) · Exp `v1.2` | `[...]` (4 items) | **注入属性字段列表** (Injected Persona Fields): 指定从人格记录拷贝至智能体 attrs 的字段白名单。 |

### 第 4 层：守恒资源账本、公共状态与计量单位 / Layer 4: Conserved Resources, Public State & Units

> 声明精确整数复式记账资源、每期稀缺容量池、宏观公共公告板（public_state）与量纲类型。  
> *Declares exact-integer double-entry ledgers, capacitated pools, global public_state, and dimensional unit types.*  
> 字段数: **19**（必填 5 / 选填 14 / 含缺省 18 / Quick 1 / v1.2新增 0）

| 路径 (Path) | 类型 | 必填/选填 | 缺省值 (Default) | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `resources` | `object` | **必填 (Required)** · ⚡Quick | `{cash, ...}` | **资源与账本定义表** (Resources & Ledgers Registry): 至少定义 1 项守恒或容量资源（如现金 cash、股权 shares、商品库存 goods、存款 deposits、号源 slots）。 |
| ↳ `resources.*.name` | `string` | **必填 (Required)** · Std | `"cash"` | **资源名称** (Resource Name): 账本唯一键名。 |
| ↳ `resources.*.asset` | `string` | 选填 (Optional) · Exp | `"cash"` | **底层资产符号** (Underlying Asset Symbol): 关联的底层资产名（多个资金池可共享同一 asset，如 insurance_pool 共享 cash）。 |
| ↳ `resources.*.kind` | `enum` (`CONSERVED`, `CAPACITATED`, `MONOTONIC_COUNTER`, `EPHEMERAL`) | **必填 (Required)** · Std | `"CONSERVED"` | **账本守恒类型** (Ledger Accounting Kind): CONSERVED 严格复式守恒；CAPACITATED 稀缺名额容量；MONOTONIC_COUNTER 单调计数（如曝光量）；EPHEMERAL 临时票据。 |
| ↳ `resources.*.unit` | `string` | 选填 (Optional) · Std | `"CNY_cent"` | **计量单位** (Unit): 量纲单位（如 CNY_cent、share、slot、unit）。 |
| ↳ `resources.*.scale` | `integer` (≥0, ≤8) | 选填 (Optional) · Exp | `2` | **定点小数位** (Fixed-Point Scale): 整数缩放位数（2 表示 100 = 1.00 元）。 |
| ↳ `resources.*.allow_negative` | `boolean` | 选填 (Optional) · Std | `false` | **允许透支/负余额** (Allow Negative Balance): 常规现金/库存为 False；信贷负债或央行发行账户可按需设为 True。 |
| ↳ `resources.*.capacity` | `integer` (≥0) | 选填 (Optional) · Std | `100` | **周期容量上限** (Capacity Bound): 仅用于 CAPACITATED 资源：单周期可分配的最大名额数。 |
| ↳ `resources.*.initial_supply` | `integer` | 选填 (Optional) · Exp | `0` | **初始总供给** (Initial Supply): 可选的全局初始供给校验锚点。 |
| ↳ `resources.*.initial_balances` | `object` | 选填 (Optional) · Std | `{"@treasury": 0}` | **系统账户初始余额** (System Account Initial Balances): 为国库、医保基金池、银行准备金等系统账户设置初始整数余额。 |
| ↳ `resources.*.decay_bp` | `integer` (≥0, ≤10000) | 选填 (Optional) · Exp | `0` | **每期折旧率（基点）** (Per-Tick Decay (bp)): 库存或易腐品每期自动损耗比例（万分比）。 |
| ↳ `resources.*.reset_each_tick` | `boolean` | 选填 (Optional) · Std | `false` | **每期重置容量** (Reset Each Tick): 医院每日号源或每轮放票名额设为 True，每期自动恢复满额。 |
| `public_state` | `object` | 选填 (Optional) · Std | `{}` | **全局公共状态（宏观公告板）** (Global Public State): 存储政策利率、参考价、医保报销比、CPI/GDP 宏观指标等公开状态；仅经由观测白名单向智能体暴露。 |
| `types` | `object` | 选填 (Optional) · Exp | `{cash, bp, ...}` | **量纲类型词典** (Dimensional Unit Types): 供静态编译器第 4 阶段做量纲一致性检查，防止把“元”和“人数”直接相加。 |
| ↳ `types.*.kind` | `enum` (10 options) | **必填 (Required)** · Exp | `"fixed"` | **值域类型** (Value Kind): 基础数值或定点数类型。 |
| ↳ `types.*.unit` | `string` | **必填 (Required)** · Exp | `"CNY_cent"` | **物理/经济单位** (Unit Name): 量纲标识符。 |
| ↳ `types.*.scale` | `integer` (≥0) | 选填 (Optional) · Exp | `2` | **小数定标位数** (Scale): 定点数小数位数。 |
| ↳ `types.*.min_value` | `number` | 选填 (Optional) · Exp | `0` | **下界** (Min Value): 合法最小值。 |
| ↳ `types.*.max_value` | `number` | 选填 (Optional) · Exp | — *(无缺省 / None)* | **上界** (Max Value): 合法最大值（留空表示无上界）。 |

### 第 5 层：多层社交网络、曝光漏斗与信息隔离观测 / Layer 5: Multiplex Networks, Exposure Funnel & Observations

> 定义多图拓扑、送达-注意-吸收三阶段曝光漏斗与角色级信息可见边界（防上帝视角泄漏）。  
> *Defines multiplex graph topologies, 3-stage exposure funnel, and role-scoped observation boundaries.*  
> 字段数: **32**（必填 3 / 选填 29 / 含缺省 32 / Quick 1 / v1.2新增 0）

| 路径 (Path) | 类型 | 必填/选填 | 缺省值 (Default) | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `communication` | `object` | 选填 (Optional) · Std | `{default_delay, exposure_funnel, layers, ...}` | **多层通信与社交网络** (Multiplex Communication Networks): 描述公域广播、私域小世界、兴趣社区、KOL 枢纽等并行叠加的通信网络层。 |
| ↳ `communication.layers` | `object` | 选填 (Optional) · ⚡Quick | `{social_circle, ...}` | **多层网络拓扑表** (Multiplex Graph Layers): 支持同时挂载多个网络层（如“官方公告广播 + 邻里微信群 + KOL 关注网”）。 |
| ↳ `communication.layers.*.layer_id` | `string` | **必填 (Required)** · Std | `"social_circle"` | **网络层 ID** (Layer ID): 网络层唯一名称，供观测视图与传染核引用。 |
| ↳ `communication.layers.*.generator` | `enum` (7 options) | **必填 (Required)** · Std | `"watts_strogatz_small_world"` | **图拓扑生成器** (Graph Topology Generator): 7 种确定性图生成器：公域广播、全连通小群、稀疏随机图、社区分块 SBM、无标度枢纽、小世界与算法推荐曝光流。 |
| ↳ `communication.layers.*.representation` | `enum` (`IMPLICIT_DESCRIPTOR`, `GROUP_MAILBOX`, `CSR_STATIC`, `EPHEMERAL_TICK`) | 选填 (Optional) · Exp | `"CSR_STATIC"` | **底层存储表示** (Graph Storage Representation): 10 万级大规模仿真中，广播用 IMPLICIT_DESCRIPTOR、小群用 GROUP_MAILBOX 可将边存储降为 O(N)。 |
| ↳ `communication.layers.*.directed` | `boolean` | 选填 (Optional) · Std | `false` | **是否有向图** (Directed Graph): 粉丝关注/官方广播为 True，熟人/同事互助群为 False。 |
| ↳ `communication.layers.*.params` | `object` | 选填 (Optional) · Std | `{"k": 6, "p_rewire": 0.1}` | **拓扑参数** (Topology Parameters): 如 group_size、k、p_rewire、hub_count、intra_p/inter_p 等。 |
| ↳ `communication.layers.*.p_deliver_bp` | `integer` (≥0, ≤10000) | 选填 (Optional) · Exp | `9500` | **消息送达率（基点）** (Delivery Probability (bp)): 曝光漏斗第 1 关：消息成功触达收件箱的概率（10000 = 100%）。 |
| ↳ `communication.layers.*.p_attend_bp` | `integer` (≥0, ≤10000) | 选填 (Optional) · Exp | `8000` | **注意力点击率（基点）** (Attention Probability (bp)): 曝光漏斗第 2 关：受众在有限注意力下实际阅读的概率。 |
| ↳ `communication.layers.*.p_absorb_bp` | `integer` (≥0, ≤10000) | 选填 (Optional) · Exp | `7000` | **信念吸收率（基点）** (Absorption Probability (bp)): 曝光漏斗第 3 关：阅读后采信并更新内心信念的概率。 |
| ↳ `communication.layers.*.delay_ticks` | `integer` (≥0) | 选填 (Optional) · Std | `0` | **信息传播延迟（步）** (Propagation Delay (Ticks)): 消息发出后经过多少个 Tick 到达接收方。 |
| ↳ `communication.layers.*.fidelity_bp` | `integer` (≥0, ≤10000) | 选填 (Optional) · Exp | `9500` | **信息保真度（基点）** (Signal Fidelity (bp)): 低于 10000 时表示口口相传中存在噪声或失真。 |
| ↳ `communication.layers.*.source_roles` | `array` | 选填 (Optional) · Exp | `[]` | **发信源角色限制** (Allowed Source Roles): 限制仅指定角色可在此层发声（如官方媒体或 KOL）。 |
| ↳ `communication.layers.*.target_roles` | `array` | 选填 (Optional) · Exp | `[]` | **接收受众角色限制** (Allowed Target Roles): 限制仅指定角色接收此层消息。 |
| ↳ `communication.default_delay` | `integer` (≥0) | 选填 (Optional) · Exp | `0` | **全局默认延迟** (Default Delay (Ticks)): 未单设延迟的网络层继承的默认传播时滞。 |
| ↳ `communication.exposure_funnel` | `object` | 选填 (Optional) · Exp | `{max_delay_ticks, default_attention_slots, default_confidence_bound_bp, ...}` | **有限注意力曝光漏斗** (Bounded-Attention Exposure Funnel): 基于 Simon 有限注意力与 Hegselmann-Krause 有界置信的全局消息过滤参数。 |
| ↳ `communication.exposure_funnel.max_delay_ticks` | `integer` (≥0) | 选填 (Optional) · Exp | `4` | **最大在途时滞** (Max In-Flight Delay): 超过此时滞的过期消息将被自动丢弃。 |
| ↳ `communication.exposure_funnel.default_attention_slots` | `integer` (≥1) | 选填 (Optional) · Exp | `6` | **默认每步注意力槽位** (Default Attention Slots): 每个主体单步最多能处理的消息条数。 |
| ↳ `communication.exposure_funnel.default_confidence_bound_bp` | `integer` (≥0, ≤10000) | 选填 (Optional) · Exp | `7500` | **默认有界置信阈值（bp）** (Default Confidence Bound (bp)): 观点差距超出此阈值时受众产生排斥不吸收。 |
| ↳ `communication.exposure_funnel.default_trust_bp` | `integer` (≥0, ≤10000) | 选填 (Optional) · Exp | `8000` | **默认信源信任度（bp）** (Default Source Trust (bp)): 默认信息来源加权信任系数。 |
| `observations` | `object` | 选填 (Optional) · Std | `{resident_view, ...}` | **角色隔离观测视图** (Role-Scoped Observation Views): 严格界定每个角色在 Phase 1 能看到哪些公共状态、自身字段、账本余额与社交层，杜绝信息穿越。 |
| ↳ `observations.*.view_id` | `string` | **必填 (Required)** · Std | `"default_view"` | **视图 ID** (View ID): 观测视图唯一名称，供 decisions.observation_view 绑定。 |
| ↳ `observations.*.role` | `string` | 选填 (Optional) · Std | `"resident"` | **绑定角色** (Target Role): 应用本视图的角色名。 |
| ↳ `observations.*.public_fields` | `array` | 选填 (Optional) · Std | `[]` | **可见公共字段** (Visible Public Fields): 允许从 public_state 读取的字段白名单。 |
| ↳ `observations.*.self_fields` | `array` | 选填 (Optional) · Std | `[]` | **可见自身属性** (Visible Self Attributes): 允许智能体观测到的自身 attrs 字段。 |
| ↳ `observations.*.neighbor_fields` | `array` | 选填 (Optional) · Exp | `[]` | **可见邻居公开属性** (Visible Neighbor Attributes): 允许通过网络邻居观测到的公开信号字段。 |
| ↳ `observations.*.ledgers` | `array` | 选填 (Optional) · Std | `["cash"]` | **可见个人账本** (Visible Ledgers): 主体可读取的自身余额账本列表。 |
| ↳ `observations.*.layers` | `array` | 选填 (Optional) · Std | `[]` | **接入通信网络层** (Subscribed Network Layers): 该角色收听消息的多图网络层 ID 列表。 |
| ↳ `observations.*.snapshot_lag` | `integer` (≥0) | 选填 (Optional) · Exp | `0` | **观测信息滞后（步）** (Observation Snapshot Lag): 模拟统计局宏观数据滞后发布（如 lag=1 只能看到上期 CPI/GDP）。 |
| ↳ `observations.*.attention_slots` | `integer` (≥0) | 选填 (Optional) · Exp | `6` | **视图注意力槽位上限** (View Attention Slots): 覆写该角色每期最多接收的消息条数。 |
| ↳ `observations.*.fidelity_bp` | `integer` (≥0, ≤10000) | 选填 (Optional) · Exp | `10000` | **观测保真度（基点）** (Observation Fidelity (bp)): 信息观测准确度基点（10000 = 无观测噪声）。 |
| ↳ `observations.*.include_last_outcome` | `boolean` | 选填 (Optional) · Exp | `true` | **包含上期裁决反馈** (Include Last Outcome): 将上期意图是否成交/录取反馈给主体，驱动强化与抱负学习。 |

### 第 6 层：制度核（K1–K14）、代数合取、准入约束与原子清算 / Layer 6: Institutions (K1–K14), Combinators, Constraints & Settlement

> 装配确定性制度核与 4 种代数合取子，配置 Phase-3 硬约束（含 v1.2 clamp 截断）、原子结算与守恒不变量。  
> *Assembles K1–K14 kernels and combinators, Phase-3 hard constraints (with v1.2 clamp), atomic settlement, and invariants.*  
> 字段数: **52**（必填 6 / 选填 46 / 含缺省 51 / Quick 1 / v1.2新增 7）

| 路径 (Path) | 类型 | 必填/选填 | 缺省值 (Default) | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `institutions` | `object` | **必填 (Required)** · ⚡Quick | `{main_allocator, ...}` | **制度清算核与合取流水线** (Institutions & Kernel Pipelines): 定义社会规则的物理法则：从 K1–K14 标准制度核中选择（或用 sequential/parallel/groupby/fixpoint 组合）。 |
| ↳ `institutions.*.institution_id` | `string` | **必填 (Required)** · Std | `"main_institution"` | **制度核 ID** (Institution ID): 制度唯一名称，用于 Enact 政策改写与清算顺序引用。 |
| ↳ `institutions.*.kernel` | `enum` (14 options) | 选填 (Optional) · Std `v1.2` | `"std.allocate.capacity@1"` | **标准制度核（K1–K14）** (Canonical Kernel (K1–K14)): 包含 K1–K11 经典制度核及 v1.2 新增 K12 挂牌市场、K13 资产负债表与信贷、K14 横截面宏观统计聚合。 |
| ↳ `institutions.*.version` | `integer` (≥1) | 选填 (Optional) · Exp | `1` | **制度版本号** (Institution Version): 每次 Enact 政策改革递增版本号，用于因果对比与审计追踪。 |
| ↳ `institutions.*.intent_types` | `array` | 选填 (Optional) · Std | `[]` | **受理意图类型** (Accepted Intent Types): 声明该制度核路由接收哪些智能体动作意图。 |
| ↳ `institutions.*.resource_scope` | `array` | 选填 (Optional) · Std | `["cash"]` | **资源能力边界** (Resource Capability Scope): 最小权限声明：编译器与运行时 Reference Monitor 禁止制度核触碰范围外账本。 |
| ↳ `institutions.*.params` | `object` | 选填 (Optional) · Std | `{}` | **制度核参数** (Kernel Parameters): 具体制度规则参数（如容量、手续费率、利率、准备金率、挂牌撮合模式等）。 |
| ↳ `institutions.*.tie_break` | `enum` (`addressed_rng`, `agent_id_asc`, `logical_seq`, `pro_rata`) | 选填 (Optional) · Exp | `"addressed_rng"` | **并列打破策略** (Tie-Break Rule): 同分/同价竞争时的确定性打破规则。 |
| ↳ `institutions.*.phase` | `string` | 选填 (Optional) · Exp | `"resolve"` | **归属执行阶段** (Execution Phase): 默认在 resolve 阶段执行。 |
| ↳ `institutions.*.stage_id` | `string` | 选填 (Optional) · Exp `v1.2` | `""` | **绑定单周期子阶段（v1.2）** (Bound Intra-Tick Stage (v1.2)): 将制度核绑定至 clock.stages 中的具体子阶段。 |
| ↳ `institutions.*.staleness_class` | `enum` (5 options) | 选填 (Optional) · Exp | `"STRICT_LOGICAL_BATCH"` | **分布式一致性类别** (Distributed Staleness Class): 供分布式 Lowering 调度器自动推导分片同步策略。 |
| ↳ `institutions.*.enabled` | `boolean` | 选填 (Optional) · Std | `true` | **是否启用** (Enabled): 可一键关闭特定制度核以执行消融实验。 |
| ↳ `institutions.*.combinator` | `object` | 选填 (Optional) · Exp | — *(无缺省 / None)* | **代数合取组合子** (Algebraic Combinator): 使用 sequential、parallel、groupby 或 fixpoint 将多个制度核无胶水代码地组合。 |
| ↳ `institutions.*.combinator.op` | `enum` (`sequential`, `parallel`, `groupby`, `fixpoint`) | **必填 (Required)** · Exp | `"sequential"` | **合取运算符** (Combinator Operator): sequential 串联、parallel 并联、groupby 分组并行（如按医院分诊）、fixpoint 有界不动点迭代。 |
| ↳ `institutions.*.combinator.adapter` | `enum` (6 options) | 选填 (Optional) · Exp | `"allocated_only"` | **串联意图适配器** (Sequential Adapter): 控制前级核哪些成功意图流向后级核（如仅挂上号的患者进入医保报销）。 |
| ↳ `institutions.*.combinator.key` | `string` | 选填 (Optional) · Exp | `"provider_id"` | **分组键名** (GroupBy Key): groupby 合取子拆分意图的 payload 字段名。 |
| ↳ `institutions.*.combinator.max_microsteps` | `integer` (≥1) | 选填 (Optional) · Exp | `8` | **不动点最大迭代步** (Fixpoint Max Microsteps): fixpoint 合取子的确定性终止上限。 |
| ↳ `institutions.*.combinator.converged_expr` | `safe_expr` | 选填 (Optional) · Exp | `"true"` | **收敛判定表达式** (Convergence SafeExpr): 纯终止 SafeExpr 布尔表达式，满足即结束不动点循环。 |
| ↳ `institutions.*.combinator.overflow` | `enum` (`abort_with_trace`, `return_last`) | 选填 (Optional) · Exp | `"abort_with_trace"` | **超限处置策略** (Overflow Policy): 达到 max_microsteps 未收敛时报错留痕或返回末次结果。 |
| ↳ `institutions.*.macro` | `string` | 选填 (Optional) · Exp | `""` | **L1 卫生领域宏引用** (L1 Hygienic Macro Reference): 引用内置宏（如 macro.stock_call_auction@1），编译期自动脱糖为 L0 标准核。 |
| `constraints` | `object` | 选填 (Optional) · Std | `{"hard": [], "soft": [], "meta_rules": []}` | **准入硬约束、软成本与元规则** (Hard Gates, Soft Costs & Meta-Rules): 在 Phase 3 (Admit) 统一对意图执行合法性拦截、数值夹紧（v1.2 clamp）或软摩擦成本计费。 |
| ↳ `constraints.hard` | `array` | 选填 (Optional) · Std `v1.2` | `[]` | **Phase-3 硬准入约束（支持 v1.2 clamp）** (Phase-3 Hard Constraints (incl. v1.2 clamp)): 校验意图参数（如余额充足、涨跌停价格带、合规加班工时）；v1.2 支持 on_violation="clamp" 自动将越界数值截断到可行区间！ |
| ↳ `constraints.hard[].id` | `string` | 选填 (Optional) · Std | `"gate_1"` | **约束 ID** (Constraint ID): 硬约束唯一标识。 |
| ↳ `constraints.hard[].expr` | `safe_expr` | **必填 (Required)** · Std | `"intent.qty > 0"` | **SafeExpr 校验表达式** (SafeExpr Predicate): 无副作用、必终止表达式（例如 intent.withdraw_cent <= balances.cash）。 |
| ↳ `constraints.hard[].on_violation` | `enum` (`reject`, `clamp`, `abort`, `sanitize`) | 选填 (Optional) · Std `v1.2` | `"reject"` | **违规处置模式（含 clamp）** (On-Violation Action (incl. clamp)): reject 拒绝该意图；clamp（v1.2）将越界数值平滑夹紧至 [clamp_min_expr, clamp_max_expr] 后放行；sanitize 清洗；abort 立即中止。 |
| ↳ `constraints.hard[].clamp_field` | `string` | 选填 (Optional) · Exp `v1.2` | `""` | **夹紧目标字段（v1.2）** (Clamp Target Payload Field (v1.2)): 当 on_violation=clamp 时，指定需要截断修正的 intent payload 字段名。 |
| ↳ `constraints.hard[].clamp_min_expr` | `safe_expr` | 选填 (Optional) · Exp `v1.2` | `"0"` | **夹紧下界表达式（v1.2）** (Clamp Lower Bound Expr (v1.2)): 计算允许最小值的 SafeExpr 表达式。 |
| ↳ `constraints.hard[].clamp_max_expr` | `safe_expr` | 选填 (Optional) · Exp `v1.2` | `"balances.cash"` | **夹紧上界表达式（v1.2）** (Clamp Upper Bound Expr (v1.2)): 计算允许最大值的 SafeExpr 表达式（如账户余额或涨停价）。 |
| ↳ `constraints.hard[].roles` | `array` | 选填 (Optional) · Exp | `[]` | **适用角色** (Scoped Roles): 留空则对所有角色生效。 |
| ↳ `constraints.hard[].intent_types` | `array` | 选填 (Optional) · Exp | `[]` | **适用意图类型** (Scoped Intent Types): 仅拦截指定意图类型。 |
| ↳ `constraints.soft` | `array` | 选填 (Optional) · Exp | `[]` | **软摩擦与惩罚成本** (Soft Penalty Costs): 不拦截行为，但按公式扣除交易税、环保罚金或社会声誉成本。 |
| ↳ `constraints.soft[].id` | `string` | 选填 (Optional) · Exp | `"cost_1"` | **软约束 ID** (Soft Cost ID): 软约束标识。 |
| ↳ `constraints.soft[].expr` | `safe_expr` | **必填 (Required)** · Exp | `"0"` | **成本公式** (Cost SafeExpr): 计算惩罚额的 SafeExpr。 |
| ↳ `constraints.soft[].weight_bp` | `integer` | 选填 (Optional) · Exp | `1000` | **惩罚权重（基点）** (Weight (bp)): 成本缩放基点。 |
| ↳ `constraints.soft[].asset` | `string` | 选填 (Optional) · Exp | `"cash"` | **扣费资产** (Charged Asset): 扣减的守恒账本名。 |
| ↳ `constraints.soft[].penalty_account` | `string` | 选填 (Optional) · Exp | `"@sink"` | **罚金接收账户** (Penalty Account): 接收罚金的系统账户（如 @tax_pool 或 @sink）。 |
| ↳ `constraints.meta_rules` | `array` | 选填 (Optional) · Exp | `[]` | **版本化制度元规则** (Versioned Meta-Rules): 定义在特定周期或条件下自动修订制度参数的治理元规则。 |
| `settlement` | `object` | 选填 (Optional) · Std | `{mode, clearing_order, default_treasury_account, ...}` | **原子复式清算配置** (Atomic Double-Entry Settlement): 控制 Phase 5 所有账本记账分录与状态突变的原子提交、回滚策略及清算次序。 |
| ↳ `settlement.mode` | `enum` (`atomic_batch`, `double_entry_strict`, `escrow_release`, `phased_commit`) | 选填 (Optional) · Std | `"double_entry_strict"` | **清算模式** (Settlement Mode): 推荐使用 double_entry_strict 以保证每笔转账零漂移复式平衡。 |
| ↳ `settlement.clearing_order` | `enum` (`declaration_order`, `topological`, `lexicographical`) | 选填 (Optional) · Exp | `"declaration_order"` | **多制度核清算次序** (Clearing Order): 确定多制度核之间的稳定结算顺序（也可传入显式 institution_id 数组）。 |
| ↳ `settlement.default_treasury_account` | `string` | 选填 (Optional) · Exp | `"@treasury"` | **默认国库账户** (Default Treasury Account): 默认财政/收费对手方系统账户。 |
| ↳ `settlement.default_escrow_account` | `string` | 选填 (Optional) · Exp | `"@escrow"` | **默认托管账户** (Default Escrow Account): 议价、拍卖或撮合锁定资金的默认托管账户。 |
| ↳ `settlement.default_sink_account` | `string` | 选填 (Optional) · Exp | `"@sink"` | **默认损耗/销毁账户** (Default Sink Account): 消耗、罚金或折旧资产的默认归集系统账户。 |
| ↳ `settlement.fail_on_invariant_violation` | `boolean` | 选填 (Optional) · Std | `true` | **违反不变量时快速熔断** (Fail Fast on Invariant Violation): 开启后任何守恒或非负违规都会原子回滚并抛出审计错误。 |
| ↳ `settlement.atomic` | `boolean` | 选填 (Optional) · Exp | `true` | **全周期事务原子性** (Atomic Commit): 保证单周期全部突变要么全成功，要么全回滚。 |
| `invariants` | `array` | 选填 (Optional) · Std | `[...]` (2 items) | **运行时形式化不变量** (Runtime Formal Invariants): 每步提交前由引擎自动执行的 Assert 守恒检查（借贷平衡、非负、容量上界或自定义公式）。 |
| ↳ `invariants[].invariant_id` | `string` | 选填 (Optional) · Std | `"inv_cash_balanced"` | **不变量 ID** (Invariant ID): 不变量审计标识。 |
| ↳ `invariants[].kind` | `enum` (`balanced_journal`, `nonnegative`, `capacity_bound`, `custom_assert`) | **必填 (Required)** · Std | `"balanced_journal"` | **校验类型** (Invariant Kind): balanced_journal 复式零和；nonnegative 非负余额；capacity_bound 容量不超发；custom_assert 自定义表达式。 |
| ↳ `invariants[].asset` | `string` | 选填 (Optional) · Std | `"cash"` | **检查资产名** (Target Asset): 被校验的账本名称。 |
| ↳ `invariants[].expr` | `safe_expr` | 选填 (Optional) · Exp | `""` | **自定义断言公式** (Custom Assert SafeExpr): kind=custom_assert 时必填的布尔 SafeExpr。 |
| ↳ `invariants[].severity` | `enum` (`fatal`, `error`, `warn`) | 选填 (Optional) · Std | `"fatal"` | **严重级别** (Severity): fatal 将立即触发原子回滚。 |
| ↳ `invariants[].check_every_tick` | `boolean` | 选填 (Optional) · Exp | `true` | **每步强制检查** (Check Every Tick): 是否每个仿真周期均执行断言。 |

### 第 7 层：认知决策、动作意图、政策冲击与实验评估 / Layer 7: Cognitive Decisions, Policy Shocks & Evaluation

> 定义动作契约（intents）、B1–B13 行为代数或 LLM 混合决策、定时/条件政策冲击（Enact）与反事实评估指标。  
> *Defines typed intents, B1–B13 declarative or LLM-hybrid decisions, scheduled/triggered shocks, and evaluation metrics.*  
> 字段数: **33**（必填 4 / 选填 29 / 含缺省 33 / Quick 1 / v1.2新增 0）

| 路径 (Path) | 类型 | 必填/选填 | 缺省值 (Default) | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `intents` | `object` | 选填 (Optional) · Std | `{submit_request, ...}` | **动作意图契约表** (Typed Action Intent Schemas): 规定每个角色可以提交哪些强类型动作及其 payload 字段约束。 |
| ↳ `intents.*.intent_type` | `string` | **必填 (Required)** · Std | `"submit_request"` | **意图类型名** (Intent Type): 动作唯一名称（如 seek_care、place_order、withdraw_deposit）。 |
| ↳ `intents.*.allowed_roles` | `array` | 选填 (Optional) · Std | `[]` | **允许提交的角色** (Allowed Roles): 仅列表中的角色可合法提交该意图，防止越权操作。 |
| ↳ `intents.*.fields` | `object` | 选填 (Optional) · Std | `{}` | **载荷字段类型定义** (Payload Fields Schema): 定义每个字段的类型、单位、上下界与是否必填。 |
| ↳ `intents.*.preconditions` | `array` | 选填 (Optional) · Exp | `[]` | **前置条件表达式** (Precondition SafeExprs): 提交前必须满足的 SafeExpr 列表。 |
| `decisions` | `object` | 选填 (Optional) · Std | `{resident_decision, ...}` | **认知与行为决策策略** (Cognitive & Behavioral Decisions): 将角色与观察视图绑定到纯声明式心理学模型（B1–B13）、快慢双系统或 LLM Oracle。 |
| ↳ `decisions.*.decision_id` | `string` | **必填 (Required)** · Std | `"default_decision"` | **决策器 ID** (Decision ID): 决策模块唯一名称。 |
| ↳ `decisions.*.role` | `string` | 选填 (Optional) · Std | `"resident"` | **负责角色** (Target Role): 执行本决策策略的社会角色。 |
| ↳ `decisions.*.cognitive_mode` | `enum` (8 options) | 选填 (Optional) · Std | `"declarative_algebra"` | **认知计算范式** (Cognitive Mode): declarative_algebra 零 Python 纯 JSON 心理学算子；dual_system 快慢思考路由；llm_oracle 接入大模型并支持 R1 磁带回放。 |
| ↳ `decisions.*.observation_view` | `string` | 选填 (Optional) · Std | `"default_view"` | **绑定观测视图** (Bound Observation View): 指向 Layer 5 中声明的 view_id。 |
| ↳ `decisions.*.allowed_intents` | `array` | 选填 (Optional) · Std | `[]` | **可输出意图列表** (Allowed Intents): 限制本决策器可产出的意图名称集合。 |
| ↳ `decisions.*.action_space` | `object` | 选填 (Optional) · Std | `{"generator": "static_list", "candidates": []}` | **候选动作空间** (Candidate Action Space): 声明离散候选动作列表或参数化生成器。 |
| ↳ `decisions.*.strategy` | `object` | 选填 (Optional) · Std | `{op, temperature, choice, ...}` | **心理学/博弈策略算子树** (Behavioral Strategy Tree): 支持直接选用 B1–B13 心理学预设（如前景理论、Level-k、规范从众、EWA 学习）。 |
| ↳ `decisions.*.learning` | `array` | 选填 (Optional) · Exp | `[]` | **跨期自适应学习规则** (Adaptive Learning Transitions): 在每期末依据成交反馈更新抱负水平、EWA 吸引力或贝叶斯信念。 |
| ↳ `decisions.*.enabled` | `boolean` | 选填 (Optional) · Exp | `true` | **是否启用** (Enabled): 控制决策器启停。 |
| `events` | `array` | 选填 (Optional) · ⚡Quick | `[]` | **外生政策冲击与内生触发事件** (Policy Shocks & Triggered Events): 配置定时政策改革（如第 5 天央行加息、医保提标、实名抽签切换）或满足阈值自动触发的应急熔断。 |
| ↳ `events[].event_id` | `string` | 选填 (Optional) · Std | `"policy_shock_1"` | **事件 ID** (Event ID): 事件唯一标识。 |
| ↳ `events[].kind` | `enum` (`emit`, `sample`, `trigger_emit`) | **必填 (Required)** · Std | `"emit"` | **事件触发类型** (Event Kind): emit 定时确定触发；sample 按概率随机采样；trigger_emit 满足 SafeExpr 条件时内生触发。 |
| ↳ `events[].topic` | `string` | **必填 (Required)** · Std | `"enact_rule"` | **事件主题** (Event Topic): 常用主题：enact_rule（制度规则切换）、broadcast（公域广播通知）、liquidity_injection（流动性注入）。 |
| ↳ `events[].tick` | `integer` (≥0) | 选填 (Optional) · Std | `5` | **触发周期** (Trigger Tick): 政策干预生效的逻辑周期编号。 |
| ↳ `events[].condition` | `safe_expr` | 选填 (Optional) · Exp | `""` | **内生触发条件** (Trigger Condition SafeExpr): kind=trigger_emit 时的布尔条件（如挤兑率超过 30% 自动触发央行托底）。 |
| ↳ `events[].probability_bp` | `integer` (≥0, ≤10000) | 选填 (Optional) · Exp | `10000` | **触发概率（基点）** (Probability (bp)): kind=sample 时的每期采样概率（10000 = 100%）。 |
| ↳ `events[].payload` | `object` | 选填 (Optional) · Std | `{}` | **事件载荷内容** (Event Payload): 包含目标制度新参数、public_state 补丁或广播文本。 |
| ↳ `events[].target_phase` | `integer` (≥0, ≤6) | 选填 (Optional) · Exp | `0` | **生效阶段索引** (Target Phase Index): 0=Activate（规则生效），1=Observe（消息广播）。 |
| `evaluation` | `object` | 选填 (Optional) · Std | `{metrics, sample_every_ticks, checkpoints, ...}` | **实验评估指标与反事实对照** (Evaluation Metrics & Counterfactuals): 配置每期采集的宏观/个体指标、零拷贝分叉检查点与 CRN 反事实对照实验方案。 |
| ↳ `evaluation.metrics` | `array` | 选填 (Optional) · Std | `[]` | **追踪指标列表** (Tracked Metrics): 定义每步自动计算的 SafeExpr 或聚合统计量（均值、基尼系数、P95 等）。 |
| ↳ `evaluation.metrics[].metric_id` | `string` | 选填 (Optional) · Std | `"metric_1"` | **指标 ID** (Metric ID): 指标唯一标识。 |
| ↳ `evaluation.metrics[].expr` | `safe_expr` | 选填 (Optional) · Std | `""` | **指标公式** (Metric SafeExpr): 用于读取 public_state 或账本余额的 SafeExpr。 |
| ↳ `evaluation.metrics[].aggregation` | `enum` (10 options) | 选填 (Optional) · Std | `"mean"` | **横截面聚合函数** (Aggregation Operator): 支持求和、均值、基尼系数与分位数统计。 |
| ↳ `evaluation.sample_every_ticks` | `integer` (≥1) | 选填 (Optional) · Exp | `1` | **采样间隔（步）** (Sample Every N Ticks): 每 N 个 Tick 记录一次完整指标快照。 |
| ↳ `evaluation.checkpoints` | `array` | 选填 (Optional) · Exp | `[]` | **零拷贝分叉检查点** (Zero-Copy Fork Checkpoints): 指定生成持久化语义快照的 Tick 列表，用于后续秒级反事实分叉。 |
| ↳ `evaluation.counterfactuals` | `array` | 选填 (Optional) · Exp | `[]` | **CRN 反事实对照实验组** (CRN Counterfactual Treatments): 在保持 AddressedRNG 随机耦合不变的前提下，对比不同政策冲击的因果净效应 Δ(t)。 |
| ↳ `evaluation.hypotheses` | `array` | 选填 (Optional) · Exp | `[]` | **研究假设清单** (Research Hypotheses): 记录预期因果方向与统计检验阈值。 |

## 3. 标准制度清算核参考表 (Canonical Resolution Kernels K1–K14)

| 编号 | Canonical Kernel ID | 引入版本 | 中文名称 / English Name | 一致性级别 (Staleness) | 核心参数与典型场景 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **K1** | `std.formula_budgeted@1` | v1.0 | **预算受限公式清算核**<br>_Budgeted Formula & Reimbursement Kernel_ | `STRICT_CONSISTENT_OR_QUOTA` | 基于整数基点公式执行医保报销、税收征收、补贴发放，并在资金池不足时自动按比例折减（PRO_RATA_HAIRCUT）以保证严格非负守恒。<br>参数: `mode`, `asset`, `fund_account`, `treasury_account`；场景: 医保门诊报销 / 定向财政补贴 / 阶梯税收再分配 |
| **K2** | `std.allocate.capacity@1` | v1.0 | **稀缺容量分配与抽签核**<br>_Capacitated Rationing, Priority Queue & Lottery Kernel_ | `STRICT_CONSISTENT_OR_QUOTA` | 对医院号源、演唱会门票、晋升名额等每期稀缺容量执行分数排序（priority_score）、先到先得（fifo）或可复现加密抽签（seeded_lottery），支持同步扣款。<br>参数: `resource_id`, `capacity`, `method`, `score_field`；场景: 医院挂号分诊 / 演唱会抢票与实名抽签 / 职场晋升锦标赛 |
| **K3** | `std.auction.uniform_call@1` | v1.0 | **集合竞价统一出清核**<br>_Uniform-Price Call Auction Kernel_ | `STRICT_LOGICAL_BATCH` | 汇总同周期全部买卖限价单，寻找最大成交量统一出清价，支持涨跌停限制与按比例成交（pro_rata），一次原子清算现金与证券账本。<br>参数: `cash_asset`, `security_asset`, `price_band_bp`, `tick_size`；场景: 股票集合竞价 / 碳排放权交易 / 大宗商品批量出清 |
| **K4** | `std.lob.continuous@1` | v1.0 | **连续双向限价订单簿核**<br>_Continuous Limit Order Book (CLOB) Kernel_ | `EXPLICIT_ORDER` | 维护价格优先、时间优先的挂单簿，按规范逻辑顺序逐笔撮合限价单与市价单，并保留未成交挂单至后续周期。<br>参数: `cash_asset`, `security_asset`, `tick_size`, `fee_bp`；场景: 高频股票盘中交易 / 加密资产交易所 / 做市商流动性冲击 |
| **K5** | `std.match.bilateral@1` | v1.0 | **双边稳定匹配核（Gale-Shapley）**<br>_Two-Sided Bilateral Matching (Deferred Acceptance) Kernel_ | `STRICT_LOGICAL_BATCH` | 实现多对一/一对一延迟接受算法（Gale-Shapley 1962），输出零阻塞对（zero blocking pairs）证明证书，并自动签订合同与划转薪资。<br>参数: `proposer_role`, `receiver_role`, `quota_field`, `wage_asset`；场景: 劳动力招聘匹配 / 择校招生录取 / 公租房配对 |
| **K6** | `std.rank.feed_exposure@1` | v1.0 | **算法信息流排序与爆款流量池核**<br>_Algorithmic Feed Ranking & Viral Traffic-Pool Kernel_ | `BOUNDED_STALENESS_OK` | 纯整数基点打分排序推荐内容（新鲜度、互动率、地域标签、关注亲密度），按受限注意力槽位（attention_slots）分发曝光并推进阶梯流量池晋级。<br>参数: `feed_slots`, `weights_bp`, `viral_tiers`, `geo_boost_bp`；场景: 小红书/抖音爆款推荐 / 信息茧房演化 / 平台算法权重 A/B 实验 |
| **K7** | `std.vote.collective@1` | v1.0 | **集体投票与规则演进核**<br>_Collective Choice & Institutional Voting Kernel_ | `STRICT_LOGICAL_BATCH` | 支持多数决、绝对多数、二次方投票与法定人数校验，表决通过后自动发出 Enact 规则变更，实现奥斯特罗姆式自治治理。<br>参数: `voting_rule`, `quorum_bp`, `pass_threshold_bp`, `enact_on_pass`；场景: 社区自治公投 / 公共池塘资源治理（Ostrom） / 委员会政策表决 |
| **K8** | `std.flow.contagion@1` | v1.0 | **复杂传染与双缓冲扩散核**<br>_Double-Buffered Complex Contagion & Opinion Flow Kernel_ | `DYNAMIC_TIGHTEN` | 基于多层社交网络执行双缓冲同步传播，支持 Centola 阈值型复杂传染、Granovetter 从众与有界置信观点演化，杜绝遍历顺序偏差。<br>参数: `layer_id`, `state_field`, `threshold_count`, `threshold_bp`；场景: 职场焦虑传染 / 银行挤兑恐慌蔓延 / 谣言与官方辟谣竞争 |
| **K9** | `std.auction.sealed_bid@1` | v1.1 | **密封投标拍卖核（一价/二价/Vickrey）**<br>_Sealed-Bid Auction (First-Price / Second-Price / Vickrey) Kernel_ | `STRICT_LOGICAL_BATCH` | 支持单品或多品密封招标与拍卖（一价、二价维克里、保留价校验），防止报价泄露并原子划转成交款项。<br>参数: `pricing_rule`, `reserve_price`, `units`, `cash_asset`；场景: 频谱/土地招拍挂 / 政府采购竞标 / 广告位二价竞拍 |
| **K10** | `std.protocol.bargain@1` | v1.1 | **多轮议价与协议状态机核**<br>_Multi-Round Bargaining & Protocol FSM Kernel_ | `EXPLICIT_ORDER` | 管理双边交替报价、还价、接受、违约与托管释放的有限状态机（FSM），支持 Rubinstein 折现议价与电商担保交易。<br>参数: `max_rounds`, `discount_bp`, `escrow_account`, `cash_asset`；场景: 劳资薪资谈判 / 供应链合同议价 / 平台担保托管交易 |
| **K11** | `std.network.rewire@1` | v1.1 | **内生网络重连与取关演化核**<br>_Endogenous Dynamic Network Rewiring Kernel_ | `DYNAMIC_TIGHTEN` | 处理智能体主动关注、取关、拉黑、建群与同质性重连意图，以原子 GraphDelta 增量更新多层社交图谱。<br>参数: `layer_id`, `max_degree`, `rewire_cost`, `symmetric`；场景: 社交媒体极化取关 / 供应链伙伴重选 / 合作社成员吸纳 |
| **K12** | `std.match.posted_offer@1` | **v1.2** | **挂牌报价市场撮合核（v1.2）**<br>_Posted-Offer Market Matching Kernel (v1.2)_ | `STRICT_CONSISTENT_OR_QUOTA` | 面向零售消费品与挂牌工资市场：卖方/企业先发布挂牌价与库存（post_offer），买方/家庭按价格偏好或随机队列上门采购（take_offer），原子结算货款与实物库存。<br>参数: `cash_asset`, `good_asset`, `visit_order`, `allow_partial_fill`；场景: WonderEcon 消费品市场 / WonderEcon 劳动力挂牌招聘 / 零售价格战与通货膨胀 |
| **K13** | `std.finance.balance_sheet@1` | **v1.2** | **资产负债表与信贷准备金核（v1.2）**<br>_Balance Sheet, Credit & Reserve Ratio Kernel (v1.2)_ | `STRICT_CONSISTENT_OR_QUOTA` | 追踪银行/企业的存款、贷款、准备金与权益复式账户，执行利息计提、存款取现排队、央行再贷款注入及流动性覆盖率/资不抵债（solvency）实时判定。<br>参数: `cash_asset`, `deposit_asset`, `loan_asset`, `policy_rate_bp`；场景: WonderEcon 信贷与货币政策传导 / 商业银行流动性挤兑与央行托底 / 企业债务违约链式传染 |
| **K14** | `std.aggregate.cross_section@1` | **v1.2** | **横截面宏观统计与指数聚合核（v1.2）**<br>_Cross-Sectional Macro Statistics & Index Aggregator (v1.2)_ | `STRICT_LOGICAL_BATCH` | 在周期末或阶段屏障处无副作用地聚合全社会横截面数据（名义 GDP、CPI 价格指数、失业率、基尼系数、挤兑率），并以精确整数基点写回 public_state 驱动下一期宏观反馈。<br>参数: `aggregations`, `write_public_state`, `group_by_role`, `base_period_tick`；场景: WonderEcon 宏观指标闭环（GDP/CPI/失业率） / 央行泰勒规则内生加息 / 全社会不平等度基尼监控 |

## 4. 六大开箱即用世界模板 (6 Ready-to-Run World Presets)

| Preset ID | 标题 (Title) | 领域 | 核心制度核 | 简介 |
| :--- | :--- | :---: | :--- | :--- |
| `wonderecon_macro` | **WonderEcon 五市场宏观经济（央行加息 + 股市/商品/信贷/劳动力）**<br>_WonderEcon 5-Market Macroeconomics (Rate Hike + Equity/Goods/Credit/Labor)_ | `macro` | `std.match.posted_offer@1`, `std.auction.uniform_call@1`, `std.finance.balance_sheet@1`, `std.aggregate.cross_section@1` | 完整呈现 v1.2 五市场单周期多阶段宏观闭环：央行定息 → 劳动力挂牌招聘（K12）→ 消费品挂牌交易（K12）→ 股票集合竞价（K3）与银行信贷核算（K13）→ 横截面 GDP/CPI/失业率聚合（K14），第 6 期实施央行 +100bp 加息冲击。 |
| `medical_insurance` | **医保门诊改革与分级诊疗（AGIL-G）**<br>_Medical Insurance Reform & Tiered Care (AGIL-G)_ | `G` | `std.allocate.capacity@1`, `std.formula_budgeted@1` | 高/中/低收入分层居民在社区卫生院与三甲医院之间选择就医：串联 GroupBy(K2 医院分诊号源) → K1 医保基金池报销核算，第 5 天通过 Enact 政策将报销比例由 70% 提升至 80%。 |
| `xiaohongshu_feed` | **小红书爆款传播与算法推荐（AGIL-L）**<br>_Xiaohongshu Viral Feed & Algorithmic Recommendation (AGIL-L)_ | `L` | `std.rank.feed_exposure@1`, `std.flow.contagion@1` | 模拟小红书种草生态中的本地白领、KOL 博主、大学生与水军：通过 3 层关注/兴趣/算法多图网络、K6 阶梯流量池推荐排序与 K8 话题种草传染，测试地域标签加权算法 A/B 切换。 |
| `bank_run_panic` | **商业银行流动性挤兑与央行托底（AGIL-A）**<br>_Commercial Bank Liquidity Run & Central Bank Backstop (AGIL-A)_ | `A` | `std.flow.contagion@1`, `std.finance.balance_sheet@1`, `std.aggregate.cross_section@1` | 储户在社交社区与财经媒体枢纽间经历恐慌复杂传染（K8），触发集中取现队列并冲击商业银行资产负债表准备金（K13）；使用 Phase-3 clamp 限制取现不超余额，第 6 步央行注入再贷款托底并全网广播存款保障。 |
| `workplace_involution` | **职场排班内卷与协作规范（AGIL-I）**<br>_Workplace Involution & Collaboration Norms (AGIL-I)_ | `I` | `std.allocate.capacity@1`, `std.flow.contagion@1` | 大厂晋升锦标赛：少数卷王以 B10 Level-k 策略博弈主动拉高加班时长，经同事圈层引发 K8 焦虑复杂传染并迫使 B4 从众型普通员工陷入集体过劳；支持通过“反内卷工时上限”验证组织干预效果。 |
| `concert_scalpers` | **演唱会黄牛抢票 vs 实名抽签（AGIL-A）**<br>_Concert Scalpers vs Real-Name Fair Lottery (AGIL-A)_ | `A` | `std.allocate.capacity@1` | 最适合 5 分钟入门的教学实验：6 名外挂黄牛（B10 Level-k）与 14 名歌迷（B1 期望效用）争夺每轮 6 张门票；前 2 轮按手速排队（黄牛全包），第 2 轮 Enact 切换为实名加密公平抽签，一键观察垄断反转！ |

## 5. 五分钟填空快速上手 (5-Minute Fill-the-Blanks Quickstart)

社会科学研究者无需编写 500 行完整 JSON——只需填写以下 **12 个 `⚡Quick` 字段**（或任选 1 个 `preset_id` 覆写关键参数），调用 `materialize_world_from_form()` 即可自动补全其余 184 个缺省字段，生成可直接编译运行的严格守恒 `SocietyIR` 世界规范！

### 方式 A：基于 12 个 Quick 表单项零代码构建世界

```python
from societyir.schema.hierarchical_catalog import materialize_world_from_form
from societyir.compiler.validator import compile_world

# 仅填最核心的 Quick 表单项，其余选填字段自动使用目录缺省值
quick_form = {
    "metadata.world_id": "campus_canteen_rush",
    "metadata.title": "高校食堂高峰排号与分流补贴实验",
    "metadata.domain": "A",
    "metadata.root_seed": 20260501,
    "clock.unit": "round",
    "clock.total_ticks": 8,
    "population.total_agents": 100,
    # 也可直接覆写 population.roles / resources / communication.layers / institutions / events
}

world_spec = materialize_world_from_form(quick_form)
compiled = compile_world(world_spec)
print("Compiled OK:", compiled.world_id, compiled.ir_digest[:12])
```

### 方式 B：一键加载六大模板并微调政策冲击（如 WonderEcon 央行加息）

```python
from societyir.schema.hierarchical_catalog import materialize_world_from_form

# 加载 WonderEcon 五市场宏观模板，并将仿真期数延长至 24 个月、修改随机种子
macro_world = materialize_world_from_form({
    "preset_id": "wonderecon_macro",
    "clock.total_ticks": 24,
    "metadata.root_seed": 20269999,
    "public_state.policy_rate_bp": 250,
})
print("v1.2 stages:", [s["stage_id"] for s in macro_world["clock"]["stages"]])
```

### 命令行导出最新 Schema 目录 JSON

```bash
python -m societyir.schema.hierarchical_catalog
# 自动导出至:
#   1) societyir/schema/schema_catalog.json
#   2) ../ssinfra-ui/public/data/schema_catalog.json
```
