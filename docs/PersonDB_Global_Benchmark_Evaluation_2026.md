# ssinfra 2026 版人口基准库（`china_census_cfps_10000`）全球横向评估报告

> **评估对象**：`ssinfra` 自建中国全切面合成人口基准库 `china_census_cfps_10000`（`v4.1.0`, 2026 Ed., `N=10,000`, `seed=2026`）  
> **数据审计源**：[build_persona_pool.py](file:///e:/01_科研/ssinfra/scripts/build_persona_pool.py)、[persondb_protocol.py](file:///e:/01_科研/ssinfra/societyir/personas/persondb_protocol.py)、[persona_pool.json](file:///e:/01_科研/ssinfra/societyir/personas/persona_pool.json)（`36.25 MB`, `columnar_v4`）及 [persona_pool.csv](file:///e:/01_科研/ssinfra/societyir/personas/persona_pool.csv)（`34.64 MB`）  
> **评估方法**：逐字段代码/数据实测审计 + 全球 14 个代表性人口/画像数据集（10 个 AI 合成与社会模拟库 + 4 个权威实证社科微观调查库）及 1 个国际对齐评测基准（`SimBench`）的文献对标。  
> **评估日期**：2026 年 12 月

---

## 一、核心结论（不吹牛、实话实说）

**直接回答：“我们这个人口数据库是不是现在现有的人口数据集里面最全最好的？”**

**答案是：不是“全面第一”，但确实卡住了一个全球范围内罕见且高价值的细分生态位。**

在计算人口学与社会模拟的**「规模（Scale）× 个体访谈深度（Individual Fidelity）× 结构化多切面校准广度（Structured Multi-Facet Calibration）」**三维帕累托前沿（Pareto Frontier）上，**目前没有任何单一数据集能在三个维度同时做到第一**：

- **论绝对规模**：`HKU S²-MAS`（5 亿合成家庭）、`PersonaHub`（宣称 10 亿 / 公开 3.7 亿精英子集）、`FinePersonas`（2,107 万）、`SocioVerse`（1,000 万真实用户 ID）、`NVIDIA Nemotron-Personas`（单国多为 100 万，印度约 300 万）遥遥领先；
- **论个体心理与行为真实性（微观测度）**：`Stanford 1,000-People / GenAgents`（1,052 名真人 × 2 小时深度访谈，GSS 重测信度达真人的 **85%**）和 `Salesforce SCOPE-Persona`（124 名真人 × 141 题 2 小时社会心理协议）断层领先；
- **论真实微观误差与多波追踪历史**：`IPUMS / ACS PUMS`（1 年约 320–340 万行、5 年约 1,600 万行）、`CFPS`（2010 年起隔年追踪）、`CHFS`（2011 年起追踪，2025 波 23,277 户）、`CGSS`（2003 年起持续全国样本）不可替代。

**`ssinfra 2026 版` 真正所处的全球身位**：
1. 在 **“结构化生活切面丰富度 × 认知/行为经济学参数完备度 × 最新中国官方公报校准透明度 × 家庭关联 × 零 PII 开源可分发”** 这一交叉象限内，**它处于全球第一梯队、国内开源社区极罕见的位置**。
2. 尤其关键的是一个真实的**全球生态空位**：截至评估时，NVIDIA 官方 `Nemotron-Personas` 系列覆盖了 12 个国家/地区（美、印、日、巴、新、法、韩、萨、比、越、英、德），**唯独没有中国大陆版（无 `Nemotron-Personas-China`）**；而 `CFPS / CGSS / CHFS` 等中国权威微观调查又**严禁公开再分发**。`ssinfra 2026 版` 恰好填补了 **“开源、零 PII、对齐 2025–2026 中国官方公报、带家庭关系与认知经济参数、即插即用”** 的中型基准空白。
3. 但若拿它和顶刊基准硬碰硬，它在**个体长程访谈深度、百万/亿级体量、真实观测噪声与多波面板历史、GIS 细粒度空间坐标与外部人类对齐评测分**这 4 个维度上存在明确短板（详见第五节）。

```mermaid
flowchart LR
  subgraph Scale["维度 A：绝对规模 (10^6 - 10^9)"]
    PH["PersonaHub\n(1B 概念 / 370M 公开)"]
    FP["FinePersonas\n(21.1M)"]
    SM["HKU S²-MAS\n(500M 家庭)"]
    SV["SocioVerse\n(10M 用户 ID)"]
    NV["Nemotron-Personas\n(1M-3M/国, 无中国版)"]
    OA["OASIS\n(1M 社媒代理)"]
  end

  subgraph Depth["维度 B：个体访谈 / 真实微数据深度"]
    ST["Stanford 1,000-People\n(1,052 真人 × 2h 访谈)"]
    SC["SCOPE-Persona\n(124 真人 × 141 题扩展)"]
    EMP["CFPS / CGSS / CHFS / IPUMS\n(真实调查, 多波/大样本)"]
  end

  subgraph Struct["维度 C：结构化多切面 × 开源校准"]
    SS["ssinfra 2026 版\n(N=10,000 · 9 切面 · 109 字段\n33/33 公报校准 · 家庭+OCEAN+行为经济\n零 PII · 即插即用)"]
    AS["AgentSociety\n(10,000+ · CBG 空间锚点)"]
  end

  SS -. "v5.0 方向 1: Parquet 100K/1M" .-> Scale
  SS -. "v5.0 方向 2: Spotlight 访谈 + SimBench" .-> Depth
```

---

## 二、本地实测审计：ssinfra 2026 版到底有什么（挤干水分的硬数据）

对 [persona_pool.json](file:///e:/01_科研/ssinfra/societyir/personas/persona_pool.json) 和 [build_persona_pool.py](file:///e:/01_科研/ssinfra/scripts/build_persona_pool.py) 做直接程序化审计后，关键指标如下：

| 审计项 | 实测值 | 学术诚实备注 |
| :--- | :--- | :--- |
| 数据集标识 / 版本 / 种子 | `china_census_cfps_10000` / `v4.1.0` / `seed=2026` | 确定性可复现合成，非下载第三方现成数据，无爬取 |
| 样本规模 / 年龄范围 | `N=10,000`（`pid` 与 `name_zh` 均 100% 唯一）；`18–79` 岁（均值 `46.47`） | **不含 `<18` 岁未成年人独立行**，仅在家庭抚养关系与家庭规模中间接体现 |
| 家庭关联拓扑 | `6,104` 户；`household_size` 分布 1–5 人（户均 `2.620`，人加权 `3.000`）；声明多人口户 `4,249` 户；**库内 ≥2 名同户成年成员的多成员家庭 `3,624` 户**（单成员 2,480 / 双成员 3,352 / 三成员 272） | 同户跨成员的 `city_zh`、`province_region_zh`、`household_size`、`housing_status_zh` 冲突数为 **0** |
| 物理字段 vs 独立语义维度 | **9 大切面 · 109 个物理列**（35 个 `_zh` + 33 个 `_en` + 41 个共享/数值/编码列） | **审稿人必问细节**：折叠中英双语镜像列及 `pid`/`persona_id`、`context` 别名列后，**独立语义维度约 72 个**（论文中应同时诚实汇报 `109 columns / ~72 unique semantic attributes`） |
| 官方边际校准 | **33 / 33 项 `[OK]`**（七普 2020 + NBS 2025 公报[2026.02 发布] + NHSA 2025 公报[2026 发布]） | 性别、城乡（67.89%/32.11%）、城市层级、四大区域、户籍、成人年龄、学历、医保参保率（95.00%：职工/机关 27.70%、居民 67.30%、未参保 5.00%）均精确 Δ=0.0pp；户均 `2.620`；收入均值 `¥45,556/yr`（比 NBS `¥43,377/yr` 高 `+5.02%`，处于 `±6%` 容差内），五等份均值偏差仅 `-0.01%` ~ `+0.03%`，中位数 `¥35,400/yr`（vs NBS `¥36,231/yr`，偏差 `-2.3%`） |
| 一致性审计 | `coherence_violations = 0` | 覆盖学生、退休、住房-负债-城市层级、性别-家庭角色、职业-学历、农民-户籍、参保资格、通勤-城市层级（如县镇农村无地铁）、ATUS 四段式时间线等数十条硬规则 |
| 地理与分类粒度 | 12 个四大区域下属城市群标签、68 个城市/县乡名、248 个职业、37 个角色原型、12 个 ISCO 组、10 个 Schwartz 价值观、4 档公共价值立场 | **无经纬度 / 无 GB/T 2260 行政区划码 / 未铺满 31 省与 333 地级市**；`civic_value_stance_zh` 仅 4 类离散值 |
| 文本画像长度与生成方式 | `context_zh` 均值 `116.4` 字（107–130）；`bio_zh` 均值 `122.8` 字（110–139）；10,000 条均唯一 | 属**确定性模板拼装摘要**，非真人访谈逐字稿，也非 LLM 开放生成长程自传 |
| 存储与分发 | `columnar_v4` JSON `36.25 MB`（CSV `34.64 MB`）；前端预览切片 `2,000` 行 `7.29 MB` | 代码仓库遵循 `Apache-2.0`；合成库零 PII，**可自由开源分发**（建议后续补独立 Data Card / `CC-BY-4.0`） |
| 15 项经验相关与分层对照 | 例如：教育×文化资本 `r=+0.905`、技能×对数收入 `r=+0.840`、文化资本×S2 深思 `r=+0.828`、开放性×风险厌恶 `r=-0.812`、外向性×社会资本 `r=+0.769`、年龄×风险厌恶 `r=+0.759`、生活满意度×CES-D `r=-0.728`、对数收入×主观阶层 `r=+0.720`；60+ 老人 vs 25 岁以下储蓄 `¥210,647` vs `¥29,779`、一线 vs 县镇农村月入 `¥6,135` vs `¥2,320` | **诚实提醒**：相关系数绝对值普遍偏高（`0.42–0.91`），属于**先验参数化结构生成**的结果；真实微观调查因测量误差和未观测异质性，相关系数通常更温和（常见 `|r|≈0.15–0.45`） |

---

## 三、全球 14 大对标人口/画像数据集全景横向对比矩阵（+ ssinfra 共 15 行）

> 说明：为避免遗漏，矩阵完整收录了**全球 10 个代表性 AI 合成/社会模拟画像库**与 **4 个权威实证社科微观调查库**（共计 14 个外部基准 + `ssinfra 2026` = 15 行）。**`SimBench`** 本质是跨 20 套公开数据集的统一评测基准而非独立人口库，因此单列于第三节末尾的伴生基准对比中，避免类别混杂。

### 3.1 AI 合成与社会模拟人口/画像库（10 个对标 + ssinfra）

| 数据集 / 机构（年份 / 出处） | 规模 `N` | 来源与构建方式 | 结构化字段数 | 生活切面覆盖 | 官方普查/公报边际校准 | 多成员家庭关联 | 行为经济学与认知参数 | 隐私与开源可分发性 | 外部自有数据即插即用 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`ssinfra 2026` (`china_census_cfps_10000`, v4.1.0)** | **10,000**（+外部无限扩展） | 自建确定性迭代分层边际校准（seed=2026），融合 5 大调查框架 | **109 物理列**（去重双语与别名后 **~72 独立语义维**） | **9 切面**：基础人口、家庭、学校、职场、财务、社交媒介、健康作息、社保观念、心理行为 | **是（33/33 `[OK]`）**：七普 2020 + NBS 2025 + NHSA 2025（含五等份收入与 95% 医保） | **是**（6,104 户；3,624 户库内含 ≥2 成人，零属性冲突） | **强**：OCEAN + 风险/损失厌恶 `λ` + 贴现 `β` + 价格/公平/从众/信任 + `S2` 深思率 + CES-D-8 + Bourdieu 三资本 | **极佳**：100% 合成、零 PII、仓库 Apache-2.0（可自由再分发） | **是**：原生 `pid + context` CSV/JSON 一键接入协议 |
| **PersonaHub** (Tencent AI Lab, 2024, `arXiv:2406.20094`) | 宣称 **1B**（HF 公开 **200K 预览 + 370M 精英子集**） | 网页语料自动蒸馏与 Persona-driven 扩展 | **极少**（核心为短文本 persona 描述） | 职业/兴趣/领域视角极广，但非标准化生活切面 | **否** | **否** | **否** | HF 公开免审，但为 **`CC-BY-NC-SA-4.0`（限非商用）** | 否（纯语料库） |
| **FinePersonas** (Argilla / HF, 2024, `FinePersonas-v0.1`) | **~21.07M** | 从 `fineweb-edu`（score≥4）经 `Llama-3.1-70B` 提取 | **3 列**（`id`, `persona`, `labels`） | 偏向教育/专业/知识视角，生活财务/家庭极弱 | **否** | **否** | **否** | 继承 **Llama 3 Community License**（受模型许可约束） | 否 |
| **NVIDIA Nemotron-Personas** (2025–2026, NeMo Data Designer) | 单国多为 **1M**；新加坡 `148K×6≈888K`；印度 **~3M**（12 国，**无中国版**） | 国家普查/劳工统计分布锚定 + 开放权重 LLM 生成叙事 | USA **22 字段**（6 叙事+16 上下文）；新加坡 **38 字段** | 职业、金融/医疗叙事、文化背景、兴趣与人口统计 | **是**（按国对接 US Census/BLS、ONS、SingStat 等） | **弱**（主要为个体记录；含婚姻/家庭类型标签但无跨行家庭 ID 拓扑） | **弱**（含定性性格描述，无定量 `λ/β/S2` 参数） | HF 公开版 **`CC BY 4.0`**（可商用；NGC 扩展版另有协议） | 否（NeMo 流水线需另建） |
| **Salesforce SCOPE-Persona** (Venkit et al., 2025/2026, `arXiv:2601.07110`) | 扩展库 **~650K+/668K+ 行**（种子为 **124** 名美国真人） | 124 人 × **141 题 2h 社会心理协议** → 经 `uuid` 挂接 Nemotron 扩展 | 多维构面 + **141 项 Q&A**（`persona_summaries` / `scope_qa`） | 人口学、社会人口行为、价值观动机、Big Five、行为偏好、身份叙事、职业身份 | 间接继承自所挂接的 Nemotron-USA | **否** | **中-强**（Big Five + 社会心理问卷细粒度极强，但无定量前景理论/贴现参数） | **`CC-BY-NC-4.0`（限非商用研究）** | 否（绑定 Nemotron uuid） |
| **Fudan SocioVerse** (Zhang et al., 2025, `arXiv:2504.10157`) | **10M**（1,000 万真实社媒用户池） | 真实社交平台用户 + LLM 标注 + 人工评估 + 分类器放大 | **15 维**核心标签 | 年龄、性别、职业、种族、收入、教育、城乡、地区、就业、婚姻、宗教、党派、意识形态、Big Five、兴趣 | 部分任务可做分布匹配与对齐，非严格全库公报边际表 | **否** | **中**（含 Big Five 与意识形态，无 `λ/β/S2` 经济参数） | **受限**：HF 仅公开**匿名 ID + 标签**（须遵守研究协议，原帖需调 X API 另取） | 弱（平台内部 User Engine） |
| **Tsinghua AgentSociety** (Piao et al., 2025, `arXiv:2502.08691`) | **10,000+**（城市级仿真） | SafeGraph 普查区（CBG）抽样 + 运行时动态状态（心理/经济/社交） | 轻量静态画像 + 动态状态字段（随场景变） | 人口统计、家庭/工作地 CBG 空间锚点、移动轨迹、情绪/CES-D、社交网络 | **是**（基于美/中等城市 CBG 空间分布抽样） | **弱**（聚焦城市个体移动与交互） | **中**（运行时含需求/情绪/CES-D，静态无全套行为经济参数） | 框架开源（GitHub），依赖第三方 SafeGraph/外部数据构建 | 否（耦合其城市仿真器） |
| **Stanford 1,000-People / GenAgents** (Park et al., 2024, `arXiv:2411.10109`) | **1,052** 真人 | 美国 GSS 分层抽样 + **2 小时语音深度访谈**（American Voices Project） | 访谈逐字稿 + 记忆/自述结构（非固定宽表） | 极深：个人史、价值观、政治经济态度、习惯与真实自述细节 | **是**（分层匹配美国 GSS 总体分布） | **否**（个体访谈单元） | **极强（隐式行为还原）**：GSS 重测基线 **85%**，但无显式定量参数列 | **双轨受限**：固定任务聚合公开；**个体画像与逐字稿受 IRB 审查限制** | 否 |
| **HKU S²-MAS** (Li et al., Oct 2026, `arXiv:2610.27746`) | **500M**（5 亿合成家庭） | 基于真实大规模社会经济微观调查校准与 PCA 结构约束 | **36 个统一字段** | 人口学、收入、资产、负债、消费与行为态度（聚焦经济金融） | **是**（基于多源权威微观调查分布校准） | **家庭为建模单元**（偏单户账本，非跨成员多代成年人关系图） | **中-强**（经济态度 + SFT/RLCD 轻量决策模型 `YN/FinL-mlx`，少心理/社交/健康切面） | 代码/模型/合成资源开源导向（须核对具体子集许可） | 否（耦合 `Genese` ECS 引擎） |
| **RUC YuLan-OneSim** (Wang et al., 2025, `arXiv:2505.07581`) | **支持 100,000 并发代理**（无固定单一静态人口库） | LLM 根据自然语言需求动态生成 ODD 协议与代理 Schema | **动态可变**（按 50 个内置场景自动生成） | 覆盖经济、社会、政治、心理、组织、人口、法律、传播 8 学科场景 | 依具体场景临时配置，无统一内置国标公报库 | 视场景而定 | 视场景而定（偏通用仿真平台而非基准数据集） | **Apache-2.0** 开源框架 | 弱（平台内场景配置） |
| **OASIS** (CAMEL-AI, 2024, `arXiv:2411.11581`) | **支持 1,000,000 代理** | 合成/配置社交媒体账号画像（面向 X/Reddit 模拟） | **~10 字段**（`realname`, `username`, `bio`, `persona`, `age`, `gender`, `mbti`, `country`, `profession`, `interested_topics`） | 强社交平台人设与兴趣标签；弱家庭、财务、健康、社保 | **否** | **否** | **弱**（使用信效度较低的 MBTI，无 OCEAN 与经济学参数） | 框架开源（GitHub） | 否 |

### 3.2 权威实证社科微观调查库（4 个对标）

| 数据集 / 机构 | 规模 `N` | 来源与性质 | 变量/字段规模 | 生活切面覆盖 | 官方代表性 | 多成员家庭关联 | 行为/认知参数 | 隐私与再分发限制 | 即插即用适配度 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CFPS**（北京大学 ISSS，2010 起隔年） | 基线 **14,960 户 / ~42,590 人**（25 省） | **真实多波纵向追踪调查** | **数千变量**（社区/家庭/成人/少儿多级问卷） | 极全：经济、教育、迁徙、家庭代际、健康、CES-D 等 | 国家概率抽样（黄金标准） | **极强**（真实全家庭跨波追踪 `pid`/`fid`） | 含部分风险/心理量表，但无统一 LLM `λ/β/S2` 注入字段 | **严格**：需实名认证+协议；敏感地理需北大 **Data Enclave**；**严禁再分发** | 需清洗转码（但可通过 `ssinfra` `pid + context` 合法本地导入） |
| **CGSS**（人民大学 NSRC，2003 起） | 单波约 **~10,000**（2023 波：面访 ~5,583 + 电话 ~5,743） | **真实全国连续横截面调查** | **数百至上千题**（核心模块+轮换专题） | 社会分层、工作、价值观、态度、健康、幸福感 | 国家概率抽样（黄金标准） | 弱（以个体受访为主） | 态度观念丰富，缺资产负债与定量行为经济参数 | **严格**：实名注册 + 数据协议；**严禁再分发** | 同上（适合本地合规接入） |
| **CHFS**（西南财大，2011 起） | 2025 波 **23,277 户**（29 省 / 243+ 区县） | **真实多波家庭金融追踪调查** | **数千变量**（家庭+成员财务模块） | 资产、负债、房贷、金融产品、收入、消费、社保极细 | 国家/省级代表性抽样 | **极强**（真实户级资产负债表） | 含风险偏好问卷，弱心理/社交/日常作息 | **严格**：实名注册 + NDA；**严禁再分发** | 同上（适合本地合规接入） |
| **IPUMS USA / ACS PUMS**（美人口普查局 / 明尼苏达大学） | 1 年约 **3.2–3.4M 行**（1%）；5 年约 **~16M 行**（5%） | **真实美国官方普查微数据** | **数百个标准化协调变量**（及上千原表变量） | 人口、住房、就业、收入、教育、通勤、残障、PUMA 地理 | 美国官方普查级（黄金标准） | **极强**（完整户内关联） | **无**（缺心理人格、社会观念、行为经济学参数） | 原始普查 PUMS 属公有领域；**IPUMS 整合版协议禁止未经许可再分发** | 需自行构建抽取与 LLM Prompt 适配层 |

### 3.3 伴生评估基准（非人口库，但决定“准不准”的裁判）

- **`SimBench`**（Hu et al., 2025, `arXiv:2510.17516`, **ICLR 2026**）：将 **20 套公开社会与行为科学数据集**（覆盖 `MoralMachine`、`Choices13k`、`OpinionQA`、`WisdomOfCrowds`、Big Five 等，横跨 130+ 国家）统一为 `SimBenchPop`（总体模拟）与 `SimBenchGrouped`（细分人群模拟）。其揭示的核心规律对我们极具警示意义：
  1. 当下最强 LLM 在人类行为分布模拟上的得分仍仅 **~40.80 / 100**；
  2. 推理时算力增加（CoT）**并不自动提升**社会行为模拟保真度；
  3. 存在显著的**对齐-模拟权衡（Alignment–Simulation Trade-off）**：指令微调帮助模型在低熵共识题上更准，但在高熵极化议题上反而变差；
  4. 模拟能力与知识密集型推理基准 **`MMLU-Pro` 高度相关（`r=0.939`）**。

---

## 四、拆解全局：别人到底是怎么做的？（4 大主流技术路线）

1. **路线一：网页语料蒸馏扩展（`PersonaHub` / `FinePersonas`）**  
   - **做法**：用强 LLM 从海量网页（如 `fineweb-edu`）中抽提一句话或一段人设，追求亿级多样性。  
   - **启示**：适合做**合成数据多样性提示词池**，几乎**不能直接用于严肃人口统计与政策仿真**——因为缺少边际分布校准，也严重偏向英语/网络活跃/受教育人群。
2. **路线二：官方统计分布锚定 + 开放 LLM 叙事补全（`NVIDIA Nemotron-Personas` / `SCOPE-Persona`）**  
   - **做法**：先按国家统计局边际/联合分布采样结构化骨架，再用开源模型（NeMo Data Designer）或**真实长问卷协议（SCOPE 141 题）**挂接丰富叙事。`SCOPE-Persona` 最锋利的实证发现是：**仅靠粗粒度人口统计学字段，只能解释人类回答相似度方差的 ~1.5%**。  
   - **启示**：**“校准骨架”只是地板，不是天花板**；要把人口库做成“真能预测人类回答”的工具，必须叠加社会心理构面与定性叙事。
3. **路线三：真实微观调查/深度访谈驱动（`Stanford 1,000-People` / `S²-MAS` / `CFPS` / `CHFS`）**  
   - **做法**：一条路是**极深少样本**（Stanford 2 小时真人访谈逐字稿 → 85% 重测对齐）；另一条路是**真实微观调查校准 + 专用轻决策模型**（`S²-MAS` 用 36 字段把宏观家庭金融做到 5 亿级，并将“大脑决策”与“账本状态转移”在 ECS 引擎中彻底解耦）。  
   - **启示**：`S²-MAS` 的**统计结构校准 + 账本解耦**与 `Stanford` 的**深度自述**代表了未来最值得借鉴的两端。
4. **路线四：平台级动态代理与真实社媒映射（`SocioVerse` / `AgentSociety` / `YuLan-OneSim` / `OASIS`）**  
   - **做法**：要么挂载千万级真实社媒 ID（`SocioVerse`），要么绑定真实城市空间 CBG 锚点（`AgentSociety`），要么在模拟器内部动态生成 Schema（`YuLan-OneSim`）。  
   - **启示**：它们把“人”与**空间/社交网络/平台交互**紧密耦合，强在系统动力学与场景即开即用，弱在人口画像本身通常较薄（10–15 维）或受限于第三方平台 ToS。

---

## 五、ssinfra 2026 版真正领先的 5 大核心优势（实测支撑）

1. **最新的中国官方公报 33/33 联合校准 + 零硬矛盾**  
   同时锚定 **《七普 2020》**、**2026 年 2 月发布的《NBS 2025 统计公报》**（城镇化率 `67.89%`、人均可支配收入五等份 `¥10,150–¥103,778`）及 **2026 年发布的《NHSA 2025 医保统计公报》**（参保 13.31 亿人 / 95.0% 覆盖率，职工/机关 27.7%、居民 67.3%、未参保 5.0%）。实测 **33/33 项全部 `[OK]`**，`coherence_violations = 0`（学生/退休/住房-按揭/职业-学历/户籍-医保/无地铁通勤/ATUS 四段式作息全部自洽）。
2. **结构化信息密度显著领先主流社会模拟库**  
   - 物理列 `109` 个：**是 `S²-MAS`（36 字段）的 ~3.0×**、**`SocioVerse`（15 维）的 ~7.3×**、**`Nemotron-Personas-USA`（22 字段）的 ~5.0×**、**`Nemotron-Personas-Singapore`（38 字段）的 ~2.9×**、**`OASIS`（~10 字段）的 ~10.9×**。  
   - 即便严格剔除中英双语镜像列与别名列，独立语义维度仍有 **~72 个**，依然达到 `S²-MAS` 的 **~2.0×**、`SocioVerse` 的 **~4.8×**、`Nemotron-USA` 的 **~3.3×**。
3. **全球罕见的「多成员家庭拓扑 + 社会学资本 + 心理大五 + 行为经济学 + 双过程认知参数」四位一体**  
   库内 `6,104` 户中 `3,624` 户包含 ≥2 名同户成年成员（同户城市、区域、住房、家庭规模 `0` 冲突），**原生支持家庭内部传染、代际照护与联合决策**；同时显式量化了 Bourdieu 三资本、Big Five（OCEAN）、前景理论损失厌恶 `λ`（均值 `2.173`）、准双曲贴现 `β`（均值 `0.887`）、价格敏感度（`0.626`）、公平敏感度（`0.704`）、从众指数（`0.631`）、制度信任（`0.634`）、双过程深思率 `s2_deliberation_rate`（`0.544`）与 CFPS `CES-D-8`（`6.173`）——这些在 `PersonaHub`、`FinePersonas`、`Nemotron`、`IPUMS` 中几乎全部缺失。
4. **100% 合成、零 PII、精准填补“开源中国人口基准”空白**  
   相比 `CFPS/CGSS/CHFS` 严禁再分发、`IPUMS` 整合版禁止再分发、`Stanford 1,000-People` 个体受限、`PersonaHub` 和 `SCOPE-Persona` 仅限非商用（NC），以及 **`NVIDIA Nemotron-Personas` 至今缺乏中国大陆版**，ssinfra 具备**无隐私合规障碍、随仓库直接复现、中英双语、轻量 36 MB 可即下即用**的显著工程优势。
5. **零耦合 `pid + context` 外部数据即插即用协议**  
   在 [persondb_protocol.py](file:///e:/01_科研/ssinfra/societyir/personas/persondb_protocol.py) 中原生提供 ID 自动别名映射、缺失 `context` 自动合成、空值/重复 ID 拦截、任意自定义列透传与分层抽样能力。研究者**无需改动引擎代码**，即可把内置合成库一键替换为本地已获授权的 `CFPS / CHFS / CGSS` 清洗微数据或企业私域调研样本。

---

## 六、实话实说：别人做得比我们更好的 4 个真实短板

以下是从顶会 Datasets & Benchmarks 审稿视角挑出的硬伤，**写论文 Related Work 与 Limitations 时必须主动坦诚**：

1. **个体定性深度远不及 `Stanford 1,000-People` 与 `SCOPE-Persona`**  
   - 对手是 **2 小时真人深度访谈逐字稿**（GSS 重测对齐 **85%**）和 **141 题社会心理实测协议**；  
   - 我们目前 `bio_zh` 平均仅 `122.8` 字、`context_zh` 平均仅 `116.4` 字，且为**确定性模板拼装**（虽 `10,000` 条互不重复，但缺少个人独特经历、口吻风格、矛盾心理与细粒度议题态度）。考虑到 `SCOPE-Persona` 已证实纯人口统计变量仅解释人类回答相似度方差的 **~1.5%**，仅靠结构化模板字段在开放式问卷/舆论模拟上存在天花板。
2. **绝对体量与跨国覆盖不及亿级/百万级对手**  
   - `N=10,000` 对齐的是 `CGSS` 单波与 `AgentSociety` 基础规模，但在国家级宏观异质性尾部、小众亚组交叉切片（如“东北地区 60+ 硕士独居高收入老人”）时仍偏稀疏；明显小于 `S²-MAS`（5 亿户）、`PersonaHub`（3.7 亿公开）、`FinePersonas`（2,107 万）、`SocioVerse`（1,000 万）、`Nemotron-Personas`（单国 100–300 万、12 国覆盖）及 `OASIS`（100 万）。
3. **缺乏真实多波纵向追踪与微观真实误差分布（及 3 个具体方法学瑕疵）**  
   - 不像 `CFPS / CHFS` 拥有十余年真实追踪波形、`IPUMS` 拥有真实普查原样本。  
   - **自查发现的 3 个审稿人一定会抓住的细节**：  
     - *(a) 相关性“过于干净”*：如教育×文化资本 `r=+0.905`、技能×对数收入 `r=+0.840`、开放性×风险厌恶 `r=-0.812`，系参数化生成公式所致，缺乏真实调查的测量噪声与非线性残差（真实微数据中此类相关通常为 `0.15–0.45`）；  
     - *(b) 统计口径错位*：`NBS 2025` 人均可支配收入（¥43,377/年）是包含未成年人和无收入者的**全人口人均口径**，当前库将其直接映射为 **18+ 成年个体收入**（会导致家庭总收入与个人可支配收入的严格经济学定义存在偏差）；  
     - *(c) 缺少未成年人独立实体*：库内最小年龄 `18` 岁，导致 `household_size=5` 的家庭在库内最多只能抽到 3 名成年成员，无法直接开展 K–12 教育、青少年媒介或儿童医疗专项仿真。
4. **尚无 `SimBench` 式外部人类对齐评测打分，且缺少精细 GIS 空间坐标**  
   - **评测缺位**：目前 `33/33 [OK]` 证明的是**“生成出来的表格分布对齐了公报边际”**（Intrinsic Statistical Fit），尚未证明**“把这些画像喂给 LLM 后，其答卷/行为分布更接近真实人类”**（Extrinsic Behavioral Alignment，如 `SimBench` 分数、高熵议题保真度、方差保持度）。  
   - **空间与政治/观念粒度偏粗**：当前仅 12 个宏区城市群、68 个城市/代表性县乡名，**无经纬度/行政区划码（GB/T 2260）/区县与街道（类 CBG / PUMA）坐标**，远不如 `AgentSociety`（CBG 级）与 `Nemotron-Personas-USA`（50 州 + ZCTA 邮编）；且 `civic_value_stance_zh` 仅 4 个离散类别，缺乏连续多维公共态度量表。

---

## 七、ssinfra PersonDB v5.0 演进路线图（吸收各家所长的高性价比迭代）

与其盲目和 `S²-MAS` 拼算力或自采真人访谈，最务实、性价比最高的路线是发挥 `ssinfra` 工程与结构化优势，分 4 步补齐短板、冲进绝对第一梯队：

| 迭代阶段 | 目标措施（借鉴对象） | 具体技术落地 | 预期收益 | 优先级 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 规模化与全龄化** | **Parquet 100K → 1M 引擎 + 全年龄拓扑**（借鉴 `Nemotron` + `IPUMS`） | 保留 `N=10,000` JSON 作为轻量默认基准；将生成器重构为向量化 IPF + NumPy/PyArrow，支持按需输出 `100K` / `1M` 分片 Parquet（体积压缩 5–10×，支持谓词下推抽样），补全 `<18` 岁未成年人行与 31 省 × 333 地级市覆盖。 | 尾部交叉切片稀疏问题消失，量级追平 `Nemotron` 单国标准，且维持极低内存占用。 | **P0** |
| **2. 叙事深度双轨化** | **Spotlight 访谈增强市民层**（借鉴 `Stanford 1,000-People` + `SCOPE-Persona`） | 保持全量人口轻量结构化不变（Fast-Structured）；分层抽取 `N=200–1,000` 名代表性 **Spotlight 市民**，为其离线生成类 SCOPE 的 **141 题社会心理 Q&A、第一人称长程自传、关键人生事件与口语风格卡**（标注为 synthetic narrative，严防混充真人）。 | 兼容 `ssinfra` 的 System 1.5 快慢双过程架构：日常群体用轻量结构化，重点访谈/定性实验用深度画像，突破 `1.5%` 人口学方差瓶颈。 | **P0** |
| **3. 外部对齐裁判** | **`SimBench` + 中文留出波次评测套件（`PersonDB-Eval`）**（借鉴 `SimBench` ICLR 2026） | 接入 `SimBench`（20 套公开社科数据集）标准化评分框架；同时在合规本地环境中以 `CFPS / CGSS / CHFS` 留出波次为目标，输出 **JS 散度 / Wasserstein 距离 / 高低熵议题保真度 / 亚组偏差 / 群体方差比**。 | 把证明标准从“表格对齐公报”升级为“**LLM 仿真行为真实逼近人类**”，直击顶会审稿痛点。 | **P1** |
| **4. 空间与统计严谨化** | **省市级 GIS 锚点 + 实证噪声 Copula + 口径修正 + 独立 Data Card**（借鉴 `AgentSociety` + `S²-MAS`） | 绑定 `GB/T 2260` 省市县代码、近似经纬度与通勤圈层；严格区分**个人劳动收入 vs 户级人均可支配收入**（对齐 NBS 定义）；用实证公开协方差矩阵 + Gaussian/t-Copula 残差替代过硬线性公式，将相关强度拉回真实观测区间；扩展 `civic_value_stance` 为连续多维量表，并发布独立 **`CC-BY-4.0` Data Card**。 | 消除方法学质疑，可直接支撑城市灾害、消费财政政策、医保改革与空间传播实验。 | **P1** |

---

## 八、论文 Related Work / 导师汇报可直接引用的客观表述

> *“Unlike web-scale persona text banks (e.g., PersonaHub, FinePersonas) that lack demographic calibration, or single-country sovereign releases (e.g., NVIDIA Nemotron-Personas) that currently omit Mainland China, ssinfra’s 2026 synthetic panel (`china_census_cfps_10000`, v4.1.0, `N=10,000`) occupies a complementary middle-scale niche: it is fully open, zero-PII, and redistributable, passing 33/33 official marginal checks against China’s 7th Census (2020), NBS 2025 Communiqué, and NHSA 2025 Bulletin with zero coherence violations, while unifying multi-member household linkages (6,104 households; 3,624 with ≥2 sampled adults), Bourdieu capitals, Big Five traits, and quantitative behavioral-economic/dual-process parameters across 9 facets (109 physical columns / ~72 unique semantic dimensions). We explicitly acknowledge that it does not yet match the individual qualitative fidelity of interview-grounded panels (Park et al., 2024; Venkit et al., 2026), the raw scale of 1M–500M resources (S²-MAS, SocioVerse, Nemotron), the empirical noise and longitudinal depth of restricted microdata (CFPS, CHFS, CGSS, IPUMS), or standardized SimBench behavioral scoring; our `pid + context` protocol instead enables seamless plug-in replacement with licensed empirical microdata.”*

---

## 九、主要参考文献与权威出处

1. **Ge, T., et al. (2024).** *Scaling Synthetic Data Creation with 1,000,000,000 Personas (Persona Hub).* Tencent AI Lab. `arXiv:2406.20094`. (HF: `proj-persona/PersonaHub`, `CC-BY-NC-SA-4.0`)
2. **Argilla (2024).** *FinePersonas-v0.1.* Hugging Face (`argilla/FinePersonas-v0.1`, ~21.07M rows, Llama 3 Community License).
3. **NVIDIA (2025–2026).** *Nemotron-Personas Collection (USA / Singapore / India / Japan / UK / Germany / France / Korea / Brazil / Vietnam / Belgium / El Salvador).* Hugging Face (`CC BY 4.0`).
4. **Venkit, P. N., Li, Y., Pruksachatkun, Y., & Wu, C.-S. (2025/2026).** *The Need for a Socially-Grounded Persona Framework for User Simulation (SCOPE-Persona).* Salesforce AI Research. `arXiv:2601.07110`. (HF: `Salesforce/SCOPE-Persona`, `CC-BY-NC-4.0`)
5. **Zhang, X., et al. (2025).** *SocioVerse: A World Model for Social Simulation Powered by LLM Agents and A Pool of 10 Million Real-World Users.* Fudan University et al. `arXiv:2504.10157`. (HF: `Lishi0905/SocioVerse`)
6. **Piao, J., et al. (2025).** *AgentSociety: Large-Scale Simulation of LLM-Driven Generative Agents Advances Understanding of Human Behaviors and Society.* Tsinghua University. `arXiv:2502.08691`.
7. **Park, J. S., et al. (2024).** *Generative Agent Simulations of 1,000 People* (updated as *AI Simulations Grounded in Rich Self-Reports Increase Accuracy and Reduce Distortion*). Stanford University. `arXiv:2411.10109`.
8. **Li, Y., et al., & Luo, Y. (corr.) (2026).** *S²-MAS: A Society-Scale Multi-Agent Simulation Framework with a 500-Million-Persona Resource.* The University of Hong Kong et al. `arXiv:2610.27746`.
9. **Wang, L., Gao, H., Bo, X., Chen, X., & Wen, J.-R. (2025).** *YuLan-OneSim: Towards the Next Generation of Social Simulator with Large Language Models.* Renmin University of China. `arXiv:2505.07581`. (`Apache-2.0`)
10. **Yang, Z., et al. (2024).** *OASIS: Open Agent Social Interaction Simulations with One Million Agents.* CAMEL-AI / Shanghai AI Lab et al. `arXiv:2411.11581`.
11. **Hu, T., Baumann, J., Lupo, L., Collier, N., Hovy, D., & Röttger, P. (2025/2026).** *SimBench: Benchmarking the Ability of Large Language Models to Simulate Human Behaviors.* `arXiv:2510.17516` (ICLR 2026).
12. **PKU ISSS.** *China Family Panel Studies (CFPS).* 北京大学中国社会科学调查中心（2010 起隔年追踪）.
13. **RUC NSRC.** *Chinese General Social Survey (CGSS).* 中国人民大学中国调查与数据中心（2003 起）.
14. **SWUFE CHFS.** *China Household Finance Survey (CHFS).* 西南财经大学中国家庭金融调查与研究中心（2011 起，2025 波 23,277 户）.
15. **IPUMS USA / U.S. Census Bureau.** *American Community Survey (ACS) Public Use Microdata Sample (PUMS).* University of Minnesota.
16. **国家统计局（2021 / 2026.02）与国家医疗保障局（2026）。** 《第七次全国人口普查公报（2020）》、《中华人民共和国 2025 年国民经济和社会发展统计公报》、《2025 年全国医疗保障事业发展统计公报》。

---

## 七、v5.0.0 升级日志（对标 NVIDIA Nemotron-Personas 架构完成中国权威化升级）

> **升级版本**：`china_census_cfps_10000` **`v4.1.0` → `v5.0.0`（`SSInfra-CN-Personas-2026`）**  
> **升级日期**：2026 年 12 月  
> **核心定位**：保持 `v4.1.0` 全部 `109` 列与 `BUILTIN_DATASET_ID` **100% 向后兼容**，吸收全球权威开源标准 **NVIDIA `Nemotron-Personas`** 的多视角叙事与结构化能力目标架构，叠加中国国家标准 **`GB/T 2260`**（全国 31 省全覆盖）与 **`GB/T 4754-2017`**（国民经济行业分类），补齐 `Nemotron-Personas` 长期缺失的中国大陆版本空白。

### 7.1 四大核心升级内容

1. **国家标准地理与行业体系落地（+8 列）**：
   - 接入 **`GB/T 2260`**（`province_zh`, `province_en`, `province_code_gb2260`），将覆盖面从 v4.1.0 的 26 省/68 城扩展至**全国 31 个省级行政区全覆盖（100%）**，按《七普 2020》分省人口份额加权分配，并在家庭聚类阶段执行跨成员省码强对齐（**同户省域冲突 = `0`**）。
   - 接入 **`GB/T 4754-2017`**（`gb4754_industry_code`, `gb4754_industry_zh`, `gb4754_industry_en`），对全库职业与就业状态完成国标行业门类精准映射（覆盖 **`17`** 个在业活跃门类 `A, C, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S` + `NONE` 在校/退休/待业人员，校验通过率 `100%`）。
   - 新增地域文化与代际 heritage 字段（`cultural_background_zh`, `cultural_background_en`），锚定 31 省地域文化圈、户籍/城乡迁徙背景与年龄代际。
2. **Nemotron-Personas 结构化能力、兴趣与人生目标（+6 列）**：
   - 新增 `skills_and_expertise_zh/en`、`hobbies_and_interests_zh/en`、`career_goals_and_ambitions_zh/en`，全部按职业、行业、学历、城市层级、Big Five OCEAN 与人生阶段生成并经强一致性审计（例如退休人员绝不出现“晋升/跳槽/校招”，在校生绝不出现“退休/带孙辈”，县镇农村与一线都市兴趣分池）。
3. **Nemotron-Personas 6 视角双语生活叙事切片（+12 列，新增第 10 切面 `nemotron_narratives` / `多视角叙事与能力目标`）**：
   - 为每位市民生成 6 个独立生活维度的双语叙事切片：`persona_general`（综合人物）、`persona_professional`（职业与学业）、`persona_family_social`（家庭与社交）、`persona_consumption_finance`（消费与财务）、`persona_digital_media`（数字与媒介）、`persona_lifestyle_wellness`（生活与健康），每条 1–2 句、绑定个体真实定量参数，**全库 12 个叙事列均实现 `10,000 / 10,000 (100%)` 零重复**。
4. **HuggingFace 标准数据集卡片与协议升级**：
   - 新增权威文档 [DATASET_CARD.md](file:///e:/01_科研/ssinfra/societyir/personas/DATASET_CARD.md)（含 YAML 元数据、方法论、135 列完整字典、35 项实测校准表、零 PII 声明、CC-BY-4.0 许可与 Quickstart）。
   - 在 [persondb_protocol.py](file:///e:/01_科研/ssinfra/societyir/personas/persondb_protocol.py) 与 `persona_pool.json` 中注册 `nemotron_alignment` 元数据块、第 10 切面 `nemotron_narratives`，并支持按 `province_zh` / `gb4754_industry_code` 检索与分层抽样。

### 7.2 v4.1.0 → v5.0.0 实测指标对比（`seed=2026`）

| 审计指标 | `v4.1.0` 实测 | `v5.0.0` (`SSInfra-CN-Personas-2026`) 实测 |
| :--- | :--- | :--- |
| 样本规模 / 户数 / 户均规模 | `N=10,000` / `6,104` 户 / `2.620` | `N=10,000` / **`6,088` 户（`3,706` 户多成人）** / **`2.620`** |
| 生活切面 / 物理字段（去重独立维） | `9` 切面 · `109` 列（~72 维） | **`10` 切面 · `135` 列（~85 独立语义维）** |
| 全国省级行政区覆盖（`GB/T 2260`） | 缺失 5 省（无省码列） | **`31 / 31` 全覆盖**（Top3: 广东 `906` / 河南 `699` / 山东 `625`；最小: 西藏 `42`；**同户省域冲突 = `0`**） |
| 国民经济行业分类（`GB/T 4754-2017`） | 无 | **`17` 个活跃门类 + `NONE`（100% 合法）** |
| Nemotron 6 视角双语叙事切片唯一性 | 无 | **12 列全部 `10,000 / 10,000`（100% 唯一）** |
| 官方边际与国标校准通过率 | `33 / 33 [OK]` | **`35 / 35 [OK]`**（原有 33 项全部 `[OK]` + 新增 31 省与国标行业 2 项 `[OK]`） |
| 内部一致性硬冲突 (`coherence_violations`) | `0` | **`0`** |
| 后端全量文件体积（JSON / Gzip / CSV） | `36.25 MB` / — / `34.64 MB` | **`80.90 MB`**（Gzip **`19.07 MB`**）/ CSV **`78.98 MB`** |
| 前端静态预览体积（Cloudflare 14 MB 红线内） | `7.29 MB`（2,000 行） | **`12.19 MB`（1,500 分层行，覆盖全部 31 省，严守 `< 14 MB`）** |
| 自动化回归测试 (`pytest`) | 全通过 | **`tests/test_persona_pool.py` 与全量 `tests/` 零回归通过** |

