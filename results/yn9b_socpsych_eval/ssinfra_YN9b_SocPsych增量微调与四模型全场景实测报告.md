# S²-MAS `YN-9b-SocPsych` 社科+心理增量微调与四模型全场景实测报告

> **实验摘要**：在不触碰原版 `/data/models/YN-9b` 的前提下，基于开源 **`75% SocSci210 + 25% Psych-101`**（10,000 条防偏科分层抽样，覆盖 299 个社科实验组与 10 个认知心理实验）在单卡 H100 80GB 上完成增量 LoRA + FP32 决策头微调（作业 `pt-9mywek89`，6,000 条训练样本零跳过），独立保存 **纯增量微调版 (`YN-9b-SocPsych`)** 与 **权重融合版 (`YN-9b-SocPsych-Merged`, $\alpha=0.55$)**。随后在 **5 张异构云卡（`3× NVIDIA H100 80GB HBM3 + 2× NVIDIA RTX 5090 32GB`）** 上并行完成两个新版本的全流程 3 大场景 12 步仿真、零拷贝 Merkle 政策分叉、弹性扩缩容与五大公理评测（合计 **`90,134` 次真实异构 GPU 决策**，测完已全部停卡释放并核验 `NONE_RUNNING`）。

## 一、核心结论一览

1. **未见人类实验泛化大涨（`n = 320`）**：`YN-9b-SocPsych`（纯微调版）总体 Top-1 准确率 **`34.06% → 40.62%`（`+6.56%`）**，Loss **`1.4168 → 1.3521`（`-0.0647`）**；其中 **`SocSci210` 飙升 `+7.46%`（`27.39% → 34.85%`）**、**`Psych-101` 上涨 `+3.80%`（`54.43% → 58.23%`）**。
2. **零灾难性遗忘且医保改革敏感度再涨 +32.7%**：医保 DIR `100%`（13/13）、金融 DIR `100%`（10/10）、经验真值总分 `88.9/100`；医保 `primary_reform` 推力从 `+2.49%` 升至 `+3.30%`，12 步医保改革拉升由原版 `-0.25%` 翻正至 `+1.33%`（Pure）/ `+1.16%`（Merged）；医保提示不变性 `INV JSD` 从 `0.00087` 降至 `0.00075`（`-13.8%`）。
3. **跨硬件确定性维持 $10^{-6}$ 级别**：`H100 (SM90) vs RTX 5090 (SM120)` JSD 为 `0.000001–0.000004`，其中 `Merged` 金融跨硬件 JSD 低至 **`0.000001`**，央行兜底准备金恢复 **`40.11%`**（全场最高）。

![核心评测对比](fig1_socpsych_training_and_axioms.png)
![三大场景轨迹对比](fig2_socpsych_3scenarios_trajectories.png)
![训练收敛与圈层分化](fig3_socpsych_subgroup_heterogeneity.png)

详见完整图文报告：[ssinfra_YN9b_SocPsych增量微调与四模型全场景实测报告.md](file:///C:/Users/guojiamei/.gemini/antigravity/brain/2b1ced93-a864-4396-83c2-7047cbeba153/ssinfra_YN9b_SocPsych%E5%A2%9E%E9%87%8F%E5%BE%AE%E8%B0%83%E4%B8%8E%E5%9B%9B%E6%A8%A1%E5%9E%8B%E5%85%A8%E5%9C%BA%E6%99%AF%E5%AE%9E%E6%B5%8B%E6%8A%A5%E5%91%8A.md)
