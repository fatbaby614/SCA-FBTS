# 睡眠分期实验代码修改记录

## 文档说明

本文档记录实验代码的重要修改，确保实验可追溯性和数据一致性。所有对实验配置、参数或核心逻辑的修改都必须记录在此。

---

## 修改记录

### 2026-05-11 - 统一交叉验证策略和时序平滑配置

**问题描述**：不同实验脚本使用不一致的交叉验证策略和时序平滑配置，导致 SCA-FBTS 算法在不同实验中的基准准确率不一致（主实验 81.4% vs 消融实验/噪声实验 84.7%）。

**根本原因**：
1. 主实验使用 `--cv-mode stratified`（分层交叉验证），同时禁用时序平滑
2. 消融实验和噪声实验默认启用时序平滑，并使用 stratified CV
3. 时序平滑对准确率影响约 +3%

**修改内容**：

| 文件 | 修改前 | 修改后 |
|------|--------|--------|
| `evaluate_sleep.py` | 条件分支：stratified CV 时禁用时序平滑 | 移除条件分支，所有模式下均启用时序平滑 |
| `run_fbts_ablation.py` | 默认 `--cv-mode subject`（已正确） | 添加一致性注释说明 |
| `run_noise_robustness_experiment.py` | 仅支持 StratifiedKFold | 添加 `--cv-mode` 参数，默认 `subject` |
| `run_all_experiments.py` | 主实验使用 `--cv-mode stratified` | 统一改为 `--cv-mode subject` |

**受影响实验**：
- Step 1: 主评估实验（Sleep-EDF）
- Step 5: 噪声鲁棒性实验
- Step 7: 算法消融实验
- Step 10: ISRUC 数据集实验
- Step 11: DREAMS 数据集实验

**修改人**：系统自动记录

---

### 2026-05-21 - 统一所有辅助实验的交叉验证协议（subject-wise CV）

**问题描述**：
1. `run_parameter_sensitivity.py`、`run_band_contribution_analysis.py`、`run_channel_importance_analysis.py` 仍使用 `StratifiedKFold`（分层CV），与主实验的 subject-wise CV 不一致
2. 参数敏感性实验中 `n_features` 参数取值 [50, 100, 150, 200] 均超过实际特征维度（~15-24），导致所有值返回相同结果
3. `evaluate_sleep.py` 的 `--cv-mode` 默认值仍为 `stratified`
4. `run_sleep_channel_ablation.py` 的 `--cv-mode` 默认值仍为 `stratified`

**修改内容**：
| 文件 | 修改前 | 修改后 |
|------|--------|--------|
| `evaluate_sleep.py` | `--cv-mode` 默认 `stratified` | 默认 `subject` |
| `run_sleep_channel_ablation.py` | `--cv-mode` 默认 `stratified` | 默认 `subject` |
| `run_parameter_sensitivity.py` | 使用 `StratifiedKFold`，无 subject 支持 | 自动检测 meta，使用 `GroupKFold` 做 subject-wise CV |
| `run_parameter_sensitivity.py` | `n_features_list=[50,100,150,200]` 固定值 | 动态计算实际特征维度，自动缩放测试值 |
| `run_band_contribution_analysis.py` | 使用 `StratifiedKFold`，默认 subjects=0~19 | 使用 `GroupKFold` subject-wise CV，默认 subjects=0~39 |
| `run_channel_importance_analysis.py` | 使用 `StratifiedKFold` | 使用 `GroupKFold` subject-wise CV |
| `generate_paper_tables.py` | `OUT_DIR = parent / "generated_tables"` | `OUT_DIR = parent / "results" / "generated_tables"` |
| `run_all_experiments.py` (Step 12) | `--output-dir generated_tables` | `--output-dir {common_output}/generated_tables` |
| `run_all_experiments.py` (打印路径) | `generated_tables/...` | `{common_output}/generated_tables/...` |

**受影响实验**：
- Step 5: 噪声鲁棒性实验
- Step 6: ISRUC 通道消融实验
- Step 7: 算法消融实验（已支持，仅确认一致）
- Step 13: 参数敏感性分析
- Step 16: 频带贡献分析
- Step 17: 通道重要性分析

**修改人**：系统自动记录

---

### 2026-05-21 - 统一 generated_tables 输出路径到 results 目录下

**问题描述**：`generate_paper_tables.py` 将表格输出到项目根目录的 `generated_tables/`，与 `results/` 下的其他结果文件不一致。

**修改内容**：
| 文件 | 修改前 | 修改后 |
|------|--------|--------|
| `generate_paper_tables.py` | `OUT_DIR = parent / "generated_tables"` | `OUT_DIR = parent / "results" / "generated_tables"` |
| `run_all_experiments.py` (Step 12) | `--output-dir generated_tables` | `--output-dir {common_output}/generated_tables` |
| `run_all_experiments.py` (打印路径) | `generated_tables/...` | `{common_output}/generated_tables/...` |

**注意**：`generate_significance_tests.py` 已使用 `ROOT / "results" / "generated_tables"`，无需修改。

**受影响实验**：
- Step 12: 统计显著性测试
- 独立脚本: `generate_paper_tables.py`

**修改人**：系统自动记录

---

## 实验配置汇总

### 当前统一配置

#### 1. 交叉验证策略
- **模式**：Subject-wise 5-fold Cross-Validation
- **方法**：GroupKFold（严格受试者隔离）
- **分割比例**：训练集 ~80%，测试集 ~20%

#### 2. SCA-FBTS 算法参数
| 参数 | 值 | 说明 |
|------|-----|------|
| 滤波器组 | 8频段 (0.5-4, 4-6, 6-8, 8-10, 10-12, 12-14, 14-20, 20-30 Hz) | 频率带划分 |
| 协方差估计 | OAS | 正则化协方差估计 |
| 黎曼均值 | Riemannian mean | SPD流形上的均值 |
| 切线空间投影 | Log-map | 对数映射到欧氏空间 |
| 分类器 | SVM (RBF核, C=1.0) | 支持向量机分类 |
| 时序平滑 | 启用 | 窗口大小=3，N1保护阈值=0.5 |

#### 3. 数据集配置
| 数据集 | 受试者数 | 通道数 | 采样率 | 训练参数 |
|--------|----------|--------|--------|----------|
| Sleep-EDF | 40 | 2 (Fpz-Cz, Pz-Oz) | 100 Hz | 默认 |
| ISRUC-Sleep | 40 | 2 | 200 Hz | 降采样至100 Hz |
| DREAMS Patients | 27 | 2 | 256 Hz | 降采样至100 Hz |

#### 4. 评估指标
- 准确率 (Accuracy)
- Cohen's Kappa
- Macro F1-Score
- 各阶段 F1-Score (W, N1, N2, N3, REM)
- 训练时间 (Training Time)
- 推理时间 (Inference Time)
- 模型大小 (Model Size)

### 实验脚本参数对照表

| 脚本 | CV模式参数 | 默认值 | 修改后值 |
|------|------------|--------|----------|
| `evaluate_sleep.py` | `--cv-mode` | subject | subject |
| `run_fbts_ablation.py` | `--cv-mode` | subject | subject |
| `run_noise_robustness_experiment.py` | `--cv-mode` | (新增) | subject |
| `run_cross_dataset.py` | N/A | - | - |

---

## 修改规范

### 必须记录的修改类型
1. **交叉验证策略**变更
2. **算法参数**调整（滤波器组、正则化参数等）
3. **数据集处理**流程修改
4. **评估指标**定义变更
5. **实验流程**重大调整

### 修改记录格式
```markdown
### YYYY-MM-DD - [修改标题]

**问题描述**：[简要说明修改原因]

**修改内容**：
- [文件1]: [修改前] → [修改后]
- [文件2]: [修改前] → [修改后]

**受影响实验**：
- [实验步骤/名称]

**修改人**：[姓名/标识]
```

### 审核要求
- 修改前需评估对现有实验结果的影响
- 修改后需重新运行受影响的实验
- 实验结果需更新至论文文档
