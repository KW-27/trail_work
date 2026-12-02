# 从 SMILES 预测 Lipophilicity (`logD(exp)`)

## 1. 项目目标和实现概览

这是一个分子性质回归任务：每个分子用 SMILES 表示，模型根据分子结构预测实验值 `exp`（本项目将其作为 `logD(exp)` 标签）。项目仅使用仓库提供的 `Lipophilicity.csv`，完成数据清理、分子特征生成、模型训练、骨架划分测试，以及新 CSV 的预测与评估。

整个流程可以简单理解为：

```text
CSV 中的 SMILES
    -> RDKit 解析成分子
    -> 转成模型能处理的数字（分子指纹和描述符）
    -> 回归模型学习数字与 exp 的关系
    -> 输入新 SMILES，输出预测 logD
```

## 2. 文件说明

- `Lipophilicity.csv`：原始数据，包含化合物编号、实验值和 SMILES。
- `preprocess.py`：检查字段、规范化 SMILES、过滤无效数据和标签异常、按结构去重。
- `processed.csv`：运行预处理脚本产生的模型输入数据。
- `train.py`：生成特征、进行 scaffold 划分、训练模型并输出测试结果。
- `models/`：训练后保存的 baseline、最终模型、划分索引和 `training_report.json`。
- `export_readable.py`：将二进制模型和索引导出为便于查看的文本摘要及 CSV。
- `evaluate.py`：读取已训练模型，对新 CSV 逐行预测并计算有标签样本的指标。
- `results/`：评估脚本生成的逐行预测和评估报告。
- `env.yml`：建议使用的 Conda 环境定义。

## 3. 数据检查和预处理

原始 CSV 有 4200 行，列为 `CMPD_CHEMBLID`、`exp`、`smiles`。编号用于追踪分子，不直接作为模型特征；`exp` 是要预测的数值标签；`smiles` 是分子结构的文本表示。

`preprocess.py` 对输入执行以下操作：

1. 检查三列是否存在，将 `exp` 转为数值。
2. 让 RDKit 解析 SMILES，并转成规范形式。同一个分子即使原始 SMILES 写法不同，也尽量归并到同一个规范 SMILES。
3. 排除缺失标签、缺失/无法解析的 SMILES、超过 1000 个字符的 SMILES，以及超出 `[-10, 10]` 的标签。`[-10, 10]` 是本项目用于捕捉明显数据异常的宽范围，不是对模型预测值做截断。数据中出现过 `500000.26` 这样的明显异常标签；超长 SMILES 也会造成 RDKit 在当前 Windows 环境中不稳定。
4. 对规范 SMILES 相同的记录去重；同一分子有多个标签时取标签平均值。

本次实际运行结果：4200 条原始记录中，8 条因缺失/异常标签或 SMILES 被排除；剩余数据中 412 条重复规范结构被合并，最终得到 3780 条唯一分子。预处理脚本会打印本次实际计数；如输入数据改变，应以新的运行输出为准。

## 4. SMILES 如何变成模型输入

SMILES 是人类可读的结构字符串，Ridge 和 Extra Trees 不能直接理解这些字符。RDKit 先把字符串解析成分子，再计算数值特征：

- **Morgan 指纹（ECFP）**：把每个原子周围一定范围内的局部结构编码成固定长度的 0/1 数组。可以把它想成一张“结构特征清单”：某些局部结构出现，对应位置就是 1。半径设为 2。
- **9 个二维描述符**：分子量、RDKit 计算的 MolLogP、氢键供体数、氢键受体数、TPSA、可旋转键数、环数、CSP3 比例和重原子数。这些数字补充分子的整体理化性质。

特征计算和模型训练都是 CPU 工作；数据只有数千个分子，使用二维特征和传统机器学习即可，不需要 GPU 或三维构象。

## 5. 模型和实验设计

### Baseline：Morgan 指纹 + Ridge

Baseline 使用半径 2、1024 位 Morgan 指纹和 Ridge 线性回归（`alpha=10`）。它训练快、作为简单起点，能用于比较“只用局部结构特征和线性关系”是否足够。1024 位指纹由 RDKit 独立生成，不是从 2048 位指纹截取。

### 改进模型：Morgan 指纹 + 描述符 + Extra Trees

改进模型将 2048 位 Morgan 指纹与 9 个描述符拼接，再交给 Extra Trees 回归器。Extra Trees 由许多随机化决策树组成，通过平均多棵树的结果来拟合非线性关系。参数为 400 棵树、`max_features="sqrt"`、`min_samples_leaf=2`、随机种子 42。模型训练采用单进程，避免 Windows 上的并行进程开销。

### 数据划分和指标

同一分子不能同时出现在多个集合，因此预处理先按规范 SMILES 去重。随后根据 Bemis–Murcko scaffold（分子的核心骨架）分组，并以固定随机种子 42 划分：

- 训练集：3024
- 验证集：378
- 测试集：378

这样的划分尽量让测试集包含训练时没见过的核心骨架，比随机逐行划分更严格。主要指标是 RMSE（越低越好），同时报告 MAE（越低越好）和 R²（越高越好）。模型文件只用训练集拟合；验证集和测试集用于检验泛化表现。

## 6. 实验结果

以下结果由本仓库当前 `processed.csv` 和 `train.py` 实际重跑得到；精确值保存在 `models/training_report.json`。

| 模型 | 验证 RMSE | 验证 MAE | 验证 R² | 测试 RMSE | 测试 MAE | 测试 R² |
|---|---:|---:|---:|---:|---:|---:|
| 1024 位 Morgan + Ridge | 1.184 | 0.900 | 0.235 | 1.092 | 0.838 | 0.149 |
| 2048 位 Morgan + 9 个描述符 + Extra Trees | 1.027 | 0.810 | 0.424 | 0.855 | 0.673 | 0.478 |

在这一次 scaffold 测试划分中，改进模型测试 RMSE 比 baseline 低约 21.6%，说明在本次数据和划分下，非线性树模型及额外描述符带来了提升。这是单次固定划分的结果，不代表对所有分子或独立外部数据都能达到相同性能。

## 7. 完整复现流程

建议在项目根目录执行以下命令。Conda 环境由 `env.yml` 定义，避免不同阶段切换 Python 环境。

### 7.1 创建并激活环境

```bash
conda env create -f env.yml
conda activate trail-lipophilicity
```

### 7.2 预处理、训练并生成评估结果

```bash
python preprocess.py --input Lipophilicity.csv --output processed.csv
python train.py --input processed.csv --output-dir models
python export_readable.py --model-dir models --processed processed.csv
```

运行训练后，`models/training_report.json` 保存划分大小及两个模型在验证集、测试集上的 RMSE、MAE 和 R²；模型分别保存在 `models/baseline_ridge.joblib` 和 `models/model.joblib`。

训练完成后可以运行 `export_readable.py`。它会保留供程序推理使用的 `.joblib`/`.npy` 文件，并生成可在编辑器中直接查看的 `baseline_ridge_summary.txt`、`model_summary.txt`、模型参数 CSV、划分索引 TXT 和 `split_membership.csv`。

### 7.3 使用额外的带标签 `test.csv`

把收到的文件放在项目根目录，文件至少要有 `smiles` 和 `exp` 两列（若有 `CMPD_CHEMBLID` 也会保留）。运行：

```bash
python evaluate.py --test test.csv --model-dir models --output-dir results
```

输出文件：

- `results/predictions.csv`：原始列加上 `prediction` 和 `valid_smiles` 两列。无法解析或缺失的 SMILES 会得到空预测，并标记无效。
- `results/evaluation_report.json`：输入行数、有效 SMILES 数、可参与评分的行数及指标。RMSE、MAE、R² 只对有效 SMILES 且 `exp` 在 `[-10, 10]` 的行计算；无标签数据仍可预测，但不参与评分。

### 本次接口验证

本次从 `processed.csv` 的 scaffold 测试索引中临时取出 378 条，保存为 CSV 后调用同一个 `evaluate.py` 接口，再删除临时输入文件。结果为 378 条有效预测，RMSE 0.8554、MAE 0.6733、R² 0.4776，与训练报告中的 scaffold 测试结果吻合。这样验证的是“脚本能处理未参与拟合的留出数据”；它不是额外独立来源的数据集。

## 8. 本次实际运行环境和遇到的问题

当前 Windows 工作区实际运行使用 Python 3.11.9、RDKit 2024.09.6、pandas 3.1.1、NumPy 2.4.6 和 scikit-learn 1.9.1。执行命令使用 `py -3.11`，例如：

```powershell
py -3.11 preprocess.py --input Lipophilicity.csv --output processed.csv
py -3.11 train.py --input processed.csv --output-dir models
py -3.11 evaluate.py --test test.csv --model-dir models --output-dir results
```

本次终端所在机器无法连接 Conda 软件包仓库（创建环境时返回 `HTTP 000 CONNECTION FAILED`），所以完整的数据处理、训练和评估是在同一个已安装依赖的 Python 3.11 环境里实际跑通；`env.yml` 已提供给可正常访问 Conda 仓库的复现环境，但本机未能验证 Conda 创建环境这一步。

调试中还遇到以下问题：

- 初始 Python 3.13/RDKit 组合在处理一个极长聚合物 SMILES 时发生原生崩溃。改用 Python 3.11 和 RDKit 2024.09.6，并在预处理及评估接口中跳过超过 1000 字符的 SMILES 后，完整流程可以运行。
- 直接对原始数据计算指标时，极端标签 `500000.26` 会让 RMSE 失去解释性。因此预处理排除了超出宽泛 `[-10, 10]` 检查范围的标签，评估接口也只在相同标签范围内计算指标，并保留每条预测供核查。
- 初次 baseline 曾错误地截取 2048 位指纹的一半作为 1024 位指纹；现已改为以 1024 位参数独立生成 baseline 指纹，并重新训练、更新本 README 中的结果。
- 使用完整原始 CSV 验证推理接口时会包含训练数据，不能当作独立测试。最终接口验证改用 scaffold 留出的 378 条记录，并与训练报告交叉核对。

## 9. 局限和下一步

当前数据量有限；重复结构可能有标签差异；超参数没有进行系统搜索；scaffold 测试只有一次固定随机划分。后续可以尝试多随机种子的 scaffold 评估、交叉验证、针对性超参数搜索，以及将分子图神经网络与指纹模型比较。

## 10. AI 辅助过程

本项目使用 Copilot/AI 辅助编写和整理代码及说明。提示中明确要求只用仓库提供的数据、采用可复现划分、输出实际指标并提供新 CSV 推理接口。生成结果通过实际运行、检查 CSV 和报告、比较留出测试接口与训练报告来核查。README 中的实现说明和数值应以仓库代码及报告为准；如再次运行后有变化，应同步更新。

## 11. 本人独立撰写与真实性承诺（必须由本人完成）

**下面的个人经历、体会和签名必须由提交者独立撰写，不能直接使用 AI 生成的第一人称内容。请自行补写并签名；条件允许时，附上手写签名照片。**

- 我遇到的最大问题，以及我如何处理：`[请本人填写]`
- 我从文献中借鉴了什么、为什么值得保留：`[请本人填写]`
- 我认为模型最薄弱的地方和下一步计划：`[请本人填写]`
- 本人真实性承诺：`[请本人用自己的话确认代码功能、运行过程和结果真实，并承诺对此负责]`
- 亲笔签名：`________________`　日期：`____________`
