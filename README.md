# 交互历史不变，推荐排序为何改变？

基于 ReChorus 的 SAFA 复现与频域稳定性研究

本项目在 [ReChorus](https://github.com/THUwangcy/ReChorus) 上复现 Cao 等人在 IEEE TKDE 2026 发表的 SAFA，研究同一段历史在不同输入宽度下的推荐变化。主实验复用框架的数据读取、模型接口与评测组件，通过 `scripts/run_experiments.py` 和 `width_study/train_suite.py` 执行。

[图 1　输入宽度与参考滤波核](width_study/figures/overview.svg) · [图 3　SAFA+ 模型结构](width_study/figures/safa_plus.svg) · [图 2、4、5 绘图代码](width_study/plots.py)

## 研究问题

右侧补零改变了 FFT 的变换长度。若保留前 7 个频点，宽度从 16 改为 50 时，最高保留频率就从每次交互 0.375 个周期变为 0.120 个周期。另一个现象与循环卷积的周期边界有关。宽度为 50 时，在末位的低频分量中，最早一次交互和前一次交互的滤波权重相等。

- 对已有模型，可以只在频域分支做 50 点 FFT，或预先计算宽度 50 的滤波矩阵，按输入宽度取左上角子矩阵。最后一层只需末个有效位置对应的一行。两种实现均保留短输入，使用原版 SAFA 的权重。
- 重新训练的 SAFA+ 对去均值后的序列做 100 点 FFT，学习平滑滤波器，并分别对查询、键做线性投影。模型根据历史均值、长度及高频能量占比调整分支权重。对训练完成的六个模型、每个模型两层，低通滤波核在间隔 49 步处的系数见 [kernel_lag.csv](width_study/summary/kernel_lag.csv)。该系数描述加回均值前的低通运算。

## 不同宽度下的首位变化率

“自身”以本方法宽度 50 为参照，“原版”以原版 SAFA 宽度 50 为参照。实际长度指按有效历史长度分组、不补零。Grocery 选取历史不超过 16 的 13,056 名测试用户，ML-1M 选取历史不超过 32 的 978 名测试用户。每人依次与不同宽度、三个种子下的同一用户配对。

| 方法 | Grocery · 16（自身/原版） | Grocery · 实际长度（自身/原版） | ML-1M · 32（自身/原版） | ML-1M · 实际长度（自身/原版） |
|---|---:|---:|---:|---:|
| 原版 SAFA（固定频点） | 29.98% / 29.98% | 33.04% / 33.04% | 16.12% / 16.12% | 24.91% / 24.91% |
| 去均值与平滑 | 0.35% / 12.55% | 12.88% / 21.59% | 1.57% / 17.83% | 13.29% / 19.70% |
| 固定 50 点 FFT | **0.00% / 0.00%** | **0.00% / 0.00%** | **0.00% / 0.00%** | **0.00% / 0.00%** |
| 参考滤波核 | **0.00% / 0.00%** | **0.00% / 0.00%** | **0.00% / 0.00%** | **0.00% / 0.00%** |
| SAFA+（变长 FFT） | 34.83% / 63.40% | 37.58% / 63.81% | 27.13% / 60.26% | 37.70% / 61.86% |
| **SAFA+（固定 100 点 FFT）** | **0.00%** / 64.26% | **0.00%** / 64.26% | **0.00%** / 59.71% | **0.00%** / 59.71% |

每种方法有 204,642 次配对，包含同一用户在不同宽度和种子下的重复比较。与原版宽度 50 相比，固定 50 点 FFT 和参考核的首位推荐均未改变，前十集合分别改变 1 次和 4 次。SAFA+ 与自身宽度 50 相比，首位和前十集合均未改变。重新训练后模型参数不同，跨模型的推荐差异不能单独归于补零。

### 全物品库排序（`epoch=60, early_stop=8`，3 个随机种子均值 ± 样本标准差）

| 模型（损失） | Grocery HR@10 | Grocery NDCG@10 | ML-1M HR@10 | ML-1M NDCG@10 |
|---|---:|---:|---:|---:|
| SASRec (CE) | 0.0932 | 0.0543 ± 0.0007 | 0.3278 | 0.1925 ± 0.0029 |
| BSARec (CE) | 0.0990 | 0.0565 ± 0.0017 | 0.3387 | 0.1979 ± 0.0012 |
| BSARec (Focal) | 0.1007 | 0.0575 ± 0.0012 | **0.3410** | 0.1998 ± 0.0024 |
| SAFA (CE) | 0.1007 | 0.0570 ± 0.0022 | 0.3394 | 0.1979 ± 0.0019 |
| SAFA（原版 Focal） | 0.1043 | 0.0591 ± 0.0005 | 0.3367 | 0.1969 ± 0.0025 |
| **SAFA+（本文）** | **0.1068** | **0.0606 ± 0.0001** | 0.3409 | **0.2004 ± 0.0022** |

完整 105 次运行（含全部基线、3 个随机种子组件消融及原论文超参数组）见 [scores.csv](width_study/summary/scores.csv)，配对 t 检验与 Holm 校正见 [paired_ndcg.csv](width_study/summary/paired_ndcg.csv)，时间戳稳健性检验见 [timestamps.csv](width_study/summary/timestamps.csv)。

表中为主要基线。消融结果也包含在 scores.csv 中，部分变体在单个数据集上的均值略高于完整模型。paired_ndcg.csv 中 p_holm 对六项主要比较校正，p_holm_all 包含补充比较。所有检验均先对每位用户的三个种子取均值，再按用户配对。

## 计算开销

105 组正式训练共 3,905 轮。按单卡训练流程用时（含逐轮验证）累计约 45.36 GPU 小时。小组使用四张 RTX 3090 并行运行，正式训练及推理测试实际历时约 12–13 小时，计入前期模型探索和调参约 16 小时。前两项累计数据可由日志重算，实际历时来自小组运行记录。

在批大小 512、嵌入维度 64、参考宽度 50、输入宽度 16 时，全序列参考核与末位单行计算的独立滤波耗时分别约为 0.0090 和 0.0074 ms，固定 50 点 FFT 为 0.377 ms。完整推理还包括注意力、前馈网络、全库打分和数据传输。两类计时分别见 [operator_bench.csv](width_study/paired/operator_bench.csv) 和 [timing.csv](width_study/summary/timing.csv)。

## 快速离线核验

在仓库根目录执行以下命令，仅需 Python 3.11、NumPy、pandas、SciPy 即可复核全部 105 组实验数据与报表，无须 GPU：

```bash
python -m pip install "numpy>=1.24,<3" "pandas>=2,<4" "scipy>=1.10,<2"
python width_study/verify.py
```

- `verify.py` 校验数据文件 SHA-256、防泄漏前缀审计（20,721 条验证记录）、全部 105 组训练曲线与早停条件、105 份全库目标名次数组及权重哈希、30 份重新加载权重的名次核对、18 组验证选模审计、204,642 次跨宽度配对（含 0.00% 翻转断言）、864 条端到端计时及独立算子微基准，并重算输出 `width_study/summary/` 全部汇总表。
- 图 2、图 4、图 5 可运行 `python width_study/plots.py` 直接由汇总数据重新生成矢量 PDF。

## 环境配置与完整复现

建议在独立副本中重跑训练。`--force` 会覆盖同名训练记录、权重和名次。仅检查已有结果时使用上面的离线核验命令。图表需要 Matplotlib 和中文字体。

实测环境：Python 3.11.18、PyTorch 2.5.1+cu121、NumPy 2.4.6、pandas 3.1.2、SciPy 1.17.1、NVIDIA RTX 3090。

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt

# 1. 单元测试与双精度算子校验
python tests/test_prefix.py
python tests/test_entmax_gradcheck.py
python tests/audit_prefix.py
python width_study/kernel_check.py
python width_study/report_stats.py

# 2. 检查原生 ReChorus 命令行入口
python src/main.py --model_name SAFA --dataset Grocery_and_Gourmet_Food --path data/ --gpu '' --train 0 --save_final_results 0
python src/main.py --model_name SAFAPlus --dataset Grocery_and_Gourmet_Food --path data/ --gpu '' --train 0 --save_final_results 0
```

重跑全部 105 组训练（2 数据集 × 12 主模型 × 3 个随机种子 + 2 数据集 × 5 消融变体 × 3 个随机种子 + 3 个随机种子 ML-1M 原文超参组，统一 `epoch=60, early_stop=8`）：

```bash
for seed in 2024 2025 2026
do
  python width_study/train_suite.py "$seed" --suite all --force
  python width_study/paper_settings.py "$seed" --force
done

# 3. 跨宽度配对、验证集检查、四种推理方式与滤波步骤计时、结果核验与绘图
python width_study/paired_width.py
python width_study/audit_selection.py
python width_study/benchmark.py
python width_study/verify.py
python width_study/report_stats.py
python width_study/plots.py
```

## 数据与文件说明

验证时仅过滤训练历史，测试时再过滤验证物品。正例单列计分，并从物品库去掉其副本。输入最多保留 50 次交互，候选过滤使用全部已知历史。三个随机种子为 2024、2025、2026，按验证集 NDCG@10 选择最优轮次，最多训练 60 轮，连续 8 轮未提高则停止。采样评测不用于报告主表。

- `src/models/sequential/SAFA.py` 与 `SAFAPlus.py` 实现原版复现和改进模型。复现版在频域分支增加残差连接和层归一化。
- `width_study/width_filter.py` 包含不同推理方式。固定 50 点 FFT 对应 local_fft，参考滤波核对应 kernel。
- `results/{runs,checkpoints,ranks}` 分别保存每次训练的配置与验证记录、权重和全库目标名次。
- `width_study/paired/` 保存逐宽度、逐种子的统计量、临界得分、验证集检查和推理计时。width 为 0 表示按实际长度输入。vs_base_ 开头的字段与原版宽度 50 比较。
- `width_study/report_stats.py` 从训练日志和权重重算累计训练时间与低通滤波系数。详见 [training_cost.json](width_study/summary/training_cost.json)。
