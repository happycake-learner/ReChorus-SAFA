# 交互历史不变，推荐排序为何改变？

基于 ReChorus 的 SAFA 复现与频域稳定性研究

复现对象为 Cao 等发表于 IEEE TKDE 2026 的 *SAFA: Sequential Recommendation With Adaptive Sparse Attention and Frequency-Aware Encoding*。本项目沿用 [ReChorus](https://github.com/THUwangcy/ReChorus) 的数据读取、模型接口和损失函数，使用张量缓存训练。主实验通过 `scripts/run_experiments.py` 执行，入口为 `width_study/train_suite.py`。

## 研究问题与主要结果

对同一个用户，改变右侧补零个数会改变 FFT 的频率间隔。例如保留 7 个频点，宽度从 16 增至 50，最高保留频率从 6/16 变为 6/50。短输入既可以通过修改滤波器来减小波动，也可以直接沿用宽度 50 时的滤波权重。后者用单位脉冲构造参考滤波核，只乘左上角的 L×L 子矩阵，不需要新的训练参数。推导适用于右侧补零、无效位置在层间清零、位置编码随有效历史确定的 SAFA 推理。

以原版 SAFA 在宽度 50 的预测为参照，比较相同权重、相同候选库下的首位物品。实长指按历史长度分组，不加补零。

| 数据集 | 原版短宽度 | 原版实长 | 去均值与平滑实长 | 参考核实长 |
|---|---:|---:|---:|---:|
| Grocery（短宽度 16） | 29.98% | 33.04% | 21.59% | 0.00% |
| ML-1M（短宽度 32） | 11.93% | 18.95% | 15.54% | 0.00% |

固定短宽度与实长合计 204,642 次用户、种子和宽度配对。参考核没有改变首位，前十集合有 4 次变化，来自 2 名用户，涉及同分或极接近的第 10、11 名。该计数包括同一用户的重复比较。

| 全库 NDCG@10（均值 ± 样本标准差） | Grocery | ML-1M |
|---|---:|---:|
| BSARec (CE) | 0.0565 ± 0.0017 | 0.1950 ± 0.0014 |
| SAFA | 0.0591 ± 0.0005 | 0.1922 ± 0.0010 |
| 平滑滤波组 | 0.0595 ± 0.0005 | 0.1945 ± 0.0040 |
| SAFA+ | 0.0580 ± 0.0027 | 0.1964 ± 0.0016 |

参考核无需训练，用来保留宽度 50 的打分。平滑滤波组和 SAFA+ 有独立训练记录。ML-1M 上 SAFA+ 相对 SAFA 的 NDCG@10 平均差为 +0.00421，Holm 校正后 p=0.039。相对 BSARec 的差为 +0.00137，校正后未达显著水平。完整基线与各次指标见 [scores.csv](width_study/summary/scores.csv)。

## 快速核验

在仓库根目录执行命令。只复核已有数据时，Python 3.11、NumPy、pandas 和 SciPy 即可，无须 GPU 或重新训练。

```bash
python -m pip install "numpy>=1.24,<3" "pandas>=2,<4" "scipy>=1.10,<2"
python width_study/verify.py
python width_study/selection_history.py
```

- `verify.py` 检查数据文件校验值、验证筛选记录、每轮早停条件、最佳轮次和 65 份权重。读取 65 份全库目标名次，重算 HR、NDCG 和配对检验。另核对 GPU 重新加载的 20 份权重的指纹和名次记录。重新执行推理的命令见下文。
- `selection_history.py` 比较原版、平滑滤波组、SAFA+ 共 18 对训练记录的最佳轮次，并在共同训练轮次内比较。旧版曲线摘自前期训练记录，只保留参数、训练损失、验证分数与轮次，见 `width_study/legacy_validation.json`。18 组共同轮次的训练损失完全一致，有 2 组最优轮次发生变化。早停边界也有调整，不能把两次训练的所有差异归于候选过滤。
- `width_study/summary/` 下的 scores.csv 是逐次结果，paired_ndcg.csv 是两套数据中每套六组比较的双侧用户配对 t 检验。每位用户先对三个训练种子的指标取均值。区间为未经调整的 95% 置信区间，p_holm 是对 12 个 p 值统一作 Holm 校正的结果。区间只反映给定模型下用户之间的差异。timestamps.csv 为按验证、测试时间戳是否并列分组的探索性结果。widths.csv、timing.csv 对应宽度与计时实验。
- 图 2 和图 4 可用 `python width_study/plots.py` 生成，需要 Matplotlib 和中文字体，如 Microsoft YaHei 或 Noto Sans CJK SC。

## 数据与验证规则

仓库已含两套数据的 train/dev/test 三个划分，文件使用制表符分隔。Grocery 使用框架自带划分。MovieLens-1M 使用 `data/MovieLens_1M/prepare_ml1m.py` 进行 5-core 筛选和留一划分。按用户和时间排序，时间相同的记录沿用已有顺序。测试名次数组按 user_id 升序排列。数据来源与使用说明见 [data/README.md](data/README.md) 和 [GroupLens](https://grouplens.org/datasets/movielens/1m/)。

| 数据集 | 用户 | 物品 | 交互 | 宽度实验中的用户 | 固定短宽度 |
|---|---:|---:|---:|---:|---|
| Grocery | 14,681 | 8,713 | 151,254 | 历史不超过 16 的 13,056 人 | 16、24、32、40 |
| ML-1M | 6,040 | 3,416 | 999,611 | 历史不超过 32 的 978 人 | 32、40 |

当前协议标记为 `prefix-v1`。每位用户的最后两次交互依次用于验证和测试。输入最多保留最近 50 次交互，候选过滤使用预测时点之前的完整历史。验证只排除训练历史，测试排除训练和验证历史。正例单列计分，物品库中删除重复的正例列。所有分数不低于正例的候选数（含正例）即目标名次。验证集平均 NDCG@10 首次达到最大值的轮次决定权重，验证连续 8 轮或 4 轮未提高即早停。保存最佳模型后才进行测试。报告均为全库结果，JSON 中另存的 sampled99 只供核对。

早期版本把验证和测试物品一并过滤，导致验证少一个候选。新版训练、保存及复核均采用以上分阶段规则。`tests/test_prefix.py` 检验改变未来目标不会改变验证掩码。`tests/audit_prefix.py` 对两套数据逐行检查完整前缀和过滤集合。`audit_selection.py` 只在训练完成后对同一组已选权重回算旧规则的验证得分，不参与选模。

## 环境与运行

实测环境为 Python 3.11.18、PyTorch 2.5.1+cu121、NumPy 2.4.6、pandas 3.1.2、SciPy 1.17.1、RTX 3090。训练前建议在独立副本中运行。首次执行 audit_prefix 会生成本地数据缓存，请在启动多个进程前完成。若自行更换 CSV，先移走相应数据集生成的 SeqReader.pkl，只使用自己生成的缓存。

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python tests/test_prefix.py
python tests/test_entmax_gradcheck.py
python tests/audit_prefix.py
python width_study/kernel_check.py
```

重跑训练时使用以下 Bash 命令。`--force` 会覆盖当前副本中的同名记录、名次和权重。去掉它即可跳过配置和协议一致的已有记录。仅验证归档权重时直接跳到推理步骤。

```bash
for seed in 2024 2025 2026
do
  python width_study/train_suite.py "$seed" --force
  python width_study/paper_settings.py "$seed" --force
done
```

统一设置包含两套数据各 10 组方法 × 3 个种子，外加两个单种子无频域分支对照（SAFA_NE，2024）。`paper_settings.py` 另跑 3 组 ML-1M 实验，采用原文披露的批大小 256、学习率 0.001、Dropout 0.5、Adam β₂=0.99。保留本项目的历史长度、数据划分、轮数上限与频域分支残差及层归一化。结果不能与原论文数值直接相减当作算法收益。同一模型的 BPR、全库交叉熵和 Focal 对照使用相同训练预算。BPR 每次采一个未在该用户训练历史出现的负例，训练目标和负例范围一起变化。

```bash
python width_study/paired_width.py
python width_study/audit_selection.py
python width_study/benchmark.py
python width_study/verify.py
python width_study/selection_history.py
python width_study/plots.py
```

## 结果文件与字段

- `results/{runs,checkpoints,ranks}` 存放 59 组训练记录、权重和每位用户的全库目标名次。`width_study/trained/` 存放平滑滤波组的 6 组相同文件。每份 JSON 包含配置和历轮验证曲线，`*_full.npy` 均为从 1 起算的整数名次。
- `width_study/paired/width_*.csv` 共 200 行。width 为 0 表示按实际长度分组，不加补零。base、relative、center、smooth、both、kernel 冻结相同的 SAFA 权重，依次为固定频点、相对截止、相对截止加去均值、相对截止加平滑、二者同时使用、参考滤波核。trained、plus、no_fft 使用各自重新训练的权重。
- flip_pct 与 replacements 以本方法宽度 50 为参照，vs_base_ 开头的列与原版 SAFA 宽度 50 对比。首位、前十集合与完整有序列表是不同指标。max_repr_diff 与 vs_base_max 记录末位表示的最大绝对偏差。boundary_*.json 记录参考核与原版前十集合不同的样本及第 9 至 11 名分数。checks_*.csv 比对重新加载后的全库目标名次。
- inference.csv 记录 3 种方式 × 2 套数据 × 4 个批大小 × 3 个种子 × 9 轮的计时。每组预热 12 次，轮换执行顺序，每轮 10 次调用。模型驻留显存，从已组批的 CPU 张量开始，包含传输、编码、全库打分、屏蔽历史和前十编号回传。计时前后同步 CUDA。temp_mib 是相对常驻内存新增的 PyTorch 峰值分配，model_mib 单列模型参数和缓冲区。本项目所有训练与配对核验结束后，在共享 GPU 上计时。gpu_usage.csv 为同期设备采样记录，计时窗口约为 UTC 13:19:36 至 13:21:51，其他负载可能影响延迟。
- 本项目不要求下载其他预训练模型。CPU 双精度滤波检验与 GPU 单精度推荐使用不同容差。硬件或库版本改变时，临界名次可能因浮点舍入而变化。
