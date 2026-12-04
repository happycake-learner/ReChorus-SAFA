# ReChorus-SAFA: SAFA (IEEE TKDE 2026) Reproduction, Mechanistic Audit & SAFA+ Enhancement

[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2BCUDA12.1-EE4C2C)](https://pytorch.org/)
[![Framework](https://img.shields.io/badge/Framework-ReChorus2.0-blue)](https://github.com/THUwangcy/ReChorus)
[![Paper](https://img.shields.io/badge/Paper-IEEE%20TKDE%202026-00629B)](https://doi.org/10.1109/TKDE.2026.3686613)

This repository implements, analyzes, and enhances **SAFA** (*"SAFA: Sequential Recommendation With Adaptive Sparse Attention and Frequency-Aware Encoding"*, Wenming Cao et al., *IEEE TKDE*, Vol. 38, No. 7, pp. 4627–4640, July 2026) natively inside the **[ReChorus 2.0](https://github.com/THUwangcy/ReChorus)** sequential recommendation framework.

> **Group 2**: Xinkai Kong (孔新凯, 24334063), Yihao Gu (谷伊豪, 24334034)

![SAFA+ Dual-Branch Sequential Recommendation Architecture](results/figures/fig1_safa_plus_arch.png)

## Key Contributions & Repository Structure

1. **Exact Continuous $\alpha$-Entmax with Implicit Differentiation** (`src/utils/entmax_and_losses.py`)
   - GPU-vectorized bisection solver over tight exact bounds $\tau^* \in [-1, -m^{-(\alpha-1)}]$ with a custom `torch.autograd.Function` computing exact analytical gradients for **both** logits $\nabla_z \mathcal{L}$ and learnable sparsity $\nabla_\alpha \mathcal{L}$ via the Implicit Function Theorem (Peters et al., ACL 2019).
   - Verified via float64 `torch.autograd.gradcheck` (`tests/test_entmax_gradcheck.py`, Sparsemax error $2.22 \times 10^{-16}$).
2. **Faithful ReChorus Implementations & Confounder-Controlled Baselines**
   - `src/models/sequential/SAFA.py`: Faithful IEEE TKDE 2026 SAFA with ablation flags (`--use_sparse_sam`, `--use_freq_enc`, `--use_freq_emb`, `--use_pos_emb`, `--loss_type {focal, ce, bpr}`).
   - `src/models/sequential/BSARec.py`: Faithful AAAI 2024 BSARec (SAFA's direct frequency-aware Softmax predecessor).
   - `src/models/sequential/GRU4Rec.py`, `NARM.py`, `SASRec.py`: Extended cleanly with optional `--loss_type {bpr, ce, focal}` (defaulting to native `bpr` for 100% backward compatibility) to decouple loss-function confounders from architectural gains.
3. **Principled Enhancement — SAFA+** (`src/models/sequential/SAFAPlus.py`)
   - **Leakage-Free Dual-Scale Frequency Embedding**: Resolves the audited 0.00% within-sequence repeat degeneracy on non-repetitive benchmarks using training-only log-popularity buckets $\lfloor\log_2(1 + f_{\text{train}}(i))\rfloor$.
   - **Head-Wise Adaptive $\alpha_h(S_t)$ & Sequence/Spectrum-Conditioned Gate $\gamma(S_t)$**: Allows attention heads to specialize and dynamically weights Sparse SAM vs Frequency Encoder based on sequence length and high-frequency energy ratio $\rho_{\text{hf}}$.
   - **Padding-Safe Mean-Centered Smooth Spectral Filter**: Eliminates zero-padding DC-jump leakage and brick-wall Gibbs ringing with a learnable sigmoid low-pass mask $M_k = \sigma(\kappa(\tilde{\omega}_c - u_k))$.
4. **Reproducible Multi-GPU Experiment, Diagnostics & Plotting Suite**
   - `data/MovieLens_1M/prepare_ml1m.py`: Reproduces 5-core Leave-One-Out `ML_1M_Seq` matching SAFA Table II (`6,040` users, `3,416` items, `999,611` interactions).
   - `scripts/run_experiments.py` & `scripts/run_parallel_gpus.py`: Controlled 3-seed runner with LPT multi-GPU scheduling (`CUDA_VISIBLE_DEVICES`), full-ranking (`test_all=1`) + sampled-99 protocol audit, and per-user rank archiving.
   - `scripts/run_diagnostics.py`: Controlled accidental-click noise stress test (0%–30%), representation geometry (Effective Rank, within-sequence over-smoothing cosine similarity, Uniformity), internal $\alpha_h/\gamma$ & heatmap extraction, and stratified length/popularity subgroup analysis.
   - `scripts/analyze_and_plot.py`: 3-seed statistical aggregation, paired t-test & Wilcoxon signed-rank tests, and 7 publication-quality figures (`results/figures/fig1`–`fig7`).

```text
ReChorus/
├── data/
│   ├── Grocery_and_Gourmet_Food/   # Built-in sparse short-seq Amazon 5-core dataset
│   ├── MovieLens_1M/prepare_ml1m.py# Generates 5-core Leave-One-Out ML_1M_Seq
│   └── ML_1M_Seq/                  # Dense long-seq MovieLens-1M (matching SAFA Table II)
├── src/
│   ├── utils/entmax_and_losses.py  # Exact implicit-diff alpha-entmax + Focal/CE losses
│   └── models/sequential/
│       ├── SAFA.py                 # Faithful IEEE TKDE 2026 SAFA
│       ├── SAFAPlus.py             # Our principled enhancement SAFA+
│       ├── BSARec.py               # AAAI 2024 BSARec baseline
│       └── SASRec.py / GRU4Rec.py / NARM.py
├── tests/test_entmax_gradcheck.py  # Float64 gradcheck & boundary unit tests
├── scripts/
│   ├── run_experiments.py          # Single-GPU unified ReChorus experiment runner
│   ├── run_parallel_gpus.py        # Multi-GPU LPT parallel dispatcher
│   ├── run_diagnostics.py          # Noise stress, geometry, internals & subgroup audits
│   └── analyze_and_plot.py         # Statistical tests & 7 publication-quality figures
└── results/
    ├── summary_tables.json         # Complete 3-seed aggregated metrics & p-values
    └── figures/                    # fig1_architecture_entmax.png ... fig7_internals_subgroups.png
```

---

## Quick Start & Reproduction

### 1. Environment Setup
```bash
conda create -n safa-rec python=3.11 numpy pandas scipy matplotlib seaborn tqdm pyyaml -y
conda activate safa-rec
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 2. Run Mathematical Unit Tests (`gradcheck`)
```bash
python tests/test_entmax_gradcheck.py
# Expected: [PASS] All entmax & loss unit tests passed! (sparsemax_err=2.22e-16, ...)
```

### 3. Prepare MovieLens-1M Sequential Split
```bash
python data/MovieLens_1M/prepare_ml1m.py
```

### 4. Run Single Models via Standard ReChorus CLI (`src/main.py`)
```bash
cd src
# Faithful SAFA on Grocery_and_Gourmet_Food (Full-Catalog Ranking)
python main.py --model_name SAFA --dataset Grocery_and_Gourmet_Food --path ../data/ \
  --emb_size 64 --num_layers 2 --num_heads 2 --history_max 50 --gamma 0.7 --omega 7 \
  --loss_type focal --focal_tau 6.0 --dropout 0.5 --lr 1e-3 --l2 1e-5 \
  --batch_size 512 --eval_batch_size 512 --test_all 1 --topk 5,10,20 --metric HR,NDCG --main_metric NDCG@10

# Enhanced SAFA+ on ML_1M_Seq (Full-Catalog Ranking)
python main.py --model_name SAFAPlus --dataset ML_1M_Seq --path ../data/ \
  --emb_size 64 --num_layers 2 --num_heads 2 --history_max 50 --gamma 0.9 --omega 5 \
  --loss_type focal --focal_tau 6.0 --dropout 0.2 --emb_dropout 0.0 --lr 1.5e-3 --l2 1e-5 \
  --batch_size 2048 --eval_batch_size 512 --test_all 1 --topk 5,10,20 --metric HR,NDCG --main_metric NDCG@10
```
*(Note: pass `--num_workers 0` on Windows.)*

### 5. Reproduce Full 3-Seed Benchmark, Ablations, Sensitivity & Mechanistic Diagnostics
```bash
# Multi-GPU parallel execution (e.g., idle GPUs 0,2,3)
python scripts/run_parallel_gpus.py --gpus 0,2,3 --suites ml1m_main,ml1m_ablation
python scripts/run_parallel_gpus.py --gpus 0,2,3 --suites grocery_main,grocery_ablation,grocery_sens

# Mechanistic diagnostics (noise stress test, geometry/eRank, internals, stratified subgroups)
CUDA_VISIBLE_DEVICES=0 python scripts/run_diagnostics.py --dataset both --seed 2024

# Statistical significance tests & 7 publication-quality figures
python scripts/analyze_and_plot.py
```

---

## Core Experimental Summary (3-Seed Mean ± Std, Full-Catalog Ranking)

| Model (Loss) | Grocery HR@10 | Grocery NDCG@10 | ML-1M HR@10 | ML-1M HR@20 | ML-1M NDCG@10 | ML-1M NDCG@20 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| GRU4Rec (BPR) | 0.0392 | 0.0202 ± 0.0017 | 0.1765 | 0.2769 | 0.0889 ± 0.0043 | 0.1142 |
| SASRec (BPR) | 0.0600 | 0.0316 ± 0.0011 | 0.2387 | 0.3484 | 0.1272 ± 0.0001 | 0.1549 |
| GRU4Rec (CE) | 0.0742 | 0.0395 ± 0.0009 | 0.2901 | 0.3925 | 0.1677 ± 0.0013 | 0.1936 |
| NARM (CE) | 0.0708 | 0.0383 ± 0.0007 | 0.2958 | 0.3993 | 0.1702 ± 0.0009 | 0.1963 |
| SASRec (CE) | 0.0937 | 0.0541 ± 0.0005 | 0.3205 | 0.4278 | 0.1866 ± 0.0023 | 0.2137 |
| SASRec (Focal) | 0.0943 | 0.0548 ± 0.0006 | 0.3219 | 0.4278 | 0.1879 ± 0.0018 | 0.2146 |
| BSARec (CE) | 0.0990 | 0.0565 ± 0.0017 | 0.3321 | 0.4411 | 0.1950 ± 0.0014 | 0.2225 |
| **SAFA (Focal)** | 0.1038 | 0.0589 ± 0.0007 | 0.3327 | 0.4376 | 0.1922 ± 0.0010 | 0.2187 |
| **SAFA+ (Focal)** | **0.1041** | **0.0593 ± 0.0007** | **0.3339** | **0.4456** | **0.1964 ± 0.0016** | **0.2246** |

---

## Acknowledgements

Built upon the open-source **[ReChorus 2.0](https://github.com/THUwangcy/ReChorus)** framework (Li et al., *ACM RecSys 2024*, pp. 454–464). Original ReChorus documentation is preserved under `docs/`.
