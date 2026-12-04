# -*- coding: UTF-8 -*-
"""
Mechanistic Diagnostics Suite for SAFA & SAFA+:
  1. Controlled Noise-Injection Stress Test (0%, 10%, 20%, 30% accidental clicks)
  2. Over-Smoothing & Representation Geometry (Within-Seq Cosine Sim, Effective Rank, SVD Spectrum, Uniformity)
  3. Adaptive Sparsity & Spectral Internals (alpha distribution, exact zero-rate, dynamic gamma(S_t), attention heatmap, LFC/HFC energy)
  4. Stratified Subgroup Analysis (Sequence Length Buckets & Target Item Popularity Head/Mid/Tail Buckets)
"""

import os
import sys
import json
import math
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy import stats

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(REPO_ROOT, 'src')
SCRIPTS_DIR = os.path.join(REPO_ROOT, 'scripts')
sys.path.insert(0, SRC_DIR)
sys.path.insert(0, SCRIPTS_DIR)

from run_experiments import (
    load_corpus, build_args, MODEL_REGISTRY, eval_predictions_with_ranks,
    RESULTS_DIR, CKPT_DIR, LOGS_DIR, RANKS_DIR
)
from utils import utils

DIAG_DIR = os.path.join(RESULTS_DIR, 'diagnostics')
os.makedirs(DIAG_DIR, exist_ok=True)


def load_trained_model(run_id: str, corpus):
    meta_path = os.path.join(LOGS_DIR, f'{run_id}.json')
    ckpt_path = os.path.join(CKPT_DIR, f'{run_id}.pt')
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    model_name = meta['model_name']
    dataset = meta['dataset']
    cls = MODEL_REGISTRY[model_name]
    cfg = dict(meta['config'])
    cfg.update(dict(
        dataset=dataset,
        path=os.path.join(REPO_ROOT, 'data'),
        test_all=1,
        buffer=1,
        num_workers=0,
        eval_batch_size=512,
    ))
    args = build_args(cls, cfg)
    model = cls(args, corpus).to(args.device)
    model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    model.eval()
    return model, cls, meta


def inject_accidental_clicks(history_batch: torch.Tensor, lengths_batch: torch.Tensor,
                             n_items: int, noise_ratio: float, max_his: int, rng: np.random.Generator):
    """
    Inject accidental random clicks into each user's sequence at random positions
    (simulating transient noise clicks from SAFA Section I).
    Deterministic given rng so all models face identical corrupted sequences.
    """
    if noise_ratio <= 0.0:
        return history_batch, lengths_batch
    B, _ = history_batch.shape
    hist_np = history_batch.cpu().numpy()
    len_np = lengths_batch.cpu().numpy()
    new_seqs = []
    new_lens = []
    for b in range(B):
        l = int(len_np[b])
        seq = hist_np[b, :l].tolist()
        n_noise = max(1, int(round(l * noise_ratio))) if l >= 3 else (1 if noise_ratio >= 0.2 else 0)
        if n_noise > 0:
            noise_items = rng.integers(1, n_items, size=n_noise).tolist()
            for ni in noise_items:
                pos = int(rng.integers(0, len(seq) + 1))
                seq.insert(pos, ni)
            if len(seq) > max_his:
                seq = seq[-max_his:]
        new_seqs.append(seq)
        new_lens.append(len(seq))
    max_l = max(new_lens)
    out_h = np.zeros((B, max_l), dtype=np.int64)
    for b, seq in enumerate(new_seqs):
        out_h[b, :len(seq)] = seq
    return (
        torch.from_numpy(out_h).to(history_batch.device),
        torch.tensor(new_lens, dtype=lengths_batch.dtype, device=lengths_batch.device),
    )


def run_noise_stress_test(dataset: str, prefix: str, corpus, seed: int = 2024):
    """Evaluate SASRec_ce, BSARec_ce, SAFA, SAFAPlus under 0%, 10%, 20%, 30% accidental click injection."""
    models_to_test = [
        ('SASRec-CE', f'{prefix}_SASRec_ce_s{seed}'),
        ('BSARec-CE', f'{prefix}_BSARec_ce_s{seed}'),
        ('SAFA', f'{prefix}_SAFA_s{seed}'),
        ('SAFA+', f'{prefix}_SAFAPlus_s{seed}'),
    ]
    noise_levels = [0.0, 0.1, 0.2, 0.3]
    out = {'dataset': dataset, 'noise_levels': noise_levels, 'models': {}}

    # Pre-build test dataset once using SAFA class (identical feed_dict across SequentialModel)
    ref_model, ref_cls, _ = load_trained_model(models_to_test[0][1], corpus)
    test_ds = ref_cls.Dataset(ref_model, corpus, 'test')
    test_ds.prepare()
    # Pre-cache clean test batches on CPU
    dl = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0, collate_fn=test_ds.collate_batch)
    clean_batches = list(dl)
    del ref_model

    # Pre-compute clicked mask indices for full-ranking masking (matching BaseRunner.predict)
    mask_rows, mask_cols = [], []
    for i, u in enumerate(test_ds.data['user_id']):
        clicked = list(corpus.train_clicked_set[u] | corpus.residual_clicked_set[u])
        mask_rows.extend([i] * len(clicked))
        mask_cols.extend(clicked)

    # Pre-generate corrupted histories deterministically per noise level so every model sees identical noise
    corrupted_by_level = {}
    for eta in noise_levels:
        rng = np.random.default_rng(7777 + int(eta * 100))
        corrupted_batches = []
        for b in clean_batches:
            h_corr, l_corr = inject_accidental_clicks(
                b['history_items'], b['lengths'], corpus.n_items, eta, max_his=50, rng=rng
            )
            corrupted_batches.append((h_corr, l_corr, b['item_id']))
        corrupted_by_level[eta] = corrupted_batches

    for label, run_id in models_to_test:
        if not os.path.exists(os.path.join(LOGS_DIR, f'{run_id}.json')):
            continue
        model, _, _ = load_trained_model(run_id, corpus)
        res_m = {}
        for eta in noise_levels:
            preds = []
            with torch.no_grad():
                for h_corr, l_corr, item_id in corrupted_by_level[eta]:
                    feed = {
                        'history_items': h_corr.to(model.device),
                        'lengths': l_corr.to(model.device),
                        'item_id': item_id.to(model.device),
                        'batch_size': h_corr.shape[0],
                    }
                    p = model(feed)['prediction'].cpu().numpy()
                    preds.append(p)
            preds = np.concatenate(preds, axis=0)
            preds[mask_rows, mask_cols] = -np.inf
            metrics, _ = eval_predictions_with_ranks(preds)
            res_m[str(eta)] = metrics
        # Compute retention ratios wrt eta=0
        base_n10 = res_m['0.0']['NDCG@10']
        base_h10 = res_m['0.0']['HR@10']
        for eta in noise_levels:
            res_m[str(eta)]['PRR_NDCG@10'] = res_m[str(eta)]['NDCG@10'] / max(base_n10, 1e-12)
            res_m[str(eta)]['PRR_HR@10'] = res_m[str(eta)]['HR@10'] / max(base_h10, 1e-12)
        out['models'][label] = res_m
        print(f'[Noise {dataset}] {label:10s} | ' + ' | '.join(
            f'eta={e:.1f}: N@10={res_m[str(e)]["NDCG@10"]:.4f} (PRR={res_m[str(e)]["PRR_NDCG@10"]*100:.1f}%)'
            for e in noise_levels
        ))
        del model
        torch.cuda.empty_cache()

    out_path = os.path.join(DIAG_DIR, f'{prefix}_noise_stress.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    return out


def compute_uniformity(z: torch.Tensor, max_samples: int = 3000) -> float:
    """Wang & Isola (ICML 2020) hyperspherical uniformity log E[exp(-2 ||z_i - z_j||^2)]."""
    if z.shape[0] > max_samples:
        idx = torch.linspace(0, z.shape[0] - 1, max_samples).long()
        z = z[idx]
    z = torch.nn.functional.normalize(z, p=2, dim=-1)
    sq_pdist = torch.pdist(z, p=2).pow(2)
    return float(sq_pdist.mul(-2.0).exp().mean().log().item())


def compute_effective_rank(H: torch.Tensor):
    """Roy & Vetterli (2007) Effective Rank = exp(Shannon entropy of normalized singular values)."""
    H_c = H - H.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(H_c.float())
    p = s / s.sum().clamp(min=1e-12)
    entropy = -(p * torch.log(p.clamp(min=1e-12))).sum()
    erank = float(torch.exp(entropy).item())
    norm_sv = (s / s[0].clamp(min=1e-12)).cpu().tolist()
    return erank, norm_sv


def run_representation_and_internals(dataset: str, prefix: str, corpus, seed: int = 2024):
    """
    Measure:
      - Within-sequence pairwise cosine similarity (over-smoothing metric)
      - User representation Effective Rank & SVD spectrum
      - Hyperspherical Uniformity
      - Adaptive alpha distribution, exact zero-attention rate, dynamic gamma(S_t)
      - Real user case study attention heatmap + FFT LFC/HFC energy
    """
    models_to_check = [
        ('SASRec-CE', f'{prefix}_SASRec_ce_s{seed}'),
        ('BSARec-CE', f'{prefix}_BSARec_ce_s{seed}'),
        ('SAFA', f'{prefix}_SAFA_s{seed}'),
        ('SAFA+', f'{prefix}_SAFAPlus_s{seed}'),
    ]
    out = {'dataset': dataset, 'geometry': {}, 'internals': {}, 'case_study': {}}

    # Pick a representative long user sequence from test set for case study visualization
    ref_model, ref_cls, _ = load_trained_model(models_to_check[0][1], corpus)
    test_ds = ref_cls.Dataset(ref_model, corpus, 'test')
    test_ds.prepare()
    dl = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0, collate_fn=test_ds.collate_batch)
    batches = list(dl)
    del ref_model

    # Find a user with history length around 18-25 (clean readable heatmap!)
    case_idx = 0
    best_dist = 999
    target_len = 20 if prefix == 'ml1m' else 15
    for idx in range(len(test_ds)):
        l = test_ds[idx]['lengths']
        if abs(l - target_len) < best_dist:
            best_dist = abs(l - target_len)
            case_idx = idx
            if best_dist == 0:
                break
    case_sample = test_ds[case_idx]
    case_hist = torch.from_numpy(case_sample['history_items']).unsqueeze(0)
    case_len = torch.tensor([case_sample['lengths']], dtype=torch.long)
    out['case_study']['user_id'] = int(case_sample['user_id'])
    out['case_study']['length'] = int(case_sample['lengths'])
    out['case_study']['history_items'] = [int(x) for x in case_sample['history_items']]

    for label, run_id in models_to_check:
        if not os.path.exists(os.path.join(LOGS_DIR, f'{run_id}.json')):
            continue
        model, _, _ = load_trained_model(run_id, corpus)
        user_reprs = []
        seq_cos_vals = []
        l0_alphas, l1_alphas, l0_gammas, l1_gammas = [], [], [], []
        all_lens = []
        l0_hf_ratios, l1_hf_ratios = [], []
        zrate_all_num, zrate_all_den = 0.0, 0.0
        zrate_last_num, zrate_last_den = 0.0, 0.0

        with torch.no_grad():
            for b in batches:
                h = b['history_items'].to(model.device)
                l = b['lengths'].to(model.device)
                B, L = h.shape
                vh = (h > 0)

                if label == 'SASRec-CE':
                    # Extract SASRec sequence representations
                    pos = (l[:, None] - model.len_range[None, :L]) * vh.long()
                    x = model.i_embeddings(h) + model.p_embeddings(pos)
                    caus = torch.tril(torch.ones((1, 1, L, L), device=model.device, dtype=torch.long))
                    for blk in model.transformer_block:
                        x = blk(x, caus)
                    x = x * vh[:, :, None].float()
                    u_vec = x[torch.arange(B, device=model.device), l - 1, :]
                    seq_repr = x
                    diags = None
                elif label == 'BSARec-CE':
                    u_vec, seq_repr, attn_list = model.encode_sequence(h, l)
                    diags = [{'attn': attn_list[0]}, {'attn': attn_list[-1]}]
                else:
                    u_vec, seq_repr, diags = model.encode_sequence(h, l, return_full=True)

                user_reprs.append(u_vec.cpu())
                all_lens.append(l.cpu())

                # Within-sequence pairwise cosine similarity (for sequences with len >= 5)
                x_norm = torch.nn.functional.normalize(seq_repr, p=2, dim=-1)
                sim_mat = torch.bmm(x_norm, x_norm.transpose(1, 2))  # [B, L, L]
                for bi in range(B):
                    lb = int(l[bi].item())
                    if lb >= 5:
                        sub = sim_mat[bi, :lb, :lb]
                        off_diag_sum = sub.sum() - lb
                        seq_cos_vals.append(float((off_diag_sum / (lb * (lb - 1))).item()))

                if diags is not None:
                    caus_b = torch.tril(torch.ones((1, 1, L, L), device=model.device, dtype=torch.bool))
                    valid_pairs = caus_b & vh.view(B, 1, 1, L) & vh.view(B, 1, L, 1)
                    # Layer 1 (last block) attention sparsity
                    attn_l1 = diags[-1]['attn']
                    H_heads = attn_l1.shape[1]
                    zrate_all_num += float(((attn_l1 == 0.0) & valid_pairs.expand(-1, H_heads, -1, -1)).sum().item())
                    zrate_all_den += float(valid_pairs.expand(-1, H_heads, -1, -1).sum().item())
                    # Last-position query attention sparsity (attending to all l valid historical items)
                    last_rows = attn_l1[torch.arange(B, device=model.device), :, l - 1, :]  # [B, H, L]
                    last_valid = vh.unsqueeze(1).expand(-1, H_heads, -1)
                    zrate_last_num += float(((last_rows == 0.0) & last_valid).sum().item())
                    zrate_last_den += float(last_valid.sum().item())

                    if 'alpha' in diags[0]:
                        l0_alphas.append(diags[0]['alpha'].cpu())
                        l1_alphas.append(diags[-1]['alpha'].cpu())
                    if 'gamma' in diags[0]:
                        l0_gammas.append(diags[0]['gamma'].cpu())
                        l1_gammas.append(diags[-1]['gamma'].cpu())
                    if 'lfc_energy' in diags[0]:
                        r0 = diags[0]['hfc_energy'] / (diags[0]['lfc_energy'] + diags[0]['hfc_energy'] + 1e-8)
                        r1 = diags[-1]['hfc_energy'] / (diags[-1]['lfc_energy'] + diags[-1]['hfc_energy'] + 1e-8)
                        l0_hf_ratios.append(r0.cpu())
                        l1_hf_ratios.append(r1.cpu())

            # Case-study extraction on single representative user
            ch = case_hist.to(model.device)
            cl = case_len.to(model.device)
            if label == 'BSARec-CE':
                _, _, c_attn = model.encode_sequence(ch, cl)
                out['case_study'][label] = {
                    'attn_l1_mean': c_attn[-1][0].mean(dim=0).cpu().tolist()
                }
            elif label in ('SAFA', 'SAFA+'):
                _, _, c_diags = model.encode_sequence(ch, cl, return_full=True)
                out['case_study'][label] = {
                    'attn_l1_mean': c_diags[-1]['attn'][0].mean(dim=0).cpu().tolist(),
                    'attn_l1_heads': c_diags[-1]['attn'][0].cpu().tolist(),
                    'alpha_l1': c_diags[-1]['alpha'][0].cpu().tolist(),
                    'lfc_energy': float(c_diags[-1]['lfc_energy'][0].item()),
                    'hfc_energy': float(c_diags[-1]['hfc_energy'][0].item()),
                }

        U = torch.cat(user_reprs, dim=0)
        L_all = torch.cat(all_lens, dim=0).numpy()
        erank, sv_spec = compute_effective_rank(U)
        unif = compute_uniformity(U)
        mean_cos = float(np.mean(seq_cos_vals))
        std_cos = float(np.std(seq_cos_vals))

        out['geometry'][label] = {
            'within_seq_cosine_mean': mean_cos,
            'within_seq_cosine_std': std_cos,
            'effective_rank': erank,
            'uniformity': unif,
            'svd_spectrum': sv_spec,
            'zero_attn_rate_all': zrate_all_num / max(zrate_all_den, 1.0),
            'zero_attn_rate_last_query': zrate_last_num / max(zrate_last_den, 1.0),
        }

        if l0_alphas:
            a0 = torch.cat(l0_alphas, dim=0).numpy()
            a1 = torch.cat(l1_alphas, dim=0).numpy()
            inter = {
                'l0_alpha_mean': a0.mean(axis=0).tolist() if a0.ndim > 1 else [float(a0.mean())],
                'l0_alpha_std': a0.std(axis=0).tolist() if a0.ndim > 1 else [float(a0.std())],
                'l1_alpha_mean': a1.mean(axis=0).tolist() if a1.ndim > 1 else [float(a1.mean())],
                'l1_alpha_std': a1.std(axis=0).tolist() if a1.ndim > 1 else [float(a1.std())],
                'l1_alpha_sample': (a1[:2000].tolist()),
                'lengths_sample': L_all[:2000].tolist(),
            }
            if l0_gammas:
                g0 = torch.cat(l0_gammas, dim=0).numpy()
                g1 = torch.cat(l1_gammas, dim=0).numpy()
                hf1 = torch.cat(l1_hf_ratios, dim=0).numpy()
                corr_len = float(stats.pearsonr(g1, np.log1p(L_all))[0])
                corr_hf = float(stats.pearsonr(g1, hf1)[0])
                inter.update({
                    'l0_gamma_mean': float(g0.mean()), 'l0_gamma_std': float(g0.std()),
                    'l1_gamma_mean': float(g1.mean()), 'l1_gamma_std': float(g1.std()),
                    'l1_gamma_sample': g1[:2000].tolist(),
                    'l1_hf_ratio_sample': hf1[:2000].tolist(),
                    'corr_gamma_loglen': corr_len,
                    'corr_gamma_hfratio': corr_hf,
                })
            if hasattr(model.blocks[0], 'omega_logit'):
                inter['learned_omega_c'] = [float(torch.sigmoid(b.omega_logit).item()) for b in model.blocks]
                inter['learned_kappa'] = [float(b.log_kappa.exp().item()) for b in model.blocks]
            inter['beta_mean'] = [float(b.beta.mean().item()) for b in model.blocks]
            out['internals'][label] = inter

        print(f'[Geom {dataset}] {label:10s} | SeqCos={mean_cos:.4f} | eRank={erank:.2f} | Unif={unif:.4f} | '
              f'ZeroAttn(last)={out["geometry"][label]["zero_attn_rate_last_query"]*100:.2f}%')
        del model
        torch.cuda.empty_cache()

    out_path = os.path.join(DIAG_DIR, f'{prefix}_geometry_internals.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    return out


def run_stratified_analysis(dataset: str, prefix: str, corpus, seed: int = 2024):
    """Stratify Full-Ranking NDCG@10 & HR@10 by User Sequence Length and Target Item Popularity."""
    test_df = corpus.data_df['test']
    train_df = corpus.data_df['train']
    # Filter to position > 0 matching SequentialModel.Dataset
    mask = test_df['position'].values > 0
    test_sub = test_df.loc[mask].reset_index(drop=True)

    user_lens = test_sub['position'].values  # exact historical sequence length before test item
    target_items = test_sub['item_id'].values

    # Item popularity strictly from training split
    pop_counts = train_df['item_id'].value_counts().to_dict()
    target_pops = np.array([pop_counts.get(int(i), 0) for i in target_items])

    # Length buckets (3 balanced semantic regimes per dataset)
    if prefix == 'grocery':
        len_bins = [('Short (<=5)', user_lens <= 5),
                    ('Medium (6-12)', (user_lens > 5) & (user_lens <= 12)),
                    ('Long (>12)', user_lens > 12)]
    else:
        len_bins = [('Short (<=40)', user_lens <= 40),
                    ('Medium (41-120)', (user_lens > 40) & (user_lens <= 120)),
                    ('Long (>120)', user_lens > 120)]

    # Popularity buckets: Bottom 50% (Tail), 50-80% (Mid), Top 20% (Head) by item popularity percentile
    all_item_pops = np.array([pop_counts.get(i, 0) for i in range(1, corpus.n_items)])
    q50, q80 = np.quantile(all_item_pops, [0.50, 0.80])
    pop_bins = [
        (f'Long-Tail (<={int(q50)})', target_pops <= q50),
        (f'Mid ({int(q50)+1}-{int(q80)})', (target_pops > q50) & (target_pops <= q80)),
        (f'Head (>{int(q80)})', target_pops > q80),
    ]

    models = [
        ('SASRec-CE', f'{prefix}_SASRec_ce_s{seed}'),
        ('SASRec-Focal', f'{prefix}_SASRec_focal_s{seed}'),
        ('BSARec-CE', f'{prefix}_BSARec_ce_s{seed}'),
        ('SAFA', f'{prefix}_SAFA_s{seed}'),
        ('SAFA+', f'{prefix}_SAFAPlus_s{seed}'),
    ]

    out = {
        'dataset': dataset,
        'len_bucket_counts': {name: int(m.sum()) for name, m in len_bins},
        'pop_bucket_counts': {name: int(m.sum()) for name, m in pop_bins},
        'by_length': {},
        'by_popularity': {},
    }

    for label, run_id in models:
        rpath = os.path.join(RANKS_DIR, f'{run_id}_full.npy')
        if not os.path.exists(rpath):
            continue
        ranks = np.load(rpath)
        assert len(ranks) == len(user_lens), f'Rank length mismatch for {run_id}'
        hr10 = (ranks <= 10).astype(np.float64)
        ndcg10 = np.where(ranks <= 10, 1.0 / np.log2(ranks + 1.0), 0.0)

        out['by_length'][label] = {
            bname: {'HR@10': float(hr10[bm].mean()), 'NDCG@10': float(ndcg10[bm].mean())}
            for bname, bm in len_bins
        }
        out['by_popularity'][label] = {
            bname: {'HR@10': float(hr10[bm].mean()), 'NDCG@10': float(ndcg10[bm].mean())}
            for bname, bm in pop_bins
        }

    out_path = os.path.join(DIAG_DIR, f'{prefix}_stratified.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print(f'[Stratified {dataset}] Saved -> {out_path}')
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, choices=['grocery', 'ml1m', 'both'], default='both')
    parser.add_argument('--seed', type=int, default=2024)
    args = parser.parse_args()

    targets = []
    if args.dataset in ('grocery', 'both'):
        targets.append(('Grocery_and_Gourmet_Food', 'grocery'))
    if args.dataset in ('ml1m', 'both'):
        targets.append(('ML_1M_Seq', 'ml1m'))

    for ds_name, prefix in targets:
        corpus = load_corpus(ds_name)
        run_stratified_analysis(ds_name, prefix, corpus, seed=args.seed)
        run_noise_stress_test(ds_name, prefix, corpus, seed=args.seed)
        run_representation_and_internals(ds_name, prefix, corpus, seed=args.seed)


if __name__ == '__main__':
    main()
