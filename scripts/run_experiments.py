# -*- coding: UTF-8 -*-
"""
Unified Reproducible Experiment Runner built directly on top of ReChorus.
Uses a mathematically identical vectorized tensor batching cache over SeqReader
to eliminate Python DataLoader CPU overhead while keeping exact ReChorus models,
evaluation protocol (test_all=1 full ranking + sampled99 audit), and losses.
Saves per-run metrics, learning curves, runtime/VRAM profiling, checkpoints,
and exact per-user ground-truth test ranks (for paired significance tests & stratified analysis).
"""

import os
import sys
import gc
import json
import time
import pickle
import argparse
import logging
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(REPO_ROOT, 'src')
sys.path.insert(0, SRC_DIR)

from helpers.SeqReader import SeqReader
from helpers.BaseRunner import BaseRunner
from models.sequential.GRU4Rec import GRU4Rec
from models.sequential.NARM import NARM
from models.sequential.SASRec import SASRec
from models.sequential.BSARec import BSARec
from models.sequential.SAFA import SAFA
from models.sequential.SAFAPlus import SAFAPlus
from utils import utils

MODEL_REGISTRY = {
    'GRU4Rec': GRU4Rec,
    'NARM': NARM,
    'SASRec': SASRec,
    'BSARec': BSARec,
    'SAFA': SAFA,
    'SAFAPlus': SAFAPlus,
}

RESULTS_DIR = os.path.join(REPO_ROOT, 'results')
CKPT_DIR = os.path.join(RESULTS_DIR, 'checkpoints')
RANKS_DIR = os.path.join(RESULTS_DIR, 'ranks')
LOGS_DIR = os.path.join(RESULTS_DIR, 'runs')
for d in [RESULTS_DIR, CKPT_DIR, RANKS_DIR, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)


def load_corpus(dataset: str):
    data_dir = os.path.join(REPO_ROOT, 'data')
    pkl_path = os.path.join(data_dir, dataset, 'SeqReader.pkl')
    if os.path.exists(pkl_path):
        with open(pkl_path, 'rb') as f:
            return pickle.load(f)
    parser = argparse.ArgumentParser()
    parser = SeqReader.parse_data_args(parser)
    args = parser.parse_args(['--path', data_dir, '--dataset', dataset])
    corpus = SeqReader(args)
    with open(pkl_path, 'wb') as f:
        pickle.dump(corpus, f)
    return corpus


class TensorSeqCache:
    """
    Pre-materializes ReChorus SeqReader splits into contiguous torch Tensors once per dataset.
    Use the complete chronological prefix for full-catalog candidate filtering,
    removing ~45s/epoch of Python list-comprehension CPU overhead on large datasets like ML-1M.
    """

    def __init__(self, corpus, max_his: int = 50):
        self.corpus = corpus
        self.max_his = max_his
        self.n_items = corpus.n_items
        self.splits = {}

        # Pre-extract per-user item ID arrays once
        user_item_seq = {
            uid: np.array([x[0] for x in seq], dtype=np.int64)
            for uid, seq in corpus.user_his.items()
        }

        t0 = time.perf_counter()
        for phase in ['train', 'dev', 'test']:
            df = corpus.data_df[phase]
            mask = df['position'].values > 0
            sub = df.loc[mask].reset_index(drop=True)
            uids = sub['user_id'].values.astype(np.int64)
            iids = sub['item_id'].values.astype(np.int64)
            poss = sub['position'].values.astype(np.int64)
            N = len(sub)

            hist = np.zeros((N, max_his), dtype=np.int64)
            lens = np.empty(N, dtype=np.int64)
            for idx in range(N):
                seq = user_item_seq[uids[idx]]
                p = poss[idx]
                start = max(0, p - max_his)
                l = p - start
                hist[idx, :l] = seq[start:p]
                lens[idx] = l

            entry = {
                'user_id': torch.from_numpy(uids),
                'target_item': torch.from_numpy(iids),
                'history_items': torch.from_numpy(hist),
                'lengths': torch.from_numpy(lens),
                'n': N,
            }
            if phase != 'train':
                # Only prefix items and the duplicate of the separately scored target are masked.
                rows, cols = [], []
                for idx, u in enumerate(uids):
                    clicked = set(user_item_seq[int(u)][:int(poss[idx])])
                    clicked.add(int(iids[idx]))
                    rows.extend([idx] * len(clicked))
                    cols.extend(clicked)
                entry['mask_rows'] = np.array(rows, dtype=np.int64)
                entry['mask_cols'] = np.array(cols, dtype=np.int64)
                if 'neg_items' in sub.columns:
                    entry['neg_items'] = np.array(sub['neg_items'].tolist(), dtype=np.int64)
            self.splits[phase] = entry

        print(f'[TensorSeqCache] Built for {corpus.dataset} (max_his={max_his}) in {time.perf_counter() - t0:.2f}s '
              f'(train={self.splits["train"]["n"]:,}, dev={self.splits["dev"]["n"]:,}, test={self.splits["test"]["n"]:,})',
              flush=True)


def build_args(model_cls, overrides: dict):
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--random_seed', type=int, default=2024)
    parser.add_argument('--log_file', type=str, default='dummy.log')
    parser.add_argument('--train', type=int, default=1)
    parser = SeqReader.parse_data_args(parser)
    parser = BaseRunner.parse_runner_args(parser)
    parser = model_cls.parse_model_args(parser)
    args, _ = parser.parse_known_args([])
    for k, v in overrides.items():
        setattr(args, k, v)
    args.device = torch.device('cuda' if torch.cuda.is_available() and args.gpu != '' else 'cpu')
    return args


def eval_predictions_with_ranks(predictions: np.ndarray, topks=(5, 10, 20)):
    gt_rank = (predictions >= predictions[:, 0:1]).sum(axis=-1)
    metrics = {}
    for k in topks:
        hit = (gt_rank <= k)
        metrics[f'HR@{k}'] = float(hit.mean())
        metrics[f'NDCG@{k}'] = float((hit / np.log2(gt_rank + 1.0)).mean())
    return metrics, gt_rank.astype(np.int32)


def sample_bpr_negatives(corpus, user_ids_np: np.ndarray, num_neg: int = 1):
    n = len(user_ids_np)
    negs = np.random.randint(1, corpus.n_items, size=(n, num_neg), dtype=np.int64)
    clicked_map = corpus.train_clicked_set
    for i in range(n):
        cset = clicked_map[int(user_ids_np[i])]
        for j in range(num_neg):
            while int(negs[i, j]) in cset:
                negs[i, j] = np.random.randint(1, corpus.n_items)
    return torch.from_numpy(negs)


def train_one_epoch_fast(model, optimizer, cache: TensorSeqCache, batch_size: int, loss_type: str):
    model.train()
    tr = cache.splits['train']
    N = tr['n']
    device = model.device
    perm = torch.randperm(N)

    if loss_type == 'bpr':
        negs_all = sample_bpr_negatives(cache.corpus, tr['user_id'].numpy(), num_neg=1)
    else:
        negs_all = None

    loss_vals = []
    for start in range(0, N, batch_size):
        idx = perm[start:start + batch_size]
        B = idx.shape[0]
        lens = tr['lengths'][idx]
        max_l = int(lens.max().item())
        hist = tr['history_items'][idx, :max_l].to(device, non_blocking=True)
        lens_g = lens.to(device, non_blocking=True)
        targets = tr['target_item'][idx].to(device, non_blocking=True)

        if loss_type == 'bpr':
            negs = negs_all[idx].to(device, non_blocking=True)
            item_ids = torch.cat([targets.unsqueeze(1), negs], dim=1)  # [B, 2]
            # Match ReChorus BaseRunner.fit random column shuffle
            rand_idx = torch.argsort(torch.rand(B, item_ids.shape[1], device=device), dim=-1)
            shuffled_ids = torch.gather(item_ids, 1, rand_idx)
            feed = {
                'user_id': tr['user_id'][idx].to(device, non_blocking=True),
                'item_id': shuffled_ids,
                'history_items': hist,
                'lengths': lens_g,
                'target_item': targets,
                'batch_size': B,
                'phase': 'train',
            }
            optimizer.zero_grad(set_to_none=True)
            out = model(feed)
            pred = out['prediction']
            restored = torch.zeros_like(pred)
            restored.scatter_(1, rand_idx, pred)
            out['prediction'] = restored
            loss = model.loss(out)
        else:
            # Full-catalog CE / Focal loss only needs user_repr and target_item; pass 1-col item_id
            feed = {
                'user_id': tr['user_id'][idx].to(device, non_blocking=True),
                'item_id': targets.unsqueeze(1),
                'history_items': hist,
                'lengths': lens_g,
                'target_item': targets,
                'batch_size': B,
                'phase': 'train',
            }
            optimizer.zero_grad(set_to_none=True)
            out = model(feed)
            loss = model.loss(out)

        loss.backward()
        optimizer.step()
        loss_vals.append(float(loss.detach().item()))
    return float(np.mean(loss_vals))


def predict_full_fast(model, cache: TensorSeqCache, phase: str, eval_batch_size: int):
    model.eval()
    sp = cache.splits[phase]
    N = sp['n']
    device = model.device
    all_items = torch.arange(1, cache.n_items, device=device, dtype=torch.long)
    preds_list = []

    with torch.no_grad():
        for start in range(0, N, eval_batch_size):
            end = min(start + eval_batch_size, N)
            B = end - start
            lens = sp['lengths'][start:end]
            max_l = int(lens.max().item())
            hist = sp['history_items'][start:end, :max_l].to(device, non_blocking=True)
            lens_g = lens.to(device, non_blocking=True)
            targets = sp['target_item'][start:end].to(device, non_blocking=True)
            item_ids = torch.cat([targets.unsqueeze(1), all_items.unsqueeze(0).expand(B, -1)], dim=1)
            feed = {
                'user_id': sp['user_id'][start:end].to(device, non_blocking=True),
                'item_id': item_ids,
                'history_items': hist,
                'lengths': lens_g,
                'target_item': targets,
                'batch_size': B,
                'phase': phase,
            }
            out = model(feed)
            preds_list.append(out['prediction'].cpu().numpy())

    preds = np.concatenate(preds_list, axis=0)
    preds[sp['mask_rows'], sp['mask_cols']] = -np.inf
    return preds


def measure_inference_latency_fast(model, cache: TensorSeqCache, eval_batch_size: int):
    model.eval()
    sp = cache.splits['test']
    device = model.device
    all_items = torch.arange(1, cache.n_items, device=device, dtype=torch.long)
    batches = []
    for start in range(0, min(sp['n'], eval_batch_size * 12), eval_batch_size):
        end = min(start + eval_batch_size, sp['n'])
        B = end - start
        lens = sp['lengths'][start:end]
        max_l = int(lens.max().item())
        targets = sp['target_item'][start:end].to(device)
        batches.append({
            'user_id': sp['user_id'][start:end].to(device),
            'item_id': torch.cat([targets.unsqueeze(1), all_items.unsqueeze(0).expand(B, -1)], dim=1),
            'history_items': sp['history_items'][start:end, :max_l].to(device),
            'lengths': lens.to(device),
            'target_item': targets,
            'batch_size': B,
            'phase': 'test',
        })
    with torch.no_grad():
        for b in batches[:2]:
            _ = model(b)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for b in batches[2:]:
            _ = model(b)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / max(len(batches) - 2, 1) * 1000.0


def run_single_experiment(run_id: str, model_name: str, dataset: str, corpus, cache: TensorSeqCache,
                          cfg: dict, force: bool = False):
    out_json = os.path.join(LOGS_DIR, f'{run_id}.json')
    if os.path.exists(out_json) and not force:
        with open(out_json, 'r', encoding='utf-8') as f:
            res = json.load(f)
        if res.get('protocol') != 'prefix-v1' or res['config'] != cfg:
            raise ValueError(f'Incompatible previous result {run_id}. Use a fresh folder or --force.')
        print(f'[SKIP] {run_id}: NDCG@10={res["test"]["NDCG@10"]:.4f}, HR@10={res["test"]["HR@10"]:.4f}', flush=True)
        return res

    model_cls = MODEL_REGISTRY[model_name]
    ckpt_path = os.path.join(CKPT_DIR, f'{run_id}.pt')
    overrides = dict(
        path=os.path.join(REPO_ROOT, 'data'),
        dataset=dataset,
        model_path=ckpt_path,
        log_file=os.path.join(LOGS_DIR, f'{run_id}.log'),
        num_workers=0,
        pin_memory=0,
        buffer=1,
        topk='5,10,20',
        metric='HR,NDCG',
        main_metric='NDCG@10',
        test_all=1,
        num_neg=1,
        optimizer='Adam',
        check_epoch=0,
        test_epoch=-1,
    )
    overrides.update(cfg)
    args = build_args(model_cls, overrides)

    utils.init_seed(args.random_seed)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model = model_cls(args, corpus).to(args.device)
    n_params = model.count_variables()
    optimizer = torch.optim.Adam(model.customize_parameters(), lr=args.lr, weight_decay=args.l2,
                                 betas=(0.9, cfg.get('adam_beta2', 0.999)))
    runner = BaseRunner(args)

    loss_type = getattr(model, 'loss_type', 'bpr')
    main_metric_results = []
    history = []
    epoch_times = []
    t_total_start = time.perf_counter()

    print(f'\n=== Running {run_id} ({model_name} on {dataset}, seed={args.random_seed}, params={n_params:,}) ===', flush=True)

    for epoch in range(args.epoch):
        t_ep = time.perf_counter()
        loss = train_one_epoch_fast(model, optimizer, cache, args.batch_size, loss_type)
        train_sec = time.perf_counter() - t_ep
        epoch_times.append(train_sec)
        if np.isnan(loss):
            print(f'  [WARN] NaN loss at epoch {epoch + 1}, stopping.', flush=True)
            break

        dev_preds = predict_full_fast(model, cache, 'dev', args.eval_batch_size)
        dev_res, _ = eval_predictions_with_ranks(dev_preds, topks=(10,))
        main_val = dev_res['NDCG@10']
        main_metric_results.append(main_val)
        is_best = (epoch == 0 or main_val > max(main_metric_results[:-1]))
        if is_best:
            model.save_model(ckpt_path)

        history.append({
            'epoch': epoch + 1,
            'loss': float(loss),
            'train_sec': float(train_sec),
            'dev_HR@10': float(dev_res['HR@10']),
            'dev_NDCG@10': float(dev_res['NDCG@10']),
        })
        star = ' *' if is_best else ''
        print(f'  Ep {epoch + 1:02d}/{args.epoch:02d} | loss={loss:.4f} [{train_sec:.1f}s] | '
              f'dev HR@10={dev_res["HR@10"]:.4f} NDCG@10={dev_res["NDCG@10"]:.4f}{star}', flush=True)

        if args.early_stop > 0 and epoch - int(np.argmax(main_metric_results)) >= args.early_stop:
            print(f'  Early stopped at epoch {epoch + 1}', flush=True)
            break

    total_sec = time.perf_counter() - t_total_start
    best_epoch = int(np.argmax(main_metric_results)) + 1
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    )

    model.load_model(ckpt_path)

    dev_preds = predict_full_fast(model, cache, 'dev', args.eval_batch_size)
    dev_metrics, _ = eval_predictions_with_ranks(dev_preds)

    test_preds = predict_full_fast(model, cache, 'test', args.eval_batch_size)
    test_metrics, test_ranks = eval_predictions_with_ranks(test_preds)
    np.save(os.path.join(RANKS_DIR, f'{run_id}_full.npy'), test_ranks)

    sampled_test_metrics = {}
    if 'neg_items' in cache.splits['test']:
        neg_mat = cache.splits['test']['neg_items']
        row_idx = np.arange(len(neg_mat))[:, None]
        sampled_scores = np.concatenate([test_preds[:, 0:1], test_preds[row_idx, neg_mat]], axis=1)
        sampled_test_metrics, sampled_ranks = eval_predictions_with_ranks(sampled_scores)
        np.save(os.path.join(RANKS_DIR, f'{run_id}_sampled99.npy'), sampled_ranks)

    infer_ms = measure_inference_latency_fast(model, cache, args.eval_batch_size)

    result = {
        'protocol': 'prefix-v1',
        'run_id': run_id,
        'model_name': model_name,
        'dataset': dataset,
        'config': cfg,
        'n_params': int(n_params),
        'best_epoch': best_epoch,
        'epochs_run': len(history),
        'avg_epoch_sec': float(np.mean(epoch_times)) if epoch_times else 0.0,
        'total_train_sec': float(total_sec),
        'infer_ms_per_batch': float(infer_ms),
        'peak_vram_mb': float(peak_vram_mb),
        'dev': dev_metrics,
        'test': test_metrics,
        'test_sampled99': sampled_test_metrics,
        'history': history,
    }
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)

    print(f'>>> DONE {run_id} (best ep={best_epoch}, {result["avg_epoch_sec"]:.1f}s/ep, {peak_vram_mb:.0f}MB VRAM)')
    print(f'    Full Test : HR@5={test_metrics["HR@5"]:.4f} HR@10={test_metrics["HR@10"]:.4f} HR@20={test_metrics["HR@20"]:.4f} | '
          f'NDCG@5={test_metrics["NDCG@5"]:.4f} NDCG@10={test_metrics["NDCG@10"]:.4f} NDCG@20={test_metrics["NDCG@20"]:.4f}', flush=True)
    if sampled_test_metrics:
        print(f'    Samp99    : HR@10={sampled_test_metrics["HR@10"]:.4f} NDCG@10={sampled_test_metrics["NDCG@10"]:.4f}', flush=True)

    del model, dev_preds, test_preds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def get_suite_jobs(suite: str):
    """Define clean, controlled, fully-converged experimental suites (epoch=60, early_stop=8)."""
    jobs = []

    g_common = dict(
        emb_size=64, history_max=50, dropout=0.5, lr=1e-3, l2=1e-5,
        batch_size=512, eval_batch_size=512, epoch=60, early_stop=8, entmax_iter=22
    )
    m_common = dict(
        emb_size=64, history_max=50, dropout=0.2, emb_dropout=0.0, lr=1.5e-3, l2=1e-5,
        batch_size=2048, eval_batch_size=512, epoch=60, early_stop=8, entmax_iter=22
    )

    if suite == 'grocery_main':
        seeds = [2024, 2025, 2026]
        for seed in seeds:
            jobs.append((f'grocery_GRU4Rec_bpr_s{seed}', 'GRU4Rec', 'Grocery_and_Gourmet_Food',
                         {**g_common, 'hidden_size': 64, 'loss_type': 'bpr', 'random_seed': seed}))
            jobs.append((f'grocery_SASRec_bpr_s{seed}', 'SASRec', 'Grocery_and_Gourmet_Food',
                         {**g_common, 'num_layers': 2, 'num_heads': 2, 'loss_type': 'bpr', 'random_seed': seed}))
            jobs.append((f'grocery_GRU4Rec_ce_s{seed}', 'GRU4Rec', 'Grocery_and_Gourmet_Food',
                         {**g_common, 'hidden_size': 64, 'loss_type': 'ce', 'random_seed': seed}))
            jobs.append((f'grocery_NARM_ce_s{seed}', 'NARM', 'Grocery_and_Gourmet_Food',
                         {**g_common, 'hidden_size': 64, 'attention_size': 32, 'loss_type': 'ce', 'random_seed': seed}))
            jobs.append((f'grocery_SASRec_ce_s{seed}', 'SASRec', 'Grocery_and_Gourmet_Food',
                         {**g_common, 'num_layers': 2, 'num_heads': 2, 'loss_type': 'ce', 'random_seed': seed}))
            jobs.append((f'grocery_SASRec_focal_s{seed}', 'SASRec', 'Grocery_and_Gourmet_Food',
                         {**g_common, 'num_layers': 2, 'num_heads': 2, 'loss_type': 'focal', 'focal_tau': 6.0, 'random_seed': seed}))
            jobs.append((f'grocery_BSARec_ce_s{seed}', 'BSARec', 'Grocery_and_Gourmet_Food',
                         {**g_common, 'num_layers': 2, 'num_heads': 2, 'omega': 7, 'alpha_freq': 0.3, 'loss_type': 'ce', 'random_seed': seed}))
            jobs.append((f'grocery_BSARec_focal_s{seed}', 'BSARec', 'Grocery_and_Gourmet_Food',
                         {**g_common, 'num_layers': 2, 'num_heads': 2, 'omega': 7, 'alpha_freq': 0.3, 'loss_type': 'focal', 'focal_tau': 6.0, 'random_seed': seed}))
            jobs.append((f'grocery_SAFA_ce_s{seed}', 'SAFA', 'Grocery_and_Gourmet_Food',
                         {**g_common, 'num_layers': 2, 'num_heads': 2, 'gamma': 0.7, 'omega': 7, 'loss_type': 'ce', 'random_seed': seed}))
            jobs.append((f'grocery_SAFA_s{seed}', 'SAFA', 'Grocery_and_Gourmet_Food',
                         {**g_common, 'num_layers': 2, 'num_heads': 2, 'gamma': 0.7, 'omega': 7, 'loss_type': 'focal', 'focal_tau': 6.0, 'random_seed': seed}))
            jobs.append((f'grocery_SAFA_CSL_s{seed}', 'SAFAPlus', 'Grocery_and_Gourmet_Food',
                         {**g_common, 'num_layers': 2, 'num_heads': 2, 'gamma': 0.7, 'omega': 7, 'loss_type': 'focal', 'focal_tau': 6.0,
                          'fft_mode': 'csl100', 'q_mode': 'relu', 'use_head_alpha': 0, 'use_dyn_gate': 0, 'use_attn_drop': 0, 'random_seed': seed}))
            jobs.append((f'grocery_SAFAPlus_s{seed}', 'SAFAPlus', 'Grocery_and_Gourmet_Food',
                         {**g_common, 'num_layers': 2, 'num_heads': 2, 'gamma': 0.7, 'omega': 7, 'loss_type': 'focal', 'focal_tau': 6.0,
                          'fft_mode': 'csl100', 'q_mode': 'qk_linear', 'use_head_alpha': 1, 'use_dyn_gate': 1, 'use_attn_drop': 1, 'random_seed': seed}))

    elif suite == 'grocery_ablation':
        for seed in [2024, 2025, 2026]:
            base_safa = {**g_common, 'num_layers': 2, 'num_heads': 2, 'gamma': 0.7, 'omega': 7, 'loss_type': 'focal', 'focal_tau': 6.0, 'random_seed': seed}
            base_plus = {**base_safa, 'fft_mode': 'csl100', 'q_mode': 'qk_linear', 'use_head_alpha': 1, 'use_dyn_gate': 1, 'use_attn_drop': 1}
            jobs.append((f'grocery_SAFA_NE_s{seed}', 'SAFA', 'Grocery_and_Gourmet_Food', {**base_safa, 'use_freq_enc': 0}))
            jobs.append((f'grocery_SAFAPlus_noCSL_s{seed}', 'SAFAPlus', 'Grocery_and_Gourmet_Food', {**base_plus, 'fft_mode': 'orig'}))
            jobs.append((f'grocery_SAFAPlus_M50_s{seed}', 'SAFAPlus', 'Grocery_and_Gourmet_Food', {**base_plus, 'fft_mode': 'csl50'}))
            jobs.append((f'grocery_SAFAPlus_noQK_s{seed}', 'SAFAPlus', 'Grocery_and_Gourmet_Food', {**base_plus, 'q_mode': 'relu', 'use_attn_drop': 0}))
            jobs.append((f'grocery_SAFAPlus_noHG_s{seed}', 'SAFAPlus', 'Grocery_and_Gourmet_Food', {**base_plus, 'use_head_alpha': 0, 'use_dyn_gate': 0}))

    elif suite == 'ml1m_main':
        seeds = [2024, 2025, 2026]
        for seed in seeds:
            jobs.append((f'ml1m_GRU4Rec_bpr_s{seed}', 'GRU4Rec', 'ML_1M_Seq',
                         {**m_common, 'hidden_size': 64, 'loss_type': 'bpr', 'random_seed': seed}))
            jobs.append((f'ml1m_SASRec_bpr_s{seed}', 'SASRec', 'ML_1M_Seq',
                         {**m_common, 'num_layers': 2, 'num_heads': 2, 'loss_type': 'bpr', 'random_seed': seed}))
            jobs.append((f'ml1m_GRU4Rec_ce_s{seed}', 'GRU4Rec', 'ML_1M_Seq',
                         {**m_common, 'hidden_size': 64, 'loss_type': 'ce', 'random_seed': seed}))
            jobs.append((f'ml1m_NARM_ce_s{seed}', 'NARM', 'ML_1M_Seq',
                         {**m_common, 'hidden_size': 64, 'attention_size': 32, 'loss_type': 'ce', 'random_seed': seed}))
            jobs.append((f'ml1m_SASRec_ce_s{seed}', 'SASRec', 'ML_1M_Seq',
                         {**m_common, 'num_layers': 2, 'num_heads': 2, 'loss_type': 'ce', 'random_seed': seed}))
            jobs.append((f'ml1m_SASRec_focal_s{seed}', 'SASRec', 'ML_1M_Seq',
                         {**m_common, 'num_layers': 2, 'num_heads': 2, 'loss_type': 'focal', 'focal_tau': 6.0, 'random_seed': seed}))
            jobs.append((f'ml1m_BSARec_ce_s{seed}', 'BSARec', 'ML_1M_Seq',
                         {**m_common, 'num_layers': 2, 'num_heads': 2, 'omega': 5, 'alpha_freq': 0.1, 'loss_type': 'ce', 'random_seed': seed}))
            jobs.append((f'ml1m_BSARec_focal_s{seed}', 'BSARec', 'ML_1M_Seq',
                         {**m_common, 'num_layers': 2, 'num_heads': 2, 'omega': 5, 'alpha_freq': 0.1, 'loss_type': 'focal', 'focal_tau': 6.0, 'random_seed': seed}))
            jobs.append((f'ml1m_SAFA_ce_s{seed}', 'SAFA', 'ML_1M_Seq',
                         {**m_common, 'num_layers': 2, 'num_heads': 2, 'gamma': 0.9, 'omega': 5, 'loss_type': 'ce', 'random_seed': seed}))
            jobs.append((f'ml1m_SAFA_s{seed}', 'SAFA', 'ML_1M_Seq',
                         {**m_common, 'num_layers': 2, 'num_heads': 2, 'gamma': 0.9, 'omega': 5, 'loss_type': 'focal', 'focal_tau': 6.0, 'random_seed': seed}))
            jobs.append((f'ml1m_SAFA_CSL_s{seed}', 'SAFAPlus', 'ML_1M_Seq',
                         {**m_common, 'num_layers': 2, 'num_heads': 2, 'gamma': 0.9, 'omega': 5, 'loss_type': 'focal', 'focal_tau': 6.0,
                          'fft_mode': 'csl100', 'q_mode': 'relu', 'use_head_alpha': 0, 'use_dyn_gate': 0, 'use_attn_drop': 0, 'random_seed': seed}))
            jobs.append((f'ml1m_SAFAPlus_s{seed}', 'SAFAPlus', 'ML_1M_Seq',
                         {**m_common, 'num_layers': 2, 'num_heads': 2, 'gamma': 0.9, 'omega': 5, 'loss_type': 'focal', 'focal_tau': 6.0,
                          'fft_mode': 'csl100', 'q_mode': 'qk_linear', 'use_head_alpha': 1, 'use_dyn_gate': 1, 'use_attn_drop': 1, 'random_seed': seed}))

    elif suite == 'ml1m_ablation':
        for seed in [2024, 2025, 2026]:
            base_safa = {**m_common, 'num_layers': 2, 'num_heads': 2, 'gamma': 0.9, 'omega': 5, 'loss_type': 'focal', 'focal_tau': 6.0, 'random_seed': seed}
            base_plus = {**base_safa, 'fft_mode': 'csl100', 'q_mode': 'qk_linear', 'use_head_alpha': 1, 'use_dyn_gate': 1, 'use_attn_drop': 1}
            jobs.append((f'ml1m_SAFA_NE_s{seed}', 'SAFA', 'ML_1M_Seq', {**base_safa, 'use_freq_enc': 0}))
            jobs.append((f'ml1m_SAFAPlus_noCSL_s{seed}', 'SAFAPlus', 'ML_1M_Seq', {**base_plus, 'fft_mode': 'orig'}))
            jobs.append((f'ml1m_SAFAPlus_M50_s{seed}', 'SAFAPlus', 'ML_1M_Seq', {**base_plus, 'fft_mode': 'csl50'}))
            jobs.append((f'ml1m_SAFAPlus_noQK_s{seed}', 'SAFAPlus', 'ML_1M_Seq', {**base_plus, 'q_mode': 'relu', 'use_attn_drop': 0}))
            jobs.append((f'ml1m_SAFAPlus_noHG_s{seed}', 'SAFAPlus', 'ML_1M_Seq', {**base_plus, 'use_head_alpha': 0, 'use_dyn_gate': 0}))
    else:
        raise ValueError(f'Unknown suite: {suite}')
    return jobs


def main():
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', type=str, required=True)
    parser.add_argument('--only', type=str, default='', help='Optional substring filter on run_id')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    jobs = get_suite_jobs(args.suite)
    if args.only:
        jobs = [j for j in jobs if args.only in j[0]]

    corpus_cache = {}
    tensor_cache = {}
    for run_id, model_name, dataset, cfg in jobs:
        if dataset not in corpus_cache:
            corpus_cache[dataset] = load_corpus(dataset)
            tensor_cache[dataset] = TensorSeqCache(corpus_cache[dataset], max_his=cfg.get('history_max', 50))
        run_single_experiment(run_id, model_name, dataset, corpus_cache[dataset], tensor_cache[dataset], cfg, force=args.force)


if __name__ == '__main__':
    main()
