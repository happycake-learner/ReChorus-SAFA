"""Offline full-chain verification for all report tables, ablations, stability checks, and benchmarks.
Run with Python (without -O) from any directory.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

if not __debug__:
    raise RuntimeError('Run without -O to enable assertions')

here = Path(__file__).resolve().parent
root = here.parent
paired = here / 'paired'

datasets = {
    'grocery': ('Grocery_and_Gourmet_Food', 14681, 13056, [16, 24, 32, 40]),
    'ml1m': ('ML_1M_Seq', 6040, 978, [32, 40]),
}
main_methods = [
    'GRU4Rec_bpr', 'SASRec_bpr', 'GRU4Rec_ce', 'NARM_ce',
    'SASRec_ce', 'SASRec_focal', 'BSARec_ce', 'BSARec_focal',
    'SAFA_ce', 'SAFA', 'SAFA_CSL', 'SAFAPlus',
]
ablation_methods = [
    'SAFA_NE', 'SAFAPlus_noCSL', 'SAFAPlus_M50', 'SAFAPlus_noQK', 'SAFAPlus_noHG',
]
seeds = (2024, 2025, 2026)


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ndcg(r, k: int = 10):
    return (r <= k) / np.log2(1.0 + r)


def run():
    runs, comparisons, sensitivity, width_frames, hashes = [], [], [], [], {}
    audit = read_json(paired / 'prefix_audit.json')
    val = pd.read_csv(paired / 'validation.csv').set_index('run')
    assert val.index.is_unique and len(val) == 18

    for key, (ds, n, short_n, grid) in datasets.items():
        rec = audit[ds]
        for split, sha in rec['csv_sha256'].items():
            csv_path = root / 'data' / ds / f'{split}.csv'
            canonical = csv_path.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
            assert sha in {digest(csv_path), hashlib.sha256(canonical).hexdigest()}, (ds, split, 'CSV mismatch')
        for split in ['dev', 'test']:
            a = rec[split]
            assert a['prefix_and_mask_matches'] == a['n'] == n
            assert a['batch_maxima'] == {'50': (n + 511) // 512}
        assert rec['test_items_eligible_as_negatives_in_dev'] == n

        dev, test = [
            pd.read_csv(root / 'data' / ds / f'{s}.csv', sep='\t', usecols=['user_id', 'time'])
            .sort_values(['user_id', 'time']).reset_index(drop=True)
            for s in ['dev', 'test']
        ]
        assert (dev.user_id == test.user_id).all() and (dev.time <= test.time).all()
        tied = (dev.time == test.time).to_numpy()

        checks = pd.read_csv(paired / f'checks_{key}.csv').set_index('run')
        assert checks.index.is_unique and len(checks) == 15
        assert not checks[['rank_mismatch', 'top10_mismatch']].to_numpy().any()

        all_methods = main_methods + ablation_methods + (['paper'] if key == 'ml1m' else [])
        ranks, configs = {}, {}
        for name in all_methods:
            ranks[name] = []
            for seed in seeds:
                rid = f'{key}_{name}_s{seed}'
                meta = read_json(root / 'results/runs' / f'{rid}.json')
                c = meta['config']
                assert meta['run_id'] == rid and meta['protocol'] == 'prefix-v1' and meta['dataset'] == ds
                assert c['random_seed'] == seed and c['history_max'] == 50 and c['eval_batch_size'] == 512
                configs[name, seed] = {k: v for k, v in c.items() if k not in ('loss_type', 'focal_tau')}
                h = meta['history']
                values = np.array([e['dev_NDCG@10'] for e in h])
                assert np.isfinite(values).all() and [e['epoch'] for e in h] == list(range(1, len(h) + 1))
                best = int(np.argmax(values)) + 1
                assert best == meta['best_epoch'] and abs(meta['dev']['NDCG@10'] - max(values)) < 1e-12, rid
                assert len(h) == meta['epochs_run'] == min(c['epoch'], best + c['early_stop']), rid
                assert all(i - 1 - np.argmax(values[:i]) < c['early_stop'] for i in range(1, len(h))), rid
                early_stopped = (best + c['early_stop'] <= c['epoch'])

                r = np.load(root / 'results/ranks' / f'{rid}_full.npy', allow_pickle=False)
                assert r.shape == (n,) and r.min() >= 1
                ranks[name].append(r)

                ckpt = root / 'results/checkpoints' / f'{rid}.pt'
                hashes[rid] = digest(ckpt)
                if name in ('SAFA', 'SAFA_CSL', 'SAFAPlus', 'SAFA_NE', 'SAFAPlus_noCSL'):
                    assert checks.loc[rid, 'sha256'] == hashes[rid]
                    assert abs(checks.loc[rid, 'ndcg'] - ndcg(r).mean()) < 1e-12
                if name in ('SAFA', 'SAFA_CSL', 'SAFAPlus'):
                    v = val.loc[rid]
                    assert v.selected_epoch == best and v.n == n
                    assert abs(v.strict_dev - max(values)) < 1e-12 and v.strict_dev <= v.legacy_mask_dev + 1e-12

                scores = {}
                for k in (1, 5, 10, 20):
                    scores[f'HR@{k}'] = float((r <= k).mean())
                    scores[f'NDCG@{k}'] = float(ndcg(r, k).mean())
                assert all(abs(scores[k] - v) < 1e-12 for k, v in meta['test'].items()), rid
                runs.append(dict(
                    dataset=key, method=name, seed=seed, best_epoch=best,
                    epochs_run=len(h), early_stopped=early_stopped,
                    n_params=meta['n_params'], dev=float(max(values)), **scores,
                ))
            ranks[name] = np.stack(ranks[name])

        # Verify strictly matched configs across loss controls
        for seed in seeds:
            assert configs['GRU4Rec_bpr', seed] == configs['GRU4Rec_ce', seed]
            assert configs['SASRec_bpr', seed] == configs['SASRec_ce', seed] == configs['SASRec_focal', seed]
            assert configs['BSARec_ce', seed] == configs['BSARec_focal', seed]
            assert configs['SAFA_ce', seed] == configs['SAFA', seed]

        # Paired user-level two-sided t-tests (3-seed mean per user)
        # Primary family (6 tests across 2 datasets): proposed SAFA+ vs 3 main baselines
        primary_pairs = [
            ('SAFAPlus', 'SAFA'),
            ('SAFAPlus', 'BSARec_focal'),
            ('SAFAPlus', 'BSARec_ce'),
        ]
        diagnostic_pairs = [
            ('SAFAPlus', 'SAFA_NE'),
            ('SAFAPlus', 'SAFA_CSL'),
            ('SAFA_CSL', 'SAFA'),
            ('SAFA', 'BSARec_ce'),
            ('SAFA', 'BSARec_focal'),
            ('SAFA', 'SAFA_ce'),
        ]
        for family, plist in [('primary', primary_pairs), ('diagnostic', diagnostic_pairs)]:
            for m1, m2 in plist:
                x, y = ranks[m1], ranks[m2]
                u, v = ndcg(x).mean(0), ndcg(y).mean(0)
                stat = ttest_rel(u, v)
                ci = stat.confidence_interval()
                comparisons.append(dict(
                    dataset=key, family=family, model=m1, reference=m2,
                    delta=float((u - v).mean()), p=float(stat.pvalue),
                    lower=float(ci.low), upper=float(ci.high),
                    **{f'delta_{s}': float(d) for s, d in zip(seeds, (ndcg(x) - ndcg(y)).mean(1))},
                ))
                for flag, mask in [('equal_time', tied), ('later_time', ~tied)]:
                    sensitivity.append(dict(
                        dataset=key, family=family, model=m1, reference=m2, group=flag, n=int(mask.sum()),
                        delta=float((u - v)[mask].mean()), p=float(ttest_rel(u[mask], v[mask]).pvalue),
                    ))

        df = pd.read_csv(paired / f'width_{key}.csv')
        modes = ['base', 'relative', 'center', 'smooth', 'both', 'local_fft', 'kernel',
                 'csl', 'plus', 'no_fft', 'plus_nocsl']
        expected = {(s, w, m) for s in seeds for w in [0] + grid for m in modes}
        assert len(df) == len(expected) and set(zip(df.seed, df.width, df.method)) == expected
        assert (df.dataset == key).all() and (df.n == short_n).all()
        for p in ['', 'vs_base_']:
            assert np.allclose(df[p + 'flip_pct'], 100.0 * df[p + 'flips'] / df.n)
            assert (df[p + 'replacements'] + 1e-12 >= df[p + 'changed_set'] / df.n).all()

        # Verify exact 0.00% width invariance of local_fft, kernel, csl, plus, no_fft
        for exact_m in ('local_fft', 'kernel', 'csl', 'plus', 'no_fft'):
            sub_m = df[df.method == exact_m]
            assert sub_m.flips.sum() == 0, (key, exact_m, 'unexpected self top-1 flip')
            assert sub_m.max_repr_diff.max() < 1e-3, (key, exact_m, sub_m.max_repr_diff.max())
        for exact_ref in ('local_fft', 'kernel'):
            sub_m = df[df.method == exact_ref]
            assert sub_m.vs_base_flips.sum() == 0, (key, exact_ref, 'unexpected vs_base top-1 flip')
            assert sub_m.vs_base_max.max() < 1e-3
        width_frames.append(df)

    assert len(runs) == len(hashes) == 105
    df_w = pd.concat(width_frames)
    assert df_w[df_w.method == 'kernel'].n.sum() == 204642
    assert df_w[df_w.method == 'local_fft'].n.sum() == 204642
    assert df_w[df_w.method == 'plus'].n.sum() == 204642

    kt = read_json(here / 'kernel_test.json')
    for field in ('local_fft_tests', 'kernel_tests', 'last_row_tests'):
        assert all(e['max_error'] < 1e-12 and e['num_widths'] == 50 for e in kt[field])
    assert all(e['max_error'] < 1e-12 and e['num_lengths'] == 50 for e in kt['csl_tests'])

    timing = pd.read_csv(paired / 'inference.csv')
    assert len(timing) == 864 and (timing.ms > 0).all()
    op_bench = pd.read_csv(paired / 'operator_bench.csv')

    # Holm correction within the 6-test primary family and across all 18 tests
    stats = pd.DataFrame(comparisons)
    stats['p_holm'] = np.nan
    prim_mask = stats['family'] == 'primary'
    p_idx = stats.index[prim_mask].to_numpy()
    order = np.argsort(stats.loc[p_idx, 'p'].to_numpy())
    stats.loc[p_idx[order], 'p_holm'] = np.minimum(
        1.0, np.maximum.accumulate(stats.loc[p_idx[order], 'p'].to_numpy() * np.arange(len(order), 0, -1))
    )
    all_order = stats.p.argsort().to_numpy()
    stats.loc[all_order, 'p_holm_all'] = np.minimum(
        1.0, np.maximum.accumulate(stats.p.to_numpy()[all_order] * np.arange(len(all_order), 0, -1))
    )

    out = here / 'summary'
    out.mkdir(exist_ok=True)
    runs_df = pd.DataFrame(runs)
    runs_df.to_csv(out / 'scores.csv', index=False)
    stats.to_csv(out / 'paired_ndcg.csv', index=False)
    pd.DataFrame(sensitivity).to_csv(out / 'timestamps.csv', index=False)
    timing.groupby(['dataset', 'batch', 'method'])[['ms', 'gpu_ms', 'users_per_s', 'temp_mib', 'model_mib']].median().to_csv(out / 'timing.csv')
    op_bench.to_csv(out / 'operator_timing.csv', index=False)
    df_w.groupby(['dataset', 'width', 'method'])[['ndcg', 'ndcg50', 'flip_pct', 'vs_base_flip_pct', 'replacements', 'vs_base_replacements']].agg(['mean', 'std']).to_csv(out / 'widths.csv')
    (out / 'checkpoint_sha256.json').write_text(json.dumps(hashes, indent=2, sort_keys=True) + '\n', encoding='utf8')

    print(f'Verified: {len(runs)} runs ({runs_df.early_stopped.sum()}/{len(runs)} early-stopped), 30 reloaded checkpoints, 18 validation audits, {len(df_w)} width rows, {len(timing)} timing records.')
    for m in ('local_fft', 'kernel', 'csl', 'plus'):
        sub = df_w[df_w.method == m]
        print(f'  {m:10s}: pairs={sub.n.sum()}, self_flips={sub.flips.sum()}, self_top10_chg={sub.changed_set.sum()}, vs_base_flips={sub.vs_base_flips.sum()}, vs_base_top10_chg={sub.vs_base_changed_set.sum()}')
    print('Tables saved to', out)


if __name__ == '__main__':
    run()
