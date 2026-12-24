"""Fixed-grid and exact-length width stability evaluation on short-history users.

Width 0 denotes tight, unpadded exact-length grouping (no trailing zeros).
Evaluates:
  - Frozen SAFA interventions: base, relative, center, smooth, both, local_fft, kernel
  - Retrained models: csl (SAFA_CSL), plus (SAFAPlus), no_fft (SAFA_NE), plus_nocsl (SAFAPlus_noCSL)
  - Cross-seed baseline: pairwise top-1 / top-10 divergence between SAFA seeds at width 50
"""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(root / 'scripts'))
sys.path.insert(0, str(root / 'src'))
import run_experiments as runner
from width_filter import set_mode

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(3)

dest = here / 'paired'
dest.mkdir(exist_ok=True)


def diff(u, v):
    same = (u[:, :, None] == v[:, None, :]).any(2).sum(1)
    flipped = (u[:, 0] != v[:, 0])
    return dict(
        flips=int(flipped.sum()),
        flip_pct=100.0 * flipped.double().mean().item(),
        replacements=(10 - same).double().mean().item(),
        changed_set=int((same < 10).sum()),
    )


def ndcg(r):
    return float(np.mean((r <= 10) / np.log2(1.0 + r)))


@torch.inference_mode()
def infer(model, sp, ix, width):
    lengths = sp['lengths'][ix]
    top = torch.empty(len(ix), 11, dtype=torch.long)
    scores11 = torch.empty(len(ix), 11)
    ranks = torch.empty(len(ix), dtype=torch.long)
    vecs = torch.empty(len(ix), model.emb_size)
    for n in ([width] if width else torch.unique(lengths).tolist()):
        indices = torch.arange(len(ix)) if width else torch.where(lengths == n)[0]
        for where in indices.split(256):
            ids = ix[where]
            assert lengths[where].max() <= n
            items = sp['history_items'][ids, :n].to(model.device)
            lens = lengths[where].to(model.device)
            target = sp['target_item'][ids].to(model.device)
            vec = model.encode_sequence(items, lens)[0]
            scores = vec @ model.i_embeddings.weight.T
            scores.scatter_(1, items, -torch.inf)
            scores[:, 0] = -torch.inf
            gt = scores.gather(1, target[:, None])
            assert torch.isfinite(gt).all()
            val, idx = torch.topk(scores, 11, dim=1)
            top[where] = idx.cpu()
            scores11[where] = val.cpu()
            ranks[where] = (scores >= gt).sum(1).cpu()
            vecs[where] = vec.cpu()
    return top, ranks.numpy(), vecs, scores11


def evaluate(key, ds):
    rows, checks, boundaries = [], [], []
    base_top50_by_seed = {}
    corpus = runner.load_corpus(ds)
    cache = runner.TensorSeqCache(corpus, 50)
    sp = cache.splits['test']
    widths = [16, 24, 32, 40] if key == 'grocery' else [32, 40]
    ix = torch.where(sp['lengths'] <= widths[0])[0]
    assert len(ix) == (13056 if key == 'grocery' else 978)

    modes = ['base', 'relative', 'center', 'smooth', 'both', 'local_fft', 'kernel',
             'csl', 'plus', 'no_fft', 'plus_nocsl']
    model_map = {
        'csl': ('SAFA_CSL', runner.SAFAPlus),
        'plus': ('SAFAPlus', runner.SAFAPlus),
        'no_fft': ('SAFA_NE', runner.SAFA),
        'plus_nocsl': ('SAFAPlus_noCSL', runner.SAFAPlus),
    }

    for seed in [2024, 2025, 2026]:
        for mode in modes:
            name, cls = model_map.get(mode, ('SAFA', runner.SAFA))
            run_id = f'{key}_{name}_s{seed}'
            meta = json.loads((root / 'results/runs' / f'{run_id}.json').read_text())
            assert meta['protocol'] == 'prefix-v1'
            args = runner.build_args(cls, dict(**meta['config'], test_all=1))
            path = root / 'results/checkpoints' / f'{run_id}.pt'
            model = cls(args, corpus).to(args.device)
            model.load_state_dict(torch.load(path, weights_only=True, map_location=args.device))
            if mode not in ('base', 'csl', 'plus', 'no_fft', 'plus_nocsl'):
                set_mode(model, mode, N=50)
            model.eval()

            if mode in ('base', 'csl', 'plus', 'no_fft', 'plus_nocsl'):
                pred = runner.predict_full_fast(model, cache, 'test', 512)
                _, rr_full = runner.eval_predictions_with_ranks(pred)
                del pred
                target = np.load(root / 'results/ranks' / f'{run_id}_full.npy')
                checks.append(dict(
                    run=run_id,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    ndcg=ndcg(rr_full),
                    archived=ndcg(target),
                    rank_mismatch=int((rr_full != target).sum()),
                    top10_mismatch=int(((rr_full <= 10) != (target <= 10)).sum()),
                ))
                print(checks[-1], flush=True)

            ref, rr, rv, rs = infer(model, sp, ix, 50)
            if mode == 'base':
                orig, orv, ors = ref, rv, rs
                base_top50_by_seed[seed] = ref[:, :10].clone()

            for w in widths + [0]:
                u, r, v, vals = infer(model, sp, ix, w)
                row = dict(
                    dataset=key, seed=seed, method=mode, n=len(ix), width=w,
                    ndcg=ndcg(r), ndcg50=ndcg(rr),
                    **diff(u[:, :10], ref[:, :10]),
                    max_repr_diff=(v - rv).abs().max().item(),
                    vs_base_max=(v - orv).abs().max().item(),
                    **{'vs_base_' + k: z for k, z in diff(u[:, :10], orig[:, :10]).items()},
                )
                rows.append(row)
                if mode in ('kernel', 'local_fft', 'csl', 'plus'):
                    ref_cmp = orig if mode in ('kernel', 'local_fft') else ref
                    ref_sc = ors if mode in ('kernel', 'local_fft') else rs
                    changes = (u[:, :10].sort().values != ref_cmp[:, :10].sort().values).any(1)
                    for j in torch.where(changes)[0].tolist():
                        boundaries.append(dict(
                            dataset=key, seed=seed, mode=mode, width=w, test_row=int(ix[j]),
                            ref_items=ref_cmp[j, 8:].tolist(), new_items=u[j, 8:].tolist(),
                            ref_scores=ref_sc[j, 8:].tolist(), new_scores=vals[j, 8:].tolist(),
                        ))
            print(run_id, mode, 'exact_flips=', rows[-1]['flips'], 'exact_ndcg=', round(rows[-1]['ndcg'], 5), flush=True)
            del model

    # Cross-seed baseline on original SAFA at width 50
    seed_pairs = []
    for s1, s2 in [(2024, 2025), (2024, 2026), (2025, 2026)]:
        d = diff(base_top50_by_seed[s1], base_top50_by_seed[s2])
        seed_pairs.append(dict(dataset=key, seed_a=s1, seed_b=s2, n=len(ix), **d))

    pd.DataFrame(rows).to_csv(dest / f'width_{key}.csv', index=False)
    pd.DataFrame(checks).to_csv(dest / f'checks_{key}.csv', index=False)
    (dest / f'boundary_{key}.json').write_text(json.dumps(boundaries, indent=2))
    (dest / f'cross_seed_{key}.json').write_text(json.dumps(seed_pairs, indent=2))


if __name__ == '__main__':
    for key, ds in [('ml1m', 'ML_1M_Seq'), ('grocery', 'Grocery_and_Gourmet_Food')]:
        if len(sys.argv) == 1 or key in sys.argv[1:]:
            evaluate(key, ds)
    print('COMPLETE')
