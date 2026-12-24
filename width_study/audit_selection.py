"""After training only: audit how the legacy validation candidate mask scores fixed strict checkpoints.
No test labels are ever used to choose epochs. Diagnostic counterfactual only.
"""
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

torch.set_num_threads(3)
dest = here / 'paired'
dest.mkdir(exist_ok=True)

rows = []
for prefix, ds in [('grocery', 'Grocery_and_Gourmet_Food'), ('ml1m', 'ML_1M_Seq')]:
    c = runner.load_corpus(ds)
    cache = runner.TensorSeqCache(c, 50)
    test = c.data_df['test'].set_index('user_id')['item_id']
    future = test.loc[cache.splits['dev']['user_id'].numpy()].to_numpy()
    for name, cls in [('SAFA', runner.SAFA), ('SAFA_CSL', runner.SAFAPlus), ('SAFAPlus', runner.SAFAPlus)]:
        for seed in [2024, 2025, 2026]:
            run_id = f'{prefix}_{name}_s{seed}'
            meta = json.loads((root / 'results/runs' / f'{run_id}.json').read_text())
            assert meta['protocol'] == 'prefix-v1'
            args = runner.build_args(cls, {**meta['config'], 'test_all': 1})
            model = cls(args, c).to(args.device)
            model.load_state_dict(torch.load(root / 'results/checkpoints' / f'{run_id}.pt', map_location=args.device, weights_only=True))
            pred = runner.predict_full_fast(model, cache, 'dev', 512)
            assert np.isfinite(pred[np.arange(len(future)), future]).all()
            strict, rank = runner.eval_predictions_with_ranks(pred)
            assert abs(strict['NDCG@10'] - meta['dev']['NDCG@10']) < 1e-10
            pred[np.arange(len(future)), future] = -np.inf
            old, old_rank = runner.eval_predictions_with_ranks(pred)
            assert ((rank - old_rank >= 0) & (rank - old_rank <= 1)).all()
            rows.append(dict(
                run=run_id, n=len(rank),
                strict_dev=strict['NDCG@10'], legacy_mask_dev=old['NDCG@10'],
                ranks_changed=int((rank != old_rank).sum()),
                hits_changed=int(((rank <= 10) != (old_rank <= 10)).sum()),
                selected_epoch=meta['best_epoch'],
            ))
            print(rows[-1], flush=True)
            del model, pred
    del c, cache
pd.DataFrame(rows).to_csv(dest / 'validation.csv', index=False)
print('COMPLETE')
