"""After training only: audit how the old candidate mask scores fixed strict checkpoints.
No test labels are used to choose epochs. The counterfactual is diagnostic only.
"""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
import torch
from train_filter import runner, root, here
from width_filter import set_mode
torch.set_num_threads(3)
dest=here/'paired'
dest.mkdir(exist_ok=True)
rows=[]
for prefix,ds in [('grocery','Grocery_and_Gourmet_Food'),('ml1m','ML_1M_Seq')]:
    c=runner.load_corpus(ds)
    cache=runner.TensorSeqCache(c,50)
    test=c.data_df['test'].set_index('user_id')['item_id']
    future=test.loc[cache.splits['dev']['user_id'].numpy()].to_numpy()
    for name in ['SAFA','SAFAPlus','FilterOnly']:
        folder=here/'trained' if name=='FilterOnly' else root/'results'
        for seed in [2024,2025,2026]:
            run=f'{prefix}_{name}_s{seed}'
            meta=json.loads((folder/'runs'/(run+'.json')).read_text())
            assert meta['protocol']=='prefix-v1'
            cls=runner.SAFAPlus if name=='SAFAPlus' else runner.SAFA
            args=runner.build_args(cls,{**meta['config'],'test_all':1})
            model=cls(args,c).to(args.device)
            model.load_state_dict(torch.load(folder/'checkpoints'/(run+'.pt'),map_location=args.device,weights_only=True))
            if name=='FilterOnly':set_mode(model,'both')
            pred=runner.predict_full_fast(model,cache,'dev',512)
            assert np.isfinite(pred[np.arange(len(future)),future]).all()
            strict,rank=runner.eval_predictions_with_ranks(pred)
            assert abs(strict['NDCG@10']-meta['dev']['NDCG@10'])<1e-10
            pred[np.arange(len(future)),future]=-np.inf
            old,old_rank=runner.eval_predictions_with_ranks(pred)
            assert ((rank-old_rank>=0)&(rank-old_rank<=1)).all()
            rows.append(dict(run=run,n=len(rank),strict_dev=strict['NDCG@10'],legacy_mask_dev=old['NDCG@10'],
                             ranks_changed=int((rank!=old_rank).sum()),hits_changed=int(((rank<=10)!=(old_rank<=10)).sum()),
                             selected_epoch=meta['best_epoch']))
            print(rows[-1],flush=True)
            del model,pred
    del c,cache
pd.DataFrame(rows).to_csv(dest/'validation.csv',index=False)
print('COMPLETE')
