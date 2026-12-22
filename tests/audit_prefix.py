"""Check every evaluation row against the CSV splits, independently of the history cache."""
import sys, json, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_experiments as run

root=Path(__file__).resolve().parents[1]
dest=root/'width_study'/'paired'
dest.mkdir(exist_ok=True)
summary={}
for ds in ['Grocery_and_Gourmet_Food','ML_1M_Seq']:
    c=run.load_corpus(ds)
    cache=run.TensorSeqCache(c,50)
    train,dev,test=[c.data_df[ph] for ph in ['train','dev','test']]
    assert dev.user_id.is_unique and test.user_id.is_unique
    assert not c.all_df.duplicated(['user_id','item_id']).any()
    tr=train.groupby('user_id').item_id.agg(list).to_dict()
    dv=dict(zip(dev.user_id,dev.item_id))
    te=dict(zip(test.user_id,test.item_id))
    assert set(tr)==set(dv)==set(te)
    rec={'csv_sha256':{k:hashlib.sha256((root/'data'/ds/(k+'.csv')).read_bytes()).hexdigest() for k in ['train','dev','test']}}
    for ph in ('dev','test'):
        a=cache.splits[ph]
        rows,cols=a['mask_rows'],a['mask_cols']
        offsets=np.r_[0,np.bincount(rows,minlength=a['n']).cumsum()]
        hist=a['history_items'].numpy()
        count=0
        for i,uid in enumerate(a['user_id'].tolist()):
            prefix=tr[uid]+([dv[uid]] if ph=='test' else [])
            gt=(te if ph=='test' else dv)[uid]
            banned=set(cols[offsets[i]:offsets[i+1]])
            assert banned==set(prefix)|{gt}
            assert a['target_item'][i].item()==gt and hist[i][hist[i]>0].tolist()==prefix[-50:]
            if ph=='dev':
                assert te[uid] not in banned
                count+=1
        rec[ph]={'n':a['n'],'prefix_and_mask_matches':a['n'],'batch_maxima':dict(Counter(int(t.max()) for t in a['lengths'].split(512)))}
        if ph=='dev':rec['test_items_eligible_as_negatives_in_dev']=count
    summary[ds]=rec
    print(ds,rec,flush=True)
(dest/'prefix_audit.json').write_text(json.dumps(summary,indent=2))
