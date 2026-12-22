"""Compare validation curves on shared epochs. Never import this script during training."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
here = Path(__file__).resolve().parent
legacy = json.loads((here/'legacy_validation.json').read_text())
rows = []
for rid, old in legacy.items():
    home = here/'trained' if '_FilterOnly_' in rid else here.parent/'results'
    new = json.loads((home/'runs'/(rid+'.json')).read_text())
    assert new['protocol']=='prefix-v1' and new['config']==old['config'], rid
    h = new['history']
    n = min(len(h),len(old['dev']))
    err = max(abs(a['loss']-b) for a,b in zip(h,old['loss']))
    d = np.array([e['dev_NDCG@10'] for e in h[:n]])
    l = np.array(old['dev'][:n])
    rows.append(dict(run=rid,shared_epochs=n,max_loss_diff=err,
                     old_best_shared=int(l.argmax()+1),new_best_shared=int(d.argmax()+1),
                     old_best=old['best_epoch'],new_best=new['best_epoch'],
                     shared_mean_old_minus_new=float((l-d).mean())))
table = pd.DataFrame(rows)
(here/'summary').mkdir(exist_ok=True)
table.to_csv(here/'summary'/'epoch_comparison.csv',index=False)
print('Runs, changed selected epoch (full histories / common epochs):',len(rows),
      (table.old_best!=table.new_best).sum(),(table.old_best_shared!=table.new_best_shared).sum())
print('Max difference in shared training loss:',table.max_loss_diff.max())
