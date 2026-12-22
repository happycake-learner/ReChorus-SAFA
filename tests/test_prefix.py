"""Only past events may be removed from the catalog besides the target duplicate."""
import sys
from types import SimpleNamespace
from pathlib import Path
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_experiments import TensorSeqCache, eval_predictions_with_ranks

def test_masks():
    for future in (4,5):
        c=SimpleNamespace(n_items=6,dataset='toy',user_his={1:[(1,0),(2,1),(3,2),(future,3)]})
        c.data_df={p:pd.DataFrame({'user_id':[1],'item_id':[v],'position':[i]})
                   for i,(p,v) in enumerate(zip(['train','dev','test'],[2,3,future]),1)}
        splits=TensorSeqCache(c,1).splits
        for name,expected in [('dev',{1,2,3}),('test',{1,2,3,future})]:
            a=splits[name]
            assert set(a['mask_cols'])==expected and set(a['mask_rows'])=={0}
            assert a['history_items'][0,0].item()==(2 if name=='dev' else 3)
        pred=np.array([[.6,.8,.3,.6,.9,.1]])
        pred[0,splits['dev']['mask_cols']]=-np.inf
        assert eval_predictions_with_ranks(pred)[1][0]==2
    print('PASS: dev masks invariant to test target; full prefix masked even when truncated.')
if __name__=='__main__':test_masks()
