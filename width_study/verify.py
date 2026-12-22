"""Offline checks for all report tables. Run with Python (without -O) from any directory."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

if not __debug__:
    raise RuntimeError("Run without -O to enable assertions")
here = Path(__file__).resolve().parent
root = here.parent
paired = here / 'paired'
datasets = {'grocery': ('Grocery_and_Gourmet_Food', 14681, 13056, [16,24,32,40]),
            'ml1m': ('ML_1M_Seq', 6040, 978, [32,40])}
methods = ['GRU4Rec_bpr','SASRec_bpr','GRU4Rec_ce','NARM_ce','SASRec_ce',
           'SASRec_focal','BSARec_ce','SAFA','FilterOnly','SAFAPlus']
seeds = (2024,2025,2026)

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def ndcg(r, k=10):
    return (r <= k) / np.log2(1.0 + r)

def run():
    runs, comparisons, sensitivity, width, hashes = [], [], [], [], {}
    audit = read(paired / 'prefix_audit.json')
    val = pd.read_csv(paired / 'validation.csv').set_index('run')
    assert val.index.is_unique and len(val)==18
    for key,(ds,n,short,grid) in datasets.items():
        rec = audit[ds]
        for split, sha in rec['csv_sha256'].items():
            csv = root/'data'/ds/(split+'.csv')
            canonical = csv.read_bytes().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
            assert sha in {digest(csv),hashlib.sha256(canonical).hexdigest()}, (ds,split,'CSV mismatch')
        for split in ['dev','test']:
            a = rec[split]
            assert a['prefix_and_mask_matches']==a['n']==n and a['batch_maxima']=={'50':(n+511)//512}
        assert rec['test_items_eligible_as_negatives_in_dev']==n
        # Reader orders rows by user, time. One target per user in each evaluation split.
        dev,test = [pd.read_csv(root/'data'/ds/(s+'.csv'),sep='\t',usecols=['user_id','time'])
                    .sort_values(['user_id','time']).reset_index(drop=True) for s in ['dev','test']]
        assert (dev.user_id==test.user_id).all() and (dev.time<=test.time).all()
        tied = (dev.time==test.time).to_numpy()
        checks = pd.read_csv(paired/('checks_'+key+'.csv')).set_index('run')
        assert checks.index.is_unique and len(checks)==10 and not checks[['rank_mismatch','top10_mismatch']].to_numpy().any()
        ranks, configs = {}, {}
        for name in methods + ['SAFA_NE'] + (['paper'] if key=='ml1m' else []):
            home = here/'trained' if name=='FilterOnly' else root/'results'
            ranks[name] = []
            for seed in (seeds[:1] if name=='SAFA_NE' else seeds):
                rid = f'{key}_{name}_s{seed}'
                meta = read(home/'runs'/(rid+'.json'))
                c = meta['config']
                assert meta['run_id']==rid and meta['protocol']=='prefix-v1' and meta['dataset']==ds
                assert c['random_seed']==seed and c['history_max']==50 and c['eval_batch_size']==512
                configs[name,seed] = {k:v for k,v in c.items() if k not in ('loss_type','focal_tau')}
                h = meta['history']
                values = np.array([e['dev_NDCG@10'] for e in h])
                assert np.isfinite(values).all() and [e['epoch'] for e in h]==list(range(1,len(h)+1))
                best = int(np.argmax(values))+1
                assert best==meta['best_epoch'] and meta['dev']['NDCG@10']==max(values), rid
                assert len(h)==meta['epochs_run']==min(c['epoch'],best+c['early_stop']), rid
                assert all(i-1-np.argmax(values[:i])<c['early_stop'] for i in range(1,len(h))), rid
                r = np.load(home/'ranks'/(rid+'_full.npy'),allow_pickle=False)
                assert r.shape==(n,) and r.min()>=1
                ranks[name].append(r)
                path = home/'checkpoints'/(rid+'.pt')
                hashes[rid] = digest(path)
                if name in ['SAFA','SAFAPlus','FilterOnly','SAFA_NE']:
                    assert checks.loc[rid,'sha256']==hashes[rid]
                    assert abs(checks.loc[rid,'ndcg']-ndcg(r).mean())<1e-12
                    if name!='SAFA_NE':
                        v = val.loc[rid]
                        assert v.selected_epoch==best and v.n==n
                        assert abs(v.strict_dev-max(values))<1e-12 and v.strict_dev<=v.legacy_mask_dev+1e-12
                scores = {}
                for k in (1,5,10,20):
                    scores[f'HR@{k}'] = (r<=k).mean()
                    scores[f'NDCG@{k}'] = ndcg(r,k).mean()
                assert all(abs(scores[k]-v)<1e-12 for k,v in meta['test'].items()), rid
                runs.append(dict(dataset=key,method=name,seed=seed,best_epoch=best,dev=max(values),**scores))
            ranks[name] = np.stack(ranks[name])
        for seed in seeds:
            assert configs['SAFA',seed]==configs['FilterOnly',seed]
            assert configs['GRU4Rec_bpr',seed]==configs['GRU4Rec_ce',seed]
            assert configs['SASRec_bpr',seed]==configs['SASRec_ce',seed]==configs['SASRec_focal',seed]
        for m1,m2 in [('SAFA','BSARec_ce'),('FilterOnly','SAFA'),('SAFAPlus','SAFA'),
                      ('FilterOnly','BSARec_ce'),('SAFAPlus','BSARec_ce'),('SAFAPlus','FilterOnly')]:
            x,y = ranks[m1],ranks[m2]
            u,v = ndcg(x).mean(0),ndcg(y).mean(0)
            teststat = ttest_rel(u,v)
            ci = teststat.confidence_interval()
            comparisons.append(dict(dataset=key,model=m1,reference=m2,delta=(u-v).mean(),
                                    p=teststat.pvalue,lower=ci.low,upper=ci.high,
                                    **{f'delta_{s}':d for s,d in zip(seeds,(ndcg(x)-ndcg(y)).mean(1))}))
            for flag,mask in [('equal_time',tied),('later_time',~tied)]:
                sensitivity.append(dict(dataset=key,model=m1,reference=m2,group=flag,n=int(mask.sum()),
                                        delta=(u-v)[mask].mean(),p=ttest_rel(u[mask],v[mask]).pvalue))
        df = pd.read_csv(paired/('width_'+key+'.csv'))
        modes = ['base','relative','center','smooth','both','kernel','trained','plus']
        expected = {(s,w,m) for s in seeds for w in [0]+grid for m in modes+(['no_fft'] if s==2024 else [])}
        assert len(df)==len(expected) and set(zip(df.seed,df.width,df.method))==expected
        assert (df.dataset==key).all() and (df.n==short).all()
        for p in ['', 'vs_base_']:
            assert np.allclose(df[p+'flip_pct'],100*df[p+'flips']/df.n)
            assert (df[p+'replacements']+1e-12>=df[p+'changed_set']/df.n).all()
        k = df[df.method=='kernel']
        b = read(paired/('boundary_'+key+'.json'))
        assert k.vs_base_changed_set.sum()==len(b) and k.vs_base_max.max()<0.001
        width.append(df)
    assert len(runs)==len(hashes)==65
    df = pd.concat(width)
    kernel = df[df.method=='kernel']
    assert kernel.n.sum()==204642
    assert all(e['max_error']<1e-12 and e['num_widths']==50 for e in read(here/'kernel_test.json')['tests'])
    timing = pd.read_csv(paired/'inference.csv')
    assert len(timing)==648 and (timing.ms>0).all()
    assert set(zip(timing.dataset,timing.seed,timing.batch,timing.method,timing.repeat))=={
        (d,s,b,m,t) for d in datasets for s in seeds for b in (1,32,128,512)
        for m in ['pad50','dynamic','kernel'] for t in range(9)}
    stats = pd.DataFrame(comparisons)
    # Holm step-down correction over the 12 comparisons of NDCG@10.
    idx = stats.p.argsort().to_numpy()
    stats.loc[idx,'p_holm'] = np.minimum(1,np.maximum.accumulate(stats.p.to_numpy()[idx]*np.arange(len(idx),0,-1)))
    out = here/'summary'
    out.mkdir(exist_ok=True)
    pd.DataFrame(runs).to_csv(out/'scores.csv',index=False)
    stats.to_csv(out/'paired_ndcg.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(out/'timestamps.csv',index=False)
    timing.groupby(['dataset','batch','method'])[['ms','users_per_s','temp_mib','model_mib']].median().to_csv(out/'timing.csv')
    df.groupby(['dataset','width','method'])[['flip_pct','vs_base_flip_pct','replacements','vs_base_replacements']].agg(['mean','std']).to_csv(out/'widths.csv')
    (out/'checkpoint_sha256.json').write_text(json.dumps(hashes,indent=2,sort_keys=True)+'\n',encoding='utf8')
    print('Verified: 65 runs, 20 reloaded checkpoints, 18 validation comparisons, 200 width rows, 648 timing records.')
    print('Reference kernel vs SAFA-50: pairs, first changes, top-ten set changes:',
          kernel.n.sum(),kernel.vs_base_flips.sum(),kernel.vs_base_changed_set.sum())
    print('Tables saved to',out)

if __name__=='__main__':
    run()
