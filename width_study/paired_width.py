"""Fixed-grid and exact-length tests on short histories. Width 0 denotes a tight, unpadded input."""
import sys, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from train_filter import runner, here, root
from width_filter import set_mode

torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.set_num_threads(3)
dest=here/'paired'
dest.mkdir(exist_ok=True)

def diff(u,v):
    same=(u[:,:,None]==v[:,None,:]).any(2).sum(1)
    flipped=(u[:,0]!=v[:,0])
    return dict(flips=int(flipped.sum()),flip_pct=100*flipped.double().mean().item(),
                replacements=(10-same).double().mean().item(),changed_set=int((same<10).sum()))

def ndcg(r):return float(np.mean((r<=10)/np.log2(1.+r)))

@torch.inference_mode()
def infer(model,sp,ix,width):
    lengths=sp['lengths'][ix]
    top=torch.empty(len(ix),11,dtype=torch.long)
    scores11=torch.empty(len(ix),11)
    ranks=torch.empty(len(ix),dtype=torch.long)
    vecs=torch.empty(len(ix),model.emb_size)
    for n in ([width] if width else torch.unique(lengths).tolist()):
        indices=torch.arange(len(ix)) if width else torch.where(lengths==n)[0]
        for where in indices.split(256):
            ids=ix[where]
            assert lengths[where].max()<=n
            items=sp['history_items'][ids,:n].to(model.device)
            lens=lengths[where].to(model.device)
            target=sp['target_item'][ids].to(model.device)
            vec=model.encode_sequence(items,lens)[0]
            scores=vec@model.i_embeddings.weight.T
            # All prior interactions fit, so the seen set is exactly the nonzero input.
            scores.scatter_(1,items,-torch.inf)
            scores[:,0]=-torch.inf
            gt=scores.gather(1,target[:,None])
            assert torch.isfinite(gt).all()
            val,idx=torch.topk(scores,11,dim=1)
            top[where]=idx.cpu()
            scores11[where]=val.cpu()
            ranks[where]=(scores>=gt).sum(1).cpu()
            vecs[where]=vec.cpu()
    return top,ranks.numpy(),vecs,scores11

def evaluate(key,ds):
    rows,checks,boundaries=[],[],[]
    corpus=runner.load_corpus(ds)
    cache=runner.TensorSeqCache(corpus,50)
    sp=cache.splits['test']
    widths=[16,24,32,40] if key=='grocery' else [32,40]
    ix=torch.where(sp['lengths']<=widths[0])[0]
    assert len(ix)==(13056 if key=='grocery' else 978)
    for seed in [2024,2025,2026]:
        modes=['base','relative','center','smooth','both','kernel','trained','plus']
        if seed==2024:modes+=['no_fft']
        for mode in modes:
            name={'plus':'SAFAPlus','no_fft':'SAFA_NE','trained':'FilterOnly'}.get(mode,'SAFA')
            run=f'{key}_{name}_s{seed}'
            home=here/'trained' if mode=='trained' else root/'results'
            meta=json.loads((home/'runs'/(run+'.json')).read_text())
            assert meta['protocol']=='prefix-v1'
            cls=runner.SAFAPlus if mode=='plus' else runner.SAFA
            args=runner.build_args(cls,dict(**meta['config'],test_all=1))
            path=home/'checkpoints'/(run+'.pt')
            model=cls(args,corpus).to(args.device)
            model.load_state_dict(torch.load(path,weights_only=True,map_location=args.device))
            if mode not in ('base','plus','no_fft'):set_mode(model,'both' if mode=='trained' else mode)
            model.eval()
            if mode in ('base','plus','no_fft','trained'):
                pred=runner.predict_full_fast(model,cache,'test',512)
                _,rr=runner.eval_predictions_with_ranks(pred)
                del pred
                target=np.load(home/'ranks'/(run+'_full.npy'))
                checks.append(dict(run=run,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),ndcg=ndcg(rr),archived=ndcg(target),
                                   rank_mismatch=int((rr!=target).sum()),top10_mismatch=int(((rr<=10)!=(target<=10)).sum())))
                print(checks[-1],flush=True)
            ref,rr,rv,rs=infer(model,sp,ix,50)
            if mode=='base':orig,orv,ors=ref,rv,rs
            for w in widths+[0]:
                u,r,v,vals=infer(model,sp,ix,w)
                row=dict(dataset=key,seed=seed,method=mode,n=len(ix),width=w,ndcg=ndcg(r),ndcg50=ndcg(rr),
                         **diff(u[:,:10],ref[:,:10]),max_repr_diff=(v-rv).abs().max().item(),vs_base_max=(v-orv).abs().max().item(),
                         **{'vs_base_'+k:z for k,z in diff(u[:,:10],orig[:,:10]).items()})
                rows.append(row)
                if mode=='kernel':
                    assert row['vs_base_max']<0.001
                    changes=(u[:,:10].sort().values!=orig[:,:10].sort().values).any(1)
                    for j in torch.where(changes)[0].tolist():
                        boundaries.append(dict(dataset=key,seed=seed,width=w,test_row=int(ix[j]),
                            ref_items=orig[j,8:].tolist(),new_items=u[j,8:].tolist(),ref_scores=ors[j,8:].tolist(),new_scores=vals[j,8:].tolist()))
            print(run,mode,'exact',rows[-1]['flips'],flush=True)
    pd.DataFrame(rows).to_csv(dest/('width_'+key+'.csv'),index=False)
    pd.DataFrame(checks).to_csv(dest/('checks_'+key+'.csv'),index=False)
    (dest/('boundary_'+key+'.json')).write_text(json.dumps(boundaries,indent=2))
if __name__=='__main__':
    for key,ds in [('ml1m','ML_1M_Seq'),('grocery','Grocery_and_Gourmet_Food')]:
        if len(sys.argv)==1 or key in sys.argv[1:]:evaluate(key,ds)
    print('COMPLETE')
