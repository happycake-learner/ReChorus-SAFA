"""Timed FP32 recommendation from CPU histories to CPU top-10 IDs, with a resident model."""
import copy
import gc
import json
import time
import platform
import numpy as np
import pandas as pd
import torch
from train_filter import runner, here, root
from width_filter import set_mode

torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
assert torch.cuda.is_available()
dest=here/'paired'
dest.mkdir(exist_ok=True)

@torch.inference_mode()
def predict(model,seq,lens):
    x=seq.to('cuda')
    l=lens.to('cuda')
    v=model.encode_sequence(x,l)[0]
    scores=v@model.i_embeddings.weight.T
    scores.scatter_(1,x,-torch.inf)
    scores[:,0]=-torch.inf
    return scores.topk(10,dim=1).indices.cpu()

def run():
    rows=[]
    names=['pad50','dynamic','kernel']
    for prefix,ds,w in [('grocery','Grocery_and_Gourmet_Food',16),('ml1m','ML_1M_Seq',32)]:
        corpus=runner.load_corpus(ds)
        cache=runner.TensorSeqCache(corpus,50)
        sp=cache.splits['test']
        ix=torch.where(sp['lengths']<=w)[0]
        ix=ix[torch.randperm(len(ix),generator=torch.Generator().manual_seed(2024))]
        for seed in [2024,2025,2026]:
            name=f'{prefix}_SAFA_s{seed}'
            cfg=json.loads((root/'results/runs'/(name+'.json')).read_text())
            assert cfg['protocol']=='prefix-v1'
            args=runner.build_args(runner.SAFA,cfg['config'])
            model=runner.SAFA(args,corpus).cuda().eval()
            model.load_state_dict(torch.load(root/'results/checkpoints'/(name+'.pt'),weights_only=True,map_location='cuda'))
            kernel=set_mode(copy.deepcopy(model),'kernel')
            for bs in [1,32,128,512]:
                ids=ix[:bs]
                lens=sp['lengths'][ids].contiguous()
                inputs=sp['history_items'][ids].contiguous()
                short=inputs[:,:w].contiguous()
                jobs=[(model,inputs,lens),(model,short,lens),(kernel,short,lens)]
                for job in jobs:
                    for _ in range(12):predict(*job)
                for rep in range(9):
                    # Rotate the order. Every measured call includes both transfers and top-k.
                    for offset in range(3):
                        j=(rep+offset+seed)%3
                        job=jobs[j]
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        resident=torch.cuda.memory_allocated()
                        start=time.perf_counter()
                        for _ in range(10):predict(*job)
                        torch.cuda.synchronize()
                        ms=(time.perf_counter()-start)*100
                        peak=(torch.cuda.max_memory_allocated()-resident)/2**20
                        model_size=sum(x.numel()*x.element_size() for x in list(job[0].parameters())+list(job[0].buffers()))/2**20
                        rows.append(dict(dataset=prefix,seed=seed,batch=bs,method=names[j],width=job[1].shape[1],repeat=rep,
                                          ms=ms,users_per_s=1000*bs/ms,temp_mib=peak,model_mib=model_size))
                print(prefix,seed,bs,flush=True)
                pd.DataFrame(rows).to_csv(dest/'inference.csv',index=False)
            del jobs,job,model,kernel
        del corpus,cache,sp
        gc.collect()
    print(pd.DataFrame(rows).groupby(['dataset','batch','method'])[['ms','users_per_s','temp_mib']].median().round(4).to_string())
    (dest/'platform.json').write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,python=platform.python_version(),warmup=12,repeats=9,calls_per_repeat=10,fp32=True),indent=2))
    print('COMPLETE')
if __name__=='__main__':run()
