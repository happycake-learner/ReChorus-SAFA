"""One controlled run. Only replace the low-pass operation in SAFA; identical training settings."""
import sys, os
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root/'scripts'))
import run_experiments as runner
from width_filter import set_mode

class FilterOnly(runner.SAFA):
    def __init__(self,args,corpus):
        super().__init__(args,corpus)
        set_mode(self,'both')

if __name__=='__main__':
    prefix,seed=sys.argv[1],int(sys.argv[2])
    assert prefix in ('ml1m','grocery') and seed in (2024,2025,2026)
    out=here/'trained'
    for key,folder in [('CKPT_DIR','checkpoints'),('LOGS_DIR','runs'),('RANKS_DIR','ranks')]:
        (out/folder).mkdir(parents=True, exist_ok=True)
        setattr(runner,key,str(out/folder))
    name,model,dataset,cfg=next(j for j in runner.get_suite_jobs(prefix+'_main') if j[0]==f'{prefix}_SAFA_s{seed}')
    corpus=runner.load_corpus(dataset)
    cache=runner.TensorSeqCache(corpus,50)
    runner.MODEL_REGISTRY['FilterOnly']=FilterOnly
    runner.run_single_experiment(f'{prefix}_FilterOnly_s{seed}','FilterOnly',dataset,corpus,cache,cfg,force='--force' in sys.argv)
