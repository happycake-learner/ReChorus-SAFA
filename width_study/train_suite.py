"""Train one seed of every reported method. Run separate seeds on separate GPUs."""
import argparse
from pathlib import Path
import torch
from train_filter import runner, FilterOnly, here, root
torch.set_num_threads(3)
parser=argparse.ArgumentParser()
parser.add_argument('seed',type=int,choices=[2024,2025,2026])
parser.add_argument('--only',nargs='+',help='Optional method names, e.g. SAFA SASRec_ce')
parser.add_argument('--force',action='store_true')
args=parser.parse_args()
runner.MODEL_REGISTRY['FilterOnly']=FilterOnly
seed=args.seed
for label in ['grocery','ml1m']:
    jobs={j[0].removeprefix(label+'_').removesuffix(f'_s{seed}'):j for j in runner.get_suite_jobs(label+'_main') if j[0].endswith(f'_s{seed}')}
    _,_,ds,cfg=jobs['SAFA']
    jobs['FilterOnly']=(f'{label}_FilterOnly_s{seed}','FilterOnly',ds,cfg.copy())
    if seed==2024:
        jobs['SAFA_NE']=next(j for j in runner.get_suite_jobs(label+'_ablation') if 'SAFA_NE_' in j[0])
    corpus=runner.load_corpus(ds)
    cache=runner.TensorSeqCache(corpus,50)
    for name in ['SAFA','FilterOnly','SAFAPlus','BSARec_ce','SASRec_bpr','SASRec_ce','SASRec_focal','NARM_ce','GRU4Rec_ce','GRU4Rec_bpr','SAFA_NE']:
        if name not in jobs or (args.only and name not in args.only): continue
        rid,model,ds,conf=jobs[name]
        target=here/'trained' if name=='FilterOnly' else root/'results'
        for key,folder in [('CKPT_DIR','checkpoints'),('LOGS_DIR','runs'),('RANKS_DIR','ranks')]:
            (target/folder).mkdir(parents=True,exist_ok=True)
            setattr(runner,key,str(target/folder))
        runner.run_single_experiment(rid,model,ds,corpus,cache,conf,force=args.force)
    del cache,corpus
print('COMPLETE',seed)
