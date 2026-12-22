"""Use the ML-1M optimizer and training hyperparameters reported in SAFA, Table III and p. 4634.
Retain our architecture, masks, 14-epoch budget and validation protocol for direct comparison.
"""
import sys, argparse
from train_filter import runner
import torch
torch.set_num_threads(2)
parser=argparse.ArgumentParser()
parser.add_argument('seed',type=int,choices=[2024,2025,2026])
parser.add_argument('--force',action='store_true')
a=parser.parse_args()
name,model,ds,cfg=next(j for j in runner.get_suite_jobs('ml1m_main') if j[0]==f'ml1m_SAFA_s{a.seed}')
cfg.update(batch_size=256,dropout=0.5,emb_dropout=0.5,lr=0.001,adam_beta2=0.99)
corpus=runner.load_corpus(ds)
cache=runner.TensorSeqCache(corpus,50)
runner.run_single_experiment(f'ml1m_paper_s{a.seed}',model,ds,corpus,cache,cfg,force=a.force)
print('COMPLETE',a.seed)
