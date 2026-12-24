"""Reproduce ML-1M with the optimizer and training hyperparameters reported in SAFA Table III & p. 4634,
trained to full validation convergence (epoch=60, early_stop=8) under protocol prefix-v1.
"""
import argparse
import sys
from pathlib import Path
import torch

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(root / 'scripts'))
import run_experiments as runner

torch.set_num_threads(3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('seed', type=int, choices=[2024, 2025, 2026])
    parser.add_argument('--force', action='store_true')
    a = parser.parse_args()

    name, model, ds, cfg = next(
        j for j in runner.get_suite_jobs('ml1m_main') if j[0] == f'ml1m_SAFA_s{a.seed}'
    )
    cfg = dict(cfg)
    cfg.update(batch_size=256, dropout=0.5, emb_dropout=0.5, lr=0.001, adam_beta2=0.99, epoch=60, early_stop=8)
    corpus = runner.load_corpus(ds)
    cache = runner.TensorSeqCache(corpus, 50)
    runner.run_single_experiment(f'ml1m_paper_s{a.seed}', model, ds, corpus, cache, cfg, force=a.force)
    print('COMPLETE_PAPER', a.seed, flush=True)


if __name__ == '__main__':
    main()
