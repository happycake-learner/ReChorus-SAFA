"""Train converged main and ablation suites for a given dataset/seed/subset."""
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
    parser.add_argument('--datasets', nargs='+', choices=['grocery', 'ml1m'], default=['grocery', 'ml1m'])
    parser.add_argument('--suite', choices=['main', 'ablation', 'all'], default='all')
    parser.add_argument('--only', nargs='+', help='Optional method names, e.g. SAFA SAFAPlus')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    seed = args.seed
    suites = ['main', 'ablation'] if args.suite == 'all' else [args.suite]

    for label in args.datasets:
        jobs = []
        for st in suites:
            for j in runner.get_suite_jobs(f'{label}_{st}'):
                if j[0].endswith(f'_s{seed}'):
                    method = j[0].removeprefix(f'{label}_').removesuffix(f'_s{seed}')
                    if not args.only or method in args.only:
                        jobs.append(j)
        if not jobs:
            continue
        ds = jobs[0][2]
        corpus = runner.load_corpus(ds)
        cache = runner.TensorSeqCache(corpus, 50)
        for rid, model_name, dataset, conf in jobs:
            runner.run_single_experiment(rid, model_name, dataset, corpus, cache, conf, force=args.force)
        del cache, corpus
    print('COMPLETE', seed, args.datasets, args.suite, args.only or 'ALL', flush=True)


if __name__ == '__main__':
    main()
