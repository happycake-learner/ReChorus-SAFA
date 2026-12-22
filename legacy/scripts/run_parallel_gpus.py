# -*- coding: UTF-8 -*-
"""
Multi-GPU Parallel Experiment Dispatcher (LPT scheduling, zero race conditions).
Assigns each worker strictly to one physical GPU via CUDA_VISIBLE_DEVICES,
pre-builds SeqReader caches once before launching workers, and isolates per-run logs.
"""

import os
import sys
import time
import queue
import threading
import subprocess
import argparse

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, 'scripts')
sys.path.insert(0, SCRIPTS_DIR)

from run_experiments import get_suite_jobs, load_corpus, LOGS_DIR, RESULTS_DIR

WORKER_LOG_DIR = os.path.join(RESULTS_DIR, 'worker_logs')
os.makedirs(WORKER_LOG_DIR, exist_ok=True)


def estimate_weight(run_id: str, model_name: str, dataset: str) -> int:
    """Heuristic runtime weight for Longest-Processing-Time-First (LPT) scheduling."""
    base = 100 if dataset == 'ML_1M_Seq' else 15
    mult = {
        'SAFAPlus': 5,
        'SAFA': 4,
        'BSARec': 3,
        'SASRec': 2,
        'NARM': 2,
        'GRU4Rec': 1,
    }.get(model_name, 2)
    return base * mult


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', type=str, required=True, help='Comma-separated idle physical GPU IDs, e.g. 0,2,3')
    parser.add_argument('--suites', type=str, required=True,
                        help='Comma-separated suites: grocery_main,grocery_ablation,grocery_sens,ml1m_main,ml1m_ablation')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    gpu_ids = [g.strip() for g in args.gpus.split(',') if g.strip() != '']
    suites = [s.strip() for s in args.suites.split(',') if s.strip() != '']

    # Collect unique jobs preserving (suite, run_id, model_name, dataset)
    seen = set()
    all_jobs = []
    datasets_needed = set()
    for suite in suites:
        for run_id, model_name, dataset, cfg in get_suite_jobs(suite):
            if run_id in seen:
                continue
            seen.add(run_id)
            out_json = os.path.join(LOGS_DIR, f'{run_id}.json')
            if os.path.exists(out_json) and not args.force:
                continue
            all_jobs.append((estimate_weight(run_id, model_name, dataset), suite, run_id, model_name, dataset))
            datasets_needed.add(dataset)

    # Pre-build SeqReader.pkl once sequentially to avoid any concurrent pickle writes
    for ds in sorted(datasets_needed):
        print(f'[Pre-cache] Ensuring SeqReader.pkl for {ds}...', flush=True)
        load_corpus(ds)

    # Sort descending by estimated runtime (LPT scheduling minimizes multi-GPU makespan)
    all_jobs.sort(key=lambda x: (-x[0], x[2]))
    total = len(all_jobs)
    print(f'[Dispatcher] Queued {total} pending jobs across GPUs {gpu_ids} (LPT order)', flush=True)
    if total == 0:
        print('[Dispatcher] Nothing to run; all jobs already complete!', flush=True)
        return

    job_q = queue.Queue()
    for item in all_jobs:
        job_q.put(item)

    lock = threading.Lock()
    stats = {'done': 0, 'failed': 0}
    t_start = time.perf_counter()

    def worker(gpu_id: str):
        while True:
            try:
                _, suite, run_id, model_name, dataset = job_q.get_nowait()
            except queue.Empty:
                return
            log_path = os.path.join(WORKER_LOG_DIR, f'{run_id}.log')
            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
            env['PYTHONUNBUFFERED'] = '1'
            cmd = [
                sys.executable,
                os.path.join(SCRIPTS_DIR, 'run_experiments.py'),
                '--suite', suite,
                '--only', run_id,
            ]
            if args.force:
                cmd.append('--force')
            t0 = time.perf_counter()
            with lock:
                print(f'[GPU {gpu_id}] START {run_id} ({model_name} / {dataset})', flush=True)
            with open(log_path, 'w', encoding='utf-8') as lf:
                proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            dt = time.perf_counter() - t0
            with lock:
                if proc.returncode == 0:
                    stats['done'] += 1
                    status = 'OK'
                else:
                    stats['failed'] += 1
                    status = f'FAIL(rc={proc.returncode})'
                elapsed = (time.perf_counter() - t_start) / 60.0
                print(f'[GPU {gpu_id}] {status:10s} {run_id} [{dt:.1f}s] | '
                      f'Progress: {stats["done"] + stats["failed"]}/{total} '
                      f'(ok={stats["done"]}, fail={stats["failed"]}, wall={elapsed:.1f}m)', flush=True)
            job_q.task_done()

    threads = [threading.Thread(target=worker, args=(g,), daemon=False) for g in gpu_ids]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    total_min = (time.perf_counter() - t_start) / 60.0
    print(f'[Dispatcher] ALL DONE in {total_min:.2f} min (ok={stats["done"]}, failed={stats["failed"]})', flush=True)
    if stats['failed'] > 0:
        sys.exit(1)


if __name__ == '__main__':
    main()
