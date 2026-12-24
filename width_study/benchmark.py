"""End-to-end FP32 inference benchmark (4 paths: pad50, dynamic, local_fft, kernel)
and isolated GPU spectral-operator micro-benchmark (local_fft vs kernel_full vs kernel_last vs csl100).
"""
import copy
import gc
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(root / 'scripts'))
sys.path.insert(0, str(root / 'src'))
import run_experiments as runner
from width_filter import build_reference_kernel, clone_with_mode

torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
assert torch.cuda.is_available()

dest = here / 'paired'
dest.mkdir(exist_ok=True)


def sample_gpu_state():
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu,clocks.sm,power.draw',
             '--format=csv,noheader,nounits'],
            text=True, timeout=5
        )
        return [line.strip() for line in out.strip().splitlines()]
    except Exception:
        return []


@torch.inference_mode()
def predict(model, seq, lens):
    x = seq.to('cuda')
    l = lens.to('cuda')
    v = model.encode_sequence(x, l)[0]
    scores = v @ model.i_embeddings.weight.T
    scores.scatter_(1, x, -torch.inf)
    scores[:, 0] = -torch.inf
    return scores.topk(10, dim=1).indices.cpu()


@torch.inference_mode()
def run_operator_microbench():
    """Isolated GPU micro-benchmark of the spectral low-pass operator only (no entmax/FFN)."""
    rows = []
    B, D = 512, 64
    # Part A: Fixed reference N=50, varying short width L in [8, 16, 32, 50]
    N = 50
    K50 = build_reference_kernel(N, 7).float().cuda()
    for L in [8, 16, 32, 50]:
        x = torch.randn(B, L, D, device='cuda', dtype=torch.float32)
        last_idx = torch.randint(0, L, (B,), device='cuda')
        K_sub = K50[:L, :L].contiguous()
        u100 = torch.linspace(0.0, 1.0, 51, device='cuda', dtype=torch.float32)
        lp100 = torch.sigmoid(12.0 * (0.26 - u100)).view(1, -1, 1)

        def op_local_fft():
            z = torch.fft.rfft(x, n=N, dim=1, norm='ortho')
            z[:, 7:, :] = 0
            return torch.fft.irfft(z, n=N, dim=1, norm='ortho')[:, :L, :]

        def op_kernel_full():
            return K_sub @ x

        def op_kernel_last():
            return torch.bmm(K50[last_idx, :L].unsqueeze(1), x).squeeze(1)

        def op_csl100():
            z = torch.fft.rfft(x, n=2 * N, dim=1, norm='ortho')
            return torch.fft.irfft(z * lp100, n=2 * N, dim=1, norm='ortho')[:, :L, :]

        ops = [
            ('local_fft_n50', op_local_fft),
            ('kernel_full', op_kernel_full),
            ('kernel_last_row', op_kernel_last),
            ('csl_linear_n100', op_csl100),
        ]
        for op_name, fn in ops:
            for _ in range(20):
                fn()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base_mem = torch.cuda.memory_allocated()
            times = []
            for _ in range(15):
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                for _ in range(50):
                    fn()
                ev1.record()
                torch.cuda.synchronize()
                times.append(ev0.elapsed_time(ev1) / 50.0)
            peak_mib = (torch.cuda.max_memory_allocated() - base_mem) / (2 ** 20)
            rows.append(dict(regime='fixed_N50', N=N, L=L, B=B, D=D, op=op_name,
                             gpu_ms=float(np.median(times)), temp_mib=float(peak_mib)))

    # Part B: Scaling check L = N in [50, 128, 256, 512] (quadratic kernel vs O(N log N) FFT)
    for N_scale in [50, 128, 256, 512]:
        x = torch.randn(B, N_scale, D, device='cuda', dtype=torch.float32)
        Ks = build_reference_kernel(N_scale, 7).float().cuda().contiguous()
        last_idx = torch.randint(0, N_scale, (B,), device='cuda')

        def op_fft_scale():
            z = torch.fft.rfft(x, n=N_scale, dim=1, norm='ortho')
            z[:, 7:, :] = 0
            return torch.fft.irfft(z, n=N_scale, dim=1, norm='ortho')

        def op_kern_scale():
            return Ks @ x

        def op_kern_last_scale():
            return torch.bmm(Ks[last_idx, :].unsqueeze(1), x).squeeze(1)

        for op_name, fn in [('local_fft', op_fft_scale), ('kernel_full', op_kern_scale), ('kernel_last_row', op_kern_last_scale)]:
            for _ in range(15):
                fn()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base_mem = torch.cuda.memory_allocated()
            times = []
            for _ in range(15):
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                for _ in range(30):
                    fn()
                ev1.record()
                torch.cuda.synchronize()
                times.append(ev0.elapsed_time(ev1) / 30.0)
            peak_mib = (torch.cuda.max_memory_allocated() - base_mem) / (2 ** 20)
            rows.append(dict(regime='scaling_L_eq_N', N=N_scale, L=N_scale, B=B, D=D, op=op_name,
                             gpu_ms=float(np.median(times)), temp_mib=float(peak_mib)))

    df = pd.DataFrame(rows)
    df.to_csv(dest / 'operator_bench.csv', index=False)
    print('=== Operator Micro-Benchmark ===')
    print(df.round(4).to_string(index=False))


def run():
    run_operator_microbench()
    rows = []
    gpu_samples = []
    names = ['pad50', 'dynamic', 'local_fft', 'kernel']
    for prefix, ds, w in [('grocery', 'Grocery_and_Gourmet_Food', 16), ('ml1m', 'ML_1M_Seq', 32)]:
        corpus = runner.load_corpus(ds)
        cache = runner.TensorSeqCache(corpus, 50)
        sp = cache.splits['test']
        ix = torch.where(sp['lengths'] <= w)[0]
        ix = ix[torch.randperm(len(ix), generator=torch.Generator().manual_seed(2024))]
        for seed in [2024, 2025, 2026]:
            name = f'{prefix}_SAFA_s{seed}'
            cfg = json.loads((root / 'results/runs' / f'{name}.json').read_text())
            assert cfg['protocol'] == 'prefix-v1'
            args = runner.build_args(runner.SAFA, cfg['config'])
            model = runner.SAFA(args, corpus).cuda().eval()
            model.load_state_dict(torch.load(root / 'results/checkpoints' / f'{name}.pt', weights_only=True, map_location='cuda'))
            m_local = clone_with_mode(model, 'local_fft', N=50)
            m_kernel = clone_with_mode(model, 'kernel', N=50)
            for bs in [1, 32, 128, 512]:
                ids = ix[:bs]
                lens = sp['lengths'][ids].contiguous()
                inputs = sp['history_items'][ids].contiguous()
                short = inputs[:, :w].contiguous()
                jobs = [
                    (model, inputs, lens),
                    (model, short, lens),
                    (m_local, short, lens),
                    (m_kernel, short, lens),
                ]
                for job in jobs:
                    for _ in range(12):
                        predict(*job)
                gpu_samples.append(dict(ts=time.time(), dataset=prefix, seed=seed, batch=bs, gpus=sample_gpu_state()))
                for rep in range(9):
                    for offset in range(4):
                        j = (rep + offset + seed) % 4
                        job = jobs[j]
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        resident = torch.cuda.memory_allocated()
                        ev0 = torch.cuda.Event(enable_timing=True)
                        ev1 = torch.cuda.Event(enable_timing=True)
                        start = time.perf_counter()
                        ev0.record()
                        for _ in range(10):
                            predict(*job)
                        ev1.record()
                        torch.cuda.synchronize()
                        wall_ms = (time.perf_counter() - start) * 100.0
                        gpu_ms = ev0.elapsed_time(ev1) / 10.0
                        peak = (torch.cuda.max_memory_allocated() - resident) / (2 ** 20)
                        model_size = sum(
                            x.numel() * x.element_size()
                            for x in list(job[0].parameters()) + list(job[0].buffers())
                        ) / (2 ** 20)
                        rows.append(dict(
                            dataset=prefix, seed=seed, batch=bs, method=names[j],
                            width=job[1].shape[1], repeat=rep,
                            ms=wall_ms, gpu_ms=gpu_ms, users_per_s=1000.0 * bs / wall_ms,
                            temp_mib=peak, model_mib=model_size,
                        ))
                print(prefix, seed, bs, flush=True)
                pd.DataFrame(rows).to_csv(dest / 'inference.csv', index=False)
            del jobs, model, m_local, m_kernel
        del corpus, cache, sp
        gc.collect()

    print(pd.DataFrame(rows).groupby(['dataset', 'batch', 'method'])[['ms', 'gpu_ms', 'users_per_s', 'temp_mib']].median().round(4).to_string())
    (dest / 'gpu_telemetry.json').write_text(json.dumps(gpu_samples, indent=2))
    (dest / 'platform.json').write_text(json.dumps(dict(
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
        python=platform.python_version(), warmup=12, repeats=9, calls_per_repeat=10, fp32=True,
    ), indent=2))
    print('COMPLETE')


if __name__ == '__main__':
    run()
