"""Double-precision exactness audit for Local-Pad FFT, Reference Kernel (full & last_only), and SAFA+ CSL-Filter."""
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path
import torch

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(root / 'src'))
from width_filter import build_reference_kernel

torch.manual_seed(2024)
torch.set_num_threads(1)


def local_fft_ref(x: torch.Tensor, k: int, N: int = 50) -> torch.Tensor:
    z = torch.fft.rfft(x, n=N, dim=1, norm='ortho')
    z[:, k:] = 0
    return torch.fft.irfft(z, n=N, dim=1, norm='ortho')[:, :x.shape[1]]


def full_pad_fft(x: torch.Tensor, k: int, N: int = 50) -> torch.Tensor:
    B, L, D = x.shape
    padded = torch.zeros(B, N, D, dtype=x.dtype, device=x.device)
    padded[:, :L, :] = x
    z = torch.fft.rfft(padded, dim=1, norm='ortho')
    z[:, k:] = 0
    return torch.fft.irfft(z, n=N, dim=1, norm='ortho')[:, :L, :]


def csl_filter(x: torch.Tensor, valid_mask: torch.Tensor, lengths: torch.Tensor, M: int = 100, u_c: float = 0.26, kappa: float = 12.0) -> torch.Tensor:
    L = x.shape[1]
    c_masked = x * valid_mask
    mu = c_masked.sum(dim=1, keepdim=True) / lengths[:, None, None].to(x.dtype)
    z = (c_masked - mu) * valid_mask
    z_fft = torch.fft.rfft(z, n=M, dim=1, norm='ortho')
    u = torch.linspace(0.0, 1.0, steps=M // 2 + 1, dtype=x.dtype, device=x.device)
    lp = torch.sigmoid(kappa * (u_c - u)).view(1, -1, 1)
    lfc_c = torch.fft.irfft(z_fft * lp, n=M, dim=1, norm='ortho')[:, :L, :]
    return (lfc_c + mu) * valid_mask


def run():
    info = dict(torch=str(torch.__version__), cpu=platform.processor(), threads=1,
                kernel_tests=[], last_row_tests=[], local_fft_tests=[], csl_tests=[])
    with torch.inference_mode():
        for k in (5, 7):
            K = build_reference_kernel(50, k)
            k_errs, row_errs, lfft_errs = [], [], []
            for n in range(1, 51):
                x = torch.randn(8, n, 64, dtype=torch.float64)
                ref = full_pad_fft(x, k, 50)
                y_lfft = local_fft_ref(x, k, 50)
                y_kern = K[:n, :n] @ x
                lfft_errs.append((ref - y_lfft).abs().max().item())
                k_errs.append((ref - y_kern).abs().max().item())

                # Verify last_only single-row O(L*D) projection matches full reference at random valid lengths
                lens = torch.randint(1, n + 1, (8,))
                mask = (torch.arange(n)[None, :] < lens[:, None]).unsqueeze(-1).double()
                xm = x * mask
                ref_m = full_pad_fft(xm, k, 50)
                last_idx = lens - 1
                ref_last = ref_m[torch.arange(8), last_idx, :]
                kern_last = torch.bmm(K[last_idx, :n].unsqueeze(1), xm).squeeze(1)
                row_errs.append((ref_last - kern_last).abs().max().item())

                assert lfft_errs[-1] < 1e-12
                assert k_errs[-1] < 1e-12
                assert row_errs[-1] < 1e-12

            info['local_fft_tests'].append(dict(k=k, num_widths=50, max_error=max(lfft_errs)))
            info['kernel_tests'].append(dict(k=k, num_widths=50, max_error=max(k_errs)))
            info['last_row_tests'].append(dict(k=k, num_widths=50, max_error=max(row_errs)))

        # Verify SAFA+ CSL-Filter (M=100) exact invariance across widths L in [len, 50]
        csl_errs = []
        for ell in range(1, 51):
            x50 = torch.zeros(4, 50, 64, dtype=torch.float64)
            x50[:, :ell, :] = torch.randn(4, ell, 64, dtype=torch.float64)
            lens = torch.full((4,), ell, dtype=torch.long)
            m50 = (torch.arange(50)[None, :] < ell).unsqueeze(-1).double()
            ref50 = csl_filter(x50, m50, lens, M=100)[:, :ell, :]
            for w in sorted({ell, min(16, 50), min(32, 50), 50}):
                if w < ell:
                    continue
                xw = x50[:, :w, :]
                mw = m50[:, :w, :]
                yw = csl_filter(xw, mw, lens, M=100)[:, :ell, :]
                err = (ref50 - yw).abs().max().item()
                csl_errs.append(err)
                assert err < 1e-12
        info['csl_tests'].append(dict(M=100, num_lengths=50, max_error=max(csl_errs)))

    print(json.dumps(info, indent=2))
    (here / 'kernel_test.json').write_text(json.dumps(info, indent=2), encoding='utf8')


if __name__ == '__main__':
    run()
