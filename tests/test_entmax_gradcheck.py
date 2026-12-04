# -*- coding: UTF-8 -*-
"""
Unit tests verifying mathematical correctness of:
  1. Exact continuous alpha-entmax forward pass (matches Softmax as alpha->1 and Sparsemax at alpha=2)
  2. Exact implicit-differentiation backward pass wrt both logits z and learnable alpha via torch.autograd.gradcheck
  3. Exact masking behavior on variable-length sequences (zero gradient leak into padded positions)
  4. Numerical stability of SAFA Simplified Focal Loss on GPU/CPU
"""

import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from utils.entmax_and_losses import alpha_entmax, compute_full_catalog_loss


def sparsemax_closed_form(x: torch.Tensor) -> torch.Tensor:
    xs, _ = torch.sort(x, descending=True, dim=-1)
    k = torch.arange(1, x.shape[-1] + 1, dtype=x.dtype, device=x.device)
    cond = 1.0 + k * xs > torch.cumsum(xs, dim=-1)
    k_z = cond.sum(dim=-1, keepdim=True)
    tau = (torch.cumsum(xs, dim=-1).gather(-1, k_z - 1) - 1.0) / k_z
    return (x - tau).clamp(min=0.0)


def run_all_tests():
    torch.manual_seed(2026)

    # Test 1: Finite-difference gradcheck (unmasked & masked)
    z = torch.randn(3, 2, 6, dtype=torch.float64, requires_grad=True)
    alpha = torch.tensor([[[1.20]], [[1.55]], [[1.85]]], dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([
        [[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0]],
        [[1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]],
        [[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0]],
    ], dtype=torch.bool)

    assert torch.autograd.gradcheck(
        lambda x, a: alpha_entmax(x, a, None, 60), (z, alpha), eps=1e-6, atol=1e-5, rtol=1e-4
    ), 'Unmasked gradcheck failed!'
    assert torch.autograd.gradcheck(
        lambda x, a: alpha_entmax(x, a, mask, 60), (z, alpha), eps=1e-6, atol=1e-5, rtol=1e-4
    ), 'Masked gradcheck failed!'

    # Test 2: Zero gradient into masked positions
    p = alpha_entmax(z, alpha, mask, 60)
    assert (p[~mask] == 0.0).all(), 'Non-zero probability on masked positions!'
    loss = (p ** 2).sum()
    gz, ga = torch.autograd.grad(loss, (z, alpha))
    assert (gz[~mask] == 0.0).all(), 'Gradient leaked into masked positions!'
    assert torch.isfinite(ga).all(), 'Non-finite gradient wrt alpha!'

    # Test 3: Exact boundary limits
    z_test = torch.tensor([[1.5, 0.8, -0.3, 0.2, -1.0]], dtype=torch.float64)
    p_sp_ref = sparsemax_closed_form(z_test)
    p_a2 = alpha_entmax(z_test, torch.tensor([[2.0]], dtype=torch.float64), None, 60)
    err_sp = (p_a2 - p_sp_ref).abs().max().item()
    assert err_sp < 1e-12, f'Sparsemax mismatch: {err_sp}'

    p_soft_ref = torch.softmax(z_test, dim=-1)
    p_near1 = alpha_entmax(z_test, torch.tensor([[1.005]], dtype=torch.float64), None, 60)
    err_soft = (p_near1 - p_soft_ref).abs().max().item()
    assert err_soft < 5e-3, f'Softmax limit mismatch: {err_soft}'

    # Test 4: Simplified Focal Loss numerical stability
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    u = torch.randn(16, 64, device=device, requires_grad=True)
    W = torch.randn(500, 64, device=device, requires_grad=True)
    y = torch.randint(1, 500, (16,), device=device)
    l_ce = compute_full_catalog_loss(u, W, y, 'ce')
    l_fl = compute_full_catalog_loss(u, W, y, 'focal', focal_tau=6.0)
    l_fl.backward()
    assert torch.isfinite(l_ce) and torch.isfinite(l_fl)
    assert torch.isfinite(u.grad).all() and torch.isfinite(W.grad).all()

    print(f'[PASS] All entmax & loss unit tests passed! '
          f'(sparsemax_err={err_sp:.2e}, near_softmax_err={err_soft:.2e}, device={device})')


if __name__ == '__main__':
    run_all_tests()
