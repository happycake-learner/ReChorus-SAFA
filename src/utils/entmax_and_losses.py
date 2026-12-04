# -*- coding: UTF-8 -*-
"""
Exact Continuous alpha-Entmax with Implicit Differentiation (Peters et al., ACL 2019)
and Unified Sequential Recommendation Losses (BPR, Full-Catalog CE, SAFA Simplified Focal Loss).

Mathematical verification:
  Primal:   p* = argmax_{p in Delta} (p^T z + H_alpha^T(p))
  KKT:      p_j* = [(alpha - 1) z_j - tau]_+^{1 / (alpha - 1)},  sum_j p_j* = 1
  Backward:
    Let s_j = p_j^{2 - alpha} for p_j > 0 (0 otherwise), S = sum_j s_j.
    dL/dz_k     = s_k * (d_k - (sum_j s_j d_j) / S)
    dL/dalpha   = sum_k d_k * (h_k - s_k * (sum_j h_j) / S),
                  where h_j = p_j * (1 - (alpha - 1) * ln(p_j)) / (alpha - 1)^2 for p_j > 0.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AlphaEntmaxBisectFunction(torch.autograd.Function):
    """
    Exact continuous alpha-entmax along the last dimension (`dim=-1`),
    supporting per-element/per-sequence/per-head learnable alpha in (1, 2.5].
    Computes exact gradients wrt both `z` and `alpha` via the Implicit Function Theorem.
    """

    @staticmethod
    def forward(ctx, z: torch.Tensor, alpha: torch.Tensor, mask: torch.Tensor = None, n_iter: int = 35):
        """
        :param z: [..., K] unnormalized attention logits
        :param alpha: broadcastable to [..., 1], values in (1.0, 2.5]
        :param mask: optional boolean/0-1 tensor broadcastable to z (1/True = valid, 0/False = masked)
        :param n_iter: number of bisection iterations (35 -> ~3e-11 precision; use 50 for float64 gradcheck)
        """
        orig_dtype = z.dtype
        # Compute bisection in float32 (or float64 if input is float64) for precision
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        z_w = z.to(work_dtype)
        alpha_w = alpha.to(work_dtype).clamp(min=1.005, max=2.5)
        while alpha_w.dim() < z_w.dim():
            alpha_w = alpha_w.unsqueeze(-1)
        alpha_w = alpha_w.expand(*z_w.shape[:-1], 1)

        if mask is not None:
            valid = mask.bool().expand_as(z_w)
            # Handle all-masked rows gracefully so no NaN occurs
            any_valid = valid.any(dim=-1, keepdim=True)
            z_masked = z_w.masked_fill(~valid, -1e9)
            m = valid.sum(dim=-1, keepdim=True).clamp(min=1).to(work_dtype)
        else:
            valid = None
            any_valid = None
            z_masked = z_w
            m = torch.full((*z_w.shape[:-1], 1), z_w.shape[-1], dtype=work_dtype, device=z_w.device)

        beta = alpha_w - 1.0  # > 0
        inv_beta = 1.0 / beta

        # Shift by max for numerical stability: max_j z_scaled_j = 0
        z_scaled = beta * z_masked
        z_max = z_scaled.max(dim=-1, keepdim=True).values
        z_shift = z_scaled - z_max  # <= 0, max valid entry is 0
        if valid is not None:
            z_shift = z_shift.masked_fill(~valid, -1e9)

        # Tight exact bisection bracket: tau* in [-1, -m^{-beta}] subset [-1, 0]
        tau_lo = torch.full_like(z_max, -1.0)
        tau_hi = -torch.pow(m, -beta)

        for _ in range(n_iter):
            tau_mid = 0.5 * (tau_lo + tau_hi)
            vals = (z_shift - tau_mid).clamp(min=0.0)
            p_sum = torch.pow(vals, inv_beta).sum(dim=-1, keepdim=True)
            # g(tau) is strictly decreasing in tau:
            # if p_sum > 1 -> tau needs to be larger -> tau_lo = tau_mid
            too_large = p_sum > 1.0
            tau_lo = torch.where(too_large, tau_mid, tau_lo)
            tau_hi = torch.where(too_large, tau_hi, tau_mid)

        tau = 0.5 * (tau_lo + tau_hi)
        p = torch.pow((z_shift - tau).clamp(min=0.0), inv_beta)
        if valid is not None:
            p = p.masked_fill(~valid, 0.0)
            p = torch.where(any_valid, p, torch.zeros_like(p))
        # Exact renormalization on support to eliminate ~1e-7 bisection drift
        p_norm = p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        p = p / p_norm
        if valid is not None:
            p = torch.where(any_valid, p, torch.zeros_like(p))

        ctx.save_for_backward(p, alpha_w)
        ctx.alpha_shape = alpha.shape
        ctx.orig_dtype = orig_dtype
        return p.to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        p, alpha_w = ctx.saved_tensors
        work_dtype = p.dtype
        d = grad_output.to(work_dtype)

        support = p > 0.0
        p_safe = torch.where(support, p, torch.ones_like(p))

        # s_j = p_j^{2 - alpha} on support, 0 elsewhere
        s = torch.where(support, torch.pow(p_safe, 2.0 - alpha_w), torch.zeros_like(p))
        s_sum = s.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        # Gradient wrt z
        sd_sum = (s * d).sum(dim=-1, keepdim=True)
        grad_z = s * (d - sd_sum / s_sum)

        # Gradient wrt alpha (only if needed)
        grad_alpha = None
        if ctx.needs_input_grad[1]:
            beta = alpha_w - 1.0
            log_p = torch.where(support, torch.log(p_safe), torch.zeros_like(p))
            # h_j = p_j * (1 - beta * ln(p_j)) / beta^2 on support
            h = torch.where(support, p * (1.0 - beta * log_p) / (beta * beta), torch.zeros_like(p))
            h_sum = h.sum(dim=-1, keepdim=True)
            dp_dalpha = h - s * (h_sum / s_sum)
            grad_alpha_full = (d * dp_dalpha).sum(dim=-1, keepdim=True)

            # Reduce broadcast dimensions back to original alpha.shape
            target_shape = ctx.alpha_shape
            grad_alpha = grad_alpha_full
            while grad_alpha.dim() > len(target_shape):
                grad_alpha = grad_alpha.sum(dim=-1)
            for dim_idx, (g_sz, t_sz) in enumerate(zip(grad_alpha.shape, target_shape)):
                if t_sz == 1 and g_sz > 1:
                    grad_alpha = grad_alpha.sum(dim=dim_idx, keepdim=True)
            grad_alpha = grad_alpha.to(ctx.orig_dtype)

        return grad_z.to(ctx.orig_dtype), grad_alpha, None, None


def alpha_entmax(z: torch.Tensor, alpha: torch.Tensor, mask: torch.Tensor = None, n_iter: int = 35) -> torch.Tensor:
    """Differentiable continuous alpha-entmax along dim=-1."""
    return AlphaEntmaxBisectFunction.apply(z, alpha, mask, n_iter)


def compute_full_catalog_loss(
    user_repr: torch.Tensor,
    item_emb_weight: torch.Tensor,
    target_items: torch.Tensor,
    loss_type: str = 'focal',
    focal_tau: float = 6.0,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    Full-catalog sequential next-item loss:
      - 'ce': Standard Full-Softmax Cross-Entropy
      - 'focal': SAFA Simplified Focal Loss (Eq. 16-18, IEEE TKDE 2026)
                 L = - sum_{i=1}^n (1 - p_i)^tau * log(p_i),
                 where p_i = y_hat_i if y_i=1 else (1 - y_hat_i),
                 y_hat = Softmax(v_i^T x_tilde_l / T).
    """
    logits = torch.matmul(user_repr, item_emb_weight.t())
    if temperature != 1.0:
        logits = logits / temperature
    # Mask padding item 0 so it never receives probability mass
    logits[:, 0] = -1e9
    target_items = target_items.long()

    if loss_type == 'ce':
        return F.cross_entropy(logits, target_items)
    elif loss_type == 'focal':
        log_probs = F.log_softmax(logits, dim=-1)  # [B, N]
        probs = log_probs.exp()                    # [B, N]

        # Positive item term: -(1 - y_hat_+)^tau * log(y_hat_+)
        pos_log_p = log_probs.gather(1, target_items.unsqueeze(1)).squeeze(1)
        pos_p = probs.gather(1, target_items.unsqueeze(1)).squeeze(1)
        pos_loss = -torch.pow((1.0 - pos_p).clamp(min=1e-7), focal_tau) * pos_log_p

        # Negative items term: -sum_{i != y_+, i != 0} y_hat_i^tau * log(1 - y_hat_i)
        # Note: for i != y_+, p_i = 1 - y_hat_i, so (1 - p_i)^tau = y_hat_i^tau
        log1m_p = torch.log1p(-probs.clamp(max=1.0 - 1e-7))
        neg_terms = -torch.pow(probs, focal_tau) * log1m_p
        neg_terms[:, 0] = 0.0
        neg_terms.scatter_(1, target_items.unsqueeze(1), 0.0)
        neg_loss = neg_terms.sum(dim=-1)

        return (pos_loss + neg_loss).mean()
    else:
        raise ValueError(f'Unsupported full-catalog loss_type: {loss_type}')
