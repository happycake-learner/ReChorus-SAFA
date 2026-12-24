"""Clean inference-time spectral filter wrappers for trained SAFA models.

Preserves all trained SAFA parameters without mutating layer classes via __class__ monkey-patching.
Supports:
  - 'relative':  relative-frequency hard cutoff k/L < (omega - 0.5)/N
  - 'center':    valid-token mean-centering + relative hard cutoff
  - 'smooth':    relative sigmoid smooth mask (s = 20)
  - 'both':      valid-token mean-centering + relative sigmoid smooth mask
  - 'local_fft': exact frequency-domain realization of (E_L^T H_N E_L) C via length-N rfft + slice
  - 'kernel':    exact time-domain realization via leading submatrix H_N[:L, :L] @ C,
                 with O(L*D) single-row projection in the final last_only layer.
"""
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.sequential.SAFA import SAFALayer, alpha_entmax

VALID_MODES = ('relative', 'center', 'smooth', 'both', 'local_fft', 'kernel')


def build_reference_kernel(N: int, bins: int) -> torch.Tensor:
    """Circulant time-domain low-pass kernel H_N[i, j] = h_N((i - j) mod N) in float64."""
    impulse = torch.zeros(N, dtype=torch.float64)
    impulse[0] = 1.0
    spectrum = torch.fft.rfft(impulse)
    spectrum[bins:] = 0
    h = torch.fft.irfft(spectrum, n=N)
    i = torch.arange(N)
    return h[(i[:, None] - i[None, :]) % N]


# Backward-compatible alias
kernel = build_reference_kernel


class WidthSAFALayer(nn.Module):
    """Composition wrapper around a trained SAFALayer for width-intervention inference."""

    def __init__(self, base_layer: SAFALayer, mode: str, N: int = 50):
        super().__init__()
        assert mode in VALID_MODES, f'Unsupported mode: {mode}'
        self.base = base_layer
        self.mode = mode
        self.N = N
        K = build_reference_kernel(N, base_layer.omega).to(
            device=base_layer.beta.device, dtype=base_layer.beta.dtype
        )
        self.register_buffer('K', K, persistent=False)

    def _lowpass_full(self, x: torch.Tensor, mask: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        if self.mode == 'kernel':
            if L > self.N:
                raise ValueError('Reference width N must cover input width L.')
            return self.K[:L, :L] @ x
        if self.mode == 'local_fft':
            if L > self.N:
                raise ValueError('Reference width N must cover input width L.')
            z = torch.fft.rfft(x, n=self.N, dim=1, norm='ortho')
            w = min(self.base.omega, z.shape[1])
            z[:, w:, :] = 0
            return torch.fft.irfft(z, n=self.N, dim=1, norm='ortho')[:, :L, :]

        centered = self.mode in ('center', 'both')
        if centered:
            mu = x.sum(dim=1, keepdim=True) / lengths[:, None, None].float()
            x = (x - mu) * mask
        z = torch.fft.rfft(x, dim=1, norm='ortho')
        cutoff = (self.base.omega - 0.5) / self.N
        if self.mode in ('smooth', 'both'):
            freq = torch.arange(z.shape[1], device=x.device, dtype=x.dtype) / L
            z = z * torch.sigmoid(20.0 * (cutoff - freq))[None, :, None]
        else:
            z[:, math.ceil(cutoff * L):] = 0
        out = torch.fft.irfft(z, n=L, dim=1, norm='ortho')
        return (out + mu) * mask if centered else out

    def forward(
        self,
        c: torch.Tensor,
        attn_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        lengths: torch.Tensor,
        last_only: bool = False,
        key_valid: torch.Tensor = None,
    ):
        blk = self.base
        B, L, D = c.shape
        c_masked = c * valid_mask
        diag = {}
        last_idx = lengths - 1
        batch_arange = torch.arange(B, device=c.device)

        # Branch 1: Sparse Self-Attention (exact reuse of trained SAFA parameters)
        if blk.use_sparse_sam:
            c_bar = c_masked.sum(dim=1) / lengths.clamp(min=1).unsqueeze(-1).float()
            alpha = torch.sigmoid(blk.alpha_proj(c_bar)) * 0.98 + 1.01
            alpha_4d = alpha.view(B, 1, 1, 1)
            k = blk._split_heads(c_masked)
            v = blk._split_heads(c_masked)
            if last_only:
                c_last = c_masked[batch_arange, last_idx, :]
                q_last = blk._split_heads(F.relu(blk.W_q(c_last)).unsqueeze(1))
                scores = torch.matmul(q_last, k.transpose(-2, -1)) / math.sqrt(blk.d_k)
                attn = alpha_entmax(scores, alpha_4d, mask=key_valid, n_iter=blk.entmax_iter)
                a_alpha = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, D)
                sam_ffn = blk.sam_w2(F.relu(blk.sam_w1(a_alpha)))
                a1 = blk.sam_ln(c_last + blk.sam_drop(sam_ffn))
            else:
                q = blk._split_heads(F.relu(blk.W_q(c_masked)))
                scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(blk.d_k)
                attn = alpha_entmax(scores, alpha_4d, mask=attn_mask, n_iter=blk.entmax_iter)
                a_alpha = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
                sam_ffn = blk.sam_w2(F.relu(blk.sam_w1(a_alpha)))
                a1 = blk.sam_ln(c_masked + blk.sam_drop(sam_ffn))
            diag['alpha'] = alpha.squeeze(-1)
            diag['attn'] = attn
        else:
            a1 = None

        # Branch 2: Frequency-Aware Encoder under selected width intervention
        if blk.use_freq_enc:
            if last_only and self.mode == 'kernel':
                # O(L * D) exact single-row projection: only position last_idx is needed in the final layer
                if L > self.N:
                    raise ValueError('Reference width N must cover input width L.')
                k_row = self.K[last_idx, :L].unsqueeze(1)  # [B, 1, L]
                lfc_last = torch.bmm(k_row, c_masked).squeeze(1)  # [B, D]
                c_last = c_masked[batch_arange, last_idx, :]
                hfc_last = c_last - lfc_last
                freq_comb = lfc_last + blk.beta.squeeze(1) * hfc_last
                a2 = blk.freq_ln(c_last + blk.freq_drop(freq_comb))
            else:
                lfc = self._lowpass_full(c_masked, valid_mask, lengths)
                hfc = c_masked - lfc
                freq_comb = lfc + blk.beta * hfc
                a2_full = blk.freq_ln(c_masked + blk.freq_drop(freq_comb))
                a2 = a2_full[batch_arange, last_idx, :] if last_only else a2_full
        else:
            a2 = None

        c_res = c_masked[batch_arange, last_idx, :] if last_only else c_masked
        if blk.use_sparse_sam and blk.use_freq_enc:
            x_hat = blk.gamma * a1 + (1.0 - blk.gamma) * a2
        elif blk.use_sparse_sam:
            x_hat = a1
        elif blk.use_freq_enc:
            x_hat = a2
        else:
            x_hat = c_res

        x_tilde = blk.ffn_ln(x_hat + blk.ffn_drop(blk.ffn_w4(F.gelu(blk.ffn_w3(x_hat)))))
        if last_only:
            return x_tilde, diag
        return x_tilde * valid_mask, diag


def set_mode(model, mode: str, N: int = 50):
    """Wrap each SAFALayer in model.blocks with WidthSAFALayer (clean composition, no __class__ mutation)."""
    assert mode in VALID_MODES, f'Unsupported mode: {mode}'
    new_blocks = nn.ModuleList()
    for blk in model.blocks:
        base = blk.base if isinstance(blk, WidthSAFALayer) else blk
        new_blocks.append(WidthSAFALayer(base, mode=mode, N=N))
    model.blocks = new_blocks
    return model


def clone_with_mode(model, mode: str, N: int = 50):
    """Return a deep copy of a trained SAFA model wrapped in the given inference mode."""
    return set_mode(copy.deepcopy(model), mode=mode, N=N)
