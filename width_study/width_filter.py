"""Inference interventions on the local ReChorus SAFA layer, preserving its attention, FFN and all trained tensors."""
import math
import torch
from torch.nn import functional as F
from models.sequential.SAFA import SAFALayer, alpha_entmax


def kernel(N, bins):
    # The impulse response of the real lowpass at reference width N.
    impulse = torch.zeros(N, dtype=torch.float64)
    impulse[0] = 1
    spectrum = torch.fft.rfft(impulse)
    spectrum[bins:] = 0
    h = torch.fft.irfft(spectrum, n=N)
    i = torch.arange(N)
    return h[(i[:, None] - i[None, :]) % N]


class WidthLayer(SAFALayer):
    def filter(self, x, mask, lengths):
        n = x.shape[1]
        if self.mode == "kernel":
            # Only multiply by the leading n x n submatrix. No extension to N is needed.
            if n > self.N:
                raise ValueError("Reference width must cover the complete input.")
            return self.K[:n, :n] @ x
        centered = self.mode in ("center", "both")
        if centered:
            mu = x.sum(1, keepdim=True) / lengths[:, None, None]
            x = (x - mu) * mask
        z = torch.fft.rfft(x, dim=1, norm="ortho")
        cutoff = (self.omega - 0.5) / self.N
        if self.mode in ("smooth", "both"):
            freq = torch.arange(z.shape[1], device=x.device, dtype=x.dtype) / n
            z = z * torch.sigmoid(20 * (cutoff - freq))[None, :, None]
        else:
            z[:, math.ceil(cutoff * n):] = 0
        result = torch.fft.irfft(z, n=n, dim=1, norm="ortho")
        return (result + mu)*mask if centered else result

    def forward(
        self,
        c: torch.Tensor,
        attn_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        lengths: torch.Tensor,
        last_only: bool = False,
        key_valid: torch.Tensor = None,
    ):
        B, L, D = c.shape
        c_masked = c * valid_mask
        diag = {}
        last_idx = lengths - 1
        batch_arange = torch.arange(B, device=c.device)

        # Branch 1: Sparse Self-Attention
        if self.use_sparse_sam:
            # Masked mean representation c_bar (fixes unnormalized sum ambiguity in Eq. 7)
            c_bar = c_masked.sum(dim=1) / lengths.clamp(min=1).unsqueeze(-1).float()
            # alpha in (1.01, 1.99)
            alpha = torch.sigmoid(self.alpha_proj(c_bar)) * 0.98 + 1.01  # [B, 1]
            alpha_4d = alpha.view(B, 1, 1, 1)

            k = self._split_heads(c_masked)  # Eq. 6: K = C
            v = self._split_heads(c_masked)  # Eq. 6: V = C

            if last_only:
                # Exact optimization for the final block: only compute query at position lengths-1
                c_last = c_masked[batch_arange, last_idx, :]  # [B, D]
                q_last = self._split_heads(F.relu(self.W_q(c_last)).unsqueeze(1))  # [B, H, 1, d_k]
                scores = torch.matmul(q_last, k.transpose(-2, -1)) / math.sqrt(self.d_k)  # [B, H, 1, L]
                attn = alpha_entmax(scores, alpha_4d, mask=key_valid, n_iter=self.entmax_iter)
                a_alpha = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, D)
                sam_ffn = self.sam_w2(F.relu(self.sam_w1(a_alpha)))
                a1 = self.sam_ln(c_last + self.sam_drop(sam_ffn))
            else:
                q = self._split_heads(F.relu(self.W_q(c_masked)))  # Eq. 6: Q = ReLU(C W_Q + b_Q)
                scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
                attn = alpha_entmax(scores, alpha_4d, mask=attn_mask, n_iter=self.entmax_iter)
                a_alpha = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
                sam_ffn = self.sam_w2(F.relu(self.sam_w1(a_alpha)))
                a1 = self.sam_ln(c_masked + self.sam_drop(sam_ffn))
            diag['alpha'] = alpha.squeeze(-1)
            diag['attn'] = attn
        else:
            a1 = None

        # Branch 2: Frequency-Aware Encoder (Eq. 10-13)
        if self.use_freq_enc:
            lfc = self.filter(c_masked, valid_mask, lengths)
            hfc = c_masked - lfc  # Exact inverse of (c_fft - lfc_fft)
            freq_comb = lfc + self.beta * hfc
            a2_full = self.freq_ln(c_masked + self.freq_drop(freq_comb))
            a2 = a2_full[batch_arange, last_idx, :] if last_only else a2_full
            diag['lfc_energy'] = (lfc.pow(2).sum(dim=-1) * valid_mask.squeeze(-1)).sum(dim=-1)
            diag['hfc_energy'] = (hfc.pow(2).sum(dim=-1) * valid_mask.squeeze(-1)).sum(dim=-1)
        else:
            a2 = None

        # Eq. 14: Dual-branch fusion
        c_res = c_masked[batch_arange, last_idx, :] if last_only else c_masked
        if self.use_sparse_sam and self.use_freq_enc:
            x_hat = self.gamma * a1 + (1.0 - self.gamma) * a2
        elif self.use_sparse_sam:
            x_hat = a1
        elif self.use_freq_enc:
            x_hat = a2
        else:
            x_hat = c_res

        # Eq. 15: Deep GELU FFN + Residual + LayerNorm
        x_tilde = self.ffn_ln(x_hat + self.ffn_drop(self.ffn_w4(F.gelu(self.ffn_w3(x_hat)))))
        if last_only:
            return x_tilde, diag
        return x_tilde * valid_mask, diag

def set_mode(model, mode, N=50):
    """Use after loading SAFA weights. The nonpersistent kernel is fixed by omega and N."""
    assert mode in ('relative','center','smooth','both','kernel')
    for block in model.blocks:
        if not isinstance(block, WidthLayer):
            block.__class__ = WidthLayer
            block.register_buffer('K',kernel(N,block.omega).to(block.beta),persistent=False)
        elif block.N != N:
            block.K = kernel(N,block.omega).to(block.beta)
        block.N, block.mode = N, mode
    return model
