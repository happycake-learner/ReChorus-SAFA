# -*- coding: UTF-8 -*-
""" SAFA+ (SAFAPlus): Hypothesis-Driven Principled Enhancement of SAFA
Directly addresses three audited structural limitations in SAFA (IEEE TKDE 2026):
  1. Leakage-Free Dual-Scale Frequency Embedding:
       Fixes the 0%-repeat degeneracy of within-sequence frequency embedding (Eq. 2) on
       standard non-repetitive benchmarks by adding training-only log-popularity buckets
       floor(log2(1 + freq_train(i))) alongside within-sequence repeat counts.
  2. Head-Wise Adaptive alpha-Entmax + Sequence-Adaptive Dual-Branch Gate gamma(S_t):
       Replaces single-scalar alpha and static dataset-level gamma with per-head adaptive
       sparsity alpha_h(S_t) in (1, 2) and a lightweight sequence/spectrum-conditioned
       fusion gate gamma(S_t) in (0, 1).
  3. Padding-Safe Mean-Centered Smooth Spectral Filter:
       Eliminates zero-padding step discontinuities (DC-jump spectral leakage) by centering
       valid tokens around their masked mean mu_S prior to FFT, and replaces the rigid
       discrete brick-wall cutoff omega (which induces Gibbs ringing) with a learnable
       smooth sigmoid low-pass filter M_k = sigmoid(kappa * (omega_c - u_k)).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from models.BaseModel import SequentialModel
from utils.entmax_and_losses import alpha_entmax, compute_full_catalog_loss


class SAFAPlusLayer(nn.Module):
    def __init__(
        self,
        emb_size: int,
        num_heads: int,
        dropout: float,
        gamma_init: float,
        omega_init: int,
        max_his: int,
        use_head_alpha: bool = True,
        use_dyn_gate: bool = True,
        use_smooth_fft: bool = True,
        entmax_iter: int = 25,
    ):
        super().__init__()
        assert emb_size % num_heads == 0
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.d_k = emb_size // num_heads
        self.gamma_init = gamma_init
        self.omega_init = omega_init
        self.max_his = max_his
        self.use_head_alpha = use_head_alpha
        self.use_dyn_gate = use_dyn_gate
        self.use_smooth_fft = use_smooth_fft
        self.entmax_iter = entmax_iter

        # (1) Sparse Self-Attention with Head-Wise Adaptive alpha_h(S_t)
        self.W_q = nn.Linear(emb_size, emb_size, bias=True)
        # Condition on [c_bar (D); norm_log_len (1)] -> H head alphas (or 1 scalar)
        alpha_out = num_heads if use_head_alpha else 1
        self.alpha_proj = nn.Linear(emb_size + 1, alpha_out, bias=True)
        self.sam_w1 = nn.Linear(emb_size, emb_size)
        self.sam_w2 = nn.Linear(emb_size, emb_size)
        self.sam_drop = nn.Dropout(dropout)
        self.sam_ln = nn.LayerNorm(emb_size, eps=1e-12)

        # (2) Padding-Safe Smooth Frequency-Aware Encoder
        self.beta = nn.Parameter(torch.ones(1, 1, emb_size))
        if use_smooth_fft:
            # Learnable normalized cutoff omega_c in (0, 1) and sharpness kappa > 0
            init_ratio = min(max(omega_init / max(max_his / 2.0, 1.0), 0.08), 0.85)
            init_logit = math.log(init_ratio / (1.0 - init_ratio))
            self.omega_logit = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))
            self.log_kappa = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))
        self.freq_drop = nn.Dropout(dropout)
        self.freq_ln = nn.LayerNorm(emb_size, eps=1e-12)

        # (3) Sequence- & Spectrum-Adaptive Branch Gate gamma(S_t)
        gamma_clamped = min(max(gamma_init, 0.05), 0.95)
        self.gamma_base_logit = math.log(gamma_clamped / (1.0 - gamma_clamped))
        if use_dyn_gate:
            # Condition on [c_bar (D); norm_log_len (1); hf_energy_ratio (1)]
            self.gate_proj = nn.Linear(emb_size + 2, 1, bias=True)

        # (4) Deep GELU FFN
        self.ffn_w3 = nn.Linear(emb_size, emb_size * 4)
        self.ffn_w4 = nn.Linear(emb_size * 4, emb_size)
        self.ffn_drop = nn.Dropout(dropout)
        self.ffn_ln = nn.LayerNorm(emb_size, eps=1e-12)

    def _split_heads(self, x: torch.Tensor):
        B, L, _ = x.shape
        return x.view(B, L, self.num_heads, self.d_k).transpose(1, 2)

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
        last_idx = lengths - 1
        batch_arange = torch.arange(B, device=c.device)
        diag = {}

        # Masked sequence summary + normalized log-length feature
        len_f = lengths.clamp(min=1).unsqueeze(-1).float()  # [B, 1]
        c_bar = c_masked.sum(dim=1) / len_f                 # [B, D]
        norm_len = torch.log1p(len_f) / math.log1p(float(self.max_his))  # [B, 1]

        # ---- Branch 1: Head-Wise Adaptive Sparse Self-Attention ----
        alpha_in = torch.cat([c_bar, norm_len], dim=-1)  # [B, D+1]
        alpha = torch.sigmoid(self.alpha_proj(alpha_in)) * 0.98 + 1.01  # [B, H] or [B, 1]
        alpha_4d = alpha.view(B, -1, 1, 1)

        k = self._split_heads(c_masked)
        v = self._split_heads(c_masked)

        if last_only:
            c_last = c_masked[batch_arange, last_idx, :]
            q_last = self._split_heads(F.relu(self.W_q(c_last)).unsqueeze(1))
            scores = torch.matmul(q_last, k.transpose(-2, -1)) / math.sqrt(self.d_k)
            attn = alpha_entmax(scores, alpha_4d, mask=key_valid, n_iter=self.entmax_iter)
            a_alpha = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, D)
            sam_ffn = self.sam_w2(F.relu(self.sam_w1(a_alpha)))
            a1 = self.sam_ln(c_last + self.sam_drop(sam_ffn))
        else:
            q = self._split_heads(F.relu(self.W_q(c_masked)))
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
            attn = alpha_entmax(scores, alpha_4d, mask=attn_mask, n_iter=self.entmax_iter)
            a_alpha = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
            sam_ffn = self.sam_w2(F.relu(self.sam_w1(a_alpha)))
            a1 = self.sam_ln(c_masked + self.sam_drop(sam_ffn))

        diag['alpha'] = alpha  # [B, H] or [B, 1]
        diag['attn'] = attn

        # ---- Branch 2: Padding-Safe Mean-Centered Smooth Spectral Encoder ----
        if self.use_smooth_fft:
            # Center valid tokens to eliminate step-edge DC jump at padding boundary
            mu_s = c_bar.unsqueeze(1)  # [B, 1, D]
            c_centered = (c_masked - mu_s) * valid_mask
            c_fft = torch.fft.rfft(c_centered, dim=1, norm='ortho')
            freq_len = c_fft.shape[1]
            # Normalized frequency grid u_k in [0, 1]
            u = torch.linspace(0.0, 1.0, steps=freq_len, device=c.device, dtype=c.dtype)
            omega_c = torch.sigmoid(self.omega_logit)
            kappa = self.log_kappa.exp().clamp(min=1.0, max=40.0)
            lp_mask = torch.sigmoid(kappa * (omega_c - u)).view(1, freq_len, 1)
            lfc_centered = torch.fft.irfft(c_fft * lp_mask, n=L, dim=1, norm='ortho')
            lfc = (lfc_centered + mu_s) * valid_mask
            hfc = (c_centered - lfc_centered) * valid_mask
        else:
            c_fft = torch.fft.rfft(c_masked, dim=1, norm='ortho')
            freq_len = c_fft.shape[1]
            w = min(self.omega_init, freq_len)
            lfc_fft = c_fft.clone()
            lfc_fft[:, w:, :] = 0
            lfc = torch.fft.irfft(lfc_fft, n=L, dim=1, norm='ortho')
            hfc = c_masked - lfc

        lfc_e = (lfc.pow(2).sum(dim=-1) * valid_mask.squeeze(-1)).sum(dim=-1)
        hfc_e = (hfc.pow(2).sum(dim=-1) * valid_mask.squeeze(-1)).sum(dim=-1)
        hf_ratio = (hfc_e / (lfc_e + hfc_e + 1e-8)).unsqueeze(-1)  # [B, 1]

        freq_comb = lfc + self.beta * hfc
        a2_full = self.freq_ln(c_masked + self.freq_drop(freq_comb))
        a2 = a2_full[batch_arange, last_idx, :] if last_only else a2_full
        diag['lfc_energy'] = lfc_e
        diag['hfc_energy'] = hfc_e

        # ---- Sequence- & Spectrum-Adaptive Branch Fusion ----
        if self.use_dyn_gate:
            gate_in = torch.cat([c_bar, norm_len, hf_ratio], dim=-1)  # [B, D+2]
            gamma_dyn = torch.sigmoid(self.gamma_base_logit + self.gate_proj(gate_in))  # [B, 1]
            diag['gamma'] = gamma_dyn.squeeze(-1)
            g = gamma_dyn if last_only else gamma_dyn.unsqueeze(1)
            x_hat = g * a1 + (1.0 - g) * a2
        else:
            diag['gamma'] = torch.full((B,), self.gamma_init, device=c.device)
            x_hat = self.gamma_init * a1 + (1.0 - self.gamma_init) * a2

        # ---- Deep GELU FFN ----
        x_tilde = self.ffn_ln(x_hat + self.ffn_drop(self.ffn_w4(F.gelu(self.ffn_w3(x_hat)))))
        if last_only:
            return x_tilde, diag
        return x_tilde * valid_mask, diag


class SAFAPlus(SequentialModel):
    reader = 'SeqReader'
    runner = 'BaseRunner'
    extra_log_args = ['gamma', 'omega', 'loss_type', 'use_pop_emb', 'use_smooth_fft']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64, help='Embedding dimensionality d.')
        parser.add_argument('--num_layers', type=int, default=2, help='Number of SAFA+ blocks.')
        parser.add_argument('--num_heads', type=int, default=2, help='Number of attention heads.')
        parser.add_argument('--gamma', type=float, default=0.7, help='Initial fusion prior gamma_0.')
        parser.add_argument('--omega', type=int, default=5, help='Initial low-frequency cutoff omega.')
        parser.add_argument('--loss_type', type=str, default='focal', help='Loss: focal, ce, or bpr.')
        parser.add_argument('--focal_tau', type=float, default=6.0, help='Focusing parameter tau.')
        parser.add_argument('--use_pop_emb', type=int, default=1, help='1=enable training-only log-popularity embedding.')
        parser.add_argument('--use_head_alpha', type=int, default=1, help='1=per-head adaptive alpha_h.')
        parser.add_argument('--use_dyn_gate', type=int, default=1, help='1=sequence-adaptive fusion gate gamma(S_t).')
        parser.add_argument('--use_smooth_fft', type=int, default=1, help='1=mean-centered smooth spectral filter.')
        parser.add_argument('--entmax_iter', type=int, default=25, help='Bisection iterations for alpha-entmax.')
        parser.add_argument('--emb_dropout', type=float, default=-1.0, help='Embedding dropout (-1 uses dropout).')
        return SequentialModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size = args.emb_size
        self.max_his = args.history_max
        self.num_layers = args.num_layers
        self.num_heads = args.num_heads
        self.gamma = args.gamma
        self.omega = args.omega
        self.loss_type = args.loss_type
        self.focal_tau = args.focal_tau
        self.use_pop_emb = bool(args.use_pop_emb)
        self.use_head_alpha = bool(args.use_head_alpha)
        self.use_dyn_gate = bool(args.use_dyn_gate)
        self.use_smooth_fft = bool(args.use_smooth_fft)
        self.entmax_iter = args.entmax_iter
        self.emb_dropout = self.dropout if args.emb_dropout < 0 else args.emb_dropout
        self.len_range = torch.from_numpy(np.arange(self.max_his)).to(self.device)

        # Compute leakage-free item popularity buckets strictly from training split
        pop_buckets = np.zeros(self.item_num, dtype=np.int64)
        if hasattr(corpus, 'data_df') and 'train' in corpus.data_df:
            counts = corpus.data_df['train']['item_id'].value_counts()
            for iid, cnt in counts.items():
                if 0 < int(iid) < self.item_num:
                    pop_buckets[int(iid)] = min(int(math.floor(math.log2(1.0 + cnt))) + 1, 15)
        self.num_pop_buckets = 16
        self.register_buffer('item_pop_bucket', torch.from_numpy(pop_buckets))

        self._define_params()
        self.apply(self.init_weights)
        with torch.no_grad():
            self.i_embeddings.weight[0].zero_()
            self.p_embeddings.weight[0].zero_()
            self.f_embeddings.weight[0].zero_()
            self.pop_embeddings.weight[0].zero_()
            for blk in self.blocks:
                nn.init.zeros_(blk.alpha_proj.bias)
                if blk.use_dyn_gate:
                    nn.init.zeros_(blk.gate_proj.weight)
                    nn.init.zeros_(blk.gate_proj.bias)

    def _define_params(self):
        self.i_embeddings = nn.Embedding(self.item_num, self.emb_size, padding_idx=0)
        self.p_embeddings = nn.Embedding(self.max_his + 1, self.emb_size, padding_idx=0)
        self.f_embeddings = nn.Embedding(self.max_his + 1, self.emb_size, padding_idx=0)
        self.pop_embeddings = nn.Embedding(self.num_pop_buckets, self.emb_size, padding_idx=0)
        self.emb_ln = nn.LayerNorm(self.emb_size, eps=1e-12)
        self.emb_drop = nn.Dropout(self.emb_dropout)

        self.blocks = nn.ModuleList([
            SAFAPlusLayer(
                emb_size=self.emb_size,
                num_heads=self.num_heads,
                dropout=self.dropout,
                gamma_init=self.gamma,
                omega_init=self.omega,
                max_his=self.max_his,
                use_head_alpha=self.use_head_alpha,
                use_dyn_gate=self.use_dyn_gate,
                use_smooth_fft=self.use_smooth_fft,
                entmax_iter=self.entmax_iter,
            )
            for _ in range(self.num_layers)
        ])

    @staticmethod
    def _within_seq_freq(history: torch.Tensor, valid_his: torch.Tensor) -> torch.Tensor:
        eq = (history.unsqueeze(2) == history.unsqueeze(1)) & (valid_his.unsqueeze(2) > 0) & (valid_his.unsqueeze(1) > 0)
        freq = eq.sum(dim=-1) * valid_his
        return freq.clamp(max=history.shape[1])

    def encode_sequence(self, history: torch.Tensor, lengths: torch.Tensor, return_full: bool = False):
        B, L = history.shape
        valid_his = (history > 0).long()
        valid_mask = valid_his[:, :, None].float()

        position = (lengths[:, None] - self.len_range[None, :L]) * valid_his
        freq = self._within_seq_freq(history, valid_his)

        x = self.i_embeddings(history) + self.p_embeddings(position) + self.f_embeddings(freq)
        if self.use_pop_emb:
            pop_b = self.item_pop_bucket[history] * valid_his
            x = x + self.pop_embeddings(pop_b)

        x = self.emb_drop(self.emb_ln(x)) * valid_mask

        causality = torch.tril(torch.ones((1, 1, L, L), device=history.device, dtype=torch.bool))
        key_valid = (valid_his > 0).view(B, 1, 1, L)
        attn_mask = causality & key_valid

        diags = []
        n_blocks = len(self.blocks)
        for idx, blk in enumerate(self.blocks):
            is_last = (idx == n_blocks - 1) and (not return_full)
            x, d = blk(x, attn_mask, valid_mask, lengths, last_only=is_last, key_valid=key_valid)
            diags.append(d)

        if return_full:
            his_vector = x[torch.arange(B, device=history.device), lengths - 1, :]
            return his_vector, x, diags
        return x, None, diags

    def forward(self, feed_dict):
        self.check_list = []
        i_ids = feed_dict['item_id']
        history = feed_dict['history_items']
        lengths = feed_dict['lengths']
        B = history.shape[0]

        his_vector, _, _ = self.encode_sequence(history, lengths)
        i_vectors = self.i_embeddings(i_ids)
        prediction = (his_vector[:, None, :] * i_vectors).sum(-1)

        return {
            'prediction': prediction.view(B, -1),
            'user_repr': his_vector,
            'target_item': feed_dict.get('target_item', None),
        }

    def loss(self, out_dict):
        if self.loss_type == 'bpr':
            return super().loss(out_dict)
        return compute_full_catalog_loss(
            out_dict['user_repr'], self.i_embeddings.weight,
            out_dict['target_item'], loss_type=self.loss_type, focal_tau=self.focal_tau
        )
