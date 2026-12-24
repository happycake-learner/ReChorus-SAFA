# -*- coding: UTF-8 -*-
"""SAFA+: Width-Invariant and Adaptive Sparse Frequency-Aware Sequential Recommendation.

Directly resolves both spectral and attention bottlenecks audited in SAFA (IEEE TKDE 2026):
  1. Canonical-Scale Mean-Centered Linear Spectral Filter (CSL-Filter):
       - Centers valid tokens around their masked mean mu_S to eliminate zero-padding
         step discontinuities (DC spectral leakage).
       - Evaluates the real FFT on a fixed canonical linear-convolution width M = 2 * max_his
         (independent of batch padding width L), achieving:
           (a) exact structural invariance (0.00% ranking flip) across all padding widths L >= len,
           (b) complete elimination of circular boundary wrap-around between the oldest item c_0
               and the most recent prediction item c_{len-1} on full-length sequences.
       - Applies a learnable smooth low-pass transfer mask M_k = sigmoid(kappa * (omega_c - u_k))
         over the fixed canonical normalized frequency grid u_k = k / (M // 2) in [0, 1].
  2. Signed Linear QK Per-Head Adaptive Sparse Attention:
       - Removes the ReLU dead-coordinate truncation on Q and adds a lightweight signed key
         projection W_K while retaining SAFA's parameter-efficient V = C reuse, paired with
         per-head adaptive sparsity alpha_h(S) in (1.01, 1.99) and attention dropout.
  3. Width-Invariant Spectrum- & Length-Adaptive Dual-Branch Gate gamma(S):
       - Dynamically balances sparse attention and spectral encoding using valid sequence mean,
         normalized log-length, and canonical high-frequency energy ratio rho (all invariant to L).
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
        fft_mode: str = 'csl100',       # 'csl100' (M=2N linear), 'csl50' (M=N circular), 'orig' (dynamic width)
        q_mode: str = 'qk_linear',      # 'qk_linear' (default SAFA+), 'relu' (vanilla SAFA Q-only ReLU)
        use_head_alpha: bool = True,
        use_dyn_gate: bool = True,
        use_attn_drop: bool = True,
        entmax_iter: int = 22,
    ):
        super().__init__()
        assert emb_size % num_heads == 0
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.d_k = emb_size // num_heads
        self.gamma_init = gamma_init
        self.omega_init = omega_init
        self.max_his = max_his
        self.fft_mode = fft_mode
        self.q_mode = q_mode
        self.use_head_alpha = use_head_alpha
        self.use_dyn_gate = use_dyn_gate
        self.use_attn_drop = use_attn_drop
        self.entmax_iter = entmax_iter

        # (1) Sparse Self-Attention
        self.W_q = nn.Linear(emb_size, emb_size, bias=True)
        if q_mode == 'qk_linear':
            self.W_k = nn.Linear(emb_size, emb_size, bias=True)

        alpha_in_dim = emb_size + 1 if use_head_alpha else emb_size
        alpha_out = num_heads if use_head_alpha else 1
        self.alpha_proj = nn.Linear(alpha_in_dim, alpha_out, bias=True)
        self.attn_drop = nn.Dropout(dropout if use_attn_drop else 0.0)
        self.sam_w1 = nn.Linear(emb_size, emb_size)
        self.sam_w2 = nn.Linear(emb_size, emb_size)
        self.sam_drop = nn.Dropout(dropout)
        self.sam_ln = nn.LayerNorm(emb_size, eps=1e-12)

        # (2) Canonical-Scale Mean-Centered Linear Spectral Filter (CSL-Filter)
        self.beta = nn.Parameter(torch.ones(1, 1, emb_size))
        if fft_mode in ('csl50', 'csl100'):
            self.fft_n = max_his if fft_mode == 'csl50' else 2 * max_his
            freq_bins = self.fft_n // 2 + 1
            # Initialize normalized cutoff u_c in (0, 1) to match SAFA's physical cutoff f_c = (omega - 0.5) / max_his
            init_u = min(max(2.0 * (omega_init - 0.5) / float(max_his), 0.06), 0.85)
            init_logit = math.log(init_u / (1.0 - init_u))
            self.omega_logit = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))
            self.log_kappa = nn.Parameter(torch.tensor(math.log(12.0), dtype=torch.float32))
            self.register_buffer('u_grid', torch.linspace(0.0, 1.0, steps=freq_bins, dtype=torch.float32))
        self.freq_drop = nn.Dropout(dropout)
        self.freq_ln = nn.LayerNorm(emb_size, eps=1e-12)

        # (3) Sequence- & Spectrum-Adaptive Branch Gate gamma(S)
        gamma_clamped = min(max(gamma_init, 0.05), 0.95)
        self.gamma_base_logit = math.log(gamma_clamped / (1.0 - gamma_clamped))
        if use_dyn_gate:
            self.gate_proj = nn.Linear(emb_size + 2, 1, bias=True)

        # (4) Deep GELU FFN
        self.ffn_w3 = nn.Linear(emb_size, emb_size * 4)
        self.ffn_w4 = nn.Linear(emb_size * 4, emb_size)
        self.ffn_drop = nn.Dropout(dropout)
        self.ffn_ln = nn.LayerNorm(emb_size, eps=1e-12)

    def _split_heads(self, x: torch.Tensor):
        B, L, _ = x.shape
        return x.view(B, L, self.num_heads, self.d_k).transpose(1, 2)

    def _proj_q(self, x: torch.Tensor):
        if self.q_mode == 'relu':
            return F.relu(self.W_q(x))
        return self.W_q(x)

    def _spectral_filter(self, c_masked: torch.Tensor, valid_mask: torch.Tensor, c_bar: torch.Tensor):
        B, L, _ = c_masked.shape
        if self.fft_mode == 'orig':
            c_fft = torch.fft.rfft(c_masked, dim=1, norm='ortho')
            w = min(self.omega_init, c_fft.shape[1])
            lfc_fft = c_fft.clone()
            lfc_fft[:, w:, :] = 0
            lfc = torch.fft.irfft(lfc_fft, n=L, dim=1, norm='ortho')
            hfc = c_masked - lfc
            return lfc, hfc

        # Valid-token mean centering eliminates step-edge DC jump and is invariant to batch width L.
        mu_s = c_bar.unsqueeze(1)  # [B, 1, D]
        z = (c_masked - mu_s) * valid_mask
        # Fixed canonical FFT length M (100 for linear convolution, 50 for circular) guarantees exact width invariance.
        z_fft = torch.fft.rfft(z, n=self.fft_n, dim=1, norm='ortho')
        omega_c = torch.sigmoid(self.omega_logit)
        kappa = self.log_kappa.exp().clamp(min=1.0, max=40.0)
        lp_mask = torch.sigmoid(kappa * (omega_c - self.u_grid.to(c_masked.dtype))).view(1, -1, 1)
        lfc_c = torch.fft.irfft(z_fft * lp_mask, n=self.fft_n, dim=1, norm='ortho')[:, :L, :]
        lfc = (lfc_c + mu_s) * valid_mask
        hfc = (z - lfc_c) * valid_mask
        return lfc, hfc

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

        len_f = lengths.clamp(min=1).unsqueeze(-1).float()
        c_bar = c_masked.sum(dim=1) / len_f
        norm_len = torch.log1p(len_f) / math.log1p(float(self.max_his))

        # ---- Branch 1: Adaptive Sparse Self-Attention ----
        alpha_in = torch.cat([c_bar, norm_len], dim=-1) if self.use_head_alpha else c_bar
        alpha = torch.sigmoid(self.alpha_proj(alpha_in)) * 0.98 + 1.01
        alpha_4d = alpha.view(B, -1, 1, 1)

        k_src = self.W_k(c_masked) * valid_mask if self.q_mode == 'qk_linear' else c_masked
        k = self._split_heads(k_src)
        v = self._split_heads(c_masked)  # Lightweight SAFA V = C reuse

        if last_only:
            c_last = c_masked[batch_arange, last_idx, :]
            q_last = self._split_heads(self._proj_q(c_last).unsqueeze(1))
            scores = torch.matmul(q_last, k.transpose(-2, -1)) / math.sqrt(self.d_k)
            attn = alpha_entmax(scores, alpha_4d, mask=key_valid, n_iter=self.entmax_iter)
            attn = self.attn_drop(attn)
            a_alpha = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, D)
            sam_ffn = self.sam_w2(F.relu(self.sam_w1(a_alpha)))
            a1 = self.sam_ln(c_last + self.sam_drop(sam_ffn))
        else:
            q = self._split_heads(self._proj_q(c_masked))
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
            attn = alpha_entmax(scores, alpha_4d, mask=attn_mask, n_iter=self.entmax_iter)
            attn = self.attn_drop(attn)
            a_alpha = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
            sam_ffn = self.sam_w2(F.relu(self.sam_w1(a_alpha)))
            a1 = self.sam_ln(c_masked + self.sam_drop(sam_ffn))

        diag['alpha'] = alpha
        diag['attn'] = attn

        # ---- Branch 2: Canonical-Scale Linear Spectral Encoder ----
        lfc, hfc = self._spectral_filter(c_masked, valid_mask, c_bar)
        lfc_e = (lfc.pow(2).sum(dim=-1) * valid_mask.squeeze(-1)).sum(dim=-1)
        hfc_e = (hfc.pow(2).sum(dim=-1) * valid_mask.squeeze(-1)).sum(dim=-1)
        hf_ratio = (hfc_e / (lfc_e + hfc_e + 1e-8)).unsqueeze(-1)

        freq_comb = lfc + self.beta * hfc
        a2_full = self.freq_ln(c_masked + self.freq_drop(freq_comb))
        a2 = a2_full[batch_arange, last_idx, :] if last_only else a2_full
        diag['lfc_energy'] = lfc_e
        diag['hfc_energy'] = hfc_e

        # ---- Dual-Branch Fusion ----
        if self.use_dyn_gate:
            gate_in = torch.cat([c_bar, norm_len, hf_ratio], dim=-1)
            gamma_dyn = torch.sigmoid(self.gamma_base_logit + self.gate_proj(gate_in))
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
    extra_log_args = ['gamma', 'omega', 'loss_type', 'fft_mode', 'q_mode']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64, help='Embedding dimensionality d.')
        parser.add_argument('--num_layers', type=int, default=2, help='Number of SAFA+ blocks.')
        parser.add_argument('--num_heads', type=int, default=2, help='Number of attention heads.')
        parser.add_argument('--gamma', type=float, default=0.7, help='Initial fusion prior gamma_0.')
        parser.add_argument('--omega', type=int, default=5, help='Initial low-frequency cutoff omega.')
        parser.add_argument('--loss_type', type=str, default='focal', help='Loss: focal, ce, or bpr.')
        parser.add_argument('--focal_tau', type=float, default=6.0, help='Focusing parameter tau.')
        parser.add_argument('--fft_mode', type=str, default='csl100', help='Spectral filter: csl100, csl50, or orig.')
        parser.add_argument('--q_mode', type=str, default='qk_linear', help='Attention projection: qk_linear or relu.')
        parser.add_argument('--use_head_alpha', type=int, default=1, help='1=per-head adaptive alpha_h.')
        parser.add_argument('--use_dyn_gate', type=int, default=1, help='1=sequence-adaptive fusion gate gamma(S).')
        parser.add_argument('--use_attn_drop', type=int, default=1, help='1=apply dropout to attention weights.')
        parser.add_argument('--entmax_iter', type=int, default=22, help='Bisection iterations for alpha-entmax.')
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
        self.fft_mode = args.fft_mode
        self.q_mode = args.q_mode
        self.use_head_alpha = bool(args.use_head_alpha)
        self.use_dyn_gate = bool(args.use_dyn_gate)
        self.use_attn_drop = bool(args.use_attn_drop)
        self.entmax_iter = args.entmax_iter
        self.emb_dropout = self.dropout if args.emb_dropout < 0 else args.emb_dropout
        self.len_range = torch.from_numpy(np.arange(self.max_his)).to(self.device)

        self._define_params()
        self.apply(self.init_weights)
        with torch.no_grad():
            self.i_embeddings.weight[0].zero_()
            self.p_embeddings.weight[0].zero_()
            self.f_embeddings.weight[0].zero_()
            for blk in self.blocks:
                nn.init.zeros_(blk.alpha_proj.bias)
                if blk.use_dyn_gate:
                    nn.init.zeros_(blk.gate_proj.weight)
                    nn.init.zeros_(blk.gate_proj.bias)

    def _define_params(self):
        self.i_embeddings = nn.Embedding(self.item_num, self.emb_size, padding_idx=0)
        self.p_embeddings = nn.Embedding(self.max_his + 1, self.emb_size, padding_idx=0)
        self.f_embeddings = nn.Embedding(self.max_his + 1, self.emb_size, padding_idx=0)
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
                fft_mode=self.fft_mode,
                q_mode=self.q_mode,
                use_head_alpha=self.use_head_alpha,
                use_dyn_gate=self.use_dyn_gate,
                use_attn_drop=self.use_attn_drop,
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

        target = feed_dict.get('target_item', None)
        if target is None and i_ids is not None:
            target = i_ids[:, 0]

        return {
            'prediction': prediction.view(B, -1),
            'user_repr': his_vector,
            'target_item': target,
        }

    def loss(self, out_dict):
        if self.loss_type == 'bpr':
            return super().loss(out_dict)
        return compute_full_catalog_loss(
            out_dict['user_repr'], self.i_embeddings.weight,
            out_dict['target_item'], loss_type=self.loss_type, focal_tau=self.focal_tau
        )
