# -*- coding: UTF-8 -*-
""" SAFA: Sequential Recommendation With Adaptive Sparse Attention and Frequency-Aware Encoding
Reference:
    Wenming Cao, Hongjun Liu, Xujun Yang, Bing Li, Lu Wang, Zhiwen Yu, Man-Fai Leung,
    "SAFA: Sequential Recommendation With Adaptive Sparse Attention and Frequency-Aware Encoding",
    IEEE Transactions on Knowledge and Data Engineering (TKDE), Vol. 38, No. 7, July 2026, pp. 4627-4640.

Key components (faithful to Section III, Eq. 1-18):
  1. Embedding Representation Module (Eq. 1-2):
       c_i = v_i + p_i + a_i (item + positional + within-sequence occurrence frequency embeddings)
  2. Sparse Self-Attention Mechanism (Eq. 3-9):
       Q = ReLU(C W_Q + b_Q), K = C, V = C
       alpha = sigmoid(W_alpha c_bar + b_alpha) + 1 in (1, 2)
       A_alpha = alpha-entmax(Q K^T / sqrt(d_k)) V  (exact bisection + implicit-diff backward)
       A_1 = LayN(C + Drop(FFN_ReLU(A_alpha)))
  3. Frequency-Aware Encoder (Eq. 10-13):
       C_bar = FFT(C) -> LFC (first omega bins), HFC (remaining bins)
       A_2 = LayN(C + Drop(LFC + beta * HFC))
  4. Fusion & Deep FFN (Eq. 14-15):
       X_hat = gamma * A_1 + (1 - gamma) * A_2
       X_tilde = LayN(X_hat + Drop(FFN_GELU(X_hat)))
  5. Prediction & Simplified Focal Loss (Eq. 16-18):
       y_hat = Softmax(v_i^T x_tilde_l), L = -sum (1 - p_i)^tau log(p_i)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from models.BaseModel import SequentialModel
from utils.entmax_and_losses import alpha_entmax, compute_full_catalog_loss


class SAFALayer(nn.Module):
    def __init__(
        self,
        emb_size: int,
        num_heads: int,
        dropout: float,
        gamma: float,
        omega: int,
        use_sparse_sam: bool = True,
        use_freq_enc: bool = True,
        entmax_iter: int = 35,
    ):
        super().__init__()
        assert emb_size % num_heads == 0
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.d_k = emb_size // num_heads
        self.gamma = gamma
        self.omega = omega
        self.use_sparse_sam = use_sparse_sam
        self.use_freq_enc = use_freq_enc
        self.entmax_iter = entmax_iter

        # (1) Sparse Self-Attention Mechanism (Eq. 5-9)
        if self.use_sparse_sam:
            # Lightweight Q-only nonlinear projection (Eq. 6)
            self.W_q = nn.Linear(emb_size, emb_size, bias=True)
            # Adaptive alpha predictor per sequence: alpha = sigmoid(W_a c_bar + b_a) + 1 in (1, 2) (Eq. 7)
            self.alpha_proj = nn.Linear(emb_size, 1, bias=True)
            # Sparse SAM internal FFN (Eq. 8)
            self.sam_w1 = nn.Linear(emb_size, emb_size)
            self.sam_w2 = nn.Linear(emb_size, emb_size)
            self.sam_drop = nn.Dropout(dropout)
            self.sam_ln = nn.LayerNorm(emb_size, eps=1e-12)

        # (2) Frequency-Aware Encoder (Eq. 10-13)
        if self.use_freq_enc:
            # Dimension-specific learnable high-frequency modulation vector beta (Eq. 13)
            self.beta = nn.Parameter(torch.ones(1, 1, emb_size))
            self.freq_drop = nn.Dropout(dropout)
            self.freq_ln = nn.LayerNorm(emb_size, eps=1e-12)

        # (3) Deep FFN after Dual-Branch Fusion (Eq. 15)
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
            c_fft = torch.fft.rfft(c_masked, dim=1, norm='ortho')
            freq_len = c_fft.shape[1]
            w = min(self.omega, freq_len)
            lfc_fft = c_fft.clone()
            lfc_fft[:, w:, :] = 0
            lfc = torch.fft.irfft(lfc_fft, n=L, dim=1, norm='ortho')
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


class SAFA(SequentialModel):
    reader = 'SeqReader'
    runner = 'BaseRunner'
    extra_log_args = ['gamma', 'omega', 'loss_type']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64, help='Embedding dimensionality d.')
        parser.add_argument('--num_layers', type=int, default=2, help='Number of SAFA blocks.')
        parser.add_argument('--num_heads', type=int, default=2, help='Number of attention heads.')
        parser.add_argument('--gamma', type=float, default=0.7, help='Fusion weight gamma for Sparse SAM vs Freq.')
        parser.add_argument('--omega', type=int, default=5, help='Low-frequency cutoff omega in FFT.')
        parser.add_argument('--loss_type', type=str, default='focal', help='Loss: focal, ce, or bpr.')
        parser.add_argument('--focal_tau', type=float, default=6.0, help='Focusing parameter tau in Simplified Focal Loss.')
        parser.add_argument('--use_sparse_sam', type=int, default=1, help='1=enable Sparse SAM, 0=SAFA-NS ablation.')
        parser.add_argument('--use_freq_enc', type=int, default=1, help='1=enable Frequency Encoder, 0=SAFA-NE ablation.')
        parser.add_argument('--use_freq_emb', type=int, default=1, help='1=enable Freq Embedding, 0=SAFA-NN ablation.')
        parser.add_argument('--use_pos_emb', type=int, default=1, help='1=enable Pos Embedding, 0=SAFA-NP ablation.')
        parser.add_argument('--entmax_iter', type=int, default=35, help='Bisection iterations for alpha-entmax.')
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
        self.use_sparse_sam = bool(args.use_sparse_sam)
        self.use_freq_enc = bool(args.use_freq_enc)
        self.use_freq_emb = bool(args.use_freq_emb)
        self.use_pos_emb = bool(args.use_pos_emb)
        self.entmax_iter = args.entmax_iter
        self.emb_dropout = self.dropout if args.emb_dropout < 0 else args.emb_dropout
        self.len_range = torch.from_numpy(np.arange(self.max_his)).to(self.device)
        self._define_params()
        self.apply(self.init_weights)
        with torch.no_grad():
            self.i_embeddings.weight[0].zero_()
            self.p_embeddings.weight[0].zero_()
            self.f_embeddings.weight[0].zero_()
            # Initialize alpha_proj bias to 0 -> initial alpha = 1.50 (smooth entmax mid-point)
            for blk in self.blocks:
                if blk.use_sparse_sam:
                    nn.init.zeros_(blk.alpha_proj.bias)

    def _define_params(self):
        self.i_embeddings = nn.Embedding(self.item_num, self.emb_size, padding_idx=0)
        self.p_embeddings = nn.Embedding(self.max_his + 1, self.emb_size, padding_idx=0)
        # Within-sequence occurrence frequency embedding (count in 0..max_his)
        self.f_embeddings = nn.Embedding(self.max_his + 1, self.emb_size, padding_idx=0)
        self.emb_ln = nn.LayerNorm(self.emb_size, eps=1e-12)
        self.emb_drop = nn.Dropout(self.emb_dropout)

        self.blocks = nn.ModuleList([
            SAFALayer(
                emb_size=self.emb_size,
                num_heads=self.num_heads,
                dropout=self.dropout,
                gamma=self.gamma,
                omega=self.omega,
                use_sparse_sam=self.use_sparse_sam,
                use_freq_enc=self.use_freq_enc,
                entmax_iter=self.entmax_iter,
            )
            for _ in range(self.num_layers)
        ])

    @staticmethod
    def _within_seq_freq(history: torch.Tensor, valid_his: torch.Tensor) -> torch.Tensor:
        """Compute within-sequence occurrence frequency f_s per Eq. (2)."""
        eq = (history.unsqueeze(2) == history.unsqueeze(1)) & (valid_his.unsqueeze(2) > 0) & (valid_his.unsqueeze(1) > 0)
        freq = eq.sum(dim=-1) * valid_his
        return freq.clamp(max=history.shape[1])

    def encode_sequence(self, history: torch.Tensor, lengths: torch.Tensor, return_full: bool = False):
        B, L = history.shape
        valid_his = (history > 0).long()
        valid_mask = valid_his[:, :, None].float()

        # Eq. 1-2: c_i = v_i + p_i + a_i
        x = self.i_embeddings(history)
        if self.use_pos_emb:
            position = (lengths[:, None] - self.len_range[None, :L]) * valid_his
            x = x + self.p_embeddings(position)
        if self.use_freq_emb:
            freq = self._within_seq_freq(history, valid_his)
            x = x + self.f_embeddings(freq)

        x = self.emb_drop(self.emb_ln(x)) * valid_mask

        # Causal + valid-key attention mask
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
