# -*- coding: UTF-8 -*-
""" BSARec (Baseline: SAFA's direct frequency-aware predecessor)
Reference:
    "An Attentive Inductive Bias for Sequential Recommendation Beyond the Self-Attention"
    Yehjin Shin, Jeongwhan Choi, Hyowon Wi, Noseong Park, AAAI'2024.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from models.BaseModel import SequentialModel
from utils.entmax_and_losses import compute_full_catalog_loss


class BSARecLayer(nn.Module):
    def __init__(self, emb_size: int, num_heads: int, dropout: float, omega: int, alpha_freq: float):
        super().__init__()
        assert emb_size % num_heads == 0
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.d_k = emb_size // num_heads
        self.omega = omega
        self.alpha_freq = alpha_freq

        # Standard Multi-Head Self-Attention (Softmax)
        self.W_q = nn.Linear(emb_size, emb_size)
        self.W_k = nn.Linear(emb_size, emb_size)
        self.W_v = nn.Linear(emb_size, emb_size)
        self.W_o = nn.Linear(emb_size, emb_size)
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)
        self.ln_attn = nn.LayerNorm(emb_size, eps=1e-12)

        # Frequency Rescaler (LFC + beta * HFC)
        self.sqrt_beta = nn.Parameter(torch.randn(1, 1, emb_size) * 0.02 + 1.0)
        self.freq_drop = nn.Dropout(dropout)
        self.ln_freq = nn.LayerNorm(emb_size, eps=1e-12)

        # Point-wise Feed-Forward (GELU)
        self.ffn1 = nn.Linear(emb_size, emb_size * 4)
        self.ffn2 = nn.Linear(emb_size * 4, emb_size)
        self.ffn_drop = nn.Dropout(dropout)
        self.ln_ffn = nn.LayerNorm(emb_size, eps=1e-12)

    def _split_heads(self, x):
        B, L, _ = x.shape
        return x.view(B, L, self.num_heads, self.d_k).transpose(1, 2)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor, valid_mask: torch.Tensor):
        B, L, D = x.shape
        x_masked = x * valid_mask

        # Branch 1: Standard Softmax Multi-Head Self-Attention
        q = self._split_heads(self.W_q(x_masked))
        k = self._split_heads(self.W_k(x_masked))
        v = self._split_heads(self.W_v(x_masked))
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        scores = scores.masked_fill(attn_mask == 0, -1e9)
        attn = F.softmax(scores, dim=-1)
        attn = attn.masked_fill(attn_mask == 0, 0.0)
        attn_out = torch.matmul(self.attn_drop(attn), v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        attn_out = self.ln_attn(x_masked + self.out_drop(self.W_o(attn_out)))

        # Branch 2: Frequency Rescaler via 1D FFT
        x_fft = torch.fft.rfft(x_masked, dim=1, norm='ortho')
        freq_len = x_fft.shape[1]
        c = min(self.omega, freq_len)
        lfc_fft = x_fft.clone()
        lfc_fft[:, c:, :] = 0
        lfc = torch.fft.irfft(lfc_fft, n=L, dim=1, norm='ortho')
        hfc = x_masked - lfc
        freq_out = lfc + (self.sqrt_beta ** 2) * hfc
        freq_out = self.ln_freq(x_masked + self.freq_drop(freq_out))

        # Fusion + Deep FFN
        fused = self.alpha_freq * freq_out + (1.0 - self.alpha_freq) * attn_out
        out = self.ln_ffn(fused + self.ffn_drop(self.ffn2(F.gelu(self.ffn1(fused)))))
        return out * valid_mask, attn


class BSARec(SequentialModel):
    reader = 'SeqReader'
    runner = 'BaseRunner'
    extra_log_args = ['omega', 'alpha_freq', 'loss_type']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64, help='Size of embedding vectors.')
        parser.add_argument('--num_layers', type=int, default=2, help='Number of BSARec blocks.')
        parser.add_argument('--num_heads', type=int, default=2, help='Number of attention heads.')
        parser.add_argument('--omega', type=int, default=5, help='Low-frequency cutoff c in FFT.')
        parser.add_argument('--alpha_freq', type=float, default=0.3, help='Weight of frequency branch (1 - gamma).')
        parser.add_argument('--loss_type', type=str, default='ce', help='Loss type: ce, focal, or bpr.')
        parser.add_argument('--focal_tau', type=float, default=6.0, help='Focal tau when loss_type=focal.')
        parser.add_argument('--emb_dropout', type=float, default=-1.0, help='Embedding dropout (-1 uses dropout).')
        return SequentialModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size = args.emb_size
        self.max_his = args.history_max
        self.num_layers = args.num_layers
        self.num_heads = args.num_heads
        self.omega = args.omega
        self.alpha_freq = args.alpha_freq
        self.loss_type = args.loss_type
        self.focal_tau = args.focal_tau
        self.emb_dropout = self.dropout if args.emb_dropout < 0 else args.emb_dropout
        self.len_range = torch.from_numpy(np.arange(self.max_his)).to(self.device)
        self._define_params()
        self.apply(self.init_weights)
        with torch.no_grad():
            self.i_embeddings.weight[0].zero_()
            self.p_embeddings.weight[0].zero_()

    def _define_params(self):
        self.i_embeddings = nn.Embedding(self.item_num, self.emb_size, padding_idx=0)
        self.p_embeddings = nn.Embedding(self.max_his + 1, self.emb_size, padding_idx=0)
        self.emb_ln = nn.LayerNorm(self.emb_size, eps=1e-12)
        self.emb_drop = nn.Dropout(self.emb_dropout)
        self.blocks = nn.ModuleList([
            BSARecLayer(self.emb_size, self.num_heads, self.dropout, self.omega, self.alpha_freq)
            for _ in range(self.num_layers)
        ])

    def encode_sequence(self, history: torch.Tensor, lengths: torch.Tensor):
        B, L = history.shape
        valid_his = (history > 0).long()
        valid_mask = valid_his[:, :, None].float()

        position = (lengths[:, None] - self.len_range[None, :L]) * valid_his
        x = self.i_embeddings(history) + self.p_embeddings(position)
        x = self.emb_drop(self.emb_ln(x)) * valid_mask

        causality = torch.tril(torch.ones((1, 1, L, L), device=history.device, dtype=torch.bool))
        key_valid = (valid_his > 0).view(B, 1, 1, L)
        attn_mask = causality & key_valid

        attn_list = []
        for blk in self.blocks:
            x, attn = blk(x, attn_mask, valid_mask)
            attn_list.append(attn)

        his_vector = x[torch.arange(B, device=history.device), lengths - 1, :]
        return his_vector, x, attn_list

    def forward(self, feed_dict):
        self.check_list = []
        i_ids = feed_dict['item_id']
        history = feed_dict['history_items']
        lengths = feed_dict['lengths']
        B = history.shape[0]

        his_vector, seq_repr, _ = self.encode_sequence(history, lengths)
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
