"""Latency-Aware Causal Transformer for 200Hz Flappy Bird control.

Architecture (~0.88M params):
  - Sequence input: last H=16 steps of [obs (4D), prev_act (1D)] -> 5D per token
  - Learnable relative-time positional embedding (0..H-1)
  - Latency conditioning: SinusoidalEmbedding(tau) -> MLP -> AdaLN-Zero in every block
  - 4-layer Pre-LN Causal Transformer (d_model=128, n_heads=4, d_ff=256)
  - Binary classification head predicting P(flap = 1) at the current step
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalEmb(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # x: (B,) in [0, 1]
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=x.device, dtype=x.dtype)
            / max(1, half - 1)
        )
        args = x[:, None] * freqs[None, :] * 10.0
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class AdaLNCausalBlock(nn.Module):
    """Causal Self-Attention + FFN block with AdaLN-Zero latency conditioning."""

    def __init__(self, d_model=128, n_heads=4, d_ff=256, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        # 6 modulation parameters: (shift1, scale1, gate1, shift2, scale2, gate2)
        self.ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x, cond, attn_mask):
        s1, g1, a1, s2, g2, a2 = self.ada(cond).chunk(6, dim=-1)
        # Attention branch
        h = self.norm1(x) * (1.0 + g1[:, None, :]) + s1[:, None, :]
        h, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + a1[:, None, :] * h
        # FFN branch
        h2 = self.norm2(x) * (1.0 + g2[:, None, :]) + s2[:, None, :]
        x = x + a2[:, None, :] * self.ffn(h2)
        return x


class LatencyTransformer(nn.Module):
    def __init__(
        self,
        obs_dim=4,
        hist_len=16,
        d_model=128,
        n_layers=4,
        n_heads=4,
        d_ff=256,
        use_tau=True,
    ):
        super().__init__()
        self.hist_len = hist_len
        self.use_tau = use_tau
        self.in_proj = nn.Linear(obs_dim + 1, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, hist_len, d_model) * 0.02)

        self.tau_emb = nn.Sequential(
            SinusoidalEmb(64),
            nn.Linear(64, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList(
            [AdaLNCausalBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

        # Register causal mask (True = masked out)
        mask = torch.triu(torch.ones(hist_len, hist_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, seq, tau):
        """
        seq: (B, H, obs_dim + 1)  where last dim is [obs, prev_act]
        tau: (B,) normalized latency in [0, 1]
        returns: logits (B,)
        """
        B, H, _ = seq.shape
        x = self.in_proj(seq) + self.pos_emb[:, :H, :]
        if self.use_tau:
            cond = self.tau_emb(tau)
        else:
            cond = torch.zeros(B, x.shape[-1], device=seq.device, dtype=seq.dtype)

        mask = self.causal_mask[:H, :H]
        for blk in self.blocks:
            x = blk(x, cond, mask)
        h_last = self.final_norm(x[:, -1, :])
        return self.head(h_last).squeeze(-1)
