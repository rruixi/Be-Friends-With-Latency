"""
0.95M-Parameter Latency-Aware Causal Transformer (AdaLN-Zero)
for 200Hz Continuous Control (WindPendulum_Stage2).

Architecture mirrors Stage 1 FlappyTransformer:
  - 4-layer Pre-LN Causal Transformer
  - d_model = 128, n_heads = 4, d_ff = 512
  - AdaLN-Zero latency conditioning on tau_ms
  - Context window T = 64 frames (320ms)
  - Input per frame: [delayed_obs (5), prev_sent_action (1)] -> 6 dims
  - Output: continuous action in [-1, 1] via tanh head
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalLatencyEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, tau_ms: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(1000.0) * torch.arange(half, device=tau_ms.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = tau_ms.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


class AdaLNZeroBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(cond).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False, is_causal=False)
        x = x + gate_msa.unsqueeze(1) * attn_out

        h2 = self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.ffn(h2)
        return x


class LatencyAwareTransformer(nn.Module):
    def __init__(
        self,
        in_dim: int = 6,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 512,
        n_layers: int = 4,
        max_seq_len: int = 64,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.in_proj = nn.Linear(in_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.02)
        self.tau_emb = SinusoidalLatencyEmbedding(d_model)

        self.blocks = nn.ModuleList([AdaLNZeroBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

        mask = torch.triu(torch.full((max_seq_len, max_seq_len), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor, tau_ms: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, 6) -> [delayed_obs (5), prev_action (1)]
        tau_ms: (B,) -> scalar latency in milliseconds
        returns: (B, T) predicted continuous actions in [-1, 1]
        """
        B, T, _ = x.shape
        h = self.in_proj(x) + self.pos_emb[:, :T, :]
        cond = self.tau_emb(tau_ms)
        attn_mask = self.causal_mask[:T, :T]
        for blk in self.blocks:
            h = blk(h, cond, attn_mask)
        h = self.final_norm(h)
        return torch.tanh(self.head(h)).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = LatencyAwareTransformer()
    print(f"LatencyAwareTransformer params: {m.count_parameters():,}")
