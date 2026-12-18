"""
Stage 2 - Step 2: Train Two 0.95M Latency-Aware Causal Transformers:
  - Model-A (zero_relabeled): Trained ONLY on 0ms expert trajectories with time-shifted
    delayed observations across tau in [0, 80] ms (mirrors Stage 1 methodology).
  - Model-B (native_multilatency): Trained on native delayed expert trajectories
    collected at tau in {0, 10, 20, 30, 40, 50, 60, 70, 80} ms, each labeled with its
    true native tau.

Both models use identical architecture, hyperparameters, and training steps so the
only variable is whether the training distribution contains high-latency risk-averse adaptation.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_transformer import LatencyAwareTransformer


def train_model(
    mode: str,
    data_path: str,
    save_path: str,
    seq_len: int = 64,
    batch_size: int = 256,
    num_steps: int = 3000,
    lr: float = 5e-4,
    device: str = "cuda",
):
    print(f"\n=== Training LatencyAwareTransformer [{mode}] ===", flush=True)
    npz = np.load(data_path)
    raw_obs = torch.from_numpy(npz["raw_obs"]).to(device)   # (N, L, 5)
    actions = torch.from_numpy(npz["actions"]).to(device)   # (N, L)
    if mode == "native_multilatency":
        delays = torch.from_numpy(npz["delay_steps"]).long().to(device)  # (N,)
    else:
        delays = None

    N, L, _ = raw_obs.shape
    max_d = 16  # 80ms

    model = LatencyAwareTransformer(in_dim=6, d_model=128, n_heads=4, d_ff=512, n_layers=4, max_seq_len=seq_len).to(device)
    print(f"Model params: {model.count_parameters():,}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_steps, eta_min=1e-5)

    t0 = time.time()
    t_offsets = torch.arange(seq_len, device=device).unsqueeze(0)  # (1, T)

    for step in range(1, num_steps + 1):
        ep_idx = torch.randint(0, N, (batch_size,), device=device)
        if mode == "native_multilatency":
            d_steps = delays[ep_idx]  # (B,)
        else:
            # Uniformly sample delay in {0, 2, 4, ..., 16} (0ms ~ 80ms)
            d_steps = torch.randint(0, 9, (batch_size,), device=device) * 2

        # Choose start index t0 >= max_d + 1 so (t - d) and (t - 1) are always valid
        start_t = torch.randint(max_d + 1, L - seq_len, (batch_size,), device=device)
        t_idx = start_t.unsqueeze(1) + t_offsets                     # (B, T)
        obs_t_idx = t_idx - d_steps.unsqueeze(1)                     # (B, T) delayed obs
        prev_act_idx = t_idx - 1                                     # (B, T) previous sent action

        b_idx = ep_idx.unsqueeze(1).expand(-1, seq_len)
        x_obs = raw_obs[b_idx, obs_t_idx]                            # (B, T, 5)
        x_prev_a = actions[b_idx, prev_act_idx].unsqueeze(-1)        # (B, T, 1)
        x_in = torch.cat([x_obs, x_prev_a], dim=-1)                  # (B, T, 6)
        y_act = actions[b_idx, t_idx]                                # (B, T)
        tau_ms = d_steps.float() * 5.0

        pred = model(x_in, tau_ms)
        # Smooth L1 + MSE on second half of window (full context) + light weight on first half
        loss_full = F.smooth_l1_loss(pred[:, seq_len // 2 :], y_act[:, seq_len // 2 :], beta=0.1)
        loss_early = F.smooth_l1_loss(pred[:, : seq_len // 2], y_act[:, : seq_len // 2], beta=0.1)
        loss = loss_full + 0.25 * loss_early

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 600 == 0 or step == num_steps:
            print(
                f"[{mode}] step={step:4d}/{num_steps} | loss={loss.item():.5f} | "
                f"lr={scheduler.get_last_lr()[0]:.2e} | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    torch.save(model.state_dict(), save_path)
    print(f"Saved {mode} checkpoint to {save_path}", flush=True)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = r"E:\BeFriendsWithLatency\WindPendulum_Stage2"
    train_model(
        mode="zero_relabeled",
        data_path=os.path.join(base, "data", "zero_expert_dataset.npz"),
        save_path=os.path.join(base, "checkpoints", "transformer_modelA_zero_relabeled.pt"),
        device=device,
    )
    train_model(
        mode="native_multilatency",
        data_path=os.path.join(base, "data", "native_experts_dataset.npz"),
        save_path=os.path.join(base, "checkpoints", "transformer_modelB_native.pt"),
        device=device,
    )


if __name__ == "__main__":
    main()
