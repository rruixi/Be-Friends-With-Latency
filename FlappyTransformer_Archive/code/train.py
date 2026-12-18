"""Collect multi-style, multi-latency expert history trajectories and train
LatencyTransformer on RTX 5070 Ti.
"""
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from env import FlappyEnv5ms, LosslessDelayChannel
from model import LatencyTransformer

SAVE_PATH = "E:/BeFriendsWithLatency/flappy_transformer/flappy_transformer.pt"
N_DELAYS = 15   # 0..70ms (5ms step)
MAXD = N_DELAYS - 1
HIST_LEN = 16   # 80ms history window


def collect_delayed_diverse_expert(delay_frames, num_envs=40, max_steps=2000, seed_base=100):
    """Collect (seq[H, 5], tau, act) using diverse styles with exact forward prediction."""
    env = FlappyEnv5ms(num_envs=num_envs, seed=seed_base + delay_frames, max_steps=max_steps)
    channel = LosslessDelayChannel(num_envs=num_envs, max_delay_frames=MAXD)
    obs = env.reset()
    rng = np.random.default_rng(seed_base + 500 + delay_frames)

    steps_up = int(np.floor(-env.flap_vel / env.gravity))
    apex_rise = float(sum(env.flap_vel + k * env.gravity for k in range(steps_up + 1)))

    # Per-bird diverse styles (same distribution as 0ms DiversePerfectExpert)
    target_dy = rng.uniform(-0.048, -0.022, size=num_envs).astype(np.float32)
    vel_gate = rng.uniform(-0.0006, 0.0010, size=num_envs).astype(np.float32)
    jitter_std = rng.uniform(0.001, 0.0035, size=num_envs).astype(np.float32)

    # Rolling history buffer: (N, H, 5) where last col is prev_act
    hist = np.zeros((num_envs, HIST_LEN, 5), dtype=np.float32)
    prev_act = np.zeros(num_envs, dtype=np.float32)
    delay_arr = np.full(num_envs, delay_frames, dtype=np.int32)
    tau_val = np.float32(delay_frames / MAXD)

    seqs, taus, acts = [], [], []
    # Subsample negative (act=0) frames so dataset is compact and balanced-friendly
    for step in range(max_steps):
        # Update history with current obs and previous issued action
        hist[:, :-1, :] = hist[:, 1:, :]
        hist[:, -1, :4] = obs
        hist[:, -1, 4] = prev_act

        # Forward-predict state at t + delay_frames using in-flight pending actions
        pred_y = env.bird_y.copy()
        pred_v = env.bird_vel.copy()
        pred_cd = env.cooldown.copy()
        for f in range(delay_frames):
            can = pred_cd == 0
            fl = (channel.pending[f] == 1) & can
            pred_cd = np.where(fl, env.cooldown_steps, np.maximum(0, pred_cd - 1))
            pred_v = np.where(fl, env.flap_vel, pred_v + env.gravity)
            pred_y = pred_y + pred_v

        pred_dy = pred_y - env.gap_center
        upper_safe = (pred_dy + apex_rise) < (env.gap_half + 0.018)
        lower_emergency = pred_dy < (-env.gap_half + 0.016)
        noise = rng.normal(0.0, jitter_std).astype(np.float32)
        want_flap = (pred_dy < (target_dy + noise)) & (pred_v <= vel_gate)
        act = ((lower_emergency | (want_flap & upper_safe)) & (pred_cd == 0)).astype(np.int32)

        if step >= HIST_LEN:
            alive = env.alive
            # Keep ALL positive (flap=1) samples + 15% of negative (flap=0) samples
            keep = alive & ((act == 1) | (rng.random(num_envs) < 0.15))
            if np.any(keep):
                seqs.append(hist[keep].copy())
                taus.append(np.full(int(keep.sum()), tau_val, dtype=np.float32))
                acts.append(act[keep].astype(np.float32))

        prev_act = act.astype(np.float32)
        exec_act = channel.push_and_pop(act, delay_arr)
        obs, done = env.step(exec_act)
        if done:
            break

    return np.concatenate(seqs, axis=0), np.concatenate(taus, axis=0), np.concatenate(acts, axis=0)


@torch.no_grad()
def eval_static(model, device, delay_frames, num_envs=80, max_steps=12000, threshold=0.5):
    env = FlappyEnv5ms(num_envs=num_envs, seed=2026 + delay_frames, max_steps=max_steps)
    channel = LosslessDelayChannel(num_envs=num_envs, max_delay_frames=MAXD)
    obs = env.reset()
    hist = np.zeros((num_envs, HIST_LEN, 5), dtype=np.float32)
    prev_act = np.zeros(num_envs, dtype=np.float32)
    delay_arr = np.full(num_envs, delay_frames, dtype=np.int32)
    tau_t = torch.full((num_envs,), delay_frames / MAXD, dtype=torch.float32, device=device)

    while True:
        hist[:, :-1, :] = hist[:, 1:, :]
        hist[:, -1, :4] = obs
        hist[:, -1, 4] = prev_act

        seq_t = torch.from_numpy(hist).to(device)
        prob = torch.sigmoid(model(seq_t, tau_t)).cpu().numpy()
        act = (prob > threshold).astype(np.int32)
        prev_act = act.astype(np.float32)

        exec_act = channel.push_and_pop(act, delay_arr)
        obs, done = env.step(exec_act)
        if done:
            break
    return float(env.score.mean()), float(env.alive.mean() * 100.0)


def main():
    t0 = time.perf_counter()
    print("1) Collecting 15-delay diverse expert trajectories (0..70ms)...")
    all_seq, all_tau, all_act = [], [], []
    for d in range(N_DELAYS):
        s, t, a = collect_delayed_diverse_expert(d, num_envs=40, max_steps=2000)
        all_seq.append(s)
        all_tau.append(t)
        all_act.append(a)
    X_seq = np.concatenate(all_seq, axis=0)
    X_tau = np.concatenate(all_tau, axis=0)
    Y_act = np.concatenate(all_act, axis=0)
    pos_rate = float(Y_act.mean())
    print(f"   Collected {len(Y_act):,} samples (pos_rate={pos_rate*100:.2f}%) in {time.perf_counter()-t0:.1f}s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LatencyTransformer(
        obs_dim=4, hist_len=HIST_LEN, d_model=128, n_layers=4, n_heads=4, d_ff=256, use_tau=True
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"2) Training LatencyTransformer ({n_params:,} params) on {device}...")

    ds = TensorDataset(
        torch.from_numpy(X_seq),
        torch.from_numpy(X_tau),
        torch.from_numpy(Y_act),
    )
    loader = DataLoader(ds, batch_size=512, shuffle=True, drop_last=True)

    pos_weight = torch.tensor([(1.0 - pos_rate) / max(pos_rate, 1e-5)], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 15
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    t_tr = time.perf_counter()
    model.train()
    for ep in range(1, epochs + 1):
        tot, nb = 0.0, 0
        for bs, bt, by in loader:
            bs, bt, by = bs.to(device), bt.to(device), by.to(device)
            logits = model(bs, bt)
            loss = F.binary_cross_entropy_with_logits(logits, by, pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            nb += 1
        sched.step()
        if ep in (1, 3, 5, 10, 15):
            print(f"   epoch {ep:2d}/{epochs}: loss={tot/nb:.4f}")
    print(f"   Training done in {time.perf_counter()-t_tr:.1f}s")

    torch.save(model.state_dict(), SAVE_PATH)
    print(f"   Saved weights to {SAVE_PATH}")

    model.eval()
    print("3) Quick static matched evaluation (80 birds, max 50 pipes):")
    for d in [0, 4, 7, 10, 14]:
        sc, surv = eval_static(model, device, d)
        print(f"   delay={d*5:2d}ms: mean_score={sc:5.2f}/50, survival={surv:5.1f}%")


if __name__ == "__main__":
    main()
