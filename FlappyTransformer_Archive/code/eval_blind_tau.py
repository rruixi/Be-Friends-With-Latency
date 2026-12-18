"""Experiment: Removing God-View (Oracle tau) — Realistic Latency Estimation vs Jitter Buffer.

Compares 5 strategies on LatencyTransformer (200 pipes, 0..70ms uniform jitter,
LosslessDelayChannel, 40 birds x 8 runs = 320 birds per point):

  1. Oracle tau (no buffer)       : unrealistic God-view, feeds exact current tau(t)
  2. Lagged probe (no buffer)     : realistic 50ms measurement lag, feeds tau(t - 50ms)
  3. EMA estimator (no buffer)    : smoothed online estimator (alpha=0.05)
  4. Fixed mean 35ms (no buffer)  : blind to jitter, always feeds mean 35ms
  5. 60ms Jitter Buffer (blind!)  : d_eff = max(60ms, raw), always feeds constant tau_in = 60ms
                                    (NO oracle needed at all!)
"""
import os
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env import FlappyEnv5ms, LosslessDelayChannel
from model import LatencyTransformer

BASE_DIR = "E:/BeFriendsWithLatency/flappy_transformer"
WEIGHTS_PATH = f"{BASE_DIR}/flappy_transformer.pt"
OUT_DIR = f"{BASE_DIR}/results_blind"
os.makedirs(OUT_DIR, exist_ok=True)

N_DELAYS = 15
MAXD = N_DELAYS - 1
HIST_LEN = 16
MAX_SCORE = 200
MAX_STEPS = 40000
N_RUNS = 8
N_ENVS = 40


@torch.no_grad()
def eval_blind_modes(model, device, periods, modes, raw_scheds):
    configs = [(p, m) for p in periods for m in modes]
    n_cfg = len(configs)
    group_size = N_RUNS * N_ENVS
    total_birds = n_cfg * group_size

    env = FlappyEnv5ms(num_envs=total_birds, seed=5000, max_steps=MAX_STEPS, max_score=MAX_SCORE)
    channel = LosslessDelayChannel(num_envs=total_birds, max_delay_frames=MAXD)
    obs = env.reset()

    # Precompute frame schedules per config
    cfg_frames = []
    for seg_len, mode in configs:
        raw = raw_scheds[seg_len]  # (N_RUNS, n_seg, N_ENVS)
        d_ms = np.maximum(raw, 60.0) if mode == "buf60_blind" else raw
        f = np.clip(np.rint(d_ms / 5.0), 0, MAXD).astype(np.int32)
        cfg_frames.append(np.transpose(f, (1, 0, 2)).reshape(f.shape[1], group_size))

    hist = np.zeros((total_birds, HIST_LEN, 5), dtype=np.float32)
    prev_act = np.zeros(total_birds, dtype=np.float32)
    cur_delay = np.zeros(total_birds, dtype=np.int32)
    tau_in_frames = np.zeros(total_birds, dtype=np.float32)

    # State for EMA estimator
    ema_state = np.full(total_birds, 7.0, dtype=np.float32)  # init at 35ms (7 frames)
    lag_steps = 10  # 50ms realistic RTT measurement lag

    t0 = time.perf_counter()
    print(f"Running Blind-Tau Benchmark ({len(configs)} configs x {group_size} birds = {total_birds} birds, max 200 pipes)...", flush=True)

    for step in range(MAX_STEPS):
        alive_idx = np.flatnonzero(env.alive & (env.score < MAX_SCORE))
        if len(alive_idx) == 0:
            break
        if step % 5000 == 0:
            print(f"  step {step:5d}/{MAX_STEPS} | active={len(alive_idx):5d}/{total_birds} | elapsed={time.perf_counter()-t0:5.1f}s", flush=True)

        for ci, (seg_len, mode) in enumerate(configs):
            s0 = ci * group_size
            s1 = s0 + group_size
            n_seg = cfg_frames[ci].shape[0]
            k = min(step // seg_len, n_seg - 1)
            d_now = cfg_frames[ci][k]
            cur_delay[s0:s1] = d_now

            if mode == "oracle":
                tau_in_frames[s0:s1] = d_now
            elif mode == "lagged":
                k_lag = min(max(0, step - lag_steps) // seg_len, n_seg - 1)
                tau_in_frames[s0:s1] = cfg_frames[ci][k_lag]
            elif mode == "ema":
                ema_state[s0:s1] = 0.95 * ema_state[s0:s1] + 0.05 * d_now
                tau_in_frames[s0:s1] = ema_state[s0:s1]
            elif mode == "fixed35":
                tau_in_frames[s0:s1] = 7.0  # 35ms
            elif mode == "buf60_blind":
                tau_in_frames[s0:s1] = 12.0  # constant 60ms (no oracle needed!)

        hist[alive_idx, :-1, :] = hist[alive_idx, 1:, :]
        hist[alive_idx, -1, :4] = obs[alive_idx]
        hist[alive_idx, -1, 4] = prev_act[alive_idx]

        tau_norm = (tau_in_frames[alive_idx] / MAXD).astype(np.float32)
        act = np.zeros(total_birds, dtype=np.int32)
        chunk = 4096
        for start in range(0, len(alive_idx), chunk):
            sub = alive_idx[start : start + chunk]
            seq_t = torch.from_numpy(hist[sub]).to(device)
            tau_t = torch.from_numpy(tau_norm[start : start + chunk]).to(device)
            prob = torch.sigmoid(model(seq_t, tau_t)).cpu().numpy()
            act[sub] = (prob > 0.5).astype(np.int32)

        prev_act[alive_idx] = act[alive_idx].astype(np.float32)
        obs, done = env.step(channel.push_and_pop(act, cur_delay))
        if done:
            break

    print(f"Done in {time.perf_counter()-t0:.1f}s!", flush=True)
    scores_all = env.score.reshape(n_cfg, N_RUNS, N_ENVS).mean(axis=2)
    return {cfg: scores_all[ci] for ci, cfg in enumerate(configs)}


def plot_blind_results(res, periods):
    fig, ax = plt.subplots(figsize=(11.5, 6.0), dpi=160)
    x_sec = np.array(periods, dtype=np.float32) * 0.005
    labels = ["25ms", "0.2s", "0.5s", "1s", "2s", "5s"]

    styles = [
        ("buf60_blind", "60ms Jitter Buffer (blind: constant tau_in=60ms)", "o-", "#184775", 2.6),
        ("oracle",      "Oracle tau (unrealistic God-view, no buffer)",    "s--", "#2e7d32", 2.0),
        ("lagged",      "Lagged probe (50ms measurement lag, no buffer)",  "^-.", "#dd6b20", 2.0),
        ("ema",         "EMA estimator (online smoothed tau, no buffer)",  "v:", "#805ad5", 2.0),
        ("fixed35",     "Blind fixed mean (constant tau_in=35ms)",         "x-", "#c44133", 2.0),
    ]

    for mode, lbl, fmt, col, lw in styles:
        means = [res[(p, mode)].mean() for p in periods]
        stds = [res[(p, mode)].std() for p in periods]
        ax.errorbar(x_sec, means, yerr=stds, fmt=fmt, color=col, lw=lw, capsize=3, ms=6, label=lbl)

    ax.set_xscale("log")
    ax.set_xticks(x_sec)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(-5, 215)
    ax.set_xlabel("How often raw delay (0~70ms) is re-sampled (log scale)", fontsize=11)
    ax.set_ylabel("Mean pipes passed (40 birds, 8 runs, max 200)", fontsize=11)
    ax.set_title("Removing God-View: Realistic Latency Estimation vs Blind 60ms Jitter Buffer",
                 fontsize=13, fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="center right", fontsize=9, framealpha=0.92)

    fig.tight_layout()
    out = f"{OUT_DIR}/transformer_200_blind_tau.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}", flush=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LatencyTransformer().to(device)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device, weights_only=True))
    model.eval()

    periods = [5, 40, 100, 200, 400, 1000]
    modes = ["buf60_blind", "oracle", "lagged", "ema", "fixed35"]

    raw_scheds = {}
    for p in periods:
        rng = np.random.default_rng(7000 + p)
        n_seg = max(1, MAX_STEPS // p) + 1
        raw_scheds[p] = rng.uniform(0.0, 70.0, size=(N_RUNS, n_seg, N_ENVS)).astype(np.float32)

    res = eval_blind_modes(model, device, periods, modes, raw_scheds)

    print("\n=== Summary Table (Mean Pipes / 200) ===", flush=True)
    header = f"{'Period':>8s} | {'Buf60(Blind)':>12s} | {'Oracle':>8s} | {'Lag50ms':>8s} | {'EMA':>8s} | {'Fixed35':>8s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for p in periods:
        row = [res[(p, m)].mean() for m in modes]
        print(f"{p*5:6d}ms | {row[0]:12.1f} | {row[1]:8.1f} | {row[2]:8.1f} | {row[3]:8.1f} | {row[4]:8.1f}", flush=True)

    plot_blind_results(res, periods)
    save_dict = {"periods": np.array(periods)}
    for m in modes:
        save_dict[f"{m}_mean"] = np.array([res[(p, m)].mean() for p in periods])
        save_dict[f"{m}_std"] = np.array([res[(p, m)].std() for p in periods])
    np.savez(f"{OUT_DIR}/transformer_200_blind_tau.npz", **save_dict)


if __name__ == "__main__":
    main()
