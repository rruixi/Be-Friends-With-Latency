"""Full 200-pipe benchmark suite for LatencyTransformer (RTX 5070 Ti).

Outputs to E:/BeFriendsWithLatency/flappy_transformer/results_200/:
  1. transformer_200_15x15_heatmap.png
  2. transformer_200_jitter_buffer.png
  3. transformer_200_amplitude_vs_score.png (with Power-Hinge fit)
  4. transformer_200_all.npz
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
OUT_DIR = f"{BASE_DIR}/results_200"
os.makedirs(OUT_DIR, exist_ok=True)

N_DELAYS = 15
MAXD = N_DELAYS - 1
HIST_LEN = 16
MAX_SCORE = 200
MAX_STEPS = 40000


@torch.no_grad()
def run_15x15_200(model, device, birds_per_cell=20):
    n_cells = N_DELAYS * N_DELAYS
    total_birds = n_cells * birds_per_cell
    env = FlappyEnv5ms(num_envs=total_birds, seed=2026, max_steps=MAX_STEPS, max_score=MAX_SCORE)
    channel = LosslessDelayChannel(num_envs=total_birds, max_delay_frames=MAXD)
    obs = env.reset()

    tau_in_f = np.repeat(np.repeat(np.arange(N_DELAYS), N_DELAYS), birds_per_cell).astype(np.float32)
    real_d_f = np.repeat(np.tile(np.arange(N_DELAYS), N_DELAYS), birds_per_cell).astype(np.int32)
    tau_norm = (tau_in_f / MAXD).astype(np.float32)

    hist = np.zeros((total_birds, HIST_LEN, 5), dtype=np.float32)
    prev_act = np.zeros(total_birds, dtype=np.float32)

    t0 = time.perf_counter()
    print(f"\n[Exp 1/3] 15x15 Heatmap (200 pipes, {total_birds} birds)...", flush=True)
    for step in range(MAX_STEPS):
        alive_idx = np.flatnonzero(env.alive & (env.score < MAX_SCORE))
        if len(alive_idx) == 0:
            break
        if step % 5000 == 0:
            print(f"  step {step:5d}/{MAX_STEPS} | active={len(alive_idx):4d}/{total_birds} | {time.perf_counter()-t0:5.1f}s", flush=True)

        hist[alive_idx, :-1, :] = hist[alive_idx, 1:, :]
        hist[alive_idx, -1, :4] = obs[alive_idx]
        hist[alive_idx, -1, 4] = prev_act[alive_idx]

        act = np.zeros(total_birds, dtype=np.int32)
        chunk = 4096
        for start in range(0, len(alive_idx), chunk):
            sub = alive_idx[start : start + chunk]
            seq_t = torch.from_numpy(hist[sub]).to(device)
            tau_t = torch.from_numpy(tau_norm[sub]).to(device)
            prob = torch.sigmoid(model(seq_t, tau_t)).cpu().numpy()
            act[sub] = (prob > 0.5).astype(np.int32)

        prev_act[alive_idx] = act[alive_idx].astype(np.float32)
        obs, done = env.step(channel.push_and_pop(act, real_d_f))
        if done:
            break

    scores = env.score.reshape(N_DELAYS, N_DELAYS, birds_per_cell).mean(axis=2)
    print(f"  Done in {time.perf_counter()-t0:.1f}s | diag mean={np.diag(scores).mean():.1f}/200, min={np.diag(scores).min():.1f}", flush=True)
    return scores


@torch.no_grad()
def eval_jitter_configs(model, device, configs, raw_scheds, n_runs, n_envs, tag=""):
    n_cfg = len(configs)
    group_size = n_runs * n_envs
    total_birds = n_cfg * group_size

    env = FlappyEnv5ms(num_envs=total_birds, seed=3000, max_steps=MAX_STEPS, max_score=MAX_SCORE)
    channel = LosslessDelayChannel(num_envs=total_birds, max_delay_frames=MAXD)
    obs = env.reset()

    cfg_frames = []
    for seg_len, depth_ms in configs:
        raw = raw_scheds[seg_len]
        d_ms = np.maximum(raw, float(depth_ms))
        f = np.clip(np.rint(d_ms / 5.0), 0, MAXD).astype(np.int32)
        cfg_frames.append(np.transpose(f, (1, 0, 2)).reshape(f.shape[1], group_size))

    hist = np.zeros((total_birds, HIST_LEN, 5), dtype=np.float32)
    prev_act = np.zeros(total_birds, dtype=np.float32)
    cur_delay = np.zeros(total_birds, dtype=np.int32)

    t0 = time.perf_counter()
    for step in range(MAX_STEPS):
        alive_idx = np.flatnonzero(env.alive & (env.score < MAX_SCORE))
        if len(alive_idx) == 0:
            break
        if step % 5000 == 0:
            print(f"  [{tag}] step {step:5d}/{MAX_STEPS} | active={len(alive_idx):5d}/{total_birds} | {time.perf_counter()-t0:5.1f}s", flush=True)

        for ci, (seg_len, _) in enumerate(configs):
            k = min(step // seg_len, cfg_frames[ci].shape[0] - 1)
            cur_delay[ci * group_size : (ci + 1) * group_size] = cfg_frames[ci][k]

        hist[alive_idx, :-1, :] = hist[alive_idx, 1:, :]
        hist[alive_idx, -1, :4] = obs[alive_idx]
        hist[alive_idx, -1, 4] = prev_act[alive_idx]

        tau_norm = (cur_delay[alive_idx] / MAXD).astype(np.float32)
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

    scores_all = env.score.reshape(n_cfg, n_runs, n_envs).mean(axis=2)
    return {cfg: scores_all[ci] for ci, cfg in enumerate(configs)}


@torch.no_grad()
def run_amplitude_200(model, device, n_runs=150, n_envs=40, block=40):
    rng = np.random.default_rng(2026)
    n_seg = MAX_STEPS // block
    sigmas = rng.uniform(0.0, 35.0, size=n_runs).astype(np.float32)
    u = rng.uniform(-1.0, 1.0, size=(n_runs, n_seg, n_envs)).astype(np.float32)
    raw_ms = np.clip(35.0 + sigmas[:, None, None] * u, 0.0, 70.0)
    frames = np.clip(np.rint(raw_ms / 5.0), 0, MAXD).astype(np.int32)
    A_vals = (frames.astype(np.float32) * 5.0).std(axis=1).mean(axis=1)

    total_birds = n_runs * n_envs
    sched = np.transpose(frames, (1, 0, 2)).reshape(n_seg, total_birds)
    env = FlappyEnv5ms(num_envs=total_birds, seed=4000, max_steps=MAX_STEPS, max_score=MAX_SCORE)
    channel = LosslessDelayChannel(num_envs=total_birds, max_delay_frames=MAXD)
    obs = env.reset()

    hist = np.zeros((total_birds, HIST_LEN, 5), dtype=np.float32)
    prev_act = np.zeros(total_birds, dtype=np.float32)

    t0 = time.perf_counter()
    print(f"\n[Exp 3/3] Amplitude Scatter (200 pipes, {n_runs} eps x {n_envs} birds = {total_birds})...", flush=True)
    for step in range(MAX_STEPS):
        alive_idx = np.flatnonzero(env.alive & (env.score < MAX_SCORE))
        if len(alive_idx) == 0:
            break
        if step % 5000 == 0:
            print(f"  step {step:5d}/{MAX_STEPS} | active={len(alive_idx):5d}/{total_birds} | {time.perf_counter()-t0:5.1f}s", flush=True)

        seg_k = min(step // block, n_seg - 1)
        cur_delay = sched[seg_k]

        hist[alive_idx, :-1, :] = hist[alive_idx, 1:, :]
        hist[alive_idx, -1, :4] = obs[alive_idx]
        hist[alive_idx, -1, 4] = prev_act[alive_idx]

        tau_norm = (cur_delay[alive_idx] / MAXD).astype(np.float32)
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

    scores = env.score.reshape(n_runs, n_envs).mean(axis=1)
    print(f"  Done in {time.perf_counter()-t0:.1f}s | score min={scores.min():.1f}, median={np.median(scores):.1f}, max={scores.max():.1f}", flush=True)
    return A_vals, scores, sigmas


def plot_15x15(scores):
    fig, ax = plt.subplots(figsize=(9.5, 8.2), dpi=160)
    labels = [f"{d*5}ms" for d in range(N_DELAYS)]
    im = ax.imshow(scores, cmap="Blues", vmin=0, vmax=MAX_SCORE)
    ax.plot([0, MAXD], [0, MAXD], "r--", alpha=0.55, lw=1.2)
    ax.set_xticks(range(N_DELAYS)); ax.set_xticklabels(labels, rotation=45, fontsize=9)
    ax.set_yticks(range(N_DELAYS)); ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Actual environment action delay (ms)", fontsize=11)
    ax.set_ylabel("tau_in: latency fed to LatencyTransformer (ms)", fontsize=11)
    ax.set_title("LatencyTransformer (200 Pipes): 15x15 (tau_in vs real delay)", fontsize=13, fontweight="bold")
    cmap = plt.get_cmap("Blues")
    for i in range(N_DELAYS):
        for j in range(N_DELAYS):
            val = scores[i, j]
            r, g, b, _ = cmap(min(max(val / MAX_SCORE, 0.0), 1.0))
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
            col = "white" if lum < 0.45 else ("black" if val > 1.0 else "#8d99ae")
            ax.text(j, i, f"{val:.0f}", ha="center", va="center", color=col,
                    fontsize=7.5, fontweight="bold" if i == j else "normal")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Average Pipes Passed (Max = 200, 20 birds/cell)")
    fig.tight_layout()
    out = f"{OUT_DIR}/transformer_200_15x15_heatmap.png"
    fig.savefig(out); plt.close(fig)
    print(f"Saved {out}", flush=True)


def plot_jitter_buffer(sweep_res, periods, depth_res, depths):
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=160)
    x_sec = np.array(periods, dtype=np.float32) * 0.005
    labels = ["25ms", "0.2s", "0.5s", "1s", "2s", "5s", "200s"]

    p0_m = np.array([sweep_res[(p, 0)].mean() for p in periods])
    p0_s = np.array([sweep_res[(p, 0)].std() for p in periods])
    p60_m = np.array([sweep_res[(p, 60)].mean() for p in periods])
    p60_s = np.array([sweep_res[(p, 60)].std() for p in periods])
    p70_m = np.array([sweep_res[(p, 70)].mean() for p in periods])

    axes[0].axhline(p70_m.mean(), color="#c44133", lw=1.6, alpha=0.85,
                    label=f"jitter buffer: tau = max(70, raw) -> constant 70ms ({p70_m.mean():.1f})")
    axes[0].errorbar(x_sec, p0_m, yerr=p0_s, fmt="s--", color="#7a95ad", capsize=3, lw=1.8,
                     label="no buffer (raw 0~70ms)")
    axes[0].errorbar(x_sec, p60_m, yerr=p60_s, fmt="o-", color="#184775", capsize=3, lw=2.2,
                     label="jitter buffer: tau = max(60, raw)")
    for x, m0, m60 in zip(x_sec, p0_m, p60_m):
        diff = m60 - m0
        if abs(diff) >= 1.5:
            axes[0].text(x, (m0 + m60) / 2.0, f"{diff:+.1f}", ha="center", va="center",
                         fontsize=8.5, fontweight="bold", color="#222222")
    axes[0].set_xscale("log")
    axes[0].set_xticks(x_sec); axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, 215)
    axes[0].set_xlabel("how often the raw delay is re-sampled (log scale)")
    axes[0].set_ylabel("mean pipes (40 birds, 8 runs, max 200)")
    axes[0].set_title("LatencyTransformer Jitter Rate Sweep (200 Pipes)", fontweight="bold")
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].legend(loc="lower right", fontsize=8.5)

    d_m = np.array([depth_res[(200, d)].mean() for d in depths])
    d_s = np.array([depth_res[(200, d)].std() for d in depths])
    axes[1].errorbar(depths[:-1], d_m[:-1], yerr=d_s[:-1], fmt="o-", color="#184775",
                     capsize=3, lw=2.2, label="measured (0~60ms)")
    axes[1].errorbar([depths[-1]], [d_m[-1]], yerr=[d_s[-1]], fmt="D", color="#c44133",
                     capsize=3, lw=2.2, label="70ms (constant tau, zero jitter)")
    axes[1].axvline(60, color="#c44133", ls=":", lw=1.2, alpha=0.8)
    for d, m in zip(depths, d_m):
        axes[1].text(d, m + 5.0, f"{m:.1f}", ha="center", fontsize=8.5, fontweight="bold",
                     color="#c44133" if d == 70 else "#184775")
    axes[1].set_ylim(0, 215)
    axes[1].set_xlabel("jitter-buffer depth (ms)")
    axes[1].set_ylabel("mean pipes (jitter every 1s, 8 runs, max 200)")
    axes[1].set_title("Buffer depth at 1s jitter (200 Pipes)", fontweight="bold")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    out = f"{OUT_DIR}/transformer_200_jitter_buffer.png"
    fig.savefig(out); plt.close(fig)
    print(f"Saved {out}", flush=True)


def plot_amplitude_200(A_vals, scores):
    A = A_vals.astype(np.float64)
    y = scores.astype(np.float64)
    # Fit Power-Hinge: 200 - c * max(0, A - a0)^p
    best = (1e18, None)
    for a0 in np.linspace(3.0, 14.0, 111):
        for p in np.linspace(0.8, 3.0, 45):
            xp = np.maximum(0.0, A - a0) ** p
            denom = np.sum(xp ** 2)
            if denom < 1e-9:
                continue
            c = np.sum((MAX_SCORE - y) * xp) / denom
            pred = np.clip(MAX_SCORE - c * xp, 0.0, MAX_SCORE)
            err = np.sum((y - pred) ** 2)
            if err < best[0]:
                best = (err, (a0, p, c, pred))
    a0, p, c, pred = best[1]
    r2 = 1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    rx = np.argsort(np.argsort(A)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    spearman_r = float(np.corrcoef(rx, ry)[0, 1])

    bins = np.linspace(A.min(), A.max(), 7)
    bx, by = [], []
    for i in range(len(bins) - 1):
        mask = (A >= bins[i]) & (A <= bins[i + 1])
        if np.any(mask):
            bx.append(float(np.median(A[mask])))
            by.append(float(np.median(y[mask])))

    fig = plt.figure(figsize=(10.5, 7.2), dpi=160)
    gs = fig.add_gridspec(2, 2, width_ratios=(4.2, 1.0), height_ratios=(4.2, 1.0),
                          wspace=0.06, hspace=0.06)
    ax = fig.add_subplot(gs[0, 0])
    ax_x = fig.add_subplot(gs[1, 0], sharex=ax)
    ax_y = fig.add_subplot(gs[0, 1], sharey=ax)

    ax.scatter(A, y, s=26, alpha=0.68, color="#4f789c", edgecolors="none")
    xs = np.linspace(0, A.max() * 1.03, 200)
    ys = np.clip(MAX_SCORE - c * (np.maximum(0.0, xs - a0) ** p), 0.0, MAX_SCORE)
    ax.plot(xs, ys, color="#d94e1f", lw=2.4,
            label=f"Power-Hinge: 200 - {c:.2f}·max(0, A-{a0:.1f})^{p:.2f}  (R²={r2:.3f})")
    ax.plot(bx, by, "s--", color="#111111", lw=1.6, ms=6, label="binned median")
    ax.axhline(MAX_SCORE, color="#2e7d32", ls=":", lw=1.3, alpha=0.85,
               label="flat static baseline = 200.0 (zero Jensen effect)")

    info = (
        f"150 episodes x 40 birds | 0.2s segments | max = 200 pipes\n"
        f"Spearman = {spearman_r:+.3f} | Power-Hinge R² = {r2:.4f}\n"
        f"Threshold A0 = {a0:.2f} ms | mean adaptation cost = {(y - MAX_SCORE).mean():+.1f} pipes"
    )
    ax.text(0.02, 0.03, info, transform=ax.transAxes, fontsize=8.5, family="monospace",
            va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.4", fc="#eef4fb", ec="#9eb6cf", alpha=0.92))

    ax.set_ylabel("Mean pipes per episode (40 birds, max 200)", fontsize=11)
    ax.set_title("LatencyTransformer (200 Pipes): Fluctuation Amplitude A vs Score",
                 fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.16), fontsize=8.5)
    plt.setp(ax.get_xticklabels(), visible=False)

    ax_x.hist(A, bins=22, color="#6d95b8", edgecolor="white", alpha=0.85)
    ax_x.set_xlabel("Fluctuation amplitude A [ms]", fontsize=11)
    ax_x.set_ylabel("count", fontsize=9); ax_x.grid(True, alpha=0.2)

    ax_y.hist(y, bins=22, orientation="horizontal", color="#6d95b8", edgecolor="white", alpha=0.85)
    ax_y.set_xlabel("count", fontsize=9); ax_y.grid(True, alpha=0.2)
    plt.setp(ax_y.get_yticklabels(), visible=False)

    out = f"{OUT_DIR}/transformer_200_amplitude_vs_score.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print(f"Saved {out} | A0={a0:.2f}ms, p={p:.2f}, R2={r2:.4f}, Spearman={spearman_r:+.3f}", flush=True)


def main():
    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LatencyTransformer().to(device)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device, weights_only=True))
    model.eval()

    # 1. 15x15
    scores_15x15 = run_15x15_200(model, device, birds_per_cell=20)
    plot_15x15(scores_15x15)

    # 2. Jitter & Buffer
    periods = [5, 40, 100, 200, 400, 1000, 40000]
    depths = [0, 10, 20, 30, 40, 50, 60, 70]
    n_runs, n_envs = 8, 40
    raw_scheds = {}
    for p in periods:
        rng = np.random.default_rng(1000 + p)
        n_seg = max(1, MAX_STEPS // p) + 1
        raw_scheds[p] = rng.uniform(0.0, 70.0, size=(n_runs, n_seg, n_envs)).astype(np.float32)

    print(f"\n[Exp 2/3] Jitter Rate Sweep & Buffer Depth Sweep (200 pipes)...", flush=True)
    sweep_cfgs = [(p, d) for p in periods for d in (0, 60, 70)]
    sweep_res = eval_jitter_configs(model, device, sweep_cfgs, raw_scheds, n_runs, n_envs, tag="sweep")
    for p in periods:
        m0, m60, m70 = sweep_res[(p, 0)].mean(), sweep_res[(p, 60)].mean(), sweep_res[(p, 70)].mean()
        print(f"  seg={p*5:6d}ms | plain={m0:5.1f} | buf60={m60:5.1f} ({m60-m0:+6.1f}) | const70={m70:5.1f}", flush=True)

    depth_cfgs = [(200, d) for d in depths]
    depth_res = eval_jitter_configs(model, device, depth_cfgs, raw_scheds, n_runs, n_envs, tag="depth")
    for d in depths:
        print(f"  1s jitter | depth={d:2d}ms -> {depth_res[(200, d)].mean():5.1f}±{depth_res[(200, d)].std():4.1f}", flush=True)
    plot_jitter_buffer(sweep_res, periods, depth_res, depths)

    # 3. Amplitude scatter
    A_vals, amp_scores, sigmas = run_amplitude_200(model, device, n_runs=150, n_envs=40, block=40)
    plot_amplitude_200(A_vals, amp_scores)

    np.savez(
        f"{OUT_DIR}/transformer_200_all.npz",
        scores_15x15=scores_15x15,
        periods=np.array(periods),
        depths=np.array(depths),
        p0_mean=np.array([sweep_res[(p, 0)].mean() for p in periods]),
        p60_mean=np.array([sweep_res[(p, 60)].mean() for p in periods]),
        p70_mean=np.array([sweep_res[(p, 70)].mean() for p in periods]),
        d_mean=np.array([depth_res[(200, d)].mean() for d in depths]),
        A_vals=A_vals,
        amp_scores=amp_scores,
    )
    print(f"\n=== ALL 200-PIPE EXPERIMENTS DONE in {time.perf_counter()-t_all:.1f}s! ===", flush=True)


if __name__ == "__main__":
    main()
