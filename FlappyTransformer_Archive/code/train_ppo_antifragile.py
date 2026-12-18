"""Scheme A: BC-Warmstart + PPO Anti-Fragile (Domain Randomization) Training.

Starts from the pretrained LatencyTransformer (flappy_transformer.pt), attaches a
lightweight Value Head (Actor-Critic), and fine-tunes with PPO directly inside a
0..70ms randomly jittering 200Hz Flappy Bird environment WITHOUT Oracle tau
(blind fixed tau_in = 35ms).

Training details:
  - 64 parallel auto-resetting environments
  - Mixed jitter periods across envs (25ms, 200ms, 500ms, 1000ms, 2000ms, 5000ms)
    so the policy learns general jitter-resilience across all frequencies
  - Dense centering reward + pipe pass bonus (+5.0) + crash penalty (-5.0)
  - Saves best checkpoint to flappy_transformer_ppo.pt
  - After training, automatically evaluates PPO Blind vs Static Blind vs Oracle
    vs 60ms Jitter Buffer on the 200-pipe benchmark!
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env import FlappyEnv5ms, LosslessDelayChannel
from model import LatencyTransformer

BASE_DIR = "E:/BeFriendsWithLatency/flappy_transformer"
BC_WEIGHTS = f"{BASE_DIR}/flappy_transformer.pt"
PPO_WEIGHTS = f"{BASE_DIR}/flappy_transformer_ppo.pt"
OUT_DIR = f"{BASE_DIR}/results_ppo"
os.makedirs(OUT_DIR, exist_ok=True)

N_DELAYS = 15
MAXD = N_DELAYS - 1
HIST_LEN = 16


class ActorCriticTransformer(nn.Module):
    """Wraps LatencyTransformer with a lightweight Value head on the final token."""

    def __init__(self, base_model: LatencyTransformer, d_model=128):
        super().__init__()
        self.base = base_model
        self.value_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward_ac(self, seq, tau):
        B, H, _ = seq.shape
        x = self.base.in_proj(seq) + self.base.pos_emb[:, :H, :]
        if self.base.use_tau:
            cond = self.base.tau_emb(tau)
        else:
            cond = torch.zeros(B, x.shape[-1], device=seq.device, dtype=seq.dtype)
        mask = self.base.causal_mask[:H, :H]
        for blk in self.base.blocks:
            x = blk(x, cond, mask)
        h_last = self.base.final_norm(x[:, -1, :])
        logits = self.base.head(h_last).squeeze(-1)
        value = self.value_head(h_last).squeeze(-1)
        return logits, value


class AutoResetJitterEnv:
    """Vectorized 200Hz Flappy Bird with per-env auto-reset and mixed jitter periods."""

    def __init__(self, num_envs=64, seed=1234):
        self.N = num_envs
        self.env = FlappyEnv5ms(num_envs=num_envs, seed=seed, max_steps=10**9, max_score=10**9)
        self.channel = LosslessDelayChannel(num_envs=num_envs, max_delay_frames=MAXD)
        self.rng = np.random.default_rng(seed + 77)

        # Assign each env one of the 6 jitter periods
        period_choices = np.array([5, 40, 100, 200, 400, 1000], dtype=np.int32)
        self.periods = period_choices[np.arange(num_envs) % len(period_choices)]
        self.step_count = np.zeros(num_envs, dtype=np.int32)
        self.cur_delay = self.rng.integers(0, N_DELAYS, size=num_envs).astype(np.int32)

        self.hist = np.zeros((num_envs, HIST_LEN, 5), dtype=np.float32)
        self.prev_act = np.zeros(num_envs, dtype=np.float32)
        self.obs = self.env.reset()

    def get_hist(self):
        self.hist[:, :-1, :] = self.hist[:, 1:, :]
        self.hist[:, -1, :4] = self.obs
        self.hist[:, -1, 4] = self.prev_act
        return self.hist.copy()

    def step(self, act):
        self.prev_act = act.astype(np.float32)
        prev_score = self.env.score.copy()

        # Re-sample delay per env according to its jitter period
        resample = (self.step_count > 0) & ((self.step_count % self.periods) == 0)
        if np.any(resample):
            self.cur_delay[resample] = self.rng.integers(0, N_DELAYS, size=int(np.sum(resample))).astype(np.int32)
        self.step_count += 1

        exec_act = self.channel.push_and_pop(act, self.cur_delay)
        self.obs, _ = self.env.step(exec_act)

        died = ~self.env.alive
        passed = self.env.score > prev_score

        # Dense centering reward + pipe pass bonus + crash penalty
        dy = np.abs(self.env.bird_y - self.env.gap_center)
        reward = 0.02 * np.exp(-dy / 0.06)
        reward[passed] += 5.0
        reward[died] = -5.0

        ep_scores = []
        if np.any(died):
            idx = np.flatnonzero(died)
            ep_scores = self.env.score[idx].tolist()
            # Reset only dead envs
            self.env.gap_center[idx] = 0.50
            self.env.bird_y[idx] = 0.50
            self.env.bird_vel[idx] = 0.0
            self.env.pipe_x[idx] = 0.75
            self.env.cooldown[idx] = 0
            self.env.score[idx] = 0
            self.env.alive[idx] = True
            self.channel.pending[:, idx] = 0
            self.hist[idx] = 0.0
            self.prev_act[idx] = 0.0
            self.step_count[idx] = 0
            self.cur_delay[idx] = self.rng.integers(0, N_DELAYS, size=len(idx)).astype(np.int32)
            self.obs = self.env.get_obs()

        return reward.astype(np.float32), died.astype(np.float32), ep_scores


@torch.no_grad()
def quick_eval(base_model, device, periods, n_envs=20, max_score=200, max_steps=40000):
    """Fast 200-pipe blind-35ms evaluation across jitter periods."""
    base_model.eval()
    n_p = len(periods)
    total = n_p * n_envs
    env = FlappyEnv5ms(num_envs=total, seed=8888, max_steps=max_steps, max_score=max_score)
    channel = LosslessDelayChannel(num_envs=total, max_delay_frames=MAXD)
    obs = env.reset()

    rng = np.random.default_rng(9999)
    scheds = []
    for p in periods:
        n_seg = max(1, max_steps // p) + 1
        scheds.append(rng.integers(0, N_DELAYS, size=(n_seg, n_envs)).astype(np.int32))

    hist = np.zeros((total, HIST_LEN, 5), dtype=np.float32)
    prev_act = np.zeros(total, dtype=np.float32)
    cur_delay = np.zeros(total, dtype=np.int32)
    tau_const = np.full(total, 7.0 / MAXD, dtype=np.float32)

    for step in range(max_steps):
        alive_idx = np.flatnonzero(env.alive & (env.score < max_score))
        if len(alive_idx) == 0:
            break
        for pi, p in enumerate(periods):
            k = min(step // p, scheds[pi].shape[0] - 1)
            cur_delay[pi * n_envs : (pi + 1) * n_envs] = scheds[pi][k]

        hist[alive_idx, :-1, :] = hist[alive_idx, 1:, :]
        hist[alive_idx, -1, :4] = obs[alive_idx]
        hist[alive_idx, -1, 4] = prev_act[alive_idx]

        seq_t = torch.from_numpy(hist[alive_idx]).to(device)
        tau_t = torch.from_numpy(tau_const[alive_idx]).to(device)
        prob = torch.sigmoid(base_model(seq_t, tau_t)).cpu().numpy()
        act = np.zeros(total, dtype=np.int32)
        act[alive_idx] = (prob > 0.5).astype(np.int32)
        prev_act[alive_idx] = act[alive_idx].astype(np.float32)
        obs, done = env.step(channel.push_and_pop(act, cur_delay))
        if done:
            break

    scores = env.score.reshape(n_p, n_envs).mean(axis=1)
    return {p: float(scores[i]) for i, p in enumerate(periods)}


def train_ppo():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Scheme A: BC-Warmstart + PPO Anti-Fragile Training on {device} ===", flush=True)

    base_model = LatencyTransformer().to(device)
    base_model.load_state_dict(torch.load(BC_WEIGHTS, map_location=device, weights_only=True))
    ac = ActorCriticTransformer(base_model).to(device)

    # Lower LR for pretrained actor backbone, higher LR for fresh value head
    optimizer = torch.optim.Adam([
        {"params": ac.base.parameters(), "lr": 1.5e-4},
        {"params": ac.value_head.parameters(), "lr": 1e-3},
    ], eps=1e-5)

    num_envs = 64
    rollout_steps = 256  # 64 x 256 = 16,384 transitions per update
    total_updates = 120  # ~2.0M env steps
    gamma = 0.99
    gae_lambda = 0.95
    clip_eps = 0.2
    ent_coef = 0.005
    vf_coef = 0.5
    ppo_epochs = 4
    minibatch_size = 1024

    vec_env = AutoResetJitterEnv(num_envs=num_envs, seed=2026)
    tau_fixed = torch.full((num_envs,), 7.0 / MAXD, dtype=torch.float32, device=device)

    periods = [5, 40, 100, 200, 400, 1000]
    best_mean = -1.0
    train_log = []

    t0 = time.perf_counter()
    for upd in range(1, total_updates + 1):
        ac.eval()
        buf_hist = np.zeros((rollout_steps, num_envs, HIST_LEN, 5), dtype=np.float32)
        buf_act = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        buf_logp = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        buf_val = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        buf_rew = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        buf_done = np.zeros((rollout_steps, num_envs), dtype=np.float32)

        ep_scores = []
        with torch.no_grad():
            for t in range(rollout_steps):
                h = vec_env.get_hist()
                buf_hist[t] = h
                seq_t = torch.from_numpy(h).to(device)
                logits, val = ac.forward_ac(seq_t, tau_fixed)
                dist = torch.distributions.Bernoulli(logits=logits)
                action = dist.sample()
                logp = dist.log_prob(action)

                act_np = action.cpu().numpy().astype(np.int32)
                rew, done, sc = vec_env.step(act_np)
                ep_scores.extend(sc)

                buf_act[t] = act_np
                buf_logp[t] = logp.cpu().numpy()
                buf_val[t] = val.cpu().numpy()
                buf_rew[t] = rew
                buf_done[t] = done

            # Bootstrap value
            h_next = vec_env.get_hist()
            _, next_val = ac.forward_ac(torch.from_numpy(h_next).to(device), tau_fixed)
            next_val = next_val.cpu().numpy()

        # GAE
        adv = np.zeros_like(buf_rew)
        last_gae = np.zeros(num_envs, dtype=np.float32)
        for t in reversed(range(rollout_steps)):
            next_nonterminal = 1.0 - buf_done[t]
            next_v = next_val if t == rollout_steps - 1 else buf_val[t + 1]
            delta = buf_rew[t] + gamma * next_v * next_nonterminal - buf_val[t]
            last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
            adv[t] = last_gae
        ret = adv + buf_val

        # Flatten batch
        B = rollout_steps * num_envs
        b_hist = torch.from_numpy(buf_hist.reshape(B, HIST_LEN, 5)).to(device)
        b_act = torch.from_numpy(buf_act.reshape(B)).to(device)
        b_logp = torch.from_numpy(buf_logp.reshape(B)).to(device)
        b_adv = torch.from_numpy(adv.reshape(B)).to(device)
        b_ret = torch.from_numpy(ret.reshape(B)).to(device)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_tau = torch.full((minibatch_size,), 7.0 / MAXD, dtype=torch.float32, device=device)

        ac.train()
        for _ in range(ppo_epochs):
            perm = torch.randperm(B, device=device)
            for start in range(0, B, minibatch_size):
                idx = perm[start : start + minibatch_size]
                logits, val = ac.forward_ac(b_hist[idx], b_tau[: len(idx)])
                dist = torch.distributions.Bernoulli(logits=logits)
                new_logp = dist.log_prob(b_act[idx])
                entropy = dist.entropy().mean()

                ratio = (new_logp - b_logp[idx]).exp()
                pg1 = -b_adv[idx] * ratio
                pg2 = -b_adv[idx] * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = F.mse_loss(val, b_ret[idx])
                loss = pg_loss + vf_coef * v_loss - ent_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                optimizer.step()

        mean_ep = float(np.mean(ep_scores)) if ep_scores else 0.0
        if upd % 10 == 0 or upd == 1:
            eval_res = quick_eval(ac.base, device, periods)
            avg_eval = float(np.mean(list(eval_res.values())))
            train_log.append((upd, avg_eval, eval_res))
            if avg_eval > best_mean:
                best_mean = avg_eval
                torch.save(ac.base.state_dict(), PPO_WEIGHTS)
            res_str = " ".join(f"{p*5}ms:{eval_res[p]:5.1f}" for p in periods)
            print(
                f"Upd {upd:3d}/{total_updates} | t={time.perf_counter()-t0:5.1f}s | "
                f"train_ep={mean_ep:5.1f} | eval_avg={avg_eval:5.1f} (best={best_mean:5.1f}) | {res_str}",
                flush=True,
            )

    print(f"\nPPO training finished in {time.perf_counter()-t0:.1f}s! Best eval avg = {best_mean:.1f}/200", flush=True)
    return ac.base


@torch.no_grad()
def full_benchmark_200(device):
    """Final rigorous 200-pipe benchmark (40 birds x 8 runs = 320 birds per point)
    comparing PPO Anti-Fragile (Blind) vs Static BC Blind / Oracle / 60ms Jitter Buffer."""
    print("\n=== Running Final 200-Pipe Benchmark: PPO Anti-Fragile vs Jitter Buffer ===", flush=True)
    ppo_model = LatencyTransformer().to(device)
    ppo_model.load_state_dict(torch.load(PPO_WEIGHTS, map_location=device, weights_only=True))
    ppo_model.eval()

    periods = [5, 40, 100, 200, 400, 1000]
    n_runs, n_envs = 8, 40
    group_size = n_runs * n_envs
    total_birds = len(periods) * group_size
    max_steps, max_score = 40000, 200

    env = FlappyEnv5ms(num_envs=total_birds, seed=5000, max_steps=max_steps, max_score=max_score)
    channel = LosslessDelayChannel(num_envs=total_birds, max_delay_frames=MAXD)
    obs = env.reset()

    cfg_frames = []
    for p in periods:
        rng = np.random.default_rng(7000 + p)
        n_seg = max(1, max_steps // p) + 1
        raw = rng.uniform(0.0, 70.0, size=(n_runs, n_seg, n_envs)).astype(np.float32)
        f = np.clip(np.rint(raw / 5.0), 0, MAXD).astype(np.int32)
        cfg_frames.append(np.transpose(f, (1, 0, 2)).reshape(n_seg, group_size))

    hist = np.zeros((total_birds, HIST_LEN, 5), dtype=np.float32)
    prev_act = np.zeros(total_birds, dtype=np.float32)
    cur_delay = np.zeros(total_birds, dtype=np.int32)
    tau_const = np.full(total_birds, 7.0 / MAXD, dtype=np.float32)

    t0 = time.perf_counter()
    for step in range(max_steps):
        alive_idx = np.flatnonzero(env.alive & (env.score < max_score))
        if len(alive_idx) == 0:
            break
        if step % 5000 == 0:
            print(f"  eval step {step:5d}/{max_steps} | active={len(alive_idx):4d}/{total_birds} | elapsed={time.perf_counter()-t0:4.1f}s", flush=True)
        for pi, p in enumerate(periods):
            s0, s1 = pi * group_size, (pi + 1) * group_size
            k = min(step // p, cfg_frames[pi].shape[0] - 1)
            cur_delay[s0:s1] = cfg_frames[pi][k]

        hist[alive_idx, :-1, :] = hist[alive_idx, 1:, :]
        hist[alive_idx, -1, :4] = obs[alive_idx]
        hist[alive_idx, -1, 4] = prev_act[alive_idx]

        act = np.zeros(total_birds, dtype=np.int32)
        for start in range(0, len(alive_idx), 4096):
            sub = alive_idx[start : start + 4096]
            prob = torch.sigmoid(
                ppo_model(torch.from_numpy(hist[sub]).to(device), torch.from_numpy(tau_const[sub]).to(device))
            ).cpu().numpy()
            act[sub] = (prob > 0.5).astype(np.int32)

        prev_act[alive_idx] = act[alive_idx].astype(np.float32)
        obs, done = env.step(channel.push_and_pop(act, cur_delay))
        if done:
            break

    ppo_scores = env.score.reshape(len(periods), n_runs, n_envs).mean(axis=2)
    ppo_mean = ppo_scores.mean(axis=1)
    ppo_std = ppo_scores.std(axis=1)

    # Load previous blind-tau results for direct apples-to-apples plot
    prev = np.load(f"{BASE_DIR}/results_blind/transformer_200_blind_tau.npz")

    print("\n=== Final Comparison (Mean Pipes / 200) ===", flush=True)
    print(f"{'Period':>8s} | {'Buf60(Blind)':>12s} | {'PPO(Blind)':>12s} | {'Oracle':>10s} | {'Lag50ms':>10s} | {'BC Fixed35':>10s}", flush=True)
    print("-" * 78, flush=True)
    for i, p in enumerate(periods):
        print(
            f"{p*5:6d}ms | {prev['buf60_blind_mean'][i]:12.1f} | {ppo_mean[i]:12.1f} | "
            f"{prev['oracle_mean'][i]:10.1f} | {prev['lagged_mean'][i]:10.1f} | {prev['fixed35_mean'][i]:10.1f}",
            flush=True,
        )

    # Plot comparison
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=160)
    x_sec = np.array(periods, dtype=np.float32) * 0.005
    labels = ["25ms", "0.2s", "0.5s", "1s", "2s", "5s"]

    ax.errorbar(x_sec, prev["buf60_blind_mean"], yerr=prev["buf60_blind_std"],
                fmt="o-", color="#184775", lw=2.6, capsize=3, ms=6,
                label="Static BC + 60ms Jitter Buffer (blind: tau_in=60ms)")
    ax.errorbar(x_sec, ppo_mean, yerr=ppo_std,
                fmt="D-", color="#d62728", lw=2.6, capsize=3, ms=6,
                label="PPO Anti-Fragile DR (blind: no buffer, trained on 0~70ms jitter)")
    ax.errorbar(x_sec, prev["oracle_mean"], yerr=prev["oracle_std"],
                fmt="s--", color="#2e7d32", lw=1.8, capsize=3, ms=5,
                label="Static BC + Oracle tau (God-view, no buffer)")
    ax.errorbar(x_sec, prev["lagged_mean"], yerr=prev["lagged_std"],
                fmt="^-.", color="#dd6b20", lw=1.8, capsize=3, ms=5,
                label="Static BC + Lagged 50ms probe (no buffer)")
    ax.errorbar(x_sec, prev["fixed35_mean"], yerr=prev["fixed35_std"],
                fmt="x:", color="#7f7f7f", lw=1.8, capsize=3, ms=5,
                label="Static BC Blind Fixed 35ms (before PPO)")

    ax.set_xscale("log")
    ax.set_xticks(x_sec)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(-5, 215)
    ax.set_xlabel("How often raw delay (0~70ms) is re-sampled (log scale)", fontsize=11)
    ax.set_ylabel("Mean pipes passed (40 birds, 8 runs, max 200)", fontsize=11)
    ax.set_title("Anti-Fragile RL (PPO Domain Randomization) vs Static BC + 60ms Jitter Buffer",
                 fontsize=13, fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="center right", fontsize=8.8, framealpha=0.92)

    fig.tight_layout()
    out_png = f"{OUT_DIR}/transformer_200_ppo_vs_buffer.png"
    fig.savefig(out_png)
    plt.close(fig)
    np.savez(
        f"{OUT_DIR}/transformer_200_ppo_vs_buffer.npz",
        periods=np.array(periods),
        ppo_mean=ppo_mean,
        ppo_std=ppo_std,
    )
    print(f"Saved {out_png}", flush=True)


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ppo()
    full_benchmark_200(dev)
