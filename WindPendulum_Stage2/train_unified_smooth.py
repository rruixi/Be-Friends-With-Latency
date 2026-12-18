"""
Unified Latency-Conditioned Continuous Control (Multi-Latency PPO)
for WindPendulum_Stage2.

Why Unified Multi-Latency PPO instead of 9 separate PPOs + offline BC?
  1. Eliminates per-delay RL seed variance (no jagged curve across tau).
  2. Eliminates offline BC covariate shift (true closed-loop stability across 0~80ms).
  3. Covers ALL 17 discrete delay levels (0, 5, 10, ..., 80 ms) smoothly in one network,
     so Jitter Buffer Pareto sweep has zero interpolation artifacts!

Also trains a clean 0ms-only baseline (zero_baseline) for direct comparison.
"""

import os
import json
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env_wind_pendulum import WindPendulumEnv


class LatencyConditionedActorCritic(nn.Module):
    """
    Smooth AdaLN-style latency-conditioned continuous controller.
    Input: [delayed_obs (5), inflight_actions (20)] + sinusoidal tau_ms embedding.
    """
    def __init__(self, obs_dim: int = 25, hidden_dim: int = 192):
        super().__init__()
        self.tau_mlp = nn.Sequential(
            nn.Linear(32, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.ln3 = nn.LayerNorm(hidden_dim)

        self.actor_mean = nn.Linear(hidden_dim, 1)
        self.actor_logstd = nn.Parameter(torch.full((1,), -0.6))
        self.critic = nn.Linear(hidden_dim, 1)

        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)
        nn.init.zeros_(self.actor_mean.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

    def _tau_emb(self, tau_ms: torch.Tensor) -> torch.Tensor:
        half = 16
        freqs = torch.exp(
            -math.log(200.0) * torch.arange(half, device=tau_ms.device, dtype=torch.float32) / (half - 1)
        )
        args = tau_ms.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.tau_mlp(emb)

    def forward(self, x: torch.Tensor, tau_ms: torch.Tensor):
        t_emb = self._tau_emb(tau_ms)
        h = torch.tanh(self.ln1(self.fc1(x) + t_emb))
        h = torch.tanh(self.ln2(self.fc2(h) + t_emb))
        h = torch.tanh(self.ln3(self.fc3(h) + t_emb))
        mean = torch.tanh(self.actor_mean(h)).squeeze(-1)
        std = torch.exp(self.actor_logstd.clamp(-3.0, 0.3)).expand_as(mean)
        val = self.critic(h).squeeze(-1)
        return mean, std, val


def build_obs(env: WindPendulumEnv, delay_steps: torch.Tensor | int, max_inflight: int = 20):
    d_obs = env.get_delayed_obs(delay_steps)
    inflight = env.get_inflight_actions(max_inflight)
    return torch.cat([d_obs, inflight], dim=-1)


@torch.no_grad()
def evaluate_unified(
    model: LatencyConditionedActorCritic,
    delay_steps: int,
    cond_tau_ms: float | None = None,
    jitter_amp_steps: int = 0,
    jitter_period_steps: int = 200,
    wind_strength: float = 15.0,
    wind_rate: float = 1.5,
    num_envs: int = 512,
    eval_steps: int = 4000,
    max_inflight: int = 20,
    device: str = "cuda",
):
    env = WindPendulumEnv(
        num_envs=num_envs,
        device=device,
        max_steps=eval_steps,
        wind_strength=wind_strength,
        wind_rate=wind_rate,
    )
    env.reset()

    total_reward = torch.zeros(num_envs, device=device)
    alive_steps = torch.zeros(num_envs, device=device)
    theta_sum = torch.zeros(num_envs, device=device)
    margin_sum = torch.zeros(num_envs, device=device)
    still_alive = torch.ones(num_envs, dtype=torch.bool, device=device)
    ever_fallen = torch.zeros(num_envs, dtype=torch.bool, device=device)

    phases = torch.rand(num_envs, device=device) * 2 * math.pi
    tau_val = float(delay_steps * 5) if cond_tau_ms is None else float(cond_tau_ms)
    tau_tensor = torch.full((num_envs,), tau_val, device=device)

    for t in range(eval_steps):
        if jitter_amp_steps > 0:
            d = delay_steps + torch.round(
                jitter_amp_steps * torch.sin(2 * math.pi * t / float(jitter_period_steps) + phases)
            ).long()
            d = d.clamp(0, env.max_delay_steps)
        else:
            d = delay_steps

        obs = build_obs(env, d, max_inflight=max_inflight)
        mean, _, _ = model(obs, tau_tensor)
        rew, done, info = env.step(mean, auto_reset=False)

        mask = still_alive.float()
        total_reward += rew * mask
        alive_steps += mask
        theta_sum += info["theta"] * mask
        margin_sum += info["safety_margin"] * mask
        ever_fallen = ever_fallen | (still_alive & info["fallen"])
        still_alive = still_alive & (~done)
        if not still_alive.any():
            break

    mean_theta = (theta_sum / alive_steps.clamp(min=1.0)).mean().item()
    mean_margin = (margin_sum / alive_steps.clamp(min=1.0)).mean().item()
    return {
        "delay_ms": delay_steps * 5,
        "cond_tau_ms": tau_val,
        "jitter_ms": jitter_amp_steps * 5,
        "wind_strength": wind_strength,
        "mean_return": total_reward.mean().item(),
        "survival_rate": (~ever_fallen).float().mean().item(),
        "mean_survival_s": alive_steps.mean().item() * env.dt,
        "mean_theta_deg": math.degrees(mean_theta),
        "mean_margin_deg": math.degrees(mean_margin),
    }


def train_unified_ppo(
    max_delay_steps: int = 16,  # 0 ~ 80ms (17 levels)
    fixed_zero_only: bool = False,
    num_envs: int = 4096,
    num_updates: int = 360,
    rollout_len: int = 64,
    max_inflight: int = 20,
    lr: float = 3e-4,
    device: str = "cuda",
):
    env = WindPendulumEnv(num_envs=num_envs, device=device, wind_strength=15.0, wind_rate=1.5, fall_penalty=35.0)
    obs_dim = env.obs_dim + max_inflight
    model = LatencyConditionedActorCritic(obs_dim=obs_dim, hidden_dim=192).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    # Assign each parallel env a static delay in [0, max_delay_steps]
    if fixed_zero_only:
        env_delays = torch.zeros(num_envs, dtype=torch.long, device=device)
    else:
        env_delays = torch.randint(0, max_delay_steps + 1, (num_envs,), device=device)
    env_tau_ms = env_delays.float() * 5.0

    tag = "ZeroOnly-PPO" if fixed_zero_only else "Unified-MultiLatency-PPO"
    t0 = time.time()

    for update in range(1, num_updates + 1):
        frac = 1.0 - (update - 1) / num_updates
        for pg in optimizer.param_groups:
            pg["lr"] = lr * max(0.1, frac)

        obs_buf = torch.zeros(rollout_len, num_envs, obs_dim, device=device)
        tau_buf = torch.zeros(rollout_len, num_envs, device=device)
        act_buf = torch.zeros(rollout_len, num_envs, device=device)
        logp_buf = torch.zeros(rollout_len, num_envs, device=device)
        rew_buf = torch.zeros(rollout_len, num_envs, device=device)
        done_buf = torch.zeros(rollout_len, num_envs, device=device)
        val_buf = torch.zeros(rollout_len, num_envs, device=device)

        with torch.no_grad():
            for t in range(rollout_len):
                obs = build_obs(env, env_delays, max_inflight=max_inflight)
                mean, std, val = model(obs, env_tau_ms)
                dist = Normal(mean, std)
                act = dist.sample()
                logp = dist.log_prob(act)

                rew, done, _ = env.step(act, auto_reset=True)

                obs_buf[t] = obs
                tau_buf[t] = env_tau_ms
                act_buf[t] = act
                logp_buf[t] = logp
                rew_buf[t] = rew
                done_buf[t] = done.float()
                val_buf[t] = val

            next_obs = build_obs(env, env_delays, max_inflight=max_inflight)
            _, _, next_val = model(next_obs, env_tau_ms)

            adv_buf = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(num_envs, device=device)
            gamma, gae_lambda = 0.992, 0.95
            for t in reversed(range(rollout_len)):
                next_non_terminal = 1.0 - done_buf[t]
                next_v = next_val if t == rollout_len - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * next_v * next_non_terminal - val_buf[t]
                last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + val_buf

        b_obs = obs_buf.reshape(-1, obs_dim)
        b_tau = tau_buf.reshape(-1)
        b_act = act_buf.reshape(-1)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv_buf.reshape(-1)
        b_ret = ret_buf.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        batch_size = b_obs.shape[0]
        mb_size = 16384
        for _ in range(4):
            perm = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, mb_size):
                idx = perm[start : start + mb_size]
                mean, std, val = model(b_obs[idx], b_tau[idx])
                dist = Normal(mean, std)
                new_logp = dist.log_prob(b_act[idx])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logp - b_logp[idx])
                surr1 = ratio * b_adv[idx]
                surr2 = torch.clamp(ratio, 0.8, 1.2) * b_adv[idx]
                pi_loss = -torch.min(surr1, surr2).mean()
                v_loss = 0.5 * F.mse_loss(val, b_ret[idx])
                loss = pi_loss + 0.5 * v_loss - 0.0015 * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        if update % 90 == 0 or update == num_updates:
            e0 = evaluate_unified(model, delay_steps=0, num_envs=256, eval_steps=2000, device=device)
            e8 = evaluate_unified(model, delay_steps=8, num_envs=256, eval_steps=2000, device=device)
            e16 = evaluate_unified(model, delay_steps=16, num_envs=256, eval_steps=2000, device=device)
            print(
                f"[{tag}] upd={update:3d}/{num_updates} | "
                f"0ms: ret={e0['mean_return']:6.0f} ({e0['mean_theta_deg']:4.1f}deg) | "
                f"40ms: ret={e8['mean_return']:6.0f} ({e8['mean_theta_deg']:4.1f}deg) | "
                f"80ms: ret={e16['mean_return']:6.0f} ({e16['mean_theta_deg']:4.1f}deg) | "
                f"t={time.time()-t0:.1f}s",
                flush=True,
            )
    return model


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = r"E:\BeFriendsWithLatency\WindPendulum_Stage2"
    ckpt_dir = os.path.join(base, "checkpoints")
    res_dir = os.path.join(base, "results")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    print("=== Training Unified Multi-Latency Policy (0~80ms, all 17 levels) ===", flush=True)
    unified_model = train_unified_ppo(max_delay_steps=16, fixed_zero_only=False, num_updates=360, device=device)
    torch.save(unified_model.state_dict(), os.path.join(ckpt_dir, "unified_multilatency_ppo.pt"))

    print("\n=== Training 0ms-Only Baseline ===", flush=True)
    zero_model = train_unified_ppo(max_delay_steps=16, fixed_zero_only=True, num_updates=200, device=device)
    torch.save(zero_model.state_dict(), os.path.join(ckpt_dir, "zero_only_ppo.pt"))

    # 1. Smooth Static Latency Sweep: 0, 5, 10, ..., 80 ms (all 17 points)
    print("\n=== Eval 1: Smooth Static Latency Sweep (0~80ms, step 5ms) ===", flush=True)
    static_unified, static_zero = [], []
    for d in range(17):
        ru = evaluate_unified(unified_model, delay_steps=d, num_envs=512, eval_steps=4000, device=device)
        rz = evaluate_unified(zero_model, delay_steps=d, cond_tau_ms=0.0, num_envs=512, eval_steps=4000, device=device)
        static_unified.append(ru)
        static_zero.append(rz)
        print(
            f"[tau={d*5:2d}ms] Unified: ret={ru['mean_return']:7.1f}, surv={ru['survival_rate']*100:5.1f}%, "
            f"theta={ru['mean_theta_deg']:5.2f}deg, margin={ru['mean_margin_deg']:5.2f}deg | "
            f"0ms-Base: ret={rz['mean_return']:7.1f}, surv={rz['survival_rate']*100:5.1f}%",
            flush=True,
        )

    # 2. Smooth Jitter Amplitude Sweep (mean=30ms, A=0~30ms step 5ms)
    print("\n=== Eval 2: Jitter Collapse Curve (mean=30ms, A=0~30ms) ===", flush=True)
    jitter_curve = []
    for amp in range(7):
        r = evaluate_unified(unified_model, delay_steps=6, cond_tau_ms=30.0, jitter_amp_steps=amp, num_envs=512, eval_steps=4000, device=device)
        jitter_curve.append(r)
        print(f"[Jitter 30+/-{amp*5:2d}ms] ret={r['mean_return']:7.1f}, surv={r['survival_rate']*100:5.1f}%", flush=True)

    # 3. Exact Jitter Buffer Pareto Frontier (Channel = 30 +/- 15ms -> [15ms, 45ms])
    print("\n=== Eval 3: Exact Jitter Buffer Pareto Frontier (Channel: 30 +/- 15ms) ===", flush=True)
    pareto_strong, pareto_mild = [], []
    for b in range(6, 17):  # 30ms ~ 80ms step 5ms
        if b < 9:
            eff_mean = (b + 9) // 2
            eff_amp = max(1, (9 - b + 1) // 2)
            rs = evaluate_unified(unified_model, delay_steps=eff_mean, cond_tau_ms=b * 5.0, jitter_amp_steps=eff_amp, wind_strength=15.0, num_envs=512, eval_steps=4000, device=device)
            rm = evaluate_unified(unified_model, delay_steps=eff_mean, cond_tau_ms=b * 5.0, jitter_amp_steps=eff_amp, wind_strength=8.0, num_envs=512, eval_steps=4000, device=device)
        else:
            rs = evaluate_unified(unified_model, delay_steps=b, cond_tau_ms=b * 5.0, jitter_amp_steps=0, wind_strength=15.0, num_envs=512, eval_steps=4000, device=device)
            rm = evaluate_unified(unified_model, delay_steps=b, cond_tau_ms=b * 5.0, jitter_amp_steps=0, wind_strength=8.0, num_envs=512, eval_steps=4000, device=device)
        rs["buffer_ms"] = b * 5
        rm["buffer_ms"] = b * 5
        pareto_strong.append(rs)
        pareto_mild.append(rm)
        print(
            f"[Buffer={b*5:2d}ms] StrongWind(15): ret={rs['mean_return']:7.1f}, surv={rs['survival_rate']*100:5.1f}% | "
            f"MildWind(8): ret={rm['mean_return']:7.1f}, surv={rm['survival_rate']*100:5.1f}%",
            flush=True,
        )

    out = {
        "static_unified": static_unified,
        "static_zero": static_zero,
        "jitter_curve": jitter_curve,
        "pareto_strong": pareto_strong,
        "pareto_mild": pareto_mild,
    }
    with open(os.path.join(res_dir, "stage2_smooth_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # ---------------- Clean Publication-Grade Plots ----------------
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.28})

    # Fig 1: Risk-Averse Phase Transition (Smooth)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    taus = [r["delay_ms"] for r in static_unified]

    axes[0].plot(taus, [r["mean_margin_deg"] for r in static_unified], "o-", color="#1f77b4", lw=2.4, label="Safety Margin (θ_max - |θ|)")
    ax0_twin = axes[0].twinx()
    ax0_twin.plot(taus, [r["mean_theta_deg"] for r in static_unified], "s--", color="#2ca02c", lw=2.0, label="Equilibrium Tilt θ")
    axes[0].set_title("Risk-Averse Phase Transition\n(Spontaneous Safety Margin Expansion)")
    axes[0].set_xlabel("Static Latency τ (ms)")
    axes[0].set_ylabel("Safety Margin (deg)", color="#1f77b4")
    ax0_twin.set_ylabel("Mean Forward Tilt θ (deg)", color="#2ca02c")
    axes[0].grid(True, alpha=0.28)
    ax0_twin.grid(False)

    axes[1].plot(taus, [r["survival_rate"] * 100 for r in static_unified], "o-", color="#1f77b4", lw=2.4, label="Native Latency-Aware Policy")
    axes[1].plot(taus, [r["survival_rate"] * 100 for r in static_zero], "^--", color="#d62728", lw=2.0, label="0ms-Only Policy (No Adaptation)")
    axes[1].set_title("Gust Survival Rate vs Latency")
    axes[1].set_xlabel("Static Latency τ (ms)")
    axes[1].set_ylabel("20s Full-Episode Survival (%)")
    axes[1].set_ylim(-5, 105)
    axes[1].legend()

    axes[2].plot(taus, [r["mean_return"] for r in static_unified], "o-", color="#1f77b4", lw=2.4, label="Native Latency-Aware Policy")
    axes[2].plot(taus, [r["mean_return"] for r in static_zero], "^--", color="#d62728", lw=2.0, label="0ms-Only Policy")
    axes[2].set_title("Mean Return vs Latency")
    axes[2].set_xlabel("Static Latency τ (ms)")
    axes[2].set_ylabel("Mean Episode Return")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(res_dir, "fig1_smooth_phase_transition.png"), dpi=180)
    plt.close()

    # Fig 2: Jitter Collapse + Jitter Buffer Pareto Frontier (Smooth)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))

    j_amps = [r["jitter_ms"] for r in jitter_curve]
    axes[0].plot(j_amps, [r["mean_return"] for r in jitter_curve], "o-", color="#d62728", lw=2.4)
    axes[0].set_title("Jitter Collapse Curve\n(Mean τ = 30ms, Unbuffered Sinusoidal Jitter)")
    axes[0].set_xlabel("Jitter Amplitude A (ms)")
    axes[0].set_ylabel("Mean Return")

    b_ms = [r["buffer_ms"] for r in pareto_strong]
    axes[1].plot(b_ms, [r["mean_return"] for r in pareto_strong], "s-", color="#1f77b4", lw=2.4, label="Strong Wind (15 rad/s²)")
    axes[1].plot(b_ms, [r["mean_return"] for r in pareto_mild], "o--", color="#ff7f0e", lw=2.2, label="Mild Wind (8 rad/s²)")
    axes[1].axvline(45.0, color="gray", linestyle=":", lw=1.8, label="Peak Channel Latency (45ms)")
    axes[1].set_title("Jitter Buffer Pareto Frontier\n(Channel: 30 ± 15ms)")
    axes[1].set_xlabel("Jitter Buffer Depth τ_buf (ms)")
    axes[1].set_ylabel("Mean Return")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(res_dir, "fig2_smooth_jitter_and_pareto.png"), dpi=180)
    plt.close()

    print("\nSaved smooth results & plots to:", res_dir, flush=True)


if __name__ == "__main__":
    main()
