"""
Reviewer Rebuttal Comprehensive Experiment Suite (P0 + P1 + P2)
for WindPendulum_Stage2:

Addresses all major reviewer critiques:
  - P0 (Causal Identification & Exact Buffer Semantics):
      Exact per-step observation buffer D_eff(t) = max(D(t), B) with paired seeds,
      logging exact effective delay mean/p95 and late-packet rate P(D(t) > B).
      Paired comparison against mean-matched (30ms) and upper-bound-matched (45ms)
      deterministic controls.
  - P1 (Fair Strong Baseline & Multi-Seed):
      3 independent training seeds (42, 123, 777).
      Same architecture, same compute budget (300 updates x 4096 envs):
        (1) Static-Unified PPO (trained on static 0~80ms)
        (2) Jitter-DR PPO (trained directly on mixed Sinusoidal + AR(1) + Log-Normal jitter)
  - P2 (Diverse Jitter Distribution Families, mean-matched ~30ms):
        (a) Sinusoidal bounded periodic: 30 +/- 15ms ([15, 45]ms)
        (b) AR(1) temporally correlated bounded random walk: mean 30ms, std ~10ms ([10, 50]ms)
        (c) Long-Tail Log-Normal: mean ~30ms, p95 ~55ms, p99 ~75ms (exceeds B=45ms!)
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
from train_unified_smooth import LatencyConditionedActorCritic, build_obs


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def generate_jitter_trace(
    dist_type: str,
    num_envs: int,
    num_steps: int,
    max_delay_steps: int = 20,  # up to 100ms
    device: str = "cuda",
    seed: int = 2026,
) -> torch.Tensor:
    """
    Generate exact per-step integer delay trace D(t) of shape (num_steps, num_envs)
    in units of 5ms steps, all mean-matched to ~30ms (6.0 steps).
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    if dist_type == "sinusoidal":
        # 30 +/- 15ms -> 6 +/- 3 steps, period = 1.0s (200 steps)
        phases = torch.rand(num_envs, device=device, generator=gen) * 2 * math.pi
        t = torch.arange(num_steps, device=device, dtype=torch.float32).unsqueeze(1)
        d = torch.round(6.0 + 3.0 * torch.sin(2 * math.pi * t / 200.0 + phases.unsqueeze(0))).long()
        return d.clamp(0, max_delay_steps)

    elif dist_type == "ar1":
        # Temporally correlated AR(1) Gaussian mapped to mean=6.0 steps (30ms), std=2.0 steps (10ms)
        rho = 0.96
        sigma_eps = math.sqrt(1.0 - rho * rho)
        z = torch.randn(num_envs, device=device, generator=gen)
        trace = torch.zeros(num_steps, num_envs, device=device)
        for t in range(num_steps):
            eps = torch.randn(num_envs, device=device, generator=gen)
            z = rho * z + sigma_eps * eps
            trace[t] = z
        d = torch.round(6.0 + 2.0 * trace).long()
        return d.clamp(2, 10)  # [10ms, 50ms]

    elif dist_type == "lognormal":
        # Temporally correlated Log-Normal heavy tail:
        # Base 15ms (3 steps) + correlated log-normal with mean ~15ms (3 steps) -> total mean ~30ms,
        # p95 ~55ms, p99 ~75ms, intentionally exceeding B=45ms!
        rho = 0.94
        sigma_eps = math.sqrt(1.0 - rho * rho)
        z = torch.randn(num_envs, device=device, generator=gen)
        trace = torch.zeros(num_steps, num_envs, device=device)
        for t in range(num_steps):
            eps = torch.randn(num_envs, device=device, generator=gen)
            z = rho * z + sigma_eps * eps
            trace[t] = z
        # For exp(mu + s*Z), mean = exp(mu + s^2/2). Choose s=0.75, mu = ln(3.0) - 0.75^2/2 = 0.817
        tail = torch.exp(0.817 + 0.75 * trace)
        d = torch.round(3.0 + tail).long()
        return d.clamp(2, max_delay_steps)  # [10ms, 100ms]

    else:
        raise ValueError(f"Unknown dist_type: {dist_type}")


@torch.no_grad()
def evaluate_with_trace(
    model: LatencyConditionedActorCritic,
    raw_delay_trace: torch.Tensor | int,
    buffer_steps: int | None = None,
    cond_tau_ms: float = 30.0,
    wind_strength: float = 15.0,
    wind_rate: float = 1.5,
    num_envs: int = 512,
    eval_steps: int = 4000,
    max_inflight: int = 20,
    env_seed: int = 2026,
    device: str = "cuda",
):
    """
    Paired evaluation with exact buffer semantics:
      If buffer_steps is not None: D_eff(t) = max(D(t), buffer_steps).
      Logs exact effective delay statistics & late-packet rate P(D(t) > B).
    """
    set_seed(env_seed)
    env = WindPendulumEnv(
        num_envs=num_envs,
        device=device,
        max_steps=eval_steps,
        wind_strength=wind_strength,
        wind_rate=wind_rate,
    )
    env.reset()

    if isinstance(raw_delay_trace, int):
        d_raw = torch.full((eval_steps, num_envs), raw_delay_trace, dtype=torch.long, device=device)
    else:
        d_raw = raw_delay_trace

    if buffer_steps is not None:
        d_eff = torch.clamp(d_raw, min=buffer_steps)
        late_rate = (d_raw > buffer_steps).float().mean().item()
    else:
        d_eff = d_raw
        late_rate = 0.0

    eff_ms = d_eff.float() * 5.0
    mean_eff_ms = eff_ms.mean().item()
    p95_eff_ms = torch.quantile(eff_ms.reshape(-1), 0.95).item()

    total_reward = torch.zeros(num_envs, device=device)
    alive_steps = torch.zeros(num_envs, device=device)
    theta_sum = torch.zeros(num_envs, device=device)
    margin_sum = torch.zeros(num_envs, device=device)
    still_alive = torch.ones(num_envs, dtype=torch.bool, device=device)
    ever_fallen = torch.zeros(num_envs, dtype=torch.bool, device=device)

    tau_tensor = torch.full((num_envs,), float(cond_tau_ms), device=device)

    for t in range(eval_steps):
        obs = build_obs(env, d_eff[t], max_inflight=max_inflight)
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
        "mean_return": total_reward.mean().item(),
        "survival_rate": (~ever_fallen).float().mean().item(),
        "mean_survival_s": alive_steps.mean().item() * env.dt,
        "mean_theta_deg": math.degrees(mean_theta),
        "mean_margin_deg": math.degrees(mean_margin),
        "mean_eff_delay_ms": mean_eff_ms,
        "p95_eff_delay_ms": p95_eff_ms,
        "late_rate": late_rate,
    }


def train_policy(
    mode: str,  # "static_unified" or "jitter_dr"
    seed: int,
    num_envs: int = 4096,
    num_updates: int = 300,
    rollout_len: int = 64,
    max_inflight: int = 20,
    lr: float = 3e-4,
    device: str = "cuda",
):
    set_seed(seed)
    env = WindPendulumEnv(num_envs=num_envs, device=device, wind_strength=15.0, wind_rate=1.5, fall_penalty=35.0)
    obs_dim = env.obs_dim + max_inflight
    model = LatencyConditionedActorCritic(obs_dim=obs_dim, hidden_dim=192).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    if mode == "static_unified":
        env_delays = torch.randint(0, 17, (num_envs,), device=device)  # 0~80ms
        env_tau_ms = env_delays.float() * 5.0
    else:
        # Jitter-DR PPO: equal 1/3 split across Sinusoidal, AR(1), and Log-Normal jitter
        # Policy is conditioned on nominal mean tau = 30ms (since online RTT is unknown)
        env_tau_ms = torch.full((num_envs,), 30.0, device=device)
        n1 = num_envs // 3
        n2 = num_envs // 3
        n3 = num_envs - n1 - n2
        phases = torch.rand(n1, device=device) * 2 * math.pi
        z_ar1 = torch.randn(n2, device=device)
        z_ln = torch.randn(n3, device=device)
        global_step = 0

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
                if mode == "static_unified":
                    cur_d = env_delays
                else:
                    global_step += 1
                    d1 = torch.round(6.0 + 3.0 * torch.sin(2 * math.pi * global_step / 200.0 + phases)).long().clamp(0, 20)
                    z_ar1 = 0.96 * z_ar1 + math.sqrt(1.0 - 0.96**2) * torch.randn(n2, device=device)
                    d2 = torch.round(6.0 + 2.0 * z_ar1).long().clamp(2, 10)
                    z_ln = 0.94 * z_ln + math.sqrt(1.0 - 0.94**2) * torch.randn(n3, device=device)
                    d3 = torch.round(3.0 + torch.exp(0.817 + 0.75 * z_ln)).long().clamp(2, 20)
                    cur_d = torch.cat([d1, d2, d3], dim=0)

                obs = build_obs(env, cur_d, max_inflight=max_inflight)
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

            next_obs = build_obs(env, cur_d, max_inflight=max_inflight)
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

        if update % 150 == 0 or update == num_updates:
            print(f"[{mode} | seed={seed}] upd={update:3d}/{num_updates} | elapsed={time.time()-t0:.1f}s", flush=True)

    return model


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = r"E:\BeFriendsWithLatency\WindPendulum_Stage2"
    ckpt_dir = os.path.join(base, "checkpoints", "rebuttal")
    res_dir = os.path.join(base, "results")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    seeds = [42, 123, 777]
    dists = ["sinusoidal", "ar1", "lognormal"]
    buf_grid_steps = [6, 7, 8, 9, 10, 11, 12, 14, 16]  # 30, 35, 40, 45, 50, 55, 60, 70, 80 ms

    # Pre-generate locked paired delay traces for all 3 distributions
    traces = {
        dist: generate_jitter_trace(dist, num_envs=512, num_steps=4000, device=device, seed=2026)
        for dist in dists
    }

    static_models = {}
    jitter_models = {}

    print("=== Step 1: Training 3 Seeds x (Static-Unified PPO & Jitter-DR PPO) ===", flush=True)
    for s in seeds:
        sm = train_policy("static_unified", seed=s, num_updates=300, device=device)
        torch.save(sm.state_dict(), os.path.join(ckpt_dir, f"static_unified_seed{s}.pt"))
        static_models[s] = sm

        jm = train_policy("jitter_dr", seed=s, num_updates=300, device=device)
        torch.save(jm.state_dict(), os.path.join(ckpt_dir, f"jitter_dr_seed{s}.pt"))
        jitter_models[s] = jm

    print("\n=== Step 2: Paired Causal Evaluation (P0 + P1 + P2) ===", flush=True)
    results = {
        "seeds": seeds,
        "deterministic_controls": {str(d*5): [] for d in [6, 7, 9, 12, 16]},
        "distributions": {
            dist: {
                "static_unbuffered": [],
                "jitter_dr_unbuffered": [],
                "buffer_sweep": {str(b*5): [] for b in buf_grid_steps},
            }
            for dist in dists
        },
    }

    for s in seeds:
        sm = static_models[s]
        jm = jitter_models[s]

        # Deterministic controls (30, 35, 45, 60, 80 ms)
        for d in [6, 7, 9, 12, 16]:
            r = evaluate_with_trace(sm, raw_delay_trace=d, buffer_steps=None, cond_tau_ms=d*5.0, device=device)
            results["deterministic_controls"][str(d*5)].append(r)

        # Evaluate each jitter distribution
        for dist in dists:
            tr = traces[dist]
            r_su = evaluate_with_trace(sm, raw_delay_trace=tr, buffer_steps=None, cond_tau_ms=30.0, device=device)
            r_ju = evaluate_with_trace(jm, raw_delay_trace=tr, buffer_steps=None, cond_tau_ms=30.0, device=device)
            results["distributions"][dist]["static_unbuffered"].append(r_su)
            results["distributions"][dist]["jitter_dr_unbuffered"].append(r_ju)

            for b in buf_grid_steps:
                rb = evaluate_with_trace(sm, raw_delay_trace=tr, buffer_steps=b, cond_tau_ms=b*5.0, device=device)
                results["distributions"][dist]["buffer_sweep"][str(b*5)].append(rb)

    with open(os.path.join(res_dir, "rebuttal_p0_p1_p2.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Print clean summary table
    def fmt(lst, key):
        vals = [x[key] for x in lst]
        return f"{np.mean(vals):6.1f} +/- {np.std(vals):4.1f}"

    def fmt_pct(lst, key):
        vals = [x[key] * 100.0 for x in lst]
        return f"{np.mean(vals):5.1f}% +/- {np.std(vals):3.1f}%"

    print("\n================ REBUTTAL SUMMARY (3 SEEDS, PAIRED EVAL) ================", flush=True)
    for d in [6, 7, 9, 12, 16]:
        lst = results["deterministic_controls"][str(d*5)]
        print(f"Det {d*5:2d}ms | Ret: {fmt(lst, 'mean_return')} | Surv: {fmt_pct(lst, 'survival_rate')}", flush=True)

    for dist in dists:
        print(f"\n--- Distribution: {dist.upper()} (mean ~30ms) ---", flush=True)
        su = results["distributions"][dist]["static_unbuffered"]
        ju = results["distributions"][dist]["jitter_dr_unbuffered"]
        b45 = results["distributions"][dist]["buffer_sweep"]["45"]
        b50 = results["distributions"][dist]["buffer_sweep"]["50"]
        b60 = results["distributions"][dist]["buffer_sweep"]["60"]
        print(f"  Static-PPO (Unbuffered)  | Ret: {fmt(su, 'mean_return')} | Surv: {fmt_pct(su, 'survival_rate')}", flush=True)
        print(f"  Jitter-DR PPO (No Buf)   | Ret: {fmt(ju, 'mean_return')} | Surv: {fmt_pct(ju, 'survival_rate')}", flush=True)
        print(f"  Static-PPO + Buf 45ms    | Ret: {fmt(b45, 'mean_return')} | Surv: {fmt_pct(b45, 'survival_rate')} | Late: {b45[0]['late_rate']*100:4.1f}% | EffMean: {b45[0]['mean_eff_delay_ms']:.1f}ms", flush=True)
        print(f"  Static-PPO + Buf 50ms    | Ret: {fmt(b50, 'mean_return')} | Surv: {fmt_pct(b50, 'survival_rate')} | Late: {b50[0]['late_rate']*100:4.1f}% | EffMean: {b50[0]['mean_eff_delay_ms']:.1f}ms", flush=True)
        print(f"  Static-PPO + Buf 60ms    | Ret: {fmt(b60, 'mean_return')} | Surv: {fmt_pct(b60, 'survival_rate')} | Late: {b60[0]['late_rate']*100:4.1f}% | EffMean: {b60[0]['mean_eff_delay_ms']:.1f}ms", flush=True)

    # ---------------- Plot Rebuttal Figure ----------------
    plt.rcParams.update({"font.size": 10.5, "axes.grid": True, "grid.alpha": 0.28})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), sharey=True)
    b_ms = [b * 5 for b in buf_grid_steps]

    titles = {
        "sinusoidal": "Sinusoidal Jitter (30 ± 15ms)\n[Bounded Periodic]",
        "ar1": "AR(1) Random Walk (mean 30ms)\n[Bounded Correlated]",
        "lognormal": "Long-Tail Log-Normal (mean 30ms)\n[Unbounded Tail, p95≈55ms]",
    }

    for idx, dist in enumerate(dists):
        ax = axes[idx]
        means = [np.mean([x["mean_return"] for x in results["distributions"][dist]["buffer_sweep"][str(b)]]) for b in b_ms]
        stds = [np.std([x["mean_return"] for x in results["distributions"][dist]["buffer_sweep"][str(b)]]) for b in b_ms]
        late_rates = [results["distributions"][dist]["buffer_sweep"][str(b)][0]["late_rate"] * 100 for b in b_ms]

        su_mean = np.mean([x["mean_return"] for x in results["distributions"][dist]["static_unbuffered"]])
        ju_mean = np.mean([x["mean_return"] for x in results["distributions"][dist]["jitter_dr_unbuffered"]])
        ju_std = np.std([x["mean_return"] for x in results["distributions"][dist]["jitter_dr_unbuffered"]])
        det30 = np.mean([x["mean_return"] for x in results["deterministic_controls"]["30"]])
        det45 = np.mean([x["mean_return"] for x in results["deterministic_controls"]["45"]])

        ax.plot(b_ms, means, "o-", color="#1f77b4", lw=2.3, label="Static-PPO + Exact Buffer max(D, B)")
        ax.fill_between(b_ms, np.array(means) - np.array(stds), np.array(means) + np.array(stds), color="#1f77b4", alpha=0.18)

        ax.axhline(ju_mean, color="#2ca02c", linestyle="--", lw=2.0, label=f"Jitter-DR PPO ({ju_mean:.0f}±{ju_std:.0f})")
        ax.axhline(su_mean, color="#d62728", linestyle=":", lw=1.8, label=f"Static-PPO Unbuffered ({su_mean:.0f})")
        ax.axhline(det45, color="#7f7f7f", linestyle="-.", lw=1.4, label=f"Deterministic 45ms ({det45:.0f})")

        ax2 = ax.twinx()
        ax2.plot(b_ms, late_rates, "s:", color="#ff7f0e", alpha=0.75, lw=1.5, label="Late Rate P(D>B)")
        ax2.set_ylim(-5, 105)
        ax2.grid(False)
        if idx == 2:
            ax2.set_ylabel("Late Packet Rate P(D > B) (%)", color="#ff7f0e")

        ax.set_title(titles[dist])
        ax.set_xlabel("Jitter Buffer Depth B (ms)")
        if idx == 0:
            ax.set_ylabel("Mean Episode Return (3 Seeds)")
        ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    fig_path = os.path.join(res_dir, "fig3_rebuttal_p0_p1_p2.png")
    plt.savefig(fig_path, dpi=180)
    plt.close()
    print(f"\nSaved rebuttal figure to: {fig_path}", flush=True)


if __name__ == "__main__":
    main()
