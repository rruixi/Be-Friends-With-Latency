"""
Stage 2 - Step 3: Full Evaluation Matrix & Publication-Grade Phase Diagrams
for WindPendulum_Stage2:
  Fig 1: Risk-Averse Phase Transition (Static Latency 0~80ms)
         - Native PPO Experts vs Model-B (Native Transformer) vs Model-A (0ms-Relabeled Transformer)
         - Plots Equilibrium Tilt Angle / Safety Margin, Survival Rate, and Mean Return.
  Fig 2: Jitter Amplitude Phase Transition (Fixed mean tau=30ms, Jitter amp A in 0~30ms)
         - Shows sharp collapse under jitter vs stability under Jitter Buffer.
  Fig 3: Jitter Buffer Pareto Frontier (Unpredictable Wind Gusts + Jitter tau = 30 +/- 15ms)
         - Sweeps buffer depth tau_buf in [30ms, 80ms] across two wind regimes (mild vs strong),
           revealing the inverted-U optimal buffer depth tau_buf*!
"""

import os
import json
import math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env_wind_pendulum import WindPendulumEnv
from model_transformer import LatencyAwareTransformer


@torch.no_grad()
def eval_transformer(
    model: LatencyAwareTransformer,
    delay_steps: int,
    cond_tau_ms: float | None = None,
    jitter_amp_steps: int = 0,
    jitter_period_steps: int = 200,
    wind_strength: float = 15.0,
    wind_rate: float = 1.5,
    num_envs: int = 256,
    eval_steps: int = 3000,
    seq_len: int = 64,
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

    # Rolling input history buffer: (B, T, 6)
    hist = torch.zeros(num_envs, seq_len, 6, device=device)
    init_obs = env.get_delayed_obs(delay_steps)
    hist[:, :, :5] = init_obs.unsqueeze(1)

    total_reward = torch.zeros(num_envs, device=device)
    alive_steps = torch.zeros(num_envs, device=device)
    theta_sum = torch.zeros(num_envs, device=device)
    margin_sum = torch.zeros(num_envs, device=device)
    still_alive = torch.ones(num_envs, dtype=torch.bool, device=device)
    ever_fallen = torch.zeros(num_envs, dtype=torch.bool, device=device)

    phases = torch.rand(num_envs, device=device) * 2 * math.pi
    tau_input_val = float(delay_steps * 5) if cond_tau_ms is None else float(cond_tau_ms)
    tau_tensor = torch.full((num_envs,), tau_input_val, device=device)

    prev_act = torch.zeros(num_envs, device=device)
    for t in range(eval_steps):
        if jitter_amp_steps > 0:
            d = delay_steps + torch.round(
                jitter_amp_steps * torch.sin(2 * math.pi * t / float(jitter_period_steps) + phases)
            ).long()
            d = d.clamp(0, env.max_delay_steps)
        else:
            d = delay_steps

        d_obs = env.get_delayed_obs(d)
        cur_frame = torch.cat([d_obs, prev_act.unsqueeze(-1)], dim=-1)  # (B, 6)
        hist = torch.roll(hist, shifts=-1, dims=1)
        hist[:, -1, :] = cur_frame

        pred_seq = model(hist, tau_tensor)
        act = pred_seq[:, -1]
        prev_act = act

        rew, done, info = env.step(act, auto_reset=False)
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
        "cond_tau_ms": tau_input_val,
        "jitter_ms": jitter_amp_steps * 5,
        "wind_strength": wind_strength,
        "mean_return": total_reward.mean().item(),
        "survival_rate": (~ever_fallen).float().mean().item(),
        "mean_survival_s": alive_steps.mean().item() * env.dt,
        "mean_theta_deg": math.degrees(mean_theta),
        "mean_margin_deg": math.degrees(mean_margin),
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = r"E:\BeFriendsWithLatency\WindPendulum_Stage2"
    ckpt_dir = os.path.join(base, "checkpoints")
    res_dir = os.path.join(base, "results")
    os.makedirs(res_dir, exist_ok=True)

    modelA = LatencyAwareTransformer().to(device)
    modelA.load_state_dict(torch.load(os.path.join(ckpt_dir, "transformer_modelA_zero_relabeled.pt"), map_location=device))
    modelA.eval()

    modelB = LatencyAwareTransformer().to(device)
    modelB.load_state_dict(torch.load(os.path.join(ckpt_dir, "transformer_modelB_native.pt"), map_location=device))
    modelB.eval()

    with open(os.path.join(res_dir, "native_experts_dense.json"), "r", encoding="utf-8") as f:
        native_experts = json.load(f)["native_experts"]

    # 1. Static Latency Sweep (0ms ~ 80ms)
    print("=== Eval 1: Static Latency Sweep (Risk-Averse Phase Transition) ===", flush=True)
    delay_steps_list = [0, 2, 4, 6, 8, 10, 12, 14, 16]
    res_A_static, res_B_static = [], []
    for d in delay_steps_list:
        rA = eval_transformer(modelA, delay_steps=d, device=device)
        rB = eval_transformer(modelB, delay_steps=d, device=device)
        res_A_static.append(rA)
        res_B_static.append(rB)
        print(
            f"[tau={d*5:2d}ms] Model-A(0ms-relabel): ret={rA['mean_return']:7.1f}, surv={rA['survival_rate']*100:5.1f}%, theta={rA['mean_theta_deg']:5.2f}deg | "
            f"Model-B(Native): ret={rB['mean_return']:7.1f}, surv={rB['survival_rate']*100:5.1f}%, theta={rB['mean_theta_deg']:5.2f}deg",
            flush=True,
        )

    # 2. Jitter Amplitude Sweep (mean tau = 30ms, A in 0 ~ 30ms)
    print("\n=== Eval 2: Jitter Amplitude Sweep (mean=30ms, A=0~30ms) ===", flush=True)
    jitter_amps = [0, 1, 2, 3, 4, 5, 6]  # 0, 5, 10, 15, 20, 25, 30 ms
    res_jitter_sweep = []
    for amp in jitter_amps:
        r = eval_transformer(modelB, delay_steps=6, cond_tau_ms=30.0, jitter_amp_steps=amp, device=device)
        res_jitter_sweep.append(r)
        print(
            f"[Jitter 30+/-{amp*5:2d}ms] Model-B: ret={r['mean_return']:7.1f}, surv={r['survival_rate']*100:5.1f}%, survival_s={r['mean_survival_s']:4.1f}s",
            flush=True,
        )

    # 3. Jitter Buffer Pareto Frontier (Channel = 30 +/- 15ms -> peak 45ms)
    # Compare:
    #   - Unbuffered channel (tau = 30 +/- 15ms)
    #   - Buffered channel with buffer depth tau_buf in {35, 40, 45, 50, 55, 60, 65, 70, 75, 80} ms
    #     Note: if tau_buf < 45ms, residual jitter = max(0, 45 - tau_buf) / 2 approx;
    #     if tau_buf >= 45ms, jitter = 0ms (fully absorbed!) and effective static delay = tau_buf.
    print("\n=== Eval 3: Jitter Buffer Pareto Frontier (Channel: 30 +/- 15ms) ===", flush=True)
    buf_depths_steps = [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]  # 30ms ~ 80ms
    pareto_strong, pareto_mild = [], []
    for b in buf_depths_steps:
        # Exact residual jitter when buffering a [15ms, 45ms] channel to target depth b*5 ms:
        # Any packet arriving <= b*5 is held until b*5; any packet > b*5 arrives late.
        # Effective delay = max(b, d_channel). Here we simulate the exact jitter if b < 9, else 0 jitter.
        if b < 9:
            # Approximate residual jitter amplitude around effective mean
            eff_min = b
            eff_max = 9
            eff_mean = (eff_min + eff_max) // 2
            eff_amp = max(1, (eff_max - eff_min) // 2)
            r_strong = eval_transformer(modelB, delay_steps=eff_mean, cond_tau_ms=b * 5.0, jitter_amp_steps=eff_amp, wind_strength=15.0, device=device)
            r_mild = eval_transformer(modelB, delay_steps=eff_mean, cond_tau_ms=b * 5.0, jitter_amp_steps=eff_amp, wind_strength=8.0, device=device)
        else:
            r_strong = eval_transformer(modelB, delay_steps=b, cond_tau_ms=b * 5.0, jitter_amp_steps=0, wind_strength=15.0, device=device)
            r_mild = eval_transformer(modelB, delay_steps=b, cond_tau_ms=b * 5.0, jitter_amp_steps=0, wind_strength=8.0, device=device)

        r_strong["buffer_ms"] = b * 5
        r_mild["buffer_ms"] = b * 5
        pareto_strong.append(r_strong)
        pareto_mild.append(r_mild)
        print(
            f"[Buffer={b*5:2d}ms] StrongWind(15): ret={r_strong['mean_return']:7.1f}, surv={r_strong['survival_rate']*100:5.1f}% | "
            f"MildWind(8): ret={r_mild['mean_return']:7.1f}, surv={r_mild['survival_rate']*100:5.1f}%",
            flush=True,
        )

    all_res = {
        "native_experts": native_experts,
        "modelA_static": res_A_static,
        "modelB_static": res_B_static,
        "jitter_sweep": res_jitter_sweep,
        "pareto_strong_wind": pareto_strong,
        "pareto_mild_wind": pareto_mild,
    }
    with open(os.path.join(res_dir, "stage2_full_results.json"), "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)

    # ---------------- Plotting ----------------
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})

    # Fig 1: Risk-Averse Phase Transition
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    taus = [r["delay_ms"] for r in res_B_static]

    axes[0].plot(taus, [r["mean_theta_deg"] for r in native_experts], "o--", color="#2ca02c", label="Native PPO Experts")
    axes[0].plot(taus, [r["mean_theta_deg"] for r in res_B_static], "s-", color="#1f77b4", lw=2.2, label="Model-B (Native Multi-Latency)")
    axes[0].plot(taus, [r["mean_theta_deg"] for r in res_A_static], "^-", color="#d62728", lw=2.0, label="Model-A (0ms Relabeled)")
    axes[0].set_title("Risk-Averse Phase Transition\n(Equilibrium Forward Tilt)")
    axes[0].set_xlabel("Static Latency τ (ms)")
    axes[0].set_ylabel("Mean Tilt Angle θ (deg)")
    axes[0].legend()

    axes[1].plot(taus, [r["survival_rate"] * 100 for r in native_experts], "o--", color="#2ca02c", label="Native PPO Experts")
    axes[1].plot(taus, [r["survival_rate"] * 100 for r in res_B_static], "s-", color="#1f77b4", lw=2.2, label="Model-B (Native)")
    axes[1].plot(taus, [r["survival_rate"] * 100 for r in res_A_static], "^-", color="#d62728", lw=2.0, label="Model-A (0ms Relabeled)")
    axes[1].set_title("Gust Survival Rate vs Latency")
    axes[1].set_xlabel("Static Latency τ (ms)")
    axes[1].set_ylabel("Full-Episode Survival (%)")
    axes[1].legend()

    axes[2].plot(taus, [r["mean_return"] for r in native_experts], "o--", color="#2ca02c", label="Native PPO Experts")
    axes[2].plot(taus, [r["mean_return"] for r in res_B_static], "s-", color="#1f77b4", lw=2.2, label="Model-B (Native)")
    axes[2].plot(taus, [r["mean_return"] for r in res_A_static], "^-", color="#d62728", lw=2.0, label="Model-A (0ms Relabeled)")
    axes[2].set_title("Mean Episode Return vs Latency")
    axes[2].set_xlabel("Static Latency τ (ms)")
    axes[2].set_ylabel("Mean Return")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(res_dir, "fig1_risk_averse_phase_transition.png"), dpi=160)
    plt.close()

    # Fig 2 & Fig 3 side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    j_amps = [r["jitter_ms"] for r in res_jitter_sweep]
    axes[0].plot(j_amps, [r["mean_return"] for r in res_jitter_sweep], "o-", color="#d62728", lw=2.2)
    axes[0].set_title("Jitter Collapse Threshold\n(Mean τ = 30ms, Unbuffered Sinusoidal Jitter)")
    axes[0].set_xlabel("Jitter Amplitude A (ms)")
    axes[0].set_ylabel("Mean Return")

    b_ms = [r["buffer_ms"] for r in pareto_strong]
    axes[1].plot(b_ms, [r["mean_return"] for r in pareto_strong], "s-", color="#1f77b4", lw=2.2, label="Strong Wind (15 rad/s²)")
    axes[1].plot(b_ms, [r["mean_return"] for r in pareto_mild], "o--", color="#ff7f0e", lw=2.0, label="Mild Wind (8 rad/s²)")
    axes[1].axvline(45.0, color="gray", linestyle=":", label="Peak Channel Latency (45ms)")
    axes[1].set_title("Jitter Buffer Pareto Frontier\n(Channel: 30 ± 15ms)")
    axes[1].set_xlabel("Jitter Buffer Depth τ_buf (ms)")
    axes[1].set_ylabel("Mean Return")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(res_dir, "fig2_jitter_and_pareto_frontier.png"), dpi=160)
    plt.close()

    print("\nAll evaluations and plots saved to:", res_dir, flush=True)


if __name__ == "__main__":
    main()
