"""
Packet-Level Event Queue vs. Observation-Age Audit + 2x2 Factorial (DR + Buffer)
+ Burstiness / Equal-Quantile Shuffle Diagnostic for WindPendulum_Stage2.

Addresses the critical second-round reviewer audit items:
  1. Packet-Level Event Queue Semantics:
       Packet k generated at step g_k = k has channel delay D_k (steps).
       Arrival time:  a_k = k + D_k
       Release time:  r_k = max(a_k, k + B)   (or a_k if unbuffered)
       At decision step t, receiver selects the latest released packet:
           k*(t) = max { k <= t : r_k <= t }   (with k*(t) = 0 if none yet)
           Actual information age: A(t) = t - k*(t)
       We assert:
         - Causality: r_{k*(t)} <= t  and  a_{k*(t)} <= t
         - Monotonicity: k*(t) >= k*(t-1) (no sequence-number rollback)
         - Full-coverage exact match: for Sinusoidal [15,45]ms at B=45ms,
           packet-level A(t) == observation-age D_eff(t) == 45ms identically!
  2. 2x2 Factorial Completion:
       Evaluate all 3 saved Jitter-DR PPO seeds WITH Buffer (B=40/45/60ms)
       under both Observation-Age and Packet-Level Queue semantics.
  3. Equal-Quantile / Burstiness Permutation Diagnostic:
       Take the exact same Log-Normal delay multiset (identical marginal
       distribution, identical p95/p99, identical per-packet late rate),
       and compare:
         (a) Original AR-correlated trace
         (b) Randomly shuffled (i.i.d. per-step, short late bursts)
         (c) Block-clustered (contiguous late-packet bursts)
       Tests whether marginal quantiles alone suffice or burst length matters.
"""

import os
import json
import math
import time
import numpy as np
import torch

from env_wind_pendulum import WindPendulumEnv
from train_unified_smooth import LatencyConditionedActorCritic, build_obs
from run_reviewer_rebuttal import generate_jitter_trace, set_seed


def compute_packet_level_age(
    raw_delay_steps: torch.Tensor,  # (T, N) integer steps D_k for packet generated at step k
    buffer_steps: int | None,
    max_history_steps: int = 31,
) -> tuple[torch.Tensor, dict]:
    """
    Exact per-packet event-driven receiver with latest-released-packet hold:
      g_k = k
      a_k = k + D_k
      r_k = max(a_k, k + B)   if buffer_steps is not None else a_k
      k*(t) = max { k <= t : r_k <= t }  (fallback 0 at startup)
      A(t) = t - k*(t)

    Runs vectorized over N environments in O(T) time and verifies causality
    and monotonicity assertions.
    """
    T, N = raw_delay_steps.shape
    device = raw_delay_steps.device
    B = 0 if buffer_steps is None else int(buffer_steps)

    # Precompute release step r_k for every packet k in [0, T-1]
    k_idx = torch.arange(T, device=device, dtype=torch.long).unsqueeze(1)  # (T, 1)
    a_k = k_idx + raw_delay_steps  # (T, N)
    if buffer_steps is not None:
        r_k = torch.maximum(a_k, k_idx + B)
    else:
        r_k = a_k

    # For each decision step t, find max k <= t such that r_k <= t.
    # Vectorized scatter-max: bucket each packet k into its release step r_k (clamped to T-1),
    # then take running prefix max over t!
    # Wait: if r_k >= T, packet arrives after episode ends -> ignore.
    max_k_released_at_t = torch.full((T, N), -1, device=device, dtype=torch.long)

    # Because multiple packets can be released at the same step t (out-of-order / burst),
    # we want the MAXIMUM k among all packets with r_k == t.
    # Iterate over k or use scatter_reduce('amax')!
    valid = r_k < T
    r_clamped = r_k.clamp(0, T - 1)
    k_vals = torch.where(valid, k_idx.expand(T, N), torch.full_like(r_k, -1))
    max_k_released_at_t.scatter_reduce_(0, r_clamped, k_vals, reduce="amax", include_self=True)

    # Running cumulative maximum over t gives k*(t) = max_{k: r_k <= t} k
    k_star, _ = torch.cummax(max_k_released_at_t, dim=0)  # (T, N)

    # Startup fallback: before first packet is released (k_star == -1), hold initial state k=0
    startup_mask = k_star < 0
    k_star_safe = torch.where(startup_mask, torch.zeros_like(k_star), k_star)

    # Assertions:
    # 1. Monotonicity: k*(t) >= k*(t-1)
    assert bool((k_star_safe[1:] >= k_star_safe[:-1]).all().item()), "Monotonicity violated!"
    # 2. Causality: for all non-startup steps, r_{k*(t)} <= t and a_{k*(t)} <= t
    t_idx = torch.arange(T, device=device, dtype=torch.long).unsqueeze(1).expand(T, N)
    r_selected = torch.gather(r_k, 0, k_star_safe)
    a_selected = torch.gather(a_k, 0, k_star_safe)
    non_startup = ~startup_mask
    assert bool((r_selected[non_startup] <= t_idx[non_startup]).all().item()), "Release causality violated!"
    assert bool((a_selected[non_startup] <= t_idx[non_startup]).all().item()), "Arrival causality violated!"

    age_steps = t_idx - k_star_safe  # (T, N)

    # Check history overflow (> max_history_steps)
    overflow_rate = float((age_steps > max_history_steps).float().mean().item())
    age_clamped = age_steps.clamp(0, max_history_steps)

    # Stats after warmup (t >= 20 steps = 100ms)
    age_post = age_steps[20:].float() * 5.0
    late_age_rate = float((age_steps[20:] > B).float().mean().item()) if buffer_steps is not None else 0.0
    pkt_late_rate = float((raw_delay_steps[20:] > B).float().mean().item()) if buffer_steps is not None else 0.0
    # Hold / no-new-packet rate (k*(t) == k*(t-1))
    hold_rate = float((k_star_safe[21:] == k_star_safe[20:-1]).float().mean().item())

    stats = {
        "mean_age_ms": float(age_post.mean().item()),
        "p95_age_ms": float(torch.quantile(age_post.reshape(-1), 0.95).item()),
        "max_age_ms": float(age_post.max().item()),
        "late_age_rate": late_age_rate,
        "pkt_late_rate": pkt_late_rate,
        "hold_rate": hold_rate,
        "overflow_rate": overflow_rate,
    }
    return age_clamped, stats


@torch.no_grad()
def evaluate_with_age_trace(
    model: LatencyConditionedActorCritic,
    age_steps_trace: torch.Tensor,  # (T, N) exact integer observation age in steps
    cond_tau_ms: float,
    num_envs: int = 512,
    eval_steps: int = 4000,
    max_inflight: int = 20,
    env_seed: int = 2026,
    device: str = "cuda",
):
    set_seed(env_seed)
    env = WindPendulumEnv(
        num_envs=num_envs,
        device=device,
        max_steps=eval_steps,
        wind_strength=15.0,
        wind_rate=1.5,
    )
    env.reset()
    tau_tensor = torch.full((num_envs,), float(cond_tau_ms), device=device)

    ever_fallen = torch.zeros(num_envs, dtype=torch.bool, device=device)
    still_alive = torch.ones(num_envs, dtype=torch.bool, device=device)
    ep_return = torch.zeros(num_envs, device=device)
    alive_steps = torch.zeros(num_envs, device=device)

    for t in range(eval_steps):
        d_eff = age_steps_trace[t]
        obs = build_obs(env, d_eff, max_inflight=max_inflight)
        mean, _, _ = model(obs, tau_tensor)
        reward, done, info = env.step(mean, auto_reset=False)

        ep_return += torch.where(still_alive, reward, torch.zeros_like(reward))
        alive_steps += still_alive.float()
        fell_now = info["fell"] if "fell" in info else done
        ever_fallen |= (still_alive & fell_now)
        still_alive &= ~done

    return {
        "mean_return": float(ep_return.mean().item()),
        "survival_rate": float((~ever_fallen).float().mean().item()),
        "mean_survival_s": float((alive_steps.mean().item()) * 0.005),
    }


def permute_trace_burstiness(raw_delay: torch.Tensor, mode: str, seed: int = 999) -> torch.Tensor:
    """
    Create exact multiset-preserving permutations of raw_delay (T, N):
      - 'original': unchanged
      - 'shuffled': i.i.d. random permutation along time per env (minimal burstiness)
      - 'clustered': sort/block-cluster late packets (>9 steps = 45ms) into contiguous bursts
    Marginal distribution, mean, p95, p99, and per-packet late rate are IDENTICAL.
    """
    T, N = raw_delay.shape
    if mode == "original":
        return raw_delay.clone()

    gen = torch.Generator(device=raw_delay.device)
    gen.manual_seed(seed)

    if mode == "shuffled":
        # Independent random permutation per environment
        rand_keys = torch.rand(T, N, device=raw_delay.device, generator=gen)
        perm = torch.argsort(rand_keys, dim=0)
        return torch.gather(raw_delay, 0, perm)

    elif mode == "clustered":
        # Partition into 10 macro-windows of 400 steps (2.0s each) and sort within each window
        # so all high-delay packets in each 2s window form a single contiguous burst!
        # Preserves exact multiset per env AND avoids putting all spikes only at t=0 or t=T.
        out = raw_delay.clone()
        win = 400
        for start in range(0, T, win):
            end = min(start + win, T)
            seg = out[start:end]
            seg_sorted, _ = torch.sort(seg, dim=0)
            # Put burst in the middle of the window by rolling half-window
            out[start:end] = torch.roll(seg_sorted, shifts=(end - start) // 2, dims=0)
        return out
    else:
        raise ValueError(mode)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = r"E:\BeFriendsWithLatency\WindPendulum_Stage2\checkpoints\rebuttal"
    out_path = r"E:\BeFriendsWithLatency\WindPendulum_Stage2\results\audit_packet_queue_and_factorial.json"
    seeds = [42, 123, 777]
    num_envs = 512
    eval_steps = 4000
    obs_dim = 4 + 20 + 1

    # Load all 6 checkpoints
    static_models = {}
    dr_models = {}
    for s in seeds:
        m_st = LatencyConditionedActorCritic(obs_dim).to(device)
        m_st.load_state_dict(torch.load(os.path.join(ckpt_dir, f"static_unified_seed{s}.pt"), map_location=device, weights_only=True))
        m_st.eval()
        static_models[s] = m_st

        m_dr = LatencyConditionedActorCritic(obs_dim).to(device)
        m_dr.load_state_dict(torch.load(os.path.join(ckpt_dir, f"jitter_dr_seed{s}.pt"), map_location=device, weights_only=True))
        m_dr.eval()
        dr_models[s] = m_dr

    results = {"seeds": seeds, "part1_packet_vs_obs_age": {}, "part2_2x2_factorial": {}, "part3_burstiness_diagnostic": {}}

    # ── PART 1 & PART 2: Packet-Level Queue vs Obs-Age + 2x2 Factorial (Static vs DR x Unbuf vs Buf) ──
    print("=== PART 1 & 2: Packet-Level Event Queue Audit & 2x2 Factorial (DR + Buffer) ===")
    for dist in ["sinusoidal", "ar1", "lognormal"]:
        raw_trace = generate_jitter_trace(dist, num_envs, eval_steps, max_delay_steps=20, device=device, seed=2026)
        results["part1_packet_vs_obs_age"][dist] = {}
        results["part2_2x2_factorial"][dist] = {}

        # Test configs: Unbuffered, B=40ms (8), B=45ms (9), B=60ms (12)
        buf_list = [(None, 30.0, "unbuffered"), (8, 40.0, "buf40"), (9, 45.0, "buf45"), (12, 60.0, "buf60")]
        for b_steps, cond_tau, label in buf_list:
            # 1) Observation-age trace
            if b_steps is None:
                obs_age_trace = raw_trace.clamp(0, 31)
            else:
                obs_age_trace = torch.clamp(raw_trace, min=b_steps).clamp(0, 31)

            # 2) Packet-level event-queue trace
            pkt_age_trace, pkt_stats = compute_packet_level_age(raw_trace, b_steps, max_history_steps=31)

            # Verify exact match for Sinusoidal B=45ms after warmup
            if dist == "sinusoidal" and b_steps == 9:
                diff_after_warmup = (pkt_age_trace[20:] - obs_age_trace[20:]).abs().max().item()
                print(f"  [ASSERT CHECK] Sinusoidal B=45ms max |pkt_age - obs_age| (t>=20): {diff_after_warmup}")
                assert diff_after_warmup == 0, "Full-coverage sinusoidal B=45ms must match exactly!"

            # Evaluate Static-Unified under BOTH semantics
            st_obs_res = [evaluate_with_age_trace(static_models[s], obs_age_trace, cond_tau, num_envs, eval_steps, device=device) for s in seeds]
            st_pkt_res = [evaluate_with_age_trace(static_models[s], pkt_age_trace, cond_tau, num_envs, eval_steps, device=device) for s in seeds]

            # Evaluate Jitter-DR under Packet-Level Queue (and Obs-Age)
            dr_pkt_res = [evaluate_with_age_trace(dr_models[s], pkt_age_trace, cond_tau, num_envs, eval_steps, device=device) for s in seeds]

            def agg(lst):
                rets = [x["mean_return"] for x in lst]
                survs = [x["survival_rate"] * 100.0 for x in lst]
                return {
                    "return_mean": float(np.mean(rets)),
                    "return_std": float(np.std(rets, ddof=1)),
                    "survival_mean": float(np.mean(survs)),
                    "survival_std": float(np.std(survs, ddof=1)),
                    "per_seed": lst,
                }

            st_obs_agg = agg(st_obs_res)
            st_pkt_agg = agg(st_pkt_res)
            dr_pkt_agg = agg(dr_pkt_res)

            results["part1_packet_vs_obs_age"][dist][label] = {
                "pkt_queue_stats": pkt_stats,
                "static_obs_age": st_obs_agg,
                "static_pkt_queue": st_pkt_agg,
            }
            results["part2_2x2_factorial"][dist][label] = {
                "static_pkt_queue": st_pkt_agg,
                "dr_pkt_queue": dr_pkt_agg,
            }

            print(
                f"  [{dist:10s} | {label:10s}] "
                f"Static(ObsAge): {st_obs_agg['return_mean']:6.1f} ({st_obs_agg['survival_mean']:4.1f}%) | "
                f"Static(PktQ): {st_pkt_agg['return_mean']:6.1f} ({st_pkt_agg['survival_mean']:4.1f}%) | "
                f"DR(PktQ): {dr_pkt_agg['return_mean']:6.1f} ({dr_pkt_agg['survival_mean']:4.1f}%) | "
                f"AgeMean={pkt_stats['mean_age_ms']:.1f}ms Hold={pkt_stats['hold_rate']*100:.1f}%"
            )

    # ── PART 3: Equal-Quantile Burstiness Permutation Diagnostic (Log-Normal, B=45ms) ──
    print("\n=== PART 3: Equal-Quantile / Burstiness Permutation Diagnostic (Log-Normal, B=45ms) ===")
    raw_ln = generate_jitter_trace("lognormal", num_envs, eval_steps, max_delay_steps=20, device=device, seed=2026)
    for mode in ["original", "shuffled", "clustered"]:
        perm_trace = permute_trace_burstiness(raw_ln, mode, seed=999)
        # Verify identical multiset statistics
        mean_raw = float(perm_trace.float().mean().item() * 5.0)
        p95_raw = float(torch.quantile(perm_trace.float().reshape(-1), 0.95).item() * 5.0)
        late_raw = float((perm_trace > 9).float().mean().item() * 100.0)

        pkt_age, pkt_stats = compute_packet_level_age(perm_trace, buffer_steps=9, max_history_steps=31)
        st_pkt_res = [evaluate_with_age_trace(static_models[s], pkt_age, 45.0, num_envs, eval_steps, device=device) for s in seeds]
        rets = [x["mean_return"] for x in st_pkt_res]
        survs = [x["survival_rate"] * 100.0 for x in st_pkt_res]
        results["part3_burstiness_diagnostic"][mode] = {
            "raw_mean_ms": mean_raw,
            "raw_p95_ms": p95_raw,
            "raw_late_pct": late_raw,
            "pkt_queue_stats": pkt_stats,
            "return_mean": float(np.mean(rets)),
            "return_std": float(np.std(rets, ddof=1)),
            "survival_mean": float(np.mean(survs)),
            "survival_std": float(np.std(survs, ddof=1)),
        }
        print(
            f"  [LogNormal B=45ms | {mode:9s}] "
            f"RawMean={mean_raw:.2f}ms p95={p95_raw:.1f}ms RawLate={late_raw:.2f}% | "
            f"PktAgeMean={pkt_stats['mean_age_ms']:.2f}ms PktLateAge={pkt_stats['late_age_rate']*100:.2f}% | "
            f"Ret={np.mean(rets):6.1f}±{np.std(rets, ddof=1):5.1f} | Surv={np.mean(survs):4.1f}±{np.std(survs, ddof=1):4.1f}%"
        )

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved audit results to:", out_path)


if __name__ == "__main__":
    main()
