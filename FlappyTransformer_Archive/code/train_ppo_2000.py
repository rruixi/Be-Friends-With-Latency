"""High-Throughput PPO Anti-Fragile Training up to 2000 updates (resuming from PPO-620).

Performance optimizations for RTX 5070 Ti:
  - 4x parallel envs: num_envs=256 (vs 64 previously) -> 4x larger rollout batch
  - rollout_steps=128 -> 32,768 transitions/update (2x data/update, 2x fewer Python loops)
  - Larger minibatch_size=4096 for high GPU saturation during PPO epochs
  - BF16 mixed precision (torch.amp.autocast('cuda', dtype=torch.bfloat16))
  - TF32 matmul enabled (torch.set_float32_matmul_precision('high'))

Resumes from flappy_transformer_ppo_620.pt -> trains 1380 more updates (620 -> 2000),
saves best checkpoint to flappy_transformer_ppo_2000.pt, logs scaling curve, and
runs the full 200-pipe benchmark (320 birds/point) at the end.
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
from train_ppo_antifragile import ActorCriticTransformer, AutoResetJitterEnv, quick_eval

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True

BASE_DIR = "E:/BeFriendsWithLatency/flappy_transformer"
PPO_620 = f"{BASE_DIR}/flappy_transformer_ppo_620.pt"
PPO_2000 = f"{BASE_DIR}/flappy_transformer_ppo_2000.pt"
OUT_DIR = f"{BASE_DIR}/results_ppo"
os.makedirs(OUT_DIR, exist_ok=True)

N_DELAYS = 15
MAXD = N_DELAYS - 1
HIST_LEN = 16


def train_ppo_to_2000(start_upd=620, target_upd=2000):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extra_updates = target_upd - start_upd
    print(
        f"=== High-Throughput PPO Anti-Fragile ({start_upd} -> {target_upd}, +{extra_updates} updates) on {device} ===",
        flush=True,
    )

    base_model = LatencyTransformer().to(device)
    base_model.load_state_dict(torch.load(PPO_620, map_location=device, weights_only=True))
    ac = ActorCriticTransformer(base_model).to(device)

    optimizer = torch.optim.Adam(
        [
            {"params": ac.base.parameters(), "lr": 1.0e-4},
            {"params": ac.value_head.parameters(), "lr": 5.0e-4},
        ],
        eps=1e-5,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=extra_updates, eta_min=5e-6
    )

    # Optimized throughput settings
    num_envs = 256
    rollout_steps = 128  # 32,768 transitions per update
    gamma = 0.99
    gae_lambda = 0.95
    clip_eps = 0.2
    ent_coef = 0.002
    vf_coef = 0.5
    ppo_epochs = 4
    minibatch_size = 4096

    vec_env = AutoResetJitterEnv(num_envs=num_envs, seed=4026)
    tau_fixed = torch.full((num_envs,), 7.0 / MAXD, dtype=torch.float32, device=device)

    periods = [5, 40, 100, 200, 400, 1000]
    init_eval = quick_eval(ac.base, device, periods)
    best_mean = float(np.mean(list(init_eval.values())))
    torch.save(ac.base.state_dict(), PPO_2000)

    log_upds = [start_upd]
    log_avgs = [best_mean]
    log_per = {p: [init_eval[p]] for p in periods}
    print(f"Start from PPO-{start_upd} | init_eval_avg={best_mean:.1f}/200", flush=True)

    use_bf16 = device.type == "cuda"
    t0 = time.perf_counter()

    for upd in range(1, extra_updates + 1):
        ac.eval()
        buf_hist = np.zeros((rollout_steps, num_envs, HIST_LEN, 5), dtype=np.float32)
        buf_act = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        buf_logp = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        buf_val = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        buf_rew = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        buf_done = np.zeros((rollout_steps, num_envs), dtype=np.float32)

        ep_scores = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            for t in range(rollout_steps):
                h = vec_env.get_hist()
                buf_hist[t] = h
                seq_t = torch.from_numpy(h).to(device, non_blocking=True)
                logits, val = ac.forward_ac(seq_t, tau_fixed)
                logits_f = logits.float()
                dist = torch.distributions.Bernoulli(logits=logits_f)
                action = dist.sample()
                logp = dist.log_prob(action)

                act_np = action.cpu().numpy().astype(np.int32)
                rew, done, sc = vec_env.step(act_np)
                ep_scores.extend(sc)

                buf_act[t] = act_np
                buf_logp[t] = logp.cpu().numpy()
                buf_val[t] = val.float().cpu().numpy()
                buf_rew[t] = rew
                buf_done[t] = done

            h_next = vec_env.get_hist()
            _, next_val = ac.forward_ac(torch.from_numpy(h_next).to(device), tau_fixed)
            next_val = next_val.float().cpu().numpy()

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

        B = rollout_steps * num_envs
        b_hist = torch.from_numpy(buf_hist.reshape(B, HIST_LEN, 5)).to(device, non_blocking=True)
        b_act = torch.from_numpy(buf_act.reshape(B)).to(device, non_blocking=True)
        b_logp = torch.from_numpy(buf_logp.reshape(B)).to(device, non_blocking=True)
        b_adv = torch.from_numpy(adv.reshape(B)).to(device, non_blocking=True)
        b_ret = torch.from_numpy(ret.reshape(B)).to(device, non_blocking=True)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_tau = torch.full((minibatch_size,), 7.0 / MAXD, dtype=torch.float32, device=device)

        ac.train()
        for _ in range(ppo_epochs):
            perm = torch.randperm(B, device=device)
            for start in range(0, B, minibatch_size):
                idx = perm[start : start + minibatch_size]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits, val = ac.forward_ac(b_hist[idx], b_tau[: len(idx)])
                logits_f = logits.float()
                val_f = val.float()
                dist = torch.distributions.Bernoulli(logits=logits_f)
                new_logp = dist.log_prob(b_act[idx])
                entropy = dist.entropy().mean()

                ratio = (new_logp - b_logp[idx]).exp()
                pg1 = -b_adv[idx] * ratio
                pg2 = -b_adv[idx] * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = F.mse_loss(val_f, b_ret[idx])
                loss = pg_loss + vf_coef * v_loss - ent_coef * entropy

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                optimizer.step()

        scheduler.step()

        cur_upd = start_upd + upd
        mean_ep = float(np.mean(ep_scores)) if ep_scores else 0.0
        if upd % 30 == 0 or upd == 1 or upd == extra_updates:
            eval_res = quick_eval(ac.base, device, periods)
            avg_eval = float(np.mean(list(eval_res.values())))
            log_upds.append(cur_upd)
            log_avgs.append(avg_eval)
            for p in periods:
                log_per[p].append(eval_res[p])
            if avg_eval > best_mean:
                best_mean = avg_eval
                torch.save(ac.base.state_dict(), PPO_2000)
            res_str = " ".join(f"{p*5}ms:{eval_res[p]:5.1f}" for p in periods)
            elapsed = time.perf_counter() - t0
            sps = (upd * B) / max(1e-6, elapsed)
            print(
                f"Upd {cur_upd:4d}/{target_upd} | t={elapsed:6.1f}s ({sps/1e3:4.1f}k steps/s) | "
                f"ep={mean_ep:5.1f} | eval={avg_eval:5.1f} (best={best_mean:5.1f}) | {res_str}",
                flush=True,
            )

    np.savez(
        f"{OUT_DIR}/ppo_2000_curve.npz",
        upds=np.array(log_upds),
        avgs=np.array(log_avgs),
        **{f"p{p}": np.array(log_per[p]) for p in periods},
    )
    print(f"\nPPO -> {target_upd} finished in {time.perf_counter()-t0:.1f}s! Best eval avg = {best_mean:.1f}/200", flush=True)


@torch.no_grad()
def full_benchmark_2000(device):
    print("\n=== Running Final 200-Pipe Benchmark for PPO-2000 (320 birds/point) ===", flush=True)
    ppo_model = LatencyTransformer().to(device)
    ppo_model.load_state_dict(torch.load(PPO_2000, map_location=device, weights_only=True))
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
            print(
                f"  eval step {step:5d}/{max_steps} | active={len(alive_idx):4d}/{total_birds} | elapsed={time.perf_counter()-t0:4.1f}s",
                flush=True,
            )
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
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = ppo_model(
                    torch.from_numpy(hist[sub]).to(device),
                    torch.from_numpy(tau_const[sub]).to(device),
                )
            prob = torch.sigmoid(logits.float()).cpu().numpy()
            act[sub] = (prob > 0.5).astype(np.int32)

        prev_act[alive_idx] = act[alive_idx].astype(np.float32)
        obs, done = env.step(channel.push_and_pop(act, cur_delay))
        if done:
            break

    ppo_scores = env.score.reshape(len(periods), n_runs, n_envs).mean(axis=2)
    ppo2000_mean = ppo_scores.mean(axis=1)
    ppo2000_std = ppo_scores.std(axis=1)

    prev = np.load(f"{BASE_DIR}/results_blind/transformer_200_blind_tau.npz")
    ppo120 = np.load(f"{OUT_DIR}/transformer_200_ppo_vs_buffer.npz")
    ppo620 = np.load(f"{OUT_DIR}/transformer_200_ppo620_vs_buffer.npz")

    print("\n=== Final Comparison (Mean Pipes / 200) ===", flush=True)
    print(f"{'Period':>8s} | {'Buf60(Blind)':>12s} | {'PPO-2000':>12s} | {'PPO-620':>10s} | {'PPO-120':>10s} | {'Oracle':>10s} | {'Lag50ms':>10s}", flush=True)
    print("-" * 90, flush=True)
    for i, p in enumerate(periods):
        print(
            f"{p*5:6d}ms | {prev['buf60_blind_mean'][i]:12.1f} | {ppo2000_mean[i]:12.1f} | "
            f"{ppo620['ppo620_mean'][i]:10.1f} | {ppo120['ppo_mean'][i]:10.1f} | "
            f"{prev['oracle_mean'][i]:10.1f} | {prev['lagged_mean'][i]:10.1f}",
            flush=True,
        )

    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=160)
    x_sec = np.array(periods, dtype=np.float32) * 0.005
    labels = ["25ms", "0.2s", "0.5s", "1s", "2s", "5s"]

    ax.errorbar(x_sec, prev["buf60_blind_mean"], yerr=prev["buf60_blind_std"],
                fmt="o-", color="#184775", lw=2.6, capsize=3, ms=6,
                label="Static BC + 60ms Jitter Buffer (blind: tau_in=60ms)")
    ax.errorbar(x_sec, ppo2000_mean, yerr=ppo2000_std,
                fmt="D-", color="#d62728", lw=2.6, capsize=3, ms=6,
                label="PPO Anti-Fragile DR — 2000 updates (~55M steps, blind)")
    ax.errorbar(x_sec, ppo620["ppo620_mean"], yerr=ppo620["ppo620_std"],
                fmt="d--", color="#ff7f0e", lw=1.8, capsize=3, ms=5,
                label="PPO Anti-Fragile DR — 620 updates (~10M steps, blind)")
    ax.errorbar(x_sec, ppo120["ppo_mean"], yerr=ppo120["ppo_std"],
                fmt="v:", color="#e377c2", lw=1.6, capsize=3, ms=5,
                label="PPO Anti-Fragile DR — 120 updates (~2M steps, blind)")
    ax.errorbar(x_sec, prev["oracle_mean"], yerr=prev["oracle_std"],
                fmt="s--", color="#2e7d32", lw=1.8, capsize=3, ms=5,
                label="Static BC + Oracle tau (God-view, no buffer)")
    ax.errorbar(x_sec, prev["lagged_mean"], yerr=prev["lagged_std"],
                fmt="^-.", color="#9467bd", lw=1.8, capsize=3, ms=5,
                label="Static BC + Lagged 50ms probe (no buffer)")

    ax.set_xscale("log")
    ax.set_xticks(x_sec)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(-5, 215)
    ax.set_xlabel("How often raw delay (0~70ms) is re-sampled (log scale)", fontsize=11)
    ax.set_ylabel("Mean pipes passed (40 birds, 8 runs, max 200)", fontsize=11)
    ax.set_title("Anti-Fragile RL Scaling to 2000 Updates (~55M Steps) vs Blind 60ms Jitter Buffer",
                 fontsize=13, fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="center right", fontsize=8.4, framealpha=0.92)

    fig.tight_layout()
    out_png = f"{OUT_DIR}/transformer_200_ppo2000_vs_buffer.png"
    fig.savefig(out_png)
    plt.close(fig)
    np.savez(
        f"{OUT_DIR}/transformer_200_ppo2000_vs_buffer.npz",
        periods=np.array(periods),
        ppo2000_mean=ppo2000_mean,
        ppo2000_std=ppo2000_std,
    )
    print(f"Saved {out_png}", flush=True)


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ppo_to_2000(start_upd=620, target_upd=2000)
    full_benchmark_2000(dev)
