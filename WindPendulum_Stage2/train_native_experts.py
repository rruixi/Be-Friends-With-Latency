"""
Stage 2 - Step 1: Train Native Delayed PPO Experts across dense latency grid
tau in {0, 10, 20, 30, 40, 50, 60, 70, 80} ms (delay_steps in {0, 2, 4, 6, 8, 10, 12, 14, 16})
with stronger Poisson wind gusts (wind_strength=15.0, wind_rate=1.5, fall_penalty=35.0).

Improvements over pilot:
  - Separate `fallen` vs `timeout` for true survival_rate.
  - Linear LR decay + best-checkpoint tracking during training for clean convergence.
  - Collect high-quality trajectory dataset (.npz) from both:
      (a) Native experts at each tau (for Model-B: Native Multi-Latency Transformer)
      (b) 0ms expert trajectories with delayed observation alignment (for Model-A: 0ms-Relabeled Transformer)
"""

import os
import json
import time
import math
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from env_wind_pendulum import WindPendulumEnv


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.actor_mean = nn.Linear(hidden_dim, 1)
        self.actor_logstd = nn.Parameter(torch.full((1,), -0.5))
        self.critic = nn.Linear(hidden_dim, 1)

        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)
        nn.init.zeros_(self.actor_mean.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

    def forward(self, x: torch.Tensor):
        h = self.net(x)
        mean = torch.tanh(self.actor_mean(h)).squeeze(-1)
        std = torch.exp(self.actor_logstd.clamp(-3.0, 0.5)).expand_as(mean)
        val = self.critic(h).squeeze(-1)
        return mean, std, val


def build_policy_obs(env: WindPendulumEnv, delay_steps: int | torch.Tensor, max_inflight: int = 20):
    delayed_obs = env.get_delayed_obs(delay_steps)
    inflight = env.get_inflight_actions(max_inflight)
    return torch.cat([delayed_obs, inflight], dim=-1)


@torch.no_grad()
def evaluate_policy(
    model: ActorCritic,
    delay_steps: int,
    num_envs: int = 512,
    eval_steps: int = 4000,
    max_inflight: int = 20,
    jitter_amp_steps: int = 0,
    device: str = "cuda",
):
    env = WindPendulumEnv(num_envs=num_envs, device=device, max_steps=eval_steps)
    env.reset()

    total_reward = torch.zeros(num_envs, device=device)
    alive_steps = torch.zeros(num_envs, device=device)
    theta_sum = torch.zeros(num_envs, device=device)
    margin_sum = torch.zeros(num_envs, device=device)
    still_alive = torch.ones(num_envs, dtype=torch.bool, device=device)
    ever_fallen = torch.zeros(num_envs, dtype=torch.bool, device=device)

    phases = torch.rand(num_envs, device=device) * 2 * math.pi
    for t in range(eval_steps):
        if jitter_amp_steps > 0:
            d = delay_steps + torch.round(jitter_amp_steps * torch.sin(2 * math.pi * t / 200.0 + phases)).long()
            d = d.clamp(0, env.max_delay_steps)
        else:
            d = delay_steps

        obs = build_policy_obs(env, d, max_inflight=max_inflight)
        mean, _, _ = model(obs)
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
    survival_rate = (~ever_fallen).float().mean().item()
    mean_survival_s = (alive_steps.mean().item()) * env.dt
    mean_return = total_reward.mean().item()
    return {
        "delay_ms": delay_steps * 5,
        "jitter_ms": jitter_amp_steps * 5,
        "mean_return": mean_return,
        "survival_rate": survival_rate,
        "mean_survival_s": mean_survival_s,
        "mean_theta_rad": mean_theta,
        "mean_theta_deg": math.degrees(mean_theta),
        "mean_margin_rad": mean_margin,
        "mean_margin_deg": math.degrees(mean_margin),
    }


def train_native_expert(
    delay_steps: int,
    num_envs: int = 2048,
    num_updates: int = 240,
    rollout_len: int = 64,
    max_inflight: int = 20,
    lr: float = 3e-4,
    gamma: float = 0.992,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    device: str = "cuda",
):
    env = WindPendulumEnv(num_envs=num_envs, device=device)
    obs_dim = env.obs_dim + max_inflight
    model = ActorCritic(obs_dim=obs_dim, hidden_dim=128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    best_ret = -1e9
    best_state = None
    t0 = time.time()

    for update in range(1, num_updates + 1):
        # Linear LR annealing
        frac = 1.0 - (update - 1) / num_updates
        for pg in optimizer.param_groups:
            pg["lr"] = lr * max(0.15, frac)

        obs_buf = torch.zeros(rollout_len, num_envs, obs_dim, device=device)
        act_buf = torch.zeros(rollout_len, num_envs, device=device)
        logp_buf = torch.zeros(rollout_len, num_envs, device=device)
        rew_buf = torch.zeros(rollout_len, num_envs, device=device)
        done_buf = torch.zeros(rollout_len, num_envs, device=device)
        val_buf = torch.zeros(rollout_len, num_envs, device=device)

        with torch.no_grad():
            for t in range(rollout_len):
                obs = build_policy_obs(env, delay_steps, max_inflight=max_inflight)
                mean, std, val = model(obs)
                dist = Normal(mean, std)
                act = dist.sample()
                logp = dist.log_prob(act)

                rew, done, _ = env.step(act, auto_reset=True)

                obs_buf[t] = obs
                act_buf[t] = act
                logp_buf[t] = logp
                rew_buf[t] = rew
                done_buf[t] = done.float()
                val_buf[t] = val

            next_obs = build_policy_obs(env, delay_steps, max_inflight=max_inflight)
            _, _, next_val = model(next_obs)

            adv_buf = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(num_envs, device=device)
            for t in reversed(range(rollout_len)):
                next_non_terminal = 1.0 - done_buf[t]
                next_v = next_val if t == rollout_len - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * next_v * next_non_terminal - val_buf[t]
                last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + val_buf

        b_obs = obs_buf.reshape(-1, obs_dim)
        b_act = act_buf.reshape(-1)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv_buf.reshape(-1)
        b_ret = ret_buf.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        batch_size = b_obs.shape[0]
        mb_size = 8192
        for _ in range(4):
            perm = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, mb_size):
                idx = perm[start : start + mb_size]
                mean, std, val = model(b_obs[idx])
                dist = Normal(mean, std)
                new_logp = dist.log_prob(b_act[idx])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logp - b_logp[idx])
                surr1 = ratio * b_adv[idx]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv[idx]
                pi_loss = -torch.min(surr1, surr2).mean()
                v_loss = 0.5 * F.mse_loss(val, b_ret[idx])
                loss = pi_loss + 0.5 * v_loss - 0.002 * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        if update % 60 == 0 or update == num_updates:
            metrics = evaluate_policy(model, delay_steps=delay_steps, num_envs=256, eval_steps=2000, max_inflight=max_inflight, device=device)
            if metrics["mean_return"] > best_ret:
                best_ret = metrics["mean_return"]
                best_state = copy.deepcopy(model.state_dict())
            print(
                f"[tau={delay_steps*5:3d}ms] upd={update:3d}/{num_updates} | "
                f"ret={metrics['mean_return']:7.1f} | surv={metrics['survival_rate']*100:5.1f}% ({metrics['mean_survival_s']:4.1f}s) | "
                f"theta={metrics['mean_theta_deg']:5.2f} deg | margin={metrics['mean_margin_deg']:5.2f} deg | "
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def collect_trajectories(
    model: ActorCritic,
    delay_steps: int,
    num_episodes: int = 128,
    ep_len: int = 1000,
    max_inflight: int = 20,
    device: str = "cuda",
):
    """
    Collect raw state-action trajectories from `model` operating at `delay_steps`.
    Returns:
      raw_obs: (num_episodes, ep_len, 5) float32
      actions: (num_episodes, ep_len) float32
      delay_ms: int
    """
    env = WindPendulumEnv(num_envs=num_episodes, device=device, max_steps=ep_len + 10)
    env.reset()

    raw_obs_seq = torch.zeros(num_episodes, ep_len, env.obs_dim, device=device)
    act_seq = torch.zeros(num_episodes, ep_len, device=device)

    for t in range(ep_len):
        raw_obs_seq[:, t, :] = env._raw_obs()
        obs = build_policy_obs(env, delay_steps, max_inflight=max_inflight)
        mean, _, _ = model(obs)
        act_seq[:, t] = mean
        env.step(mean, auto_reset=True)

    return raw_obs_seq.cpu().numpy(), act_seq.cpu().numpy()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = r"E:\BeFriendsWithLatency\WindPendulum_Stage2"
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    data_dir = os.path.join(out_dir, "data")
    res_dir = os.path.join(out_dir, "results")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    # Dense latency grid: 0ms to 80ms in 10ms steps
    delay_steps_list = [0, 2, 4, 6, 8, 10, 12, 14, 16]
    models = {}
    native_results = []

    all_raw_obs = []
    all_actions = []
    all_delays = []

    print("=== Phase 1: Training Dense Native Delayed Experts (0ms ~ 80ms, step 10ms) ===", flush=True)
    for d in delay_steps_list:
        model = train_native_expert(delay_steps=d, device=device)
        torch.save(model.state_dict(), os.path.join(ckpt_dir, f"expert_tau{d*5}ms.pt"))
        models[d] = model

        ev = evaluate_policy(model, delay_steps=d, num_envs=512, eval_steps=4000, device=device)
        native_results.append(ev)
        print(
            f"--> FINAL [tau={d*5:2d}ms] ret={ev['mean_return']:7.1f} | "
            f"surv={ev['survival_rate']*100:5.1f}% ({ev['mean_survival_s']:4.1f}s) | "
            f"theta={ev['mean_theta_deg']:5.2f} deg | margin={ev['mean_margin_deg']:5.2f} deg",
            flush=True,
        )

        # Collect 96 episodes x 1000 steps = 96,000 frames per latency level
        raw_obs_np, act_np = collect_trajectories(model, delay_steps=d, num_episodes=96, ep_len=1000, device=device)
        all_raw_obs.append(raw_obs_np)
        all_actions.append(act_np)
        all_delays.append(np.full((raw_obs_np.shape[0],), d, dtype=np.int32))

    # Save native multi-latency dataset
    np.savez_compressed(
        os.path.join(data_dir, "native_experts_dataset.npz"),
        raw_obs=np.concatenate(all_raw_obs, axis=0),
        actions=np.concatenate(all_actions, axis=0),
        delay_steps=np.concatenate(all_delays, axis=0),
    )
    # Also save dedicated 0ms expert dataset (large) for Model-A (0ms relabeled)
    raw0, act0 = collect_trajectories(models[0], delay_steps=0, num_episodes=512, ep_len=1000, device=device)
    np.savez_compressed(
        os.path.join(data_dir, "zero_expert_dataset.npz"),
        raw_obs=raw0,
        actions=act0,
    )

    with open(os.path.join(res_dir, "native_experts_dense.json"), "w", encoding="utf-8") as f:
        json.dump({"native_experts": native_results}, f, indent=2)
    print("\nSaved dense native experts & datasets successfully!", flush=True)


if __name__ == "__main__":
    main()
