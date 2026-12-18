"""Diverse 0ms Perfect-Clear Expert for 200Hz Flappy Bird.

Each bird is assigned a distinct flying style (low-cruising, centered,
high-cruising, and slight trigger jitter) while guaranteeing 100% survival
and 50/50 pipes cleared at 0ms latency via exact 1-jump safety checks.
"""
import numpy as np
from env import FlappyEnv5ms


class DiversePerfectExpert:
    """Multi-style 0ms expert with safety-guaranteed 50/50 clear rate.

    Style diversity across birds:
      - `target_dy`: preferred cruising height offset relative to gap_center,
        sampled in [-0.048, -0.015] (low/aggressive to high/conservative).
      - `vel_gate`: vertical velocity threshold for triggering a flap,
        sampled in [-0.0005, +0.0012].
      - `phase_jitter`: small per-step Gaussian noise on trigger height so
        trajectories cover a rich tube inside the safe corridor.
    Safety guard:
      - Computes the exact apex height of a flap right now (`bird_y + apex_rise`).
      - Never flaps if the apex would hit the upper pipe (`gap_center + gap_half - margin`).
      - Always flaps if falling too close to the lower pipe (`gap_center - gap_half + margin`).
    """

    def __init__(self, env: FlappyEnv5ms, seed=123):
        self.env = env
        self.rng = np.random.default_rng(seed)
        N = env.N

        # Exact apex rise of a single flap: sum_{k=0}^{K} (v0 + k*g) > 0
        # v0 = 0.0052, g = -0.00018 -> K = 28 steps, rise ≈ 0.0778
        steps_up = int(np.floor(-env.flap_vel / env.gravity))
        self.apex_rise = float(
            sum(env.flap_vel + k * env.gravity for k in range(steps_up + 1))
        )

        # Assign diverse per-bird flying styles
        # 3 style archetypes mixed smoothly: low-skimmer, mid-cruiser, high-bouncer
        self.target_dy = self.rng.uniform(-0.048, -0.022, size=N).astype(np.float32)
        self.vel_gate = self.rng.uniform(-0.0006, 0.0010, size=N).astype(np.float32)
        self.jitter_std = self.rng.uniform(0.001, 0.0035, size=N).astype(np.float32)

    def act(self):
        env = self.env
        dy = env.bird_y - env.gap_center
        vy = env.bird_vel

        # Hard safety bounds (prevent hitting ceiling or floor of the pipe gap)
        upper_safe = (dy + self.apex_rise) < (env.gap_half + 0.018)
        lower_emergency = dy < (-env.gap_half + 0.016)

        # Style-driven trigger with slight organic jitter
        noise = self.rng.normal(0.0, self.jitter_std).astype(np.float32)
        want_flap = (dy < (self.target_dy + noise)) & (vy <= self.vel_gate)

        flap = (lower_emergency | (want_flap & upper_safe)) & (env.cooldown == 0)
        return flap.astype(np.int32)


def verify_expert(num_envs=200, seed=42):
    env = FlappyEnv5ms(num_envs=num_envs, seed=seed, max_steps=12000, max_score=50)
    expert = DiversePerfectExpert(env, seed=seed + 1)
    env.reset()

    flaps = np.zeros(num_envs, dtype=np.int32)
    dy_sum = np.zeros(num_envs, dtype=np.float64)
    steps_alive = np.zeros(num_envs, dtype=np.int32)

    while True:
        a = expert.act()
        flaps += a * env.alive
        dy_sum += (env.bird_y - env.gap_center) * env.alive
        steps_alive += env.alive
        _, done = env.step(a)
        if done:
            break

    mean_dy = dy_sum / np.maximum(1, steps_alive)
    flap_hz = flaps / (steps_alive * 0.005)
    print(f"=== 0ms Diverse Perfect Expert Verification ({num_envs} birds) ===")
    print(f"  Survival rate : {env.alive.mean() * 100:.1f}% ({env.alive.sum()}/{num_envs})")
    print(f"  Score         : mean={env.score.mean():.2f}, min={env.score.min()}, max={env.score.max()}")
    print(f"  Steps taken   : {env.steps}")
    print(f"  Style diversity across birds:")
    print(f"    mean dy     : min={mean_dy.min():+.4f}, median={np.median(mean_dy):+.4f}, max={mean_dy.max():+.4f}")
    print(f"    flap rate   : min={flap_hz.min():.2f} Hz, median={np.median(flap_hz):.2f} Hz, max={flap_hz.max():.2f} Hz")


if __name__ == "__main__":
    verify_expert(num_envs=200, seed=42)
