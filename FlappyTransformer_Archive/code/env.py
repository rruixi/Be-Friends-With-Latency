"""Clean 200Hz (dt=5ms) Vectorized Flappy Bird environment + Lossless Latency Channel.

Fixes the packet-overwrite bug from v2: when delay shrinks between steps,
in-flight flap=1 actions are NEVER overwritten by a later act=0 (logical OR /
timestamped delivery queue).
"""
import numpy as np


class FlappyEnv5ms:
    """200Hz vectorized Flappy Bird (dt = 5ms per step)."""

    def __init__(self, num_envs=80, seed=42, max_steps=12000, max_score=50):
        self.N = num_envs
        self.max_steps = int(max_steps)
        self.max_score = int(max_score)
        self.rng = np.random.default_rng(seed)

        # Physics constants at 5ms step
        self.gravity = -0.00018
        self.flap_vel = 0.0052
        self.pipe_speed = 0.0040
        self.gap_half = 0.068
        self.cooldown_steps = 15  # 75ms physical flap cooldown
        self.reset()

    def reset(self):
        self.gap_center = np.full(self.N, 0.50, dtype=np.float32)
        self.bird_y = np.full(self.N, 0.50, dtype=np.float32)
        self.bird_vel = np.zeros(self.N, dtype=np.float32)
        self.pipe_x = np.full(self.N, 0.75, dtype=np.float32)
        self.cooldown = np.zeros(self.N, dtype=np.int32)
        self.score = np.zeros(self.N, dtype=np.int32)
        self.alive = np.ones(self.N, dtype=bool)
        self.steps = 0
        return self.get_obs()

    def get_obs(self):
        """Normalized 4D observation: [dy*10, vy*180, pipe_x, cooldown_norm]."""
        dy = (self.bird_y - self.gap_center) * 10.0
        vy = self.bird_vel * 180.0
        px = self.pipe_x.copy()
        cd = self.cooldown.astype(np.float32) / self.cooldown_steps
        return np.stack([dy, vy, px, cd], axis=1)

    def step(self, exec_actions):
        """Apply executed actions (after latency channel) to the environment."""
        self.steps += 1
        # Enforce physical cooldown inside the environment itself
        can_flap = (self.cooldown == 0) & self.alive
        actual_flap = (exec_actions == 1) & can_flap
        self.cooldown = np.where(
            actual_flap, self.cooldown_steps, np.maximum(0, self.cooldown - 1)
        )

        fall_mask = (~actual_flap) & self.alive
        self.bird_vel[actual_flap] = self.flap_vel
        self.bird_vel[fall_mask] += self.gravity
        self.bird_y[self.alive] += self.bird_vel[self.alive]
        self.pipe_x[self.alive] -= self.pipe_speed

        # Collision detection (pipe occupies x in [0.0, 0.42])
        in_pipe = (self.pipe_x >= 0.0) & (self.pipe_x <= 0.42) & self.alive
        hit_upper = in_pipe & (self.bird_y > (self.gap_center + self.gap_half))
        hit_lower = in_pipe & (self.bird_y < (self.gap_center - self.gap_half))
        out_bounds = self.alive & ((self.bird_y > 0.95) | (self.bird_y < 0.05))
        self.alive[hit_upper | hit_lower | out_bounds] = False

        # Score update
        passed = (self.pipe_x < 0.0) & self.alive
        if np.any(passed):
            self.score[passed] += 1
            self.pipe_x[passed] = 0.75
            shift = self.rng.uniform(-0.055, 0.055, size=int(np.sum(passed))).astype(np.float32)
            self.gap_center[passed] = np.clip(self.gap_center[passed] + shift, 0.35, 0.65)

        self.score = np.minimum(self.score, self.max_score)
        done_all = (
            (not np.any(self.alive))
            or (self.steps >= self.max_steps)
            or np.all(self.score >= self.max_score)
        )
        return self.get_obs(), done_all


class LosslessDelayChannel:
    """Timestamped action delivery channel: in-flight flap=1 is never overwritten by 0."""

    def __init__(self, num_envs, max_delay_frames=14):
        self.N = num_envs
        self.maxd = int(max_delay_frames)
        self.ar = np.arange(num_envs)
        self.reset()

    def reset(self):
        self.pending = np.zeros((self.maxd + 1, self.N), dtype=np.int32)

    def push_and_pop(self, act, delay_frames):
        """Schedule `act` to arrive in `delay_frames` steps, return action arriving now."""
        d = np.clip(delay_frames, 0, self.maxd)
        # Logical OR into the scheduled slot so a later 0 never erases an earlier 1
        flat_idx = d * self.N + self.ar
        np.maximum.at(self.pending.ravel(), flat_idx, act)
        exec_act = self.pending[0].copy()
        self.pending[:-1] = self.pending[1:]
        self.pending[-1] = 0
        return exec_act
