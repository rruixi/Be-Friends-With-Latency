"""
200Hz Vectorized Perturbed Risk-Reward Inverted Pendulum Environment
("Wind Pendulum") for Be Friends With Latency - Stage 2.

Physics:
  - Cart-pole on an infinite frictionless track (only cart velocity v_x matters).
  - Tilting forward (theta > 0) yields superlinear sprint reward: (max(0, theta)/theta_max)^2.
  - Exceeding |theta| >= theta_max terminates the episode with a fall penalty.
  - Unpredictable Poisson impulse wind gusts apply sudden angular acceleration without warning.
  - Delay channel delays observations/actions by `delay_steps` (dt = 5ms, 200Hz).
"""

import math
import torch


class WindPendulumEnv:
    def __init__(
        self,
        num_envs: int = 2048,
        device: str = "cuda",
        dt: float = 0.005,
        theta_max: float = 0.45,        # ~25.8 deg critical fall angle
        g: float = 9.81,
        length: float = 0.40,           # shorter pole -> faster instability (omega_0 ~ 5 rad/s)
        max_accel: float = 22.0,        # max horizontal cart acceleration (m/s^2)
        wind_rate: float = 1.5,         # Poisson gusts per second
        wind_duration_s: float = 0.050, # 50ms impulse gust
        wind_strength: float = 15.0,    # strong angular accel impulse (rad/s^2)
        max_steps: int = 4000,          # 20 seconds at 200Hz
        max_delay_steps: int = 40,      # up to 200ms
        action_penalty: float = 0.008,
        vel_penalty: float = 0.002,
        fall_penalty: float = 35.0,
        alive_bonus: float = 0.02,
        sprint_scale: float = 1.0,
    ):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.dt = dt
        self.theta_max = theta_max
        self.g = g
        self.length = length
        self.max_accel = max_accel
        self.wind_rate = wind_rate
        self.wind_duration_steps = max(1, int(round(wind_duration_s / dt)))
        self.wind_strength = wind_strength
        self.max_steps = max_steps
        self.max_delay_steps = max_delay_steps

        self.action_penalty = action_penalty
        self.vel_penalty = vel_penalty
        self.fall_penalty = fall_penalty
        self.alive_bonus = alive_bonus
        self.sprint_scale = sprint_scale

        self.obs_dim = 5  # [theta / theta_max, theta_dot / 5.0, vx / 5.0, last_action, wind_obs / wind_strength]
        self.reset()

    def reset(self, env_ids: torch.Tensor | None = None):
        if env_ids is None:
            self.theta = torch.empty(self.num_envs, device=self.device).uniform_(-0.05, 0.05)
            self.theta_dot = torch.empty(self.num_envs, device=self.device).uniform_(-0.1, 0.1)
            self.vx = torch.zeros(self.num_envs, device=self.device)
            self.last_action = torch.zeros(self.num_envs, device=self.device)
            self.wind_timer = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self.wind_val = torch.zeros(self.num_envs, device=self.device)
            self.step_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

            # History ring buffer for lossless observation delay & in-flight action history
            buf_len = self.max_delay_steps + 2
            self.obs_buf = torch.zeros(self.num_envs, buf_len, self.obs_dim, device=self.device)
            self.act_buf = torch.zeros(self.num_envs, buf_len, device=self.device)
            self.buf_ptr = 0

            cur_obs = self._raw_obs()
            self.obs_buf[:] = cur_obs.unsqueeze(1)
            self.act_buf.zero_()
        else:
            n = env_ids.numel()
            if n == 0:
                return
            self.theta[env_ids] = torch.empty(n, device=self.device).uniform_(-0.05, 0.05)
            self.theta_dot[env_ids] = torch.empty(n, device=self.device).uniform_(-0.1, 0.1)
            self.vx[env_ids] = 0.0
            self.last_action[env_ids] = 0.0
            self.wind_timer[env_ids] = 0
            self.wind_val[env_ids] = 0.0
            self.step_count[env_ids] = 0

            cur_obs = self._raw_obs()[env_ids]
            self.obs_buf[env_ids] = cur_obs.unsqueeze(1)
            self.act_buf[env_ids] = 0.0

    def _raw_obs(self) -> torch.Tensor:
        return torch.stack(
            [
                self.theta / self.theta_max,
                self.theta_dot / 5.0,
                self.vx / 5.0,
                self.last_action,
                self.wind_val / max(self.wind_strength, 1e-6),
            ],
            dim=-1,
        )

    def get_delayed_obs(self, delay_steps: int | torch.Tensor) -> torch.Tensor:
        """
        Return delayed observation from `delay_steps` ago.
        Also supports per-env integer delay tensor for jitter evaluation.
        """
        buf_len = self.obs_buf.shape[1]
        if isinstance(delay_steps, int):
            idx = (self.buf_ptr - delay_steps) % buf_len
            return self.obs_buf[:, idx, :]
        else:
            idx = (self.buf_ptr - delay_steps) % buf_len
            batch_idx = torch.arange(self.num_envs, device=self.device)
            return self.obs_buf[batch_idx, idx, :]

    def get_inflight_actions(self, num_actions: int) -> torch.Tensor:
        """
        Return the most recent `num_actions` actions [a_{t-1}, a_{t-2}, ..., a_{t-K}]
        so a delayed policy can account for actions already sent.
        """
        if num_actions <= 0:
            return torch.empty(self.num_envs, 0, device=self.device)
        buf_len = self.act_buf.shape[1]
        indices = [(self.buf_ptr - k) % buf_len for k in range(num_actions)]
        return self.act_buf[:, indices]

    def step(self, action: torch.Tensor, auto_reset: bool = True):
        """
        Advance physics by dt = 5ms using semi-implicit Euler (2 substeps for accuracy).
        `action`: tensor of shape (num_envs,) in [-1, 1].
        """
        a = torch.clamp(action, -1.0, 1.0)
        cart_acc = a * self.max_accel

        # Sample unpredictable Poisson wind impulses
        if self.wind_rate > 0.0 and self.wind_strength > 0.0:
            active = self.wind_timer > 0
            # Trigger new gust only when not currently in a gust
            p_trigger = self.wind_rate * self.dt
            trigger = (~active) & (torch.rand(self.num_envs, device=self.device) < p_trigger)
            if trigger.any():
                # Random direction (+1 forward gust or -1 backward gust) and magnitude in [0.7, 1.3]
                signs = torch.where(
                    torch.rand(self.num_envs, device=self.device) < 0.5,
                    torch.ones(self.num_envs, device=self.device),
                    -torch.ones(self.num_envs, device=self.device),
                )
                mag = torch.empty(self.num_envs, device=self.device).uniform_(0.7, 1.3) * self.wind_strength
                self.wind_val = torch.where(trigger, signs * mag, self.wind_val)
                self.wind_timer = torch.where(
                    trigger,
                    torch.full_like(self.wind_timer, self.wind_duration_steps),
                    self.wind_timer,
                )
            # Decrement timer
            self.wind_timer = torch.clamp(self.wind_timer - 1, min=0)
            self.wind_val = torch.where(self.wind_timer > 0, self.wind_val, torch.zeros_like(self.wind_val))

        # 2-substep integration for clean 200Hz dynamics
        sub_dt = self.dt * 0.5
        for _ in range(2):
            sin_t = torch.sin(self.theta)
            cos_t = torch.cos(self.theta)
            # Inverted pendulum angular acceleration:
            # theta_ddot = (g * sin(theta) - cart_acc * cos(theta)) / L + wind_val - damping * theta_dot
            theta_ddot = (self.g * sin_t - cart_acc * cos_t) / self.length + self.wind_val - 0.15 * self.theta_dot
            self.theta_dot = self.theta_dot + theta_ddot * sub_dt
            self.theta = self.theta + self.theta_dot * sub_dt
            self.vx = (self.vx + cart_acc * sub_dt) * (1.0 - 0.5 * sub_dt)  # gentle drag to keep vx bounded

        self.last_action = a
        self.step_count += 1

        # Compute Risk-Reward
        fallen = torch.abs(self.theta) >= self.theta_max
        timeout = self.step_count >= self.max_steps
        done = fallen | timeout

        forward_ratio = torch.clamp(self.theta / self.theta_max, min=0.0, max=1.0)
        sprint_reward = self.sprint_scale * (forward_ratio ** 2)
        reward = (
            self.alive_bonus
            + sprint_reward
            - self.action_penalty * (a ** 2)
            - self.vel_penalty * (self.vx ** 2)
            - torch.where(fallen, torch.full_like(self.theta, self.fall_penalty), torch.zeros_like(self.theta))
        )

        # Record metrics before auto-reset
        info = {
            "theta": self.theta.clone(),
            "fallen": fallen.clone(),
            "timeout": timeout.clone(),
            "sprint_reward": sprint_reward.clone(),
            "safety_margin": (self.theta_max - torch.abs(self.theta)).clamp(min=0.0),
        }

        # Advance ring buffer
        buf_len = self.obs_buf.shape[1]
        self.buf_ptr = (self.buf_ptr + 1) % buf_len
        self.obs_buf[:, self.buf_ptr, :] = self._raw_obs()
        self.act_buf[:, self.buf_ptr] = a

        if auto_reset and done.any():
            reset_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            self.reset(reset_ids)

        return reward, done, info
