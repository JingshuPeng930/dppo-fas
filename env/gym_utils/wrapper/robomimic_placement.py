"""
Training-condition wrapper for robomimic / robosuite manipulation tasks (FAS and uniform DR).

Plays the role of `mujoco_disturbance` for robomimic: each condition bin is a window of the
object's initial position, applied through robosuite's placement_initializer before reset.
Place it after `robomimic_lowdim` (make_async always applies `multi_step` last).

At every reset one condition bin c is chosen, in priority order:
  1. options["fas_condition"] passed to reset()
  2. the next entry of a per-env schedule (set_condition_schedule), used for evaluation
  3. a sample from the probability vector set by set_condition_probs (FAS / uniform)

Supported condition parameters:
  object_dx, object_dy -- centre [m] of the object's initial x / y window, relative to the
                          sampler's reference position (the table centre for Lift). The window is
                          centre +- half_width. Missing parameters default to 0.
Rotation (yaw) is left as robosuite samples it.

Reward is passed through unchanged (sparse when reward_shaping is false), except that with reward_shaping on,
shaping_scale < 1 scales the non-success (reach / grasp) part of robosuite's staged reward. Success steps keep
reward 1, so holding a grasp can never out-earn lifting (avoids the reward hacking seen with the raw staged reward). Episode outcome is
reported in the same info keys as mujoco_disturbance, so the FAS agent and evaluation agent work
unchanged:
  per step:      fas_cond
  episode end:   fas_ep_cond, fas_ep_return, fas_ep_len, fas_ep_terminated (always False: robomimic
                 episodes only end at the time limit), fas_ep_success (task success at any step)
"""

import gym
import numpy as np

from util.fas import ConditionSpace

SUPPORTED_PARAMS = ("object_dx", "object_dy")


def _find_robosuite_env(env):
    """Walk the `.env` chain down to the robosuite env (has `placement_initializer`)."""
    e = env
    for _ in range(20):
        if hasattr(e, "placement_initializer"):
            return e
        if not hasattr(e, "env"):
            break
        e = e.env
    raise RuntimeError("Could not find a robosuite env with `placement_initializer` in the wrapper stack")


class RobomimicPlacementWrapper(gym.Wrapper):
    def __init__(
        self,
        env,
        condition_space,
        half_width=0.025,
        max_episode_steps=None,
        shaping_scale=1.0,
        potential_coef=0.0,
        potential_gamma=0.999,
        **kwargs,
    ):
        super().__init__(env)
        self.space = ConditionSpace(dict(condition_space))
        unknown = set(self.space.names) - set(SUPPORTED_PARAMS)
        if unknown:
            raise ValueError(f"Unsupported condition parameters {unknown}; use {SUPPORTED_PARAMS}")
        self.n_conditions = len(self.space)
        self.half_width = float(half_width)
        self.max_episode_steps = max_episode_steps
        self.shaping_scale = float(shaping_scale)
        # potential-based shaping (Ng et al. 1999): r += coef * (gamma * Phi(s') - Phi(s)); leaves the optimal policy
        # unchanged, so it cannot be "hacked" by holding a grasp. Phi = reach + 0.5 * grasp + lift progress (Lift only).
        self.potential_coef = float(potential_coef)
        self.potential_gamma = float(potential_gamma)
        self._phi = 0.0

        self.rs_env = _find_robosuite_env(env)
        sampler = self.rs_env.placement_initializer
        self.nominal_x_range = tuple(sampler.x_range)
        self.nominal_y_range = tuple(sampler.y_range)

        self.rng = np.random.default_rng()
        self.probs = np.full(self.n_conditions, 1.0 / self.n_conditions)
        self.schedule = []
        self.condition = 0
        self._reset_episode_stats()

    # ----------------------------------------------------- control from agent
    def set_condition_probs(self, probs):
        probs = np.asarray(probs, dtype=float)
        assert probs.shape == (self.n_conditions,), f"{probs.shape} vs {self.n_conditions}"
        self.probs = probs / probs.sum()

    def set_condition_schedule(self, schedule):
        self.schedule = [int(c) for c in schedule]

    def get_num_conditions(self):
        return self.n_conditions

    def seed(self, seed=None):
        self.rng = np.random.default_rng(None if seed is None else seed + 100003)
        return self.env.seed(seed)

    # ----------------------------------------------------------- gym api
    def reset(self, **kwargs):
        options = kwargs.get("options") or {}
        if "fas_condition" in options:
            cond = int(options["fas_condition"])
        elif len(self.schedule) > 0:
            cond = self.schedule.pop(0)
        else:
            cond = int(self.rng.choice(self.n_conditions, p=self.probs))
        self._apply_condition(cond)
        self._reset_episode_stats()
        obs = self.env.reset(**kwargs)
        self._phi = None  # set on the first step: the cube is still dropping onto the table right after reset
        return obs

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        success_now = self._check_success()
        if self.shaping_scale != 1.0 and not success_now:
            reward = reward * self.shaping_scale
        if self.potential_coef > 0:
            phi = self._potential()
            if self._phi is not None:
                reward = reward + self.potential_coef * (self.potential_gamma * phi - self._phi)
            self._phi = phi
        self.ep_return += reward
        self.ep_len += 1
        if success_now:
            self.ep_success = True
        info["fas_cond"] = self.condition

        hit_limit = self.max_episode_steps is not None and self.ep_len >= self.max_episode_steps
        if (done or hit_limit) and not self.ep_reported:
            info["fas_ep_cond"] = self.condition
            info["fas_ep_return"] = self.ep_return
            info["fas_ep_len"] = self.ep_len
            info["fas_ep_terminated"] = False
            info["fas_ep_success"] = self.ep_success
            self.ep_reported = True
        return obs, reward, done, info

    # ----------------------------------------------------------- internals
    def _check_success(self):
        try:
            return bool(self.rs_env._check_success())
        except Exception:
            return False

    def _potential(self):
        """Lift progress potential in [0, 2.5]: 1 - tanh(10 * gripper-cube distance) + 0.5 * grasp + lift height
        progress (0 at rest, 1 at robosuite's success height of table + 4 cm)."""
        e = self.rs_env
        cube = e.sim.data.body_xpos[e.cube_body_id]
        grip = e.sim.data.site_xpos[e.robots[0].eef_site_id]
        reach = 1.0 - np.tanh(10.0 * np.linalg.norm(grip - cube))
        grasp = float(e._check_grasp(gripper=e.robots[0].gripper, object_geoms=e.cube))
        table_z = e.model.mujoco_arena.table_offset[2]
        rest_z = table_z + 0.022  # cube centre at rest (robosuite Lift cube half-size is 2.0-2.2 cm)
        lift = np.clip((cube[2] - rest_z) / (table_z + 0.04 - rest_z), 0.0, 1.0)
        return reach + 0.5 * grasp + float(lift)

    def _reset_episode_stats(self):
        self.ep_return = 0.0
        self.ep_len = 0
        self.ep_success = False
        self.ep_reported = False

    def _apply_condition(self, cond):
        self.condition = int(cond)
        p = self.space.params(self.condition)
        dx, dy, h = p.get("object_dx", 0.0), p.get("object_dy", 0.0), self.half_width
        sampler = self.rs_env.placement_initializer
        sampler.x_range = [dx - h, dx + h]
        sampler.y_range = [dy - h, dy + h]
