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
  object_dx, object_dy -- offset [m] of the object's initial x / y window from the nominal window centre of the
                          samplers in `samplers` (Lift: the cube; Can: the can's bin; Square: the square nut;
                          Transport: the start bin, which carries the lid and payload). The window is centre +- half_width.
  target_dx, target_dy -- same for the samplers in `target_samplers` (Transport: the target bin, which carries the
                          trash), window centre +- target_half_width.
  object_friction      -- multiplier on the sliding friction of the `friction_object`'s geoms. Default 1. (MuJoCo
                          uses the max of the two geoms' friction, so lowering only the object's has little effect.)
  object_mass          -- multiplier on the mass of the `friction_object`'s body (Can: heavier cans slip out of
                          the grasp more often). Default 1.
  init_noise           -- std [rad] of the Gaussian noise on the robot's initial joint positions (robosuite
                          initialization_noise; robomimic default 0.02). Missing = keep the env's setting.
Missing parameters default to 0 (friction: 1). Rotation (yaw) is left as robosuite samples it.
`samplers` / `target_samplers` name sub-samplers of a SequentialCompositeSampler; None = the top-level sampler (Lift).

Potential-based shaping (potential_coef > 0) uses a task progress potential Phi (see _potential): reach + grasp +
lift for Lift; reach + grasp + lift + carry-to-target for Can / Square; payload / trash delivery progress for Transport.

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

SUPPORTED_PARAMS = ("object_dx", "object_dy", "target_dx", "target_dy", "object_friction", "object_mass", "init_noise")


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
        samplers=None,
        target_samplers=None,
        target_half_width=0.005,
        teleport_object=None,
        friction_object=None,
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
        self.task = type(self.rs_env).__name__
        self.target_half_width = float(target_half_width)

        def resolve(names):
            pi = self.rs_env.placement_initializer
            if names is None:
                return [pi]
            return [pi.samplers[n] for n in names]

        # (sampler, nominal window centre) per group; offsets are applied around the nominal centre
        self.obj_samplers = [(sm, (np.mean(sm.x_range), np.mean(sm.y_range))) for sm in resolve(samplers)]
        self.tgt_samplers = [(sm, (np.mean(sm.x_range), np.mean(sm.y_range))) for sm in resolve(target_samplers)] \
            if target_samplers else []
        self._d0 = {}
        # Can: the bin sampler also places the (later removed) distractor objects, so a small window makes placement
        # fail. With teleport_object set, the env places objects as usual and the named object is then moved to a
        # uniform position inside the condition's window (same z and orientation).
        self.teleport_object = teleport_object
        self._teleport_window = None
        self.friction_geom_ids = []
        if friction_object is not None:
            e = self.rs_env
            obj = [o for o in e.objects if o.name == friction_object][0]
            self.friction_geom_ids = [e.sim.model.geom_name2id(g) for g in obj.contact_geoms]
            self.nominal_friction = np.array(e.sim.model.geom_friction[self.friction_geom_ids, 0], copy=True)
            self.mass_body_id = e.sim.model.body_name2id(obj.root_body)
            self.nominal_mass = float(e.sim.model.body_mass[self.mass_body_id])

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
        if self.teleport_object is not None:
            obs = self._teleport()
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
    def _teleport(self):
        e = self.rs_env
        obj = [o for o in e.objects if o.name == self.teleport_object][0]
        x0, x1, y0, y1 = self._teleport_window
        qpos = np.array(e.sim.data.get_joint_qpos(obj.joints[0]), copy=True)
        qpos[0], qpos[1] = self.rng.uniform(x0, x1), self.rng.uniform(y0, y1)
        e.sim.data.set_joint_qpos(obj.joints[0], qpos)
        e.sim.forward()
        # rebuild the observation from the moved state (robomimic env -> lowdim wrapper)
        inner = self.env  # RobomimicLowdimWrapper
        return inner.get_observation(inner.env.get_observation())

    def _check_success(self):
        try:
            return bool(self.rs_env._check_success())
        except Exception:
            return False

    def _potential(self):
        """Task progress potential (roughly in [0, 2.5]); shaping uses coef * (gamma * Phi(s') - Phi(s))."""
        return {"Lift": self._phi_lift, "PickPlaceCan": self._phi_can, "NutAssemblySquare": self._phi_square,
                "TwoArmTransport": self._phi_transport}[self.task]()

    def _grip(self, robot=0):
        e = self.rs_env
        return e.sim.data.site_xpos[e.robots[robot].eef_site_id]

    def _progress(self, key, d):
        """1 - d / d0, with d0 the distance at the first step of the episode (clipped to [0, 1])."""
        if key not in self._d0:
            self._d0[key] = max(float(d), 1e-3)
        return float(np.clip(1.0 - d / self._d0[key], 0.0, 1.0))

    def _phi_lift(self):
        """reach + 0.5 * grasp + lift progress (0 at rest, 1 at robosuite's success height of table + 4 cm)."""
        e = self.rs_env
        cube = e.sim.data.body_xpos[e.cube_body_id]
        reach = 1.0 - np.tanh(10.0 * np.linalg.norm(self._grip() - cube))
        grasp = float(e._check_grasp(gripper=e.robots[0].gripper, object_geoms=e.cube))
        table_z = e.model.mujoco_arena.table_offset[2]
        rest_z = table_z + 0.022  # cube centre at rest (robosuite Lift cube half-size is 2.0-2.2 cm)
        lift = np.clip((cube[2] - rest_z) / (table_z + 0.04 - rest_z), 0.0, 1.0)
        return reach + 0.5 * grasp + float(lift)

    def _phi_can(self):
        """reach can + 0.5 * grasp + 0.5 * lift (up to 10 cm) + carry progress of the can towards its target slot."""
        e = self.rs_env
        obj = e.objects[e.object_id]
        pos = e.sim.data.body_xpos[e.obj_body_id[obj.name]]
        reach = 1.0 - np.tanh(10.0 * np.linalg.norm(self._grip() - pos))
        grasp = float(e._check_grasp(gripper=e.robots[0].gripper, object_geoms=obj.contact_geoms))
        if "can_z0" not in self._d0:
            self._d0["can_z0"] = float(pos[2])
        lift = float(np.clip((pos[2] - self._d0["can_z0"]) / 0.10, 0.0, 1.0))
        target = e.target_bin_placements[e.object_id]
        carry = self._progress("can_xy", np.linalg.norm(pos[:2] - target[:2]))
        return reach + 0.5 * grasp + 0.5 * lift + carry

    def _phi_square(self):
        """reach nut handle + 0.5 * grasp + 0.5 * lift (up to 5 cm) + carry progress of the nut towards the square peg."""
        e = self.rs_env
        nut = [n for n in e.nuts if "Square" in n.name][0]
        pos = e.sim.data.body_xpos[e.obj_body_id[nut.name]]
        handle = e.sim.data.site_xpos[e.sim.model.site_name2id(nut.important_sites["handle"])]
        reach = 1.0 - np.tanh(10.0 * np.linalg.norm(self._grip() - handle))
        grasp = float(e._check_grasp(gripper=e.robots[0].gripper, object_geoms=nut.contact_geoms))
        if "nut_z0" not in self._d0:
            self._d0["nut_z0"] = float(pos[2])
        lift = float(np.clip((pos[2] - self._d0["nut_z0"]) / 0.05, 0.0, 1.0))
        peg = e.sim.data.body_xpos[e.peg1_body_id]
        carry = self._progress("nut_xy", np.linalg.norm(pos[:2] - peg[:2]))
        return reach + 0.5 * grasp + 0.5 * lift + carry

    def _phi_transport(self):
        """1.5 * payload-to-target-bin progress + 1.0 * trash-to-trash-bin progress (3D distances)."""
        e = self.rs_env
        objs = e.transport.objects
        xpos = lambda name: e.sim.data.body_xpos[e.sim.model.body_name2id(objs[name].root_body)]
        payload = self._progress("payload", np.linalg.norm(xpos("payload") - xpos("target_bin")))
        trash = self._progress("trash", np.linalg.norm(xpos("trash") - xpos("trash_bin")))
        return 1.5 * payload + 1.0 * trash

    def _reset_episode_stats(self):
        self._d0 = {}
        self.ep_return = 0.0
        self.ep_len = 0
        self.ep_success = False
        self.ep_reported = False

    def _apply_condition(self, cond):
        self.condition = int(cond)
        p = self.space.params(self.condition)
        if "init_noise" in p:
            for robot in self.rs_env.robots:
                robot.initialization_noise["magnitude"] = float(p["init_noise"])
        if self.friction_geom_ids:
            self.rs_env.sim.model.geom_friction[self.friction_geom_ids, 0] = \
                self.nominal_friction * p.get("object_friction", 1.0)
            self.rs_env.sim.model.body_mass[self.mass_body_id] = self.nominal_mass * p.get("object_mass", 1.0)
        for group, kx, ky, h in ((self.obj_samplers, "object_dx", "object_dy", self.half_width),
                                 (self.tgt_samplers, "target_dx", "target_dy", self.target_half_width)):
            dx, dy = p.get(kx, 0.0), p.get(ky, 0.0)
            for sm, (cx, cy) in group:
                if self.teleport_object is not None and group is self.obj_samplers:
                    ref = np.asarray(sm.reference_pos)
                    self._teleport_window = (ref[0] + cx + dx - h, ref[0] + cx + dx + h,
                                             ref[1] + cy + dy - h, ref[1] + cy + dy + h)
                    continue
                sm.x_range = [cx + dx - h, cx + dx + h]
                sm.y_range = [cy + dy - h, cy + dy + h]
