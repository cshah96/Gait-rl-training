"""Exo-only training env: the trained H2190 walking policy is FROZEN and drives the muscles; the agent
controls only the two exo motors and only sees signals a real hip exo can measure.

    gym.make("sconewalk_h2190_hipexo_frozen-v0")

Action (2)  = exo torque commands, right / left, -1..1 (x 12 N.m, + = hip flexion, 50 ms low-pass)
Obs   (31)  = sensors on the exo:
              exo hip joint encoders: angle r, l [rad], angular velocity r, l [rad/s]          (4)
              3 IMUs (pelvis = exo frame/backpack, right thigh bar, left thigh bar), each in the
              sensor frame: gravity direction (3), gyroscope [rad/s] (3),
              accelerometer = specific force / g (3)                                          (27)
              No cuff/belt force sensors, no muscle or human-joint states.
Muscles     = frozen walking policy (deterministic network mean, as in SCONE Studio playback) on
              the full human observation, exactly as it walked (it never sees the exo commands).
Reward      = same as sconewalk_h2190_hipexo-v0: walking reward + effort + exo smoothness.

The frozen actor is evaluated with numpy (weights loaded once per process from the checkpoint).
"""
import glob
import os
import re

import numpy as np
import torch

from scone_exo.env import ROOT, SconeExoGym, quat_matrix

import gym

IMU_BODIES = ("exo_base", "exo_thigh_r", "exo_thigh_l")
GRAVITY = np.array([0.0, -9.81, 0.0])          # Hyfydy: y up
_POLICY_CACHE = {}


def imu_reading(body):
    """IMU on a body, in its own frame: gravity direction (3), gyroscope [rad/s] (3),
    accelerometer = specific force / g (3)."""
    r = quat_matrix(body.orientation())
    grav_dir = r.T @ np.array([0.0, -1.0, 0.0])
    gyro = r.T @ np.array(body.ang_vel().array())
    accel = r.T @ (np.array(body.com_acc().array()) - GRAVITY) / 9.81
    return np.concatenate([grav_dir, gyro, accel])


def newest_walking_checkpoint():
    ck = glob.glob(os.path.join(ROOT, "results", "deprl", "sconewalk_h2190_v1", "*", "checkpoints", "step_*.pt"))
    if not ck:
        raise FileNotFoundError("no walking policy in results/deprl/sconewalk_h2190_v1 (train it first)")
    return max(ck, key=lambda p: int(re.search(r"step_(\d+)", p).group(1)))


class FrozenActor:
    """Deterministic tonic MPO actor: obs -> MLP(ReLU) -> tanh(loc). In deprl's MPO model the
    observation normaliser feeds only the critic: the actor gets raw observations (checked against
    agent.test_step)."""

    def __init__(self, path):
        sd = torch.load(path, map_location="cpu", weights_only=False)
        g = lambda k: sd[k].detach().numpy().astype(np.float64)  # noqa: E731
        self.layers = [(g("actor.torso.model.0.weight"), g("actor.torso.model.0.bias")),
                       (g("actor.torso.model.2.weight"), g("actor.torso.model.2.bias"))]
        self.loc = (g("actor.head.loc_layer.0.weight"), g("actor.head.loc_layer.0.bias"))
        self.n_obs = self.layers[0][0].shape[1]
        self.path = path

    def __call__(self, obs):
        x = np.asarray(obs, np.float64)
        for w, b in self.layers:
            x = np.maximum(w @ x + b, 0.0)
        return np.tanh(self.loc[0] @ x + self.loc[1])


def frozen_actor(path):
    if path not in _POLICY_CACHE:
        _POLICY_CACHE[path] = FrozenActor(path)
    return _POLICY_CACHE[path]


class SconeExoFrozenGym(SconeExoGym):
    def __init__(self, *args, walking_checkpoint=None, **kwargs):
        self.walking_checkpoint = walking_checkpoint
        self._walker = None
        self._human_obs = None
        self._imu_bodies = None
        super().__init__(*args, **kwargs)
        self.exo_mode = "policy"
        self._imu_bodies = [self.model.find_body(n) for n in IMU_BODIES]
        self._setup_action_observation_spaces()

    # ------------------------------------------------------------------ spaces
    def _setup_action_observation_spaces(self):
        if self._imu_bodies is None:                       # during the parent constructors
            return super()._setup_action_observation_spaces()
        self.action_space = gym.spaces.Box(low=-np.ones(self.n_exo), high=np.ones(self.n_exo), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-10000, high=10000, shape=self._sensor_obs().shape, dtype=np.float32)

    # ------------------------------------------------------------------ frozen walking policy
    @property
    def walker(self):
        # env_args (e.g. walking_checkpoint) are set as attributes after construction -> load lazily
        path = self.walking_checkpoint or newest_walking_checkpoint()
        if self._walker is None or self._walker.path != path:
            self._walker = frozen_actor(path)
            if self._walker.n_obs != self.n_human_obs:
                raise ValueError(f"walking policy expects {self._walker.n_obs} obs, env has {self.n_human_obs}")
        return self._walker

    def _full_action(self, exo_action):
        muscles = self.walker(self._human_obs)
        return np.r_[muscles, np.asarray(exo_action, np.float64).ravel()[:self.n_exo]]

    def step(self, action):
        return super().step(self._full_action(action))

    def deprl_inner_step(self, action):
        return super().deprl_inner_step(self._full_action(action))

    # ------------------------------------------------------------------ sensors
    def imu(self, body):
        return imu_reading(body)

    def _sensor_obs(self):
        ang, vel = self.exo_angles()
        return np.concatenate([ang, vel] + [self.imu(b) for b in self._imu_bodies]).astype(np.float32)

    def _get_obs(self):
        self._human_obs = self._get_obs_3d()             # what the frozen walking policy sees
        if self._imu_bodies is None:
            return self._human_obs
        return self._sensor_obs()
