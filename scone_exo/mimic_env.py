"""Gait imitation WITH the hip exo worn (two-stage pipeline, docs/EXO_ENVIRONMENT.md section 7).

Model: H2190 scaled to Camargo subject AB07 + the hip exo (data/exo/H2190_AB07_hipexo, built by
scripts/exo_build_model.py --config scone_exo/exo_config_ab07.yaml): person 55.3 kg + exo 3.7 kg.
Reference: AB07 treadmill gait at 1.2 m/s (data/mimic/AB07/AB07_reference.npz), same as scone_mimic.

Stage 1  sconemimic_h2190_ab07_hipexo-v0          (SconeMimicExoGym, exo_mode="zero")
    The exo is worn but UNPOWERED (mass, inertia, belt and cuffs act on the person, zero motor torque).
    The agent controls the 90 muscles and learns kinematic + kinetic imitation (scone_mimic reward).
    Action (90) = muscle excitations. Observation = the scone_mimic observation (human only: sconegym
    3-D obs + future reference deltas + time left), so the frozen walker of stage 2 sees exactly the
    inputs it was trained on, whatever the exo does.

Stage 2  sconemimic_h2190_ab07_hipexo_frozen-v0   (SconeMimicExoFrozenGym, exo_mode="policy")
    The stage-1 policy is FROZEN and drives the muscles (deterministic network mean). The agent
    controls only the 2 exo motors (-1..1 x exo_max_torque, + = hip flexion, 50 ms low-pass) from the
    31 exo sensors of SconeExoFrozenGym (hip encoders + pelvis/thigh IMUs).
    Reward = the same imitation reward (kinematics + kinetics, so the exo must not disturb the
    measured gait) with a larger muscle-effort weight (w_effort) - what the exo should reduce.
    Kinetics with the exo: the reference moments are NET joint moments from inverse dynamics, so the
    hip-flexion moment compared with them is muscle + exo torque (torque_include_exo); the exo can take
    over part of the hip moment without being penalised for it.

Biological hip moment (w_bio_hip > 0): "bio_hip" = -w_bio_hip * mean over both hips of
    (hip-flexion moment of the MUSCLES / person mass)^2   [(N.m/kg)^2]
    The net moment (muscles + exo) is still tracked, so the way to earn this is to let the exo supply
    part of the moment, not to walk differently.
Hip work and exo cost (2026-12-17, after the 2026-12-16 run learned a constant flexion push that the squared
    moment above does not penalise):
    "hip_work"    = -w_hip_work * mean over both hips of (max(0, P) + hip_work_neg_weight * max(0, -P)),
                    P = muscle hip-flexion moment x hip velocity / mass. With hip_work_neg_weight 0 (2026-12-17
                    run) both policies moved the hip muscles to absorbing energy (-19 W per side) to avoid it.
    "exo_torque"  = -w_exo_torque * mean((delivered torque / max)^2)
    "exo_negwork" = -w_exo_negwork * mean(max(0, -exo torque x hinge velocity)) / mass   (exo resisting motion)
    Use with torque_exclude: [hip_flexion_r, hip_flexion_l] (scone_mimic), so the muscles do not have to
    match the measured hip moment alone and the exo gains nothing by improving its tracking.
Domain randomisation (dr_enable): new exo / muscle / ground parameters every episode, see
    scone_exo/randomize.py. Off while an episode is stored for SCONE Studio (store_next).
"""
import glob
import os
import re

import numpy as np

import gym
from scone_exo import randomize
from scone_exo.env import ROOT, SconeExoGym
from scone_exo.frozen_env import IMU_BODIES, frozen_actor, imu_reading
from scone_mimic.env import SconeMimicGym
from sconetools import sconepy

AB07_EXO_MODEL = "data/exo/H2190_AB07_hipexo/H2190_AB07_hipexo.scone"
STAGE1_RESULTS = os.path.join(ROOT, "results", "deprl", "sconemimicexo_h2190_ab07_stage1")


class SconeMimicExoGym(SconeMimicGym, SconeExoGym):
    """scone_mimic imitation env on a human + exo model (MRO: mimic -> exo -> GaitGym)."""

    def __init__(self, reference="data/mimic/AB07/AB07_reference.npz", *args, model_file=AB07_EXO_MODEL,
                 exo_mode="zero", exo_max_torque=None, torque_include_exo=True, **kwargs):
        self.exo_max_torque = exo_max_torque
        self.torque_include_exo = torque_include_exo
        self.w_bio_hip = 0.0
        self.w_hip_work = 0.0          # x mechanical power of the hip-flexion MUSCLES [W/kg], see below
        self.hip_work_neg_weight = 0.0 # weight of negative (absorbed) muscle power relative to positive
        self.w_exo_torque = 0.0        # x (exo torque / max)^2
        self.w_exo_negwork = 0.0       # x power the exo absorbs from the person [W/kg]
        for k, v in randomize.DR_DEFAULTS.items():
            setattr(self, k, v)
        self._randomizer = None
        self._model_randomized = False
        if not os.path.exists(os.path.join(ROOT, model_file)):
            raise FileNotFoundError(f"{model_file} not found: python scripts/exo_build_model.py "
                                    "--config scone_exo/exo_config_ab07.yaml")
        super().__init__(reference, *args, model_file=model_file, exo_mode=exo_mode, **kwargs)
        # start episodes at x = z = 0: exo bodies initialised far from the origin start with kN in the
        # belt/cuffs (measured: 11-33 kN at x = 1.5 m vs 50-200 N at x = 0), see scone_mimic rsi_zero_xz
        self.rsi_zero_xz = True
        model_dofs = [d.name() for d in self.model.dofs()]
        self.i_hip_dof = [model_dofs.index(f"hip_flexion_{s}") for s in ("r", "l")]
        self.i_hip_flex = [self.i_torque.index(j) for j in self.i_hip_dof]
        self.apply_args()

    def apply_args(self):
        """env_args (deprl config) are set as attributes after construction. deprl's wrapper does NOT
        forward apply_args() to the env, so reset() calls this too (until 2026-12-16 it did not:
        exo_max_torque was ignored and all earlier runs used the URDF's 12 N.m)."""
        super().apply_args()
        self._set_motor_limits()

    def _set_motor_limits(self):
        if getattr(self, "motors", None) and self.exo_max_torque:
            for mo in self.motors:
                mo["max"] = float(self.exo_max_torque)

    # ------------------------------------------------------------------ spaces / DEP
    @property
    def exo_driven_by_action(self):
        return self.exo_mode == "policy"

    def _setup_action_observation_spaces(self):
        if not getattr(self, "_exo_ready", False) or not hasattr(self, "dofs"):
            return SconeExoGym._setup_action_observation_spaces(self)
        if self.exo_driven_by_action:
            return SconeExoGym._setup_action_observation_spaces(self)
        n = self.n_muscles
        self.action_space = gym.spaces.Box(low=np.zeros(n), high=np.ones(n), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-10000, high=10000, shape=self._get_obs().shape,
                                                dtype=np.float32)

    def dep_lengths(self):
        if self.exo_driven_by_action:
            return SconeExoGym.dep_lengths(self)
        return self.model.muscle_fiber_length_array()

    def dep_forces(self):
        if self.exo_driven_by_action:
            return SconeExoGym.dep_forces(self)
        return self.model.muscle_force_array()

    # ------------------------------------------------------------------ observation / reward
    def _get_obs(self):
        return SconeMimicGym._get_obs(self)          # human-only imitation observation

    def _update_rwd_dict(self):
        SconeMimicGym._update_rwd_dict(self)         # imitation reward (incl. its own effort term)
        if self.exo_driven_by_action:                # smooth exo commands (as in SconeExoGym)
            self.rwd_dict["exo_smooth"] = -self.exo_smooth_coeff * float(
                np.mean((self.exo_cmd - self.prev_exo_cmd) ** 2))
        if self.w_bio_hip > 0:
            self.rwd_dict["bio_hip"] = -self.w_bio_hip * float(np.mean(self.bio_hip_moment() ** 2))
        if self.w_hip_work > 0:
            p = self.bio_hip_power()
            cost = np.maximum(p, 0.0) + self.hip_work_neg_weight * np.maximum(-p, 0.0)
            self.rwd_dict["hip_work"] = -self.w_hip_work * float(np.mean(cost))
        if self.w_exo_torque > 0 or self.w_exo_negwork > 0:
            tau = self.delivered_torque()
            _, vel = self.exo_angles()                     # true hinge velocity (not the noisy encoder)
            self.rwd_dict["exo_torque"] = -self.w_exo_torque * float(np.mean((tau / self._exo_max()) ** 2))
            self.rwd_dict["exo_negwork"] = -self.w_exo_negwork * float(
                np.mean(np.maximum(-tau * vel, 0.0))) / self.ref.mass
        return self.rwd_dict

    def bio_hip_power(self):
        """Mechanical power of the hip-flexion muscles, right / left [W per kg person]: + = concentric."""
        return self.bio_hip_moment() * self.model.dof_velocity_array()[self.i_hip_dof]

    def bio_hip_moment(self):
        """Hip-flexion moment produced by the muscles alone, right / left [N.m per kg person]."""
        return SconeMimicGym._joint_moments(self)[self.i_hip_flex] / self.ref.mass

    def _joint_moments(self):
        tau = SconeMimicGym._joint_moments(self)
        if self.torque_include_exo and getattr(self, "_exo_ready", False):
            tau = tau.copy()
            tau[self.i_hip_flex] += self.delivered_torque()     # + = hip flexion for both
        return tau

    def _exo_max(self):
        return np.array([mo["max"] for mo in self.motors])

    # ------------------------------------------------------------------ reset
    def _zero_exo(self):
        self.exo_cmd = np.zeros(self.n_exo)
        self.prev_exo_cmd = np.zeros(self.n_exo)
        self.exo_tau = np.zeros(self.n_exo)
        self.ext_cmd = np.zeros(self.n_exo)
        for mo in self.motors:
            for b in (mo["child"], mo["reaction"]):
                b.set_external_moment(sconepy.Vec3(0, 0, 0))

    def _load_model(self, p=None):
        """Replace the model by a randomised copy (p) or the nominal one (None)."""
        if p is None:
            self.model = sconepy.load_model(self.scone_file)
        else:
            if self._randomizer is None:
                self._randomizer = randomize.ModelRandomizer(self.scone_file, self.exo_meta)
            self.model = self._randomizer.load(sconepy, p)
        self._model_randomized = p is not None
        self._find_head_body()
        self._bind_model()
        self._bind_exo()

    def _new_episode_parameters(self):
        if self.dr_enable and not self.store_next:
            self.dr = randomize.sample(self)
            self._load_model(self.dr)
        else:
            self.dr = randomize.nominal(self.n_exo, self.exo_lpf_tau)
            if self._model_randomized:
                self._load_model()

    def measured_exo_angles(self):
        """Exo encoder readings (angle, velocity), with this episode's bias and noise."""
        ang, vel = self.exo_angles()
        if self.dr["angle_noise"] or self.dr["vel_noise"]:
            ang = ang + self.dr["angle_bias"] + np.random.normal(0, self.dr["angle_noise"], self.n_exo)
            vel = vel + np.random.normal(0, self.dr["vel_noise"], self.n_exo)
        return ang, vel

    def reset(self, *args, **kwargs):
        if getattr(self, "_exo_ready", False):
            self._new_episode_parameters()
            self.apply_args()
            self._zero_exo()
        out = SconeMimicGym.reset(self, *args, **kwargs)   # reference state initialisation
        if getattr(self, "_exo_ready", False):
            self._zero_exo()
        return out

    def step(self, action):
        return SconeMimicGym.step(self, self._exo_pre_step(action))


def newest_stage1_checkpoint():
    ck = glob.glob(os.path.join(STAGE1_RESULTS, "*", "checkpoints", "step_*.pt"))
    if not ck:
        raise FileNotFoundError(f"no stage-1 policy in {STAGE1_RESULTS} (run stage 1 first)")
    return max(ck, key=lambda p: int(re.search(r"step_(\d+)", p).group(1)))


class SconeMimicExoFrozenGym(SconeMimicExoGym):
    """Stage 2: frozen stage-1 imitation policy on the muscles, the agent drives only the exo."""

    def __init__(self, *args, walking_checkpoint=None, **kwargs):
        self.walking_checkpoint = walking_checkpoint
        self._walker = None
        self._human_obs = None
        self._imu_bodies = None
        kwargs["exo_mode"] = "policy"
        super().__init__(*args, **kwargs)
        self._imu_bodies = [self.model.find_body(n) for n in IMU_BODIES]
        self._setup_action_observation_spaces()

    def _bind_exo(self):
        super()._bind_exo()
        if self._imu_bodies is not None:
            self._imu_bodies = [self.model.find_body(n) for n in IMU_BODIES]

    def _setup_action_observation_spaces(self):
        if self._imu_bodies is None:
            return super()._setup_action_observation_spaces()
        self.action_space = gym.spaces.Box(low=-np.ones(self.n_exo), high=np.ones(self.n_exo), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-10000, high=10000, shape=self._sensor_obs().shape,
                                                dtype=np.float32)

    @property
    def walker(self):
        # env_args (walking_checkpoint) are set after construction -> resolve lazily
        path = self.walking_checkpoint or newest_stage1_checkpoint()
        if self._walker is None or self._walker.path != path:
            self._walker = frozen_actor(path)
            n = len(self._human_obs) if self._human_obs is not None else None
            if n is not None and self._walker.n_obs != n:
                raise ValueError(f"walking policy expects {self._walker.n_obs} obs, env has {n}")
        return self._walker

    def _full_action(self, exo_action):
        muscles = self.walker(self._human_obs)
        return np.r_[muscles, np.asarray(exo_action, np.float64).ravel()[:self.n_exo]]

    def step(self, action):
        return super().step(self._full_action(action))

    def deprl_inner_step(self, action):
        return super().deprl_inner_step(self._full_action(action))

    def dep_lengths(self):                 # not used (no DEP for the exo agent), kept consistent
        ang, _ = self.exo_angles()
        return ang

    def dep_forces(self):
        return self.exo_tau.copy()

    def _sensor_obs(self):
        # + last command and applied (filtered) torque: exo_smooth penalises the change from the last
        # command and the 50 ms filter state matters, so both must be observable (added 2026-12-01)
        ang, vel = self.measured_exo_angles()
        return np.concatenate([ang, vel] + [imu_reading(b) for b in self._imu_bodies]
                              + [self.exo_cmd, self.exo_tau / self._exo_max()]).astype(np.float32)

    def _get_obs(self):
        self._human_obs = SconeMimicGym._get_obs(self)   # what the frozen imitation policy sees
        if self._imu_bodies is None:
            return self._human_obs
        return self._sensor_obs()


class SconeMimicExoJointGym(SconeMimicExoGym):
    """Stage 2 (joint fine-tuning, 2026-12-01): ONE policy drives the 90 muscles AND the 2 exo motors,
    warm-started from the stage-1 policy (scripts/exo_seed_joint.py). With a frozen walker no exo
    profile changed muscle activation (scripts/exo_profile_test.py: -0.6..+0.2 %, even for an opposing
    torque), so the muscles must be able to adapt to the assistance.
    Action (92) = 90 excitations (0..1) + 2 exo commands (-1..1 x exo_max_torque).
    Obs = the stage-1 imitation obs + EXO_OBS (8): last command (2), applied torque / max (2),
    hinge angle (2) [rad], hinge velocity (2) [rad/s], appended at the end (seeding pads these columns).
    exo_mode "zero" keeps the same obs/action layout with the motors off (the exo-off control run)."""

    EXO_OBS = 8

    def __init__(self, *args, exo_mode="policy", **kwargs):
        self._joint_mode = exo_mode
        super().__init__(*args, exo_mode=exo_mode, **kwargs)

    @property
    def exo_driven_by_action(self):
        return True                       # 92 actions in both modes; "zero" ignores the exo part

    def _exo_obs(self):
        ang, vel = self.measured_exo_angles()
        return np.concatenate([self.exo_cmd, self.exo_tau / self._exo_max(), ang, vel])

    def _get_obs(self):
        base = SconeMimicGym._get_obs(self)
        if not getattr(self, "_exo_ready", False):
            return base
        return np.concatenate([base, self._exo_obs()]).astype(np.float32)

    def _update_rwd_dict(self):
        SconeMimicExoGym._update_rwd_dict(self)
        if self.exo_mode != "policy":
            self.rwd_dict["exo_smooth"] = 0.0
        return self.rwd_dict
