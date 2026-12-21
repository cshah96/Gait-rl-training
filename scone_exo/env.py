"""Gym environment: H2190 walking with a bilateral hip exoskeleton (scone_exo).

Built on sconegym's GaitGym (same walking reward, observations, fall detection, init-state
randomisation), with a human + exo model from scripts/exo_build_model.py.

Action   = [ 90 muscle excitations in 0..1 | exo torque commands in -1..1 (right, left) ]
           exo command u -> torque u * max_torque (URDF effort, 12 N.m), first-order low-pass
           filtered (time constant `exo_lpf_tau`, as in the H2190 hip-exo study), applied as an
           ideal motor: equal and opposite moments about the hinge axis on the exo thigh (rotor)
           and the exo frame/belt (stator). + = hip flexion assistance.
           exo_mode = "policy" (the action drives the exo), "zero" (exo worn but unpowered,
           e.g. curriculum stage 1 / no-assist baseline) or "external" (torques set by Python
           with set_exo_command(), e.g. a hand-written controller in scripts/exo_demo.py).
Obs      = GaitGym 3-D observation (unchanged, first `n_human_obs` values)
           + filtered exo torques / max (2) + exo hinge angles, velocities (4)
           + human-exo interface forces / body weight (3 per interface: belt, cuff r, cuff l).
Reward   = GaitGym walking reward (joint-limit and muscle-count terms only use the human
           joints / muscles)
           + "effort"     -effort_coeff * mean(muscle activation^2)   (what the exo should reduce)
           + "exo_smooth" -exo_smooth_coeff * mean((u_t - u_{t-1})^2) (smooth exo commands)
           Interaction forces and exo power are in `exo_info()`.
DEP      = deprl's DEP exploration needs one sensor per action: the exo env reports the 90 muscle
           lengths/forces plus the exo hinge angles (dep_lengths / dep_forces).

Registered ids (scone_exo/__init__.py): sconewalk_h2190_hipexo-v0.
"""
import os

import numpy as np
import yaml

import gym
from sconegym.gaitgym import GaitGym
from sconetools import sconepy

from scone_exo import randomize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(ROOT, "data", "exo", "H2190_hipexo", "H2190_hipexo.scone")


def quat_matrix(q):
    w, x, y, z = q.w, q.x, q.y, q.z
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class SconeExoGym(GaitGym):
    def __init__(self, model_file=None, exo_mode="policy", exo_lpf_tau=0.05, effort_coeff=0.0,
                 exo_smooth_coeff=0.0, *args, **kwargs):
        model_file = model_file or DEFAULT_MODEL
        self.model_file = model_file
        meta_file = os.path.join(os.path.dirname(model_file), "exo_meta.yaml")
        if not os.path.exists(model_file) or not os.path.exists(meta_file):
            raise FileNotFoundError(f"{model_file} / exo_meta.yaml not found: run python scripts/exo_build_model.py")
        self.exo_meta = yaml.safe_load(open(meta_file))
        self.exo_mode = exo_mode
        self.exo_lpf_tau = exo_lpf_tau
        self.effort_coeff = effort_coeff
        self.exo_smooth_coeff = exo_smooth_coeff
        self._exo_ready = False
        super().__init__(model_file, *args, **kwargs)
        m = self.model
        self.n_muscles = len(m.muscles())
        self.exo_bodies = set(self.exo_meta["exo_bodies"])
        self._bind_exo()
        self.body_weight = self.mass * 9.81
        self.n_exo = len(self.motors)
        self.dr = randomize.nominal(self.n_exo, self.exo_lpf_tau)     # this episode's parameters
        self.exo_cmd = np.zeros(self.n_exo)      # normalised command -1..1
        self.exo_tau = np.zeros(self.n_exo)      # filtered torque [N.m]
        self.ext_cmd = np.zeros(self.n_exo)      # for exo_mode == "external"
        self.prev_exo_cmd = np.zeros(self.n_exo)
        self._exo_ready = True
        self.n_human_obs = len(self._get_obs_3d())
        self._setup_action_observation_spaces()

    def _bind_exo(self):
        """Look up the exo's joints and bodies in self.model (again after a model reload)."""
        m = self.model
        self.motors = []
        for mo in self.exo_meta["motors"]:
            self.motors.append(dict(name=mo["joint"], joint=m.find_joint(mo["joint"]),
                                    parent=m.find_body(mo["parent"]), child=m.find_body(mo["child"]),
                                    reaction=m.find_body(mo.get("reaction", mo["parent"])),
                                    axis=np.array(mo["axis_in_parent"], float), max=float(mo["max_torque"]),
                                    # child orientation in the parent body frame at hinge angle 0 (body
                                    # frames are principal-axes frames, not always aligned)
                                    rest=np.array(mo.get("rest_rel", np.eye(3)), float)))
        self.interfaces = [m.find_joint(n) for n in self.exo_meta["interfaces"]]
        self.human_joints = [j for j in m.joints() if j.body().name() not in self.exo_bodies
                             and j.name() not in self.exo_meta["interfaces"]]

    # ------------------------------------------------------------------ spaces
    def _setup_action_observation_spaces(self):
        if not getattr(self, "_exo_ready", False):        # during GaitGym.__init__
            return super()._setup_action_observation_spaces()
        n = self.n_muscles
        self.action_space = gym.spaces.Box(low=np.r_[np.zeros(n), -np.ones(self.n_exo)],
                                           high=np.r_[np.ones(n), np.ones(self.n_exo)], dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-10000, high=10000, shape=self._get_obs().shape, dtype=np.float32)

    # ------------------------------------------------------------------ exo state
    def _axis_world(self, mo):
        return quat_matrix(mo["parent"].orientation()) @ mo["axis"]

    def exo_angles(self):
        """Hinge angle [rad] of each exo motor (child relative to parent about the axis), and velocity."""
        ang, vel = [], []
        for mo in self.motors:
            rp, rc = quat_matrix(mo["parent"].orientation()), quat_matrix(mo["child"].orientation())
            rel = rp.T @ rc @ mo["rest"].T             # hinge rotation, in the parent body frame
            a = mo["axis"]
            # angle about the hinge axis (the relative rotation is almost purely about it)
            vee = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]]) / 2
            ang.append(np.arctan2(np.dot(a, vee), (np.trace(rel) - 1) / 2))
            w = np.array(mo["child"].ang_vel().array()) - np.array(mo["parent"].ang_vel().array())
            vel.append(float(np.dot(w, self._axis_world(mo))))
        return np.array(ang), np.array(vel)

    def interface_forces(self):
        return np.array([j.reaction_force().array() for j in self.interfaces])     # N, world frame

    def set_exo_command(self, u):
        """Normalised exo command (-1..1 per motor) for exo_mode == 'external'."""
        self.ext_cmd = np.clip(np.asarray(u, float), -1, 1)

    def delivered_torque(self):
        """Torque on the person [N.m]: the filtered command (exo_tau, what the device knows) x motor gain."""
        return self.exo_tau * self.dr["torque_gain"]

    def _apply_exo(self, cmd):
        self.prev_exo_cmd = self.exo_cmd.copy()
        self.exo_cmd = np.asarray(cmd, float)
        # a delay of d seconds (d <= one control step) holds the previous command for the first d seconds
        # of the step; applied as the step average
        late = min(1.0, self.dr["torque_delay"] / self.step_size)
        cmd = (1.0 - late) * self.exo_cmd + late * self.prev_exo_cmd
        target = cmd * np.array([mo["max"] for mo in self.motors])
        tau_f = self.dr["lpf_tau"]
        alpha = 1.0 - np.exp(-self.step_size / tau_f) if tau_f > 0 else 1.0
        self.exo_tau = self.exo_tau + alpha * (target - self.exo_tau)
        # rotor = exo thigh, stator reaction on the exo frame; both motors share the frame, so sum
        reaction = {}
        for mo, tau in zip(self.motors, self.delivered_torque()):
            t = tau * self._axis_world(mo)
            mo["child"].set_external_moment(sconepy.Vec3(*t))
            reaction[mo["reaction"].name()] = reaction.get(mo["reaction"].name(), 0) - t
        for mo in self.motors:
            mo["reaction"].set_external_moment(sconepy.Vec3(*reaction[mo["reaction"].name()]))

    def exo_info(self):
        _, vel = self.exo_angles()
        f = self.interface_forces()
        return dict(exo_torque=self.delivered_torque(), exo_power=self.delivered_torque() * vel,
                    interface_force=np.linalg.norm(f, axis=1), interface_names=list(self.exo_meta["interfaces"]))

    # ------------------------------------------------------------------ gym API
    def _exo_pre_step(self, action):
        """Apply the exo torques for this control step; return the muscle part of the action."""
        action = np.asarray(action, dtype=np.float64).ravel()
        if self.exo_mode == "policy":
            cmd = np.clip(action[self.n_muscles:self.n_muscles + self.n_exo], -1, 1)
        elif self.exo_mode == "external":
            cmd = self.ext_cmd
        else:
            cmd = np.zeros(self.n_exo)
        self._apply_exo(cmd)
        return action[:self.n_muscles]

    def step(self, action):
        return super().step(self._exo_pre_step(action))

    def deprl_inner_step(self, action):
        """Same as deprl's SconeWrapper._inner_step (which bypasses env.step), plus the exo.
        scone_exo/__init__.py makes SconeWrapper call this for exo environments."""
        if not self.has_reset:
            raise Exception("You have to call reset() once before step()")
        muscles = self._exo_pre_step(action)
        muscles = np.clip(muscles, 0, 0.5) if self.clip_actions else np.clip(muscles, 0, 1.0)
        if self.use_delayed_actuators:
            self.model.set_delayed_actuator_inputs(muscles)
        else:
            self.model.set_actuator_inputs(muscles)
        self.model.advance_simulation_to(self.time + self.step_size)
        reward = self._get_rew()
        obs = self._get_obs()
        done = self._get_done()
        self.time += self.step_size
        self.total_reward += reward
        return obs, reward, done, {}

    def reset(self, *args, **kwargs):
        self.exo_cmd = np.zeros(self.n_exo)
        self.prev_exo_cmd = np.zeros(self.n_exo)
        self.exo_tau = np.zeros(self.n_exo)
        self.ext_cmd = np.zeros(self.n_exo)
        if self._exo_ready:
            self.dr = randomize.nominal(self.n_exo, self.exo_lpf_tau)   # env_args may have changed the filter
        out = super().reset(*args, **kwargs)
        if self._exo_ready:
            for mo in self.motors:
                for b in (mo["child"], mo["reaction"]):
                    b.set_external_moment(sconepy.Vec3(0, 0, 0))
        return out

    def _get_obs(self):
        base = self._get_obs_3d()
        if not getattr(self, "_exo_ready", False):
            return base
        ang, vel = self.exo_angles()
        f = self.interface_forces() / self.body_weight
        maxes = np.array([mo["max"] for mo in self.motors])
        return np.concatenate([base, self.exo_tau / maxes, ang, vel, f.ravel()]).astype(np.float32)

    # ------------------------------------------------------------------ DEP sensors (one per action)
    def dep_lengths(self):
        ang, _ = self.exo_angles()
        return np.concatenate([self.model.muscle_fiber_length_array(), ang])

    def dep_forces(self):
        return np.concatenate([self.model.muscle_force_array(), self.exo_tau])

    # ------------------------------------------------------------------ reward
    def _update_rwd_dict(self):
        super()._update_rwd_dict()
        acts = self.model.muscle_activation_array()
        self.rwd_dict["effort"] = -self.effort_coeff * float(np.mean(acts ** 2))
        self.rwd_dict["exo_smooth"] = -self.exo_smooth_coeff * float(np.mean((self.exo_cmd - self.prev_exo_cmd) ** 2))
        return self.rwd_dict

    # ------------------------------------------------------------------ reward terms on the human only
    def _joint_limit_torques(self):
        return np.mean([np.mean(np.abs(j.limit_torque().array())) for j in self.human_joints])

    def _get_active_muscles(self, threshold):
        return np.sum(self.model.muscle_activation_array() > threshold) / self.n_muscles

    def _get_self_contact(self):
        ignore = {"calcn_r", "calcn_l"} | self.exo_bodies
        f = np.sum([np.abs(b.contact_force().array()) for b in self.model.bodies() if b.name() not in ignore])
        return np.clip(f, -100, 100) / 100
