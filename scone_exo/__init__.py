"""Human + exoskeleton environments for SCONE/Hyfydy (see docs/EXO_ENVIRONMENT.md).

    import scone_exo, gym
    env = gym.make("sconewalk_h2190_hipexo-v0")        # model: data/exo/H2190_hipexo (build it first)

Build the model with:  python scripts/exo_build_model.py
"""
from gym.envs.registration import register

from scone_exo.env import DEFAULT_MODEL, SconeExoGym  # noqa: F401
from scone_exo.frozen_env import SconeExoFrozenGym  # noqa: F401


def _patch_deprl_wrapper():
    """deprl's SconeWrapper re-implements step() (_inner_step) and would skip the exo torques and
    clip the exo commands to 0..0.5. Route exo environments to SconeExoGym.deprl_inner_step."""
    try:
        from deprl.env_wrappers.scone_wrapper import SconeWrapper
    except ImportError:
        return
    if getattr(SconeWrapper, "_scone_exo_patched", False):
        return
    original = SconeWrapper._inner_step

    def _inner_step(self, action):
        if hasattr(self.unwrapped, "deprl_inner_step"):
            return self.unwrapped.deprl_inner_step(action)
        return original(self, action)

    def muscle_lengths(self):      # DEP sensors: muscles + exo hinges (one sensor per action)
        u = self.unwrapped
        return u.dep_lengths() if hasattr(u, "dep_lengths") else u.model.muscle_fiber_length_array()

    def muscle_forces(self):
        u = self.unwrapped
        return u.dep_forces() if hasattr(u, "dep_forces") else u.model.muscle_force_array()

    SconeWrapper._inner_step = _inner_step
    SconeWrapper.muscle_lengths = muscle_lengths
    SconeWrapper.muscle_forces = muscle_forces
    SconeWrapper._scone_exo_patched = True


_patch_deprl_wrapper()

# same settings and reward as sconegym's sconewalk_h2190-v1 (the H2190 walking policy)
_KWARGS = {
             "model_file": DEFAULT_MODEL,
             "exo_mode": "policy",
             "exo_lpf_tau": 0.05,
             "obs_type": "3D",
             "left_leg_idxs": [6, 7, 8, 9, 10, 11],
             "right_leg_idxs": [12, 13, 14, 15, 16, 17],
             "clip_actions": True,
             "run": False,
             "target_vel": 1.2,
             "leg_switch": True,
             "rew_keys": {
                 "vel_coeff": 10,
                 "grf_coeff": -0.07281,
                 "joint_limit_coeff": -0.1307,
                 "smooth_coeff": -0.097,
                 "nmuscle_coeff": -1.57929,
                 "self_contact_coeff": 0.0,
             },
         }
register(id="sconewalk_h2190_hipexo-v0", entry_point="scone_exo.env:SconeExoGym", kwargs=_KWARGS)
# frozen walking policy drives the muscles; the agent controls only the exo from exo sensors
register(id="sconewalk_h2190_hipexo_frozen-v0", entry_point="scone_exo.frozen_env:SconeExoFrozenGym", kwargs=_KWARGS)

# gait imitation with the exo worn (scone_exo/mimic_env.py): H2190 scaled to AB07 + hip exo
#   stage 1: exo unpowered, the policy learns kinematic + kinetic imitation (90 muscles)
#   stage 2: stage-1 policy frozen on the muscles, the agent drives only the exo (effort + imitation)
from scone_exo.mimic_env import SconeMimicExoFrozenGym, SconeMimicExoGym  # noqa: F401,E402
from scone_mimic import _H2190_KWARGS as _MIMIC_KWARGS  # noqa: E402

_MIMIC_EXO_KWARGS = dict(_MIMIC_KWARGS, reference="data/mimic/AB07/AB07_reference.npz",
                         model_file="data/exo/H2190_AB07_hipexo/H2190_AB07_hipexo.scone", exo_lpf_tau=0.05)
register(id="sconemimic_h2190_ab07_hipexo-v0", entry_point="scone_exo.mimic_env:SconeMimicExoGym",
         kwargs=dict(_MIMIC_EXO_KWARGS, exo_mode="zero"))
register(id="sconemimic_h2190_ab07_hipexo_joint-v0", entry_point="scone_exo.mimic_env:SconeMimicExoJointGym",
         kwargs=dict(_MIMIC_EXO_KWARGS, exo_mode="policy"))
register(id="sconemimic_h2190_ab07_hipexo_joint_off-v0", entry_point="scone_exo.mimic_env:SconeMimicExoJointGym",
         kwargs=dict(_MIMIC_EXO_KWARGS, exo_mode="zero"))
register(id="sconemimic_h2190_ab07_hipexo_frozen-v0", entry_point="scone_exo.mimic_env:SconeMimicExoFrozenGym",
         kwargs=dict(_MIMIC_EXO_KWARGS, exo_mode="policy"))
