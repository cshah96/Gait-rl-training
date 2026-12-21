"""Domain randomisation for the human + exo imitation envs (scone_exo/mimic_env.py).

Every episode draws one set of physical parameters. Two kinds:
  model      exo mass, cuff/belt stiffness, muscle strength, ground friction. sconepy has no setters for
             these, so a modified copy of the .hfd/.scone is written to a temporary folder and loaded
             (~3 ms per episode).
  actuation  motor torque gain, command delay, torque low-pass time constant, exo encoder bias and noise.
             Applied by the env, no reload.

Switched on by `dr_enable: true` in a config's env_args; the ranges are the DR_DEFAULTS keys below.
[lo, hi] = uniform range (factors multiply the nominal value). The policy does not observe the draw.
Not randomised: walking speed and slope, because the reference motion is level walking at one speed.
"""
import os
import re
import shutil
import tempfile

import numpy as np

DR_DEFAULTS = dict(
    dr_enable=False,
    dr_exo_mass=[0.8, 1.2],             # factor on the mass and inertia of every exo body
    dr_interface_stiffness=[0.5, 1.5],  # factor on belt + cuff stiffness (translation and rotation)
    dr_muscle_strength=[0.85, 1.15],    # factor on the max isometric force of all muscles
    dr_friction=[0.7, 1.1],             # factor on static and dynamic ground friction
    dr_torque_gain=[0.9, 1.1],          # delivered / commanded torque, per motor
    dr_torque_delay=[0.0, 0.025],       # s, extra command delay (at most one control step)
    dr_lpf_tau=[0.6, 1.6],              # factor on exo_lpf_tau
    dr_angle_bias=0.03,                 # rad, encoder offset per motor, uniform +-
    dr_angle_noise=0.01,                # rad, encoder noise std per step
    dr_vel_noise=0.1,                   # rad/s, encoder velocity noise std per step
)
MODEL_KEYS = ("exo_mass", "interface_stiffness", "muscle_strength", "friction")
NUM = r"([-+\d.eE]+)"


def nominal(n_exo, lpf_tau):
    """Parameters of the unmodified device (dr_enable false)."""
    return dict({k: 1.0 for k in MODEL_KEYS}, torque_gain=np.ones(n_exo), torque_delay=0.0,
                lpf_tau=lpf_tau, angle_bias=np.zeros(n_exo), angle_noise=0.0, vel_noise=0.0)


def sample(env):
    u = np.random.uniform
    p = {k: u(*getattr(env, "dr_" + k)) for k in MODEL_KEYS}
    p.update(torque_gain=u(*env.dr_torque_gain, size=env.n_exo), torque_delay=u(*env.dr_torque_delay),
             lpf_tau=env.exo_lpf_tau * u(*env.dr_lpf_tau),
             angle_bias=u(-env.dr_angle_bias, env.dr_angle_bias, size=env.n_exo),
             angle_noise=env.dr_angle_noise, vel_noise=env.dr_vel_noise)
    return p


def _scale(txt, pattern, f, expected):
    """Multiply the number after `pattern` (one regex group before the number) by f."""
    txt, n = re.subn("(" + pattern + r"\s*=\s*)" + NUM, lambda m: f"{m.group(1)}{float(m.group(2)) * f:.8g}", txt)
    if n != expected:
        raise ValueError(f"domain randomisation: {n} matches for '{pattern}', expected {expected}")
    return txt


def _edit_block(txt, name, fn):
    """Apply fn to the text of the (top-level, tab-indented) body/joint block called `name`."""
    out, n = re.subn(rf"(?ms)^\t(?:body|joint) \{{\n\t\tname = {re.escape(name)}\n.*?^\t\}}", lambda m: fn(m.group(0)), txt)
    if n != 1:
        raise ValueError(f"domain randomisation: block '{name}' found {n} times")
    return out


class ModelRandomizer:
    """Writes and loads modified copies of one human + exo model (from scripts/exo_build_model.py)."""

    def __init__(self, scone_file, meta):
        self.dir = os.path.dirname(scone_file)
        self.scone_name = os.path.basename(scone_file)
        self.scone = open(scone_file).read()
        self.hfd_name = re.search(r"model_file\s*=\s*(\S+)", self.scone).group(1)
        self.hfd = open(os.path.join(self.dir, self.hfd_name)).read()
        self.n_muscles = len(re.findall(r"max_isometric_force\s*=", self.hfd))
        self.exo_bodies, self.interfaces = meta["exo_bodies"], meta["interfaces"]
        self.exo_mass = float(meta["exo_mass"])

    def texts(self, p):
        def body(block):
            block = _scale(block, r"\bmass", p["exo_mass"], 1)
            return re.sub(r"inertia \{[^}]*\}", lambda m: _scale(m.group(0), r"\b[xyz]", p["exo_mass"], 3), block)

        def interface(block):
            n = len(re.findall(r"\bstiffness\s*=", block))
            n_rot = len(re.findall(r"\blimit_stiffness\s*=", block))
            block = _scale(block, r"\bstiffness", p["interface_stiffness"], n)
            return _scale(block, r"\blimit_stiffness", p["interface_stiffness"], n_rot)

        hfd = _scale(self.hfd, r"\bmax_isometric_force", p["muscle_strength"], self.n_muscles)
        hfd = _scale(hfd, r"\bstatic_friction", p["friction"], 1)
        hfd = _scale(hfd, r"\bdynamic_friction", p["friction"], 1)
        for b in self.exo_bodies:
            hfd = _edit_block(hfd, b, body)
        for i in self.interfaces:
            hfd = _edit_block(hfd, i, interface)
        # ModelModifier { mass } rescales ALL bodies to this total: move the total with the exo mass so
        # the person's mass stays the same
        dm = (p["exo_mass"] - 1.0) * self.exo_mass
        scone = re.sub(r"(ModelModifier\s*{[^}]*\bmass\s*=\s*)" + NUM,
                       lambda m: f"{m.group(1)}{float(m.group(2)) + dm:.6f}", self.scone)
        return scone, hfd

    def load(self, sconepy, p):
        scone, hfd = self.texts(p)
        with tempfile.TemporaryDirectory(prefix="scone_dr_") as d:
            for f in os.listdir(self.dir):
                if f.endswith(".zml"):
                    shutil.copy(os.path.join(self.dir, f), d)
            open(os.path.join(d, self.hfd_name), "w").write(hfd)
            path = os.path.join(d, self.scone_name)
            open(path, "w").write(scone)
            return sconepy.load_model(path)
