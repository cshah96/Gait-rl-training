"""Sanity test for stage 2: can a hand-designed exo profile change muscle effort of a FROZEN walker?

    python scripts/exo_profile_test.py                       # 80M stage-1 walker, 6 episodes per profile
    python scripts/exo_profile_test.py --walking <ckpt> -n 10

Runs sconemimic_h2190_ab07_hipexo_frozen-v0 (stage-2 env, env_args of the stage-2 config) with the exo
following fixed profiles instead of a learned controller. Every profile uses the same start states
(seeded reference state initialisation), so differences come from the exo only.
    zero        no torque (baseline)
    ref_k       k x AB07 net hip-flexion moment (inverse dynamics), 50 ms ahead (filter lag), <= 8 N.m
    vel_g       g x hip flexion velocity (positive power), <= 8 N.m
    oppose_k    -k x reference moment: should RAISE effort (checks the measurement is sensitive)
Reports per profile: mean(activation^2), episode length, tracking terms, mean |muscle hip moment|.
"""
import argparse
import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DEFAULT_WALKER = ("results/deprl/sconemimicexo_h2190_ab07_stage1/261130.181528.H2190_AB07_hipexo/"
                  "checkpoints/step_80000115.pt")
TERMS = ["pos", "vel", "root", "ee", "torque", "grf", "cop"]


def make_env(walker):
    import gym
    import scone_exo  # noqa: F401
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/deprl/sconemimicexo_h2190_ab07_stage2.yaml")))
    e = gym.make("sconemimic_h2190_ab07_hipexo_frozen-v0").unwrapped
    for k, v in cfg["env_args"].items():
        setattr(e, k, v)
    e.walking_checkpoint = walker
    e.apply_args()
    return e


def profile(name, e):
    from scone_mimic.env import SconeMimicGym
    tmax = e.motors[0]["max"]
    kind, _, val = name.partition("_")
    val = float(val) if val else 0.0
    if kind == "zero":
        return np.zeros(2)
    if kind in ("ref", "oppose"):
        i = e._ref_index(e.model.time() + 0.05)
        tau = e.ref.tau[i, e.i_torque][e.i_hip_flex] * val * (1 if kind == "ref" else -1)
    elif kind == "vel":
        _, vel = e.exo_angles()
        tau = val * np.asarray(vel)[:2]
    return np.clip(tau / tmax, -1, 1)


def run(e, name, seeds):
    from scone_mimic.env import SconeMimicGym
    res = []
    for s in seeds:
        np.random.seed(s)
        e.reset()
        acts, terms, hipm, cmds, n = [], {k: [] for k in TERMS}, [], [], 0
        for n in range(1, e.horizon + 1):
            a = profile(name, e)
            _, _, done, _ = e.step(a)
            acts.append(np.mean(np.asarray(e.model.muscle_activation_array()) ** 2))
            for k in TERMS:
                terms[k].append(e.rwd_dict.get(k, 0.0))
            hipm.append(np.abs(SconeMimicGym._joint_moments(e)[e.i_hip_flex]).mean())
            cmds.append(np.abs(e.exo_tau).mean())
            if done:
                break
        res.append(dict(len=n, act2=np.mean(acts), hipm=np.mean(hipm), exo=np.mean(cmds),
                        **{k: np.mean(v) for k, v in terms.items()}))
    return {k: np.mean([r[k] for r in res]) for k in res[0]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--walking", default=DEFAULT_WALKER)
    ap.add_argument("-n", type=int, default=6)
    ap.add_argument("--profiles", default="zero,ref_0.1,ref_0.2,vel_3,vel_6,oppose_0.2")
    a = ap.parse_args()
    e = make_env(a.walking)
    seeds = list(range(a.n))
    rows = {}
    for p in a.profiles.split(","):
        rows[p] = run(e, p, seeds)
        r = rows[p]
        print(f"{p:11s} len={r['len']:5.0f} act2={r['act2']:.4f} |hip muscle moment|={r['hipm']:5.1f} N.m "
              f"|exo|={r['exo']:4.2f} N.m  " + " ".join(f"{k}={r[k]:.3f}" for k in TERMS), flush=True)
    b = rows.get("zero")
    if b:
        print("\nchange vs zero:  activation^2 / muscle hip moment")
        for p, r in rows.items():
            print(f"  {p:11s} {100 * (r['act2'] / b['act2'] - 1):+6.1f}%   {100 * (r['hipm'] / b['hipm'] - 1):+6.1f}%")


if __name__ == "__main__":
    main()
