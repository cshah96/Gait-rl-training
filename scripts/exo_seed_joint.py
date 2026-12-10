"""Warm-start the stage-2 JOINT fine-tuning (muscles + exo) from a stage-1 imitation checkpoint.

    python scripts/exo_seed_joint.py --experiment sconemimicexo_h2190_ab07_stage2joint
    python scripts/exo_seed_joint.py --experiment sconemimicexo_h2190_ab07_stage2ctrl     # exo-off control
    python scripts/exo_seed_joint.py --checkpoint <stage-1 step_N.pt> --experiment <name> [--force]

Stage-1 network: N obs (imitation obs) -> 90 muscles. Joint env (scone_exo.mimic_env.SconeMimicExoJointGym):
N + 8 obs -> 92 actions. The checkpoint is resized so the new network starts EXACTLY as the stage-1 policy
with zero exo torque:
  * actor first layer: 8 new input columns = 0 (the exo observations have no effect yet)
  * actor output: 2 new rows; mean rows = 0 (exo command 0); std rows: weights 0, bias = softplus^-1(0.1)
    (exploration ~0.8 N.m; the 2025-11 joint run used muscle-level noise and got worse)
  * critic first layer ([obs, action]): new obs and action columns = 0
  * Adam moments resized the same way (new entries 0)
  * observation normaliser: stage-1 statistics kept; the 8 new entries get statistics measured in a
    rollout of the stage-1 policy with the exo worn and unpowered
Writes results/deprl/<experiment>/<stage-1 run name>/checkpoints/ (step_<N>.pt, optimiser/normaliser,
time.pt, logger.pt) + log.csv, so deprl_train.py resumes at step N (train to N + 5e7, --no-buffer).
"""
import argparse
import glob
import math
import os
import re
import shutil
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DEFAULT_CKPT = ("results/deprl/sconemimicexo_h2190_ab07_stage1/261130.181528.H2190_AB07_hipexo/"
                "checkpoints/step_80000115.pt")
N_OBS_NEW, N_ACT_NEW = 8, 2
EXO_STD = 0.1


def pad_cols(t, at, n):
    z = torch.zeros(*t.shape[:-1], n, dtype=t.dtype)
    return torch.cat([t[..., :at], z, t[..., at:]], dim=-1)


def pad_rows(t, n, fill=0.0):
    return torch.cat([t, torch.full((n, *t.shape[1:]), fill, dtype=t.dtype)], dim=0)


def exo_obs_stats(ckpt, episodes=4):
    """Mean / std of the 8 exo observations: stage-1 policy walking with the exo worn, unpowered."""
    import gym
    import yaml
    import scone_exo  # noqa: F401
    from scone_exo.frozen_env import frozen_actor
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/deprl/sconemimicexo_h2190_ab07_stage2joint.yaml")))
    e = gym.make("sconemimic_h2190_ab07_hipexo_joint_off-v0").unwrapped
    for k, v in cfg["env_args"].items():
        setattr(e, k, v)
    e.apply_args()
    pi = frozen_actor(ckpt)
    X = []
    for s in range(episodes):
        np.random.seed(s)
        o = e.reset()
        for _ in range(e.horizon):
            o, _, d, _ = e.step(np.r_[pi(o[:-N_OBS_NEW]), 0, 0])
            X.append(o[-N_OBS_NEW:])
            if d:
                break
    X = np.array(X, float)
    m, sd = X.mean(0), X.std(0)
    m[:4], sd[:4] = 0.0, 0.5                     # command / torque: 0 now, -1..1 later
    return m, np.maximum(sd, 1e-3)


def resize(sd, n_obs, n_act, m, s):
    out = {}
    for k, v in sd.items():
        if k.endswith("torso.model.0.weight") and "critic" not in k:            # actor input layer
            v = pad_cols(v, n_obs, N_OBS_NEW)
        elif k.endswith("torso.model.0.weight"):                                # critic: [obs, act]
            v = pad_cols(pad_cols(v, n_obs, N_OBS_NEW), n_obs + N_OBS_NEW + n_act, N_ACT_NEW)
        elif "loc_layer" in k:
            v = pad_rows(v, N_ACT_NEW)
        elif "scale_layer" in k:
            v = pad_rows(v, N_ACT_NEW, math.log(math.expm1(EXO_STD)) if k.endswith("bias") else 0.0)
        elif k.endswith("observation_normalizer._mean"):
            v = torch.cat([v, torch.as_tensor(m, dtype=v.dtype)])
        elif k.endswith("observation_normalizer._std"):
            v = torch.cat([v, torch.as_tensor(s, dtype=v.dtype)])
        out[k] = v
    return out


def resize_adam(opt, kind, n_obs, n_act):
    for st in opt["state"].values():
        for key in ("exp_avg", "exp_avg_sq"):
            v = st[key]
            if kind == "actor" and v.dim() == 2 and v.shape[1] == n_obs:
                v = pad_cols(v, n_obs, N_OBS_NEW)
            elif kind == "critic" and v.dim() == 2 and v.shape[1] == n_obs + n_act:
                v = pad_cols(pad_cols(v, n_obs, N_OBS_NEW), n_obs + N_OBS_NEW + n_act, N_ACT_NEW)
            elif kind in ("actor", "dual") and v.shape[0] == n_act:
                v = pad_rows(v, N_ACT_NEW)
            st[key] = v
    return opt


def resize_obs_norm(d, m, s):
    nc = d.get("new_count", 0)
    ext = dict(mean=m, std=s, _mean=m, _std=s, mean_sq=s ** 2 + m ** 2, new_sum=nc * m,
               new_sum_sq=nc * (s ** 2 + m ** 2))
    for k, e in ext.items():
        v = d.get(k)
        if isinstance(v, torch.nn.Parameter):
            d[k] = torch.nn.Parameter(torch.cat([v.data, torch.as_tensor(e, dtype=v.dtype)]),
                                      requires_grad=v.requires_grad)
        elif torch.is_tensor(v):
            d[k] = torch.cat([v, torch.as_tensor(e, dtype=v.dtype)])
        elif isinstance(v, np.ndarray):
            d[k] = np.concatenate([v, e.astype(v.dtype)])
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ck = os.path.join(ROOT, a.checkpoint) if not os.path.isabs(a.checkpoint) else a.checkpoint
    src = os.path.dirname(os.path.dirname(ck))
    dst = os.path.join(ROOT, "results", "deprl", a.experiment, os.path.basename(src))
    if os.path.exists(dst):
        if not a.force:
            sys.exit(f"{dst} exists (already seeded/started); --force to re-seed")
        shutil.rmtree(dst)
    os.makedirs(os.path.join(dst, "checkpoints"))
    load = lambda p: torch.load(p, map_location="cpu", weights_only=False)  # noqa: E731
    sd = load(ck)
    n_obs = sd["actor.torso.model.0.weight"].shape[1]
    n_act = sd["actor.head.loc_layer.0.weight"].shape[0]
    m, s = exo_obs_stats(ck)
    print("exo obs mean", np.round(m, 3), "\n        std ", np.round(s, 3))
    step = int(re.search(r"step_(\d+)", ck).group(1))
    torch.save(resize(sd, n_obs, n_act, m, s), os.path.join(dst, "checkpoints", os.path.basename(ck)))
    # optimiser state of the stage-1 run (saved at its last step; Adam moments only steer step sizes)
    for kind in ("actor", "critic", "dual"):
        torch.save(resize_adam(load(os.path.join(src, "checkpoints", kind + ".pt")), kind, n_obs, n_act),
                   os.path.join(dst, "checkpoints", kind + ".pt"))
    torch.save(resize_obs_norm(load(os.path.join(src, "checkpoints", "obs_norm.pt")), m, s),
               os.path.join(dst, "checkpoints", "obs_norm.pt"))
    t = load(os.path.join(src, "checkpoints", "time.pt"))
    t["steps"] = step                                          # resume at the chosen checkpoint
    torch.save(t, os.path.join(dst, "checkpoints", "time.pt"))
    shutil.copy(os.path.join(src, "checkpoints", "logger.pt"), os.path.join(dst, "checkpoints", "logger.pt"))
    import pandas as pd
    log = pd.read_csv(os.path.join(src, "log.csv"))
    log[log["train/steps"] <= step].to_csv(os.path.join(dst, "log.csv"), index=False)
    print(f"seeded {os.path.relpath(dst, ROOT)} from {os.path.relpath(ck, ROOT)} "
          f"(obs {n_obs}+{N_OBS_NEW}, actions {n_act}+{N_ACT_NEW}, resumes at step {step})")


if __name__ == "__main__":
    main()
