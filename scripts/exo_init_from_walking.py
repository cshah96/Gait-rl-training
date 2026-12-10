"""Start the hip-exo training from the trained H2190 walking policy (warm start).

    python scripts/exo_init_from_walking.py                       # newest sconewalk_h2190_v1 run
    python scripts/exo_init_from_walking.py --walking <run dir> --experiment sconeexo_h2190_hipexo

The walking network has 505 inputs / 90 outputs; the exo env has 520 inputs (+15 exo values appended)
/ 92 outputs (+2 exo commands appended). The checkpoint is resized so that the new network starts
EXACTLY as the walking policy and with zero exo torque:
  * actor first layer: 15 new input columns = 0  -> the exo observations have no effect yet
  * actor output (mean and std layers): 2 new rows; mean rows = 0 (-> exo command 0),
    std rows = average of the muscle rows (same exploration noise as the muscles)
  * critic first layer (input = [obs, action]): new obs and action columns = 0
  * Adam moments (actor, critic, dual): resized the same way, new entries 0
  * observation normaliser: walking statistics kept; new entries = statistics of the exo values
    measured in a rollout of the walking policy with the exo worn and unpowered (EXO_OBS_* below)
Writes results/deprl/<experiment>/<walking run name>/checkpoints/step_<N>.pt + optimiser/normaliser
files, time.pt, logger.pt and log.csv, so deprl_train.py resumes from step N (--no-buffer).
"""
import argparse
import glob
import os
import re
import shutil
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_OBS_OLD, N_ACT_OLD = 505, 90
N_OBS_EXO, N_ACT_EXO = 15, 2
# mean / std of the 15 exo observations with the exo worn and unpowered (walking policy, 4 x 25 s):
# exo torque/max (2), hinge angle (2) [rad], hinge velocity (2) [rad/s], interface forces / BW (9)
EXO_OBS_MEAN = [0, 0, 0.362, 0.261, 0, -0.004, 0.004, 0.025, 0.011, 0.002, -0.003, -0.005, -0.006, 0.025, -0.006]
EXO_OBS_STD = [0.5, 0.5, 0.283, 0.251, 2.34, 2.317, 0.045, 0.064, 0.035, 0.024, 0.046, 0.025, 0.026, 0.053, 0.016]


def pad_cols(t, insert_at, n):
    """Insert n zero columns at index insert_at (last dim)."""
    z = torch.zeros(*t.shape[:-1], n, dtype=t.dtype)
    return torch.cat([t[..., :insert_at], z, t[..., insert_at:]], dim=-1)


def pad_rows(t, n, fill=None):
    extra = torch.zeros(n, *t.shape[1:], dtype=t.dtype) if fill is None else fill.expand(n, *t.shape[1:]).clone()
    return torch.cat([t, extra], dim=0)


def resize_weights(sd):
    out = {}
    for k, v in sd.items():
        if k.endswith("torso.model.0.weight") and "critic" not in k:            # actor input layer
            v = pad_cols(v, N_OBS_OLD, N_OBS_EXO)
        elif k.endswith("torso.model.0.weight"):                                # critic: [obs, act]
            v = pad_cols(v, N_OBS_OLD, N_OBS_EXO)                               # after the 505 obs
            v = pad_cols(v, N_OBS_OLD + N_OBS_EXO + N_ACT_OLD, N_ACT_EXO)       # after the 90 actions
        elif "loc_layer" in k:
            v = pad_rows(v, N_ACT_EXO)                                          # exo mean = 0
        elif "scale_layer" in k:
            v = pad_rows(v, N_ACT_EXO, fill=v.mean(0, keepdim=True))            # muscle-like noise
        elif k.endswith("observation_normalizer._mean"):
            v = torch.cat([v, torch.tensor(EXO_OBS_MEAN, dtype=v.dtype)])
        elif k.endswith("observation_normalizer._std"):
            v = torch.cat([v, torch.tensor(EXO_OBS_STD, dtype=v.dtype)])
        out[k] = v
    return out


def resize_adam(opt, kind):
    for i, s in opt["state"].items():
        for key in ("exp_avg", "exp_avg_sq"):
            v = s[key]
            if kind == "actor" and v.shape == (1024, N_OBS_OLD):
                v = pad_cols(v, N_OBS_OLD, N_OBS_EXO)
            elif kind == "critic" and v.shape == (1024, N_OBS_OLD + N_ACT_OLD):
                v = pad_cols(pad_cols(v, N_OBS_OLD, N_OBS_EXO), N_OBS_OLD + N_OBS_EXO + N_ACT_OLD, N_ACT_EXO)
            elif kind in ("actor", "dual") and v.shape[0] == N_ACT_OLD:
                v = pad_rows(v, N_ACT_EXO)
            s[key] = v
    return opt


def resize_obs_norm(d):
    m, s = np.array(EXO_OBS_MEAN), np.array(EXO_OBS_STD)
    nc = d.get("new_count", 0)
    ext = dict(mean=m, std=s, _mean=m, _std=s, mean_sq=s ** 2 + m ** 2, new_sum=nc * m, new_sum_sq=nc * (s ** 2 + m ** 2))
    for k, e in ext.items():
        if k in d and d[k] is not None:
            v = d[k]
            if isinstance(v, torch.nn.Parameter):     # keep the type: tonic setattr()s these onto the module
                d[k] = torch.nn.Parameter(torch.cat([v.data, torch.as_tensor(e, dtype=v.dtype)]), requires_grad=v.requires_grad)
            elif torch.is_tensor(v):
                d[k] = torch.cat([v, torch.as_tensor(e, dtype=v.dtype)])
            else:
                d[k] = np.concatenate([v, e.astype(v.dtype)])
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--walking", default=None, help="walking run dir (default: newest results/deprl/sconewalk_h2190_v1/*)")
    ap.add_argument("--experiment", default="sconeexo_h2190_hipexo")
    ap.add_argument("--force", action="store_true", help="overwrite an existing seeded run")
    a = ap.parse_args()
    src = a.walking or sorted(glob.glob(os.path.join(ROOT, "results", "deprl", "sconewalk_h2190_v1", "*/")))[-1]
    src = src.rstrip("/")
    ck = max(glob.glob(os.path.join(src, "checkpoints", "step_*.pt")), key=lambda p: int(re.search(r"step_(\d+)", p).group(1)))
    dst = os.path.join(ROOT, "results", "deprl", a.experiment, os.path.basename(src))
    if os.path.exists(dst) and not a.force:
        sys.exit(f"{dst} exists (training already seeded/started); use --force to re-seed")
    os.makedirs(os.path.join(dst, "checkpoints"), exist_ok=True)
    load = lambda p: torch.load(p, map_location="cpu", weights_only=False)  # noqa: E731

    sd = resize_weights(load(ck))
    torch.save(sd, os.path.join(dst, "checkpoints", os.path.basename(ck)))
    for kind in ("actor", "critic", "dual"):
        torch.save(resize_adam(load(os.path.join(src, "checkpoints", kind + ".pt")), kind),
                   os.path.join(dst, "checkpoints", kind + ".pt"))
    torch.save(resize_obs_norm(load(os.path.join(src, "checkpoints", "obs_norm.pt"))),
               os.path.join(dst, "checkpoints", "obs_norm.pt"))
    for f in ("time.pt", "logger.pt"):
        shutil.copy(os.path.join(src, "checkpoints", f), os.path.join(dst, "checkpoints", f))
    shutil.copy(os.path.join(src, "log.csv"), os.path.join(dst, "log.csv"))
    print(f"seeded {os.path.relpath(dst, ROOT)} from {os.path.relpath(ck, ROOT)}")
    for k in ("actor.torso.model.0.weight", "critic.torso.model.0.weight", "actor.head.loc_layer.0.weight"):
        print(f"  {k}: {tuple(sd[k].shape)}")


if __name__ == "__main__":
    main()
