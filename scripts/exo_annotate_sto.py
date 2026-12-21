"""Add readable hip-exo channels to SCONE .sto files, for the Analysis panel of SCONE Studio.

The exo torque is applied as an external moment, so the .sto already holds it, but only as a world-frame
3-D vector (exo_thigh_r.perturbation_moment.x/y/z). This script projects it onto the motor's hinge axis
and appends, per side (r, l):

    exo_r.torque       N.m, signed: + = flexion, - = extension (what the motor delivers to the person)
    exo_r.torque_pct   % of the motor limit (--max-torque, default 8.9 N.m as in the AB07 runs)
    exo_r.flexion      N.m, the torque when it pushes into flexion, else 0
    exo_r.extension    N.m, the torque when it pushes into extension (as a positive number), else 0
    exo_r.power        W, torque x human hip flexion velocity (+ = exo adds energy to the hip)
    exo_r.active       1 while |torque| > --threshold N.m, else 0

    python scripts/exo_annotate_sto.py <folder or .sto> [...]

scripts/mimic_evaluate.py also passes, per side, channels it records during the rollout (the .sto holds
no muscle moments), interpolated from the 40 Hz control steps onto the .sto rows:

    hip_flexion_r.muscle_moment     N.m, hip flexion moment of the muscles alone (+ = flexion)
    hip_flexion_r.total_moment      N.m, muscles + exo
    hip_flexion_r.measured_moment   N.m, AB07 inverse-dynamics moment at the reference frame

Files are rewritten in place; running it again replaces the columns rather than adding them twice.
"""
import argparse
import glob
import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_META = os.path.join(ROOT, "data", "exo", "H2190_AB07_hipexo", "exo_meta.yaml")
PREFIX = ("exo_r.", "exo_l.")
SUFFIX = (".muscle_moment", ".total_moment", ".measured_moment")


def quat_rows(w, x, y, z):
    """Rotation matrices (N x 3 x 3) from unit quaternions."""
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def read_sto(path):
    with open(path) as f:
        lines = f.read().splitlines()
    end = lines.index("endheader")
    header, names = lines[:end + 1], lines[end + 1].split("\t")
    data = np.array([[float(v) for v in ln.split("\t")] for ln in lines[end + 2:] if ln.strip()])
    return header, names, data


def write_sto(path, header, names, data):
    header = [f"nRows={len(data)}" if h.startswith("nRows=") else
              f"nColumns={len(names)}" if h.startswith("nColumns=") else h for h in header]
    with open(path, "w") as f:
        f.write("\n".join(header) + "\n" + "\t".join(names) + "\n")
        for row in data:
            f.write("\t".join(f"{v:.6g}" for v in row) + "\n")


def annotate(path, meta, threshold=0.5, max_torque=8.9, extra=None):
    """extra: {column name: (times, values)} recorded during the rollout, interpolated onto the rows."""
    header, names, data = read_sto(path)
    keep = [i for i, n in enumerate(names) if not n.startswith(PREFIX) and not n.endswith(SUFFIX)]
    names, data = [names[i] for i in keep], data[:, keep]
    col = {n: i for i, n in enumerate(names)}
    new_names, new_cols = [], []
    for mo in meta["motors"]:
        side = mo["joint"][-1]                       # exo_hip_r -> r
        p, c = mo["parent"], mo["child"]
        try:
            R = quat_rows(*(data[:, col[f"{p}.ori.{k}"]] for k in "wxyz"))
            m = np.stack([data[:, col[f"{c}.perturbation_moment.{k}"]] for k in "xyz"], -1)
            hip_vel = data[:, col[f"hip_flexion_{side}_u"]]
        except KeyError as e:
            sys.exit(f"{path}: missing channel {e}; is this an exo run?")
        axis = R @ np.asarray(mo["axis_in_parent"], float)
        tau = np.einsum("ni,ni->n", m, axis)
        for k, v in (("torque", tau), ("torque_pct", 100 * tau / max_torque),
                     ("flexion", np.maximum(tau, 0)), ("extension", np.maximum(-tau, 0)),
                     ("power", tau * hip_vel), ("active", (np.abs(tau) > threshold).astype(float))):
            new_names.append(f"exo_{side}.{k}")
            new_cols.append(v)
    for k, (t, v) in (extra or {}).items():
        new_names.append(k)
        new_cols.append(np.interp(data[:, col["time"]], t, v))
    for sd in "rl":   # muscles + exo, with the exo torque of every .sto row
        if f"hip_flexion_{sd}.muscle_moment" in new_names:
            new_names.append(f"hip_flexion_{sd}.total_moment")
            new_cols.append(new_cols[new_names.index(f"hip_flexion_{sd}.muscle_moment")]
                            + new_cols[new_names.index(f"exo_{sd}.torque")])
    write_sto(path, header, names + new_names, np.column_stack([data] + new_cols))
    t = np.array(new_cols)
    i = new_names.index
    return {s: (t[i(f"exo_{s}.torque")], t[i(f"exo_{s}.power")]) for s in "rl"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--meta", default=DEFAULT_META, help="exo_meta.yaml of the model (hinge axes, limits)")
    ap.add_argument("--max-torque", type=float, default=8.9, help="motor limit [N.m] for exo_*.torque_pct")
    ap.add_argument("--threshold", type=float, default=0.5, help="N.m above which exo_*.active = 1")
    a = ap.parse_args()
    meta = yaml.safe_load(open(a.meta))
    files = []
    for p in a.paths:
        files += sorted(glob.glob(os.path.join(p, "*.sto"))) if os.path.isdir(p) else [p]
    if not files:
        sys.exit("no .sto files found")
    for f in files:
        s = annotate(f, meta, a.threshold, a.max_torque)
        print(os.path.relpath(f, ROOT), "  ".join(
            f"{k}: torque {t.min():+.1f}..{t.max():+.1f} N.m (rms {np.sqrt(np.mean(t ** 2)):.1f}), "
            f"mean power {p.mean():+.1f} W" for k, (t, p) in s.items()))


if __name__ == "__main__":
    main()
