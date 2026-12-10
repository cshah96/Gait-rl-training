"""Stand the H2190 person with the March IX exo on, check the attachments and write something to look at.

    .venv/bin/python march_exo/stand.py            # builds the model if needed, 5 s of standing

The motors are off. The person's joints are locked straight, the feet stand on the
floor and the exo hangs on its straps under gravity. A small horizontal force on the torso
keeps the body from tipping (the model's feet are soft and nothing else balances it); it is reported.
Writes results/exo/<date>_march_standing/: standing.sto files for SCONE Studio, views.png, report.txt.
"""
import datetime
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "link")]
from exo_build_model import load_sconepy, quat_matrix  # noqa: E402

NAME = "H2190_march"
MDIR = os.path.join(HERE, "model", NAME)
GEOMETRY = "/opt/scone/resources/geometry"
arr = lambda v: np.array(v.array())  # noqa: E731
KP, KD = 3000.0, 400.0               # steadying force, N/m and N.s/m


def vec(text):
    return np.array([float(x) for x in re.findall(r"=\s*(\S+)", text)])


def anchors(hfd, names):
    """Strap -> (human body, point, exo body, point), points relative to the body's centre of mass."""
    out = {}
    for n in names:
        b = re.search(rf"joint {{\s*name = {n}\n(.*?)\n\t}}", hfd, re.S).group(1)
        g = lambda k: re.search(rf"{k}\s*=?\s*({{[^}}]*}}|\S+)", b).group(1)  # noqa: E731
        out[n] = (g("parent"), vec(g("pos_in_parent")), g("child"), vec(g("pos_in_child")))
    return out


def bone_meshes(hfd):
    """(body, vertices in the body frame, triangles) of the person's bones."""
    import xml.etree.ElementTree as ET
    out = []
    for body in re.findall(r"\n\tbody {(.*?)\n\t}", hfd, re.S):
        name = re.search(r"name = (\S+)", body).group(1)
        for f, pos in re.findall(r"mesh { file = (\S+\.vtp) pos ({[^}]*})", body):
            path = os.path.join(GEOMETRY, f)
            if not os.path.exists(path):
                print(f"  (bone mesh {f} not found)")
                continue
            r = ET.parse(path).getroot()
            v = np.array(r.find(".//Points/DataArray").text.split(), float).reshape(-1, 3)
            polys = {d.get("Name"): np.array(d.text.split(), int) for d in r.findall(".//Polys/DataArray")}
            tri, start = [], 0
            for end in polys["offsets"]:
                c = polys["connectivity"][start:end]
                tri += [(c[0], c[k], c[k + 1]) for k in range(1, len(c) - 1)]
                start = end
            out.append((name, v + vec(pos), np.array(tri)))
    return out


def exo_meshes(hfd):
    out = []
    for body in re.findall(r"\n\tbody {(.*?)\n\t}", hfd, re.S):
        name = re.search(r"name = (\S+)", body).group(1)
        m = re.search(r"mesh { file = (march_\S+\.obj) pos ({[^}]*})", body)
        if m:
            lines = open(os.path.join(MDIR, m.group(1))).read().splitlines()
            v = np.array([l.split()[1:4] for l in lines if l.startswith("v ")], float)
            f = np.array([[int(t.split("/")[0]) - 1 for t in l.split()[1:4]] for l in lines if l.startswith("f ")])
            from scone_exo.urdf_hfd import M
            rgb = [l.split()[1:4] for l in open(os.path.join(MDIR, m.group(1)[:-4] + ".mtl")) if l.startswith("Kd")][0]
            out.append((name, v @ M.T + vec(m.group(2)), f, np.array(rgb, float)))
    return out


def views(pose, bones, exo, straps, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    tri, col = [], []
    for name, v, f, rgb in [(n, v, f, np.array([.93, .87, .74])) for n, v, f in bones] + exo:
        p, r = pose[name]
        t = ((v @ r.T + p)[:, [0, 2, 1]] * [1, -1, 1])[f]          # Hyfydy (y up) -> plot (z up)
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        tri.append(t)
        col.append(np.clip(rgb * (.5 + .5 * np.abs(n @ [.6, -.6, .53]))[:, None], 0, 1))
    tri, col = np.concatenate(tri), np.concatenate(col)
    c = np.array([pose["pelvis"][0][0], 0, .85])
    fig = plt.figure(figsize=(24, 12))
    for i, (title, el, az) in enumerate((("front", 3, 0), ("left side", 3, 90), ("back", 3, 180), ("three-quarter", 12, 35))):
        ax = fig.add_axes([i / 4 - .125, 0, .5, 1], projection="3d", computed_zorder=False, proj_type="ortho")
        ax.add_collection3d(Poly3DCollection(tri, facecolors=col, linewidths=0))
        s = np.array([pose[h][0] + pose[h][1] @ a for h, a, _, _ in straps.values()])[:, [0, 2, 1]] * [1, -1, 1]
        ax.scatter(*s.T, color="red", s=45, zorder=10, depthshade=False)
        ax.plot([c[0] - .5, c[0] + .5, c[0] + .5, c[0] - .5, c[0] - .5], [-.5, -.5, .5, .5, -.5], 0, color=".7", lw=1)
        ax.set(xlim=(c[0] - .55, c[0] + .55), ylim=(-.55, .55), zlim=(-.05, 1.75))
        ax.set_box_aspect((1.1, 1.1, 1.8), zoom=1.15)
        ax.patch.set_alpha(0)
        ax.view_init(el, az)
        ax.set_axis_off()
        fig.text(i / 4 + .125, .95, title, ha='center', fontsize=20)
    fig.savefig(os.path.join(out, "views.png"), dpi=70)


def main():
    if not os.path.exists(os.path.join(MDIR, NAME + "_standing.scone")):
        subprocess.run([sys.executable, os.path.join(HERE, "build_march_model.py")], check=True)
    meta = yaml.safe_load(open(os.path.join(MDIR, "exo_meta.yaml")))
    hfd = open(os.path.join(MDIR, NAME + "_standing.hfd")).read()
    straps = anchors(hfd, meta["interfaces"])
    run = f"{datetime.datetime.now():%Y%m%d_%H%M%S}_march_standing"
    out = os.path.join(ROOT, "results", "exo", run)
    os.makedirs(out)
    for f in os.listdir(MDIR):
        if f.endswith((".zml", ".obj", ".mtl")) or f == NAME + "_standing.hfd":
            shutil.copy(os.path.join(MDIR, f), out)
    shutil.copy(os.path.join(MDIR, NAME + "_standing.scone"), os.path.join(out, "config.scone"))

    sconepy = load_sconepy()
    m = sconepy.load_model(os.path.join(MDIR, NAME + "_standing.scone"))
    m.set_store_data(True)
    body = {b.name(): b for b in m.bodies()}
    pose = lambda: {n: (arr(b.com_pos()), quat_matrix(b.orientation())) for n, b in body.items()}  # noqa: E731

    def axis_gaps(ps):
        """Distance [mm] of each human joint centre from the exo joint's axis line."""
        res = {}
        for mo in meta["motors"]:
            s, k = mo["joint"].split("_", 1)
            j = {"hip_aa": "hip", "hip_fe": "hip", "knee": "knee", "ankle_dpf": "ankle"}[k]
            a = ps[mo["parent"]][1] @ np.array(mo["axis_in_parent"])
            d = arr(m.find_joint(f"{j}_{s[0]}").pos()) - arr(m.find_joint(mo["joint"]).pos())
            res[mo["joint"]] = 1000 * np.linalg.norm(d - np.dot(d, a) * a)
        return res

    gaps = lambda ps: {n: 1000 * np.linalg.norm(ps[h][0] + ps[h][1] @ a - ps[e][0] - ps[e][1] @ b)  # noqa: E731
                       for n, (h, a, e, b) in straps.items()}
    start, start_axis = gaps(pose()), axis_gaps(pose())
    r0 = quat_matrix(body["pelvis"].orientation())
    x0 = arr(body["torso"].com_pos())
    dt, T, steady, peak_gap = 0.005, 5.0, [], {n: 0 for n in straps}
    m.set_actuator_inputs(np.zeros(len(m.actuators())))
    for k in range(int(T / dt)):
        f = -KP * (arr(body["torso"].com_pos()) - x0) - KD * arr(body["torso"].com_vel())
        f[1] = 0.0                                   # horizontal only: carries no weight
        body["torso"].set_external_force(sconepy.Vec3(*f))
        m.advance_simulation_to((k + 1) * dt)
        steady.append(np.linalg.norm(f))
        for n, g in gaps(pose()).items():
            peak_gap[n] = max(peak_gap[n], g)
    m.write_results(os.path.join("scone-rl", "exo", run), "standing")
    end, end_axis = gaps(pose()), axis_gaps(pose())
    force = {n: np.linalg.norm(arr(m.find_joint(n).reaction_force())) for n in straps}
    speed = max(np.linalg.norm(arr(b.com_vel())) for b in m.bodies())
    tilt = np.degrees(np.arccos(np.clip(body["pelvis"].orientation() and (np.trace(r0.T @ pose()["pelvis"][1]) - 1) / 2, -1, 1)))

    txt = [f"standing {T:.0f} s: pelvis height {body['pelvis'].com_pos().y:.3f} m, tilt change {tilt:.2f} deg, "
           f"fastest body at the end {1000 * speed:.1f} mm/s",
           f"steadying force on the torso: {np.mean(steady[-200:]):.1f} N at the end (peak {max(steady):.1f})",
           f"floor load {m.contact_load():.3f} x body weight of {sum(b.mass() for b in m.bodies()):.1f} kg (exo {meta['exo_mass']} kg)", "",
           f"{'strap':16s}{'gap start':>11s}{'settled':>9s}{'peak':>7s} [mm]{'force':>9s} [N]"]
    txt += [f"{n:16s}{start[n]:11.2f}{end[n]:9.2f}{peak_gap[n]:7.2f}{force[n]:14.1f}" for n in straps]
    txt += ["", f"{'exo joint':16s}{'distance from human joint: start':>34s}{'settled':>9s} [mm]"]
    txt += [f"{n:16s}{start_axis[n]:34.1f}{end_axis[n]:9.1f}" for n in start_axis]
    open(os.path.join(out, "report.txt"), "w").write("\n".join(txt) + "\n")
    print("\n".join(txt))
    views(pose(), bone_meshes(hfd), exo_meshes(hfd), straps, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
