"""Where does each exo joint push on the person? One test per degree of freedom, left + right together.

    .venv/bin/python march_exo/force_test.py               # 10 N.m per joint
    .venv/bin/python march_exo/force_test.py --torque 20

The person stands (stand.py: joints locked, motors off); then one exo joint pair pushes with a constant
torque. Every strap force is compared with the same standing run without torque, so the exo's weight
cancels and only the effect of that joint is left. Writes results/exo/<date>_march_force_test/:
  0_attachments.png          the attachment points, labelled
  1_..5_<joint>.png          force on the person at each point, side and front view
  forces.csv, report.txt     the numbers
  <joint>/test.sto           the test in SCONE Studio: red dots = attachments, red arrows = force on the person
                             (measured average, always shown; the push starts at 3 s)
Checks: forces add up to zero, moments balance, and the torque the person's own joint receives (from the
straps beyond it) should equal the motor torque.
"""
import argparse
import csv
import datetime
import os
import shutil

import numpy as np
import yaml

from stand import KD, KP, MDIR, NAME, ROOT, anchors, arr, bone_meshes, exo_meshes, load_sconepy, quat_matrix

# key, exo joint, title, human joint, sign of the torque in the URDF convention, powered
TESTS = [("1_hip_abduction", "hip_aa", "Hip abduction (leg outwards)", "hip", -1, True),
         ("2_hip_flexion", "hip_fe", "Hip flexion (thigh forwards)", "hip", 1, True),
         ("3_knee_flexion", "knee", "Knee flexion (shank backwards)", "knee", 1, True),
         ("4_ankle_dorsiflexion", "ankle_dpf", "Ankle dorsiflexion (toes up)", "ankle", 1, True),
         ("5_ankle_roll", "ankle_ie", "Ankle roll (sole outwards), no motor on the real device", "ankle", 1, False)]
LABEL = {"march_belt": "pelvis belt", "march_thigh_upper_": "upper thigh", "march_thigh_lower_": "lower thigh",
         "march_shank_upper_": "upper shank", "march_shank_lower_": "lower shank", "march_foot_": "foot"}
BEYOND = {"hip": ["thigh", "shank", "foot"], "knee": ["shank", "foot"], "ankle": ["foot"]}
SETTLE, RAMP, END = 3.0, 0.5, 5.0


def label(n):
    return LABEL.get(n) or f"{LABEL[n[:-1]]} {n[-1].upper()}"


def write_arrow(path, tail, vector, rgb=(.85, .08, .08)):
    """Arrow mesh (.obj + .mtl) from `tail` along `vector`, in the frame of a body."""
    length = np.linalg.norm(vector)
    z = vector / length
    x = np.cross(z, [1, 0, 0] if abs(z[0]) < .9 else [0, 1, 0])
    x /= np.linalg.norm(x)
    y, n, head = np.cross(z, x), 16, min(.05, .5 * length)
    v, f = [], []
    for h, r in ((0, .008), (length - head, .008), (length - head, .022)):
        for k in range(n):
            t = 2 * np.pi * k / n
            v.append(tail + z * h + r * (x * np.cos(t) + y * np.sin(t)))
    v += [tail, tail + vector]
    for k in range(n):
        j = (k + 1) % n
        for a in (0, n):
            f += [(a + k, a + j, a + n + j), (a + k, a + n + j, a + n + k)]
        f += [(3 * n, j, k), (2 * n + k, 2 * n + j, 3 * n + 1)]
    v, f = np.array(v), np.array(f)
    c = v[f].mean(1)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    base = os.path.splitext(path)[0]
    with open(path, "w") as o:
        o.write(f"mtllib {os.path.basename(base)}.mtl\nusemtl m\n")
        o.write("".join("v %.5f %.5f %.5f\n" % tuple(p) for p in v))
        o.write("".join("vn %.4f %.4f %.4f\n" % tuple(p) for p in fn))
        o.write("".join("f %d//%d %d//%d %d//%d\n" % (a + 1, i + 1, b + 1, i + 1, d + 1, i + 1) for i, (a, b, d) in enumerate(f)))
    open(base + ".mtl", "w").write("newmtl m\nKa .3 0 0\nKd %g %g %g\nKs 0 0 0\nd 1\nNs 0\n" % rgb)


def studio_model(folder, straps, pose, force=None):
    """Add display-only attachment dots (and force arrows) to the model in a results folder."""
    hfd_file = os.path.join(folder, NAME + "_standing.hfd")
    hfd = open(hfd_file).read()
    scale = .40 / max(np.linalg.norm(f) for f in force.values()) if force else 0
    extra = {}
    for n, (h, a, _, _) in straps.items():
        lines = ["\t\tmesh { shape { type = sphere radius = 0.018 } pos { x = %.5f y = %.5f z = %.5f } color [ .85 .08 .08 1 ] }" % tuple(a)]
        if force and np.linalg.norm(force[n]) * scale > .03:
            obj = f"arrow_{n}.obj"
            write_arrow(os.path.join(folder, obj), a, pose[h][1].T @ force[n] * scale)
            lines.append(f"\t\tmesh {{ file = {obj} }}")
        extra.setdefault(h, []).extend(lines)
    for h, lines in extra.items():
        i = hfd.index(f"\tbody {{\n\t\tname = {h}\n")
        e = hfd.index("\n\t}", i)
        hfd = hfd[:e] + "\n" + "\n".join(lines) + hfd[e:]
    open(hfd_file, "w").write(hfd)


def simulate(sconepy, meta, straps, joint=None, torque=0.0, out=None):
    m = sconepy.load_model(os.path.join(MDIR, NAME + "_standing.scone"))
    m.set_store_data(out is not None)
    m.set_actuator_inputs(np.zeros(len(m.actuators())))
    body = {b.name(): b for b in m.bodies()}
    pairs = []
    if joint:
        for side, s in (("left", "L"), ("right", "R")):
            if joint == "ankle_ie":                 # not a motor: axis from the URDF, sole outwards = +
                par, child, axis = f"{s}_ankle", f"{s}_foot", np.array([1.0 if s == "L" else -1.0, 0, 0])
            else:
                mo = next(x for x in meta["motors"] if x["joint"] == f"{side}_{joint}")
                par, child, axis = mo["parent"], mo["child"], np.array(mo["axis_in_parent"])
            pairs.append((s, body[par], body[child], axis))
    rot = lambda b: quat_matrix(b.orientation())  # noqa: E731
    rest = [rot(p).T @ rot(c) for _, p, c, _ in pairs]
    x0, dt, acc, ang0 = arr(body["torso"].com_pos()), 0.005, [], None
    for k in range(int(round(END / dt))):
        t = k * dt
        f = -KP * (arr(body["torso"].com_pos()) - x0) - KD * arr(body["torso"].com_vel())
        f[1] = 0
        body["torso"].set_external_force(sconepy.Vec3(*f))
        tau = torque * np.clip((t - SETTLE) / RAMP, 0, 1)
        total = {}                                  # both hips push against the same backpack: add up
        for _, p, c, a in pairs:
            w = tau * (rot(p) @ a)
            total[c.name()] = total.get(c.name(), 0) + w
            total[p.name()] = total.get(p.name(), 0) - w
        for n, w in total.items():
            body[n].set_external_moment(sconepy.Vec3(*w))
        ang = []
        for (_, p, c, a), r0 in zip(pairs, rest):
            rel = rot(p).T @ rot(c) @ r0.T
            vee = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]]) / 2
            ang.append(np.degrees(np.arctan2(a @ vee, (np.trace(rel) - 1) / 2)))
        if t >= SETTLE and ang0 is None:
            ang0 = np.array(ang)
        m.advance_simulation_to((k + 1) * dt)
        if t >= END - 0.5:
            # reaction_force / limit_torque act on the exo; the person feels the opposite
            acc.append([np.r_[-arr(m.find_joint(n).reaction_force()), -arr(m.find_joint(n).limit_torque())] for n in straps])
    if out:
        m.write_results(out, "test")
    pose = {n: (arr(b.com_pos()), rot(b)) for n, b in body.items()}
    joints = {j.name(): arr(j.pos()) for j in m.joints()}
    moved = np.array(ang) - ang0 if pairs else np.zeros(0)
    axes = {s: (joints[f"{'left' if s == 'L' else 'right'}_{joint}"], rot(p) @ a) for s, p, _, a in pairs}
    return dict(load=dict(zip(straps, np.mean(acc, 0))), wobble=np.std(acc, 0).max(), pose=pose, joints=joints,
                moved=moved, axes=axes, points={n: pose[h][0] + pose[h][1] @ a for n, (h, a, _, _) in straps.items()})


VIEWS = {"side": ("from the right side", lambda p: np.stack([p[..., 0], p[..., 1]], -1), 2),
         "front": ("from the front", lambda p: np.stack([-p[..., 2], p[..., 1]], -1), 0)}


def draw(ax, view, pose, bones, exo):
    from matplotlib.collections import PolyCollection
    _, proj, depth = VIEWS[view]
    polys, cols, zs = [], [], []
    for name, v, f, rgb in [(n, v, f, np.array([.93, .87, .74])) for n, v, f in bones] + exo:
        p, r = pose[name]
        t = (v @ r.T + p)[f]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        polys.append(proj(t))
        cols.append(np.clip(.45 + .55 * rgb * (.5 + .5 * np.abs(n[:, depth]))[:, None], 0, 1))   # faded
        zs.append(t[:, :, depth].mean(1))
    o = np.argsort(np.concatenate(zs))
    ax.add_collection(PolyCollection(np.concatenate(polys)[o], facecolors=np.concatenate(cols)[o], linewidths=0, zorder=1))
    ax.axhline(0, color=".6", lw=1, zorder=0)
    ax.set_aspect("equal")
    c = pose["pelvis"][0][0] if view == "side" else 0
    ax.set(xlim=(c - .62, c + .62), ylim=(-.12, 1.78))
    ax.set_axis_off()
    ax.set_title(VIEWS[view][0], fontsize=13, color=".3")


def plot(res, base, bones, exo, title, sub, path, torque=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(14, 11.6))
    if res:
        force = {n: res["load"][n][:3] - base["load"][n][:3] for n in base["load"]}
        twist = {n: res["load"][n][3:] - base["load"][n][3:] for n in base["load"]}
        scale = .30 / max(np.linalg.norm(f) for f in force.values())
    for ax, view in zip(axs, VIEWS):
        draw(ax, view, base["pose"], bones, exo)
        proj = VIEWS[view][1]
        c = np.mean(ax.get_xlim())
        for n, pt in base["points"].items():
            if view == "side" and n.endswith("_l"):
                continue                                           # hidden behind the right leg
            q = proj(pt)
            right = q[0] >= c - 1e-3 if view == "front" else True
            text = label(n) if view == "front" else label(n).replace(" R", "")
            if res:
                d = proj(force[n]) * scale
                if np.linalg.norm(d) > .012:
                    ax.annotate("", q + d, q, zorder=6, arrowprops=dict(arrowstyle="-|>,head_width=.35,head_length=.6", color="#d11a1a", lw=3, shrinkA=0, shrinkB=0))
                text += f"\n{np.linalg.norm(force[n]):.0f} N"
                if np.linalg.norm(twist[n]) > .5:
                    text += f" + {np.linalg.norm(twist[n]):.1f} N·m twist"
            ax.plot(*q, "o", ms=9, mfc="#d11a1a", mec="white", zorder=7)
            ax.annotate(text, q, ((c + .60) if right else (c - .60), q[1] + (.04 if "foot" in n else 0)), ha="right" if right else "left", va="center",
                        fontsize=12, zorder=8, bbox=dict(fc="white", ec=".7", alpha=.9, pad=2), arrowprops=dict(arrowstyle="-", color=".5", lw=.8))
        if res:
            for s, (p, _) in res["axes"].items():
                if view == "side" and s == "L":
                    continue
                ax.plot(*proj(p), "o", ms=30, mfc="none", mec="#1456c4", mew=3.5, zorder=5)
    fig.suptitle(title, fontsize=20, y=.985)
    fig.text(.5, .925, sub, ha="center", fontsize=12.5, color=".25")
    fig.subplots_adjust(0.01, 0.01, .99, .89, .02)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def copy_model(d):
    os.makedirs(d)
    for f in os.listdir(MDIR):
        if f.endswith((".zml", ".obj", ".mtl")) or f == NAME + "_standing.hfd":
            shutil.copy(os.path.join(MDIR, f), d)
    shutil.copy(os.path.join(MDIR, NAME + "_standing.scone"), os.path.join(d, "config.scone"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--torque", type=float, default=10.0, help="N.m at each joint, both sides")
    a = ap.parse_args()
    meta = yaml.safe_load(open(os.path.join(MDIR, "exo_meta.yaml")))
    hfd = open(os.path.join(MDIR, NAME + "_standing.hfd")).read()
    straps, bones, exo = anchors(hfd, meta["interfaces"]), bone_meshes(hfd), exo_meshes(hfd)
    run = f"{datetime.datetime.now():%Y%m%d_%H%M%S}_march_force_test"
    out = os.path.join(ROOT, "results", "exo", run)
    os.makedirs(out)
    sconepy = load_sconepy()
    copy_model(os.path.join(out, "0_standing"))
    base = simulate(sconepy, meta, straps, out=os.path.join("scone-rl", "exo", run, "0_standing"))
    studio_model(os.path.join(out, "0_standing"), straps, base["pose"])
    plot(None, base, bones, exo, "Where the exo is attached to the person", "Red dots: spring-damper attachment points",
         os.path.join(out, "0_attachments.png"))
    rows, txt = [], [f"{a.torque:g} N.m per side; force of the exo on the person, weight of the exo removed",
                     f"largest change of any force in the last 0.5 s of standing: {base['wobble']:.2f} (std, N)"]
    for key, joint, title, hj, sign, powered in TESTS:
        d = os.path.join(out, key)
        copy_model(d)
        res = simulate(sconepy, meta, straps, joint, sign * a.torque, os.path.join("scone-rl", "exo", run, key))
        dl = {n: res["load"][n] - base["load"][n] for n in straps}
        studio_model(d, straps, res["pose"], {n: x[:3] for n, x in dl.items()})
        net = sum(x[:3] for x in dl.values())
        mom = sum(np.cross(res["points"][n], x[:3]) + x[3:] for n, x in dl.items())
        got = []
        for s in "RL":
            p, ax = res["joints"][f"{hj}_{s.lower()}"], res["axes"][s][1] * sign
            got.append(sum(ax @ (np.cross(res["points"][n] - p, dl[n][:3]) + dl[n][3:]) for n in straps
                           if n.endswith("_" + s.lower()) and n.split("_")[1] in BEYOND[hj]))
        sub = (f"{a.torque:g} N·m at each ringed exo joint. Arrows: extra force on the person (exo weight removed).\n"
               f"The person's {hj} receives {got[0]:.1f} (right) / {got[1]:.1f} (left) N·m of it; the exo joint gives by {np.abs(res['moved']).max():.1f}°")
        plot(res, base, bones, exo, title, sub, os.path.join(out, key + ".png"))
        txt += ["", f"== {title}", f"  person's {hj} receives {got[0]:.2f} / {got[1]:.2f} N.m (R/L) of {a.torque:g}; "
                f"exo joint moved {res['moved'].round(2)} deg (L/R); unsteadiness {res['wobble']:.2f}",
                f"  balance check: net force {np.linalg.norm(net):.2f} N, net moment {np.linalg.norm(mom):.2f} N.m (both should be ~0)"]
        for n, x in dl.items():
            txt.append(f"  {label(n):12s} at x {base['points'][n][0]:+.3f} up {base['points'][n][1]:.3f} right {base['points'][n][2]:+.3f} m: "
                       f"forward {x[0]:+7.1f}  up {x[1]:+7.1f}  right {x[2]:+7.1f}  = {np.linalg.norm(x[:3]):6.1f} N, twist {np.linalg.norm(x[3:]):5.2f} N.m")
            rows.append([title, label(n), *base["points"][n].round(4), *x.round(3)])
    with open(os.path.join(out, "forces.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test", "attachment", "x_forward_m", "y_up_m", "z_right_m", "Fx_N", "Fy_N", "Fz_N", "Mx_Nm", "My_Nm", "Mz_Nm"])
        w.writerows(rows)
    open(os.path.join(out, "report.txt"), "w").write("\n".join(txt) + "\n")
    print("\n".join(txt))
    for d in sorted(os.listdir(out)):                # the models with dots and arrows must still load
        if os.path.isdir(os.path.join(out, d)):
            sconepy.load_model(os.path.join(out, d, "config.scone"))
    print("wrote", out)


if __name__ == "__main__":
    main()
