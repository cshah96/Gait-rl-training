"""Build a human + hip-exoskeleton SCONE/Hyfydy model from a URDF.

    python scripts/exo_build_model.py                              # scone_exo/exo_config.yaml
    python scripts/exo_build_model.py --config my_exo.yaml --out data/exo/MyModel

Steps:
  1. load the human model (.scone) in sconepy and read its zero pose (all dofs 0)
  2. convert the exo URDF to Hyfydy bodies / pin joints / motors (scone_exo/urdf_hfd.py) and place
     its root link on the human (default: midpoint of the hip-joint centres, pelvis orientation)
  3. add the human-exo interfaces (belt weld + thigh cuffs) as compliant joints
  4. write <out>/<name>.hfd (human model + exo), <name>.scone and the included .zml files
  5. load the result in sconepy and check it (bodies, motors, interface forces after 0.2 s)

The output folder can be opened in SCONE Studio (File > Open <name>.scone).
"""
import argparse
import os
import re
import shutil
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scone_exo.urdf_hfd import ExoModel  # noqa: E402


def quat_matrix(q):
    w, x, y, z = q.w, q.x, q.y, q.z
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def resolve_scone(path):
    if path.startswith("sconegym:"):
        import sconegym
        return os.path.join(os.path.dirname(sconegym.__file__), path.split(":", 1)[1])
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def load_sconepy():
    from sconetools import sconepy
    sconepy.set_log_level(3)
    return sconepy


def human_zero_pose(sconepy, scone_file):
    m = sconepy.load_model(scone_file)
    m.set_dof_positions(np.zeros(len(m.dofs())))
    m.init_state_from_dofs()
    bodies = {b.name(): (np.array(b.com_pos().array()), quat_matrix(b.orientation())) for b in m.bodies()}
    joints = {j.name(): np.array(j.pos().array()) for j in m.joints()}
    return bodies, joints


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(ROOT, "scone_exo", "exo_config.yaml"))
    ap.add_argument("--out", default=None, help="output folder (default data/exo/<name>)")
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    name = cfg["name"]
    out = a.out or os.path.join(ROOT, "data", "exo", name)
    os.makedirs(out, exist_ok=True)

    human_scone = resolve_scone(cfg["human_scone"])
    src_dir = os.path.dirname(human_scone)
    scone_txt = open(human_scone).read()
    hfd_name = re.search(r"model_file\s*=\s*(\S+)", scone_txt).group(1)
    human_hfd = open(os.path.join(src_dir, hfd_name)).read()

    sconepy = load_sconepy()
    hb, hj = human_zero_pose(sconepy, human_scone)

    # ---- place the exo root ------------------------------------------------
    r = cfg["root"]
    p_body, r_body = hb[r["body"]]
    if r["origin"] == "hip_midpoint":
        origin = np.mean([hj[n] for n in r["hip_joints"]], axis=0)
    else:
        origin = p_body + r_body @ np.asarray(r["origin"], float)
    if r.get("align_joints"):
        # place the root so the midpoint of these URDF joints (e.g. the two hip flexion motors) sits at
        # `origin` (e.g. the human hip midpoint), instead of the root link frame itself
        from scone_exo.urdf_hfd import M, link_poses, parse_urdf
        u = parse_urdf(os.path.join(ROOT, cfg["urdf"]) if not os.path.isabs(cfg["urdf"]) else cfg["urdf"])
        poses = link_poses(u)
        mid = np.mean([poses[u["joints"][j]["child"]][0] for j in r["align_joints"]], axis=0)
        origin = origin - r_body @ (M @ mid)
    exo = ExoModel(os.path.join(ROOT, cfg["urdf"]) if not os.path.isabs(cfg["urdf"]) else cfg["urdf"],
                   origin, r_body, min_inertia=float(cfg.get("min_inertia", 0.0)),
                   principal_axes=bool(cfg.get("principal_axes", True)))

    # sanity: actuated hinge axes should pass through the human hip centres
    print(f"exo '{exo.urdf['name']}': {len(exo.bodies)} bodies, {exo.total_mass:.2f} kg, root at "
          f"{np.round(origin, 4)} on {r['body']}")
    bodies_txt = exo.body_blocks()
    joints_txt, motors = exo.joint_blocks(cfg["passive_joint"], cfg["actuated_joint"])
    for mo in motors:
        j = exo.urdf["joints"][mo["joint"]]
        pp, pr = exo.frames[j["parent"]]
        from scone_exo.urdf_hfd import M
        w = pp + pr @ (M @ j["xyz"])
        hips = [hj[n] for n in r["hip_joints"]]
        hip = min(hips, key=lambda h: np.linalg.norm(h - w))
        d = (hip - w) - np.dot(hip - w, mo["axis_world"]) * mo["axis_world"]   # distance hip centre -> axis
        print(f"  motor {mo['joint']}: max {mo['max_torque']} N.m, axis {np.round(mo['axis_world'], 3)}, "
              f"hip centre {1000 * np.linalg.norm(d):.1f} mm from the axis")
    # BodyModifiers of a scaled human model (data/mimic/<subject>): SCONE scales joint anchors on these
    # bodies at load time, so the interface anchors are written unscaled (scone_exo/urdf_hfd.py)
    body_scale = {}
    for inc, sc in re.findall(r'BodyModifier\s*{\s*include\s*=\s*"([^"]+)"\s*scale\s*=\s*\[([^\]]+)\]', scone_txt):
        for b in inc.split(";"):
            body_scale[b.strip()] = [float(x) for x in sc.split()]
    if body_scale:
        print(f"  BodyModifier scales: {body_scale}")
    iface_txt = exo.interface_blocks(cfg["interfaces"], hb, body_scale)

    block = ["", "\t# ===== exoskeleton: generated by scripts/exo_build_model.py from "
             f"{os.path.relpath(cfg['urdf'])} (do not edit, rebuild instead) ====="]
    block += bodies_txt + joints_txt + ["\t# --- human-exo interfaces (compliant joints) ---"] + iface_txt
    block.append("\t# ===== end exoskeleton =====")
    i_end = human_hfd.rstrip().rfind("}")
    hfd = human_hfd[:i_end].rstrip() + "\n" + "\n".join(block) + "\n}\n"
    hfd_out = f"{name}.hfd"
    open(os.path.join(out, hfd_out), "w").write(hfd)

    # ---- .scone + included files -----------------------------------------
    scone_out = re.sub(r"(model_file\s*=\s*)\S+", r"\g<1>" + hfd_out, scone_txt, count=1)
    if "enable_external_forces" not in scone_out:      # exo motor torques are external moment pairs
        scone_out = re.sub(r"(ModelHyfydy\s*{\n)", r"\g<1>\tenable_external_forces = 1\t# exo motors (scone_exo/env.py)\n",
                           scone_out, count=1)
    scone_out = scone_out.replace("# Model used in simulation",
                                  f"# Human + hip exoskeleton, generated by scripts/exo_build_model.py ({os.path.basename(a.config)})", 1)
    open(os.path.join(out, f"{name}.scone"), "w").write(scone_out)
    for inc in re.findall(r"(?:state_init_file\s*=\s*|<<\s*)([\w.\-]+\.zml)", scone_txt):
        shutil.copy(os.path.join(src_dir, inc), out)
    meta = dict(name=name, human_scone=human_scone, urdf=cfg["urdf"],
                motors=[dict(joint=m["joint"], parent=m["parent"], child=m["child"], reaction=m["reaction"],
                             max_torque=float(m["max_torque"]),
                             axis_in_parent=[round(float(x), 9) for x in m["axis_in_parent"]],
                             rest_rel=[[round(float(x), 9) for x in row] for row in m["rest_rel"]]) for m in motors],
                interfaces=[it["name"] for it in cfg["interfaces"]],
                exo_bodies=list(exo.bodies), exo_mass=round(exo.total_mass, 3))
    yaml.safe_dump(meta, open(os.path.join(out, "exo_meta.yaml"), "w"), sort_keys=False)
    print(f"wrote {out}/{name}.scone, {hfd_out}, exo_meta.yaml")

    if re.search(r"ModelModifier\s*{[^}]*\bmass\s*=", scone_out):
        calibrate_masses(sconepy, human_scone, os.path.join(out, f"{name}.scone"), os.path.join(out, hfd_out),
                         {b: exo.bodies[b]["mass"] for b in exo.bodies})

    if not a.no_check:
        check(sconepy, os.path.join(out, f"{name}.scone"), meta)


def calibrate_masses(sconepy, human_scone, scone_file, hfd_file, exo_masses, iters=6):
    """Scaled human models (e.g. data/mimic/<subject>) set `ModelModifier { mass = ... }`, which rescales
    EVERY body, exo included, and the exo bodies also pick up the scaling of the body they are placed on
    (include/exclude are ignored). Adjust the exo masses written in the .hfd and the ModelModifier target
    until the loaded model has the human's own body masses plus the URDF exo masses."""
    def masses(f):
        m = sconepy.load_model(f)              # keep a reference: bodies() of a freed model segfaults
        return {b.name(): b.mass() for b in m.bodies()}

    human = {k: v for k, v in masses(human_scone).items() if v > 0}
    target = dict(human, **exo_masses)
    hfd_in = dict(exo_masses)
    for it in range(iters + 1):
        got = masses(scone_file)
        err = max(abs(got[b] - target[b]) for b in target)
        h, e = sum(got[b] for b in human), sum(got[b] for b in exo_masses)
        print(f"  mass calibration {it}: human {h:.3f} kg (target {sum(human.values()):.3f}), "
              f"exo {e:.3f} kg (target {sum(exo_masses.values()):.3f}), max body error {err * 1000:.1f} g")
        if err < 1e-3 or it == iters:
            break
        hfd_txt = open(hfd_file).read()
        for b in exo_masses:
            hfd_in[b] *= target[b] / got[b]
            hfd_txt = re.sub(rf"(name = {b}\n\t\tmass = )\S+", rf"\g<1>{hfd_in[b]:.6g}", hfd_txt)
        open(hfd_file, "w").write(hfd_txt)
        total = sum(target.values())
        sc = open(scone_file).read()
        sc = re.sub(r"(ModelModifier\s*{[^}]*\bmass\s*=\s*)[\d.]+", rf"\g<1>{total:.4f}", sc)
        open(scone_file, "w").write(sc)
    if err > 0.01:
        raise RuntimeError(f"mass calibration did not converge (max body error {err:.3f} kg)")


def check(sconepy, scone_file, meta):
    m = sconepy.load_model(scone_file)
    names = [b.name() for b in m.bodies()]
    missing = [b for b in meta["exo_bodies"] if b not in names]
    assert not missing, f"exo bodies missing in the loaded model: {missing}"
    print(f"loaded: {len(names)} bodies, {len(m.joints())} joints, {len(m.actuators())} actuators (muscles), "
          f"{len(m.dofs())} dofs, total mass {sum(b.mass() for b in m.bodies()):.2f} kg")
    for mo in meta["motors"]:
        assert m.find_joint(mo["joint"]) is not None, f"exo joint {mo['joint']} missing"
    m.set_actuator_inputs(np.full(len(m.actuators()), 0.05))
    for t in (0.0, 0.05, 0.2):
        m.advance_simulation_to(t)
        f = {n: np.linalg.norm(m.find_joint(n).reaction_force().array()) for n in meta["interfaces"]}
        print(f"  t={t:.2f}s  interface forces [N]: " + ", ".join(f"{k} {v:.1f}" for k, v in f.items()))


if __name__ == "__main__":
    main()
