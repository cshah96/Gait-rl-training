"""Build the H2190 human + IHMC Link hip exo model for SCONE (Hyfydy).

    .venv/bin/python link/build_link_model.py            # -> link/model/H2190_link/H2190_link.scone
    .venv/bin/python link/build_link_model.py --frame-mass 2   # lighter frame (viewing only, see README)

Steps (settings in link/link_config.yaml):
  1. low-poly copies of the Link CAD meshes (link/meshes, 135 MB of .obj) -> link/model/H2190_link/
     link_*.obj (+ .mtl colours), ~1 MB each (link/lowpoly.py)
  2. a SCONE-ready copy of the URDF -> link/model/LinkV1-H_scone.urdf:
       * fixed joints merged (thigh bar + cuff lumped into the hip_y link, inertia combined exactly)
       * ab/adduction joints passive, flexion joints = motors (max torque, + = flexion)
       * mesh paths -> the low-poly files
  3. scripts/exo_build_model.py with this config: exo on the human (flexion axes through the hip
     centres), belt + thigh cuffs as spring-dampers, sconepy load check.
The original URDF and meshes in link/urdf, link/meshes are not changed.
"""
import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from lowpoly import lowpoly  # noqa: E402
from scone_exo.urdf_hfd import rpy_matrix  # noqa: E402


def matrix_rpy(r):
    """URDF roll-pitch-yaw of a rotation matrix (inverse of rpy_matrix)."""
    p = math.asin(-max(-1.0, min(1.0, r[2, 0])))
    if abs(math.cos(p)) > 1e-9:
        return math.atan2(r[2, 1], r[2, 2]), p, math.atan2(r[1, 0], r[0, 0])
    return math.atan2(-r[1, 2], r[1, 1]), p, 0.0


def origin_of(el):
    o = el.find("origin")
    xyz = np.array([float(a) for a in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
    rpy = [float(a) for a in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
    return xyz, rpy_matrix(rpy)


def set_origin(el, xyz, rot):
    o = el.find("origin")
    if o is None:
        o = ET.SubElement(el, "origin")
    o.set("xyz", " ".join(f"{v:.8g}" for v in xyz))
    o.set("rpy", " ".join(f"{v:.8g}" for v in matrix_rpy(rot)))


def inertia_of(link):
    i = link.find("inertial")
    xyz, rot = origin_of(i)
    a = i.find("inertia").attrib
    t = np.array([[float(a["ixx"]), float(a.get("ixy", 0)), float(a.get("ixz", 0))],
                  [float(a.get("ixy", 0)), float(a["iyy"]), float(a.get("iyz", 0))],
                  [float(a.get("ixz", 0)), float(a.get("iyz", 0)), float(a["izz"])]])
    return float(i.find("mass").get("value")), xyz, rot @ t @ rot.T        # tensor in the link frame


def merge_fixed(robot):
    """Lump every fixed-joint child link into its parent (mass, COM, inertia, visuals)."""
    while True:
        fixed = [j for j in robot.findall("joint") if j.get("type") == "fixed"]
        if not fixed:
            return
        j = fixed[0]
        pname, cname = j.find("parent").get("link"), j.find("child").get("link")
        links = {l.get("name"): l for l in robot.findall("link")}
        P, C = links[pname], links[cname]
        jp, jr = origin_of(j)                                  # child frame in the parent frame
        m1, c1, i1 = inertia_of(P)
        m2, c2l, i2l = inertia_of(C)
        c2, i2 = jp + jr @ c2l, jr @ i2l @ jr.T
        m = m1 + m2
        c = (m1 * c1 + m2 * c2) / m
        steiner = lambda mm, d: mm * (np.dot(d, d) * np.eye(3) - np.outer(d, d))  # noqa: E731
        I = i1 + steiner(m1, c1 - c) + i2 + steiner(m2, c2 - c)
        inert = P.find("inertial")
        inert.find("mass").set("value", f"{m:.8g}")
        set_origin(inert, c, np.eye(3))
        ii = inert.find("inertia")
        for k, (r, s) in {"ixx": (0, 0), "iyy": (1, 1), "izz": (2, 2), "ixy": (0, 1), "ixz": (0, 2), "iyz": (1, 2)}.items():
            ii.set(k, f"{I[r, s]:.8g}")
        for v in C.findall("visual"):
            vp, vr = origin_of(v)
            set_origin(v, jp + jr @ vp, jr @ vr)
            P.append(v)
        for jj in robot.findall("joint"):                     # grand-children now hang on the parent
            if jj.find("parent").get("link") == cname:
                op, orr = origin_of(jj)
                set_origin(jj, jp + jr @ op, jr @ orr)
                jj.find("parent").set("link", pname)
        robot.remove(j)
        robot.remove(C)
        print(f"  merged {cname} into {pname} ({m2:.3f} kg)")


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame-mass", type=float, default=None,
                    help="replace the c_hip_f (frame + fake batteries, 6.89 kg) mass [kg]; separate model folder")
    a = ap.parse_args()
    cfg_file = os.path.join(HERE, "link_config.yaml")
    cfg = yaml.safe_load(open(cfg_file))
    ch = cfg["urdf_changes"]
    if a.frame_mass is not None:                       # variant: own name, URDF and config copy
        tag = f"_frame{a.frame_mass:g}kg"
        cfg["name"] += tag
        cfg["urdf"] = cfg["urdf"].replace(".urdf", f"{tag}.urdf")
    out = os.path.join(HERE, "model", cfg["name"])
    os.makedirs(out, exist_ok=True)
    src = os.path.join(ROOT, cfg["source_urdf"])
    tree = ET.parse(src)
    robot = tree.getroot()

    # 1. low-poly meshes
    print("low-poly meshes:")
    for v in robot.iter("visual"):
        mesh = v.find("geometry/mesh")
        if mesh is None:
            continue
        rel = mesh.get("filename").replace("package://link_description/", "")
        part = os.path.splitext(os.path.basename(rel))[0]
        dst = os.path.join(out, f"link_{part}.obj")
        if not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(os.path.join(HERE, rel)):
            mf = ch["mesh_max_faces"].get(part, ch["mesh_max_faces"]["default"])
            n0, n1, cell = lowpoly(os.path.join(HERE, rel), dst, mf)
            print(f"  {rel}: {n0} -> {n1} triangles (grid {cell * 1000:.1f} mm)")
        mesh.set("filename", os.path.basename(dst))

    # 2. SCONE-ready URDF
    print("URDF changes:")
    if ch.get("merge_fixed_joints"):
        merge_fixed(robot)
    if a.frame_mass is not None:
        for l in robot.findall("link"):
            if l.get("name") == cfg["root"]["link"]:
                mm = l.find("inertial/mass")
                print(f"  {l.get('name')}: mass {mm.get('value')} -> {a.frame_mass:g} kg (inertia unchanged)")
                mm.set("value", f"{a.frame_mass:g}")
    for j in robot.findall("joint"):
        n, lim = j.get("name"), j.find("limit")
        if n in ch.get("passive_joints", []):
            lim.set("effort", "0")
            print(f"  {n}: passive")
        elif n in ch.get("motors", {}):
            mo = ch["motors"][n]
            lim.set("effort", str(mo["max_torque"]))
            if mo.get("flip_axis"):
                ax = j.find("axis")
                ax.set("xyz", " ".join(f"{-float(a) + 0.0:g}" for a in ax.get("xyz").split()))
                lo, hi = float(lim.get("lower")), float(lim.get("upper"))
                lim.set("lower", f"{-hi:g}")
                lim.set("upper", f"{-lo:g}")
            print(f"  {n}: motor +/-{mo['max_torque']} N.m, axis {j.find('axis').get('xyz')}, "
                  f"limits {lim.get('lower')}..{lim.get('upper')} rad")
        elif j.get("type") == "revolute":
            lim.set("effort", "0")
            print(f"  {n}: passive (not listed)")
    for g in list(robot):                                      # gazebo sensor blocks: not used
        if g.tag == "gazebo":
            robot.remove(g)
    urdf_out = os.path.join(ROOT, cfg["urdf"])
    tree.write(urdf_out, xml_declaration=True, encoding="utf-8")
    print(f"wrote {os.path.relpath(urdf_out, ROOT)}")

    # 3. human + exo model (the config as used is saved next to the model)
    used = os.path.join(out, "link_config_used.yaml")
    yaml.safe_dump(cfg, open(used, "w"), sort_keys=False)
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "exo_build_model.py"),
                    "--config", used, "--out", out], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
