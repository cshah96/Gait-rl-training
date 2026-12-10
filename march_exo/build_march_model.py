"""Build the H2190 human (90 muscles) + Project MARCH "March IX" hip-knee-ankle exo for SCONE/Hyfydy.

    .venv/bin/python march_exo/build_march_model.py                    # -> march_exo/model/H2190_march/

The URDF is read from the local clone of gitlab.com/project-march/march (GPL-3, not copied into this
repo); nothing in the clone is changed. Settings: march_exo/march_config.yaml. Steps:
  1. remove the mass-less frames (base_link, cameras, sole/heel/toe points) Hyfydy cannot load
  2. shorten thigh, shank and foot so that the exo joints sit at the human joints (leg adjustment)
  3. mirror / reduce the meshes to .obj
  4. scripts/exo_build_model.py: URDF -> Hyfydy, attach with spring-damper joints, check
  5. standing start pose, and <name>_standing: the same model with the human joints locked
"""
import argparse
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "link")]
from lowpoly import cluster, vertex_normals  # noqa: E402


def read_stl(path):
    b = open(path, "rb").read()
    if b.startswith(b"version https://git-lfs"):
        sys.exit(f"{path} is a Git LFS pointer, not a mesh: see march_exo/README.md")
    n = int.from_bytes(b[80:84], "little")
    dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    v = np.frombuffer(b, dt, n, 84)["v"].reshape(-1, 3).astype(float)
    return v, np.arange(3 * n).reshape(-1, 3)


def zmap(link, resize):
    """z -> z of the resized link: the stretch [z1, z0] (z1 < z0) loses `shorten` m, all below moves up."""
    s = resize.get(link.split("_", 1)[-1])
    if not s:
        return lambda z: z
    (z0, z1), d = s["between"], s["shorten"]
    return lambda z: np.interp(z, [z1 - 1, z1, z0, z0 + 1], [z1 + d - 1, z1 + d, z0, z0 + 1])


def write_obj(dst, v, f, rgb):
    n = vertex_normals(v, f)
    base = os.path.splitext(dst)[0]
    with open(dst, "w") as o:
        o.write(f"mtllib {os.path.basename(base)}.mtl\nusemtl m\n")
        o.write("".join("v %.5f %.5f %.5f\n" % tuple(p) for p in v))
        o.write("".join("vn %.4f %.4f %.4f\n" % tuple(p) for p in n))
        o.write("".join("f %d//%d %d//%d %d//%d\n" % (a, a, b, b, c, c) for a, b, c in f + 1))
    with open(base + ".mtl", "w") as o:
        o.write("newmtl m\nKa 0 0 0\nKd %g %g %g\nKs 0 0 0\nd 1\nNs 0\n" % tuple(rgb))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(HERE, "march_config.yaml")))
    ch = cfg["urdf_changes"]
    out = os.path.join(HERE, "model", cfg["name"])
    os.makedirs(out, exist_ok=True)
    tree = ET.parse(os.path.join(ROOT, cfg["source_urdf"]))
    robot = tree.getroot()

    # 1. mass-less frames
    empty = {l.get("name") for l in robot.findall("link") if l.find("inertial") is None}
    for e in list(robot):
        if e.tag == "transmission" or (e.tag == "link" and e.get("name") in empty):
            robot.remove(e)
        elif e.tag == "joint" and {e.find("parent").get("link"), e.find("child").get("link")} & empty:
            assert e.get("type") == "fixed"
            robot.remove(e)

    # 2 + 3. size, meshes
    for l in robot.findall("link"):
        name, fz, inert = l.get("name"), zmap(l.get("name"), ch["resize"]), l.find("inertial")
        o = inert.find("origin")
        x, y, z = (float(s) for s in o.get("xyz").split())
        o.set("xyz", f"{x} {y} {fz(z):.5f}")
        for c in l.findall("collision"):
            l.remove(c)
        mesh = l.find("visual/geometry/mesh")
        v, f = read_stl(os.path.join(HERE, "meshes", os.path.basename(mesh.get("filename"))))
        scale = np.array([float(s) for s in mesh.attrib.pop("scale").split()])
        cell = np.ptp(v, axis=0).max() / 300
        v, f, _ = cluster(v, f, np.zeros(len(f), int), cell)
        v = v * scale
        if np.prod(scale) < 0:
            f = f[:, ::-1]                       # mirrored: keep the faces pointing outwards
        v[:, 2] = fz(v[:, 2])
        dst = f"march_{name}.obj"
        write_obj(os.path.join(out, dst), v, f, ch["colors"].get(name.split("_", 1)[-1], [.8, .8, .8]))
        mesh.set("filename", dst)

    for j in robot.findall("joint"):
        n, lim, o = j.get("name"), j.find("limit"), j.find("origin")
        x, y, z = (float(s) for s in o.get("xyz").split())
        o.set("xyz", f"{x} {y} {zmap(j.find('parent').get('link'), ch['resize'])(z):.5f}")
        side, kind = n.split("_", 1)
        if kind in ch["passive_joints"]:
            lim.set("effort", "0")
        for k, val in ch.get("limits", {}).get(kind, {}).items():
            lim.set(k, str(val))
    cfg["urdf"] = os.path.join("march_exo", "model", cfg["name"], "march9_scone.urdf")
    tree.write(os.path.join(ROOT, cfg["urdf"]), xml_declaration=True, encoding="utf-8")

    # left/right interfaces from one definition (left side; y mirrored on the right)
    cfg["interfaces"] = [dict(it, name=it["name"] + s.lower(), link=s + "_" + it["link"], body=it["body"] + "_" + s.lower(),
                              point=[it["point"][0], it["point"][1] * (1 if s == "L" else -1), it["point"][2]])
                         if it.get("both_sides") else it
                         for it in cfg["interfaces"] for s in (("R", "L") if it.get("both_sides") else ("",))]
    used = os.path.join(out, "march_config_used.yaml")
    yaml.safe_dump(cfg, open(used, "w"), sort_keys=False)
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "exo_build_model.py"), "--config", used,
                    "--out", out], check=True, cwd=ROOT)
    # knee and ankle motors push against the segment above, not against the backpack
    mf = os.path.join(out, "exo_meta.yaml")
    meta = yaml.safe_load(open(mf))
    for mo in meta["motors"]:
        if "hip" not in mo["joint"]:
            mo["reaction"] = mo["parent"]
    yaml.safe_dump(meta, open(mf, "w"), sort_keys=False)
    standing(out, cfg["name"], cfg["standing"])


def standing(out, name, st):
    """Standing start pose (straight, leaning forward at the ankles so the centre of mass is above the
    feet) for the model, and a copy with every human joint locked in that pose (nothing holds it up
    but its own feet on the ground; the exo is free to move on its straps)."""
    lean = st["ankle_lean_deg"]
    open(os.path.join(out, "InitStateStanding.zml"), "w").write(
        "values {\n\tpelvis_tilt = %.6f\n\tpelvis_tx = 0\n\tpelvis_ty = %.4f\n" % (-np.radians(lean), st["pelvis_height"])
        + "".join("\tankle_angle_%s = %.6f\n" % (s, np.radians(lean)) for s in "rl") + "}\nvelocities {\n}\n")
    scone = os.path.join(out, name + ".scone")
    txt = re.sub(r"(state_init_file\s*=\s*)\S+", r"\g<1>InitStateStanding.zml", open(scone).read())
    open(scone, "w").write(txt)
    hfd = open(os.path.join(out, name + ".hfd")).read()
    for j in ["lumbar_joint"] + [f"{k}_{s}" for k in ("hip", "knee", "ankle") for s in "rl"]:
        z = lean if j.startswith("ankle") else 0
        lock = (f"limits {{ x = 0..0 y = 0..0 z = {z}..{z} }}\n\t\t\tlimit_stiffness = {st['lock_stiffness']}"
                "\n\t\t\tlimit_damping = 1")
        hfd, n = re.subn(rf"(\bname = {j}\n(?:(?!\}}\n\t\t?\}}).)*?)limits {{[^}}]*}}", lambda m: m.group(1) + lock, hfd, count=1, flags=re.S)
        assert n == 1, j
    open(os.path.join(out, name + "_standing.hfd"), "w").write(hfd)
    open(os.path.join(out, name + "_standing.scone"), "w").write(txt.replace(name + ".hfd", name + "_standing.hfd"))


if __name__ == "__main__":
    main()
