"""URDF -> Hyfydy (.hfd) conversion and attachment of an exoskeleton to a human model.

Hyfydy has no URDF importer, so this module does the conversion:

* URDF frames are ROS (x forward, y left, z up); Hyfydy/SCONE uses x forward, y up, z right.
  A vector converts as v_hfd = M v_urdf, a rotation as R_hfd = M R_urdf M^T.
* A Hyfydy body frame is its centre of mass, aligned with the principal axes of inertia, so the
  URDF <inertial> frame becomes the body frame (rotated to principal axes if the inertia is not
  diagonal); joints and meshes are expressed relative to it.
* revolute / continuous -> joint with one free rotation about the URDF axis (joint frame z = axis);
  fixed -> joint with all rotations locked; others are not supported.
* <visual> box / cylinder / sphere -> SCONE mesh shapes, <mesh filename> -> SCONE mesh file
  (display only, no contact; the file must sit next to the .hfd).
* revolute joints with effort > 0 are the exo motors (max torque = effort). They are driven from
  Python as an ideal torque source: equal and opposite moments about the hinge axis on the child
  (rotor side) and the exo root link (stator mounted on the frame; applying the reaction to the
  small housing body instead made its passive bearing carry the motor torque, which needs a very
  stiff bearing = 50-100x slower simulation), Body.set_external_moment, every control step
  (scone_exo/env.py). This needs `enable_external_forces = 1` in the .scone ModelHyfydy block.
  (A Hyfydy joint_motor is not used: Joint.add_motor_torque has no effect in sconepy 2.x/Hyfydy 1.13,
  only a torque_offset written in the file does.)

Physical human-exo contact is modelled as compliant joints between an exo link and a human body
(spring-damper bushings, `interfaces` in exo_config.yaml): the waist belt is a stiff weld, the
thigh cuffs are translational springs with free rotation, so the hip can still ab/adduct and
rotate. Hyfydy reports their force as Joint.reaction_force (the human-exo interaction force).
Contact *geometry* is deliberately not used for this: Hyfydy contacts only push (straps also
pull), and body-body collision detection is slow (manual: enable_collision_between_objects).
"""
import math
import xml.etree.ElementTree as ET

import numpy as np

M = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])   # URDF (ROS) -> Hyfydy axes


# ----------------------------------------------------------------------------- math helpers
def rpy_matrix(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx                       # URDF convention: fixed-axis roll, pitch, yaw


def to_hfd_rot(r_urdf):
    return M @ r_urdf @ M.T


def quat_from_matrix(r):
    """(w, x, y, z) of a proper rotation matrix."""
    t = np.trace(r)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k]) * 2
        q = [0.0] * 4
        q[0] = (r[k, j] - r[j, k]) / s
        q[i + 1] = 0.25 * s
        q[j + 1] = (r[j, i] + r[i, j]) / s
        q[k + 1] = (r[k, i] + r[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def frame_with_z(axis):
    """A rotation matrix whose z column is `axis` (unit)."""
    z = np.asarray(axis, float) / np.linalg.norm(axis)
    helper = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(helper, z)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def fmt_v(v):
    return "{ x = %.6g y = %.6g z = %.6g }" % tuple(float(a) for a in v)


def fmt_q(r):
    q = quat_from_matrix(r)
    if np.allclose(q, [1, 0, 0, 0], atol=1e-9):
        return None
    return "{ w = %.8g x = %.8g y = %.8g z = %.8g }" % tuple(q)


# ----------------------------------------------------------------------------- URDF parsing
def _xyz_rpy(el):
    if el is None:
        return np.zeros(3), np.zeros(3)
    xyz = np.array([float(a) for a in el.get("xyz", "0 0 0").split()])
    rpy = np.array([float(a) for a in el.get("rpy", "0 0 0").split()])
    return xyz, rpy


def parse_urdf(path):
    root = ET.parse(path).getroot()
    links, joints = {}, {}
    for l in root.findall("link"):
        inert = l.find("inertial")
        if inert is None:
            raise ValueError(f"link {l.get('name')} has no <inertial> (Hyfydy bodies need mass)")
        xyz, rpy = _xyz_rpy(inert.find("origin"))
        i = inert.find("inertia").attrib
        tensor = np.array([[float(i["ixx"]), float(i.get("ixy", 0)), float(i.get("ixz", 0))],
                           [float(i.get("ixy", 0)), float(i["iyy"]), float(i.get("iyz", 0))],
                           [float(i.get("ixz", 0)), float(i.get("iyz", 0)), float(i["izz"])]])
        visuals = []
        for v in l.findall("visual"):
            vx, vr = _xyz_rpy(v.find("origin"))
            g = v.find("geometry")[0]
            col = v.find("material/color")
            rgba = [float(a) for a in col.get("rgba").split()] if col is not None else [0.7, 0.7, 0.7, 1]
            visuals.append(dict(xyz=vx, rpy=vr, type=g.tag, attrib=dict(g.attrib), rgba=rgba))
        links[l.get("name")] = dict(mass=float(inert.find("mass").get("value")), com=xyz, com_rpy=rpy,
                                    inertia=tensor, visuals=visuals)
    for j in root.findall("joint"):
        xyz, rpy = _xyz_rpy(j.find("origin"))
        ax = j.find("axis")
        lim = j.find("limit")
        joints[j.get("name")] = dict(
            type=j.get("type"), parent=j.find("parent").get("link"), child=j.find("child").get("link"),
            xyz=xyz, rpy=rpy,
            axis=np.array([float(a) for a in ax.get("xyz").split()]) if ax is not None else np.array([1.0, 0, 0]),
            lower=float(lim.get("lower", 0)) if lim is not None else None,
            upper=float(lim.get("upper", 0)) if lim is not None else None,
            effort=float(lim.get("effort", 0)) if lim is not None else 0.0)
    children = {j["child"] for j in joints.values()}
    roots = [n for n in links if n not in children]
    if len(roots) != 1:
        raise ValueError(f"URDF must have exactly one root link, found {roots}")
    return dict(name=root.get("name"), links=links, joints=joints, root=roots[0])


def link_poses(urdf):
    """World pose (in URDF coordinates, root at the origin) of every link frame at zero joint angles."""
    poses = {urdf["root"]: (np.zeros(3), np.eye(3))}
    pending = list(urdf["joints"].values())
    while pending:
        progressed = False
        for j in list(pending):
            if j["parent"] in poses:
                p, r = poses[j["parent"]]
                poses[j["child"]] = (p + r @ j["xyz"], r @ rpy_matrix(j["rpy"]))
                pending.remove(j)
                progressed = True
        if not progressed:
            raise ValueError("URDF joint tree is not connected")
    return poses


# ----------------------------------------------------------------------------- conversion
class ExoModel:
    """The exo placed in the human's world frame (Hyfydy axes), at the human model's zero pose."""

    def __init__(self, urdf_path, base_pos, base_rot, min_inertia=0.0, principal_axes=True):
        self.urdf = parse_urdf(urdf_path)
        self.base_pos, self.base_rot = np.asarray(base_pos, float), np.asarray(base_rot, float)
        self.frames = {}      # link frame, world, Hyfydy axes
        self.bodies = {}      # link -> dict(pos, rot, mass, inertia_diag)  (COM / principal frame)
        for name, (pu, ru) in link_poses(self.urdf).items():
            p = self.base_pos + self.base_rot @ (M @ pu)
            r = self.base_rot @ to_hfd_rot(ru)
            self.frames[name] = (p, r)
            L = self.urdf["links"][name]
            r_in = r @ to_hfd_rot(rpy_matrix(L["com_rpy"]))
            inertia = M @ L["inertia"] @ M.T                     # in the (Hyfydy-axes) inertial frame
            w, v = np.linalg.eigh(inertia)
            if np.allclose(inertia, np.diag(np.diag(inertia)), atol=1e-12):
                diag, rb = np.diag(inertia), r_in
            elif not principal_axes:
                # keep the body frame = URDF inertial frame and drop the products of inertia: Hyfydy
                # pin joints misbehave when a body frame is rotated away from the joint frames
                # (found with the IHMC Link URDF, link/README.md); the dropped terms are reported
                off = np.abs(inertia - np.diag(np.diag(inertia))).max() / np.diag(inertia).max()
                print(f"  {name}: products of inertia dropped (largest {100 * off:.1f} % of the largest moment)")
                diag, rb = np.diag(inertia), r_in
            else:                                                # rotate to principal axes
                if np.linalg.det(v) < 0:
                    v[:, 2] *= -1
                diag, rb = w, r_in @ v
            # light exo parts with tiny inertia force Hyfydy's integrator into tiny steps (100x slower);
            # min_inertia clamps the principal moments (documented trade-off, exo_config.yaml)
            diag = np.maximum(diag, min_inertia)
            self.bodies[name] = dict(pos=p + r @ (M @ L["com"]), rot=rb, mass=L["mass"], inertia=diag)

    def point_world(self, link, point_urdf):
        p, r = self.frames[link]
        return p + r @ (M @ np.asarray(point_urdf, float))

    # ---- hfd text --------------------------------------------------------
    def body_blocks(self):
        out = []
        for name, b in self.bodies.items():
            lines = ["\tbody {", f"\t\tname = {name}", f"\t\tmass = {b['mass']:.6g}",
                     f"\t\tinertia {fmt_v(b['inertia'])}", f"\t\tpos {fmt_v(b['pos'])}"]
            q = fmt_q(b["rot"])
            if q:
                lines.append(f"\t\tori {q}")
            lp, lr = self.frames[name]
            for v in self.urdf["links"][name]["visuals"]:
                vp = lp + lr @ (M @ v["xyz"])
                vr = lr @ to_hfd_rot(rpy_matrix(v["rpy"]))
                pos_b = b["rot"].T @ (vp - b["pos"])
                rot_b = b["rot"].T @ vr
                a = v["attrib"]
                if v["type"] == "box":
                    dx, dy, dz = (float(s) for s in a["size"].split())
                    shape = f"type = box dim = [ {dx:.4g} {dz:.4g} {dy:.4g} ]"   # urdf z -> hfd y
                elif v["type"] == "cylinder":
                    shape = f"type = cylinder radius = {float(a['radius']):.4g} height = {float(a['length']):.4g}"
                elif v["type"] == "sphere":
                    shape = f"type = sphere radius = {float(a['radius']):.4g}"
                elif v["type"] == "mesh":
                    # mesh file (.obj/.stl/.vtp, found next to the .hfd); its vertices are in URDF
                    # axes, so the mesh orientation includes the URDF -> Hyfydy axis change M
                    if a.get("scale") and not np.allclose([float(s) for s in a["scale"].split()], 1):
                        print(f"  (mesh scale {a['scale']} of {name} ignored)")
                    qv = fmt_q(rot_b @ M)
                    lines.append(f"\t\tmesh {{ file = {a['filename'].split('/')[-1]} pos {fmt_v(pos_b)}"
                                 + (f" ori {qv}" if qv else "") + " }")
                    continue
                else:
                    print(f"  (visual '{v['type']}' of {name} skipped: only box/cylinder/sphere are converted)")
                    continue
                qv = fmt_q(rot_b)
                lines.append(f"\t\tmesh {{ shape {{ {shape} }} pos {fmt_v(pos_b)}"
                             + (f" ori {qv}" if qv else "")
                             + " color [ %.3g %.3g %.3g %.3g ] }" % tuple(v["rgba"]))
            lines.append("\t}")
            out.append("\n".join(lines))
        return out

    def joint_blocks(self, passive, actuated):
        out, motors = [], []
        for jn, j in self.urdf["joints"].items():
            P, C = self.bodies[j["parent"]], self.bodies[j["child"]]
            pp, pr = self.frames[j["parent"]]
            w = pp + pr @ (M @ j["xyz"])                                       # joint origin, world
            rj = pr @ to_hfd_rot(rpy_matrix(j["rpy"]))
            common = [f"\t\tname = {jn}", f"\t\tparent = {j['parent']}", f"\t\tchild = {j['child']}",
                      f"\t\tpos_in_parent {fmt_v(P['rot'].T @ (w - P['pos']))}",
                      f"\t\tpos_in_child {fmt_v(C['rot'].T @ (w - C['pos']))}"]
            if j["type"] in ("revolute", "continuous"):
                axis_w = rj @ (M @ j["axis"])
                fz = frame_with_z(axis_w)       # pin_joint rotates about z of its joint frame
                if j["type"] == "revolute":
                    lo, hi = math.degrees(j["lower"]), math.degrees(j["upper"])
                else:
                    lo, hi = -180.0, 180.0
                lines = ["\tpin_joint {"] + common
                for key, rb in (("ori_in_parent", P["rot"]), ("ori_in_child", C["rot"])):
                    q = fmt_q(rb.T @ fz)
                    lines.append(f"\t\t{key} {q or '{ w = 1 x = 0 y = 0 z = 0 }'}")
                opts = actuated if j["effort"] > 0 else passive
                lines += [f"\t\tlimits = {lo:.4g}..{hi:.4g}",
                          f"\t\tlimit_stiffness = {opts['limit_stiffness']}",
                          f"\t\tlimit_damping = {opts['limit_damping']}",
                          ] + ([f"\t\trotational_constraint_stiffness = {opts['rotational_constraint_stiffness']}",
                                f"\t\trotational_constraint_damping = {opts.get('rotational_constraint_damping', 1)}"]
                               if opts.get("rotational_constraint_stiffness") else []) + ["\t}"]
                out.append("\n".join(lines))
                if j["effort"] > 0:
                    motors.append(dict(joint=jn, parent=j["parent"], child=j["child"], reaction=self.urdf["root"],
                                       max_torque=j["effort"], axis_world=axis_w,
                                       axis_in_parent=P["rot"].T @ axis_w,
                                       rest_rel=P["rot"].T @ C["rot"]))   # child in parent frame, zero angle
            elif j["type"] == "fixed":
                ref = fmt_q(P["rot"].T @ C["rot"])
                out.append("\n".join(["\tjoint {"] + common + ([f"\t\tref_ori {ref}"] if ref else [])
                                     + ["\t\tlimits { x = 0..0 y = 0..0 z = 0..0 }", "\t}"]))
            else:
                raise ValueError(f"joint {jn}: type '{j['type']}' not supported (revolute/continuous/fixed)")
        return out, motors

    def interface_blocks(self, interfaces, human_bodies, body_scale=None):
        """human_bodies: name -> (com_pos, rot) of the human at its zero pose (as loaded, i.e. scaled).
        body_scale: name -> [sx, sy, sz] of the .scone's BodyModifiers. SCONE scales pos_in_parent of
        every joint on a modified body when it loads the model, so the anchor is written unscaled."""
        out = []
        for it in interfaces:
            hp, hr = human_bodies[it["body"]]
            E = self.bodies[it["link"]]
            w = self.point_world(it["link"], it["point"])
            s = np.asarray((body_scale or {}).get(it["body"], [1.0, 1.0, 1.0]), float)
            lines = ["\tjoint {", f"\t\tname = {it['name']}", f"\t\tparent = {it['body']}", f"\t\tchild = {it['link']}",
                     f"\t\tpos_in_parent {fmt_v(hr.T @ (w - hp) / s)}",
                     f"\t\tpos_in_child {fmt_v(E['rot'].T @ (w - E['pos']))}"]
            ref = fmt_q(hr.T @ E["rot"])
            if ref:
                lines.append(f"\t\tref_ori {ref}")
            lines += [f"\t\tstiffness = {it['stiffness']}", f"\t\tdamping = {it.get('damping', 1)}"]
            if it["type"] == "weld":
                lines += ["\t\tlimits { x = 0..0 y = 0..0 z = 0..0 }",
                          f"\t\tlimit_stiffness = {it['rot_stiffness']}",
                          f"\t\tlimit_damping = {it.get('rot_damping', 1)}"]
            elif it["type"] != "ball":
                raise ValueError(f"interface {it['name']}: type must be weld or ball")
            lines.append("\t}")
            out.append("\n".join(lines))
        return out

    @property
    def total_mass(self):
        return sum(b["mass"] for b in self.bodies.values())
