"""Make light-weight copies of the Link CAD meshes for SCONE Studio (numpy only, no extra packages).

The Onshape .obj exports are ~400k triangles each (135 MB in total); SCONE Studio renders them, but
slowly. This reduces each mesh by vertex clustering: vertices are snapped to a 3-D grid, merged per
grid cell (mean position), and triangles that collapse are dropped. The grid size is chosen per mesh
to stay under `max_faces`. Materials (usemtl groups, colours in the .mtl) are kept.

    python link/lowpoly.py in.obj out.obj [--max-faces 20000]
"""
import argparse
import os
import shutil

import numpy as np


def read_obj(path):
    verts, faces, mats, mtllib = [], [], [], None
    cur = 0
    names = []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                verts.append(line.split()[1:4])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) for t in line.split()[1:]]
                for k in range(1, len(idx) - 1):           # fan-triangulate polygons
                    faces.append((idx[0], idx[k], idx[k + 1]))
                    mats.append(cur)
            elif line.startswith("usemtl"):
                n = line.split(None, 1)[1].strip()
                if n not in names:
                    names.append(n)
                cur = names.index(n)
            elif line.startswith("mtllib"):
                mtllib = line.split(None, 1)[1].strip()
    v = np.array(verts, float)
    fa = np.array(faces, np.int64)
    fa = np.where(fa > 0, fa - 1, fa + len(v))              # obj indices: 1-based or negative
    return v, fa, np.array(mats, np.int64), names, mtllib


def cluster(v, f, m, cell):
    key = np.floor((v - v.min(0)) / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    n = inv.max() + 1
    nv = np.zeros((n, 3))
    np.add.at(nv, inv, v)
    nv /= np.bincount(inv, minlength=n)[:, None]
    nf = inv[f]
    ok = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
    nf, nm = nf[ok], m[ok]
    # drop duplicate triangles (same vertex set)
    _, keep = np.unique(np.sort(nf, axis=1), axis=0, return_index=True)
    keep = np.sort(keep)
    return nv, nf[keep], nm[keep]


def vertex_normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def lowpoly(src, dst, max_faces=20000):
    v, f, m, names, mtllib = read_obj(src)
    size = np.ptp(v, axis=0).max()
    cell = size / 400
    while True:
        nv, nf, nm = cluster(v, f, m, cell)
        if len(nf) <= max_faces:
            break
        cell *= 1.25
    vn = vertex_normals(nv, nf)
    base = os.path.splitext(os.path.basename(dst))[0]
    with open(dst, "w") as o:
        o.write(f"# low-poly copy of {os.path.basename(src)} ({len(f)} -> {len(nf)} triangles, "
                f"grid {cell * 1000:.1f} mm), made by link/lowpoly.py\n")
        if mtllib:
            o.write(f"mtllib {base}.mtl\n")
        o.write("".join("v %.5f %.5f %.5f\n" % tuple(p) for p in nv))
        o.write("".join("vn %.4f %.4f %.4f\n" % tuple(p) for p in vn))
        for k, name in enumerate(names or [None]):
            sel = nf[nm == k] + 1
            if not len(sel):
                continue
            if name:
                o.write(f"usemtl {name}\n")
            o.write("".join("f %d//%d %d//%d %d//%d\n" % (a, a, b, b, c, c) for a, b, c in sel))
    if mtllib and os.path.exists(os.path.join(os.path.dirname(src), mtllib)):
        shutil.copy(os.path.join(os.path.dirname(src), mtllib), os.path.join(os.path.dirname(dst), base + ".mtl"))
    return len(f), len(nf), cell


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--max-faces", type=int, default=20000)
    a = ap.parse_args()
    n0, n1, cell = lowpoly(a.src, a.dst, a.max_faces)
    print(f"{a.src}: {n0} -> {n1} triangles (grid {cell * 1000:.1f} mm)")
