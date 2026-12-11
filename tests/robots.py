"""Small made-up robots: a box chassis, optional arm, and four mecanum wheels built from loose parts."""
import numpy as np

from robot_importer.detect import Model


def cylinder(center, axis, radius, length, n=24):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    u = np.cross(axis, [1, 0, 0] if abs(axis[0]) < 0.9 else [0, 1, 0]); u /= np.linalg.norm(u); w = np.cross(axis, u)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.outer(np.cos(a), u) * radius + np.outer(np.sin(a), w) * radius
    v = np.vstack([ring - axis * length / 2, ring + axis * length / 2, [-axis * length / 2], [axis * length / 2]]) + center
    i = np.arange(n); j = (i + 1) % n
    t = np.vstack([np.c_[i, j, j + n], np.c_[i, j + n, i + n], np.c_[j, i, i * 0 + 2 * n], np.c_[i + n, j + n, i * 0 + 2 * n + 1]])
    return v, t


def box(lo, hi):
    v = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    t = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return v, np.array(t)


def mecanum(center, hand, R=0.05, width=0.04):
    """Axle along X. hand is the roller slant, +1 or -1."""
    parts = [("plate", cylinder(center + [s * width / 2, 0, 0], [1, 0, 0], R * 0.97, 0.003)) for s in (-1, 1)]
    for a in np.arange(10) * 2 * np.pi / 10:
        out = np.array([0, np.cos(a), np.sin(a)]); around = np.cross([1, 0, 0], out)
        parts.append(("roller", cylinder(center + out * R * 0.82, np.array([1, 0, 0]) + hand * around, 0.007, 0.05, 12)))
    return parts


def robot(offset=(0, 0, 0), grouped=True, tall=0.0, x_pattern=True, up=1, nose=False, raised=0.0):
    """Front is +Y and up is +Z (or -Z when up=-1); raised lifts the front right wheel. Returns (names, parents, [(vertices, triangles) or None])."""
    offset = np.asarray(offset, float)
    names, parents, shapes = ["base"], [-1], [None]

    def add(name, shape, parent=0): names.append(name); parents.append(parent); shapes.append(shape); return len(names) - 1

    add("frame", box(offset + [-.14, -.2, -.02], offset + [.14, .2, .02]))
    if tall: add("tower", box(offset + [-.05, -.05, 0], offset + [.05, .05, tall * up]))
    if nose: add("nose", box(offset + [-.14, .2, -.02], offset + [-.04, .3, .02]))  # sticks out of the front left corner
    for x in (-.18, .18):
        for y in (-.15, .15):
            # up is +Z: top roller runs along (1, -hand) on the ground plane; an X needs that to point at the centre
            hand = -int(np.sign(x * y)) * up * (1 if x_pattern else -1)
            group = add("drive", None) if grouped else 0
            lift = raised * up if (x, y) == (.18, .15) else 0
            for n, s in mecanum(offset + [x, y, lift], hand): add(n, s, group)
    names = [f"{n}.{i}" for i, n in enumerate(names)]
    return names, parents, shapes


def model(**kw) -> Model:
    names, parents, shapes = robot(**kw)
    V, T, P, off = [], [], [], 0
    for i, s in enumerate(shapes):
        if s is None: continue
        V.append(s[0]); T.append(s[1] + off); P.append(np.full(len(s[1]), i)); off += len(s[0])
    return Model(names, np.array(parents), np.vstack(V), np.vstack(T), np.concatenate(P), "root")


def write_obj(path, scale=1.0, **kw):
    names, _, shapes = robot(**kw); off = 1
    with open(path, "w") as f:
        for n, s in zip(names, shapes):
            if s is None: continue
            f.write(f"o {n}\n")
            for v in s[0] * scale: f.write("v %.6f %.6f %.6f\n" % tuple(v))
            for t in s[1] + off: f.write("f %d %d %d\n" % tuple(t))
            off += len(s[0])
