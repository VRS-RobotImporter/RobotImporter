"""The robot's parts as the rest of the importer looks at them: named solids in the robot's own frame.

Robot frame: millimetres, x forward, y left, z up. The origin is on the floor in the middle of the drive wheels.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .detect import AXES, Layout, Model, make_spec

SIDES = ("front", "back", "left", "right")
WAY = {"front": np.array([1., 0, 0]), "back": np.array([-1., 0, 0]), "left": np.array([0, 1., 0]), "right": np.array([0, -1., 0])}
UP = np.array([0, 0, 1.])
PIECE = re.compile(r"pollen|nectar", re.I)
ROLLERS = re.compile(r"mecanum|roller", re.I)


def words(pattern: str): return re.compile(pattern, re.I)


@dataclass(eq=False)
class Part:
    index: int  # the object in the model
    label: str  # its name, without the ".001" that tells copies apart
    path: str  # the names of the assemblies it is in, and its own; the whole robot's name is left out
    tri: np.ndarray  # (n, 3 corners, xyz)

    @cached_property
    def lo(self): return self.tri.min((0, 1))

    @cached_property
    def hi(self): return self.tri.max((0, 1))

    @property
    def size(self): return self.hi - self.lo

    @property
    def center(self): return (self.lo + self.hi) / 2

    @cached_property
    def volume(self) -> float:
        a, b, c = (self.tri - self.center).transpose(1, 0, 2)
        return abs(float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6))

    def circles(self, axis: int) -> list["Circle"]:
        """Shafts, holes and round faces whose axle runs along x, y or z (0, 1, 2)."""
        if axis not in self._circles: self._circles[axis] = find_circles(self.tri, axis)
        return self._circles[axis]

    @cached_property
    def _circles(self) -> dict: return {}


@dataclass(frozen=True)
class Circle:
    """A cylinder seen along its axle: `at` is where the axle is, on the two axes other than its own."""
    at: tuple[float, float]
    radius: float
    area: float


def find_circles(tri: np.ndarray, axis: int) -> list[Circle]:
    """CAD programs turn a cylinder into flat strips whose corners lie exactly on it, so any three neighbours give its centre."""
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    n = np.cross(e1, e2); size = np.linalg.norm(n, axis=1)
    side = (size > 1e-6) & (np.abs(n[:, axis]) < 0.01 * np.maximum(size, 1e-9))
    if side.sum() < 4: return []
    ab = [k for k in range(3) if k != axis]
    flat, areas = np.round(tri[side][:, :, ab], 2), size[side] / 2
    points, ids = np.unique(flat.reshape(-1, 2), axis=0, return_inverse=True); ids = ids.reshape(-1, 3)
    # seen along the axle every strip is a line between two points
    i, j = ids.min(1), ids.max(1); ok = i != j
    key, back = np.unique(i[ok].astype(np.int64) * len(points) + j[ok], return_inverse=True)
    area = np.bincount(back.ravel(), areas[ok]); i, j = key // len(points), key % len(points)
    # points between exactly two lines
    here, there, a = np.r_[i, j], np.r_[j, i], np.r_[area, area]
    order = np.argsort(here, kind="stable"); here, there, a = here[order], there[order], a[order]
    first = np.r_[True, here[1:] != here[:-1]]; start = np.flatnonzero(first); count = np.diff(np.r_[start, len(here)])
    start = start[count == 2]
    if not len(start): return []
    p, q, r = points[there[start]], points[here[start]], points[there[start + 1]]; strip = (a[start] + a[start + 1]) / 2
    u, v = q - p, r - q; lu, lv = np.hypot(*u.T), np.hypot(*v.T)
    turn = np.abs(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(1)))
    good = (turn > np.radians(1)) & (turn < np.radians(50)) & (lu > 0.05) & (lv > 0.05)
    if not good.any(): return []
    p, q, r, turn, strip = p[good], q[good], r[good], turn[good], strip[good]
    b, c = q - p, r - p; d = 2 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    good = np.abs(d) > 1e-6; p, b, c, d, turn, strip = p[good], b[good], c[good], d[good], turn[good], strip[good]
    bb, cc = (b * b).sum(1), (c * c).sum(1)
    off = np.c_[c[:, 1] * bb - b[:, 1] * cc, b[:, 0] * cc - c[:, 0] * bb] / d[:, None]
    mid, radius = p + off, np.hypot(*off.T)
    out, left = [], radius < 400
    order = np.argsort(-turn * strip)
    for k in order:
        if not left[k]: continue
        slack = 0.3 + 0.01 * radius[k]
        same = left & (np.hypot(*(mid - mid[k]).T) < slack) & (np.abs(radius - radius[k]) < slack)
        left &= ~same
        if turn[same].sum() < np.radians(75): continue  # a rounded corner at least
        w = turn[same] * np.maximum(strip[same], 1e-6)
        at = (mid[same] * w[:, None]).sum(0) / w.sum()
        out.append(Circle((float(at[0]), float(at[1])), float(np.average(radius[same], weights=w)), float(strip[same].sum())))
        if len(out) >= 200: break
    return out


@dataclass
class Robot3D:
    """Every solid of the robot except its wheels and any game pieces drawn in the CAD."""
    parts: list[Part]
    tri: np.ndarray  # every triangle, with the wheels
    wheels: np.ndarray  # (4, 3) the middles of the drive wheels
    wheel_parts: frozenset[int]
    mecanum: bool  # do the wheels in the CAD look like mecanum wheels?
    pieces: list[str]  # game pieces that were left out
    strays: list[str]  # loose screws lying beside the robot, which were left out
    left_out: list[int]
    body_share: float  # how much of the robot's solid volume isn't wheels
    names: list[str]  # of the robot and all its assemblies

    def named(self, pattern) -> list[Part]: return [p for p in self.parts if pattern.search(p.path)]

    @cached_property
    def lo(self): return np.min([p.lo for p in self.parts], 0)

    @cached_property
    def hi(self): return np.max([p.hi for p in self.parts], 0)

    def by_index(self, ids) -> list[Part]: ids = set(ids); return [p for p in self.parts if p.index in ids]


def clean(name: str) -> str:
    """Without the ".001" and ":1" that tell copies apart."""
    return re.sub(r":\d+$", "", re.sub(r"\.\d{3}$", "", name))


def frame(model: Model, layout: Layout, up: str, front: str) -> tuple[np.ndarray, np.ndarray]:
    """(axes, origin): robot = (model - origin) @ axes.T * 1000. The same middle and floor as blender/pivots.py uses."""
    U, F = AXES[up], AXES[front]; R = np.array([F, np.cross(U, F), U])
    spec = make_spec(model, layout, up, front)
    if "origin" in spec: return R, np.array(spec["origin"], float)
    boxes = [(np.min([model.points(m).min(0) for m in model.meshes(o)], 0), np.max([model.points(m).max(0) for m in model.meshes(o)], 0))
             for w in layout.wheels for o in w.objects if model.meshes(o)]
    mid = np.mean([(a + b) / 2 for a, b in boxes], 0) @ R.T
    low = min((model.points(m) @ U).min() for w in layout.wheels for m in w.parts)
    return R, np.array([mid[0], mid[1], low]) @ R


def look_at(model: Model, layout: Layout, up: str, front: str) -> Robot3D:
    R, origin = frame(model, layout, up, front)
    at = lambda v: (np.asarray(v, float) - origin) @ R.T * 1000
    order = np.argsort(model.part, kind="stable"); ids, starts = np.unique(model.part[order], return_index=True)
    rows = dict(zip((int(i) for i in ids), np.split(order, starts[1:])))
    verts = at(model.verts)

    def chain(i):
        out = []
        while i >= 0: out.append(clean(model.names[i])); i = int(model.parents[i])
        return out[::-1]
    chains = {i: chain(i) for i in rows}
    # "dual-shooter robot" is the name of the whole robot. It doesn't make every part a shooter.
    shared = 0
    while len(chains) > 1 and all(len(c) > shared + 1 and c[shared] == next(iter(chains.values()))[shared] for c in chains.values()): shared += 1
    every = [Part(i, chains[i][-1], "/".join(chains[i][shared:]), verts[model.tris[r]]) for i, r in rows.items()]

    wheel_ids = frozenset(m for w in layout.wheels for m in w.parts)
    is_piece = lambda p: PIECE.search(p.label) and p.size.min() > 60 and p.size.max() < 105 and np.ptp(p.size) < 4
    pieces = [p for p in every if p.index not in wheel_ids and is_piece(p)]
    big = [p for p in every if p not in pieces and p.size.max() >= 30]
    strays = []
    if big:
        lo, hi = np.min([p.lo for p in big], 0), np.max([p.hi for p in big], 0)
        strays = [p for p in every if p.size.max() < 15 and ((p.lo > hi + 30) | (p.hi < lo - 30)).any()]
    out = {p.index for p in pieces + strays}
    parts = [p for p in every if p.index not in wheel_ids and p.index not in out]

    def mecanum(w):
        ps = [p for p in every if p.index in w.parts]
        if w.hand or any(ROLLERS.search(p.path) for p in ps): return True
        v = np.array([p.volume for p in ps]); v = v[v > 0]
        return bool(len(v)) and max(int((np.abs(v - x) / x < 0.03).sum()) for x in v) >= 6
    total = sum(p.volume for p in every if p.index not in out)
    return Robot3D(parts, np.vstack([p.tri for p in every if p.index not in out]), np.array([at(w.center) for w in layout.wheels]), wheel_ids, all(mecanum(w) for w in layout.wheels),
                   [p.label for p in pieces], [p.label for p in strays], sorted(out), sum(p.volume for p in parts) / max(total, 1), [clean(n) for n in model.names])
