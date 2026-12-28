"""Find a robot's drive wheels, and which way is up, from shape alone.

Axes here are the model's own. An axis is a string such as "+X"; AXES maps it to a vector.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass

import numpy as np

AXES = {s + a: np.eye(3)["XYZ".index(a)] * (1 if s == "+" else -1) for s in "+-" for a in "XYZ"}
MIN_DIAMETER, MAX_DIAMETER = 0.040, 0.170  # metres; FTC drive wheels are about 48 to 152 mm
WHEEL_WORDS = re.compile(r"wheel|mecanum|omni|3606-|3213-", re.I)


class LayoutError(ValueError):
    """The chosen wheels can't be a drive base. The message is written for the user."""


@dataclass
class Model:
    """Object tree plus world-space triangles. parts[i] is the object each triangle belongs to."""
    names: list[str]
    parents: np.ndarray
    verts: np.ndarray
    tris: np.ndarray
    part: np.ndarray
    root: str

    def __post_init__(self):
        n = len(self.names)
        self.children: list[list[int]] = [[] for _ in range(n)]
        for i, p in enumerate(self.parents):
            if p >= 0: self.children[p].append(i)
        self._points: dict[int, np.ndarray] = {}
        order = np.argsort(self.part, kind="stable")
        ids, starts = np.unique(self.part[order], return_index=True)
        for i, rows in zip(ids, np.split(order, starts[1:])):
            self._points[int(i)] = self.verts[np.unique(self.tris[rows])].astype(float)

    def meshes(self, i: int) -> list[int]:
        """Objects with geometry at or below object i."""
        out, todo = [], [i]
        while todo:
            j = todo.pop(); todo += self.children[j]
            if j in self._points: out.append(j)
        return out

    def points(self, i: int) -> np.ndarray:
        return self._points[i]


@dataclass
class Wheel:
    objects: tuple[int, ...]   # objects that turn together
    parts: frozenset[int]      # every mesh in them
    center: np.ndarray
    axle: int                  # 0, 1 or 2 for X, Y, Z
    diameter: float
    width: float
    named: bool                # the CAD calls it a wheel
    hand: int = 0              # roller slant: +1 or -1, 0 for a wheel without slanted rollers
    placed: bool = False       # `center` was chosen, not measured; `objects` (maybe none) are what the wheel replaces


@dataclass
class Layout:
    """Four wheels on a rectangle. `up` is None when shape alone can't decide it."""
    wheels: list[Wheel]
    axle: int
    vertical: int
    forward: int
    up: str | None
    why: str
    warnings: list[str]

    def ups(self) -> list[str]: return ["+" + "XYZ"[self.vertical], "-" + "XYZ"[self.vertical]]

    def fronts(self) -> list[str]: return ["+" + "XYZ"[self.forward], "-" + "XYZ"[self.forward]]


def disc(P: np.ndarray, thin_ok: bool = False):
    """(axle, diameter, width, centre) if the points look like a wheel seen along a model axis, else None."""
    lo, hi = P.min(0), P.max(0); s, c = hi - lo, (lo + hi) / 2
    best = None
    for k in range(3):
        a, b = (i for i in range(3) if i != k)
        D = max(s[a], s[b])
        if not MIN_DIAMETER <= D <= MAX_DIAMETER or abs(s[a] - s[b]) > 0.06 * D: continue
        if not (0.01 if thin_ok else 0.15) * D <= s[k] <= 0.9 * D: continue
        q = P[:, [a, b]] - c[[a, b]]; r = np.hypot(*q.T)
        if r.max() > 1.1 * D / 2: continue  # corners stick out: a box, not a disc
        sector = ((np.arctan2(q[:, 1], q[:, 0]) + np.pi) / (2 * np.pi) * 16).astype(int) % 16
        rim = np.zeros(16); np.maximum.at(rim, sector, r)
        if rim.min() < 0.85 * D / 2: continue
        if best is None or s[k] < best[2]: best = (k, D, s[k], c)
    return best


def roller_hand(model: Model, parts, axle: int, center: np.ndarray, diameter: float) -> int:
    """Which way the rollers slant. The sign survives any rotation, so it needs no up or front."""
    k = np.eye(3)[axle]; votes = []
    for i in parts:
        P = model.points(i); c = (P.min(0) + P.max(0)) / 2; q = P - P.mean(0)
        if len(P) < 8 or np.ptp(P, axis=0).max() < 0.2 * diameter: continue
        w, V = np.linalg.eigh(q.T @ q); d = V[:, 2]
        if w[2] < 2 * w[1]: continue  # not long and thin
        r = (c - center) * (1 - k); n = np.linalg.norm(r)
        if n < 0.25 * diameter: continue
        along, around = d @ k, d @ np.cross(k, r / n)
        if abs(along) > 0.45 and abs(around) > 0.45: votes.append(np.sign(along * around))
    return int(np.sign(np.sum(votes))) if len(votes) >= 4 and abs(np.mean(votes)) > 0.6 else 0


def _wheel(model: Model, objects, d) -> Wheel:
    parts = frozenset(m for o in objects for m in model.meshes(o))
    k, D, width, c = d
    named = any(WHEEL_WORDS.search(model.names[i]) for i in (*objects, *parts))
    return Wheel(tuple(objects), parts, c, k, D, width, named, roller_hand(model, parts, k, c, D))


def find_candidates(model: Model) -> list[Wheel]:
    """Everything wheel-shaped: whole sub-assemblies first, then loose parts that make up a disc."""
    box = {i: (p.min(0), p.max(0)) for i, p in model._points.items()}
    found: dict[int, tuple] = {}
    for i in range(len(model.names)):
        ms = model.meshes(i)
        if not ms: continue
        s = np.max([box[m][1] for m in ms], 0) - np.min([box[m][0] for m in ms], 0)
        if s.max() > MAX_DIAMETER or s.max() < MIN_DIAMETER: continue
        d = disc(np.vstack([model.points(m) for m in ms]))
        if d: found[i] = d

    def inside_bigger(i):
        p = model.parents[i]
        while p >= 0:
            if p in found: return True
            p = model.parents[p]
        return False

    out = [_wheel(model, (i,), d) for i, d in found.items() if not inside_bigger(i)]
    taken = {p for w in out for p in w.parts}
    # Flat models: a wheel is many loose parts. Grow one from each round part.
    ids = list(box); lo = np.array([box[i][0] for i in ids]); hi = np.array([box[i][1] for i in ids])
    for i in ids:
        if i in taken: continue
        d = disc(model.points(i), thin_ok=True)
        if not d: continue
        k, D, _, c = d; a, b = (x for x in range(3) if x != k)
        far = np.maximum(np.abs(lo - c), np.abs(hi - c))
        near = [ids[j] for j in np.flatnonzero((far[:, a] < 0.58 * D) & (far[:, b] < 0.58 * D) & (far[:, k] < 0.6 * D))]
        near = [j for j in near if j not in taken]
        if not near: continue
        d = disc(np.vstack([model.points(j) for j in near]))
        # an object's children move with it, so list only the topmost ones
        tops = [j for j in near if model.parents[j] not in near]
        if d:
            w = _wheel(model, tops, d)
            if w.parts == frozenset(near): out.append(w); taken |= w.parts
    return out


def _rectangle(ws) -> tuple[int, int] | None:
    """(vertical, forward) axis numbers if the four wheels sit on the corners of a level rectangle."""
    k = ws[0].axle; D = ws[0].diameter; C = np.array([w.center for w in ws])
    if any(w.axle != k for w in ws): return None
    for v, f in itertools.permutations([i for i in range(3) if i != k]):
        if np.ptp(C[:, v]) > 0.15 * D: continue
        mid = (C.min(0) + C.max(0)) / 2; side = C > mid
        if len({(s[k], s[f]) for s in side}) != 4: continue
        if all(np.ptp(C[side[:, ax] == s, ax]) <= 0.3 * D for ax in (k, f) for s in (True, False)) \
                and np.ptp(C[:, f]) > 0.9 * D and np.ptp(C[:, k]) > 0.9 * D:
            return v, f
    return None


def find_drive_wheels(candidates: list[Wheel]) -> list[Wheel]:
    """The best set of four wheels on a rectangle, or [] if there is none. Four that match come first; otherwise two matching pairs of
    the same size, such as plain wheels in front and wider omni wheels behind."""
    return _best_four(candidates, True) or _best_four(candidates, False)


def _best_four(candidates: list[Wheel], alike: bool) -> list[Wheel]:
    best, score = [], (0.0, 0.0)
    left = sorted(candidates, key=lambda w: -w.diameter)
    while left:
        w = left.pop(0)
        same = [w] + [x for x in left if x.axle == w.axle and abs(x.diameter - w.diameter) < 0.06 * w.diameter
                      and (not alike or abs(x.width - w.width) < 0.2 * w.width)]
        for four in itertools.combinations(same[:24], 4):
            if four[0] is not w or _rectangle(four) is None: continue
            wide = sorted(x.width for x in four)
            if not alike and (wide[1] - wide[0] > 0.1 * wide[0] or wide[3] - wide[2] > 0.1 * wide[2]): continue
            size = np.ptp([x.center for x in four], axis=0)
            s = (w.diameter * (1.5 if all(x.named for x in four) else 1), float(np.prod(np.sort(size)[1:])))
            if s > score: best, score = list(four), s
    return best


def make_layout(model: Model, wheels: list[Wheel]) -> Layout:
    if len(wheels) != 4: raise LayoutError(f"Pick exactly 4 drive wheels ({len(wheels)} picked so far).")
    rect = _rectangle(wheels)
    if rect is None: raise LayoutError("Those 4 wheels aren't at the corners of a level rectangle. Check which parts are picked.")
    vertical, forward = rect
    k = wheels[0].axle; C = np.array([w.center for w in wheels]); mid = (C.min(0) + C.max(0)) / 2
    warnings = []

    # Nothing on a robot hangs below its wheels, so a side with parts past the wheels isn't the floor side.
    r = max(w.diameter for w in wheels) / 2
    lo, hi = model.verts[:, vertical].min(), model.verts[:, vertical].max()
    past = {"+": (mid[vertical] - r) - lo, "-": hi - (mid[vertical] + r)}  # how far parts go below the floor if up is +/-
    body = [s for s in "+-" if past[s] < 0.010]
    by_body = body[0] if len(body) == 1 else None

    # Mecanum rollers on a correctly built robot make an X seen from above.
    by_rollers = None
    if all(w.hand for w in wheels):
        e = np.eye(3); votes = set()
        for w in wheels:
            p = w.center - mid
            turn = w.hand * np.cross(e[k], e[vertical])[forward]  # forward part of the top roller's direction, if up is +
            votes.add("+" if np.sign(turn) == np.sign(p[k] * p[forward]) else "-")
        if len(votes) == 1: by_rollers = votes.pop()
        else: warnings.append("The mecanum wheels in the CAD model aren't arranged in an X. The game uses its own wheels, "
                              "but check the wheels on the real robot.")
    if by_body and by_rollers and by_body != by_rollers:
        warnings.append("The mecanum rollers in the CAD model make a diamond instead of an X seen from above. The game "
                        "uses its own wheels, but check the wheels on the real robot.")
    sign = by_body or by_rollers
    why = ("no parts hang below the wheels this way up" if by_body else
           "the mecanum rollers make an X from above this way up" if by_rollers else "")
    return Layout(wheels, k, vertical, forward, sign + "XYZ"[vertical] if sign else None, why, warnings)


def name_wheels(layout: Layout, up: str, front: str) -> dict[str, Wheel]:
    """{"front left": wheel, ...} for the chosen up and front."""
    if up not in layout.ups(): raise LayoutError(f"Up must be {' or '.join(layout.ups())} for this model.")
    if front not in layout.fronts(): raise LayoutError(f"Front must be {' or '.join(layout.fronts())} for this model.")
    C = np.array([w.center for w in layout.wheels]); mid = (C.min(0) + C.max(0)) / 2
    f, left = AXES[front], np.cross(AXES[up], AXES[front])
    return {("front" if (w.center - mid) @ f > 0 else "back") + (" left" if (w.center - mid) @ left > 0 else " right"): w
            for w in layout.wheels}


def make_spec(model: Model, layout: Layout, up: str, front: str) -> dict:
    """The joint description blender/pivots.py reads."""
    named = name_wheels(layout, up, front)  # first: it checks that up and front make sense for this model
    left = np.cross(AXES[up], AXES[front])
    axis = {side: next(n for n, v in AXES.items() if np.allclose(v, s * left)) for side, s in (("left", 1), ("right", -1))}
    joints, centers = [], []
    for name, w in sorted(named.items()):
        objects = [model.names[i] for i in w.objects]
        joints.append({"name": "wheel " + name, "objects": objects, "type": "wheel", "axis": axis[name.split()[1]]})
        if w.placed: joints[-1]["at"] = [float(v) for v in w.center]
        centers += objects
    spec = {"root": model.root, "up": up, "front": front, "center_on": centers, "joints": joints}
    if any(w.placed for w in layout.wheels):
        C = np.array([w.center for w in layout.wheels])
        floor = min(w.center @ AXES[up] - w.diameter / 2 for w in layout.wheels)
        mid = C.mean(0); spec["origin"] = (mid + AXES[up] * (floor - mid @ AXES[up])).tolist()
    return spec
