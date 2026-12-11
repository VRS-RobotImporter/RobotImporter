"""Repairs for broken CAD models: tilted, in the wrong units, taken apart, half missing, or full of things that aren't
the robot. `repair` never changes the model it is given, and the same repairs always give the same result, so the app
can repeat what the AI did. Lengths are millimetres on the model's own axes.
"""
from __future__ import annotations

import itertools

import numpy as np
import pyvista as pv

from ..detect import AXES, Model
from .answer import AnswerError, part_ids

KINDS = ("remove", "move", "turn", "scale", "mirror", "straighten", "split")
PIECES = 80  # a split makes at most this many new parts; the small rest stays together
SCHEMA = {"type": "object", "required": ["repairs"], "properties": {"repairs": {"type": "array", "minItems": 1, "items": {
    "type": "object", "required": ["do"], "properties": {
        "do": {"type": "string", "enum": list(KINDS), "description":
               "remove: delete parts. move: shift parts by `by`. turn: rotate by `degrees` about `axis` (right-hand rule) through `about`. "
               "scale: multiply the size by `factor`. mirror: add a mirrored copy of parts on the other side of the plane across `axis` at `at`. "
               "straighten: turn the whole model so its flat faces line up with the axes exactly. If a big sloped part misleads it, "
               "give `parts` that should end up level, such as the frame; the whole model still turns. "
               "split: break parts that are several things fused together into their separate pieces; or, with `box`, cut just what is inside the box off into a part of its own."},
        "parts": {"type": "array", "items": {"type": "integer"},
                  "description": "part ids, children included. Leave out for the whole model (not for remove or mirror)."},
        "by": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3, "description": "mm"},
        "axis": {"type": "string", "enum": ["X", "Y", "Z"]},
        "degrees": {"type": "number"},
        "about": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3, "description": "mm; the middle of the parts if left out"},
        "factor": {"type": "number"},
        "box": {"type": "array", "items": {"type": "number"}, "minItems": 6, "maxItems": 6, "description": "[x min, y min, z min, x max, y max, z max] in mm"},
        "at": {"type": "number", "description": "mm; the middle of the whole model if left out"}}}}}}


def tilt(model: Model, only=None) -> tuple[float, np.ndarray]:
    """(how many degrees the model's flat faces are off the axes, the rotation that fixes it)."""
    tris = model.tris if only is None else model.tris[np.isin(model.part, only)]
    a, b, c = (model.verts[tris[:, i]].astype(float) for i in range(3))
    n = np.cross(b - a, c - a); area = np.linalg.norm(n, axis=1); keep = area > 0
    n, area = n[keep] / area[keep, None], area[keep]
    if len(n) > 60000:
        big = np.argsort(-area)[:60000]; n, area = n[big], area[big]
    if not len(n): return 0.0, np.eye(3)

    share = lambda v: area[np.abs(n @ v) > 0.9998].sum() / area.sum()  # of the surface, within about one degree
    aligned = lambda frame: sum(share(v) for v in frame)
    # Enough faces on two of the axes: it is straight, however big its ramps are. Round parts alone reach about 2%.
    if sorted(share(v) for v in np.eye(3))[1] > 0.04: return 0.0, np.eye(3)

    # The biggest faces may well be a ramp, so try every common direction and keep the frame most faces agree with.
    flip = np.where(n[np.arange(len(n)), np.abs(n).argmax(1)] < 0, -1, 1)[:, None]
    _, group = np.unique(np.round(n * flip * 60).astype(int), axis=0, return_inverse=True); group = group.ravel()
    weight = np.bincount(group, area); common = []
    for g in np.argsort(-weight)[:12]:
        d = ((n * flip)[group == g] * area[group == g, None]).sum(0); common.append(d / np.linalg.norm(d))
    best, score = np.eye(3), aligned(np.eye(3)) * 1.25
    for a in common:
        for b in common:
            if abs(a @ b) > 0.02: continue
            b = b - a * (a @ b); b /= np.linalg.norm(b); frame = np.array([a, b, np.cross(a, b)])
            if aligned(frame) > score: best, score = frame, aligned(frame)

    # Of all the ways to put that frame on the axes, take the smallest turn.
    turns = []
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3)); R[list(order), range(3)] = signs; R = R @ best
            if np.linalg.det(R) > 0: turns.append((float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))), R))
    return min(turns, key=lambda t: t[0])


def _spin(axis: str, degrees: float) -> np.ndarray:
    k = AXES["+" + axis]; a = np.radians(degrees); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def repair(model: Model, repairs: list) -> Model:
    if not isinstance(repairs, list) or not repairs: raise AnswerError("repairs must be a list with at least one repair.")
    for r in repairs: model = _one(model, r)
    return model


def _need(r, key, size=None):
    v = r.get(key)
    if v is None: raise AnswerError(f"{r['do']} needs {key}.")
    v = np.array(v, float)
    if not np.isfinite(v).all() or (size and v.shape != (size,)): raise AnswerError(f"{key} isn't valid.")
    return v if size else float(v)


def _new_name(names, old, what) -> str:
    old = old.encode()[:40].decode(errors="ignore"); n = 1; taken = set(names)  # Blender cuts names off at 63 bytes
    while f"{old} {what} {n}" in taken: n += 1
    return f"{old} {what} {n}"


def _split(m: Model, meshes, box) -> Model:
    """Give pieces of `meshes` parts of their own. Every part keeps its own vertices."""
    V, tris, part, names, parents = m.verts, m.tris.copy(), m.part.copy(), list(m.names), list(m.parents)
    groups = []  # (mesh, its triangles that become a new part)
    if box is not None:
        lo, hi = np.minimum(box[:3], box[3:]), np.maximum(box[:3], box[3:]); mid = V[tris].mean(1)
        inside = ((mid >= lo) & (mid <= hi)).all(1)
        groups = [(x, t) for x in meshes.tolist() if len(t := np.flatnonzero(inside & (part == x))) and len(t) < (part == x).sum()]
        if not groups: raise AnswerError("That box doesn't cut anything off those parts.")
    else:
        for x in meshes.tolist():
            rows = np.flatnonzero(part == x); _, weld = np.unique(np.round(V[tris[rows]].reshape(-1, 3) * 1e5), axis=0, return_inverse=True)
            mesh = pv.PolyData.from_regular_faces(np.zeros((weld.max() + 1, 3)), weld.reshape(-1, 3)); mesh.cell_data["row"] = rows
            c = mesh.connectivity("all"); region, rows = np.asarray(c.cell_data["RegionId"]), np.asarray(c.cell_data["row"])
            order = np.argsort(region, kind="stable"); cut = np.flatnonzero(np.diff(region[order])) + 1
            groups += [(x, t) for t in np.split(rows[order], cut)] if len(cut) else []
        if not groups: raise AnswerError("Those parts are one solid piece each. Use split with a box to cut something off.")
        groups = sorted(groups, key=lambda g: -np.linalg.norm(np.ptp(V[tris[g[1]]].reshape(-1, 3), axis=0)))[:PIECES]
    for x, t in groups:
        part[t] = len(names); names.append(_new_name(names, m.names[x], "piece")); parents.append(-1)
    moved = part >= len(m.names)
    old, t = np.unique(tris[moved] + part[moved, None].astype(np.int64) * len(V), return_inverse=True)
    tris[moved] = t.reshape(-1, 3) + len(V); verts = np.vstack([V, V[old % len(V)]])
    return Model(names, np.array(parents, m.parents.dtype), verts, tris, part, m.root)


def _one(m: Model, r: dict) -> Model:
    if not isinstance(r, dict) or r.get("do") not in KINDS: raise AnswerError(f"do must be one of {', '.join(KINDS)}.")
    do, ids = r["do"], part_ids(m, r.get("parts"), r["do"])
    if not ids and do in ("remove", "mirror"): raise AnswerError(f"{do} needs parts.")
    level = None
    if do == "straighten": level, ids = [x for i in ids for x in m.meshes(i)] or None, []
    meshes = np.array(sorted({x for i in ids for x in m.meshes(i)}) if ids else sorted(m._points))
    tris_in = np.isin(m.part, meshes)
    if do == "remove":
        if tris_in.all(): raise AnswerError("That would remove the whole model.")
        return Model(m.names, m.parents, m.verts, m.tris[~tris_in], m.part[~tris_in], m.root)
    if do == "split": return _split(m, meshes, _need(r, "box", 6) / 1000 if r.get("box") is not None else None)
    # parts don't share vertices, but a vertex no triangle uses must not move either
    mine = np.zeros(len(m.verts), bool); mine[np.unique(m.tris[tris_in])] = True
    V = m.verts.astype(float); P = V[mine]; middle = (P.min(0) + P.max(0)) / 2
    if do == "mirror":
        k = "XYZ".find(str(r.get("axis")))
        if k < 0: raise AnswerError("mirror needs axis: X, Y or Z.")
        used = V[np.unique(m.tris)]
        at = _need(r, "at") / 1000 if r.get("at") is not None else (used[:, k].min() + used[:, k].max()) / 2
        new = np.cumsum(mine) - 1 + len(V); copy = P.copy(); copy[:, k] = 2 * at - copy[:, k]
        names, parents, number = list(m.names), list(m.parents), {}
        for x in meshes.tolist():
            number[x] = len(names); names.append(_new_name(names, m.names[x], "mirrored")); parents.append(-1)
        part = np.array([number[x] for x in m.part[tris_in].tolist()], m.part.dtype)
        return Model(names, np.array(parents, m.parents.dtype), np.vstack([V, copy]), np.vstack([m.tris, new[m.tris[tris_in]][:, ::-1]]),
                     np.concatenate([m.part, part]), m.root)
    if do == "move": P = P + _need(r, "by", 3) / 1000
    elif do == "scale":
        f = _need(r, "factor")
        if not 1e-4 <= f <= 1e4: raise AnswerError("factor must be a positive number.")
        P = (P - middle) * f + middle
    else:
        if do == "straighten": R, about = tilt(m, level)[1], middle
        else:
            if r.get("axis") not in ("X", "Y", "Z"): raise AnswerError("turn needs axis: X, Y or Z.")
            R = _spin(r["axis"], _need(r, "degrees")); about = _need(r, "about", 3) / 1000 if r.get("about") is not None else middle
        P = (P - about) @ R.T + about
    V = V.copy(); V[mine] = P
    return Model(m.names, m.parents, V, m.tris, m.part, m.root)
