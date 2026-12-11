"""Checks what an AI says about a robot and turns it into what the export needs.

An AI can be wrong, so nothing it says is used before it has been through `resolve`. The messages of AnswerError are
written for the AI: they say what to change. Positions in an answer are millimetres on the model's own axes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..detect import AXES, Layout, Model, Wheel
from ..mechanisms import DISTANCES, SIDES, TURRET, WHEEL_RADIUS, Mechanisms

CORNERS = ("front_left", "front_right", "back_left", "back_right")
GAME_WHEEL = 2 * WHEEL_RADIUS / 1000
WHEEL_WIDTH = 0.04


class AnswerError(ValueError):
    pass


@dataclass
class Answer:
    layout: Layout
    up: str
    front: str
    mechanisms: Mechanisms
    name: str
    summary: str


_wheel = {"type": "object", "properties": {
    "parts": {"type": "array", "items": {"type": "integer"},
              "description": "ids of the parts this wheel is made of. The game draws its own wheel there instead. Empty if the model has no wheel here."},
    "center": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
               "description": "[x, y, z] of the middle of the wheel in mm. Needed when parts is empty; otherwise it is measured from the parts."}}}

SCHEMA = {"type": "object", "required": ["up", "front", "wheels", "pickup", "shoot", "summary"], "properties": {
    "up": {"type": "string", "enum": list(AXES), "description": "the model axis that points up"},
    "front": {"type": "string", "enum": list(AXES), "description": "the model axis that points to the robot's front"},
    "wheels": {"type": "object", "required": list(CORNERS), "properties": {c: _wheel for c in CORNERS}},
    "pickup": {"type": "string", "enum": ["none", *SIDES], "description": "the side game pieces go in"},
    "shoot": {"type": "string", "enum": ["none", *SIDES, TURRET],
              "description": "the side game pieces are launched from, or 'turret' if the whole launcher can turn left and right on the robot"},
    "launcher_mount": {"type": "string", "description": "needed if it shoots: which parts the launcher turns on, or which parts hold it still. Look at what is under it before you say."},
    "distance": {"type": "string", "enum": list(DISTANCES), "description": "how far from the goal it shoots; medium unless told otherwise"},
    "name": {"type": "string", "description": "a short name for the robot"},
    "summary": {"type": "string", "description": "one or two short, friendly sentences to the robot's owner about what you found and set up"}}}


def _axis(a, key) -> str:
    v = a.get(key)
    if v not in AXES: raise AnswerError(f"{key} must be one of {', '.join(AXES)}.")
    return v


def part_ids(model: Model, ids, what) -> list[int]:
    """Valid ids with geometry, without any that are already covered by a parent in the list."""
    out = []
    for i in ids or []:
        if not isinstance(i, int) or not 0 <= i < len(model.names): raise AnswerError(f"{what}: there is no part {i}.")
        if not model.meshes(i): raise AnswerError(f"{what}: part {i} is empty.")
        out.append(i)

    def covered(i):
        p = model.parents[i]
        while p >= 0:
            if p in out: return True
            p = model.parents[p]
        return False
    return sorted({i for i in out if not covered(i)})


def resolve(model: Model, a: dict, fallback_name: str = "robot") -> Answer:
    if not isinstance(a, dict) or not isinstance(a.get("wheels"), dict): raise AnswerError("wheels must have the four corners.")
    up, front = _axis(a, "up"), _axis(a, "front")
    U, F = AXES[up], AXES[front]
    if abs(U @ F) > 0.5: raise AnswerError("up and front can't be along the same axis.")
    L = np.cross(U, F)
    points = lambda ids: np.vstack([model.points(m) for i in ids for m in model.meshes(i)])
    total = np.ptp(model.verts, axis=0).max()

    parts, centers, measured, seen = [], [], [], {}
    for c in CORNERS:
        w = a["wheels"].get(c) or {}
        ids = part_ids(model, w.get("parts"), c)
        for m in (m for i in ids for m in model.meshes(i)):
            if m in seen: raise AnswerError(f"{c} and {seen[m]} share part {m} ({model.names[m]}). Each wheel needs its own parts.")
            seen[m] = c
        center = w.get("center")
        if center is not None:
            if len(center) != 3 or not np.isfinite(center).all(): raise AnswerError(f"{c}: center must be three numbers in mm.")
            center = np.array(center, float) / 1000
        if ids:
            P = points(ids); lo, hi = P.min(0), P.max(0)
            if np.ptp(P, axis=0).max() > 0.8 * total and total > 0.25:
                raise AnswerError(f"{c}: those parts are nearly as big as the whole robot ({np.ptp(P, axis=0).max() * 1000:.0f} mm), so they aren't a wheel.")
            if center is None: center = (lo + hi) / 2
        elif center is None: raise AnswerError(f"{c}: give the ids of its parts, or a center if the model has no wheel there.")
        parts.append(ids); centers.append(center); measured.append(bool(ids) and w.get("center") is None)

    # Tidy the four centres into a level rectangle: the game needs one wheel in each quarter.
    C = np.array(centers); s, f, h = C @ L, C @ F, C @ U
    if np.ptp(h) > 0.06: raise AnswerError(f"The wheels aren't level: their heights along {up} are {', '.join(f'{v * 1000:.0f}' for v in h)} mm.")
    h[:] = h[measured].mean() if any(measured) else h.mean()
    sides = {"left": s > s.mean(), "front": f > f.mean()}
    if len(set(zip(*(v.tolist() for v in sides.values())))) != 4:
        raise AnswerError("The four wheels aren't at four separate corners of the robot.")
    for v, side in ((s, sides["left"]), (f, sides["front"])):
        for g in (side, ~side):
            if np.ptp(v[g]) > 0.12: raise AnswerError("The wheels are too far from making a rectangle.")
            v[g] = v[g].mean()
    for v, what in ((s, "left and right"), (f, "front and back")):
        if not 0.1 < np.ptp(v) < 0.7: raise AnswerError(f"The {what} wheels are {np.ptp(v) * 1000:.0f} mm apart. A real robot has 100 to 700 mm.")
    C = np.outer(s, L) + np.outer(f, F) + np.outer(h, U)

    wheel_parts = [i for ids in parts for i in ids]
    floor = (points(wheel_parts) @ U).min() if wheel_parts else h[0] - GAME_WHEEL / 2
    if not 0.015 < h[0] - floor < 0.12: floor = h[0] - GAME_WHEEL / 2
    low = {m: (model.points(m) @ U).min() for m in model._points if m not in seen}
    if not low: raise AnswerError("There is nothing left of the robot besides its wheels.")
    below = sorted((m for m in low if low[m] < floor - 0.010), key=low.get)
    if below:
        raise AnswerError(f"The wheels touch the floor at {floor * 1000:.0f} mm along {up}, but these parts reach further down: "
                          + ", ".join(f"{m} ({model.names[m]}, to {low[m] * 1000:.0f} mm)" for m in below[:6])
                          + ". Check up, move the wheels, or repair the model if those parts are in the wrong place or don't belong.")

    pickup, shoot = (None if a.get(k) in (None, "none") else a[k] for k in ("pickup", "shoot"))
    if pickup not in (None, *SIDES): raise AnswerError(f"pickup must be none, {', '.join(SIDES)}.")
    if shoot not in (None, *SIDES, TURRET): raise AnswerError(f"shoot must be none, {', '.join(SIDES)} or {TURRET}.")
    if shoot and not pickup: raise AnswerError("A robot that shoots must also pick up. Set pickup to the side where pieces are loaded.")
    if shoot and not str(a.get("launcher_mount") or "").strip():
        raise AnswerError("Look at what is directly under and around the launcher, then say in launcher_mount what it turns on or what holds it still, and set shoot to match.")
    distance = a.get("distance") or "medium"
    if distance not in DISTANCES: raise AnswerError(f"distance must be {', '.join(DISTANCES)}.")

    k, v, g = (int(np.argmax(np.abs(x))) for x in (L, U, F))
    wheels = [Wheel(tuple(ids), frozenset(m for i in ids for m in model.meshes(i)), c, k, 2 * (h[0] - floor), WHEEL_WIDTH, bool(ids), placed=True)
              for ids, c in zip(parts, C)]
    text = lambda key, n: " ".join(str(a.get(key) or "").split())[:n]
    return Answer(Layout(wheels, k, v, g, up, "", []), up, front, Mechanisms(pickup, shoot, distance),
                  text("name", 40) or fallback_name, text("summary", 400))
