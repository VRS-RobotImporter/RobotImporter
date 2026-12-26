"""Where held pieces sit inside the robot: a low line from the intake to the middle, and the next shot above it.

It is written as the `hold_path` of the pick-up box. Games that don't know it line the pieces up outside the robot instead.
"""
from __future__ import annotations

import numpy as np

BALL, SPACING = 36, 76  # mm: a pollen's radius, and the distance between two that just touch
CELL = 10
ASIDE = 60  # how far from the launch point the next shot may wait
EDGE = BALL + 30  # how far inside the robot's edge the line starts


def solid_grid(tris: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """True in every cell that a triangle (n, 3 corners, xyz) passes through."""
    grid = np.zeros(((hi - lo) / CELL).astype(int) + 1, bool)
    if not len(tris): return grid
    a, u, v = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    longest = np.max([np.linalg.norm(e, axis=1) for e in (u, v, u - v)], axis=0)
    steps = np.maximum(1, np.ceil(longest / CELL)).astype(int)
    for n in np.unique(steps):
        same = np.flatnonzero(steps == n)
        p, q = (c[np.add(*np.indices((n + 1, n + 1))) <= n] / n for c in np.indices((n + 1, n + 1)))
        for some in np.array_split(same, len(same) * len(p) // 2_000_000 + 1):
            s = a[some, None] + u[some, None] * p[:, None] + v[some, None] * q[:, None]
            i = ((s.reshape(-1, 3) - lo) / CELL).astype(int)
            i = i[((i >= 0) & (i < grid.shape)).all(1)]
            grid[tuple(i.T)] = True
    return grid


def room_for_a_ball(solid: np.ndarray) -> np.ndarray:
    """True in every cell where a ball's centre fits without touching anything."""
    r = BALL // CELL
    padded = np.pad(solid, r); blocked = np.zeros_like(solid)
    for d in np.argwhere(np.sum((np.indices((2 * r + 1,) * 3) - r) ** 2, axis=0) <= r * r):
        blocked |= padded[tuple(slice(k, k + n) for k, n in zip(d, solid.shape))]
    return ~blocked


def hold_path(tris, lo, hi, pickup: str, holds: int) -> list[np.ndarray]:
    """Points in mm (+X left, +Y up, +Z front): the piece shot next first, the intake end last."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    solid = solid_grid(np.asarray(tris, float).reshape(-1, 3, 3), lo, hi); free = room_for_a_ball(solid)
    cell = lambda p: tuple(np.clip(((np.asarray(p) - lo) / CELL).astype(int), 0, np.array(solid.shape) - 1))

    k, sign = {"left": (0, 1), "right": (0, -1), "front": (2, 1), "back": (2, -1)}[pickup]
    inward = np.zeros(3); inward[k] = -sign
    start = (lo + hi) / 2; start[k] = (hi if sign > 0 else lo)[k] - sign * EDGE
    across = max(0., hi[k] - lo[k] - 2 * EDGE)  # as far as the line can go

    def resting(p):  # on whatever is there: a floor plate, a ramp or the field
        x, _, z = cell(p)
        for y in np.arange(BALL, min(200, hi[1] - BALL), CELL / 2):
            if free[x, cell((0, y, 0))[1], z]: return np.array([p[0], y, p[2]])
        return np.array([p[0], BALL + 10, p[2]])

    # The next shot waits near the launch point, as high as a ball fits, but lower than the parts around it.
    low, best, shot = 2 * SPACING, 0., None
    for x in np.arange(-ASIDE, ASIDE + 1, CELL):
        for z in np.arange(-ASIDE, ASIDE + 1, CELL):
            if not (lo[0] + BALL <= x <= hi[0] - BALL and lo[2] + BALL <= z <= hi[2] - BALL): continue
            i, _, j = cell((x, 0, z))
            near = solid[max(0, i - 7):i + 8, :, max(0, j - 7):j + 8].any((0, 2))
            if not near.any(): continue
            top = lo[1] + np.flatnonzero(near)[-1] * CELL - BALL
            for y in np.arange(top, low, -CELL):
                if free[cell((x, y, z))]:
                    score = y - np.hypot(x, z)
                    if score > best: best, shot = score, np.array([x, y, z])
                    break

    queued = holds if shot is None else holds - 1  # with no room up there, they all wait in the line
    length = max(0, queued - 1) * SPACING
    to_shot = abs((shot if shot is not None else np.zeros(3))[k] - start[k]) - (SPACING if shot is not None else 0)
    gate = min(max(to_shot, length), across)
    step = min(SPACING, gate / (queued - 1)) if queued > 1 else 0
    path = [shot] if shot is not None else []
    path += [resting(start + inward * (gate - i * step)) for i in range(queued)]
    if gate - max(0, queued - 1) * step > 5: path.append(resting(start))  # where a new piece comes in
    return path


def as_text(path) -> str:
    """The attribute's text. In the frame of the game's boxes the back is +Z."""
    return ";".join(" ".join(f"{round(float(v), 1) + 0:g}" for v in (x, y, -z)) for x, y, z in path)
