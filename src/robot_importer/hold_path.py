"""Where held pieces sit inside the robot: a low line from the intake, and the next shot up at the shooter.

It is written as the `hold_path` of the pick-up box. Games that don't know it line the pieces up outside the robot instead.
The C# Robot Importer places them the same way (HoldPath.cs). Points here are mm: +X left, +Y up, +Z front.
"""
from __future__ import annotations

import numpy as np

BALL, SPACING, NECTAR = 36, 76, 46  # mm: a pollen's radius, the distance between two that just touch, and a nectar's radius
CELL = 10
ASIDE = 60  # how far from the robot's middle line a channel may be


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


def clear(solid: np.ndarray, r: int) -> np.ndarray:
    """True in every cell with nothing solid within `r` cells."""
    padded = np.pad(solid, r); blocked = np.zeros_like(solid)
    for d in np.argwhere(np.sum((np.indices((2 * r + 1,) * 3) - r) ** 2, axis=0) <= r * r):
        blocked |= padded[tuple(slice(k, k + n) for k, n in zip(d, solid.shape))]
    return ~blocked


def find_channel(tris, solid, lo, hi):
    """The top of the longest upright gap a ball fits through, near the middle line and under the tallest part (the turret or tower)."""
    if not len(tris): return None
    a = tris.reshape(-1, 3); tall = lo[1] + (hi[1] - lo[1]) * 0.8
    cells = np.argwhere(solid); high = cells[lo[1] + (cells[:, 1] + 0.5) * CELL >= tall]
    top = a[a[:, 1] >= tall]
    if not len(high) and not len(top): return None
    ends = np.vstack([top[:, [0, 2]], lo[[0, 2]] + (high[:, [0, 2]] + 0.5) * CELL])
    (x0, z0), (x1, z1) = ends.min(0), ends.max(0)
    mid = (lo[0] + hi[0]) / 2; want_x, want_z = np.clip((x0 + x1) / 2, mid - ASIDE, mid + ASIDE), (z0 + z1) / 2
    nx, ny, nz = solid.shape; px, pz = lo[0] + (np.arange(nx) + 0.5) * CELL, lo[2] + (np.arange(nz) + 0.5) * CELL
    inside = ((px >= lo[0] + BALL) & (px <= hi[0] - BALL))[:, None] & ((pz >= lo[2] + BALL) & (pz <= hi[2] - BALL))[None]
    fits = inside & (np.abs(px - mid) <= ASIDE)[:, None] & ((px >= x0) & (px <= x1))[:, None] & ((pz >= z0) & (pz <= z1))[None]
    aside = np.abs(px - want_x)[:, None] / 2 + np.abs(pz - want_z)[None] / 2
    # Try a gap as wide as a ball first. Soft rollers often reach into a real channel, so a narrower gap counts too if it is long.
    for r in (3, 2, 1):
        need = 2 * SPACING if r == 3 else max(2 * SPACING, (hi[1] - lo[1]) / 2)
        free = clear(solid, r); run = np.zeros((nx, nz), int); best, found = np.zeros((nx, nz)), np.zeros((nx, nz), int)
        for y in range(BALL // CELL, ny - 1 - 2 * BALL // CELL + 1):
            run = np.where(free[:, y], run + 1, 0); score = run * CELL - aside
            better = fits & (run * CELL >= need) & (score > best); best[better], found[better] = score[better], y
        if best.max() > 0:
            x, z = np.unravel_index(best.argmax(), best.shape)
            return np.array([px[x], lo[1] + (found[x, z] + 0.5) * CELL, pz[z]])
    return None


def in_space(solid, lo, hi, shooter, intake, holds: int):
    """Places in a hopper: open, with a floor below and walls around, each piece next to the one before. The first is the closest to
    the shooter; the rest lead back to the intake. None when they don't all fit."""
    def ahead(k, step, far):  # is there something solid within `far` cells that way?
        out = np.zeros_like(solid); n = solid.shape[k]
        for i in range(1, min(far, n - 1) + 1):
            here, there = [slice(None)] * 3, [slice(None)] * 3
            here[k], there[k] = (slice(0, n - i), slice(i, n)) if step > 0 else (slice(i, n), slice(0, n - i))
            out[tuple(here)] |= solid[tuple(there)]
        return out
    floor = ahead(1, -1, 12); walls = sum(ahead(k, s, solid.shape[k]).astype(int) for k in (0, 2) for s in (1, -1))
    thin = clear(solid, 1); edge = BALL // CELL; mid = (lo[0] + hi[0]) / 2
    inner = np.zeros_like(solid); inner[tuple(slice(edge, n - edge) for n in solid.shape)] = True
    for r in (3, 2):
        spots = lo + (np.argwhere(inner & ~solid & clear(solid, r) & floor & (walls >= 3)) + 0.5) * CELL
        if len(spots) < holds: continue
        home = np.linalg.norm(spots - intake, axis=1) + 0.3 * np.abs(spots[:, 0] - mid)
        order = np.argsort(np.linalg.norm(spots - shooter, axis=1), kind="stable")[:400][::10]
        for first in order:
            path = [spots[first]]; free = np.linalg.norm(spots - path[0], axis=1) >= 2 * BALL
            while len(path) < holds:
                step = np.linalg.norm(spots - path[-1], axis=1); near = np.flatnonzero(free & (step <= SPACING * 1.35))
                if len(near):  # nothing in the way from the last one
                    between = path[-1] + (spots[near] - path[-1])[:, None] * np.array([.25, .5, .75])[:, None]
                    c = np.clip(((between - lo) / CELL).astype(int), 0, np.array(solid.shape) - 1)
                    near = near[thin[c[..., 0], c[..., 1], c[..., 2]].all(1)]
                if not len(near): break
                path.append(spots[near[np.argmin((home + step)[near])]]); free &= np.linalg.norm(spots - path[-1], axis=1) >= 2 * BALL
            if len(path) == holds: return sorted(path, key=lambda q: np.linalg.norm(q - path[0]))
    return None


def hold_path(tris, lo, hi, pickup: str, holds: int, shooter=None) -> tuple[list[np.ndarray], str]:
    """(points, how it was found): the piece that is shot next first, the intake end last. `shooter` is where a fixed shooter is: with
    no clear channel the pieces go in the open space between it and the intake."""
    lo, hi = np.array(lo, float), np.array(hi, float); tris = np.asarray(tris, float).reshape(-1, 3, 3)
    solid = solid_grid(tris, lo, hi); mid = (lo + hi) / 2
    found = find_channel(tris, solid, lo, hi); x, z = (found[0], found[2]) if found is not None else (mid[0], mid[2])
    top = max(min(hi[1] - 2 * BALL, found[1] if found is not None else np.inf), BALL + 10)

    inset = BALL + 30; k, sign = {"left": (0, 1), "right": (0, -1), "front": (2, 1), "back": (2, -1)}[pickup]
    inward = np.zeros(3); inward[k] = -sign
    end = np.array([mid[0], 0., mid[2]]); end[k] = (hi if sign > 0 else lo)[k] - sign * inset
    if found is None and shooter is not None:
        open_ = in_space(solid, lo, hi, np.asarray(shooter, float), end + [0, inset, 0], holds)
        if open_: return open_, "open space"
    if found is None:  # something tall elsewhere on the robot must not lift the next shot out of a low chassis
        i, j = (int((c - lo[a]) / CELL) for c, a in ((x, 0), (z, 2)))
        near = np.flatnonzero(solid[max(0, i - 7):i + 8, :, max(0, j - 7):j + 8].any((0, 2)))
        if len(near): top = max(min(top, lo[1] + near[-1] * CELL - BALL), BALL + 10)
    lifted = top >= 3 * BALL + 10  # with no room above the others, the next shot waits in the line too
    queued = max(0, holds - 1) if lifted else holds; length = max(0, queued - 1) * SPACING
    # a turret close to the intake leaves no room before it: the line then runs on underneath
    gate = min(max((np.array([x, 0, z]) - end) @ inward - 2 * BALL, length), hi[k] - lo[k] - 2 * inset)
    step = min(SPACING, gate / (queued - 1)) if queued > 1 else 0
    free = clear(solid, 3); cell = lambda v, axis: int(np.clip((v - lo[axis]) / CELL, 0, solid.shape[axis] - 1))

    def resting(p):  # on whatever is there: a floor plate, a ramp or the field
        for y in np.arange(BALL, min(200, top), 5):
            if free[cell(p[0], 0), cell(y, 1), cell(p[2], 2)]: return np.array([p[0], y, p[2]])
        return np.array([p[0], BALL + 10, p[2]])

    path = ([np.array([x, top, z])] if lifted else []) + [resting(end + inward * (gate - i * step)) for i in range(queued)]
    if gate - max(0, queued - 1) * step > 5 or not queued: path.append(resting(end))  # where a new piece comes in
    return path, "channel" if found is not None else "middle"


def nectar_path(tris, lo, hi, pollen: list[np.ndarray]) -> list[np.ndarray]:
    """A dual-shooter robot keeps nectar apart: up near the top, about half way along the pollen line."""
    lo, hi = np.array(lo, float), np.array(hi, float); solid = solid_grid(np.asarray(tris, float).reshape(-1, 3, 3), lo, hi)
    at = ((pollen[1] + pollen[-1]) / 2 if len(pollen) > 1 else pollen[-1]).copy()
    x, z = (int((at[a] - lo[a]) / CELL) for a in (0, 2))
    near = solid[max(0, x - 10):x + 11, :, max(0, z - 5):z + 6].any((0, 2)); top = int(np.flatnonzero(near)[-1]) if near.any() else 0
    y = lo[1] + top * CELL - NECTAR / 2  # no higher than the parts around it, or it would float over the robot
    free = clear(solid, 4)
    for i in range(top, 0, -1):
        if i * CELL <= 2 * NECTAR + BALL: break
        if free[x, i, z]: y = lo[1] + (i + 0.5) * CELL; break
    return [np.array([at[0], max(y, at[1]), at[2]]), pollen[-1]]


def as_text(path) -> str:
    """The attribute's text. In the frame of the game's boxes the back is +Z."""
    return ";".join(" ".join(f"{round(float(v), 1) + 0:g}" for v in (x, y, -z)) for x, y, z in path)
