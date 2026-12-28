"""Finds what a robot has besides its wheels, from the names, places and shapes of its parts: intake, shooter, turret, a blocker that
slides up, a flip-down bar, a catapult's tray and a carousel's pockets. The C# Robot Importer does the same, and should give the same answers.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .hold_path import BALL
from .parts import SIDES, UP, WAY, Part, Robot3D, words

INTAKE = words(r"intake|collector|sweeper|scoop|claw|grip|gripper|pincher|roller ?bar|spinner|brush")
SHOOTER = words(r"shoot|launch|flywheel|catapult|cannon|turret|outtake|hood|kicker")
DUAL = words(r"dual[ _-]*(shooter|launcher|flywheel)")
FLYWHEEL = words(r"fly ?wheel")
MOST = 4  # game rule: no robot may hold more


@dataclass
class Bar:
    """A flip-down bar. The CAD shows it folded up."""
    parts: list[Part]
    pivot: np.ndarray
    side: str
    degrees: float


@dataclass
class Blocker:
    """Slides up. The CAD shows it lowered."""
    parts: list[Part]
    travel: float


@dataclass
class Turret:
    parts: list[Part]
    pivot: np.ndarray
    rest: float  # the way it faces in the CAD: degrees, 0 = front, + = left
    known: bool


@dataclass
class Found:
    """The best guesses. The app shows them as the first answer to each question."""
    pickup: str = "front"
    shoot: str = "front"  # the side it shoots to; for a turret, the side a fixed shooter would
    sure: bool = False
    why: str = ""
    turret: bool = False
    dual: bool = False
    catapult: bool = False
    has_blocker: bool = False
    intake: list[Part] = field(default_factory=list)
    shooter: list[Part] = field(default_factory=list)
    lanes: tuple | None = None  # ((middle, radius) of the pollen flywheel, the same for nectar)
    turns: Turret | None = None


def side_of(parts, r: Robot3D) -> str | None:
    """The side a group of parts sits on, or None in the middle. The middle one of their places counts, so one odd part doesn't."""
    mid, half = (r.lo + r.hi) / 2, np.maximum(1, (r.hi - r.lo) / 2)
    c = np.sort([p.center - mid for p in parts], axis=0)[len(parts) // 2]
    f, l = c[0] / half[0], c[1] / half[1]
    if max(abs(f), abs(l)) < 0.25: return None
    return toward(f, l)


def toward(f, l) -> str: return ("front" if f > 0 else "back") if abs(f) >= abs(l) else ("left" if l > 0 else "right")


def find(r: Robot3D) -> Found:
    f = Found()
    f.dual = any(DUAL.search(n) for n in r.names)
    f.has_blocker = any("blocker" in p.path.lower() for p in r.parts)
    names = "\n".join(r.names).lower()
    f.catapult = "catapult" in names and "flywheel" not in names
    f.intake = [p for p in r.named(INTAKE) if not SHOOTER.search(p.path)]
    f.pickup = (side_of(f.intake, r) if f.intake else None) or "front"
    f.shooter = r.named(SHOOTER)
    fly = [p for p in r.parts if FLYWHEEL.search(p.label)]
    if len(fly) == 2:  # side by side: the wider one is for nectar, which is bigger
        mid = (r.lo + r.hi) / 2; off = [p.center[1] - mid[1] for p in fly]
        if min(map(abs, off)) > 20 and off[0] * off[1] < 0 and abs(fly[0].size[1] - fly[1].size[1]) > 3:
            pollen, nectar = sorted(fly, key=lambda p: p.size[1])
            f.lanes = tuple((p.center, p.size[2] / 2) for p in (pollen, nectar))
    if f.shooter:
        f.turret = any("turret" in p.path.lower() for p in f.shooter)
        f.shoot, f.sure, f.why = shoot_way(f.shooter, side_of(f.shooter, r))
        f.turns = find_turret(r)
    else: f.why = "no part is named like a shooter, so I used the front"
    return f


# ---- which way a fixed shooter points
HOOD, PIVOT, TRAY = words(r"hood|deflector"), words(r"shaft|pivot|axle|hinge"), words(r"tray|\bcup|basket|bucket|cradle|scoop|pouch|spoon")
FITTING = words(r"motor|servo|belt|pulley|gear|bracket|mount|bearing|screw|bolt|nut|spacer|standoff|sensor")


def shoot_way(shooter: list[Part], sits: str | None) -> tuple[str, bool, str]:
    """(side, sure, why). Where a shooter sits says little: many robots carry it on one side and shoot over the back. The hood says
    more, because a piece leaves along its top end."""
    hoods = []
    for p in shooter:
        if HOOD.search(p.label) and not FITTING.search(p.label):
            s = leans(p.tri)
            if s and s not in hoods: hoods.append(s)
    if len(hoods) == 1: return hoods[0], True, f"the top of its hood leans to the {hoods[0]}"
    cat = [p for p in shooter if "catapult" in p.path.lower() and not FITTING.search(p.label)]
    trays, shafts = ([p for p in cat if x.search(p.label)] for x in (TRAY, PIVOT))
    if not hoods and trays and shafts:  # a catapult's tray swings up and over its shaft
        d = max(shafts, key=lambda p: np.linalg.norm(p.size)).center - max(trays, key=lambda p: p.volume).center
        if max(abs(d[0]), abs(d[1])) > 40:
            over = toward(d[0], d[1]); return over, sits in (None, over), "the catapult swings its tray over its shaft"
    return sits or "front", False, ("its hoods lean different ways" if len(hoods) > 1 else
                                    "it has no hood I could read, so I used the " + ("side it sits on" if sits else "front"))


def leans(tri: np.ndarray) -> str | None:
    """The way the top of a curved plate leans; None when it stands straight, lies flat or its two faces disagree."""
    if not len(tri): return None
    low, high = tri[..., 2].min(), tri[..., 2].max(); tall = high - low
    if tall < 30: return None
    start = high - tall * 0.5
    p, q = tri.reshape(-1, 3), np.roll(tri, -1, axis=1).reshape(-1, 3); rise = q[:, 2] - p[:, 2]
    edges = [[], []]  # both edges of the outline across the top half, seen from the side and from the front
    for i in range(9):  # cut a little in from the top, where a rounded edge or a bolt tab would mislead
        z = start + (high - start) * (0.02 + 0.93 * i / 8)
        cut = ((p[:, 2] - z) * (q[:, 2] - z) <= 0) & (np.abs(rise) >= 1e-9)
        if not cut.any(): continue
        at = p[cut] + (q[cut] - p[cut]) * ((z - p[cut, 2]) / rise[cut])[:, None]
        for k in (0, 1): edges[k].append((z, at[:, k].min(), at[:, k].max()))

    def slope(rows):
        if len(rows) < 4: return 0.
        z, a, b = np.array(rows).T; sa, sb = np.polyfit(z, a, 1)[0], np.polyfit(z, b, 1)[0]
        return 0. if sa * sb <= 0 or min(abs(sa), abs(sb)) < 0.03 else (sa + sb) / 2
    f, l = slope(edges[0]), slope(edges[1])
    return None if max(abs(f), abs(l)) < 0.15 else toward(f, l)


# ---- turret
TURRET, TURRET_DRIVE = words(r"turret|shooter|launcher|flywheel"), words(r"gear|pinion|motor|plate|mount|bearing|bracket")


def find_turret(r: Robot3D) -> Turret | None:
    """The biggest assembly named like one. One that holds a drive wheel isn't among these: that is the robot itself."""
    groups = defaultdict(list)
    for p in r.parts:
        steps = p.path.split("/")[:-1]
        for n in range(1, len(steps) + 1): groups["/".join(steps[:n])].append(p)
    fits = [(k, v) for k, v in groups.items() if len(v) > 1 and TURRET.search(k.split("/")[-1]) and not TURRET_DRIVE.search(k.split("/")[-1])]
    if not fits: return None
    return turret_of(max(fits, key=lambda g: (sum(p.volume for p in g[1]), -len(g[0])))[1])


def turret_of(parts: list[Part]) -> Turret:
    """It turns about its ring gear or bearing: the upright line with the biggest round faces."""
    lines = []
    for c in (c for p in parts for c in p.circles(2) if c.radius >= 35):
        for l in lines:
            if math.dist(l[0], c.at) < 1: l[1] += c.area; break
        else: lines.append([c.at, c.area])
    mid = (np.min([p.lo for p in parts], 0) + np.max([p.hi for p in parts], 0)) / 2
    pivot = np.array([*max(lines, key=lambda l: l[1])[0], mid[2]]) if lines else mid
    # a flywheel sits at the end the piece leaves from, and a camera looks that way
    aim = [p for p in parts if FLYWHEEL.search(p.path)] or [p for p in parts if words(r"limelight|camera|webcam|husky").search(p.path)]
    d = (np.min([p.lo for p in aim], 0) + np.max([p.hi for p in aim], 0)) / 2 - pivot if aim else np.zeros(3)
    known = math.hypot(d[0], d[1]) > 15
    return Turret(parts, pivot, round(math.degrees(math.atan2(d[1], d[0])), 1) if known else 0., known)


# ---- blocker
BLOCKER, RISER = words(r"blocker|shield"), words(r"slide|stage|carriage|elevator|lift")
STAYS_PUT = words(r"guide|servo|motor|pinion|gear|upright|rail|bearing|pulley|belt|screw|bolt|nut|spacer|hub|battery|shaft|tube")


def find_blocker(r: Robot3D) -> Blocker | None:
    """Parts named like one, or tall slides and what sits on their upper half. It goes up until the bottom of the slides reaches the
    lowest guide that holds them."""
    touch = lambda a, b, gap=1.5: bool((a.lo <= b.hi + gap).all() and (b.lo <= a.hi + gap).all())
    risers = [p for p in r.parts if RISER.search(p.label) and not STAYS_PUT.search(p.label) and p.size[2] >= 150 and p.size[2] > 3 * max(p.size[:2])]
    named = [p for p in r.parts if BLOCKER.search(p.path) and not STAYS_PUT.search(p.label)]
    if named: risers = [a for a in risers if any(touch(a, n) for n in named)]
    moves = list(dict.fromkeys(named + risers))
    if not moves: return None
    if not named:
        half = max(p.center[2] for p in risers)
        for m in moves: moves += [p for p in r.parts if p not in moves and not STAYS_PUT.search(p.label) and p.lo[2] > half and touch(p, m)]
    guides = [p for p in r.parts if words("guide|bearing").search(p.label) and any(touch(p, a, 2) for a in risers)]
    travel = min(g.lo[2] for g in guides) - min(a.lo[2] for a in risers) if guides else 0
    return Blocker(moves, round(float(travel if travel >= 50 else usual_travel(moves))))


def usual_travel(parts) -> float:
    """With no guides to go by: 70% of its tallest part, or 200 mm for something flat."""
    tall = max((p.size[2] for p in parts), default=0)
    return round(min(600, tall * 0.7)) if tall >= 150 else 200


# ---- flip-down bar
BAR = words(r"flip.?down|flip.?bar|bar.?arm|knock|(intake|pollen|flower|sweep\w*|drop.?down|fold\w*).?bar\b")
BAR_STAYS = words(r"stop|servo|motor|gear|bracket|bearing|pulley|belt|screw|bolt|nut|camera|bumper|mount|plate")
ROLLER, PULLEY, BELT, STOP = words(r"roller|flap|brush|wheel|spinner"), words(r"pulley|sprocket"), words(r"belt|chain"), words(r"\bstop")


def find_bar(r: Robot3D, pickup: str | None) -> Bar | None:
    return bar_of(r, [p for p in r.parts if BAR.search(p.path) and not BAR_STAYS.search(p.label)], pickup)


def across_axis(side: str) -> int: return 1 if side in ("front", "back") else 0


def bar_of(r: Robot3D, arms: list[Part], pickup: str | None, only: bool = False) -> Bar | None:
    """Works out the rest from the arms: what else swings with them, the hinge and how far. The hinge is the round hole that lines
    up with something outside the arms, because that is what holds the bar on the robot. `only`: nothing else swings."""
    if not arms: return None
    side = pickup if pickup in SIDES else "front"; way, k = WAY[side], across_axis(side); sign = way[1 - k]
    seen = lambda p: (p[1 - k] * sign, p[2])  # from the side: how far out and how high
    span = lambda p: (p.lo[k], p.hi[k])
    lines = lambda p: [(c.at[0] * sign, c.at[1]) for c in p.circles(k)]
    near = lambda a, b: abs(a[0] - b[0]) < 1 and abs(a[1] - b[1]) < 1
    lo, hi = min(span(a)[0] for a in arms) - 2, max(span(a)[1] for a in arms) + 2
    outside = lambda s: s[0] < lo or s[1] > hi
    rest = [(p, l, span(p)) for p in r.parts if p not in arms for l in [lines(p)] if l]
    holes = []
    for h in (h for a in arms for h in lines(a)):
        if not any(near(o, h) for o in holes): holes.append(h)
    if not holes: return None
    # most things outside the arms on the same line; a tie goes to the hole furthest from the bar's free end
    mid = seen(np.mean([a.center for a in arms], 0))
    hinge = max(holes, key=lambda h: (sum(outside(s) and any(near(l, h) for l in ls) for _, ls, s in rest), math.dist(h, mid)))
    # what sits in the arms' other holes, between the arms, swings with them
    moves = list(arms)
    for h in holes:
        if not only and not near(h, hinge): moves += [p for p, ls, s in rest if not outside(s) and p not in moves and not BAR_STAYS.search(p.label) and any(near(l, h) for l in ls)]
    # a belt that runs from the hinge to a roller on the arms swings too, with its pulleys; one that goes down to a motor stays
    for b, bl, bs in rest if not only else []:
        if not BELT.search(b.label) or PULLEY.search(b.label) or outside(bs): continue
        if not all(any(near(l, h) for h in holes) for l in bl) or all(near(l, hinge) for l in bl): continue
        moves.append(b)
        moves += [p for p, ls, s in rest if PULLEY.search(p.label) and p not in moves and s[0] < bs[1] and bs[0] < s[1] and any(near(l, e) for l in ls for e in bl)]
    moves = list(dict.fromkeys(moves))
    pivot = way * hinge[0] + UP * hinge[1]; pivot[k] = (min(span(a)[0] for a in arms) + max(span(a)[1] for a in arms)) / 2
    return Bar(moves, pivot, side, swing(r, arms, moves, hinge, seen, span))


def swing(r, arms, moves, hinge, seen, span) -> float:
    """How many degrees it swings. A stop is a peg beside the hinge: turn the arms until one touches it."""
    hinge = np.array(hinge); rel = lambda p: np.array(seen(p)) - hinge
    stops = [p for p in r.parts if STOP.search(p.label) and p not in moves]; best = 999
    for arm in arms if stops else []:
        pts = np.stack(seen(arm.tri.reshape(-1, 3).T), -1).reshape(-1, 3, 2) - hinge
        a, b = pts.reshape(-1, 2), np.roll(pts, -1, axis=1).reshape(-1, 2)
        n = np.clip((np.linalg.norm(a - b, axis=1) / 2).astype(int), 1, 200)
        t = np.concatenate([np.arange(m + 1) / m for m in n]); i = np.repeat(np.arange(len(n)), n + 1)
        edge = np.unique(np.round(a[i] + (b[i] - a[i]) * t[:, None], 1), axis=0)
        for stop in stops:
            s, w = span(stop), span(arm)
            if s[0] > w[1] or w[0] > s[1]: continue
            c = rel(stop.center); reach = np.min(np.abs(np.array(seen(stop.lo)) - seen(stop.hi))) / 2 + 0.5
            for d in range(5, min(201, best)):
                cos, sin = math.cos(math.radians(d)), math.sin(math.radians(d))
                u = edge[:, 0] * cos + edge[:, 1] * sin - c[0]; z = edge[:, 1] * cos - edge[:, 0] * sin - c[1]
                if (u * u + z * z < reach * reach).any(): best = d; break
    if 20 <= best <= 200: return float(best)
    # no stop found: until its end is about 12 cm off the floor, where a flower's second pollen sits
    tip = max((rel(p.center) for p in moves), key=lambda t: t @ t); size = max(1, np.hypot(*tip))
    want = 90 + math.degrees(math.asin(np.clip((hinge[1] - 120) / size, -1, 1)))
    return float(round(np.clip(want - math.degrees(math.atan2(tip[0], tip[1])), 30, 180)))


def bar_solids(bar: Bar) -> tuple[list, list]:
    """(boxes, rollers): what the bar is made of for the game. A box is (middle, size); a roller is (middle, radius, width)."""
    k = across_axis(bar.side); boxes, rollers = [], []
    for p in bar.parts:
        wide, deep, high = p.size[k], p.size[1 - k], p.size[2]; at = p.center.copy(); round_ = p.circles(k)
        if round_: c = max(round_, key=lambda c: c.area).at; at[1 - k], at[2] = c
        size = max(deep, high)
        is_round = deep >= 40 and high >= 40 and abs(deep - high) <= 0.12 * size and wide >= size and np.linalg.norm(at - p.center) <= 0.1 * size
        if (ROLLER.search(p.label) or round_ and is_round) and 16 <= size <= 160: rollers.append((at, size / 2, wide))
        elif p.size.max() >= 15: boxes.append((p.center, p.size))
    return biggest(boxes, 16), rollers


def blocker_solids(b: Blocker) -> list: return biggest([(p.center, p.size) for p in b.parts if p.size.max() >= 15], 24)


def biggest(boxes, most): return sorted(boxes, key=lambda b: -(b[1][0] * b[1][1] + b[1][1] * b[1][2] + b[1][0] * b[1][2]))[:most]


# ---- places of their own for held pieces
CAROUSEL = words(r"carousel|spindexer|revolver")
NOT_POCKET = words(r"motor|servo|belt|pulley|gear|shaft|plate|bracket|mount|bearing|screw|bolt|nut|spacer|sensor|guard|cover")
APART = 74  # mm between the middles of two pieces that sit side by side


def pockets(r: Robot3D, pickup: str | None, catapult: bool, shooter: list[Part], holds: int = MOST):
    """(places, the first shot first, and what they are) in a catapult's tray or a carousel; None without one."""
    def biggest_named(name, also):
        fits = [p for p in r.parts if name.search(p.label) and not NOT_POCKET.search(p.label) and also(p)]
        return max(fits, key=lambda p: p.size[0] * p.size[1], default=None)
    if catapult:
        tray = biggest_named(TRAY, lambda p: p in shooter or "catapult" in p.path.lower())
        if tray and (rows := in_tray(tray.lo, tray.hi, holds)): return rows, "in the catapult's tray"
    disc = biggest_named(CAROUSEL, lambda p: min(p.size[:2]) >= 120)
    if disc:
        axles = sorted(disc.circles(2), key=lambda c: c.radius)
        mid = np.array([*axles[0].at, 0]) if axles else disc.center
        spots = in_carousel(disc.tri, mid, disc.lo, disc.hi, holds)
        if spots:  # the pocket furthest from the intake is shot first
            way = WAY[pickup if pickup in SIDES else "front"]
            return sorted(spots, key=lambda p: (round(p @ way), -(p @ np.cross(UP, way)))), "in the carousel's pockets"
    return None


def in_tray(lo, hi, holds: int):
    """Rows across the tray's longer way, from the middle out. None if not even one piece fits."""
    size, mid = hi - lo, (lo + hi) / 2; wide = size[1] >= size[0]; k = 1 if wide else 0
    length, depth = size[k], size[1 - k]; across, rows = min(holds, int((length + 4) / APART)), max(1, int((depth + 4) / APART))
    if across < 1 or depth < BALL: return None
    spots = []
    for i in range(holds):
        layer, row, in_row = i // (across * rows), i // across % rows, min(across, holds - i // across * across)
        p = np.zeros(3); p[k] = mid[k] + (i % across - (in_row - 1) / 2) * APART
        p[1 - k] = mid[1 - k] + (row - (min(rows, (holds + across - 1) // across) - 1) / 2) * APART; p[2] = lo[2] + BALL + 3 + layer * 60
        spots.append((i // across, round(abs(p[k] - mid[k])), i, p))
    return [s[3] for s in sorted(spots, key=lambda s: s[:3])]


def in_carousel(tri, axle, lo, hi, holds: int):
    """The evenly spaced gaps around a carousel's axle that a ball fits in. None if there are none."""
    height, outer = lo[2] + BALL - 3, max(hi[0] - lo[0], hi[1] - lo[1]) / 2
    a, u, v = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    longest = np.max([np.linalg.norm(e, axis=1) for e in (u, v, u - v)], axis=0)
    dots = []  # its outline at the height of a ball's middle, seen from above
    for i, n in enumerate(np.clip(np.ceil(longest / 3).astype(int), 1, 200)):
        if min(tri[i, :, 2]) > height + 12 or max(tri[i, :, 2]) < height - 12: continue
        p, q = np.indices((n + 1, n + 1)); keep = p + q <= n
        s = a[i] + u[i] * (p[keep] / n)[:, None] + v[i] * (q[keep] / n)[:, None]
        dots.append(np.round(s[np.abs(s[:, 2] - height) < 12][:, :2] - axle[:2]))
    dots = np.unique(np.vstack(dots), axis=0) if dots else np.zeros((0, 2))
    if not len(dots): return None
    best, turn, out = 0., 0., 0.
    for d in np.arange(BALL + 4, outer + 5.001, 2):
        for t in range(0, 360 // holds, 3):
            angles = np.radians(t + 360 / holds * np.arange(holds)); at = d * np.c_[np.cos(angles), np.sin(angles)]
            # a gap that is wide enough: the one closest to the axle wins
            least = min(np.sqrt(((dots[:, None] - at) ** 2).sum(-1).min()), BALL - 1)
            if least > best + 0.01: best, turn, out = least, t, d
    if best < BALL - 8: return None  # soft fingers may touch a ball, but this is no pocket
    angles = np.radians(turn + 360 / holds * np.arange(holds))
    return [np.array([axle[0] + out * np.cos(t), axle[1] + out * np.sin(t), height]) for t in angles]


__all__ = ["Bar", "Blocker", "Found", "Turret", "bar_of", "bar_solids", "blocker_solids", "find", "find_bar", "find_blocker", "pockets", "turret_of", "usual_travel"]
