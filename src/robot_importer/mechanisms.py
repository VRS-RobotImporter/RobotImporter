"""Adds picking up, shooting and the parts that move to a finished game folder.

The game doesn't simulate rollers or flywheels. A robot picks up with an invisible box: while the intake motor runs, pollen
touching the box is held. (When tested, the website's game left nectar on the floor.) It shoots by pushing held pieces out of a second box, along that box's forward axis.
So two boxes and two motors are all it takes, and the robot's size says where the boxes go. The downloaded game also turns turrets,
slides blockers and swings flip-down bars: those are the last triangles of the body's shape, and a tag says how they move.
The C# Robot Importer writes the same things (Mechanisms.cs).
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .checks import stl_points
from .hold_path import NECTAR, as_text, hold_path, keep_inside, nectar_path, outside
from .movers import (MOST, Bar, Blocker, Turret, bar_of, bar_solids, blocker_solids, find, find_bar, find_blocker, pockets,
                     turret_of, usual_travel)
from .parts import SIDES, Robot3D, words

TURRET = "turret"
# Metres from the middle of the robot to the hive. "medium" is where the robot starts, facing its raised bin.
DISTANCES = {"near": 0.65, "medium": 1.03, "far": 1.5}
INTAKE_SLOT, SHOOTER_SLOT, NECTAR_SLOT = 4, 5, 6  # the game runs slot 4 with R / F, slot 5 with V / C and slot 6 with T / G
LAST_SLOT = 7
HOLDS = MOST  # like the built-in robots, and the most the game can preload

# Millimetres
REACH_OUT, REACH_IN = 130, 80  # how far the pick-up box goes past the robot's edge, and back under it
INTAKE_HEIGHT = 200
ABOVE_ROBOT = 60  # pieces are held and launched above the robot, so they can't hit it on the way out
WHEEL_RADIUS, WHEEL_HALF_WIDTH = 48, 20

# The raised bin in BioBuzz, in metres. Its opening leans back: the top edge is further in than the lip.
LIP_HEIGHT, TOP_HEIGHT, TOP_SETBACK, BIN_WIDTH = 1.343, 1.657, 0.183, 0.42
CATAPULT_PEAK = 2.0  # a catapult throws in a higher arc
PEAK = 1.61  # as high as a ball can fly and still pass under the top edge, which forgives the most in distance
OVER_LIP = 0.24  # height above the lip when shot from exactly the chosen distance, which leaves room to stand too near or too far
POLLEN_MASS, NECTAR_MASS, GRAVITY, DRAG, TICK = 0.002973, 0.004628, 9.81, 0.09, 0.01  # the game's own numbers (kg, m/s2, 1/s, s)
TURRET_SPEED, BAR_SPEED, BLOCKER_SPEED = 180, 270, 400  # degrees and millimetres per second


@dataclass(frozen=True)
class Mechanisms:
    """What the robot has. None (or "auto" for a side) means: work it out from the CAD."""
    pickup: str | None = None  # a side, "auto", or None if it doesn't pick up
    shoot: str | None = None  # a side, TURRET, "auto" or None if it doesn't shoot
    distance: str = "medium"
    website: bool = False  # its game can't turn, slide or swing anything, or use two shooters: leave all that out
    dual: bool | None = None  # a second shooter, for nectar
    catapult: bool | None = None
    turret_range: str = "360"  # or "from..to" in degrees: 0 = front, + = left
    turret_aim: str = "auto"  # "auto": the game turns it. "front": always one way. "game": the older way, for a patched website
    turret_faces: str | None = None  # the side it faces in the CAD
    turret_parts: tuple[int, ...] | None = None  # objects in the model
    bar: bool | None = None
    bar_parts: tuple[int, ...] | None = None
    bar_only: bool = False  # exactly those parts swing, and nothing that is attached to them
    bar_degrees: float | None = None
    blocker: bool | None = None
    blocker_parts: tuple[int, ...] | None = None
    blocker_travel: float | None = None  # mm
    mecanum: bool | None = None
    held: tuple[tuple[float, float, float], ...] | None = None  # the team's own places for held pieces: forward, left, up in mm
    nectar_holds: int = 1


@dataclass
class Plan:
    """The answers and the guesses put together: everything add_mechanisms needs. Points are in the robot frame (parts.py)."""
    m: Mechanisms
    side: str = "front"  # the way the shot goes; a turret in a game that can't turn it uses this too
    sure: bool = True
    why: str = ""
    turns: Turret | None = None
    bar: Bar | None = None
    blocker: Blocker | None = None
    lanes: tuple | None = None
    shooter_at: np.ndarray | None = None
    pockets: tuple | None = None
    mecanum: bool = True
    body_share: float = 0.93
    tri: np.ndarray | None = None  # the robot's shape in full detail; None: what the game folder has
    skip: tuple[int, ...] = ()
    notes: tuple[str, ...] = ()

    def moving(self) -> dict[str, list[int]]:
        """The objects that move, in the order the game takes them off the end of the body's shape, last first."""
        return {k: [p.index for p in v.parts] if v else [] for k, v in (("bar", self.bar), ("blocker", self.blocker), ("turret", self.turns))}


def turret_range(text: str) -> str | None:
    """"none", "360" or "from..to". One number is the whole turn, centred on the front. None if it can't be read."""
    t = re.sub(r"°|degrees", "", text.strip().lower()).strip()
    if t in ("none", "no"): return "none"
    if t == "full": return "360"
    number = r"[+-]?\d+(?:\.\d*)?"
    if re.fullmatch(number, t):
        a = float(t); return None if not 0 < a <= 360 else "360" if a == 360 else f"{-a / 2:g}..{a / 2:g}"
    m = re.fullmatch(rf"({number}?)\s*(?:\.\.|to)\s*({number})", t)
    if not m: return None
    a, b = float(m[1]), float(m[2])
    if a >= b or b - a > 360 or a < -360 or b > 360: return None
    return "360" if b - a == 360 else f"{a:g}..{b:g}"


def facing(turret: str) -> str:
    """The side a turret shoots to in a game that can't turn it: the front if it reaches it, or the side nearest the middle of its range."""
    if turret in ("360", "none"): return "front"
    a, b = map(float, turret.split(".."))
    if any(a <= z <= b for z in (-360, 0, 360)): return "front"
    return ("front", "left", "back", "right")[round((a + b) / 2 / 90) % 4]


def make_plan(r: Robot3D, m: Mechanisms) -> Plan:
    f = find(r); notes = []
    if not m.pickup: m = replace(m, shoot=None)
    pickup = f.pickup if m.pickup == "auto" else m.pickup
    sure, why, shoot = True, "", m.shoot
    if shoot == "auto": shoot, sure, why = (TURRET, True, "") if f.turret else (f.shoot, f.sure, f.why)
    m = replace(m, pickup=pickup, shoot=shoot, dual=f.dual if m.dual is None else m.dual, catapult=f.catapult if m.catapult is None else m.catapult)
    p = Plan(m, shoot if shoot in SIDES else facing(m.turret_range), sure, why, lanes=f.lanes, mecanum=r.mecanum if m.mecanum is None else m.mecanum,
             body_share=r.body_share, tri=r.tri, skip=tuple(r.left_out))
    if m.website:  # one shooter that shoots one way, and nothing that moves
        if shoot == TURRET and m.turret_aim != "game": m = replace(m, shoot=p.side)
        p.m = replace(m, dual=False); return p
    shot = [q for q in f.shooter if words("wheel").search(q.label)] or f.shooter
    if shot: p.shooter_at = (np.min([q.lo for q in shot], 0) + np.max([q.hi for q in shot], 0)) / 2

    if shoot == TURRET and m.turret_aim == "auto" and m.turret_range != "none":
        p.turns = turret_of(r.by_index(m.turret_parts)) if m.turret_parts else f.turns
        if p.turns and m.turret_faces: p.turns.rest = float({"front": 0, "left": 90, "back": 180, "right": -90}[m.turret_faces])
        if not p.turns: notes.append("I couldn't tell which parts are the turret, so it won't turn in the game and shoots one way.")
    taken = {q.index for q in p.turns.parts} if p.turns else set()
    if m.blocker or m.blocker_parts or m.blocker is None and f.has_blocker:
        chosen = r.by_index(m.blocker_parts or ())
        p.blocker = Blocker(chosen, usual_travel(chosen)) if chosen else find_blocker(r)
        if p.blocker:
            p.blocker.parts = [q for q in p.blocker.parts if q.index not in taken]; taken |= {q.index for q in p.blocker.parts}
            if m.blocker_travel: p.blocker.travel = m.blocker_travel
        if not p.blocker or not p.blocker.parts: p.blocker = None; notes.append("I couldn't tell which parts slide up as the blocker, so it stays still in the game.")
    if m.bar is not False:
        p.bar = bar_of(r, r.by_index(m.bar_parts), pickup, m.bar_only) if m.bar_parts else find_bar(r, pickup)
        if p.bar:
            p.bar.parts = [q for q in p.bar.parts if q.index not in taken]
            if m.bar_degrees: p.bar.degrees = m.bar_degrees
        if not p.bar or not p.bar.parts:
            p.bar = None
            if m.bar or m.bar_parts: notes.append("I couldn't tell which parts swing down as the flip-down bar, or where its hinge is, so it stays folded in the game.")
    if pickup and not m.dual and shoot != TURRET: p.pockets = pockets(r, pickup, m.catapult, f.shooter, HOLDS)
    p.notes = tuple(notes); return p


def robot_bounds(folder: Path, root: ET.Element) -> tuple[np.ndarray, np.ndarray]:
    """Corners of the robot in mm (+X left, +Y up, +Z front), wheels included: they have no shape file."""
    points = [p for p in map(stl_points, folder.glob("*.stl")) if len(p)]
    for j in root.findall("joint"):
        if j.find("wheel") is None: continue
        c = np.array([float(v) for v in j.find("origin").get("xyz").split()]) * 10
        size = np.array([WHEEL_HALF_WIDTH, WHEEL_RADIUS, WHEEL_RADIUS])
        points.append(np.array([c - size, c + size]))
    all_ = np.vstack(points) * [-1, 1, -1]  # in the file, left is -X and front is -Z
    return all_.min(0), all_.max(0)


def robot_triangles(folder: Path) -> np.ndarray:
    """Every corner of every triangle, in the same frame as robot_bounds."""
    return np.vstack([np.zeros((0, 3)), *map(stl_points, sorted(folder.glob("*.stl")))]) * [-1, 1, -1]


def intake_box(lo, hi, side: str) -> tuple[np.ndarray, np.ndarray]:
    """(centre, size) of a box along one whole side of the robot."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    k = 0 if side in ("left", "right") else 2
    if side in ("left", "front"): lo[k], hi[k] = hi[k] - REACH_IN, hi[k] + REACH_OUT
    else: lo[k], hi[k] = lo[k] - REACH_OUT, lo[k] + REACH_IN
    lo[1], hi[1] = 0, INTAKE_HEIGHT
    return (lo + hi) / 2, hi - lo


def fly(across: float, up: float, height: float, until: float) -> np.ndarray:
    """(distance, height) of a ball at every game tick, until it falls to the height `until`."""
    x, y, path = 0.0, height, [(0.0, height)]
    while up > 0 or y > until:
        up -= GRAVITY * TICK; across *= 1 - DRAG * TICK; up *= 1 - DRAG * TICK
        x += across * TICK; y += up * TICK; path.append((x, y))
    return np.array(path)


def lob(distance: float, height: float, top: float = PEAK) -> tuple[float, float]:
    """(speed, angle in degrees) of a shot from `height` that drops into the raised bin `distance` away, in metres."""
    peak = max(top, height + 0.1)
    slow, fast = 0.0, 10.0
    for _ in range(30):
        up = (slow + fast) / 2
        if fly(0, up, height, peak)[:, 1].max() < peak: slow = up
        else: fast = up
    across = distance / fly(1, up, height, LIP_HEIGHT + OVER_LIP)[-1, 0]  # distance grows in step with speed
    return math.hypot(across, up), math.degrees(math.atan2(up, across))


def scores(distance: float, height: float, speed: float, angle: float) -> bool:
    """Does the shot go into the raised bin, clear of both edges?"""
    a = math.radians(angle); path = fly(speed * math.cos(a), speed * math.sin(a), height, 1.2); fall = path[path[:, 1].argmax():]
    edge = np.array([TOP_SETBACK, TOP_HEIGHT - LIP_HEIGHT]); size = np.hypot(*edge); off = fall - [distance, LIP_HEIGHT]
    past = np.flatnonzero(off @ [edge[1], -edge[0]] > 0)
    return bool(len(past)) and 0.036 < off[past[0]] @ edge / size < size - 0.036


def shot(distance: float, height: float, catapult: bool = False) -> tuple[float, float]:
    """(speed, angle). A catapult's goes as high as it can and still score from 10 cm nearer or further."""
    if catapult:
        for top in np.arange(CATAPULT_PEAK, PEAK, -0.05):
            s, a = lob(distance, height, top)
            if all(scores(distance + off, height, s, a) for off in (-0.1, 0, 0.1)): return s, a
    return lob(distance, height)


def aim(side: str, angle: float) -> tuple[float, float, float, float]:
    """Quaternion (x y z w) that points a box's forward axis to `side`, tilted `angle` degrees up."""
    turn = math.radians({"front": 180, "left": 90, "back": 0, "right": 270}[side]) / 2
    tilt = math.radians(-angle) / 2
    return (math.cos(turn) * math.sin(tilt), math.sin(turn) * math.cos(tilt),
            -math.sin(turn) * math.sin(tilt), math.cos(turn) * math.cos(tilt))


def _numbers(values) -> str: return " ".join(f"{round(v, 5) + 0:g}" for v in values)


def _box(root, name, centre, size, rotation=(0, 0, 0, 1)) -> ET.Element:
    box = ET.SubElement(root, "collider", name=name, group="0")
    ET.SubElement(box, "parent", link="unitycomp_0")
    # Boxes use a different frame from the shapes and wheels: the back is +Z in both, but here left is +X.
    ET.SubElement(box, "origin", xyz=_numbers((centre[0], centre[1], -centre[2])), rpy=_numbers(rotation), scale=_numbers(size))
    return box


def _run_by(action, motor):  # without the `condition` attribute the robot won't open
    ET.SubElement(action, "condition", {"type": "motor", "name": motor, "condition": "=", "pow_pos": "1"})


def add_mechanisms(folder, what: Mechanisms | Plan, triangles: dict[str, int] | None = None) -> list[str]:
    """`triangles`: how many at the end of the body's shape belong to the bar, the blocker and the turret, in that order.
    Returns lines that say where things went."""
    folder = Path(folder); plan = what if isinstance(what, Plan) else Plan(what, what.shoot if what.shoot in SIDES else facing(what.turret_range))
    m, triangles, told = plan.m, triangles or {}, list(plan.notes)
    if not m.pickup and not any(triangles.values()): return told  # nothing to add
    path = folder / "robotfile.urdf"; root = ET.parse(path).getroot()
    lo, hi = robot_bounds(folder, root); tris = robot_triangles(folder) if plan.tri is None else plan.tri[:, :, [1, 2, 0]]
    luf = lambda p: np.array([p[1], p[2], p[0]], float)  # from the robot frame
    dual = bool(m.dual and m.shoot); lanes = plan.lanes if dual and m.shoot != TURRET else None
    turns = plan.turns if triangles.get("turret") else None

    motors = []
    def motor(name):
        if INTAKE_SLOT + len(motors) > LAST_SLOT: return ""  # no slot left: the game still moves it with its key
        e = ET.SubElement(root, "motor", name=name, index=str(INTAKE_SLOT + len(motors)), brand="3", ratio="20"); motors.append(name)
        ET.SubElement(e, "override", rpm="300", torque="297.4", encoder="560"); ET.SubElement(e, "powered", joints="")
        return name
    if m.pickup:
        motor("intake")
        if m.shoot: motor("shooter")
        if dual: motor("nectarShooter")
    if turns: motor(TURRET)
    # programs can run these too when a slot is free: + raises or lowers it, - puts it back
    blocker_motor = motor("blocker") if triangles.get("blocker") else ""
    bar_motor = motor("flipBar") if triangles.get("bar") else ""

    if m.pickup: told += _boxes(root, plan, lo, hi, tris, luf, dual, lanes, turns)
    tenth = lambda *v: " ".join(f"{round(float(x), 1) + 0:g}" for x in v)
    solid = lambda c, s, thin: tenth(c[0], c[1], -c[2], *np.maximum(thin, s))
    if turns:
        ends = ("", "") if m.turret_range == "360" else m.turret_range.split(".."); c = luf(turns.pivot)
        ET.SubElement(root, "turret", link="unitycomp_0", triangles=str(triangles["turret"]), pivot=_numbers((c[0], c[1], -c[2])), rest=f"{turns.rest:g}",
                      lower=ends[0], upper=ends[1], speed=str(TURRET_SPEED), motor=TURRET)
        told.append(f"The turret turns {'all the way round' if m.turret_range == '360' else m.turret_range + ' degrees'} and faces {turns.rest:g} degrees from the front in the CAD.")
    if triangles.get("blocker"):
        # a fast piece would pass through a box thinner than 20 mm between two game ticks
        ET.SubElement(root, "blocker", link="unitycomp_0", triangles=str(triangles["blocker"]), travel=f"{plan.blocker.travel:g}", speed=str(BLOCKER_SPEED),
                      motor=blocker_motor, boxes=";".join(solid(luf(c), luf(s), 20) for c, s in blocker_solids(plan.blocker)))
        told.append(f"The blocker slides up {plan.blocker.travel:.0f} mm.")
    if triangles.get("bar"):
        b = plan.bar; boxes, rollers = bar_solids(b); c = luf(b.pivot)
        ET.SubElement(root, "flipbar", link="unitycomp_0", triangles=str(triangles["bar"]), pivot=tenth(c[0], c[1], -c[2]), side=b.side, down=f"{b.degrees:g}",
                      speed=str(BAR_SPEED), motor=bar_motor, boxes=";".join(solid(luf(p), luf(s), 10) for p, s in boxes),
                      rollers=";".join(tenth(p[1], p[2], -p[0], r, w) for p, r, w in rollers))
        told.append(f"The flip-down bar swings {b.degrees:.0f} degrees to the {b.side}.")

    ET.indent(root, "\t")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return told


def _boxes(root, plan: Plan, lo, hi, tris, luf, dual, lanes, turns) -> list[str]:
    m, side = plan.m, plan.side
    nectar = min(max(m.nectar_holds, 1), HOLDS - 1) if dual else 0; pollen = HOLDS - nectar
    held, how = hold_path(tris, lo, hi, m.pickup, HOLDS, luf(plan.shooter_at) if plan.shooter_at is not None and m.shoot != TURRET and not dual else None)
    how = {"channel": "in a clear path up to the shooter", "open space": "in the open space between the intake and the shooter", "middle": "in the robot's middle, because I found no clear path"}[how]
    if turns: held[0] = np.array([luf(turns.pivot)[0], held[0][1], luf(turns.pivot)[2]])  # the next shot waits where the turret turns
    if plan.pockets and not dual and m.shoot != TURRET: held, how = [luf(p) for p in plan.pockets[0]], plan.pockets[1]

    def behind(lane, ball):  # two lanes: the next piece of each kind waits behind its own flywheel
        k, sign = {"front": (2, -1), "back": (2, 1), "left": (0, -1), "right": (0, 1)}[side]
        c = luf(lane[0]); c[k] += sign * (lane[1] + ball * 0.9); return c
    if lanes: held[0] = behind(lanes[0], 36)
    if m.held:
        if len(m.held) < pollen: raise ValueError(f"--held has {len(m.held)} place(s), but the robot holds {pollen} pollen: give one for each.")
        held, how = [luf(p) for p in m.held], "where you put them"; shows = outside(tris, lo, hi, held, pollen, m.pickup)
    else: shows = keep_inside(tris, lo, hi, held, HOLDS, m.pickup, 0 if plan.pockets and not dual and m.shoot != TURRET else 6)

    # On the website: no limit on the kind of piece and no places inside, which its game doesn't know.
    def intake(name, holds, kind, places):
        box = _box(root, name, *intake_box(lo, hi, m.pickup))
        # <store> has to come first, or the game holds one piece whatever the limit says
        ET.SubElement(box, "store", {"limit": str(holds), **({"shared": str(HOLDS)} if dual else {}), "type": "pile", "stack_direction": "0 60 0",
                                     **({} if m.website else {"hold_path": as_text(places)})})
        _run_by(ET.SubElement(box, "intake", {"delay": "0.2", **({} if m.website else {"pieces": kind})}), "intake")

    top = hi[1] + ABOVE_ROBOT; speed, angle = shot(DISTANCES[m.distance], top / 1000, m.catapult) if m.shoot else (0, 0); way = side
    if m.shoot == TURRET and m.turret_aim == "game":
        # Pushing backwards out of a box that points down tells the patched game to add the sideways push itself. The upward push is
        # the same for every distance.
        speed *= -math.sin(math.radians(angle)); way, angle = "front", -90
    axle = luf(turns.pivot) if turns else np.zeros(3)

    def shooter(name, by, mass, lane):
        x = luf(lane[0])[0] if lane and side in ("front", "back") else axle[0]
        box = _box(root, name, (x, top, axle[2]), (50, 50, 50), aim(way, angle))
        # the game uses only the first number: the push, which is speed times mass
        _run_by(ET.SubElement(box, "output", delay="0.5", velocity=f"{speed * mass:.5f} 0 0", velocityMotor=""), by)

    # each intake right before its shooter: the game pairs them in order
    intake("Intake", pollen, "Pollen", held)
    if m.shoot: shooter("Shooter", "shooter", POLLEN_MASS, lanes and lanes[0])
    if dual:
        places = nectar_path(tris, lo, hi, held)
        if lanes: places[0] = behind(lanes[1], NECTAR)
        keep_inside(tris, lo, hi, places, 1, m.pickup)
        intake("Nectar Intake", nectar, "Nectar", places)
        shooter("Nectar Shooter", "nectarShooter", NECTAR_MASS, lanes and lanes[1])
    if m.website: return []
    warn = "check your numbers for it" if m.held else "no parts are around it"
    return [f"Held pieces sit {how}: " + "; ".join(",".join(f"{v:.0f}" for v in (p[2], p[0], p[1])) for p in held[:pollen]) + " (forward,left,up in mm)."] + (
        [f"Piece {' and '.join(map(str, shows))} may show outside the robot: {warn}."] if shows else [])
