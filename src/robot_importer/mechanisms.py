"""Adds "picks up on this side" and "shoots that way" to a finished game folder.

The game doesn't simulate rollers or flywheels. A robot picks up with an invisible box: while the intake motor runs, pollen
touching the box is held. (When tested, the website's game left nectar on the floor.) It shoots by pushing held pieces out of a second box, along that box's forward axis.
So two boxes and two motors are all it takes, and the robot's size says where the boxes go.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .checks import stl_points
from .hold_path import as_text, hold_path

SIDES = ("front", "back", "left", "right")
TURRET = "turret"  # shoots at the closer of its team's two bins, whichever way the robot faces
# Metres from the middle of the robot to the hive. "medium" is where the robot starts, facing its raised bin.
DISTANCES = {"near": 0.65, "medium": 1.03, "far": 1.5}
INTAKE_SLOT, SHOOTER_SLOT = 4, 5  # the game runs slot 4 with R / F and slot 5 with V / C
HOLDS = 4  # like the built-in robots, and the most the game can preload

# Millimetres
REACH_OUT, REACH_IN = 130, 80  # how far the pick-up box goes past the robot's edge, and back under it
INTAKE_HEIGHT = 200
ABOVE_ROBOT = 60  # pieces are held and launched above the robot, so they can't hit it on the way out
WHEEL_RADIUS, WHEEL_HALF_WIDTH = 48, 20

# The raised bin in BioBuzz, in metres. Its opening leans back: the top edge is further in than the lip.
LIP_HEIGHT, TOP_HEIGHT, TOP_SETBACK, BIN_WIDTH = 1.343, 1.657, 0.183, 0.42
PEAK = 1.61  # as high as a ball can fly and still pass under the top edge, which forgives the most in distance
OVER_LIP = 0.24  # height above the lip when shot from exactly the chosen distance, which leaves room to stand too near or too far
POLLEN_MASS, GRAVITY, DRAG, TICK = 0.002973, 9.81, 0.09, 0.01  # the game's own numbers (kg, m/s2, 1/s, s)


@dataclass(frozen=True)
class Mechanisms:
    pickup: str | None = None  # a side, or None if it doesn't pick up
    shoot: str | None = None  # a side, or TURRET
    distance: str = "medium"  # not used by a turret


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


def lob(distance: float, height: float) -> tuple[float, float]:
    """(speed, angle in degrees) of a shot from `height` that drops into the raised bin `distance` away, in metres."""
    peak = max(PEAK, height + 0.1)
    slow, fast = 0.0, 10.0
    for _ in range(30):
        up = (slow + fast) / 2
        if fly(0, up, height, peak)[:, 1].max() < peak: slow = up
        else: fast = up
    across = distance / fly(1, up, height, LIP_HEIGHT + OVER_LIP)[-1, 0]  # distance grows in step with speed
    return math.hypot(across, up), math.degrees(math.atan2(up, across))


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


def add_mechanisms(folder, m: Mechanisms) -> None:
    folder = Path(folder)
    if not m.pickup: return  # nothing to shoot either
    path = folder / "robotfile.urdf"; root = ET.parse(path).getroot()
    lo, hi = robot_bounds(folder, root)

    for name, slot in [("intake", INTAKE_SLOT)] + ([("shooter", SHOOTER_SLOT)] if m.shoot else []):
        motor = ET.SubElement(root, "motor", name=name, index=str(slot), brand="3", ratio="20")
        ET.SubElement(motor, "override", rpm="300", torque="297.4", encoder="560")
        ET.SubElement(motor, "powered", joints="")

    box = _box(root, "Intake", *intake_box(lo, hi, m.pickup))
    # <store> has to come first, or the game holds one piece whatever the limit says
    ET.SubElement(box, "store", limit=str(HOLDS), type="pile", stack_direction="0 60 0",
                  hold_path=as_text(hold_path(robot_triangles(folder), lo, hi, m.pickup, HOLDS)))
    _run_by(ET.SubElement(box, "intake", delay="0.2"), "intake")
    if m.shoot:
        top = hi[1] + ABOVE_ROBOT
        speed, angle = lob(DISTANCES[m.distance], top / 1000)
        if m.shoot == TURRET:
            # Pushing backwards out of a box that points down tells the patched game to add the sideways push itself
            # (patchGame.mjs in vrobotsim.online). The upward push is the same for every distance.
            speed *= -math.sin(math.radians(angle)); side, angle = "front", -90
        else: side = m.shoot
        box = _box(root, "Shooter", (0, top, 0), (50, 50, 50), aim(side, angle))
        # the game uses only the first number: the push, which is speed times mass
        _run_by(ET.SubElement(box, "output", delay="0.5", velocity=f"{speed * POLLEN_MASS:.5f} 0 0", velocityMotor=""), "shooter")

    ET.indent(root, "\t")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
