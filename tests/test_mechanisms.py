import xml.etree.ElementTree as ET

import numpy as np
import pytest

from robot_importer.hold_path import BALL, as_text, hold_path
from robot_importer.mechanisms import (DISTANCES, LIP_HEIGHT, POLLEN_MASS, SIDES, TOP_HEIGHT, TOP_SETBACK, TURRET, Mechanisms, add_mechanisms,
                                       aim, fly, intake_box, lob)

LO, HI = [-200, 0, -250], [200, 300, 220]


def forward(q):
    x, y, z, w = q
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


@pytest.mark.parametrize("side,axis,sign", [("left", 0, 1), ("right", 0, -1), ("front", 2, -1), ("back", 2, 1)])
def test_aim(side, axis, sign):  # in the box's own frame, where +Z is the robot's back
    v = forward(aim(side, 60)); want = np.zeros(3); want[axis] = sign * .5; want[1] = .75 ** .5
    assert v == pytest.approx(want, abs=1e-6)


@pytest.mark.parametrize("off", [-.1, 0, .1])  # standing a bit too close or too far still scores
@pytest.mark.parametrize("height", [.15, .28, .52])
@pytest.mark.parametrize("distance", DISTANCES.values())
def test_lob_drops_into_the_raised_bin(distance, height, off):
    speed, angle = lob(distance, height); a = np.radians(angle)
    path = fly(speed * np.cos(a), speed * np.sin(a), height, 1.2); fall = path[path[:, 1].argmax():]
    lip = np.array([distance + off, LIP_HEIGHT]); edge = np.array([TOP_SETBACK, TOP_HEIGHT - LIP_HEIGHT]); size = np.hypot(*edge)
    across = (fall - lip) @ np.array([edge[1], -edge[0]]) / size  # how far through the opening, then how far up it
    i = np.argmax(across > 0); along = (fall[i] - lip) @ edge / size
    assert across[i] > 0 and .036 < along < size - .036  # clear of both edges by the ball's radius


def test_intake_covers_the_whole_side():
    c, s = intake_box(LO, HI, "front")
    assert list(c - s / 2) == [-200, 0, 140] and list(c + s / 2) == [200, 200, 350]
    c, s = intake_box(LO, HI, "right")
    assert list(c - s / 2) == [-330, 0, -250] and list(c + s / 2) == [-120, 200, 220]


def folder(tmp_path):
    (tmp_path / "robotfile.urdf").write_text('<robot name="x"><joint name="a"><origin xyz="20 5 22"/><wheel type="2:0"/></joint>'
                                            '<joint name="b"><origin xyz="-20 5 -25"/><wheel type="2:0"/></joint></robot>')
    return tmp_path


@pytest.mark.parametrize("side", SIDES)
def test_writes_boxes_and_motors(tmp_path, side):
    add_mechanisms(folder(tmp_path), Mechanisms(side, "back", "far"))
    r = ET.parse(tmp_path / "robotfile.urdf").getroot()
    assert {m.get("name"): m.get("index") for m in r.findall("motor")} == {"intake": "4", "shooter": "5"}
    intake, shooter = r.findall("collider")
    assert [e.tag for e in intake] == ["parent", "origin", "store", "intake"]  # the game needs store before intake
    assert all(c.get("condition") == "=" for c in r.iter("condition"))
    speed, _ = lob(DISTANCES["far"], (98 + 60) / 1000)  # no shape file here, so the wheels are the robot's top
    assert float(shooter.find("output").get("velocity").split()[0]) == pytest.approx(speed * POLLEN_MASS, abs=1e-5)
    z = float(intake.find("origin").get("xyz").split()[2])
    if side in ("front", "back"): assert (z < 0) == (side == "front")


def test_turret_pushes_straight_up_with_a_negative_strength(tmp_path):
    add_mechanisms(folder(tmp_path), Mechanisms("front", TURRET, turret_aim="game"))
    shooter = ET.parse(tmp_path / "robotfile.urdf").getroot().findall("collider")[1]
    strength = float(shooter.find("output").get("velocity").split()[0])
    push = forward([float(v) for v in shooter.find("origin").get("rpy").split()]) * strength / POLLEN_MASS
    speed, angle = lob(1.0, .158)
    assert strength < 0 and push == pytest.approx([0, speed * np.sin(np.radians(angle)), 0], abs=.01)


@pytest.mark.parametrize("height", [.15, .28, .52])
@pytest.mark.parametrize("distance", [.4, 1, 2])
def test_the_games_sideways_push_matches_ours(distance, height):  # the formula in patchGame.mjs
    speed, angle = lob(distance, height); up, across = (speed * POLLEN_MASS * f(np.radians(angle)) for f in (np.sin, np.cos))
    assert distance * 9.514e-5 / (up + .002947) == pytest.approx(across, rel=.01)


def test_no_mechanisms_changes_nothing(tmp_path):
    before = (folder(tmp_path) / "robotfile.urdf").read_text()
    add_mechanisms(tmp_path, Mechanisms())
    assert (tmp_path / "robotfile.urdf").read_text() == before


def shell(lo, hi):  # an open-topped box: the two side walls and the floor
    (x, y, z), (X, Y, Z) = lo, hi
    quads = [[(w, y, z), (w, Y, z), (w, Y, Z), (w, y, Z)] for w in (x, X)] + [[(x, y, z), (X, y, z), (X, y, Z), (x, y, Z)]]
    return np.array([[q[a], q[b], q[c]] for q in quads for a, b, c in ((0, 1, 2), (0, 2, 3))], float)


@pytest.mark.parametrize("hi", [HI, [200, 120, 220]])  # a tall robot, and one too low to hold a piece above the others
@pytest.mark.parametrize("side", SIDES)
def test_held_pieces_sit_inside_without_overlapping(side, hi):
    path = np.array(hold_path(shell(LO, hi), LO, hi, side, 4)[0]); held = path[:4]
    assert len(path) >= 4 and (path >= np.array(LO) + BALL - 1).all() and (path <= np.array(hi) - BALL + 1).all()
    gaps = [np.linalg.norm(a - b) for i, a in enumerate(held) for b in held[:i]]
    assert min(gaps) > 2 * BALL - 1
    k, sign = {"left": (0, 1), "right": (0, -1), "front": (2, 1), "back": (2, -1)}[side]
    assert (path[-1][k] - path[0][k]) * sign > 0  # new pieces come in at the intake


def test_the_next_shot_stays_below_the_parts_around_it():
    tower = shell([-200, 0, -250], [200, 500, -230])  # something tall at the back must not lift it out of a low chassis
    path, _ = hold_path(np.vstack([shell([-70, 0, -250], [70, 250, 220]), tower]), LO, [200, 500, 220], "front", 4)
    assert path[0][1] <= 250 - BALL


def test_path_text_has_the_back_at_plus_z(tmp_path):
    assert as_text([np.array([1, 2.04, 3]), np.array([0, 5, -6])]) == "1 2 -3;0 5 6"
    add_mechanisms(folder(tmp_path), Mechanisms("front", "back"))
    text = ET.parse(tmp_path / "robotfile.urdf").getroot().find("collider/store").get("hold_path")
    assert all(len([float(v) for v in p.split(" ")]) == 3 for p in text.split(";"))
