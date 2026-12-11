"""Runs the real conversion, Blender included."""
import shutil
import sys
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from robots import write_obj

from robot_importer.checks import check_folder, stl_points
from robot_importer.cli import main
from robot_importer.detect import make_layout
from robot_importer.mechanisms import Mechanisms
from robot_importer.pipeline import SCRIPTS, ImportFailed, export, open_robot


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """Loose parts, millimetres, far off centre: the worst case."""
    d = tmp_path_factory.mktemp("robot"); write_obj(d / "bot.obj", scale=1000, grouped=False, offset=(.7, -.4, .3), tall=.25)
    robot = open_robot(d / "bot.obj", d); layout = make_layout(robot.model, robot.wheels)
    assert export(robot, layout, layout.up, layout.fronts()[0], 'A & "B"', d / "out") == []
    return robot, layout, d / "out"


def test_good_folder(made):
    out = made[2]; r = ET.parse(out / "robotfile.urdf").getroot()
    assert r.get("name") == 'A & "B"'
    xyz = [[float(v) for v in j.find("origin").get("xyz").split()] for j in r.findall("joint")]
    assert sorted((round(x), round(z)) for x, _, z in xyz) == [(-18, -15), (-18, 15), (18, -15), (18, 15)]
    p = stl_points(out / "unitycomp_0.stl")
    assert p[:, 1].max() == pytest.approx(250 + 50, abs=3)  # tower above the wheel axle height, in mm
    assert sorted(f.name for f in out.iterdir()) == ["robotfile.urdf", "unitycomp_0.stl"]


def test_wheels_all_reach_the_floor(tmp_path):
    """The game's wheels are rigid: one wheel a little higher than the rest never touches the floor, and the robot
    spins when it strafes and slides after you let go."""
    write_obj(tmp_path / "bot.obj", raised=.009); robot = open_robot(tmp_path / "bot.obj", tmp_path)
    layout = make_layout(robot.model, robot.wheels)
    assert export(robot, layout, layout.up, layout.fronts()[0], "x", tmp_path / "out") == []
    r = ET.parse(tmp_path / "out/robotfile.urdf").getroot()
    heights = {round(float(j.find("origin").get("xyz").split()[1]), 3) for j in r.findall("joint") if j.find("wheel") is not None}
    assert len(heights) == 1


def test_front_is_the_front(tmp_path):
    """In the game, the file's -Z is the robot's front and -X its left. Symmetric robots can't show a mistake here."""
    write_obj(tmp_path / "bot.obj", nose=True); robot = open_robot(tmp_path / "bot.obj", tmp_path)
    layout = make_layout(robot.model, robot.wheels); v = robot.model.verts
    d = v[np.argmax(np.abs(v[:, layout.forward] - v.mean(0)[layout.forward]))][layout.forward]
    front = layout.fronts()[0] if (d > v.mean(0)[layout.forward]) == (layout.fronts()[0][0] == "+") else layout.fronts()[1]
    assert export(robot, layout, layout.up, front, "x", tmp_path / "out", mechanisms=Mechanisms("front")) == []
    p = stl_points(tmp_path / "out/unitycomp_0.stl"); tip = p[p[:, 2] < p[:, 2].min() + 1]
    assert p[:, 2].min() == pytest.approx(-300, abs=3) and p[:, 2].max() == pytest.approx(200, abs=3)
    assert tip[:, 0].max() < -30
    box = ET.parse(tmp_path / "out/robotfile.urdf").getroot().find("collider/origin").get("xyz").split()
    assert float(box[2]) == pytest.approx(-325, abs=3)


def test_old_folder_off_centre_is_caught_then_fixed(made, tmp_path):
    shutil.copytree(made[2], tmp_path / "f"); p = tmp_path / "f/robotfile.urdf"; t = ET.parse(p)
    for o in t.getroot().iter("origin"):
        x, y, z = map(float, o.get("xyz").split()); o.set("xyz", f"{x + 60} {y} {z + 50}")
    t.write(p)
    assert any("won't make an X" in b for b in check_folder(tmp_path / "f"))
    subprocess.run([sys.executable, SCRIPTS / "vrs_motors.py", tmp_path / "f", "--force"], check=True)
    assert check_folder(tmp_path / "f") == []


def test_upside_down_is_caught(made, tmp_path):
    robot, layout, _ = made
    wrong = next(u for u in layout.ups() if u != layout.up)
    assert any("upside down" in b for b in export(robot, layout, wrong, layout.fronts()[0], "x", tmp_path / "out"))


def test_wont_write_into_other_folders(made, tmp_path):
    robot, layout, _ = made; (tmp_path / "homework.txt").write_text("x")
    with pytest.raises(ImportFailed, match="other files"): export(robot, layout, layout.up, layout.fronts()[0], "x", tmp_path)


def test_bad_files(tmp_path, capsys):
    (tmp_path / "a.step").write_text("not a step file")
    assert main([str(tmp_path / "a.step"), "--front=+X"]) == 1 and "couldn't be read" in capsys.readouterr().err
    (tmp_path / "a.sldprt").write_text("")
    assert main([str(tmp_path / "a.sldprt"), "--front=+X"]) == 1 and "as STEP" in capsys.readouterr().err


def test_detailed_screws_dont_ruin_the_beams(tmp_path):
    """The Strafer: 3 million triangles, nearly all in screw threads. The plain beams used to fold up into splinters."""
    write_obj(tmp_path / "bot.obj", grouped=False); n = sum(line.startswith("v ") for line in open(tmp_path / "bot.obj")); rng = np.random.default_rng(0)
    a, z = np.meshgrid(np.linspace(0, 2 * np.pi, 90, endpoint=False), np.linspace(0, .02, 90), indexing="ij")
    q = np.arange(90 * 89).reshape(90, 89); q = (np.arange(90)[:, None] * 90 + np.arange(89)); r = np.roll(q, -1, axis=0)
    faces = np.stack([np.stack([q, r, r + 1], -1), np.stack([q, r + 1, q + 1], -1)]).reshape(-1, 3)
    with open(tmp_path / "bot.obj", "a") as f:
        for k in range(40):  # screws with wavy sides, standing in the chassis
            rad = .003 + .0005 * np.sin(z * 4000 + a); c = rng.uniform([-.1, -.15], [.1, .15])
            f.write(f"o screw{k}\n" + "".join(f"v {x:.6f} {y:.6f} {w:.6f}\n" for x, y, w in zip((rad * np.cos(a) + c[0]).ravel(), (rad * np.sin(a) + c[1]).ravel(), z.ravel())))
            f.write("".join("f %d %d %d\n" % tuple(t + n + 1) for t in faces)); n += 8100
    robot = open_robot(tmp_path / "bot.obj", tmp_path); layout = make_layout(robot.model, robot.wheels)
    assert len(robot.model.tris) > 600000 and export(robot, layout, layout.up or "+Z", layout.fronts()[0], "x", tmp_path / "out") == []
    tri = stl_points(tmp_path / "out/unitycomp_0.stl").reshape(-1, 3, 3); assert len(tri) < 72000
    beam = np.ptp(tri, axis=1).max(1) > 100  # the chassis: its big triangles must still make a closed box
    area = np.linalg.norm(np.cross(tri[beam, 1] - tri[beam, 0], tri[beam, 2] - tri[beam, 0]), axis=1).sum() / 2
    assert area == pytest.approx(2 * (280 * 400 + 280 * 40 + 400 * 40), rel=.02)
