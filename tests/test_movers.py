"""Finding the parts that move, on made-up robots. Robot frame: mm, x forward, y left, z up."""
import json
import struct
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from robots import box, cylinder

from robot_importer.mechanisms import Mechanisms, add_mechanisms, facing, make_plan, turret_range
from robot_importer.movers import find, find_bar, find_blocker, pockets
from robot_importer.parts import Part, Robot3D, clean, find_circles
from robot_importer.step_names import part_names, restore_names


def part(name, shape, i=[0]):
    i[0] += 1; v, t = shape; return Part(i[0], name.split("/")[-1], name, np.asarray(v, float)[t])


def robot(*parts, names=()):
    ps = [part("Frame", box([-200, -200, 20], [200, 200, 40])), *parts]
    return Robot3D(ps, np.vstack([p.tri for p in ps]), np.zeros((4, 3)), frozenset(), True, [], [], [], .9, list(names))


def hood(toward):  # a slanted plate, leaning along x
    v, t = box([0, -40, 200], [4, 40, 300]); v[v[:, 2] > 250, 0] += 60 * toward; return part("Shooter Hood", (v, t))


def arms(): return [part("Intake bar arm", box([140, y, 150], [160, y + 5, 300])) for y in (-150, 145)]


def hinged():  # arms with a hinge hole, shown as a ring around it, and the shaft that goes through to the frame
    ring = [part("Intake bar arm", cylinder([150, y, 160], [0, 1, 0], 8, 5)) for y in (-147, 147)]
    return [*arms(), *ring, part("Shaft", cylinder([150, 0, 160], [0, 1, 0], 8, 380))]


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_finds_a_round_part_and_its_axle(axis):
    p = part("x", cylinder([10, 20, 30], np.eye(3)[axis], 25, 40)); c, = p.circles(axis)
    assert c.radius == pytest.approx(25, abs=.3) and c.at == pytest.approx([v for k, v in enumerate([10, 20, 30]) if k != axis], abs=.1)
    assert not p.circles((axis + 1) % 3) and not find_circles(part("b", box([0, 0, 0], [30, 30, 30])).tri, axis)


@pytest.mark.parametrize("way,side", [(1, "front"), (-1, "back")])
def test_shoots_where_the_hood_leans(way, side):
    f = find(robot(hood(way))); assert (f.shoot, f.sure) == (side, True)


def test_says_so_when_it_cant_tell():
    f = find(robot(part("Flywheel", cylinder([0, 0, 200], [0, 1, 0], 40, 60)))); assert (f.shoot, f.sure) == ("front", False) and "no hood" in f.why
    f = find(robot(hood(1), hood(-1))); assert not f.sure and "different" in f.why


def test_catapult_throws_over_its_shaft():
    tray, shaft = part("Catapult/Tray", box([80, -150, 40], [160, 150, 44])), part("Catapult/Pivot shaft", cylinder([-50, 0, 60], [0, 1, 0], 5, 300))
    r = robot(tray, shaft, names=["Catapult"]); f = find(r)
    assert f.catapult and f.shoot == "back" and "swings its tray" in f.why
    spots, where = pockets(r, "front", True, f.shooter); assert len(spots) == 4 and "tray" in where and all(80 < p[0] < 160 for p in spots)


def test_flip_down_bar():
    b = find_bar(robot(*hinged()), "front")
    assert b.pivot[[0, 2]] == pytest.approx([150, 160], abs=1) and b.side == "front" and 30 <= b.degrees <= 180
    assert find_bar(robot(part("Shaft", cylinder([0, 0, 50], [0, 1, 0], 5, 50))), "front") is None


def test_blocker_goes_up_to_its_lowest_guide():
    slide, guide = part("Blocker slide", box([-190, -5, 40], [-180, 5, 340])), part("Slide guide", box([-195, -8, 250], [-180, 8, 260]))
    assert find_blocker(robot(slide, guide)).travel == 210


@pytest.mark.parametrize("text,want", [("360", "360"), ("full", "360"), ("180", "-90..90"), ("-45..90", "-45..90"), ("-45 to 90", "-45..90"), ("none", "none"), ("90..-45", None), ("x", None)])
def test_turret_range(text, want): assert turret_range(text) == want


def test_a_turret_that_cant_reach_the_front_faces_its_middle(): assert [facing(t) for t in ("360", "-90..90", "90..270", "45..135")] == ["front", "front", "back", "left"]


def folder(d):
    v, t = box([-200, 0, -200], [200, 300, 200]); f = np.zeros(len(t), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])); f["v"] = v[t]
    (d / "unitycomp_0.stl").write_bytes(b"\0" * 80 + struct.pack("<I", len(t)) + f.tobytes())
    (d / "robotfile.urdf").write_text('<robot><link name="unitycomp_0"/></robot>'); return d


def write(d, plan, **triangles): add_mechanisms(folder(d), plan, triangles); return ET.parse(d / "robotfile.urdf").getroot()


def test_moving_parts_and_their_motors(tmp_path):
    slide = part("Blocker slide", box([-190, -5, 40], [-180, 5, 340]))
    plan = make_plan(robot(*hinged(), slide, hood(1)), Mechanisms("front", "auto", dual=True))
    assert plan.side == "front" and [len(v) > 0 for v in plan.moving().values()] == [True, True, False]
    r = write(tmp_path, plan, bar=10, blocker=5, turret=0)
    assert [(m.get("name"), m.get("index")) for m in r.findall("motor")] == [("intake", "4"), ("shooter", "5"), ("nectarShooter", "6"), ("blocker", "7")]
    assert r.find("flipbar").get("motor") == "" and r.find("flipbar").get("triangles") == "10" and r.find("blocker").get("travel") == "210"
    assert [c.get("name") for c in r.findall("collider")] == ["Intake", "Shooter", "Nectar Intake", "Nectar Shooter"]


def test_the_website_gets_nothing_it_cant_do(tmp_path):
    plan = make_plan(robot(*hinged(), hood(-1)), Mechanisms("front", "turret", website=True, dual=True)); assert not any(plan.moving().values())
    r = write(tmp_path, plan); assert [c.get("name") for c in r.findall("collider")] == ["Intake", "Shooter"]
    assert r.find("collider/store").get("hold_path") is None and r.find("flipbar") is None


def test_the_teams_own_places_for_held_pieces(tmp_path):
    places = ((10, 0, 50), (90, 0, 50), (10, 80, 50), (90, 80, 50))
    r = write(tmp_path, make_plan(robot(), Mechanisms("front", "front", held=places))); assert r.find("collider/store").get("hold_path") == "0 50 -10;0 50 -90;80 50 -10;80 50 -90"
    with pytest.raises(ValueError, match="one for each"): write(tmp_path, make_plan(robot(), Mechanisms("front", "front", held=places[:2])))


STEP = b"""#1=PRODUCT('p1','Omni wheel','',(#9));
#2 = PRODUCT_DEFINITION_FORMATION_WITH_SPECIFIED_SOURCE ( 'ANY', '', #1, .NOT_KNOWN. ) ;
#3 = PRODUCT_DEFINITION ( 'design', '', #2, #8 ) ;
#4 = NEXT_ASSEMBLY_USAGE_OCCURRENCE ( 'NAUO7', ' ', ' ', #6, #3, $ ) ;"""


def test_placeholder_names_become_the_parts_names(tmp_path):
    assert part_names(STEP) == {"NAUO7": "Omni wheel"} and clean("Drivetrain <1>:1.002") == "Drivetrain <1>"
    text = json.dumps({"nodes": [{"name": "NAUO7"}, {"name": "Frame"}]}).encode(); text += b" " * (-len(text) % 4)
    (tmp_path / "a.stp").write_bytes(STEP); g = tmp_path / "a.glb"
    g.write_bytes(b"glTF" + struct.pack("<IIII", 2, 20 + len(text) + 4, len(text), 0x4E4F534A) + text + b"rest"); restore_names(tmp_path / "a.stp", g)
    d = g.read_bytes(); n = struct.unpack_from("<I", d, 12)[0]
    assert [x["name"] for x in json.loads(d[20:20 + n])["nodes"]] == ["Omni wheel", "Frame"] and d.endswith(b"rest") and struct.unpack_from("<I", d, 8)[0] == len(d)
