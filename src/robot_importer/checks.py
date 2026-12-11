"""Check a finished game folder. Returns problems in plain language; an empty list means it is good."""
from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

DRIVE = {"frontLeft": 0, "backLeft": 1, "frontRight": 2, "backRight": 3}


def stl_points(path: Path) -> np.ndarray:
    data = path.read_bytes()
    n = struct.unpack_from("<I", data, 80)[0] if len(data) >= 84 else 0
    if len(data) != 84 + 50 * n: return np.zeros((0, 3))
    return np.frombuffer(data, dtype=[("n", "<f4", 3), ("v", "<f4", 9), ("a", "<u2")], offset=84)["v"].reshape(-1, 3)


def check_folder(folder: Path) -> list[str]:
    folder = Path(folder); bad = []
    try: robot = ET.parse(folder / "robotfile.urdf").getroot()
    except (OSError, ET.ParseError) as e: return [f"robotfile.urdf can't be read: {e}"]

    wheels, corners = {}, {}
    for j in robot.findall("joint"):
        if j.find("wheel") is None: continue
        x, _, z = (float(v) for v in j.find("origin").get("xyz").split())
        # The importer picks each wheel's rollers from these signs. These are the game's names for the corners: it
        # turns the robot half way round, so its "frontLeft" is the real back right.
        corner = ("front" if z > 0 else "back") + ("Left" if x > 0 else "Right")
        if corner in corners: bad.append(f"Two wheels are at the {corner} corner, so their mecanum rollers won't make an X.")
        corners[corner] = wheels[j.get("name")] = corner
        if not j.find("wheel").get("type"): bad.append(f"The {corner} wheel has no type; the importer would crash.")
    if len(wheels) != 4: bad.append(f"The robot has {len(wheels)} drive wheels instead of 4.")

    motors = {m.get("name"): m for m in robot.findall("motor")}
    for name, index in DRIVE.items():
        m = motors.get(name)
        if m is None: bad.append(f"The {name} motor is missing."); continue
        joint, sign, _ = m.find("powered").get("joints").split()
        if m.get("index") != str(index): bad.append(f"The {name} motor is in slot {m.get('index')} instead of {index}.")
        if wheels.get(joint) != name: bad.append(f"The {name} motor turns the wrong wheel.")
        if sign != ("-" if name.endswith("Right") else "+"): bad.append(f"The {name} motor turns the wrong way.")

    for box in robot.findall("collider"):
        runs = [c.get("name") for c in box.iter("condition")]
        if not runs or any(n not in motors for n in runs): bad.append(f"The {box.get('name')} box has no motor to run it.")
        if any(not c.get("condition") for c in box.iter("condition")): bad.append(f"The game can't read the {box.get('name')} box.")
    slots = [m.get("index") for m in motors.values()]
    if len(set(slots)) != len(slots): bad.append("Two motors share a slot, so one key would run both.")

    stls = {p.stem: stl_points(p) for p in folder.glob("*.stl")}
    for link in robot.findall("link"):
        pts = stls.get(link.get("name"))
        if pts is None or not len(pts): bad.append(f"The shape file {link.get('name')}.stl is missing or empty.")
    if stls and any(len(p) for p in stls.values()):
        low = min(p[:, 1].min() for p in stls.values() if len(p))
        if low < -10: bad.append(f"Parts of the robot are {-low:.0f} mm below the floor. It may be upside down.")
    return bad
