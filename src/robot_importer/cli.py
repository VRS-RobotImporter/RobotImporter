"""robot-import: opens the app, or with --front converts a model without a window."""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from .detect import LayoutError, make_layout
from .mechanisms import DISTANCES, HOLDS, SIDES, TURRET, Mechanisms, turret_range
from .parts import look_at
from .pipeline import TEMP, ImportFailed, export, open_robot


def held(text: str):
    if text.strip().lower() == "auto": return None
    try: places = tuple(tuple(float(n) for n in p.split(",")) for p in text.split(";") if p.strip())
    except ValueError: places = ()
    if not 1 <= len(places) <= HOLDS or any(len(p) != 3 or max(map(abs, p)) >= 1000 for p in places):
        raise argparse.ArgumentTypeError(f'must be auto, or forward,left,up in mm for each piece with ; between them, {HOLDS} at most, such as "60,0,130;60,75,130"')
    return places


def degrees(text: str) -> str:
    r = turret_range(text)
    if r is None: raise argparse.ArgumentTypeError("must be none, 360, the degrees it can turn in all (such as 180), or from..to (such as -90..90)")
    return r


def between(low, high):
    def number(text):
        v = float(text)
        if not low <= v <= high: raise argparse.ArgumentTypeError(f"must be from {low} to {high}")
        return v
    return number


def what_it_has(a, robot, layout, up) -> Mechanisms:
    every = look_at(robot.model, layout, up, a.front).parts if a.bar_parts or a.blocker_parts or a.turret_parts else []

    def parts(flag, text):
        if not text: return None
        out = []
        for name in (n.strip().lower() for n in text.split(";") if n.strip()):
            hits = [p.index for p in every if name in (p.label.lower(), p.path.lower()) or ("/" + p.path.lower()).find("/" + name + "/") >= 0]
            if not hits: raise ImportFailed(f'--{flag}: no part or assembly is called "{name}".')
            out += hits
        return tuple(dict.fromkeys(out))
    yes = lambda v: None if v is None else v == "yes"
    none = lambda v: None if v == "none" else v
    shoot = TURRET if a.turret_parts or a.turret not in (None, "none") else a.shoot
    if a.turret == "none" and shoot == TURRET: shoot = "front"
    return Mechanisms(none(a.pickup), "none" != a.shooter_kind and none(shoot) or None, a.distance, a.target == "website", None if a.shooter is None else a.shooter == "dual",
                      None if a.shooter_kind is None else a.shooter_kind == "catapult", a.turret if a.turret not in (None, "none") else "360", a.turret_aim, a.turret_faces,
                      parts("turret-parts", a.turret_parts), yes(a.flipbar), parts("flipbar-parts", a.bar_parts), bar_degrees=a.bar_degrees,
                      blocker=yes(a.blocker), blocker_parts=parts("blocker-parts", a.blocker_parts), blocker_travel=a.blocker_travel and a.blocker_travel * 25.4,
                      mecanum=None if a.wheels is None else a.wheels == "mecanum", held=a.held)


def convert(a) -> int:
    say = lambda text: print(text + "...", flush=True)
    with tempfile.TemporaryDirectory(dir=TEMP, prefix="robot-import-") as work:
        robot = open_robot(a.model, work, say)
        if not robot.wheels:
            print("Couldn't find 4 matching drive wheels. Open the model in the app and click them:\n"
                  f'  robot-import "{a.model}"', file=sys.stderr)
            return 1
        layout = make_layout(robot.model, robot.wheels)
        up = a.up or layout.up
        if up is None:
            raise LayoutError(f"Can't tell which way is up. Add --up={layout.ups()[0]} or --up={layout.ups()[1]}.")
        print(f"Found 4 wheels, {layout.wheels[0].diameter * 1000:.0f} mm across. Up is {up}" + (f": {layout.why}." if not a.up and layout.why else "."))
        for w in layout.warnings: print("Note:", w)
        out = Path(a.out) if a.out else Path(a.model).resolve().with_name(robot.name + " - game folder")
        problems = export(robot, layout, up, a.front, a.name or robot.name, out, say, what_it_has(a, robot, layout, up), lambda t: print("Note:", t))
    for p in problems: print("Problem:", p, file=sys.stderr)
    print(("Finished with problems: " if problems else "Done: ") + str(out))
    return 1 if problems else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="robot-import", description="Turn a robot CAD model into a folder the game can load. "
                                "Opens a window unless --front is given.")
    p.add_argument("model", nargs="?", help="STEP file, or .zip .glb .fbx .obj .blend")
    p.add_argument("--front", metavar="AXIS", help="convert without a window; the model's front, e.g. --front=+Z")
    p.add_argument("--up", metavar="AXIS", help="the model's up axis, e.g. --up=-Y (default: work it out)")
    p.add_argument("--name", help="robot name in the game (default: the file name)")
    p.add_argument("--out", help='output folder (default: "<model> - game folder" next to the model)')
    p.add_argument("--target", choices=("offline", "website"), default="offline", help="where you'll play it. The website's game can't turn a turret, slide a blocker, swing a bar or use two shooters (default: offline)")
    p.add_argument("--pickup", choices=("auto", *SIDES, "none"), default="auto", help="the side game pieces go in (default: work it out from the part names)")
    p.add_argument("--shoot", choices=("auto", *SIDES, TURRET, "none"), default="auto", help="which way it shoots them (default: work it out from the shooter's hood)")
    p.add_argument("--shooter", choices=("single", "dual"), help="dual: a second shooter, for nectar")
    p.add_argument("--shooter-kind", choices=("flywheel", "catapult", "none"))
    p.add_argument("--turret", type=degrees, metavar="RANGE", help="how far a turret turns: none, 360, or from..to in degrees, such as --turret=-90..90 (0 = front, + = left)")
    p.add_argument("--turret-parts", metavar="NAMES", help="the parts or assemblies that turn, with ; between them")
    p.add_argument("--turret-faces", choices=SIDES, help="the way the turret faces in the CAD")
    p.add_argument("--turret-aim", choices=("auto", "front", "game"), default="auto", help=argparse.SUPPRESS)
    p.add_argument("--flipbar", choices=("yes", "no"), help="does it have a flip-down bar?")
    p.add_argument("--flipbar-parts", dest="bar_parts", metavar="NAMES", help="the parts that swing")
    p.add_argument("--flipbar-degrees", dest="bar_degrees", type=between(10, 200), metavar="DEGREES")
    p.add_argument("--blocker", choices=("yes", "no"), help="does it have a blocker that slides up?")
    p.add_argument("--blocker-parts", metavar="NAMES", help="the parts that slide")
    p.add_argument("--blocker-travel", type=between(1, 40), metavar="INCHES")
    p.add_argument("--wheels", choices=("mecanum", "plain"), help="default: work it out from the CAD")
    p.add_argument("--held", type=held, metavar="PLACES", help='where held pieces sit, first shot first: forward,left,up in mm for each, such as --held="60,0,130;60,75,130"')
    p.add_argument("--distance", choices=DISTANCES, default="medium", help="how far from the hive it shoots (default: medium, where the robot starts)")
    a = p.parse_args(argv)
    if a.pickup == "none" and a.shoot not in ("auto", "none"): p.error("--shoot needs --pickup")
    if not a.front:
        from .app import run_app
        return run_app(a.model)
    if not a.model: p.error("--front needs a model file")
    try: return convert(a)
    except (ImportFailed, LayoutError) as e:
        print("Error:", e, file=sys.stderr)
        if getattr(e, "details", ""): print("\n" + e.details, file=sys.stderr)
        return 1
