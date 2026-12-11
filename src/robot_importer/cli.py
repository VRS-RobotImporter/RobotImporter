"""robot-import: opens the app, or with --front converts a model without a window."""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from .detect import LayoutError, make_layout
from .mechanisms import DISTANCES, SIDES, TURRET, Mechanisms
from .pipeline import TEMP, ImportFailed, export, open_robot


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
        problems = export(robot, layout, up, a.front, a.name or robot.name, out, say, Mechanisms(a.pickup, a.shoot, a.distance))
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
    p.add_argument("--pickup", choices=SIDES, help="the side game pieces go in (default: it doesn't pick up)")
    p.add_argument("--shoot", choices=(*SIDES, TURRET), help="which way it shoots them, or turret to aim by itself; needs --pickup")
    p.add_argument("--distance", choices=DISTANCES, default="medium", help="how far from the hive it shoots (default: medium, where the robot starts)")
    a = p.parse_args(argv)
    if a.shoot and not a.pickup: p.error("--shoot needs --pickup")
    if not a.front:
        from .app import run_app
        return run_app(a.model)
    if not a.model: p.error("--front needs a model file")
    try: return convert(a)
    except (ImportFailed, LayoutError) as e:
        print("Error:", e, file=sys.stderr)
        if getattr(e, "details", ""): print("\n" + e.details, file=sys.stderr)
        return 1
