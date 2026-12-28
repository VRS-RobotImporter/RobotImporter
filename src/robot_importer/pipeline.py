"""The steps from a CAD file to a game folder. Blender runs in its own process so it can't freeze or crash the app."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .checks import check_folder
from .detect import Layout, Model, Wheel, find_candidates, find_drive_wheels, make_layout, make_spec
from .mechanisms import Mechanisms, add_mechanisms, make_plan
from .parts import look_at
from .step_names import restore_names

SCRIPTS = Path(__file__).parent / "blender"
STEP = {".step", ".stp"}
# Big robots need most of a gigabyte to work in. On Linux the usual temporary folder is often kept in memory; this one isn't.
TEMP = "/var/tmp" if sys.platform.startswith("linux") and os.access("/var/tmp", os.W_OK) else None
MODELS = STEP | {".glb", ".gltf", ".fbx", ".obj", ".blend"}
OPENABLE = MODELS | {".zip"}


class ImportFailed(RuntimeError):
    """Something went wrong; the message is written for the user and `details` is for a bug report."""

    def __init__(self, message: str, details: str = ""):
        super().__init__(message); self.details = details


@dataclass
class Robot:
    name: str
    work: Path
    model: Model
    candidates: list[Wheel]
    wheels: list[Wheel] = field(default_factory=list)
    repaired: bool = False  # `model` was changed, so it no longer matches model.blend


def python() -> list[str]:
    """The command that runs Python. The packaged app has no python of its own: its helper program,
    robot-import, takes the same `script.py`, `-m module` and `-c code` arguments (see packaging/worker.py)."""
    if getattr(sys, "frozen", False):
        return [str(Path(sys.executable).with_name("robot-import" + (".exe" if os.name == "nt" else "")))]
    return [sys.executable]


def run(args: list, failed: str, *outputs: Path) -> str:
    """Run a Python script in a new process; `outputs` must exist afterwards."""
    for o in outputs: Path(o).unlink(missing_ok=True)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    p = subprocess.run([*python(), *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding="utf-8", errors="replace", creationflags=flags)
    if p.returncode or not all(Path(o).is_file() for o in outputs):
        raise ImportFailed(failed, p.stdout[-6000:])
    return p.stdout


def unzip_model(path: Path, work: Path) -> Path:
    with zipfile.ZipFile(path) as z:
        found = [n for n in z.namelist() if Path(n).suffix.lower() in MODELS and "__MACOSX" not in n]
        if len(found) != 1:
            raise ImportFailed(f"The zip has {len(found)} robot models in it; it should have exactly one ({', '.join(sorted(MODELS))}).")
        out = work / ("model" + Path(found[0]).suffix.lower())  # our own name, so the zip can't choose where it lands
        with z.open(found[0]) as src, open(out, "wb") as dst: shutil.copyfileobj(src, dst)
    return out


def load_model(npz) -> Model:
    with np.load(npz) as d:
        return Model(json.loads(str(d["names"])), d["parents"], d["verts"], d["tris"], d["part"], str(d["root"]))


def save_model(m: Model, npz) -> None:
    np.savez(npz, verts=m.verts.astype(np.float32), tris=m.tris, part=m.part, root=m.root, names=json.dumps(m.names), parents=m.parents)


def open_robot(path, work, step=lambda text: None) -> Robot:
    """Load a model and look for its drive wheels. `step` is called with a line of progress text."""
    path, work = Path(path).resolve(), Path(work)
    if not path.is_file(): raise ImportFailed(f"There is no file at {path}.")
    name = path.stem
    if path.suffix.lower() == ".zip":
        step("Unzipping")
        try: path = unzip_model(path, work)
        except zipfile.BadZipFile as e: raise ImportFailed("That zip file is damaged.") from e
    if path.suffix.lower() not in MODELS:
        raise ImportFailed(f"Can't open {path.suffix or 'that kind of'} files. Export your robot as STEP from your CAD program.")
    if path.suffix.lower() in STEP:
        step("Reading the STEP file")
        glb = work / "model.glb"
        run(["-c", "import sys, cascadio; cascadio.step_to_glb(sys.argv[1], sys.argv[2], 0.2, 0.5)", path, glb],
            "The STEP file couldn't be read. Try exporting it again from your CAD program.", glb)
        restore_names(path, glb)
        path = glb
    step("Preparing the model")
    blend, npz = work / "model.blend", work / "model.npz"
    run([SCRIPTS / "prepare.py", "--", path, blend, npz], "The model couldn't be loaded.", blend, npz)
    step("Looking for the wheels")
    model = load_model(npz)
    candidates = find_candidates(model)
    return Robot(name, work, model, candidates, find_drive_wheels(candidates))


def export(robot: Robot, layout: Layout, up: str, front: str, name: str, out, step=lambda text: None,
           mechanisms: Mechanisms = Mechanisms(), tell=lambda text: None) -> list[str]:
    """Write the game folder to `out`. Returns any problems found in it (empty means good). `tell` gets what was found out on the way."""
    out = Path(out)
    if out.exists() and (not out.is_dir() or (any(out.iterdir()) and not (out / "robotfile.urdf").exists())):
        raise ImportFailed(f"{out} already has other files in it. Choose a new or empty folder.")
    spec, pivoted, made = robot.work / "spec.json", robot.work / "pivoted.blend", robot.work / "game"
    spec.write_text(json.dumps(make_spec(robot.model, layout, up, front), indent=2), encoding="utf-8")
    shutil.rmtree(made, ignore_errors=True)
    step("Looking for the parts that move")
    plan = make_plan(look_at(robot.model, layout, up, front), mechanisms); names = robot.model.names
    last = robot.work / "last.json"
    last.write_text(json.dumps({**{k: [names[i] for i in v] for k, v in plan.moving().items()}, "skip": [names[i] for i in plan.skip]}), encoding="utf-8")
    step("Setting up the wheels")
    blend = robot.work / "model.blend"
    if robot.repaired:
        blend = robot.work / "repaired.blend"; save_model(robot.model, robot.work / "repaired.npz")
        run([SCRIPTS / "rebuild.py", "--", robot.work / "repaired.npz", blend], "The repaired model couldn't be saved.", blend)
    run([SCRIPTS / "pivots.py", "--", "spec", blend, spec, pivoted, "--no-fbx", "--no-render"],
        "The wheels couldn't be set up.", pivoted)
    step("Making the game files")
    run([SCRIPTS / "to_vrs.py", "--", pivoted, made, "--name", name, "--last", last, "--body-share", f"{plan.body_share:.4f}",
         "--wheel-type", "2:0" if plan.mecanum else "0:0"], "The game files couldn't be made.", made / "robotfile.urdf")
    try: told = add_mechanisms(made, plan, json.loads((made / "moving.json").read_text()))
    except ValueError as e: raise ImportFailed(str(e)) from e
    if plan.m.shoot and not plan.sure: told.insert(0, f"PLEASE CHECK: I made it shoot to the {plan.side}, but that is only a guess: {plan.why}.")
    for t in told: tell(t)
    step("Checking the result")
    problems = check_folder(made)
    out.mkdir(parents=True, exist_ok=True)
    for old in (*out.glob("unitycomp_*.stl"), out / "robotfile.urdf"): old.unlink(missing_ok=True)
    for f in (made / "robotfile.urdf", *made.glob("*.stl")): shutil.copyfile(f, out / f.name)
    return problems


__all__ = ["ImportFailed", "Robot", "export", "make_layout", "open_robot", "MODELS", "OPENABLE"]
