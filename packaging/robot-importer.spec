# Builds "Robot Importer": one folder with everything it needs, Python and Blender included.
#   uv sync --group build
#   uv run pyinstaller --noconfirm packaging/robot-importer.spec
# The folder appears in dist/. It holds two programs:
#   Robot Importer (.exe)   the app's window
#   robot-import (.exe)     the command line; the app also runs its Blender steps with it (pipeline.python())
import shutil
import sys
from pathlib import Path

from importlib.util import find_spec

from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).parent
SRC = ROOT / "src" / "robot_importer"
# The installed bpy package (found without importing it: once imported, bpy is Blender's inner bpy package instead)
BPY = Path(find_spec("bpy").origin).parent
assert (BPY / "4.5").is_dir(), f"bpy 4.5 isn't installed: {BPY}"

# Blender's own Python files are copied as they are (with bpy, below), so PyInstaller never sees what they import.
# They can use any of the standard library: bring all of it, except what's only for developers.
SKIP = {"test", "idlelib", "tkinter", "turtle", "turtledemo", "lib2to3", "ensurepip", "venv", "pydoc_data", "this", "antigravity", "distutils"}
stdlib = []
for name in sorted(sys.stdlib_module_names):
    if name.startswith("_") or name in SKIP: continue
    stdlib.append(name)
    stdlib += collect_submodules(name, filter=lambda n: not any(part in SKIP or part == "tests" for part in n.split(".")),
                                 on_error="ignore")

datas, binaries, hidden = [], [], []
for package in ("cascadio", "pyvista", "pyvistaqt", "vtkmodules"):
    d, b, h = collect_all(package); datas += d; binaries += b; hidden += h

# The Blender steps are run as scripts (python script.py), so they must be files, not only compiled into the app.
datas += [(str(p), "robot_importer/blender") for p in (SRC / "blender").glob("*.py")]
datas += [(str(SRC / "ai" / "prompt.md"), "robot_importer/ai")]
hidden += ["robot_importer.blender." + p.stem for p in (SRC / "blender").glob("*.py") if p.stem != "__init__"]
hidden += ["robot_importer.ai.server", "requests", "zstandard", *stdlib]


def analysis(script):
    return Analysis([str(ROOT / "packaging" / script)], pathex=[str(ROOT / "src")], datas=datas, binaries=binaries,
                    hiddenimports=hidden, excludes=["bpy", "tkinter", "pytest"], noarchive=False)


app, worker = analysis("app.py"), analysis("worker.py")
app_exe = EXE(PYZ(app.pure), app.scripts, [], exclude_binaries=True, name="Robot Importer", console=False)
worker_exe = EXE(PYZ(worker.pure), worker.scripts, [], exclude_binaries=True, name="robot-import", console=True)
# bpy goes in whole and unchanged: it finds its data files and libraries next to itself.
COLLECT(app_exe, app.binaries, app.datas, worker_exe, worker.binaries, worker.datas,
        Tree(str(BPY), prefix="bpy", excludes=["__pycache__"]), name="Robot Importer")
# The licenses go next to the programs, where people see them, and not in _internal like the other files.
shutil.copy(ROOT / "LICENSE", Path(DISTPATH) / "Robot Importer" / "LICENSE.txt")
shutil.copy(ROOT / "packaging" / "Blender license (GPL 3).txt", Path(DISTPATH) / "Robot Importer")
