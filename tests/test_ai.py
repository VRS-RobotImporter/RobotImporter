"""The AI helper, without any AI: what it may answer, the repairs it can make, and that the app works without it."""
import json
import os
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from robots import box, model, write_obj

from robot_importer.ai.agents import Claude, Run, Stopped
from robot_importer.ai.answer import CORNERS, AnswerError, resolve
from robot_importer.ai.repair import repair, tilt
from robot_importer.ai.server import turntables
from robot_importer.detect import AXES, Model, find_candidates, find_drive_wheels, make_layout, name_wheels
from robot_importer.pipeline import ImportFailed, Robot, export, open_robot


def answer(m=None, **changes):
    a = {"up": "+Z", "front": "+Y", "pickup": "front", "shoot": "turret", "launcher_mount": "the big ring", "summary": "Hello"}
    if m is not None:
        C = {w.objects: w for w in find_drive_wheels(find_candidates(m))}
        a["wheels"] = {c: {"parts": list(o)} for c in CORNERS for o, w in C.items()
                       if (w.center[1] > 0) == c.startswith("front") and (w.center[0] < 0) == c.endswith("left")}
    return {**a, **changes}


def chassis():
    v, t = box([-.14, -.2, .06], [.14, .2, .12])
    return Model(["base", "frame"], np.array([-1, 0]), v, t, np.full(len(t), 1), "root")


PLACED = {c: {"center": [(-180 if "left" in c else 180), (150 if "front" in c else -150), 48]} for c in CORNERS}


def test_wheels_from_parts():
    m = model(); r = resolve(m, answer(m))
    assert len(r.layout.wheels) == 4 and all(len(w.parts) == 12 for w in r.layout.wheels)
    for name, w in name_wheels(r.layout, r.up, r.front).items():
        assert (w.center[1] > 0) == ("front" in name) and (w.center[0] < 0) == ("left" in name)


def test_wheels_that_are_not_in_the_model():
    r = resolve(chassis(), answer(wheels=PLACED))
    assert r.mechanisms.shoot == "turret" and all(not w.objects for w in r.layout.wheels)
    assert r.layout.wheels[0].diameter == pytest.approx(.096)


def test_sloppy_centers_become_a_rectangle():
    w = {c: {"center": [a + b for a, b in zip(p["center"], d)]} for (c, p), d in zip(PLACED.items(), [(9, -20, 5), (-8, 15, 0), (0, 12, -6), (10, 0, 3)])}
    C = np.array([x.center for x in resolve(chassis(), answer(wheels=w)).layout.wheels])
    assert all(len(np.unique(C[:, k].round(6))) == n for k, n in enumerate((2, 2, 1)))


@pytest.mark.parametrize("change,says", [
    ({"up": "up"}, "up must be"), ({"front": "-Z"}, "same axis"), ({"shoot": "left", "pickup": "none"}, "also pick up"),
    ({"launcher_mount": " "}, "under and around the launcher"),
    ({"wheels": {**PLACED, "back_left": {}}}, "back_left"), ({"wheels": {**PLACED, "back_left": {"parts": [99]}}}, "no part 99"),
    ({"wheels": {**PLACED, "back_left": {"parts": [1]}}}, "as big as the whole robot"), ({"wheels": {**PLACED, "back_left": PLACED["front_left"]}}, "separate corners"),
    ({"wheels": {c: {"center": [*p["center"][:2], 200]} for c, p in PLACED.items()}}, "reach further down"), ({"wheels": None}, "four corners")])
def test_wrong_answers_are_explained(change, says):
    with pytest.raises(AnswerError, match=says): resolve(chassis(), answer(wheels=PLACED) | change)


def test_straighten():
    m = model(); t = repair(m, [{"do": "turn", "axis": "X", "degrees": 17}, {"do": "turn", "axis": "Z", "degrees": -24}])
    assert tilt(m)[0] < .1 and tilt(t)[0] > 10 and not find_drive_wheels(find_candidates(t))
    s = repair(t, [{"do": "straighten"}])
    assert tilt(s)[0] < .1 and len(find_drive_wheels(find_candidates(s))) == 4


def test_remove_move_scale_and_mirror():
    m = chassis(); size = lambda m: np.ptp(m.verts[np.unique(m.tris)], axis=0)
    assert size(repair(m, [{"do": "scale", "factor": 2}])) == pytest.approx(size(m) * 2)
    assert (repair(m, [{"do": "move", "parts": [1], "by": [0, 0, 50]}]).verts - m.verts) == pytest.approx(np.tile([0, 0, .05], (8, 1)))
    two = repair(m, [{"do": "mirror", "parts": [1], "axis": "X", "at": 200}])
    assert len(two.names) == 3 and two.points(2)[:, 0].min() == pytest.approx(.26)
    a, b, c = (two.verts[two.tris[two.part == 2][:, i]] for i in range(3))  # still facing out
    assert (np.cross(b - a, c - a) * ((a + b + c) / 3 - two.points(2).mean(0))).sum() * (np.cross(*(m.verts[m.tris[:, i]] - m.verts[m.tris[:, 0]] for i in (1, 2))) * (m.verts[m.tris].mean(1) - m.verts.mean(0))).sum() > 0
    assert list(repair(two, [{"do": "remove", "parts": [1]}])._points) == [2]
    with pytest.raises(AnswerError): repair(m, [{"do": "remove", "parts": [1]}])
    assert len(m.names) == 2  # the model we started with is never changed


def test_a_big_ramp_does_not_make_it_crooked():
    m = chassis(); v, t = box([-.14, -.3, .2], [.14, .3, .21])
    a = np.radians(27); v = v @ np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]]) + [0, 0, .1]
    m = Model([*m.names, "ramp"], np.array([-1, 0, 0]), np.vstack([m.verts, v]), np.vstack([m.tris, t + 8]), np.r_[m.part, np.full(len(t), 2)], "root")
    assert tilt(m)[0] == 0
    s = repair(repair(m, [{"do": "turn", "axis": "X", "degrees": 11}]), [{"do": "straighten", "parts": [1]}])
    assert np.ptp(s.points(1), axis=0) == pytest.approx([.28, .4, .06], abs=1e-4)


def test_turntables():
    """A ring on its flat side is pointed out to the AI; a square plate of the same size and a thick roller aren't."""
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False); wall = lambda r, z: np.c_[r * np.cos(a), r * np.sin(a), np.full(48, z)]
    ring = np.vstack([wall(.08, 0), wall(.08, .01), wall(.06, 0), wall(.06, .01)]); roller = np.vstack([wall(.05, 0), wall(.05, .2)]); plate, t = box([-.08, -.08, 0], [.08, .08, .01])
    parts = [ring, roller, plate]; tris = [np.arange(192).reshape(-1, 3), np.arange(96).reshape(-1, 3), t]; start = np.cumsum([0, 192, 96])
    m = Model(["ring", "roller", "plate"], np.full(3, -1), np.vstack(parts), np.vstack([x + s for x, s in zip(tris, start)]), np.repeat(range(3), [len(x) for x in tris]), "root")
    (i, hole, d, *_, axle, c), = turntables(m)
    assert (i, hole, axle) == (0, True, 2) and d == pytest.approx(.16, abs=1e-3)


def test_split_a_fused_model():
    """Everything in one mesh, the way some exports come out: splitting makes the wheels findable again."""
    m = model(); order = np.unique(m.tris)
    one = Model(["robot"], np.array([-1]), m.verts, m.tris, np.zeros(len(m.tris), int), "root")
    assert len(order) and not find_candidates(one)
    s = repair(one, [{"do": "split"}]); assert len(s._points) > 4 and len(s.tris) == len(m.tris)
    assert np.allclose(np.sort(s.verts[s.tris].reshape(-1, 3), axis=0), np.sort(m.verts[m.tris].reshape(-1, 3), axis=0))
    with pytest.raises(AnswerError, match="box"): repair(chassis(), [{"do": "split"}])
    assert len(set(s.names)) == len(s.names)
    cut = repair(one, [{"do": "split", "box": [130, 90, -100, 260, 260, 100]}])  # round one wheel
    assert len(cut._points) == 2 and cut.points(1).min(0)[:2].min() > .08 and len(cut.tris) == len(m.tris)


# ---- a whole run, with a made-up AI that follows a script instead of thinking
FAKE = '''
import json, subprocess, sys
steps = json.loads(sys.argv[1]); p = subprocess.Popen(sys.argv[2:], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
say = lambda **m: print(json.dumps(m), flush=True)
def ask(method, **params):
    p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}) + "\\n"); p.stdin.flush(); return json.loads(p.stdout.readline())["result"]
ask("initialize"); assert len(ask("tools/list")["tools"]) == 4; print("not json")
for n, (tool, args) in enumerate(steps):
    if tool == "stop here": say(type="result", is_error=True, result=args); sys.exit(1)
    if tool == "wait": import time; time.sleep(60)
    say(type="assistant", message={"content": [{"type": "text", "text": f"Step {n}"}, {"type": "tool_use", "id": str(n), "name": "mcp__robot__" + tool, "input": args}]})
    r = ask("tools/call", name=tool, arguments=args)
    say(type="user", message={"content": [{"type": "tool_result", "tool_use_id": str(n), "is_error": r.get("isError", False)}]})
say(type="result", is_error=False, result="Done")
'''


class Fake(Claude):
    def __init__(self, *steps): self.steps = steps
    def command(self, work, server): return [sys.executable, "-c", FAKE, json.dumps(self.steps), *server]


def test_a_broken_robot_without_wheels_all_the_way(tmp_path):
    write_obj(tmp_path / "bot.obj", nose=True); robot = open_robot(tmp_path / "bot.obj", tmp_path); told = []
    m = robot.model; lay = make_layout(m, robot.wheels); f = lay.fronts()[0]; left = np.cross(AXES[lay.up], AXES[f]); mid = np.mean([w.center for w in lay.wheels], axis=0)
    wheels = {c: {"center": [float(v * 1000) for v in next(w.center for w in lay.wheels if ((w.center - mid) @ AXES[f] > 0) == c.startswith("front")
                                                           and ((w.center - mid) @ left > 0) == c.endswith("left"))]} for c in CORNERS}
    a = answer(up=lay.up, front=f, wheels=wheels, name="Bolt")
    run = Run(Fake(["look", {"from": "-Y"}], ["look", {"from": "sideways"}], ["repair", {"repairs": [{"do": "remove", "parts": [p for w in robot.wheels for p in w.objects]}]}],
                   ["submit", {**a, "up": "nope"}], ["submit", a]), robot)
    fixed, r = run(lambda *e: told.append(e))
    assert [k for k, _ in told] == ["say", "look", "say", "look", "say", "model", "say", "say", "answer"]
    assert fixed.repaired and not fixed.wheels[0].objects and r.name == "Bolt" and run.said == a and not find_candidates(fixed.model)
    assert len(robot.wheels[0].objects) and not robot.repaired  # the robot it was given is as it was
    assert export(fixed, r.layout, r.up, r.front, r.name, tmp_path / "out", mechanisms=r.mechanisms) == []
    xyz = [[float(v) for v in j.find("origin").get("xyz").split()] for j in ET.parse(tmp_path / "out/robotfile.urdf").getroot().findall("joint")][:4]
    assert sorted((round(x), round(z)) for x, _, z in xyz) == [(-18, -15), (-18, 15), (18, -15), (18, 15)]


@pytest.mark.parametrize("why,says", [("Not logged in · Please run /login", "sign in"), ("You've hit your limit · resets 3pm", "resets 3pm"), ("Hmm", "Try again")])
def test_when_it_gives_up(tmp_path, why, says):
    robot = Robot("bot", tmp_path, model(), [])
    with pytest.raises(ImportFailed, match=says): Run(Fake(["stop here", why]), robot)()


def test_stop(tmp_path):
    run = Run(Fake(["wait", {}]), Robot("bot", tmp_path, model(), [])); threading.Timer(1, run.stop).start(); t = time.time()
    with pytest.raises(Stopped): run()
    assert time.time() - t < 10


def test_it_uses_the_account_and_never_an_api_key(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x"); assert "ANTHROPIC_API_KEY" not in Claude().environment()
    monkeypatch.setattr(Claude, "program", lambda self: "claude"); c = Claude().command(tmp_path, ["python", "server"])
    assert c[c.index("--tools") + 1] == "" and "--strict-mcp-config" in c  # it can't touch files or run anything


def test_the_app_works_without_it():
    code = "import sys; sys.modules['robot_importer.ai'] = None; import robot_importer.app as a, robot_importer.cli; assert a.AiPanel is None; assert not any('robot_importer.ai.' in m for m in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src"), "QT_QPA_PLATFORM": "offscreen"})
