"""The desktop app: drop in a model, answer one easy question per screen, get a robot for the game."""
from __future__ import annotations

import os
import re
import sys
import tempfile
import traceback
from html import escape
from pathlib import Path

if sys.platform.startswith("linux") and os.environ.get("WAYLAND_DISPLAY") and os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")  # the 3D view (VTK) needs X11; XWayland provides it
os.environ.setdefault("QT_API", "pyside6")

import numpy as np
import pyvista as pv
from PySide6.QtCore import QEvent, QStandardPaths, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
                               QProgressBar, QPushButton, QStackedWidget, QVBoxLayout, QWidget)
from pyvistaqt import QtInteractor
from vtkmodules.vtkRenderingCore import vtkCellPicker

from .detect import AXES, LayoutError, find_drive_wheels, make_layout
from .mechanisms import (ABOVE_ROBOT, BIN_WIDTH, DISTANCES, LIP_HEIGHT, REACH_IN, REACH_OUT, SIDES, TOP_HEIGHT, TOP_SETBACK,
                         TURRET, Mechanisms, facing, fly, shot)
from .movers import find, find_bar, find_blocker
from .parts import look_at
from .pipeline import OPENABLE, TEMP, ImportFailed, export, open_robot

try: from .ai.panel import AiPanel
except ImportError: AiPanel = None  # the AI helper is optional

GREY, ORANGE, GREEN, BLUE = (176, 182, 190), (255, 140, 0), "#1a9850", "#1f6feb"
FROM = {"near": "About 2 feet from the hive.", "medium": "About 3 and a half feet from the hive, where the robot starts.",
        "far": "About 5 feet from the hive."}

TURNS = {"All the way round": "360", "270 degrees": "-135..135", "180 degrees": "-90..90", "90 degrees": "-45..45"}
MOVING = {"bar parts": "swings", "blocker parts": "slides", "turret parts": "turns"}  # screens where you click the parts that move

STYLE = """
QMainWindow { background: #f4f7fa; }
QLabel { color: #1c2733; font-size: 17px; }
QLabel#title { font-size: 32px; font-weight: 700; }
QLabel#drop { border: 3px dashed #9db2c6; border-radius: 18px; background: white; font-size: 24px; color: #4a5d70; }
QLabel#card { border-radius: 14px; background: white; padding: 18px; font-size: 18px; }
QLineEdit { font-size: 22px; padding: 12px; border: 2px solid #9db2c6; border-radius: 10px; background: white; color: #1c2733; }
QPushButton { font-size: 20px; font-weight: 600; padding: 14px 16px; min-width: 64px; border-radius: 12px; border: 2px solid #9db2c6;
              background: white; color: #1c2733; }
QPushButton:hover { border-color: #1f6feb; }
QPushButton:checked { background: #1a9850; border-color: #1a9850; color: white; }
QPushButton#main { background: #1f6feb; border-color: #1f6feb; color: white; }
QPushButton#link { font-size: 16px; font-weight: 400; border: none; background: transparent; color: #4a5d70; text-decoration: underline; padding: 4px; }
QPushButton:disabled { color: #a9b4bf; border-color: #d5dde5; background: #eef2f5; }
"""


class Job(QThread):
    """Runs one slow function off the window's thread."""
    step, done, failed = Signal(str), Signal(object), Signal(str, str)

    def __init__(self, work, parent):
        super().__init__(parent); self.work = work

    def run(self):
        try: result = self.work(self.step.emit)
        except (ImportFailed, LayoutError) as e: self.failed.emit(str(e), getattr(e, "details", ""))
        except Exception as e: self.failed.emit(f"Something unexpected went wrong: {e}", traceback.format_exc())
        else: self.done.emit(result)


def button(text, do, kind=""):
    b = QPushButton(text); b.setObjectName(kind); b.setCursor(Qt.CursorShape.PointingHandCursor)
    b.clicked.connect(lambda: do()); return b


class Window(QMainWindow):
    """One question at a time. `steps()` says which questions this robot needs; `show_step` draws one of them."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Robot Importer"); self.resize(1100, 820); self.setAcceptDrops(True); self.setStyleSheet(STYLE)
        self.robot = self.layout_ = self.job = self.mesh = self.press = None
        self.temp = tempfile.TemporaryDirectory(dir=TEMP, prefix="robot-import-", ignore_cleanup_errors=True)
        self.opened = 0
        self.folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DownloadLocation) or str(Path.home())
        self.reset_answers()

        self.title, self.hint = QLabel(), QLabel()
        self.title.setObjectName("title")
        for w in (self.title, self.hint): w.setAlignment(Qt.AlignmentFlag.AlignCenter); w.setWordWrap(True)

        self.view = QtInteractor(self); self.view.set_background("white", top="#dfe7ef")
        self.view.interactor.setAcceptDrops(False)  # let dropped files reach the window
        self.view.interactor.installEventFilter(self)
        self.drop = QLabel("Drop your CAD file here"); self.drop.setObjectName("drop"); self.drop.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.card = QLabel(); self.card.setObjectName("card"); self.card.setWordWrap(True); self.card.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.middle = QStackedWidget()
        for w in (self.drop, self.view.interactor, self.card): self.middle.addWidget(w)

        self.busy = QProgressBar(); self.busy.setRange(0, 0); self.busy.setTextVisible(False); self.busy.hide()
        self.name = QLineEdit(); self.name.setMaxLength(40); self.name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.name.textChanged.connect(self.name_changed); self.name.returnPressed.connect(self.save); self.name.hide()
        self.answers = QHBoxLayout(); self.answers.setSpacing(14)
        self.back = button("\u2190 Go back", self.go_back, "link"); self.links = QHBoxLayout()
        bottom = QHBoxLayout(); bottom.addWidget(self.back); bottom.addStretch(1); bottom.addLayout(self.links)

        page = QWidget(); col = QVBoxLayout(page); col.setContentsMargins(28, 22, 28, 18); col.setSpacing(14)
        col.addWidget(self.title); col.addWidget(self.hint); col.addWidget(self.middle, 1); col.addWidget(self.busy)
        col.addWidget(self.name, 0, Qt.AlignmentFlag.AlignHCenter); self.name.setFixedWidth(460)
        col.addLayout(self.answers); col.addLayout(bottom)
        self.ai = AiPanel(self) if AiPanel else None
        if self.ai:
            whole = QWidget(); row = QHBoxLayout(whole); row.setContentsMargins(0, 0, 0, 0); row.setSpacing(0)
            row.addWidget(page, 1); row.addWidget(self.ai); page = whole
        self.setCentralWidget(page)
        self.show_step("start")

    # ---- which question comes next
    def reset_answers(self):
        """The best guess for every question. They're what is picked when its screen opens."""
        self.up = self.front = None; self.fix_wheels = self.ask_up = False
        self.picks_up, self.pickup, self.shoots, self.shoot, self.distance = True, "front", True, "front", "medium"
        self.turret = False
        self.website = self.dual = self.catapult = self.bar = self.blocker = False; self.mecanum, self.range = True, "360"
        self.swings = self.slides = self.turns = None  # the objects the owner says move; None: the ones I found
        self.solids = self.looked = None; self.sure = True

    def guess(self):
        """Look at the names and shapes of the parts once the wheels and the front are known. Every answer stays a guess until it's asked."""
        for_ = (self.up, self.front, *(w.objects for w in self.robot.wheels), id(self.robot.model))
        if self.looked == for_: self.go_next(); return
        model, layout, up, front = self.robot.model, self.layout_, self.up, self.front

        def work(step):
            step("Looking for the intake, the shooter and the parts that move"); r = look_at(model, layout, up, front)
            f = find(r); return r, f, find_bar(r, f.pickup), find_blocker(r)

        def then(result):
            self.solids, f, bar, blocker = result; self.looked = for_; self.bars = {f.pickup: bar}
            self.pickup, self.shoot, self.sure, self.turret = f.pickup, f.shoot, f.sure, f.turret
            self.dual, self.catapult, self.blocker, self.bar, self.mecanum = f.dual, f.catapult, f.has_blocker, bar is not None, self.solids.mecanum
            self.found_blocker, self.found_turret = blocker, f.turns; self.swings = self.slides = self.turns = None
            self.step = "front"; self.go_next()
        self.start("Looking at the parts...", work, then)

    def moving(self) -> list[int]:
        """The objects that move on this screen: the owner's choice, or what I found."""
        mine = getattr(self, MOVING[self.step])
        if mine is not None: return mine
        got = {"bar parts": self.found_bar, "blocker parts": lambda: self.found_blocker,
               "turret parts": lambda: self.found_turret}[self.step]()
        return [p.index for p in got.parts] if got else []

    def found_bar(self):
        side = self.pickup if self.picks_up else None
        if side not in self.bars: self.bars[side] = find_bar(self.solids, side)
        return self.bars[side]

    def toggle_moving(self, index):
        solids = {p.index: p for p in self.solids.parts}
        if index not in solids: self.hint.setText("That's a wheel, or a loose part I left out. Click a part that moves."); return
        group = [index]
        if self.step == "turret parts" and "/" in solids[index].path:  # a turret is many parts: take its whole assembly
            top = solids[index].path.split("/")[0]; group = [i for i, p in solids.items() if p.path.split("/")[0] == top]
        now = self.moving(); setattr(self, MOVING[self.step], [i for i in now if i not in group] if index in now else now + [i for i in group if i not in now])
        self.show_step(self.step)

    def steps(self):
        s = ["wheels"] if self.fix_wheels or not self.layout_ else []
        s += ["up"] if self.ask_up else []
        s += ["front", "where", "picks up"]; here = not self.website  # the website's game can't move anything or use two shooters
        if self.picks_up: s += ["pickup side", "shoots"]
        if self.picks_up and self.shoots:
            s += ["dual"] if here else []
            s += ["kind", "turret"]
            if not self.turret: s += ["shoot side"]
            elif here: s += ["turret range", "turret parts"]
            s += ["distance"]
        if here:
            s += ["bar", "bar parts"] if self.bar else ["bar"]
            s += ["blocker", "blocker parts"] if self.blocker else ["blocker"]
        return s + ["drive", "name"]

    def go_next(self):
        s = self.steps(); self.show_step(s[s.index(self.step) + 1])

    def go_back(self):
        s = self.steps()
        if self.step == "done": self.show_step("name")
        elif self.step not in s or s.index(self.step) == 0: self.show_step("start")
        else: self.show_step(s[s.index(self.step) - 1])

    def answer(self, **values):
        for k, v in values.items(): setattr(self, k, v)
        self.go_next()

    # ---- drawing a screen
    def screen(self, title, hint="", middle=None, buttons=(), links=()):
        self.title.setText(title); self.hint.setText(hint); self.hint.setVisible(bool(hint))
        self.middle.setCurrentWidget(middle or self.view.interactor)
        for row, items in ((self.answers, buttons), (self.links, links)):
            while row.count():
                w = row.takeAt(0).widget()
                if w: w.hide(); w.deleteLater()
            if row is self.answers: row.addStretch(1)
            for b in items: row.addWidget(b)
            if row is self.answers: row.addStretch(1)
        self.name.hide(); self.back.show()

    def show_step(self, step):
        self.step = step
        getattr(self, "step_" + step.replace(" ", "_"))()
        if self.robot:
            self.draw()
            if step != "wheels": self.aim()
        if self.ai: self.ai.refresh()

    def step_start(self):
        self.screen("Put your robot in the game", "Export your robot from your CAD program as a STEP file first.", self.drop,
                    [button("Choose a file...", self.choose_file, "main")])
        self.back.setVisible(False)

    def step_wheels(self):
        n = len(self.robot.wheels); problem = ""
        if n == 4 and not self.layout_: problem = "Those 4 don't sit in a rectangle. Click the wrong one to take it off."
        hint = problem or ("These are the wheels I'll use. Click one to change it." if n == 4 else
                           f"Click each wheel the robot drives on. {n} of 4 so far.")
        ok = button("Next", self.go_next, "main"); ok.setEnabled(self.layout_ is not None)
        links = [button("Start over", self.clear_wheels, "link")] if n else []
        self.screen("Which are the wheels?", hint, None, [ok], links)

    def step_up(self):
        self.screen("Is your robot the right way up?", "", None,
                    [button("Yes", self.go_next, "main"), button("No, flip it over", self.flip)])

    def step_front(self):
        notes = " ".join(self.layout_.warnings)
        self.screen("Is this the front?", notes or "The green arrow shows which way your robot drives forward.", None,
                    [button("Yes", self.guess, "main"), button("No, it's the other end", self.turn_round)],
                    [button("It's upside down", self.flip, "link"), button("The wheels are wrong", self.wrong_wheels, "link")])

    def step_where(self):
        here, there = (button(t, lambda v=v: self.answer(website=v), "main" if self.website == v else "")
                       for t, v in (("The game I downloaded", False), ("The website", True)))
        self.screen("Where will you play?", "The downloaded game can also turn turrets, slide blockers, swing flip-down bars and use two shooters. The website's can't yet.",
                    None, [here, there])

    def step_picks_up(self):
        self.yes_no("Does it pick up game pieces?", "picks_up")

    def step_pickup_side(self):
        self.choose("Which side do the pieces go in?", "Pollen that touches the green area gets picked up." + (" On the website, nectar was left on the floor when tested." if self.website else ""), "pickup", SIDES)

    def step_shoots(self):
        self.yes_no("Does it shoot them?", "shoots")

    def step_turret(self):
        self.yes_no("Does your shooter turn on a turret?", "turret", "The website's game can't turn it, so there it shoots straight ahead." if self.website else
                    "If it does, it aims at your closest bin by itself. No turret? Choose No.")

    def step_dual(self):
        one, two = (button(t, lambda v=v: self.answer(dual=v), "main" if self.dual == v else "")
                    for t, v in (("One, for pollen", False), ("Two, for pollen and nectar", True)))
        self.screen("How many shooters does it have?", "With one shooter it picks up pollen only.", None, [one, two])

    def step_kind(self):
        fly_, cat = (button(t, lambda v=v: self.answer(catapult=v), "main" if self.catapult == v else "") for t, v in (("Spinning wheels", False), ("A catapult", True)))
        self.screen("What throws the pieces?", "", None, [fly_, cat])

    def step_turret_range(self):
        def pick(v): self.range = v; self.show_step(self.step)
        row = []
        for text, v in TURNS.items():
            b = button(text, lambda v=v: pick(v)); b.setCheckable(True); b.setChecked(self.range == v); row.append(b)
        self.screen("How far can the turret turn?", "The middle of its turn is the robot's front.", None, [*row, button("Next", self.go_next, "main")])

    def step_turret_parts(self): self.pick_parts("Which parts turn with the turret?", "Click an assembly to add it or take it off.")

    def step_bar(self): self.yes_no("Does it have a flip-down bar?", "bar", "A bar that swings down to knock pollen off the flower or pull it in.")

    def step_bar_parts(self): self.pick_parts("Which parts swing down?", "Leave out its servos, gears and stops. Click a part to add it or take it off.")

    def step_blocker(self): self.yes_no("Does it have a blocker that slides up?", "blocker", "Something tall that goes up to block shots.")

    def step_blocker_parts(self): self.pick_parts("Which parts slide up?", "Leave out rails, servos and guides that stay where they are. Click a part to add it or take it off.")

    def pick_parts(self, title, hint):
        n = len(self.moving())
        self.screen(title, f"{'The orange parts move' if n else 'I found none, so nothing will move'}. {hint}", None, [button("Next", self.go_next, "main")],
                    [button("Use my first guess", self.first_guess, "link")] if getattr(self, MOVING[self.step]) is not None else [])

    def first_guess(self): setattr(self, MOVING[self.step], None); self.show_step(self.step)

    def step_drive(self): self.yes_no("Can it drive sideways?", "mecanum", "Robots with mecanum wheels can. With plain wheels it only drives forward, back and turns.")

    def step_shoot_side(self):
        self.choose("Which way does it shoot?", "" if self.sure else "I couldn't tell from your CAD, so please check this one.", "shoot", SIDES)

    def step_distance(self):
        self.choose("How far from the hive does it shoot?", FROM[self.distance] + " It aims for the raised bin.", "distance", DISTANCES)

    def yes_no(self, title, what, hint=""):
        yes, no = (button(t, lambda v=v: self.answer(**{what: v}), "main" if getattr(self, what) == v else "")
                   for t, v in (("Yes", True), ("No", False)))
        self.screen(title, hint, None, [yes, no])

    def choose(self, title, hint, what, options):
        def pick(v): setattr(self, what, v); self.show_step(self.step)
        row = []
        for v in options:
            b = button(v.capitalize(), lambda v=v: pick(v)); b.setCheckable(True); b.setChecked(getattr(self, what) == v); row.append(b)
        self.screen(title, hint, None, [*row, button("Next", self.go_next, "main")])

    def step_name(self):
        self.save_button = button("Make my robot", self.save, "main")
        self.screen("What's your robot called?", "", None, [self.save_button])
        self.name.show(); self.name.setFocus(); self.name.selectAll(); self.name_changed()

    def name_changed(self):
        if self.step == "name" and hasattr(self, "save_button"): self.save_button.setEnabled(bool(self.name.text().strip()))

    def step_done(self):
        text = (f"<p>In the game, click <b>Import</b> and drop in this folder:</p><p style='font-size:22px'><b>{escape(self.out.name)}</b></p>"
                f"<p style='color:#4a5d70'>It's in {escape(str(self.out.parent))}</p><p></p><p>{'<br>'.join(self.keys())}</p>")
        if self.problems: text = ("<p><b>It might not work properly:</b></p><p>" + "<br>".join(map(escape, self.problems)) + "</p><p></p>" + text)
        self.card.setText(text)
        self.screen("Your robot is ready!" if not self.problems else "Your robot is made, but check it", "", self.card,
                    [button("Show me the folder", self.show_folder, "main"), button("Do another robot", lambda: self.show_step("start"))])

    def keys(self):
        """What to press in the game."""
        keys = ["<b>W A S D</b> to drive, <b>Q E</b> to turn"]
        if self.picks_up: keys.append("Hold <b>R</b> to pick up" + (", hold <b>V</b> to shoot" if self.shoots else ", press <b>F</b> to drop"))
        if self.shoots and self.picks_up and self.dual and not self.website: keys.append("Hold <b>G</b> to shoot nectar")
        if self.bar and not self.website: keys.append("<b>N</b> to flip the bar down and up")
        if self.blocker and not self.website: keys.append("<b>B</b> to slide the blocker up and down")
        return keys

    def show_folder(self): QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.out)))

    # ---- opening
    def dragEnterEvent(self, e):
        urls = e.mimeData().urls()
        if not self.job and len(urls) == 1 and urls[0].isLocalFile(): e.acceptProposedAction()

    def dropEvent(self, e): self.open(e.mimeData().urls()[0].toLocalFile())

    def choose_file(self):
        kinds = " ".join("*" + s for s in sorted(OPENABLE))
        path, _ = QFileDialog.getOpenFileName(self, "Choose your robot", "", f"Robot models ({kinds} {kinds.upper()})")
        if path: self.open(path)

    def open(self, path):
        if self.job: return
        self.opened += 1; work = Path(self.temp.name) / str(self.opened); work.mkdir()
        self.start("Looking at your robot...", lambda step: open_robot(path, work, step), self.show_robot)

    def show_robot(self, robot):
        self.robot = robot; self.reset_answers(); self.name.setText(robot.name); self.show_model(robot.model)
        self.wheels_changed()
        self.fix_wheels = self.layout_ is None
        self.ask_up = self.layout_ is not None and self.layout_.up is None
        self.show_step(self.steps()[0]); self.aim()

    def show_model(self, m):
        self.view.clear(); self.view.add_light(pv.Light(light_type="headlight", intensity=0.95))  # clear() takes the lights away too
        self.mesh = pv.PolyData.from_regular_faces(m.verts, m.tris)
        self.mesh.cell_data["color"] = np.full((len(m.tris), 3), GREY, np.uint8)
        self.actor = self.view.add_mesh(self.mesh, scalars="color", rgb=True, name="robot", ambient=0.35, diffuse=0.85, reset_camera=False)
        self.picker = vtkCellPicker(); self.picker.SetTolerance(0.0005); self.picker.PickFromListOn(); self.picker.AddPickList(self.actor)

    # ---- wheels
    def eventFilter(self, obj, e):
        if e.type() == QEvent.Type.MouseButtonPress and e.button() == Qt.MouseButton.LeftButton: self.press = e.position()
        elif e.type() == QEvent.Type.MouseButtonRelease and e.button() == Qt.MouseButton.LeftButton and self.press is not None:
            moved = (e.position() - self.press).manhattanLength(); self.press = None
            if moved < 5 and self.robot and not self.job and (self.step == "wheels" or self.step in MOVING): self.click(e.position().x(), e.position().y())
        return super().eventFilter(obj, e)

    def click(self, x, y):
        scale = self.view.interactor.devicePixelRatioF()
        height = self.view.render_window.GetSize()[1]
        if not self.picker.Pick(x * scale, height - y * scale - 1, 0, self.view.renderer) or self.picker.GetCellId() < 0: return
        part = int(self.robot.model.part[self.picker.GetCellId()])
        self.toggle_part(part) if self.step == "wheels" else self.toggle_moving(part)

    def toggle_part(self, part):
        hits = [w for w in self.robot.candidates if part in w.parts]
        if not hits: self.hint.setText("That doesn't look like a wheel. Click right on one of the wheels."); return
        w = max(hits, key=lambda w: w.diameter); now = self.robot.wheels
        if w in now: now.remove(w)
        elif len(now) == 4: self.hint.setText("You already have 4. Click a wrong one to take it off first."); return
        else: now.append(w)
        self.wheels_changed(); self.show_step("wheels")

    def clear_wheels(self): self.robot.wheels.clear(); self.wheels_changed(); self.show_step("wheels")

    def wrong_wheels(self):
        self.fix_wheels = True
        if any(w.placed for w in self.robot.wheels):  # the AI's; only wheels that are in the model can be clicked
            self.robot.wheels = find_drive_wheels(self.robot.candidates); self.wheels_changed()
        self.show_step("wheels")

    def wheels_changed(self):
        self.layout_ = None
        if len(self.robot.wheels) == 4:
            try: self.layout_ = make_layout(self.robot.model, self.robot.wheels)
            except LayoutError: return
            if self.up not in self.layout_.ups(): self.up = self.layout_.up or self.layout_.ups()[0]
            if self.front not in self.layout_.fronts(): self.front = self.layout_.fronts()[0]
            self.ask_up = self.ask_up or self.layout_.up is None

    # ---- up and front
    def flip(self):
        ups = self.layout_.ups(); self.up = ups[1 - ups.index(self.up)]; self.draw(); self.aim()

    def turn_round(self):
        fronts = self.layout_.fronts(); self.front = fronts[1 - fronts.index(self.front)]; self.draw(); self.aim()

    # ---- the picture
    def directions(self):
        f, up = AXES[self.front], AXES[self.up]; left = np.cross(up, f)
        return {"front": f, "back": -f, "left": left, "right": -left}

    def draw(self):
        """Colour the wheels and show the answer to the question on screen."""
        m = self.robot.model
        color = np.full((len(m.tris), 3), GREY, np.uint8)
        if self.step in ("wheels", "front", "up"):
            color[np.isin(m.part, [p for w in self.robot.wheels for p in w.parts])] = ORANGE
        if self.step in MOVING: color[np.isin(m.part, self.moving())] = ORANGE
        self.mesh.cell_data["color"] = color
        for n in ("arrow", "label", "zone", "path", "bin"): self.view.remove_actor(n, render=False)
        if self.layout_ and self.step not in ("wheels", "start", "done"):
            lo, hi = self.mesh.points.min(0), self.mesh.points.max(0)
            up, ways = AXES[self.up], self.directions()
            edge = lambda d: np.where(d > 0, hi, np.where(d < 0, lo, (lo + hi) / 2))  # middle of one face of the robot
            show = dict(opacity=1, reset_camera=False, pickable=False)
            floor = edge(-up) @ up
            on_floor = lambda p: p + up * (floor - p @ up + 0.01)
            if self.step != "up":
                d = ways["front"]; start = on_floor(edge(d) + d * (REACH_OUT / 1000 + 0.02))
                self.view.add_mesh(pv.Arrow(start=start, direction=d, scale=0.14, shaft_radius=0.07, tip_radius=0.18), name="arrow",
                                   color=GREEN if self.step == "front" else "#8796a5", **show)
                self.view.add_point_labels(np.array([start + d * 0.2]), ["FRONT"], name="label", font_size=22, bold=True, shape_color="white",
                                           text_color="black", show_points=False, always_visible=True, reset_camera=False, pickable=False)
            if self.step == "pickup side":
                d = ways[self.pickup]; a, b = lo.copy(), hi.copy(); k = int(np.argmax(np.abs(d)))
                out, in_ = sorted((edge(d)[k] + d[k] * REACH_OUT / 1000, edge(d)[k] - d[k] * REACH_IN / 1000)); a[k], b[k] = out, in_
                v = int(np.argmax(np.abs(up))); top = floor + 0.2
                a[v], b[v] = sorted((floor * up[v], top * up[v]))
                self.view.add_mesh(pv.Box(bounds=np.c_[a, b].ravel()), name="zone", color=GREEN, show_edges=True, **{**show, "opacity": 0.45})
            if self.step in ("shoot side", "distance"):
                d = ways[facing(self.range) if self.turret else self.shoot]; base = on_floor((lo + hi) / 2); height = edge(up) @ up - floor + ABOVE_ROBOT / 1000
                point = lambda out, high: base + d * out + up * high
                if self.step == "distance":
                    away = DISTANCES[self.distance]; speed, angle = shot(away, height, self.catapult)
                    path = fly(speed * np.cos(np.radians(angle)), speed * np.sin(np.radians(angle)), height, LIP_HEIGHT + 0.05)
                    wide = np.cross(up, d) * BIN_WIDTH / 2; lip, top = point(away, LIP_HEIGHT), point(away + TOP_SETBACK, TOP_HEIGHT)
                    ring = np.array([lip - wide, lip + wide, top + wide, top - wide, lip - wide])
                    self.view.add_mesh(pv.lines_from_points(ring).tube(radius=0.015), name="bin", color=GREEN, **show)
                else: path = np.array([(t, height + 2 * t - 3 * t * t) for t in np.linspace(0, 0.5, 30)])
                self.view.add_mesh(pv.Spline(np.array([point(*p) for p in path]), 80).tube(radius=0.015 if self.step == "distance" else 0.008),
                                   name="path", color=BLUE, **show)
        self.view.render()

    def aim(self):
        """Look from in front, a bit to the side and above, far enough away to fit everything in."""
        up = AXES[self.up] if self.up else np.array([0, 0, 1.0])
        if self.layout_:
            w = self.directions()
            # on the distance screen, look from the side the ball doesn't come towards
            look = 1.0 * w["front"] + 0.8 * w["left"] + 0.9 * up
            if self.step == "distance": look = np.cross(up, w[side := facing(self.range) if self.turret else self.shoot]) * (1 if side in ("back", "right") else -1) + 0.45 * up
        else: look = np.array([1.0, -1.2, 0.8])
        c = np.array(self.mesh.center)
        self.view.camera_position = [tuple(c + look), tuple(c), tuple(up)]
        self.view.reset_camera(); self.view.camera.zoom(1.15); self.view.render()

    # ---- making the folder
    def save(self):
        name = self.name.text().strip()
        if self.job or not name: return
        out = self.new_folder(name)
        robot, layout, up, front = self.robot, self.layout_, self.up, self.front
        shoot = None if not (self.picks_up and self.shoots) else TURRET if self.turret else self.shoot
        chosen = lambda v: tuple(v) if v else None
        # nothing left orange: the owner says that nothing moves
        does = Mechanisms(self.pickup if self.picks_up else None, shoot, self.distance, self.website, self.dual, self.catapult, self.range, "front" if self.turns == [] else "auto",
                          turret_parts=chosen(self.turns), bar=self.bar and self.swings != [], bar_parts=chosen(self.swings) if self.bar else None, bar_only=True,
                          blocker=self.blocker and self.slides != [], blocker_parts=chosen(self.slides) if self.blocker else None, mecanum=self.mecanum)
        self.start("Making your robot...", lambda step: (export(robot, layout, up, front, name, out, step, does), out), self.saved)

    def new_folder(self, name) -> Path:
        safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(". ") or "robot"
        out = Path(self.folder) / f"{safe} - game folder"; n = 2
        while out.exists(): out = Path(self.folder) / f"{safe} - game folder {n}"; n += 1
        return out

    def saved(self, result):
        self.problems, self.out = result; self.show_step("done")

    # ---- shared
    def start(self, title, work, then):
        before = self.step
        self.card.setText("This takes a moment.")
        self.screen(title, " ", self.card); self.back.hide(); self.busy.show(); self.step = "busy"
        if self.ai: self.ai.refresh()
        self.job = Job(work, self)
        self.job.step.connect(lambda s: self.card.setText(s + "..."))
        self.job.done.connect(lambda r: (self.finish(), then(r)))
        self.job.failed.connect(lambda m, d: (self.finish(), self.show_step(before), self.complain(m, d)))
        self.job.start()

    def finish(self):
        self.job.wait(); self.job = None; self.busy.hide()

    def complain(self, message, details):
        box = QMessageBox(QMessageBox.Icon.Warning, "Robot Importer", message, QMessageBox.StandardButton.Ok, self)
        if details: box.setDetailedText(details)
        box.exec()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.ai: self.ai.setFixedWidth(max(230, min(330, int(self.width() * 0.36))))

    def closeEvent(self, e):
        if self.ai: self.ai.stop()
        if self.job: self.job.wait()
        self.view.close(); self.temp.cleanup(); super().closeEvent(e)


def run_app(path=None) -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    w = Window(); w.show()
    if path: w.open(path)
    return app.exec()
