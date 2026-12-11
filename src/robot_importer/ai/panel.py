"""The AI helper beside the first question: one button, and then you watch it work."""
from __future__ import annotations

import json
import re
import traceback
from html import escape

import numpy as np
from PySide6.QtCore import QEvent, QPropertyAnimation, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QComboBox, QGraphicsOpacityEffect, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

from ..detect import AXES
from ..mechanisms import TURRET
from ..pipeline import ImportFailed, export
from .agents import AGENTS, Run, Stopped
from .answer import AnswerError, part_ids
from .look import camera, direction, pickup_box, shot_paths, wheel_shape

GREY, ORANGE = (176, 182, 190), (255, 140, 0)
SHOWN = 6  # sentences on screen
STYLE = """
#ai { background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #2b1d52, stop:1 #16294f); }
#ai QLabel { color: #e9e6f7; font-size: 16px; background: transparent; }
#ai QLabel#head { font-size: 25px; font-weight: 700; color: white; }
#ai QLabel#small { font-size: 13px; color: #a9a5cc; }
#ai QLabel#said { font-size: 16px; color: white; background: rgba(255, 255, 255, 28); border-radius: 12px; padding: 11px 13px; }
#ai QPushButton#magic { font-size: 19px; font-weight: 700; color: white; border: none; border-radius: 14px; padding: 17px 10px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #8b5cf6, stop:1 #ec6a9c); }
#ai QPushButton#magic:hover { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #9d75ff, stop:1 #ff82b2); }
#ai QPushButton#magic:disabled { background: #4b4570; color: #a9a5cc; }
#ai QPushButton#quiet { font-size: 15px; font-weight: 400; color: #cfcaf0; border: none; background: transparent; text-decoration: underline; padding: 4px; }
#ai QComboBox { font-size: 16px; color: white; background: rgba(255, 255, 255, 28); border: 1px solid #6f65a8; border-radius: 10px; padding: 9px 12px; }
#ai QComboBox QAbstractItemView { color: white; background: #33285c; selection-background-color: #8b5cf6; }
#ai QLineEdit { font-size: 15px; color: white; background: rgba(255, 255, 255, 28); border: 1px solid #6f65a8; border-radius: 10px; padding: 9px 11px; }
"""


class AiJob(QThread):
    told, done, failed = Signal(str, object), Signal(object), Signal(str, str)

    def __init__(self, run, folder, parent):
        super().__init__(parent); self.go, self.folder = run, folder

    def run(self):
        tell = self.told.emit
        try:
            robot, a = self.go(lambda kind, what: tell(kind, what))
            tell("say", "Putting it all together for the game.")
            out = self.folder(a.name)
            problems = export(robot, a.layout, a.up, a.front, a.name, out, mechanisms=a.mechanisms)
            if self.go.stopped: raise Stopped
        except Stopped: self.failed.emit("", "")
        except ImportFailed as e: self.failed.emit(str(e), e.details)
        except Exception as e: self.failed.emit(f"Something unexpected went wrong: {e}", traceback.format_exc())
        else: self.done.emit((robot, a, problems, out))


class AiPanel(QWidget):
    """`window` is the app. This reads its robot, borrows its 3D view while the AI works, and fills in its answers."""

    def __init__(self, window):
        super().__init__(window); self.w = window; self.run = None; self.answer = None
        self.setObjectName("ai"); self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground); self.setStyleSheet(STYLE)
        label = lambda name, text="": self._label(name, text)
        self.head, self.text, self.small = label("head"), label("text"), label("small")
        self.who = QComboBox(); self.who.addItems([a.name for a in AGENTS]); self.who.currentIndexChanged.connect(lambda _: self.refresh())
        self.go = self._button("magic", "✨  Set it up for me", lambda: self.begin())
        self.get = self._button("quiet", "", lambda: QDesktopServices.openUrl(QUrl(self.agent.install)))
        self.feed = QVBoxLayout(); self.feed.setSpacing(9)
        self.stop_button = self._button("quiet", "Stop", self.stop)
        self.wrong = QLineEdit(); self.wrong.setPlaceholderText("Something wrong? Say what..."); self.wrong.setMaxLength(500); self.wrong.returnPressed.connect(self.again)
        self.redo = self._button("magic", "Fix it", self.again)
        col = QVBoxLayout(self); col.setContentsMargins(24, 30, 24, 22); col.setSpacing(14)
        for x in (self.head, self.text): col.addWidget(x)
        col.addLayout(self.feed)
        for x in (self.who, self.go, self.get, self.wrong, self.redo): col.addWidget(x)
        col.addStretch(1); col.addWidget(self.small); col.addWidget(self.stop_button)
        self.clock = QTimer(self); self.clock.setInterval(33); self.clock.timeout.connect(self.move_camera)
        window.view.interactor.installEventFilter(self)
        self.hide()

    def _label(self, name, text=""):
        l = QLabel(text); l.setObjectName(name); l.setWordWrap(True); l.setTextFormat(Qt.TextFormat.RichText if name == "text" else Qt.TextFormat.PlainText); return l

    def _button(self, name, text, do):
        b = QPushButton(text); b.setObjectName(name); b.setCursor(Qt.CursorShape.PointingHandCursor); b.clicked.connect(lambda: do()); return b

    @property
    def agent(self): return AGENTS[self.who.currentIndex()]

    # ---- which face the panel shows
    def refresh(self):
        """Called whenever the app's screen changes."""
        step = self.w.step
        if not step.startswith("ai"): self.clock.stop()
        offer = bool(self.w.robot) and step not in ("start", "busy", "done", "ai", "ai done") and step == self.w.steps()[0]
        self.setVisible(offer or step.startswith("ai"))
        for x in (self.who, self.go): x.setVisible(offer)
        self.stop_button.setVisible(step == "ai"); self.wrong.setVisible(step == "ai done"); self.redo.setVisible(step == "ai done")
        self.get.hide(); self.small.setVisible(offer)
        if offer:
            here = self.agent.program() is not None; name = self.agent.name
            self.clear_feed(); self.head.setText("Or let AI do it")
            self.text.setText(f"{name} looks at your robot, works out how it drives, picks up and shoots, and sets everything up.<br><br>"
                              "Missing wheels? Broken model? It fixes that too.")
            self.go.setEnabled(here); self.get.setVisible(not here); self.get.setText(f"Get {name} Code to use this")
            self.small.setText(f"{name} gets pictures, part names and sizes of your robot, through your own {name} account.")

    # ---- starting and stopping
    def begin(self, request="", folder=None):
        w = self.w
        if w.job or not w.robot or not self.agent.program(): return
        self.run = Run(self.agent, w.robot, request); self.answer = None
        w.job = job = AiJob(self.run, folder or w.new_folder, w)
        job.told.connect(self.told); job.done.connect(self.done); job.failed.connect(self.failed)
        w.step = "ai"; w.screen(f"{self.agent.name} is setting up your robot", "Sit back. This takes about a minute."); w.back.hide(); w.busy.show()
        self.clean_view(); self.clear_feed(); self.head.setText("Watch it work"); self.text.setText(""); self.text.hide(); self.refresh()
        self.start_camera(); job.start()

    def stop(self):
        if self.run: self.run.stop()
        self.clock.stop(); self.stop_button.setEnabled(False)

    def again(self):
        """Another go, with what the owner says is wrong."""
        said = self.wrong.text().strip()
        if not said: self.wrong.setFocus(); return
        before, out = json.dumps(self.run.said), self.w.out; self.wrong.clear()
        self.begin(f"You set this robot up before, and the model already has your repairs in it. Your last answer was:\n{before}\n\n"
                   f"The owner looked at it and says: {said}\nChange what they ask for and keep the rest.", lambda name: out)

    def finish(self):
        self.w.finish(); self.stop_button.setEnabled(True); self.text.show()

    def failed(self, message, details):
        self.finish(); self.w.show_model(self.w.robot.model); self.w.show_step(self.w.steps()[0])
        if message: self.w.complain(message, details)

    def done(self, result):
        w = self.w; robot, a, w.problems, w.out = result; self.finish()
        does = a.mechanisms; w.robot = robot; w.layout_, w.up, w.front = a.layout, a.up, a.front; w.fix_wheels = w.ask_up = False
        w.picks_up, w.shoots, w.turret = bool(does.pickup), bool(does.shoot), does.shoot == TURRET
        w.pickup, w.distance = does.pickup or "front", does.distance; w.shoot = does.shoot if does.shoot not in (None, TURRET) else "front"
        w.name.setText(a.name); w.step = "ai done"
        button = lambda kind, text, do: self._button(kind, text, do)
        w.screen("Your robot is ready!" if not w.problems else "Your robot is made, but check it",
                 " ".join(w.problems) or f"In the game, click Import and drop in the folder “{w.out.name}”. It's in {w.out.parent}.", None,
                 [button("main", "Show me the folder", w.show_folder), button("", "Do another robot", lambda: w.show_step("start"))],
                 [button("link", "Answer the questions myself", lambda: (self.clean_view(), w.show_step(w.steps()[0])))])
        w.back.hide(); self.clear_feed(); self.head.setText(a.name)
        self.text.setText(f"{escape(a.summary)}<br><br>{'<br>'.join(w.keys())}"); self.refresh(); self.show_answer(a)

    # ---- what the AI is doing
    def told(self, kind, what):
        if self.run and self.run.stopped: return
        if kind == "say":
            if not (self.answer and re.fullmatch(r"\W*done\W*", what, re.I)): self.say(what)
        elif kind == "look": self.look(what)
        elif kind == "model": self.w.show_model(what); self.model = what; self.answer = None; self.fit()
        elif kind == "answer": self.answer = what; self.show_answer(what)

    def say(self, text):
        l = self._label("said", " ".join(re.sub(r"[*_`#]", "", text).split())[:160]); fade = QGraphicsOpacityEffect(l); l.setGraphicsEffect(fade)
        self.feed.addWidget(l)
        while self.feed.count() > SHOWN: self._drop()
        for i in range(self.feed.count() - 1): self.feed.itemAt(i).widget().graphicsEffect().setOpacity(0.45)
        l.anim = QPropertyAnimation(fade, b"opacity", l); l.anim.setDuration(450); l.anim.setStartValue(0.0); l.anim.setEndValue(1.0)
        l.anim.finished.connect(lambda: None if self.feed.itemAt(self.feed.count() - 1) is None or self.feed.itemAt(self.feed.count() - 1).widget() is l else fade.setOpacity(0.45))
        l.anim.start()

    def _drop(self): x = self.feed.takeAt(0).widget(); x.hide(); x.deleteLater()

    def clear_feed(self):
        while self.feed.count(): self._drop()

    def look(self, a):
        """Show the owner what the AI is looking at: the same parts, from the same side."""
        ids = [i for k in ("highlight", "zoom_to", "only") for i in (a.get(k) or [])]
        try:
            ids = [m for i in part_ids(self.model, ids, "look") for m in self.model.meshes(i)]
            if a.get("from"): d = direction(a["from"]); self.aim(d, camera(d, a.get("up") or self.up_name))
        except (AnswerError, KeyError): return
        if a.get("up") in AXES: self.up_name = a["up"]
        color = np.full((len(self.model.tris), 3), GREY, np.uint8); color[np.isin(self.model.part, ids)] = ORANGE
        self.w.mesh.cell_data["color"] = color

    def clean_view(self):
        for n in ("arrow", "label", "zone", "path", "bin", *(f"{k} {i}" for k in ("wheel", "shot") for i in range(8))): self.w.view.remove_actor(n, render=False)

    def show_answer(self, a):
        """The finished robot: wheels on, an arrow for the front, where it picks up and where it shoots."""
        w = self.w; self.clean_view(); w.layout_, w.up, w.front = a.layout, a.up, a.front
        if w.step == "ai done": w.draw()
        up, ways = AXES[a.up], w.directions(); show = dict(reset_camera=False, pickable=False)
        old = [p for x in a.layout.wheels for p in x.parts]; part = self.model.part
        color = np.full((len(part), 3), GREY, np.uint8); color[np.isin(part, old)] = ORANGE; w.mesh.cell_data["color"] = color
        shapes = [wheel_shape(x, ways["left"]) for x in a.layout.wheels]
        for i, (x, s) in enumerate(zip(a.layout.wheels, shapes)):
            if not x.parts: w.view.add_mesh(s, name=f"wheel {i}", color=ORANGE, **show)
        P = np.vstack([w.mesh.points, *(np.array(s.points) for s in shapes)]); lo, hi = P.min(0), P.max(0); floor = (P @ up).min()
        if a.mechanisms.pickup:
            w.view.add_mesh(pickup_box(lo, hi, ways[a.mechanisms.pickup], up, floor), name="zone", color="#1a9850", opacity=0.3, **show)
        if a.mechanisms.shoot:
            for i, q in enumerate(shot_paths((lo + hi) / 2, (P @ up).max(), ways, a.mechanisms.shoot)):
                w.view.add_lines(q, connected=True, color="#1f6feb", width=7, name=f"shot {i}")
        self.up_name = a.up; self.fit(0.8); d = ways["front"] + 0.8 * ways["left"] + 0.7 * up; self.aim(d / np.linalg.norm(d), up)

    # ---- the camera: glides to where the AI looks, and circles slowly while it thinks
    def start_camera(self):
        w = self.w; self.model = w.robot.model; c = w.view.camera; d = np.array(c.position) - np.array(c.focal_point)
        self.dir, self.up = d / np.linalg.norm(d), np.array(c.up); self.up /= np.linalg.norm(self.up)
        self.up_name = w.up or "+Z"; self.goal = None; self.middle = np.array(c.focal_point); self.away = np.linalg.norm(d); self.fit(); self.clock.start()

    def fit(self, zoom=1.0):
        P = self.w.mesh.points; lo, hi = P.min(0), P.max(0); wide, high = self.w.view.render_window.GetSize()
        half = np.arctan(np.tan(np.radians(self.w.view.camera.view_angle / 2)) * min(1, wide / max(high, 1)))  # fit the narrower way
        self.to_middle = (lo + hi) / 2; self.to_away = np.linalg.norm(hi - lo) / 2 / np.sin(half) / zoom

    def aim(self, d, up): self.goal = (np.array(d, float), np.array(up, float))

    def move_camera(self):
        if self.goal:
            d, u = self.goal; step = 0.12
            if self.dir @ d < -0.95: self.dir = self.dir + 0.2 * np.cross(self.up, self.dir)  # straight through the middle isn't a way round
            self.dir = self.dir + (d - self.dir) * step; self.up = self.up + (u - self.up) * step + (0.02 * np.cross(d, u) if self.up @ u < -0.95 else 0)
            if np.linalg.norm(self.dir / np.linalg.norm(self.dir) - d) < 0.01 and self.up @ u > 0.99: self.goal = None
        else:
            k = AXES[self.up_name]; a = 0.006; self.up = self.up + (k - self.up) * 0.03
            self.dir = self.dir * np.cos(a) + np.cross(k, self.dir) * np.sin(a) + k * (k @ self.dir) * (1 - np.cos(a))
            high = self.dir @ k  # drift to a view from a bit above
            if abs(high) < 0.97: self.dir = self.dir + k * (0.45 - high) * 0.02
            else: self.dir = self.dir + 0.02 * camera(AXES[self.up_name], "+X" if self.up_name[1] != "X" else "+Y")
        self.dir /= np.linalg.norm(self.dir)
        self.middle = self.middle + (self.to_middle - self.middle) * 0.12; self.away += (self.to_away - self.away) * 0.12
        v = self.w.view; v.camera_position = [tuple(self.middle + self.dir * self.away), tuple(self.middle), tuple(self.up)]
        v.renderer.ResetCameraClippingRange(); v.render()

    def eventFilter(self, obj, e):
        if e.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.Wheel) and self.w.step == "ai done": self.clock.stop()  # the owner takes over
        return super().eventFilter(obj, e)
