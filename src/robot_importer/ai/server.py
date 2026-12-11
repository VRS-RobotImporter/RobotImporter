"""The tools an AI gets: look at the robot, read about its parts, repair the model, and give the answer. Nothing else.

It is an MCP server on standard input and output, started by the AI's command line program:

  python -m robot_importer.ai.server <model.npz> <file name>
"""
from __future__ import annotations

import base64
import json
import re
import sys
import traceback
from pathlib import Path

import numpy as np

from ..detect import AXES, LayoutError, Model, find_candidates, find_drive_wheels, make_layout
from ..pipeline import load_model, save_model
from . import answer, repair
from .answer import AnswerError, part_ids

ROWS = 160
_ids = {"type": "array", "items": {"type": "integer"}}
TOOLS = [
    {"name": "look", "description": "See the robot. With no arguments you get six views plus a list of its parts and what a shape check found; start with that. "
     "With `from` you get one large picture. Parts have different colours only to tell them apart.", "inputSchema": {"type": "object", "properties": {
        "from": {"type": "string", "description": "where you look from: one to three model axes with signs, e.g. -Y, +Z, +X-Y+Z"},
        "up": {"type": "string", "enum": list(AXES), "description": "the axis that is up in the picture; +Z if left out"},
        "highlight": {**_ids, "description": "show these parts in orange and the rest in grey"},
        "zoom_to": {**_ids, "description": "fill the picture with these parts"},
        "hide": {**_ids, "description": "take these parts away to see behind them"},
        "only": {**_ids, "description": "show nothing but these parts"},
        "numbers": {"type": "boolean", "description": "write each part's id on it"}}}},
    {"name": "parts", "description": "List parts: id, name, parent, size and centre in mm.", "inputSchema": {"type": "object", "properties": {
        "name": {"type": "string", "description": "only parts whose name contains this"},
        "inside": {"type": "integer", "description": "only parts below this id"}}}},
    {"name": "repair", "description": "Fix a broken model. The repairs run in order, change the model for good, and you see the result.", "inputSchema": repair.SCHEMA},
    {"name": "submit", "description": "Give your answer. It is checked and you see the finished robot. Submit again to change it; the last accepted one counts.",
     "inputSchema": answer.SCHEMA}]


class Tools:
    def __init__(self, npz, name):
        self.npz, self.name, self._model, self._eye, self.repairs = Path(npz), name, None, None, 0

    @property
    def model(self) -> Model:
        if self._model is None: self._model = load_model(self.npz)
        return self._model

    @property
    def eye(self):
        if self._eye is None:
            from .look import Eye  # slow to load, and not needed until the first picture
            self._eye = Eye(self.model)
        return self._eye

    def call(self, name, a) -> list:
        return {"look": self.look, "parts": self.parts, "repair": self.repair, "submit": self.submit}[name](a)

    def look(self, a):
        up = a.get("up") or "+Z"
        if up not in AXES: raise AnswerError(f"up must be one of {', '.join(AXES)}.")
        ids = {k: [m for i in part_ids(self.model, a.get(k), k) for m in self.model.meshes(i)] for k in ("highlight", "zoom_to", "hide", "only")}
        if a.get("from"): return [image(self.eye.picture([a["from"]], up, numbers=bool(a.get("numbers")), **ids))]
        views = ["+X-Y+Z", "-X+Y-Z", "-Y", "+X", "+Z", "-Z"]
        return [image(self.eye.picture(views, up, numbers=bool(a.get("numbers")), size=520, **ids)), text(self.facts() + "\n\n" + self.table(range(len(self.model.names))))]

    def facts(self) -> str:
        m = self.model; used = m.verts[np.unique(m.tris)]; lo, hi = used.min(0) * 1000, used.max(0) * 1000; off = repair.tilt(m)[0]
        out = [f"File name: {self.name}", f"Size: {' x '.join(f'{v:.0f}' for v in hi - lo)} mm (X x Y x Z), from {mm(lo / 1000)} to {mm(hi / 1000)}. {len(m._points)} parts with a shape."]
        if off > 0.5: out.append(f"Its flat faces are {off:.1f} degrees off the axes: it needs straighten before anything else.")
        box = {i: (p.min(0), p.max(0)) for i, p in m._points.items()}; mid = np.median([(a + b) / 2 for a, b in box.values()], axis=0)
        far = [i for i, (a, b) in box.items() if np.linalg.norm((a + b) / 2 - mid) > 0.6]
        if far: out.append(f"Parts more than 600 mm from the middle: {', '.join(map(str, far[:20]))}" + (" and more" if len(far) > 20 else ""))
        cands = find_candidates(m)
        if cands: out.append("Round, wheel-like things (they could also be rollers, flywheels or gears): " + "; ".join(
            f"parts {list(w.objects)[:30]} {w.diameter * 1000:.0f} mm across, {w.width * 1000:.0f} wide, axle {'XYZ'[w.axle]}, centre {mm(w.center)}"
            + (", mecanum rollers" if w.hand else "") for w in cands[:24]))
        else: out.append("The shape check found nothing that looks like a wheel.")
        flat = turntables(m)
        if flat: out.append("Big, flat, round parts (one under a launcher, with an upright axle, could be what a turret turns on): " + "; ".join(
            f"part {i}{' (a ring)' if ring else ''} {d * 1000:.0f} mm across, {t * 1000:.0f} thick, axle {'XYZ'[k]}, centre {mm(c)}" for i, ring, d, t, k, c in flat[:16]))
        four = find_drive_wheels(cands)
        if four:
            try:
                lay = make_layout(m, four); out.append(f"Best guess for the four drive wheels: {[list(w.objects) for w in four]}. "
                                                       + (f"Up is probably {lay.up} ({lay.why})." if lay.up else f"Up is {' or '.join(lay.ups())}."))
            except LayoutError: pass
        else: out.append("It found no four matching wheels on a rectangle.")
        return "\n".join(out)

    def table(self, ids) -> str:
        m = self.model; rows = []
        for i in ids:
            ms = m.meshes(i)
            if not ms: continue
            P = np.array([f(m.points(x), axis=0) for x in ms for f in (np.min, np.max)]); lo, hi = P.min(0), P.max(0)
            rows.append((float((hi - lo).max()), i, f"{i} | {m.names[i][:60]} | {m.parents[i]} | {' x '.join(f'{v * 1000:.0f}' for v in hi - lo)} | {mm((lo + hi) / 2)}"))
        if not rows: return "No parts."
        left = len(rows) - ROWS; rows = sorted(sorted(rows, key=lambda r: -r[0])[:ROWS], key=lambda r: r[1])
        return ("id | name | parent | size X x Y x Z mm | centre mm\n" + "\n".join(r[2] for r in rows)
                + (f"\n({left} smaller parts aren't listed; use the parts tool to find them.)" if left > 0 else ""))

    def parts(self, a):
        m = self.model; ids = range(len(m.names))
        if a.get("inside") is not None:
            part_ids(m, [a["inside"]], "inside"); todo, ids = list(m.children[a["inside"]]), []
            while todo: i = todo.pop(); ids.append(i); todo += m.children[i]
        if a.get("name"): ids = [i for i in ids if re.search(re.escape(str(a["name"])), m.names[i], re.I)]
        return [text(self.table(ids))]

    def repair(self, a):
        new = repair.repair(self.model, a.get("repairs")); added = range(len(self.model.names), len(new.names))
        # The app reads the same file, so it has exactly the model the AI sees.
        file = repaired(self.npz, self.repairs + 1); save_model(new, file); self.repairs += 1
        self._model, self._eye = load_model(file), None
        more = f"\nNew parts: {', '.join(map(str, added))}." if len(added) else ""
        return [image(self.eye.picture(["+X-Y+Z", "-X+Y+Z", "-Y", "+X"], size=520)), text("Done. This is the model now." + more + "\n" + self.facts())]

    def submit(self, a):
        r = answer.resolve(self.model, a, self.name)
        return [image(self.eye.result(r)), text("Accepted. Black: the game's wheels. Green box: where it picks up. Blue: where it shoots. "
                                                "If anything looks wrong, submit again. If it looks right, you're finished: reply with just the word Done.")]


def turntables(m: Model) -> list[tuple]:
    """(part, is it a ring, diameter, thickness, axle, centre) of flat round parts big enough to carry a launcher, biggest first."""
    found = []
    for i, P in m._points.items():
        lo, hi = P.min(0), P.max(0); s = hi - lo; k = int(s.argmin()); a, b = (j for j in range(3) if j != k); d = (s[a] + s[b]) / 2
        if not 0.07 < d < 0.4 or abs(s[a] - s[b]) > 0.04 * d or s[k] > 0.4 * d: continue
        c = (lo + hi) / 2; x, y = P[:, a] - c[a], P[:, b] - c[b]; r = np.hypot(x, y); rim = r > 0.95 * d / 2
        if r.max() > 0.53 * d or len(np.unique((np.arctan2(y, x)[rim] * 12 / np.pi).astype(int))) < 20: continue  # not round all the way
        found.append((i, bool(r.min() > 0.25 * d), d, s[k], k, c))
    return sorted(found, key=lambda f: -f[2])


def repaired(npz: Path, n: int) -> Path:
    """The file with the model after its n-th successful repair."""
    return npz.with_name(f"repair-{n}.npz")


def mm(v) -> str: return "[" + ", ".join(f"{x * 1000:.0f}" for x in v) + "]"
def text(t) -> dict: return {"type": "text", "text": t}
def image(png) -> dict: return {"type": "image", "data": base64.b64encode(png).decode(), "mimeType": "image/png"}


def serve(tools: Tools, lines, send) -> None:
    for line in lines:
        try: q = json.loads(line)
        except ValueError: continue
        if not isinstance(q, dict) or "id" not in q or "method" not in q: continue  # a notification
        method, p = q["method"], q.get("params") or {}; reply = {"jsonrpc": "2.0", "id": q["id"]}
        if method == "initialize":
            reply["result"] = {"protocolVersion": p.get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}}, "serverInfo": {"name": "robot", "version": "1"}}
        elif method == "tools/list": reply["result"] = {"tools": TOOLS}
        elif method == "ping": reply["result"] = {}
        elif method == "tools/call":
            try: reply["result"] = {"content": tools.call(p.get("name"), p.get("arguments") or {})}
            except AnswerError as e: reply["result"] = {"content": [text(str(e))], "isError": True}
            except Exception as e:
                traceback.print_exc(); reply["result"] = {"content": [text(f"That didn't work: {type(e).__name__}: {e}")], "isError": True}
        else: reply["error"] = {"code": -32601, "message": "Unknown method"}
        send(json.dumps(reply))


def main() -> None:
    out = sys.stdout; sys.stdout = sys.stderr  # nothing but replies may go to the AI's program
    sys.stdin.reconfigure(encoding="utf-8"); out.reconfigure(encoding="utf-8")
    serve(Tools(*sys.argv[1:3]), sys.stdin, lambda s: print(s, file=out, flush=True))


if __name__ == "__main__": main()
