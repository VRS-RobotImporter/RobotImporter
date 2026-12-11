"""Pictures of the robot for the AI, drawn without a window."""
from __future__ import annotations

import io

import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw

from ..detect import AXES, Model
from ..mechanisms import REACH_IN, REACH_OUT, TURRET
from .answer import GAME_WHEEL, WHEEL_WIDTH, Answer, AnswerError

ORANGE, DIM = (255, 140, 0), (205, 210, 216)
PALETTE = np.array([(114, 147, 203), (225, 151, 76), (132, 186, 91), (211, 94, 96), (144, 103, 167), (171, 104, 87), (204, 194, 16),
                    (86, 180, 180), (230, 140, 190), (128, 133, 133)], np.uint8)


def direction(text: str) -> np.ndarray:
    """'+X', '-Y+Z', '+X+Y+Z'... as a vector from the robot to the viewer."""
    t = str(text).upper().replace(" ", "").replace(",", ""); names = [t[i:i + 2] for i in range(0, len(t), 2)]
    v = sum((AXES[n] for n in names if n in AXES), np.zeros(3))
    if not names or len(names) > 3 or any(n not in AXES for n in names) or not v.any():
        raise AnswerError("from must be one to three axes with signs, for example -Y or +X-Y+Z.")
    return v / np.linalg.norm(v)


def camera(d: np.ndarray, up: str) -> np.ndarray:
    """The direction that is up in the picture."""
    u = AXES[up] - d * (AXES[up] @ d)
    if np.linalg.norm(u) < 0.2:
        other = AXES["+Y"] if abs(d[1]) < 0.9 else AXES["+Z"]
        u = other - d * (other @ d)
    return u / np.linalg.norm(u)


def axis_name(v) -> str:
    k = int(np.abs(v).argmax()); return ("+" if v[k] > 0 else "-") + "XYZ"[k]


def wheel_shape(w, axle) -> pv.PolyData:
    return pv.Cylinder(center=w.center, direction=axle, radius=GAME_WHEEL / 2, height=WHEEL_WIDTH, resolution=32)


def pickup_box(lo, hi, d, up, floor) -> pv.PolyData:
    """The area in front of one side that picks pieces up, the same as in the game."""
    a, b = np.array(lo, float), np.array(hi, float); k = int(np.abs(d).argmax()); edge = b[k] if d[k] > 0 else a[k]
    a[k], b[k] = sorted((edge + d[k] * REACH_OUT / 1000, edge - d[k] * REACH_IN / 1000))
    v = int(np.abs(up).argmax()); a[v], b[v] = sorted((floor * up[v], (floor + 0.2) * up[v]))
    return pv.Box(bounds=np.c_[a, b].ravel())


def shot_paths(center, top, ways, shoot) -> list[np.ndarray]:
    """Curves that show which way it shoots; a turret gets one in every direction."""
    t = np.linspace(0, 0.5, 30)[:, None]
    dirs = [ways[shoot]] if shoot != TURRET else [np.cos(a) * ways["front"] + np.sin(a) * ways["left"] for a in np.arange(8) * np.pi / 4]
    up = np.cross(ways["front"], ways["left"])
    start = center + up * (top - center @ up + 0.06)
    return [start + d * t * (1 if shoot != TURRET else 0.6) + up * (2 * t - 3 * t * t) for d in dirs]


class Eye:
    def __init__(self, model: Model):
        self.model = model
        self.color = PALETTE[model.part % len(PALETTE)]

    def _mesh(self, tris, colors):
        m = pv.PolyData.from_regular_faces(self.model.verts, self.model.tris[tris]); m.cell_data["c"] = colors[tris]; return m

    def _draw(self, shots, size, fill) -> bytes:
        """One picture per (direction, up, points to fit in, title), side by side. `fill` adds what there is to see."""
        p = pv.Plotter(off_screen=True, window_size=(size, size), lighting="none"); tiles = []
        try:
            p.set_background("white"); p.add_light(pv.Light(light_type="headlight", intensity=0.9)); fill(p)
            p.enable_parallel_projection(); p.enable_eye_dome_lighting()
            for d, up, focus, title in shots:
                u = camera(d, up); right = np.cross(u, d); wide, high = np.ptp(focus @ right), np.ptp(focus @ u)
                c = sum(v * ((focus @ v).min() + (focus @ v).max()) / 2 for v in (right, u, d))
                p.camera_position = [tuple(c + d * 5), tuple(c), tuple(u)]
                p.camera.parallel_scale = max(wide, high, 0.02) * 0.56; p.reset_camera_clipping_range(); p.render()
                tile = Image.fromarray(p.screenshot(return_img=True)); pen = ImageDraw.Draw(tile)
                pen.text((8, 6), f"{title}\nright = {axis_name(right)}, up = {axis_name(u)}, {wide * 1000:.0f} x {high * 1000:.0f} mm", fill="black", font_size=15)
                pen.rectangle((0, 0, size - 1, size - 1), outline="#999999"); tiles.append(tile)
        finally: p.close()
        cols = len(tiles) if len(tiles) < 3 else 2 if len(tiles) == 4 else 3
        sheet = Image.new("RGB", (cols * size, -(-len(tiles) // cols) * size), "white")
        for n, t in enumerate(tiles): sheet.paste(t, (n % cols * size, n // cols * size))
        out = io.BytesIO(); sheet.save(out, "PNG"); return out.getvalue()

    def picture(self, views, up="+Z", highlight=(), zoom_to=(), hide=(), only=(), numbers=False, size=820) -> bytes:
        m = self.model; show = np.ones(len(m.tris), bool)
        if only: show &= np.isin(m.part, list(only))
        if hide: show &= ~np.isin(m.part, list(hide))
        if not show.any(): raise AnswerError("Nothing is left to see.")
        color = self.color.copy()
        if highlight: hit = np.isin(m.part, list(highlight)); color[:] = DIM; color[hit] = ORANGE
        focus = np.vstack([m.points(i) for i in zoom_to]) if zoom_to else m.verts[np.unique(m.tris[show])]

        def fill(p):
            p.add_mesh(self._mesh(show, color), scalars="c", rgb=True, ambient=0.25, diffuse=0.8, show_scalar_bar=False)
            if numbers:
                seen = sorted(np.unique(m.part[show]).tolist(), key=lambda i: -np.ptp(m.points(i), axis=0).max())[:40]
                p.add_point_labels(np.array([(m.points(i).min(0) + m.points(i).max(0)) / 2 for i in seen]), [str(i) for i in seen], font_size=13,
                                   show_points=False, always_visible=True, shape_color="white", shape_opacity=0.75, text_color="black")
        return self._draw([(direction(v), up, focus, f"seen from {v}") for v in views], size, fill)

    def result(self, r: Answer, size=820) -> bytes:
        """The finished robot, with everything the answer says drawn on it."""
        m = self.model; f, U = AXES[r.front], AXES[r.up]; left = np.cross(U, f); ways = {"front": f, "back": -f, "left": left, "right": -left}
        old = [i for w in r.layout.wheels for i in w.parts]; show = ~np.isin(m.part, old)
        wheels = [wheel_shape(w, left) for w in r.layout.wheels]
        P = np.vstack([m.verts[np.unique(m.tris[show])], *(np.array(w.points) for w in wheels)]); lo, hi = P.min(0), P.max(0)
        floor = min(w.center @ U for w in r.layout.wheels) - GAME_WHEEL / 2; mid = (lo + hi) / 2
        start = mid + f * (np.ptp(P @ f) / 2 + 0.16); start = start + U * (floor - start @ U + 0.01)

        def fill(p):
            p.add_mesh(self._mesh(show, self.color), scalars="c", rgb=True, ambient=0.25, diffuse=0.8, show_scalar_bar=False)
            for w in wheels: p.add_mesh(w, color="#222222")
            p.add_mesh(pv.Arrow(start=start, direction=f, scale=0.16), color="#1a9850")
            p.add_point_labels(np.array([start + f * 0.2]), ["FRONT"], font_size=18, show_points=False, always_visible=True, text_color="black", shape_color="white")
            if r.mechanisms.pickup: p.add_mesh(pickup_box(lo, hi, ways[r.mechanisms.pickup], U, floor), color="#1a9850", opacity=0.35)
            if r.mechanisms.shoot:
                for q in shot_paths(mid, (P @ U).max(), ways, r.mechanisms.shoot): p.add_mesh(pv.Spline(q, 40).tube(radius=0.006), color="#1f6feb")
        focus = np.vstack([P, start[None] + f * 0.25]); d = f + 0.8 * left + 0.9 * U
        return self._draw([(d / np.linalg.norm(d), r.up, focus, "your answer, from its front left"), (left, r.up, focus, "from its left side")], size, fill)
