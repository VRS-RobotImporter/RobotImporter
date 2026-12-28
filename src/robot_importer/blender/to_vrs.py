"""Convert a pivoted robot (.blend from pivots.py) into a VRS / Virtual FTC importer folder:
robotfile.urdf + one binary STL per moving body (unitycomp_N.stl), with drive motors and mechanism
motors/servos, ready for the VRS robot importer (e.g. BioBuzz).

  python to_vrs.py -- <robot pivoted.blend> <out folder> [options]

Options
  --name "Robot name"        robot name in the URDF (default: file name)
  --exclude "obj1;obj2"      objects to leave out (separate with ;) (game pieces, display stands, loose sub-assemblies);
                             a pivot name such as "PIVOT arm base" drops that whole branch
  --chassis-tris 60000       triangle budget for the chassis STL (other bodies: --part-tris 8000)
  --mass 12                  total robot mass in kg (default 12)
  --body-share 0.93          how much of that is the chassis (the rest is wheels and other moving parts)
  --wheel-type 2:0           the game's wheels: 2:0 mecanum, 0:0 plain
  --last file.json           {"bar": [objects], "blocker": [...], "turret": [...], "skip": [...]}: parts whose triangles go at the end
                             of the chassis STL, in that order, so the game can move them. moving.json gets how many of each.

VRS format (see the robotimporter URDF parser): STL vertices in mm, joint origins in cm, Y up,
right-handed, front = -Z, left = -X (the game turns the file half way round). Joint origins are in the robot frame, not relative to the parent.
The robot is centred on its drive wheels (x and z): the game picks left- or right-hand mecanum rollers from
the sign of each wheel's x and z, so off-centre robots get the same rollers on several wheels and can't strafe.
Drive wheels become wheel joints with no STL (the importer spawns its own wheel); their axis points
inward. Free-spinning joints get a motor, limited revolute joints get a servo, prismatic joints a motor.
Parts smaller than 10 mm (screws, pins, bearing balls) are dropped. UCX_ colliders are ignored.
"""
import bpy, bmesh, sys, os, struct, math, json
from xml.sax.saxutils import escape
import numpy as np

a = sys.argv[sys.argv.index("--") + 1:]
SRC, OUT = os.path.abspath(a[0]), os.path.abspath(a[1])
opt = lambda k, d: a[a.index(k) + 1] if k in a else d
NAME = opt("--name", os.path.splitext(os.path.basename(SRC))[0].replace(" pivoted", ""))
EXCLUDE = [s.strip() for s in opt("--exclude", "").split(";") if s.strip()]
CH_TRIS, PART_TRIS = int(opt("--chassis-tris", 60000)), int(opt("--part-tris", 8000))
MASS, BODY_SHARE, WHEEL_TYPE = float(opt("--mass", 12)), float(opt("--body-share", 0.93)), opt("--wheel-type", "2:0")
LAST = json.load(open(opt("--last", None), encoding="utf-8")) if "--last" in a else {}
MOVING = ("bar", "blocker", "turret")
MIN_DIAG = 0.010

bpy.ops.wm.open_mainfile(filepath=SRC)
O = bpy.data.objects
os.makedirs(OUT, exist_ok=True)


def b2v(p):  # Blender (Z up, front -Y, left +X) -> VRS (Y up, front -Z, left -X)
    p = np.asarray(p, float); return np.stack([-p[..., 0], p[..., 2], p[..., 1]], -1)


SKIP = set(LAST.get("skip", ()))


def excluded(o):
    while o is not None:
        if o.name in EXCLUDE or o.name in SKIP: return True
        o = o.parent
    return False


is_pivot = lambda o: "joint_type" in o and o["joint_type"] in ("revolute", "wheel", "prismatic", "continuous")
roots = [o for o in O if o.parent is None and o.get("joint_type") == "root"]
if not roots:  # pivots.py urdf-mode output: the parentless link mesh is the chassis
    roots = [o for o in O if o.parent is None and o.type in ('MESH', 'EMPTY') and any(is_pivot(c) for c in o.children_recursive)]
ROOT = roots[0]


def body_of(o):
    while o is not None and not (o is ROOT or is_pivot(o)): o = o.parent
    return o


bodies = [ROOT] + [o for o in ROOT.children_recursive if is_pivot(o) and not excluded(o)]
parts = {b.name: [] for b in bodies}

# Centre of the drive wheels on the ground plane (VRS frame, metres). It becomes the robot's origin, so the
# wheels sit in four different quadrants and the importer gives them mecanum rollers in an X.
_w = [b2v(np.array(b.matrix_world.translation)) for b in bodies[1:] if b["joint_type"] == "wheel"]
CENTER = np.mean(_w, axis=0) * [1, 0, 1] if _w else np.zeros(3)
# The game's wheels are rigid, so a wheel only a few mm higher than the others never touches the floor: the robot
# rocks on three wheels, spins when it strafes and keeps sliding after you let go. All drive wheels go to the height
# of the lowest one.
WHEEL_Y = min(w[1] for w in _w) if _w else 0.0
for m in O:
    if m.type != 'MESH' or m.name.startswith("UCX_") or m.hide_render or excluded(m) or len(m.data.vertices) == 0: continue
    b = body_of(m)
    if b is not None and b.name in parts: parts[b.name].append(m)


def tris(m):
    me = m.data; me.calc_loop_triangles()
    v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3)
    v = v @ np.array(m.matrix_world.to_3x3()).T + np.array(m.matrix_world.translation)
    t = np.empty(len(me.loop_triangles) * 3, dtype=np.int64); me.loop_triangles.foreach_get('vertices', t)
    return v, t.reshape(-1, 3)


def shares(counts, sizes, target):
    """How many triangles each part may keep: a few for every screw, the rest in step with how much of the robot you see
    of the part. What plain parts don't need goes to the others."""
    few = 20; counts = np.maximum(np.array(counts, float) - few, 0); sizes = np.array(sizes, float) ** 2
    keep = np.zeros(len(counts)); open_ = np.ones(len(counts), bool); left = max(float(target) - few * len(counts), few * len(counts))
    while open_.any():
        fair = left * sizes / sizes[open_].sum(); fits = open_ & (counts <= fair)
        if not fits.any(): keep[open_] = fair[open_]; break
        keep[fits] = counts[fits]; left -= counts[fits].sum(); open_ &= ~fits
    return (keep + few).astype(int)


def simplify(v, t, keep):
    """The part with about `keep` triangles and still the same size. Small or stubborn parts become their convex hull."""
    size = np.ptp(v, axis=0); diag = np.linalg.norm(size)
    me = bpy.data.meshes.new("part"); me.from_pydata(v.tolist(), [], t.tolist()); ob = bpy.data.objects.new("part", me); bpy.context.scene.collection.objects.link(ob)

    def apply(kind, **settings):
        mod = ob.modifiers.new("dec", 'DECIMATE'); mod.decimate_type = kind
        for k, x in settings.items(): setattr(mod, k, x)
        nm = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get())); ob.modifiers.clear(); old = ob.data; ob.data = nm; bpy.data.meshes.remove(old)

    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.00005); bm.to_mesh(me); bm.free()
    best = None
    if diag > 0.03 or keep > 200:
        apply('DISSOLVE', angle_limit=math.radians(4))  # flat faces cost nothing after this
        for _ in range(3):
            n = sum(len(p.vertices) - 2 for p in ob.data.polygons)
            if n <= keep * 1.1: break
            apply('COLLAPSE', ratio=keep / n, use_collapse_triangulate=True)
        best = tris(ob)
        if len(best[1]) > keep * 1.5 or len(best[0]) == 0 or np.abs(np.ptp(best[0], axis=0) - size).max() > 0.03 * diag + 0.001: best = None
    if best is None:
        bm = bmesh.new()
        step = max(1, len(v) // 4000)
        for p in np.vstack([v[::step], v[v.argmin(0)], v[v.argmax(0)]]): bm.verts.new(p)
        hull = bmesh.ops.convex_hull(bm, input=bm.verts)["geom"]; faces = {g for g in hull if isinstance(g, bmesh.types.BMFace)}
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f not in faces], context='FACES'); bmesh.ops.delete(bm, geom=[x for x in bm.verts if not x.link_faces], context='VERTS')
        old = ob.data; ob.data = bpy.data.meshes.new("hull"); bm.to_mesh(ob.data); bm.free(); bpy.data.meshes.remove(old)
        n = len(ob.data.polygons)
        if n > keep * 1.2: apply('COLLAPSE', ratio=keep / n, use_collapse_triangulate=True)
        best = tris(ob)
    me = ob.data; bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
    return best


MOVED = dict.fromkeys(MOVING, 0)


def body_mesh(name, objs, target):
    """One mesh for the body. Every part is simplified by itself: done all at once, detailed screws
    use up the triangles and big plain beams fold up into splinters."""
    group = {o: i for i, k in enumerate(MOVING) for o in LAST.get(k, ())}
    objs = sorted(objs, key=lambda m: group.get(m.name, -1))  # what moves goes last
    got = [(*tris(m), group.get(m.name, -1)) for m in objs]; n = len(got)
    got = [g for g in got if len(g[1]) and np.linalg.norm(np.ptp(g[0], axis=0)) >= MIN_DIAG]; dropped = n - len(got)
    if not got: return None, dropped
    groups = [g for _, _, g in got]; got = [(v, t) for v, t, _ in got]
    if sum(len(t) for _, t in got) > target:
        keep = shares([len(t) for _, t in got], [np.linalg.norm(np.ptp(v, axis=0)) for v, _ in got], target)
        got = [(v, t) if len(t) <= k else simplify(v, t, int(k)) for (v, t), k in zip(got, keep)]
    for g, (_, t) in zip(groups, got):
        if g >= 0: MOVED[MOVING[g]] += len(t)
    off = np.cumsum([0] + [len(v) for v, _ in got[:-1]])
    return (np.vstack([v for v, _ in got]), np.vstack([t + o for (_, t), o in zip(got, off)])), dropped


def write_stl(path, v, t):
    P = (b2v(v) - CENTER) * 1000.0; tri = P[t]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True); ln[ln == 0] = 1
    rec = np.zeros(len(t), dtype=[('n', '<f4', 3), ('v', '<f4', 9), ('a', '<u2')])
    rec['n'] = n / ln; rec['v'] = tri.reshape(-1, 9)
    with open(path, 'wb') as f:
        f.write(b"STLB VRS export (robot-pivots)".ljust(80, b' ')); f.write(struct.pack('<I', len(t))); f.write(rec.tobytes())


fmt = lambda p: "%.4f %.4f %.4f" % tuple(p)
links, joints, motors, servos, log = [], [], [], [], []
link_of, vols = {}, {}
n = 0
for b in bodies:
    lname = "unitycomp_%d" % n; n += 1; link_of[b.name] = lname
    jt = b.get("joint_type", "root")
    if jt == "wheel":
        vols[lname] = None; continue  # VRS spawns its own wheel
    mesh, dropped = body_mesh(lname, parts[b.name], CH_TRIS if b is ROOT else PART_TRIS)
    if mesh is None:
        vols[lname] = 0.0; log.append("%s (%s): no mesh" % (lname, b.name)); continue
    v, t = mesh
    write_stl(os.path.join(OUT, lname + ".stl"), v, t)
    ext = v.max(0) - v.min(0); vols[lname] = float(np.prod(np.maximum(ext, 0.005)))
    log.append("%s %-34s %6d tris, %d tiny parts dropped" % (lname, b.name, len(t), dropped))

total = sum(x for x in vols.values() if x) or 1.0
for l, vol in vols.items():
    if vol is None: continue
    m = MASS * BODY_SHARE if l == "unitycomp_0" else max(0.05, min(2.0, MASS * 0.3 * vol / max(total - vols["unitycomp_0"], 1e-9)))
    links.append('\t<link name="%s">\n\t\t<mass value="%.3f"/>\n\t</link>' % (l, m))

wheels = []
for j, b in enumerate(bodies[1:]):
    jt = b["joint_type"]; par = body_of(b.parent)
    origin = (b2v(np.array(b.matrix_world.translation)) - CENTER) * 100.0
    axis = b2v(np.array(b["axis"], float)); axis = axis / (np.linalg.norm(axis) or 1)
    lo, up = b.get("limit_lower", ""), b.get("limit_upper", "")
    jn = "unityjoint_%d" % j
    if jt == "wheel":
        axis = np.array([-1.0 if origin[0] > 0 else 1.0, 0, 0])  # inward
        if abs(origin[1] - WHEEL_Y * 100.0) > 0.05: log.append("levelled %s: lowered %.1f mm" % (b.name, (origin[1] - WHEEL_Y * 100.0) * 10))
        origin[1] = WHEEL_Y * 100.0
        wheels.append((jn, origin))
        extra = '\t\t<limit lower="" upper=""/>\n\t\t<wheel type="%s" offset="+/0" color="#5A88FF/#231F20"/>' % WHEEL_TYPE
        jtype = "revolute"
    else:
        jtype = "prismatic" if jt == "prismatic" else "revolute"
        extra = '\t\t<limit lower="%s" upper="%s"/>' % (lo, up)
        label = escape(b.name.replace("PIVOT ", "").split(" (")[0], {'"': "&quot;"})
        if jt != "prismatic" and lo not in ("", None) and up not in ("", None):
            servos.append((label, jn))
        else:
            motors.append((label, jn))
    joints.append('\t<joint name="%s" type="%s">\n\t\t<parent link="%s"/>\n\t\t<child link="%s"/>\n\t\t<axis xyz="%s"/>\n\t\t<origin xyz="%s"/>\n%s\n\t</joint>'
                  % (jn, jtype, link_of[par.name], link_of[b.name], fmt(axis), fmt(origin), extra))

# Drive motors, placed by wheel position. The game's names are for a robot facing +Z, so its "frontLeft" is really the
# back right wheel. Tested in BioBuzz: with the true names, Q and E turn the wrong way.
# The game drives motor index 0 = front-left, 1 = back-left, 2 = front-right, 3 = back-right,
# and right-side wheels must be powered "- 1" or the two sides fight. Ratio must be a plain
# integer: the importer reads it with int.TryParse ("20:1" fails).
MOTOR = '\t<motor name="%s" index="%d" brand="3" ratio="20"><override rpm="312" torque="297.4" encoder="537.7"/><powered joints="%s"/></motor>'
DRIVE_SLOT = {"frontLeft": 0, "backLeft": 1, "frontRight": 2, "backRight": 3}
MAX_MOTORS = 7  # BioBuzz has drive slots for motor index 0..6
M, used = [], set()
for jn, o in wheels:
    nm = ("front" if o[2] > 0 else "back") + ("Left" if o[0] > 0 else "Right")
    if nm in used: log.append("WARNING: two wheels at %s; %s gets no motor" % (nm, jn)); continue
    used.add(nm)
    M.append((DRIVE_SLOT[nm], MOTOR % (nm, DRIVE_SLOT[nm], "%s %s 1" % (jn, "-" if nm.endswith("Right") else "+"))))
M = [m for _, m in sorted(M)]
k = 4
for label, jn in motors:
    if k >= MAX_MOTORS: log.append("WARNING: no motor slot left for %s (%s); max %d motors" % (label, jn, MAX_MOTORS)); continue
    M.append(MOTOR % (label, k, "%s + 1" % jn)); k += 1
for i, (label, jn) in enumerate(servos):
    M.append('\t<servo name="%s" index="%d" brand="0" ratio="0" continuous="false"><override rpm="0.5" torque="13.5"/><powered joints="%s + 1"/></servo>' % (label, i, jn))

xml = '<?xml version="1.0" ?>\n<robot name="%s">\n%s\n%s\n%s\n</robot>\n' % (escape(NAME, {'"': "&quot;"}), "\n".join(links), "\n".join(joints), "\n".join(M))
open(os.path.join(OUT, "robotfile.urdf"), "w", newline="\n", encoding="utf-8").write(xml)
if _w: log.append("centred on the drive wheels: moved x %+.1f cm, z %+.1f cm" % tuple(-CENTER[[0, 2]] * 100))
log.append("motors: " + ", ".join(m.split('name="')[1].split('"')[0] for m in M))
json.dump(MOVED, open(os.path.join(OUT, "moving.json"), "w"))
open(os.path.join(OUT, "_vrs_export.txt"), "w").write("\n".join(log))
print("\n".join("VRS " + s for s in log)); print("DONE", OUT)
