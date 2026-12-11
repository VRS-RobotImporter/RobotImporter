"""Put pivot points (origins on hinge / slide axes) and a joint hierarchy on a robot model.

Run with Python and the bpy package, or with `blender --background --python` in place of `python`:

  python pivots.py -- urdf <robot folder> <out.blend>
      Folder holds robotfile.urdf + one STL per link (VRS / Fusion "Unity exporter" format:
      STL in mm, joint origins in cm, Y up, front -Z). Joints come straight from the URDF.

  python pivots.py -- spec <model .blend/.fbx/.glb/.obj> <spec.json> <out.blend>
      Any other model. spec.json says which objects move, where each hinge is and its axis
      (see docs/scripts.md and docs/examples/). Use inspect_model.py first to find object names and centres.

Every output is Z up, metres, front = -Y. Each moving part sits under a pivot whose origin is on
the joint axis, parented in joint order (chassis -> lift -> arm ...), so rotating or sliding that
object in Blender or Unity moves the part correctly. Pivots carry custom properties: joint,
joint_type, axis (Blender frame), limit_lower, limit_upper.

Also written next to <out.blend>:
  <out>.fbx           for Unity (Apply Transform, Y up, -Z forward, custom properties)
  <out>_rest.png      preview
  <out>_posed.png     every joint turned 35 deg / slid 5 cm, to check the pivots by eye
  <out>_pivots.txt    joint list and how far each part's centre moved when posed
                      (wheels, rollers and flywheels should read ~0 mm)
The source model is never modified.
"""
import bpy, bmesh, sys, os, math, struct, json, xml.etree.ElementTree as ET
import numpy as np
from mathutils import Matrix, Vector

args = sys.argv[sys.argv.index("--") + 1:]
MODE = args[0]
NO_FBX = "--no-fbx" in args
NO_RENDER = "--no-render" in args  # skip the preview images
args = [a for a in args if not a.startswith("--")]
REPORT = []


def log(*a):
    s = " ".join(str(x) for x in a); print("PIV", s); REPORT.append(s)


def set_parent_keep(ob, parent):
    mw = ob.matrix_world.copy()
    ob.parent = parent
    ob.matrix_parent_inverse = Matrix.Identity(4)
    ob.matrix_world = mw


def new_empty(name, loc, size=0.04, kind='ARROWS'):
    e = bpy.data.objects.new(name, None)
    e.empty_display_type = kind; e.empty_display_size = size
    bpy.context.scene.collection.objects.link(e)
    e.matrix_world = Matrix.Translation(loc)
    return e


def tag(ob, joint, jtype, axis, lo="", up=""):
    ob["joint"] = joint; ob["joint_type"] = jtype
    ob["axis"] = [round(float(x), 4) for x in axis]
    ob["limit_lower"] = str(lo); ob["limit_upper"] = str(up)


def meshes(o):
    r = [o] if o.type == 'MESH' else []
    for c in o.children: r += meshes(c)
    return r


def world_verts(objs):
    out = []
    for m in objs:
        if m.type != 'MESH' or len(m.data.vertices) == 0: continue
        a = np.empty(len(m.data.vertices) * 3); m.data.vertices.foreach_get('co', a); a = a.reshape(-1, 3)
        R = np.array(m.matrix_world.to_3x3()); t = np.array(m.matrix_world.translation)
        out.append(a @ R.T + t)
    return np.vstack(out) if out else np.zeros((0, 3))


def bbox(objs):
    v = world_verts(sum((meshes(o) for o in objs), []))
    return v.min(0), v.max(0)


# ---------------------------------------------------------------- URDF + STL robots
def read_stl(path):
    data = open(path, 'rb').read()
    n = struct.unpack('<I', data[80:84])[0]
    if 84 + n * 50 == len(data):
        rec = np.frombuffer(data[84:84 + n * 50], dtype=[('n', '<f4', 3), ('v', '<f4', 9), ('a', '<u2')])
        return rec['v'].reshape(-1, 3).astype(np.float64)
    pts = [list(map(float, l.split()[1:4])) for l in data.decode('ascii', 'ignore').splitlines() if l.strip().startswith('vertex')]
    return np.array(pts)


def u2b(p):  # URDF/VRS frame (Y up, front -Z, left -X) -> Blender (Z up, front -Y, left +X)
    p = np.asarray(p, dtype=float)
    return np.stack([-p[..., 0], p[..., 2], p[..., 1]], -1)


def add_mesh(name, P, piv):
    me = bpy.data.meshes.new(name)
    me.from_pydata((P - piv).tolist(), [], np.arange(len(P)).reshape(-1, 3).tolist())
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    o.location = Vector(piv)
    return o


def build_urdf(folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    root = ET.parse(os.path.join(folder, "robotfile.urdf")).getroot()
    links = [l.get("name") for l in root.findall("link")]
    joints = []
    for j in root.findall("joint"):
        lim = j.find("limit")
        joints.append(dict(name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"),
                           child=j.find("child").get("link"),
                           axis=[float(x) for x in j.find("axis").get("xyz").split()],
                           origin=[float(x) for x in j.find("origin").get("xyz").split()],
                           lo=lim.get("lower") if lim is not None else "", up=lim.get("upper") if lim is not None else "",
                           wheel=j.find("wheel") is not None))
    stls = {os.path.splitext(f)[0]: os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".stl")}
    names = set(links) | {j["parent"] for j in joints} | {j["child"] for j in joints}
    for s in stls: names.add(s.split("cm")[0] if "cm" in s else s)  # unitycomp_0cm1 = colour part of unitycomp_0

    # Tree: forward joints first; a link only reachable as a joint's parent hangs under its child (inverted).
    rootlink = links[0] if links else "unitycomp_0"
    tree = {rootlink: None}
    changed = True
    while changed:
        changed = False
        for j in joints:
            if j["parent"] in tree and j["child"] not in tree:
                tree[j["child"]] = (j, False); changed = True
        if not changed:
            for j in joints:
                if j["child"] in tree and j["parent"] not in tree:
                    tree[j["parent"]] = (j, True); changed = True; break
    extra = [j for j in joints if not any(v and v != "orphan" and v[0] is j for v in tree.values())]
    for n in sorted(names):
        if n not in tree: tree[n] = "orphan"

    order = [rootlink]
    while len(order) < len(tree):  # parents before children
        for n, v in tree.items():
            if n in order: continue
            if v in (None, "orphan"): order.append(n); continue
            j, inv = v
            if (j["child"] if inv else j["parent"]) in order: order.append(n)
    objs = {}
    for n in order:
        v = tree[n]
        piv = np.zeros(3) if v is None else (None if v == "orphan" else u2b(v[0]["origin"]) / 100.0)
        if n in stls:
            P = u2b(read_stl(stls[n])) / 1000.0
            if piv is None: piv = (P.min(0) + P.max(0)) / 2
            main = add_mesh(n, P, piv)
        else:
            if piv is None: piv = np.zeros(3)
            wheel = v not in (None, "orphan") and v[0]["wheel"]
            main = new_empty(n, Vector(piv), 0.05, 'CIRCLE' if wheel else 'ARROWS')
            if wheel:  # VRS spawns its own wheel; show a circle facing along the axle
                ax = Vector(u2b(v[0]["axis"])).normalized()
                main.matrix_world = Matrix.Translation(Vector(piv)) @ ax.to_track_quat('Z', 'Y').to_matrix().to_4x4()
        objs[n] = main
        bpy.context.view_layer.update()
        if v not in (None, "orphan"):
            j, inv = v
            set_parent_keep(main, objs[j["child"] if inv else j["parent"]])
            tag(main, j["name"] + (" (inverted)" if inv else ""), "wheel" if j["wheel"] else j["type"],
                u2b(j["axis"]) * (-1 if inv else 1), j["lo"], j["up"])
        elif v == "orphan":
            set_parent_keep(main, objs[rootlink]); main["joint"] = "fixed"
        for s in stls:
            if s.startswith(n + "cm"):
                o = add_mesh(s, u2b(read_stl(stls[s])) / 1000.0, piv)
                bpy.context.view_layer.update(); set_parent_keep(o, main)
    for j in extra:
        objs[j["child"]]["extra_joint"] = "%s %s parent=%s axis=%s origin_cm=%s" % (j["name"], j["type"], j["parent"], j["axis"], j["origin"])
        log("closed-loop joint kept as a note on", j["child"], ":", j["name"], "(parent", j["parent"] + ")")
    for n in order:
        o = objs[n]
        log("%-14s parent=%-14s joint=%s type=%s pivot_m=%s" % (n, o.parent.name if o.parent else "-", o.get("joint", "root"),
                                                              o.get("joint_type", "-"), tuple(round(x, 4) for x in o.matrix_world.translation)))


# ---------------------------------------------------------------- any model + spec.json
AX = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0), "+Z": (0, 0, 1), "-Z": (0, 0, -1)}


def axis_vec(a):
    return np.array(AX[a.upper() if a[0] in "+-" else "+" + a.upper()] if isinstance(a, str) else a, dtype=float)


def load_model(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=path); return
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if ext == ".fbx": bpy.ops.import_scene.fbx(filepath=path)
    elif ext in (".glb", ".gltf"): bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".obj": bpy.ops.wm.obj_import(filepath=path)
    elif ext == ".stl": bpy.ops.wm.stl_import(filepath=path)
    else: raise SystemExit("unsupported model type " + ext)


def build_spec(model, spec_path):
    load_model(model)
    spec = json.load(open(spec_path, encoding="utf-8-sig"))
    O = bpy.data.objects

    def obj(n):
        if n not in O: raise SystemExit("spec names an object that is not in the model: %r" % n)
        return O[n]

    root = obj(spec["root"])
    # rotation: source up -> +Z, source front -> -Y
    u, f = axis_vec(spec.get("up", "+Z")), axis_vec(spec.get("front", "-Y"))
    S = np.c_[u, f, np.cross(f, u)]; Tm = np.c_[(0, 0, 1), (0, -1, 0), (-1, 0, 0)]
    R = Tm @ S.T
    # translation: centre on the listed objects (usually the drive wheels), ground at their lowest point
    ctr_objs = [obj(n) for n in spec.get("center_on", [])]
    if "origin" in spec:  # the point on the floor in the middle of the wheels, for wheels that aren't in the model
        t = -(R @ np.array(spec["origin"], float))
    elif ctr_objs:
        cs = np.array([(lambda b: (b[0] + b[1]) / 2)(bbox([o])) for o in ctr_objs]) @ R.T
        low = (world_verts(sum((meshes(o) for o in ctr_objs), [])) @ R.T)[:, 2].min()
        t = -np.array([cs[:, 0].mean(), cs[:, 1].mean(), low])
    else:
        t = np.zeros(3)
    T = Matrix([list(R[i]) + [t[i]] for i in range(3)] + [[0, 0, 0, 1]])

    # resolve every pivot location in the SOURCE frame before anything moves
    resolved = []
    for j in spec["joints"]:
        objs = [obj(n) for n in j["objects"]]
        at = j.get("at", "center")
        lo, hi = bbox(objs) if objs else (np.array(at, float),) * 2; c = (lo + hi) / 2
        if at == "center": p = c.copy()
        else:
            p = np.array([float(a) if isinstance(a, (int, float)) else (lambda b: (b[0] + b[1]) / 2)(bbox([obj(a)]))[i]
                          for i, a in enumerate(at)])
        if "end" in j:  # put the pivot near one end of the part, e.g. the shoulder end of an arm bar
            e = j["end"].upper(); i = "XYZ".index(e[1]); inset = float(j.get("inset", 0))
            p[i] = (lo[i] + inset) if e[0] == "-" else (hi[i] - inset)
        resolved.append((j, objs, p))

    root.matrix_world = T @ root.matrix_world
    bpy.context.view_layer.update()
    made = {spec.get("root_label", "chassis"): root, spec["root"]: root}
    for j, objs, p in resolved:
        par = made.get(j.get("parent", "chassis"))
        if par is None: raise SystemExit("joint %r: parent %r must be defined earlier" % (j["name"], j.get("parent")))
        loc = T @ Vector(p)
        e = new_empty("PIVOT " + j["name"], loc)
        set_parent_keep(e, par); bpy.context.view_layer.update()
        for o in objs: set_parent_keep(o, e)
        lim = j.get("limits", ["", ""])
        tag(e, j["name"], j.get("type", "revolute"), R @ axis_vec(j.get("axis", "+X")), lim[0], lim[1])
        if j.get("estimated"): e["estimated"] = True
        made[j["name"]] = e
        log("%-34s parent=%-22s type=%-9s axis=%s pivot_m=%s%s" % (e.name, par.name[:22], e["joint_type"], list(e["axis"]),
                                                               tuple(round(x, 4) for x in loc), "  (estimated)" if j.get("estimated") else ""))
    tag(root, "chassis", "root", (0, 0, 0))


# ---------------------------------------------------------------- checks, previews, save
def bbox_center(objs):
    v = world_verts(objs); return (v.min(0) + v.max(0)) / 2


def check_and_pose():
    bpy.context.view_layer.update()
    for o in [o for o in bpy.data.objects if o.get("joint_type") in ("revolute", "wheel", "prismatic", "continuous")]:
        kids = [m for c in o.children for m in meshes(c)] + ([o] if o.type == 'MESH' else [])
        if not kids: continue
        before = bbox_center(kids)
        ax = Vector(o["axis"]).normalized()
        if o["joint_type"] == "prismatic":
            o.matrix_world = Matrix.Translation(ax * 0.05) @ o.matrix_world
        else:
            M = o.matrix_world
            o.matrix_world = Matrix.Translation(M.translation) @ Matrix.Rotation(math.radians(35), 4, ax) @ Matrix.Translation(-M.translation) @ M
        bpy.context.view_layer.update()
        log("pose %-38s %-9s centre moved %.1f mm" % (o.name, o["joint_type"], np.linalg.norm(bbox_center(kids) - before) * 1000))


def render(out, tag_):
    if NO_RENDER: return
    sc = bpy.context.scene
    sc.render.engine = 'BLENDER_WORKBENCH'
    sc.display.shading.color_type = 'RANDOM'; sc.display.shading.light = 'STUDIO'; sc.display.shading.show_cavity = True
    sc.render.resolution_x, sc.render.resolution_y = 1000, 750
    v = world_verts([o for o in bpy.data.objects if o.type == 'MESH' and not o.hide_render])
    lo, hi = np.percentile(v, 1, 0), np.percentile(v, 99, 0)
    ctr = Vector((lo + hi) / 2); rad = float(np.linalg.norm(hi - lo)) / 2
    cam = bpy.data.objects.new("PIVCAM", bpy.data.cameras.new("PIVCAM")); sc.collection.objects.link(cam)
    cam.data.lens = 50; cam.data.clip_end = 1000
    cam.location = ctr + Vector((1.1, -1.4, 0.9)).normalized() * rad * 3.8
    cam.rotation_euler = (ctr - cam.location).to_track_quat('-Z', 'Y').to_euler()
    old = sc.camera; sc.camera = cam
    sc.render.filepath = os.path.splitext(out)[0] + "_%s.png" % tag_
    bpy.ops.render.render(write_still=True)
    sc.camera = old; bpy.data.objects.remove(cam, do_unlink=True)


if MODE == "urdf":
    build_urdf(args[1]); OUT = args[2]
elif MODE == "spec":
    build_spec(args[1], args[2]); OUT = args[3]
else:
    raise SystemExit("mode must be urdf or spec")
OUT = os.path.abspath(OUT)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
bpy.context.view_layer.update()
render(OUT, "rest")
bpy.ops.wm.save_as_mainfile(filepath=OUT, compress=os.path.getsize(args[1]) < 100e6 if os.path.isfile(args[1]) else True)
if os.path.exists(OUT + "1"): os.remove(OUT + "1")
if not NO_FBX:
    bpy.ops.export_scene.fbx(filepath=os.path.splitext(OUT)[0] + ".fbx", object_types={'EMPTY', 'MESH'},
                             apply_scale_options='FBX_SCALE_ALL', axis_forward='-Z', axis_up='Y', bake_space_transform=True,
                             use_custom_props=True, add_leaf_bones=False, path_mode='AUTO')
check_and_pose()  # posed copy is only rendered, never saved
render(OUT, "posed")
open(os.path.splitext(OUT)[0] + "_pivots.txt", "w").write("\n".join(REPORT))
print("DONE", OUT)
