"""Add convex collider meshes to a robot that already has pivots (output of pivots.py).

  python colliders.py -- <robot pivoted.blend> [--res 48] [--max-chassis 48] [--min-size 0.02] [--no-fbx]

For every moving body (the chassis and each pivot):
  * wheels, rollers, flywheels and intakes get ONE convex hull (a disc / cylinder);
  * every other body is voxelised (longest side / --res per voxel, min 4 mm), filled solid, and split
    into roughly convex pieces (connected parts first, then halved until each piece fills ~75% of
    its hull). That keeps openings open: a U-shaped frame stays a U, a claw ring stays a ring.
    Pieces under --min-size (metres) are dropped, and a body keeps at most --max-chassis (chassis) or
    16 (other parts) pieces, largest first.
Each hull is decimated to <= 250 triangles (Unity's convex MeshCollider limit is 255).

Colliders are named UCX_<body>_<nn>, parented to their body's pivot so they move with it, drawn as
wireframe, hidden from renders, kept in a "Colliders" collection, with custom property
collider = "convex". Re-running replaces them. The .blend is saved in place, the .fbx next to it is
re-exported, and <name>_colliders.png / _colliders.txt are written.
In Unity, unity/RobotColliderPostprocessor.cs turns every UCX_ object into a convex MeshCollider.
"""
import bpy, bmesh, sys, os, math
import numpy as np
from mathutils import Matrix

args = sys.argv[sys.argv.index("--") + 1:]
PATH = os.path.abspath(args[0])
opt = lambda k, d: float(args[args.index(k) + 1]) if k in args else d
MAX_CHASSIS = int(opt("--max-chassis", 48)); MIN_SIZE = opt("--min-size", 0.02); MAX_BODY = 16; RES = opt("--res", 48)
NO_FBX = "--no-fbx" in args
SINGLE = ("wheel",)
SINGLE_WORDS = ("wheel", "roller", "flywheel", "intake")

bpy.ops.wm.open_mainfile(filepath=PATH)
O = bpy.data.objects
for o in [o for o in O if o.name.startswith("UCX_")]: bpy.data.objects.remove(o, do_unlink=True)  # re-runnable

is_body = lambda o: ("joint" in o) or (o.parent is None and o.type in ('MESH', 'EMPTY') and not o.name.startswith("PIVCAM"))
bodies = [o for o in O if is_body(o)]


def body_of(o):
    while o is not None and not is_body(o): o = o.parent
    return o


parts = {b.name: [] for b in bodies}
for m in O:
    if m.type == 'MESH' and len(m.data.vertices) and not m.hide_render and not m.hide_get():
        b = body_of(m)
        if b is not None: parts[b.name].append(m)


def world(m):
    v = np.empty(len(m.data.vertices) * 3); m.data.vertices.foreach_get('co', v); v = v.reshape(-1, 3)
    return v @ np.array(m.matrix_world.to_3x3()).T + np.array(m.matrix_world.translation)


def tris_world(m):
    me = m.data; me.calc_loop_triangles()
    t = np.empty(len(me.loop_triangles) * 3, dtype=np.int64); me.loop_triangles.foreach_get('vertices', t)
    return world(m)[t.reshape(-1, 3)]


def sample_surface(T, r):
    """Points covering every triangle at spacing <= r (vertices, centroids, and a barycentric grid on big triangles)."""
    pts = [T.reshape(-1, 3), T.mean(1)]
    e = np.max(np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2), axis=1)
    n = np.minimum(np.ceil(e / (r * 0.7)).astype(int), 60)
    for k in np.unique(n[n > 1]):
        S = T[n == k]
        g = np.array([(i, j) for i in range(k + 1) for j in range(k + 1 - i)], float) / k
        w = np.c_[g, 1 - g.sum(1)]
        pts.append((w[None, :, :, None] * S[:, None, :, :]).sum(2).reshape(-1, 3))
    return np.vstack(pts)


def solid_voxels(P, r):
    """Voxelise a surface point cloud and fill its inside (flood the outside from the border)."""
    lo = P.min(0) - r
    idx = np.floor((P - lo) / r).astype(int) + 1
    dims = idx.max(0) + 2
    occ = np.zeros(dims, bool); occ[tuple(idx.T)] = True
    ext = np.zeros(dims, bool)
    ext[0, :, :] = ext[-1, :, :] = ext[:, 0, :] = ext[:, -1, :] = ext[:, :, 0] = ext[:, :, -1] = True
    ext &= ~occ
    while True:
        g = ext.copy()
        g[1:] |= ext[:-1]; g[:-1] |= ext[1:]; g[:, 1:] |= ext[:, :-1]; g[:, :-1] |= ext[:, 1:]; g[:, :, 1:] |= ext[:, :, :-1]; g[:, :, :-1] |= ext[:, :, 1:]
        g &= ~occ
        if g.sum() == ext.sum(): break
        ext = g
    return np.argwhere(~ext), lo - r  # cell (i,j,k) spans lo-r + [i, i+1]*r


NB = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)])
CORNERS = np.array([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)])


def components(cells):
    s = {tuple(c) for c in cells}; out = []
    while s:
        start = s.pop(); stack = [start]; comp = [start]
        while stack:
            c = stack.pop()
            for d in NB:
                q = (c[0] + d[0], c[1] + d[1], c[2] + d[2])
                if q in s: s.remove(q); stack.append(q); comp.append(q)
        out.append(np.array(comp))
    return out


def hull_bm(P):
    bm = bmesh.new()
    for p in P: bm.verts.new(p)
    res = bmesh.ops.convex_hull(bm, input=bm.verts)
    junk = {g for g in res["geom_interior"] + res["geom_unused"] if isinstance(g, bmesh.types.BMVert)}
    bmesh.ops.delete(bm, geom=list(junk), context='VERTS')
    return bm


def corner_points(cells):
    return np.unique((cells[:, None, :] + CORNERS[None]).reshape(-1, 3), axis=0)


def decompose(cells, depth=0, out=None):
    """Split a voxel blob into roughly convex pieces: connected parts first, then halve along the
    longest side until each piece fills at least ~75% of its own convex hull."""
    out = [] if out is None else out
    for comp in components(cells):
        if len(comp) < 8 or depth >= 6:
            out.append(comp); continue
        bm = hull_bm(corner_points(comp).astype(float)); hv = bm.calc_volume(); bm.free()
        if hv <= 1.35 * len(comp):
            out.append(comp); continue
        ax = int(np.argmax(comp.max(0) - comp.min(0))); cut = (comp[:, ax].min() + comp[:, ax].max() + 1) / 2
        a, b = comp[comp[:, ax] < cut], comp[comp[:, ax] >= cut]
        if len(a) == 0 or len(b) == 0: out.append(comp); continue
        decompose(a, depth + 1, out); decompose(b, depth + 1, out)
    return out

def hull_object(name, P, parent, coll):
    if len(P) > 20000: P = P[np.random.default_rng(0).choice(len(P), 20000, replace=False)]
    bm = hull_bm(P)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); coll.objects.link(ob)
    if len(me.polygons) > 250:
        mod = ob.modifiers.new("dec", 'DECIMATE'); mod.ratio = 240 / len(me.polygons); mod.use_collapse_triangulate = True
        dg = bpy.context.evaluated_depsgraph_get(); nm = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
        ob.modifiers.clear(); ob.data = nm
    # origin at the parent pivot, so the collider's transform is clean in Unity
    t = parent.matrix_world.translation.copy()
    ob.data.transform(Matrix.Translation(-t)); ob.matrix_world = Matrix.Translation(t)
    ob.parent = parent; ob.matrix_parent_inverse = parent.matrix_world.inverted()
    ob.display_type = 'WIRE'; ob.hide_render = True; ob["collider"] = "convex"
    return ob


coll = bpy.data.collections.get("Colliders") or bpy.data.collections.new("Colliders")
if coll.name not in bpy.context.scene.collection.children: bpy.context.scene.collection.children.link(coll)
report = []
for b in bodies:
    ms = parts[b.name]
    if not ms: continue
    jt = str(b.get("joint_type", "root")); nm = (b.name + " " + str(b.get("joint", ""))).lower()
    single = jt in SINGLE or (jt != "prismatic" and any(w in nm for w in SINGLE_WORDS) and jt != "root")
    base = b.name.replace("PIVOT ", "").replace(" ", "_")
    cap = MAX_CHASSIS if jt == "root" else MAX_BODY
    if single:
        hulls = [np.vstack([world(m) for m in ms])]; dropped = 0
    else:
        T = np.vstack([tris_world(m) for m in ms])
        ext = T.reshape(-1, 3).max(0) - T.reshape(-1, 3).min(0)
        r = max(float(ext.max()) / RES, 0.004)
        cells, origin = solid_voxels(sample_surface(T, r), r)
        pieces = [p for p in decompose(cells) if (p.max(0) - p.min(0) + 1).max() * r >= MIN_SIZE]
        pieces.sort(key=len, reverse=True)
        dropped = max(0, len(pieces) - cap)
        hulls = [origin + corner_points(p) * r for p in pieces[:cap]]
    for i, P in enumerate(hulls):
        hull_object("UCX_%s_%02d" % (base, i), P, b, coll)
    report.append("%-40s %-9s colliders=%d%s" % (b.name, jt, len(hulls), "  (dropped %d small pieces)" % dropped if dropped else ""))
print("\n".join("COL " + r for r in report))
bpy.context.view_layer.update()
bpy.ops.wm.save_as_mainfile(filepath=PATH, compress=os.path.getsize(PATH) < 100e6)
if os.path.exists(PATH + "1"): os.remove(PATH + "1")
if not NO_FBX:
    bpy.ops.export_scene.fbx(filepath=os.path.splitext(PATH)[0] + ".fbx", object_types={'EMPTY', 'MESH'},
                             apply_scale_options='FBX_SCALE_ALL', axis_forward='-Z', axis_up='Y', bake_space_transform=True,
                             use_custom_props=True, add_leaf_bones=False, path_mode='AUTO')

# preview: colliders only, coloured, over a faint robot
sc = bpy.context.scene
sc.render.engine = 'BLENDER_WORKBENCH'; sc.display.shading.color_type = 'RANDOM'; sc.display.shading.light = 'STUDIO'
sc.render.resolution_x, sc.render.resolution_y = 1000, 750
for o in O:
    if o.type == 'MESH': o.hide_render = not o.name.startswith("UCX_")
cols = [o for o in O if o.name.startswith("UCX_")]
V = np.vstack([world(o) for o in cols]); lo, hi = V.min(0), V.max(0)
from mathutils import Vector
ctr = Vector((lo + hi) / 2); rad = float(np.linalg.norm(hi - lo)) / 2
cam = bpy.data.objects.new("PIVCAM", bpy.data.cameras.new("PIVCAM")); sc.collection.objects.link(cam)
cam.data.clip_end = 1000; cam.location = ctr + Vector((1.1, -1.4, 0.9)).normalized() * rad * 3.4
cam.rotation_euler = (ctr - cam.location).to_track_quat('-Z', 'Y').to_euler(); sc.camera = cam
sc.render.filepath = os.path.splitext(PATH)[0] + "_colliders.png"
bpy.ops.render.render(write_still=True)
open(os.path.splitext(PATH)[0] + "_colliders.txt", "w").write("\n".join(report))
print("DONE", len(cols), "colliders")
