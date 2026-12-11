"""List a model's object tree with the bounding-box centre and size of every group, in the model's own frame.

  python inspect_model.py -- <model .blend/.fbx/.glb/.obj> [max depth, default 4]

Use it to write spec.json for pivots.py:
  * which axis is "up" (wheels sit lowest along it; for Fusion exports it is often -Y),
  * which objects are wheels, rollers, arms, lifts,
  * a disc-shaped part (wheel, roller, flywheel, gear) spins about its THIN axis ("thin=" below),
    and its bounding-box centre is on the axle.
"""
import bpy, sys, os
import numpy as np

a = sys.argv[sys.argv.index("--") + 1:]
path = a[0]; depth = int(a[1]) if len(a) > 1 else 4
ext = os.path.splitext(path)[1].lower()
if ext == ".blend": bpy.ops.wm.open_mainfile(filepath=path)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    {".fbx": lambda: bpy.ops.import_scene.fbx(filepath=path), ".glb": lambda: bpy.ops.import_scene.gltf(filepath=path),
     ".gltf": lambda: bpy.ops.import_scene.gltf(filepath=path), ".obj": lambda: bpy.ops.wm.obj_import(filepath=path)}[ext]()


def meshes(o):
    r = [o] if o.type == 'MESH' else []
    for c in o.children: r += meshes(c)
    return r


def info(o):
    ms = [m for m in meshes(o) if len(m.data.vertices)]
    if not ms: return "(no mesh)"
    P = []
    for m in ms:
        v = np.empty(len(m.data.vertices) * 3); m.data.vertices.foreach_get('co', v); v = v.reshape(-1, 3)
        P.append(v @ np.array(m.matrix_world.to_3x3()).T + np.array(m.matrix_world.translation))
    P = np.vstack(P); lo, hi = P.min(0), P.max(0); s = hi - lo
    return "centre=(%.4f %.4f %.4f) size=(%.4f %.4f %.4f) thin=%s meshes=%d" % (*((lo + hi) / 2), *s, "XYZ"[int(np.argmin(s))], len(ms))


def walk(o, d):
    print("  " * d + "%s [%s] %s" % (o.name, o.type, info(o)))
    if d < depth:
        for c in sorted(o.children, key=lambda c: c.name): walk(c, d + 1)


print("UNITS", bpy.context.scene.unit_settings.system, bpy.context.scene.unit_settings.scale_length)
for o in sorted(bpy.data.objects, key=lambda o: o.name):
    if o.parent is None and o.type in ('EMPTY', 'MESH'): walk(o, 0)
