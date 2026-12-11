"""Load any model, put it under one root object, and write what the app needs to show and analyse it.

  python prepare.py -- <model .blend/.fbx/.glb/.gltf/.obj> <out.blend> <out.npz>

out.blend is the model the later steps work on, so the object names in the .npz match it exactly.
out.npz holds the object tree (names, parents) and every triangle in world space (metres).
"""
import bpy, sys, os, json
import numpy as np
from mathutils import Matrix

path, out_blend, out_npz = sys.argv[sys.argv.index("--") + 1:][:3]
ext = os.path.splitext(path)[1].lower()
if ext == ".blend":
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(path))
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if ext == ".fbx": bpy.ops.import_scene.fbx(filepath=path)
    elif ext in (".glb", ".gltf"): bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".obj": bpy.ops.wm.obj_import(filepath=path)
    else: raise SystemExit("Unsupported model type: " + ext)

for o in [o for o in bpy.data.objects if o.type not in ('MESH', 'EMPTY')]: bpy.data.objects.remove(o, do_unlink=True)
bpy.context.view_layer.update()
root = bpy.data.objects.new("robot root", None)
bpy.context.scene.collection.objects.link(root)
for o in [o for o in bpy.data.objects if o.parent is None and o is not root]: o.parent = root
bpy.context.view_layer.update()


def world(m):
    me = m.data; me.calc_loop_triangles()
    v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', v)
    t = np.empty(len(me.loop_triangles) * 3, dtype=np.int32); me.loop_triangles.foreach_get('vertices', t)
    return v.reshape(-1, 3) @ np.array(m.matrix_world.to_3x3()).T + np.array(m.matrix_world.translation), t.reshape(-1, 3)


def collect():
    V, T, P, off = [], [], [], 0
    for i, o in enumerate(objs):
        if o.type != 'MESH' or not len(o.data.polygons): continue
        v, t = world(o)
        V.append(v); T.append(t + off); P.append(np.full(len(t), i, np.int32)); off += len(v)
    if not V: raise SystemExit("The model has no solid parts in it.")
    return np.vstack(V), np.vstack(T), np.concatenate(P)


objs = list(root.children_recursive)
verts, tris, part = collect()
size = float(np.ptp(verts, axis=0).max())
if size > 5:  # no FTC robot is over 5 m: the file was in mm, cm or inches but read as metres
    scale = next((s for s in (0.001, 0.0254, 0.01) if 0.15 <= size * s <= 1.2), 0.001)
    root.matrix_world = Matrix.Scale(scale, 4) @ root.matrix_world
    bpy.context.view_layer.update()
    verts, tris, part = collect()
    print("scaled the model by %g" % scale)

index = {o.name: i for i, o in enumerate(objs)}
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out_blend), compress=False)
np.savez(out_npz, verts=verts.astype(np.float32), tris=tris, part=part, root=root.name,
         names=json.dumps([o.name for o in objs]), parents=np.array([index.get(o.parent.name, -1) for o in objs], np.int32))
