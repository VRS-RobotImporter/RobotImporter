"""Make a .blend from a model saved as .npz, after the app has repaired it.

  python rebuild.py -- <in.npz> <out.blend>
"""
import bpy, sys, os, json
import numpy as np

src, out = sys.argv[sys.argv.index("--") + 1:][:2]
d = np.load(src); names = json.loads(str(d["names"])); verts, tris, part = d["verts"], d["tris"], d["part"]
bpy.ops.wm.read_factory_settings(use_empty=True)
link = bpy.context.scene.collection.objects.link
root = bpy.data.objects.new(str(d["root"]), None); link(root)
order = np.argsort(part, kind="stable"); ids, starts = np.unique(part[order], return_index=True)
rows = dict(zip(ids.tolist(), np.split(order, starts[1:])))
objs = []
for i, name in enumerate(names):
    me = None
    if i in rows:
        used, t = np.unique(tris[rows[i]], return_inverse=True)
        me = bpy.data.meshes.new(name); me.from_pydata(verts[used].tolist(), [], t.reshape(-1, 3).tolist())
    o = bpy.data.objects.new(name, me); link(o); objs.append(o)
    if o.name != name: raise SystemExit("two parts are called %r" % name)
for o, p in zip(objs, d["parents"]): o.parent = objs[p] if p >= 0 else root
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=False)
