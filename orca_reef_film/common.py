"""Shared configuration, timeline and small Blender helpers."""
import os
import bpy
import numpy as np
from mathutils import Matrix, Vector

FPS = 24
W, H = 1920, 816                 # 2.35:1 picture, letter-boxed to 1080p in the edit
OUT = os.environ.get("ORCA_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "build"))

# file name, two title lines and the frame at which they appear (None = no title)
FILM = "orca_reef_film"
TITLE = ('THROUGH THE EYES OF AN', 'ORCA')
TITLE_AT = 30 * FPS - 42

# name, number of frames  -> 720 frames == exactly 30 s
SHOTS = [("eye", 104), ("swim", 392), ("breach", 96), ("plunge", 128)]
assert sum(n for _, n in SHOTS) == 30 * FPS


def workers():
    """How many render processes fit: one per core, fewer when the scenes are heavy.
    shots.py says what one process needs with MEM_GB = ... (a furred hero: about 3.7)."""
    import re
    here = os.path.dirname(os.path.abspath(__file__))
    need = re.search(r"^MEM_GB = ([\d.]+)", open(os.path.join(here, "shots.py")).read(), re.M)
    cpu = os.cpu_count()
    try:
        free = int(re.search(r"MemAvailable: +(\d+)", open("/proc/meminfo").read())[1]) / 1e6
    except (OSError, TypeError):
        return cpu
    return int(os.environ.get("ORCA_WORKERS", 0)) or max(1, min(cpu, int(free * .92 / float(need[1] if need else 1))))


def shot_start(name):
    t = 0
    for n, l in SHOTS:
        if n == name:
            return t
        t += l
    raise KeyError(name)


def shot_len(name):
    return dict(SHOTS)[name]


def smooth(a, b, x):
    x = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def lerp(a, b, t):
    return a + (b - a) * t


# ------------------------------------------------------------------ scene
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def mesh_obj(name, verts, faces, mat=None, smooth_shade=True):
    """verts (N,3) array, faces (M,k) array or list of such arrays."""
    if isinstance(faces, np.ndarray):
        faces = [faces]
    me = bpy.data.meshes.new(name)
    verts = np.asarray(verts, np.float32)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    loops = np.concatenate([f.ravel() for f in faces]).astype(np.int32)
    sizes = np.concatenate([np.full(len(f), f.shape[1]) for f in faces]).astype(np.int32)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32)
    me.loops.add(len(loops))
    me.loops.foreach_set("vertex_index", loops)
    me.polygons.add(len(sizes))
    me.polygons.foreach_set("loop_start", starts)
    me.update(calc_edges=True)
    me.validate()
    if smooth_shade:
        me.shade_smooth()
    if mat:
        me.materials.append(mat)
    return link(bpy.data.objects.new(name, me))


def set_verts(obj, verts):
    obj.data.vertices.foreach_set("co", np.asarray(verts, np.float32).ravel())
    obj.data.update()


def get_verts(obj_or_mesh):
    me = getattr(obj_or_mesh, "data", obj_or_mesh)
    a = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", a)
    return a.reshape(-1, 3).astype(float)


def set_attr(obj, name, values):
    me = obj.data
    a = me.attributes.get(name) or me.attributes.new(name, "FLOAT", "POINT")
    a.data.foreach_set("value", np.asarray(values, np.float32).ravel())


def grid_faces(nu, nv, wrap_v=False):
    """Quads for a (nu, nv) vertex lattice."""
    i = np.arange(nu - 1)[:, None]
    j = np.arange(nv if wrap_v else nv - 1)[None, :]
    a = i * nv + j
    b = i * nv + (j + 1) % nv
    return np.stack([a, b, b + nv, a + nv], -1).reshape(-1, 4)


def look_matrix(pos, forward, roll=0.0, up=(0, 0, 1)):
    """Camera matrix (looks down -Z) from position and view direction."""
    f = Vector(forward).normalized()
    r = f.cross(Vector(up)).normalized()
    u = r.cross(f)
    m = Matrix((r, u, -f)).transposed().to_4x4()
    m = m @ Matrix.Rotation(roll, 4, "Z")
    m.translation = Vector(pos)
    return m


def body_matrix(pos, forward, roll=0.0, up=(0, 0, 1)):
    """Animal matrix (+X forward, +Z up)."""
    f = Vector(forward).normalized()
    left = Vector(up).cross(f).normalized()
    u = f.cross(left)
    m = Matrix((f, left, u)).transposed().to_4x4()
    m = m @ Matrix.Rotation(roll, 4, "X")
    m.translation = Vector(pos)
    return m


def bake(obj, fn, n):
    """Keyframe obj from a function frame->Matrix for frames 0..n+1."""
    obj.rotation_mode = "QUATERNION"
    prev = None
    for f in range(-1, n + 1):
        loc, q, _ = fn(f).decompose()
        if prev is not None and prev.dot(q) < 0:
            q.negate()
        prev = q.copy()
        obj.location, obj.rotation_quaternion = loc, q
        obj.keyframe_insert("location", frame=f)
        obj.keyframe_insert("rotation_quaternion", frame=f)


def camera(fn, n, lens=20):
    cd = bpy.data.cameras.new("cam")
    cd.lens = lens
    cd.clip_start, cd.clip_end = 0.01, 20000
    cam = link(bpy.data.objects.new("cam", cd))
    bake(cam, fn, n)
    bpy.context.scene.camera = cam
    return cam


# ------------------------------------------------------------------ nodes
class Nodes:
    """Minimal expression-style wrapper around a node tree."""

    def __init__(self, tree):
        self.t = tree

    def n(self, kind, inputs=None, out=0, **props):
        nd = self.t.nodes.new(kind)
        for k, v in props.items():
            setattr(nd, k, v)
        for k, v in (inputs or {}).items():
            self.set(nd.inputs[k], v)
        return nd if out is None else nd.outputs[out]

    def set(self, sock, v):
        if v is None:
            return
        if isinstance(v, bpy.types.NodeSocket):
            self.t.links.new(v, sock)
        else:
            if sock.type == "RGBA" and len(v) == 3:
                v = (*v, 1)
            sock.default_value = v

    def m(self, op, a, b=None, c=None, clamp=False):
        nd = self.t.nodes.new("ShaderNodeMath")
        nd.operation, nd.use_clamp = op, clamp
        for s, v in zip(nd.inputs, (a, b, c)):
            self.set(s, v)
        return nd.outputs[0]

    def v(self, op, a, b=None, scale=None):
        nd = self.t.nodes.new("ShaderNodeVectorMath")
        nd.operation = op
        self.set(nd.inputs[0], a)
        if b is not None:
            self.set(nd.inputs[1], b)
        if scale is not None:
            self.set(nd.inputs["Scale"], scale)
        return nd.outputs["Value"] if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else nd.outputs[0]

    def mix(self, f, a, b, blend="MIX"):
        nd = self.t.nodes.new("ShaderNodeMix")
        nd.data_type, nd.blend_type = "RGBA", blend
        self.set(nd.inputs[0], f)
        self.set(nd.inputs[6], a)
        self.set(nd.inputs[7], b)
        return nd.outputs[2]

    def step(self, a, b, x):
        return self.n("ShaderNodeMapRange", {"Value": x, "From Min": a, "From Max": b},
                      interpolation_type="SMOOTHSTEP")

    def noise(self, vec, scale, detail=3, rough=.5, w=None):
        d = {"Vector": vec, "Scale": scale, "Detail": detail, "Roughness": rough}
        if w is not None:
            d["W"] = w
        return self.n("ShaderNodeTexNoise", d, noise_dimensions="4D" if w is not None else "3D")

    def attr(self, name):
        return self.n("ShaderNodeAttribute", out="Fac", attribute_name=name)

    def xyz(self, vec):
        nd = self.n("ShaderNodeSeparateXYZ", {0: vec}, out=None)
        return nd.outputs[0], nd.outputs[1], nd.outputs[2]

    def emit(self, col, s=1.0):
        return self.n("ShaderNodeEmission", {"Color": col, "Strength": s})

    def bump(self, h, strength, dist):
        return self.n("ShaderNodeBump", {"Height": h, "Strength": strength, "Distance": dist})

    def value(self, name, v=0.0):
        """Named value node: animated from Python every frame."""
        nd = self.t.nodes.new("ShaderNodeValue")
        nd.name = nd.label = name
        nd.outputs[0].default_value = v
        return nd.outputs[0]


def material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, Nodes(m.node_tree)


def output(N, shader):
    N.n("ShaderNodeOutputMaterial", {"Surface": shader}, out=None)


def set_value(name, v):
    """Update every value node called `name` in all node trees."""
    trees = [m.node_tree for m in bpy.data.materials if m.node_tree]
    trees += [w.node_tree for w in bpy.data.worlds if w.node_tree] + list(bpy.data.node_groups)
    for t in trees:
        nd = t.nodes.get(name)
        if nd:
            nd.outputs[0].default_value = v
