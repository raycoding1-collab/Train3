"""High-speed double track: rails, sleepers, ballast, masts, catenary. Path along X with a gentle curve."""
import math, numpy as np, bpy
from mathutils import Vector
from lib import *

R = 5200.0
def path(x, off=0.0):
    """Centre line of the formation at x, shifted sideways by off."""
    y = np.asarray(x, float)**2/(2*R); a = np.arctan(np.asarray(x, float)/R); return np.stack([np.asarray(x, float)-np.sin(a)*off, y+np.cos(a)*off], -1), a
RAIL = [(-.075, 0), (.075, 0), (.075, .012), (.012, .032), (.009, .120), (.036, .138), (.036, .165), (.028, .172), (-.028, .172), (-.036, .165), (-.036, .138), (-.009, .120), (-.012, .032), (-.075, .012)]
T1, T2 = -2.25, 2.25          # track centres

def sweep(name, prof, xs, off, z, mat, smooth=False):
    k = len(prof); V = []
    for dy, dz in prof: c, _ = path(xs, off+dy); V.append(np.column_stack([c, np.full(len(xs), z+dz)]))
    V = np.stack(V, 1).reshape(-1, 3); n = len(xs)
    F = np.array([(i*k+j, (i+1)*k+j, (i+1)*k+(j+1) % k, i*k+(j+1) % k) for i in range(n-1) for j in range(k)]); return np_mesh(name, V, F, mat, smooth)

def track(mt, x0, x1, rng, near=None, frost=1.0):
    """rail head at z=0. near=(xa,xb): build real ballast stones there."""
    con = M('concrete', Roughness=.85); con.set('Base Color', con.ramp(con.noise(9, 8, .7), [(.3, (.13, .13, .13)), (.7, (.36, .37, .39))])); con.set('Normal', con.bump(con.noise(80, 6, .7), .5, .003))
    bal = M('ballast', Roughness=.95); fr = bal.ramp(bal.noise(2.2, 8, .72), [(.35, (.075, .072, .072)), (.70, (.36, .40, .46))]); bal.set('Base Color', fr); bal.set('Normal', bal.bump(bal.noise(24, 6, .75), 1.0, .05))
    head = M('railhead', Metallic=1., Base_Color=(.62, .63, .66), Roughness=.20); head.set('Roughness', head.ramp(head.noise(30, 5), [(.3, .14), (.7, .34)])); side = M('railside', Roughness=.8); side.set('Base Color', side.ramp(side.noise(14, 8, .7), [(.35, (.055, .032, .022)), (.7, (.24, .23, .23))]))
    xs = np.arange(x0, x1+.1, 1.0 if x1-x0 < 200 else 4.0); P = []
    for t in (T1, T2):
        for g in (-.7535, .7535):
            P.append(sweep('rail', RAIL, xs, t+g, -.172, side.m)); P.append(sweep('head', [(-.030, .0), (.030, .0), (.026, .0022), (-.026, .0022)], xs, t+g, 0, head.m))
    prof = [(-7.2, -1.05), (-4.9, -.262), (-3.9, -.232), (-.6, -.232), (0, -.262), (.6, -.232), (3.9, -.232), (4.9, -.262), (7.2, -1.05)]
    V = []; ny = 90; oy = np.interp(np.linspace(0, 1, ny), np.linspace(0, 1, len(prof)), [p[0] for p in prof]); oz = np.interp(oy, [p[0] for p in prof], [p[1] for p in prof]); bx = np.arange(x0, x1+.1, .25 if x1-x0 < 200 else 1.2)
    jz = rng.normal(0, .012, (len(bx), ny)); V = np.stack([np.column_stack([path(bx, o)[0], np.full(len(bx), z)]) for o, z in zip(oy, oz)], 1); V[..., 2] += jz
    n = len(bx); i, j = np.meshgrid(np.arange(n-1), np.arange(ny-1), indexing='ij'); F = np.stack([i*ny+j, (i+1)*ny+j, (i+1)*ny+j+1, i*ny+j+1], 2).reshape(-1, 4); P.append(np_mesh('ballast', V.reshape(-1, 3), F, bal.m, True))
    # sleepers: twin-block concrete joined by a steel bar, with clips
    sl = [box('sl', (0, 0, -500), (.29, .84, .22), con.m, .02), box('sl', (0, 0, -500), (.05, .8, .05), mt['steel'], .004), box('sl', (0, 0, -500), (.16, .10, .03), mt['steel'], .008)]
    C = bpy.context.scene.collection
    for t in (T1, T2):
        for x in np.arange(x0, x1, .6):
            if near is None and x1-x0 > 200 and abs(x) > 260: continue
            c, a = path(x, t); ca, sa = math.cos(float(a)), math.sin(float(a))
            for o, dy, dz in ((0, -.745, -.29), (0, .745, -.29), (1, 0, -.27), (2, -.86, -.155), (2, -.65, -.155), (2, .86, -.155), (2, .65, -.155)):
                if o == 2 and near is None: continue
                q = bpy.data.objects.new('sl', sl[o].data); q.location = (c[0]-sa*dy+rng.normal()*.006, c[1]+ca*dy, dz+rng.normal()*.003); q.rotation_euler = (0, 0, float(a)+rng.normal()*.006); C.objects.link(q)
                if sl[o].modifiers: b = q.modifiers.new('b', 'BEVEL'); b.width = .015; b.segments = 1
    if near:
        import bmesh
        st = M('stone', Roughness=.9); oi = st.n.new('ShaderNodeObjectInfo'); g = st.n.new('ShaderNodeNewGeometry'); s_ = st.n.new('ShaderNodeSeparateXYZ'); st.l.new(g.outputs['Normal'], s_.inputs[0]); up = st.ramp(s_.outputs[2], [(.35, 0.), (.85, frost)]); k = st.n.new('ShaderNodeMix'); k.data_type = 'RGBA'
        nf = st.n.new('ShaderNodeMath'); nf.operation = 'MULTIPLY'; st.l.new(up, nf.inputs[0]); st.l.new(st.ramp(st.noise(3.0, 8, .75), [(.30, .15), (.6, 1.)]), nf.inputs[1]); st.l.new(nf.outputs[0], k.inputs[0]); st.l.new(st.ramp(oi.outputs['Random'], [(0, (.045, .043, .043)), (.6, (.12, .112, .108)), (1, (.17, .15, .14))]), k.inputs[6]); k.inputs[7].default_value = (.70, .76, .83, 1); st.set('Base Color', k.outputs[2]); st.set('Normal', st.bump(st.noise(8, 7, .7), .7, .15))
        lib = []
        for q in range(14):
            bm = bmesh.new()
            for _ in range(13): v = rng.normal(size=3); v /= np.linalg.norm(v); bm.verts.new(v*[1.15, .9, .75]*rng.uniform(.8, 1.05))
            bmesh.ops.convex_hull(bm, input=bm.verts); [bm.verts.remove(v) for v in [v for v in bm.verts if not v.link_faces]]; bmesh.ops.bevel(bm, geom=list(bm.edges), offset=.06, segments=1, affect='EDGES'); m = bpy.data.meshes.new('stone'); bm.to_mesh(m); bm.free(); m.materials.append(st.m); lib.append(m)
        x = []; o = []
        for q in ([near] if not isinstance(near[0], tuple) else near): k = int((q[1]-q[0])*q[2]); x.append(rng.uniform(q[0], q[1], k)); o.append(rng.uniform(q[3], q[4], k))
        x, o = np.concatenate(x), np.concatenate(o); z = np.interp(o, [p[0] for p in prof], [p[1] for p in prof])
        for a, b, c in zip(x, o, z):
            dr = min(abs(b-t-g) for t in (T1, T2) for g in (-.7535, .7535)); 
            if dr < .085: continue
            q = bpy.data.objects.new('stone', lib[rng.integers(14)]); p, _ = path(a, b); q.location = (p[0], p[1], c+rng.uniform(-.012, .024)); q.rotation_euler = rng.uniform(0, 6.28, 3); q.scale = [rng.uniform(.017, .034)]*3; C.objects.link(q)
    return P

def catenary(mt, x0, x1, span=54.0, phase=0.0, detail=True, stagger=.20, wire_r=.0072, zc=5.08, ice=None):
    """H-section masts both sides, tubular cantilevers with insulators, messenger, droppers, contact wire."""
    gal = M('galv', Metallic=.7, Roughness=.6); gal.set('Base Color', gal.ramp(gal.noise(3, 8, .7), [(.3, (.10, .11, .115)), (.7, (.32, .35, .38))])); P = []; w = mt['frost'] if ice else mt['copper']; xs = np.arange(math.ceil((x0-phase)/span), math.floor((x1-phase)/span)+1)*span+phase
    for t, sd in ((T1, -1), (T2, 1)):
        sg = [stagger*(1 if i % 2 else -1) for i in range(len(xs))]
        for x, g in zip(xs, sg):
            q = lambda off, z, dx=0.: Vector((*path(x+dx, off)[0], z)); m = t+sd*3.05; a = float(path(x)[1])
            for dy in (-.095, .095): P.append(box('mast', q(m+dy, 3.1), (.20, .012, 8.4), gal.m, 0, (0, 0, a)))
            P.append(box('mast', q(m, 3.1), (.010, .19, 8.4), gal.m, 0, (0, 0, a))); P.append(box('plinth', q(m, -1.0), (.7, .7, .6), mt['steel'], .03, (0, 0, a)))
            i1, i2 = q(m-sd*.15, zc+1.55), q(m-sd*.15, zc+.10); tip = q(t+g, zc+1.40)
            P += [tube('top', [i1, tip], .024, gal.m, 4), tube('strut', [i2, tip], .028, gal.m, 4), tube('reg', [q(m-sd*1.25, zc+.62), q(t+g-sd*.55, zc+.30)], .020, gal.m, 4), tube('arm', [q(t+g-sd*.55, zc+.30), q(t+g, zc+.015)], .013, gal.m, 4)]
            for p, u in ((i1, (tip-i1).normalized()), (i2, (tip-i2).normalized())):
                for k in range(6 if detail else 3): P.append(tube('ins', [p+u*(.10+k*.075), p+u*(.13+k*.075)], .062, mt['ceramic'], 4))
        for i in range(len(xs)-1):
            a, b = xs[i], xs[i+1]; s = np.linspace(0, 1, 19); off = t+sg[i]+(sg[i+1]-sg[i])*s; pc = path(a+(b-a)*s, 0)[0]*0; p = np.array([path(a+(b-a)*k, o)[0] for k, o in zip(s, off)]); zm = zc+1.40-.85*4*s*(1-s)
            P.append(tube('mess', [(*u, z) for u, z in zip(p, zm)], wire_r*.8, w, 3)); P.append(tube('cont', [(*u, zc+.006) for u in p], wire_r, w, 3))
            for k in np.linspace(.07, .93, 8): u = path(a+(b-a)*k, t+sg[i]+(sg[i+1]-sg[i])*k)[0]; P.append(tube('drop', [(*u, zc+.01), (*u, zc+1.40-.85*4*k*(1-k))], wire_r*.36, w, 2))
    return P
