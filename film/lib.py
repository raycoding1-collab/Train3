"""Shared builders for First Train. Units: metres. Train travels +X, Z up."""
import bpy, bmesh, math, random
import numpy as np
from mathutils import Vector, noise

# ---------- scene ----------
def reset(w=1920, h=1080, spp=128, engine_noise=0.02):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    c = s.cycles
    c.device = 'CPU'; c.samples = spp; c.use_adaptive_sampling = True
    c.adaptive_threshold = engine_noise; c.use_denoising = True
    c.max_bounces = 10; c.transmission_bounces = 8; c.transparent_max_bounces = 16
    c.sample_clamp_indirect = 8; c.caustics_reflective = False; c.caustics_refractive = False
    s.render.resolution_x, s.render.resolution_y = w, h
    s.render.fps = 24
    s.view_settings.view_transform = 'Raw'
    s.render.image_settings.file_format = 'OPEN_EXR'
    s.render.image_settings.color_depth = '16'
    s.world = bpy.data.worlds.new('W'); s.world.use_nodes = True
    return s

def link(o):
    bpy.context.scene.collection.objects.link(o); return o

def camera(loc, target, lens, fstop=None, focus=None, roll=0.0):
    cd = bpy.data.cameras.new('cam'); cd.lens = lens; cd.sensor_width = 36
    cd.clip_start = 0.02; cd.clip_end = 20000
    o = link(bpy.data.objects.new('cam', cd)); o.location = loc
    q = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y')
    o.rotation_euler = q.to_euler(); o.rotation_euler.rotate_axis('Z', roll)
    if fstop:
        cd.dof.use_dof = True; cd.dof.aperture_fstop = fstop
        cd.dof.focus_distance = (Vector(focus or target) - Vector(loc)).length
        cd.dof.aperture_blades = 9
    bpy.context.scene.camera = o
    return o

def light(kind, loc, power, color=(1,1,1), size=0.1, target=None, **kw):
    l = bpy.data.lights.new(kind, kind); l.energy = power; l.color = color
    if kind == 'AREA': l.size = size
    elif kind == 'SUN': l.angle = size
    else: l.shadow_soft_size = size
    for k, v in kw.items(): setattr(l, k, v)
    o = link(bpy.data.objects.new(kind, l)); o.location = loc
    if target is not None:
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    return o

# ---------- mesh ----------
def np_mesh(name, v, f, mat=None, smooth=False):
    v = np.asarray(v, np.float32); f = np.asarray(f, np.int32)
    k = f.shape[1]; m = bpy.data.meshes.new(name)
    m.vertices.add(len(v)); m.vertices.foreach_set('co', v.ravel())
    m.loops.add(f.size); m.loops.foreach_set('vertex_index', f.ravel())
    m.polygons.add(len(f)); m.polygons.foreach_set('loop_start', np.arange(len(f), dtype=np.int32) * k)
    m.update(calc_edges=True); m.validate()
    if smooth: m.polygons.foreach_set('use_smooth', np.ones(len(m.polygons), bool))
    if mat: m.materials.append(mat)
    return link(bpy.data.objects.new(name, m))

def box(name, c, size, mat, bev=0.002, rot=None, seg=2):
    x, y, z = [s / 2 for s in size]
    v = [(sx*x, sy*y, sz*z) for sx in (-1,1) for sy in (-1,1) for sz in (-1,1)]
    f = [(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]
    o = np_mesh(name, v, f, mat, smooth=True); o.location = c
    if rot: o.rotation_euler = rot
    if bev:
        b = o.modifiers.new('b', 'BEVEL'); b.width = bev; b.segments = seg; b.harden_normals = True
    return o

def tube(name, pts, r, mat, res=10, spline='POLY', cyclic=False, taper=None):
    c = bpy.data.curves.new(name, 'CURVE'); c.dimensions = '3D'
    c.bevel_depth = r; c.bevel_resolution = res; c.use_fill_caps = True; c.resolution_u = 16
    s = c.splines.new('BEZIER' if spline == 'BEZIER' else 'POLY')
    if spline == 'BEZIER':
        s.bezier_points.add(len(pts) - 1)
        for p, q in zip(s.bezier_points, pts):
            p.co = q; p.handle_left_type = p.handle_right_type = 'AUTO'
    else:
        s.points.add(len(pts) - 1)
        for i, (p, q) in enumerate(zip(s.points, pts)):
            p.co = (*q, 1)
            if taper: p.radius = taper[i]
    s.use_cyclic_u = cyclic; s.use_smooth = True
    if mat: c.materials.append(mat)
    return link(bpy.data.objects.new(name, c))

def cyl(name, a, b, r, mat, res=24):
    return tube(name, [a, b], r, mat, res=max(4, res // 4))

def bolt(c, axis, r, mat):
    a = Vector(axis).normalized(); c = Vector(c)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=r, radius2=r, depth=r*1.2)
    m = bpy.data.meshes.new('bolt'); bm.to_mesh(m); bm.free(); m.materials.append(mat)
    o = link(bpy.data.objects.new('bolt', m)); o.location = c + a*r*0.6
    o.rotation_euler = a.to_track_quat('Z', 'Y').to_euler(); o.rotation_euler.rotate_axis('Z', random.random()*3)
    b = o.modifiers.new('b', 'BEVEL'); b.width = r*0.12; b.segments = 2
    return o

def needles(name, base, direction, length, width, mat, rng, sides=3):
    """Frost crystals: thin tapered pyramids. base,direction (N,3); length,width (N,)"""
    n = len(base); d = direction / np.linalg.norm(direction, axis=1, keepdims=True)
    h = rng.normal(size=(n, 3)); u = np.cross(d, h); u /= np.linalg.norm(u, axis=1, keepdims=True)
    w = np.cross(d, u); V = np.zeros((n, sides + 1, 3)); flat = rng.uniform(0.25, 1.0, n)[:, None]
    for i in range(sides):
        t = 2*math.pi*i/sides
        V[:, i] = base + (u*math.cos(t) + w*math.sin(t)*flat) * width[:, None]
    V[:, sides] = base + d*length[:, None]
    F = np.array([[i, (i+1) % sides, sides] for i in range(sides)])
    F = (F[None] + (np.arange(n)*(sides+1))[:, None, None]).reshape(-1, 3)
    return np_mesh(name, V.reshape(-1, 3), F, mat)

def surface_points(objs, density, rng, normal_filter=None, cap=400000):
    """Random points + normals on evaluated meshes; density per m2."""
    P, N = [], []; dg = bpy.context.evaluated_depsgraph_get()
    for o in objs:
        e = o.evaluated_get(dg); m = e.to_mesh(); m.calc_loop_triangles()
        nt = len(m.loop_triangles)
        if not nt: e.to_mesh_clear(); continue
        co = np.empty(len(m.vertices)*3, np.float32); m.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
        M = np.array(o.matrix_world); co = co @ M[:3, :3].T + M[:3, 3]
        t = np.empty(nt*3, np.int32); m.loop_triangles.foreach_get('vertices', t); t = t.reshape(-1, 3)
        a, b, c = co[t[:, 0]], co[t[:, 1]], co[t[:, 2]]; cr = np.cross(b-a, c-a)
        ar = np.linalg.norm(cr, axis=1)/2; n = cr/np.maximum(ar[:, None]*2, 1e-12)
        if normal_filter is not None: ar = ar*normal_filter(n, (a+b+c)/3)
        k = min(int(ar.sum()*density), cap)
        if k > 0:
            i = rng.choice(nt, k, p=ar/ar.sum()); r1, r2 = np.sqrt(rng.random(k)), rng.random(k)
            P.append(a[i]*(1-r1)[:, None] + b[i]*(r1*(1-r2))[:, None] + c[i]*(r1*r2)[:, None]); N.append(n[i])
        e.to_mesh_clear()
    return (np.concatenate(P), np.concatenate(N)) if P else (np.zeros((0, 3)), np.zeros((0, 3)))

# ---------- materials ----------
class M:
    """Small node helper around one Principled BSDF."""
    def __init__(s, name, **kw):
        s.m = bpy.data.materials.new(name); s.m.use_nodes = True
        s.t = s.m.node_tree; s.n = s.t.nodes; s.l = s.t.links
        s.b = next(x for x in s.n if x.type == 'BSDF_PRINCIPLED')
        s.out = next(x for x in s.n if x.type == 'OUTPUT_MATERIAL')
        for k, v in kw.items(): s.b.inputs[k.replace('_', ' ')].default_value = (*v, 1) if isinstance(v, tuple) and len(v) == 3 else v
        s.co = s.n.new('ShaderNodeTexCoord').outputs['Object']
    def noise(s, scale, detail=6, rough=0.55, stretch=None, dist=0.0):
        t = s.n.new('ShaderNodeTexNoise'); t.inputs['Scale'].default_value = scale
        t.inputs['Detail'].default_value = detail; t.inputs['Roughness'].default_value = rough
        t.inputs['Distortion'].default_value = dist; src = s.co
        if stretch:
            mp = s.n.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = stretch
            s.l.new(src, mp.inputs[0]); src = mp.outputs[0]
        s.l.new(src, t.inputs['Vector']); return t.outputs[0]
    def ramp(s, fac, stops):
        r = s.n.new('ShaderNodeValToRGB'); e = r.color_ramp.elements
        while len(e) < len(stops): e.new(0.5)
        for x, (p, c) in zip(e, stops):
            x.position = p; x.color = (c, c, c, 1) if not isinstance(c, tuple) else (*c, 1)
        s.l.new(fac, r.inputs[0]); return r.outputs[0]
    def bump(s, h, strength=0.3, dist=0.001, prev=None):
        b = s.n.new('ShaderNodeBump'); b.inputs['Strength'].default_value = strength; b.inputs['Distance'].default_value = dist
        s.l.new(h, b.inputs['Height'])
        if prev is not None: s.l.new(prev, b.inputs['Normal'])
        return b.outputs[0]
    def set(s, name, sock): s.l.new(sock, s.b.inputs[name]); return s

def mats():
    d = {}
    m = M('alu', Metallic=1.0, Base_Color=(0.55, 0.56, 0.58), Roughness=0.38)
    g = m.noise(35, 8, .65); m.set('Base Color', m.ramp(g, [(.3, (.16, .155, .15)), (.55, (.42, .43, .44)), (.75, (.62, .63, .65))]))
    m.set('Roughness', m.ramp(m.noise(90, 6, .6), [(.3, .28), (.7, .6)]))
    m.set('Normal', m.bump(m.noise(600, 4, .6, (1, .15, 1)), .25, .0006, m.bump(m.noise(60, 5), .2, .001))); d['alu'] = m.m
    m = M('steel', Metallic=1.0, Roughness=.45)
    m.set('Base Color', m.ramp(m.noise(28, 8, .7), [(.3, (.07, .05, .04)), (.5, (.2, .19, .18)), (.72, (.4, .4, .41))]))
    m.set('Roughness', m.ramp(m.noise(70, 5), [(.3, .3), (.7, .7)])); m.set('Normal', m.bump(m.noise(220, 6), .35, .0008)); d['steel'] = m.m
    m = M('carbon', Metallic=.25, Roughness=.5)
    m.set('Base Color', m.ramp(m.noise(260, 6, .7), [(.3, (.012, .012, .013)), (.7, (.05, .05, .053))]))
    m.set('Roughness', m.ramp(m.noise(140, 6, .6, (6, .3, 1)), [(.35, .26), (.65, .62)]))
    m.set('Normal', m.bump(m.noise(900, 3, .7), .35, .0006, m.bump(m.noise(120, 4, .6, (5, .25, 1)), .5, .001))); d['carbon'] = m.m
    m = M('copper', Metallic=1.0, Roughness=.35)
    m.set('Base Color', m.ramp(m.noise(120, 6, .65, (.15, 1, 1)), [(.35, (.10, .045, .025)), (.5, (.36, .15, .08)), (.7, (.72, .36, .22))]))
    m.set('Normal', m.bump(m.noise(700, 4, .6, (.05, 1, 1)), .3, .0004)); d['copper'] = m.m
    m = M('paint', Base_Color=(.05, .055, .065), Roughness=.32, Coat_Weight=.4)
    m.set('Roughness', m.ramp(m.noise(60, 8, .65), [(.3, .22), (.7, .6)])); d['paint'] = m.m
    m = M('rubber', Base_Color=(.018, .018, .018), Roughness=.75); d['rubber'] = m.m
    m = M('ceramic', Base_Color=(.16, .06, .035), Roughness=.18, Coat_Weight=.6); d['ceramic'] = m.m
    # ice sleeve: wet clear glaze with cloudy air inside
    m = M('ice', Base_Color=(.90, .95, 1.0), Roughness=.08, IOR=1.31, Transmission_Weight=1.0)
    m.set('Normal', m.bump(m.noise(420, 5, .6), .35, .0006, m.bump(m.noise(110, 4), .5, .002)))
    m.set('Roughness', m.ramp(m.noise(160, 6, .65), [(.4, .04), (.65, .42)]))
    sss = m.n.new('ShaderNodeBsdfTranslucent'); sss.inputs[0].default_value = (.86, .92, .98, 1)
    dif = m.n.new('ShaderNodeBsdfDiffuse'); dif.inputs[0].default_value = (.86, .91, .97, 1)
    a = m.n.new('ShaderNodeMixShader'); m.l.new(sss.outputs[0], a.inputs[1]); m.l.new(dif.outputs[0], a.inputs[2])
    b = m.n.new('ShaderNodeMixShader'); m.l.new(m.ramp(m.noise(210, 8, .7, dist=.6), [(.28, .38), (.58, .97)]), b.inputs[0])
    m.l.new(m.b.outputs[0], b.inputs[1]); m.l.new(a.outputs[0], b.inputs[2]); m.l.new(b.outputs[0], m.out.inputs[0]); d['ice'] = m.m
    # broken chips: clear ice, cloudy core, sharp glints
    m = M('chip', Base_Color=(.93, .97, 1.0), Roughness=.05, IOR=1.31, Transmission_Weight=1.0)
    m.set('Normal', m.bump(m.noise(3.5, 6, .65), .6, .12)); m.set('Roughness', m.ramp(m.noise(2.4, 5), [(.4, .02), (.7, .35)]))
    tr = m.n.new('ShaderNodeBsdfTranslucent'); tr.inputs[0].default_value = (.85, .92, .99, 1); b = m.n.new('ShaderNodeMixShader')
    m.l.new(m.ramp(m.noise(1.7, 7, .7, dist=.8), [(.45, .02), (.70, .75)]), b.inputs[0]); m.l.new(m.b.outputs[0], b.inputs[1]); m.l.new(tr.outputs[0], b.inputs[2]); m.l.new(b.outputs[0], m.out.inputs[0]); d['chip'] = m.m
    m = M('braid', Metallic=1.0, Roughness=.5); m.set('Base Color', m.ramp(m.noise(90, 6, .7), [(.35, (.10, .085, .07)), (.65, (.42, .39, .36))]))
    m.set('Normal', m.bump(m.noise(1500, 2, .5), .6, .0008)); d['braid'] = m.m
    # frost crystals: bright, translucent, faint sparkle
    m = M('frost', Base_Color=(.88, .93, .98), Roughness=.35, Specular_IOR_Level=.6)
    t = m.n.new('ShaderNodeBsdfTranslucent'); t.inputs[0].default_value = (.85, .92, 1, 1)
    x = m.n.new('ShaderNodeMixShader'); x.inputs[0].default_value = .55
    m.l.new(m.b.outputs[0], x.inputs[1]); m.l.new(t.outputs[0], x.inputs[2]); m.l.new(x.outputs[0], m.out.inputs[0]); d['frost'] = m.m
    return d

def emission(name, color, strength):
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; t.nodes.clear()
    e = t.nodes.new('ShaderNodeEmission'); e.inputs[0].default_value = (*color, 1); e.inputs[1].default_value = strength
    o = t.nodes.new('ShaderNodeOutputMaterial'); t.links.new(e.outputs[0], o.inputs[0]); return m

# ---------- pantograph: top of the carbon strips is z=0 at the origin ----------
def pantograph(mt, org=(0, 0, 0), roof=-1.0):
    O = Vector(org); P = lambda x, y, z: O + Vector((x, y, z)); parts = []
    A = parts.append
    for sx in (-.19, .19):
        # carbon with a shallow wear dip, metal carrier, end shoes, horns
        n = 60; ys = np.linspace(-.515, .515, n); V = []; F = []
        for y in ys:
            wear = -.0035*math.exp(-(y/.24)**2) + .0006*noise.noise(Vector((y*40, sx, 0)))
            for dx, dz in ((-.0175, -.022), (-.0175, wear-.003), (-.0145, wear), (.0145, wear), (.0175, wear-.003), (.0175, -.022)):
                V.append(P(sx+dx, y, dz))
        for i in range(n-1):
            for k in range(5): F.append((i*6+k, i*6+k+1, (i+1)*6+k+1, (i+1)*6+k))
        F += [(0, 1, 2, 3), (0, 3, 4, 5), ((n-1)*6+3, (n-1)*6+2, (n-1)*6+1, (n-1)*6), ((n-1)*6+5, (n-1)*6+4, (n-1)*6+3, (n-1)*6)]
        A(np_mesh('carbon', V, F, mt['carbon']))
        A(box('carrier', P(sx, 0, -.030), (.043, 1.06, .016), mt['alu'], .002))
        A(box('carrier_web', P(sx, 0, -.045), (.012, .96, .018), mt['alu'], .0015))
        for s in (-1, 1):
            A(box('shoe', P(sx, s*.535, -.018), (.04, .045, .026), mt['alu'], .004, (s*-.12, 0, 0)))
            A(tube('horn', [P(sx, s*.545, -.02), P(sx, s*.64, -.040), P(sx, s*.74, -.115), P(sx*.96, s*.795, -.235), P(sx*.9, s*.80, -.285)], .0115, mt['alu'], spline='BEZIER'))
            A(cyl('plunger', P(sx, s*.30, -.115), P(sx, s*.30, -.05), .0095, mt['steel']))
            A(cyl('springbox', P(sx, s*.30, -.150), P(sx, s*.30, -.088), .0175, mt['alu']))
            A(box('clamp', P(sx, s*.30, -.050), (.056, .05, .016), mt['alu'], .003))
            for dy in (-.016, .016): A(bolt(P(sx+.028, s*.30+dy, -.050), (1, 0, 0), .0055, mt['steel']))
            for k in range(4): A(bolt(P(sx+.0215, s*(.09+.13*k), -.030), (1, 0, 0), .0045, mt['steel']))
    for s in (-1, 1):
        A(cyl('side', P(-.225, s*.30, -.150), P(.225, s*.30, -.150), .0165, mt['alu']))
        A(tube('braid', [P(.17, s*.24, -.045), P(.13, s*.235, -.105), P(.04, s*.25, -.125), P(.0, s*.27, -.165)], .0048, mt['braid'], spline='BEZIER'))
        A(tube('braid', [P(-.17, s*.24, -.045), P(-.13, s*.23, -.11), P(-.05, s*.25, -.12), P(-.01, s*.27, -.165)], .0048, mt['braid'], spline='BEZIER'))
        A(tube('upper', [P(0, s*.25, -.175), P(-1.12, s*.09, -.56)], .019, mt['alu']))
    A(cyl('apex', P(0, -.36, -.175), P(0, .36, -.175), .021, mt['alu']))
    A(cyl('knee', P(-1.12, -.17, -.56), P(-1.12, .17, -.56), .035, mt['steel']))
    A(tube('lower', [P(-1.12, 0, -.56), P(.12, 0, roof+.20)], .036, mt['alu']))
    A(tube('rod', [P(-1.0, .06, -.60), P(.30, .06, roof+.17)], .012, mt['steel']))
    A(box('base', P(.1, 0, roof+.16), (.9, .55, .05), mt['steel'], .006))
    for x in (-.28, .48):
        for s in (-1, 1):
            for k in range(5): A(cyl('ins', P(x, s*.24, roof+.015+k*.026), P(x, s*.24, roof+.027+k*.026), .052 if k % 2 else .04, mt['ceramic']))
    return parts

# ---------- grooved contact wire ----------
def contact_wire(mt, x0, x1, y=0.0, z=0.0, r=.0072):
    pr = []
    for i in range(40):
        a = 2*math.pi*i/40; rr = r
        dy, dz = math.cos(a), math.sin(a)
        if .42 < dz < .62: rr = r*.78
        zz = dz*rr
        pr.append((dy*rr, max(zz, -r*.90)))
    n = max(2, int((x1-x0)/.02)); xs = np.linspace(x0, x1, n); V = [(x, y+a, z+r*.90+b) for x in xs for a, b in pr]
    k = len(pr); F = [(i*k+j, i*k+(j+1) % k, (i+1)*k+(j+1) % k, (i+1)*k+j) for i in range(n-1) for j in range(k)]
    return np_mesh('wire', V, F, mt['copper'], smooth=True)
