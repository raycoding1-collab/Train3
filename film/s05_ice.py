"""Shot 5: the carbon strip breaks the ice off the wire. Hero frame."""
import sys, os, math, random; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np
from mathutils import Vector, noise
from lib import *
a = sys.argv[sys.argv.index('--')+1:]; out = a[0]; W, H, S = map(int, a[1:4])
rng = np.random.default_rng(5); random.seed(5)
sc = reset(W, H, S, .03); mt = mats()
WY = .06                                    # stagger of the wire at this point
pantograph(mt, (0, 0, 0)); pans = [o for o in sc.objects if o.type in ('MESH', 'CURVE')]
contact_wire(mt, -6, 9, WY, 0)

# --- ice sleeve ahead of the leading strip, ragged broken edge, leftovers on top behind it
R = .0072; cz = R*.9
def thick(x, t):
    n = noise.noise(Vector((x*28, math.cos(t)*1.1, math.sin(t)*1.1+4)))
    f = noise.noise(Vector((x*95, math.cos(t)*2.5, math.sin(t)*2.5)))
    drip = max(0, -math.sin(t))**2 * max(0, noise.noise(Vector((x*19, 7, 1)))+.15)*.011
    return .0042 + .0030*n + .0011*f + drip
xs = np.arange(.17, 5.0, .0022); nt = 44; V = []; F = []; keep = []
for i, x in enumerate(xs):
    for j in range(nt):
        t = 2*math.pi*j/nt; r = R + max(.0006, thick(x, t)); V.append((x, WY+math.cos(t)*r, cz+math.sin(t)*r))
def alive(x, t):
    edge = .232 + .045*noise.noise(Vector((math.cos(t)*1.6, math.sin(t)*1.6, 2.2))) + .012*noise.noise(Vector((math.cos(t)*6, math.sin(t)*6, 9)))
    if x < edge: return False
    crack = abs(noise.noise(Vector((x*30+math.cos(t)*.9, math.sin(t)*.9, 31))))
    return not (x < .42 and crack < .05*(.42-x)/.2)
for i in range(len(xs)-1):
    for j in range(nt):
        if alive(xs[i], 2*math.pi*j/nt):
            k = (j+1) % nt; F.append((i*nt+j, i*nt+k, (i+1)*nt+k, (i+1)*nt+j))
sl = np_mesh('sleeve', V, F, mt['ice'], True)
so = sl.modifiers.new('s', 'SOLIDIFY'); so.thickness = .0034; so.offset = -1
# residual ice on the upper side of the scraped wire
V = []; F = []; xb = np.arange(-2.5, .17, .003)
for x in xb:
    for j in range(16):
        t = math.radians(35 + 110*j/15); V.append((x, WY+math.cos(t)*(R+.0016), cz+math.sin(t)*(R+.0010+.002*abs(noise.noise(Vector((x*60, t*2, 5)))))))
for i in range(len(xb)-1):
    for j in range(15):
        if noise.noise(Vector((xb[i]*17, j*.22, 12))) > .16: F.append((i*16+j, i*16+j+1, (i+1)*16+j+1, (i+1)*16+j))
r2 = np_mesh('residual', V, F, mt['ice'], True); so = r2.modifiers.new('s', 'SOLIDIFY'); so.thickness = .0014

# --- hoarfrost feathers on the sleeve, grown into the wind (-Y, slightly up)
P, N = surface_points([sl], 1500000, rng, lambda n, c: np.clip(.35 + n @ np.array([.1, -.8, .45]), .10, 1)*(c[:, 0] > .24)*(c[:, 0] < 2.6), 130000)
wind = np.array([.05, -.8, .25]); D = N*.8 + wind*.9 + rng.normal(size=P.shape)*.35
clump = np.array([noise.noise(Vector((p[0]*70, p[1]*70, p[2]*70))) for p in P]); L = (.0022 + .0075*np.clip(clump+.45, 0, 1)*rng.random(len(P)))
needles('hoar', P, D, L, .00022+.0006*rng.random(len(P)), mt['frost'], rng)
# rime on every windward face of the pantograph
P, N = surface_points(pans, 420000, rng, lambda n, c: np.clip(n[:, 0]*1.1-.15, 0, 1)*(c[:, 2] < -.006) + .10*np.clip(n[:, 2], 0, 1)*(c[:, 2] < -.02), 230000)
c = np.array([noise.noise(Vector(p*26)) for p in P]); k = rng.random(len(c)) < np.clip(.55 + c*1.5, .12, 1); P, N, c = P[k], N[k], c[k]
needles('rime', P, N + np.array([.6, 0, .1]) + rng.normal(size=P.shape)*.45, (.0007+.0030*np.clip(c+.25, 0, 1))*rng.uniform(.4, 1.3, len(P)), .0005+.0008*rng.random(len(P)), mt['frost'], rng)

# --- broken ice. Pieces of the sleeve, thrown by the strip. World-static wire, train at ~22 m/s
def shard(i):
    """A piece of the broken sleeve: curved shell with a ragged outline (big) or a crumbled lump (small)."""
    sd = i*7.3; bm = bmesh.new()
    if i % 3 == 0:
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1)
        for v in bm.verts: v.co *= 1 + .75*noise.noise(v.co*1.3 + Vector((sd, 0, 0))) + .3*noise.noise(v.co*3.1 + Vector((0, sd, 0)))
        for v in bm.verts: v.co.x *= 1.25; v.co.z *= .75
    else:
        n = 22; rings = 5; span = random.uniform(.55, 1.15); ln = random.uniform(.8, 1.7); ro, ri = 1.45, .85
        def pt(u, t, r): return Vector((u, math.sin(t)*r, math.cos(t)*r - 1.1))
        L = []
        for side in (1, 0):
            rows = []
            for q in range(1, rings+1):
                row = []
                for k in range(n):
                    g = 2*math.pi*k/n; e = (1 + .55*noise.noise(Vector((math.cos(g)*1.7+sd, math.sin(g)*1.7, 3))) + .22*noise.noise(Vector((math.cos(g)*5+sd, math.sin(g)*5, 8))))*q/rings
                    u, t = math.cos(g)*e*ln, math.sin(g)*e*span
                    r = (ro + .28*noise.noise(Vector((u*2.2+sd, t*2.2, 1))) + .10*noise.noise(Vector((u*7+sd, t*7, 1)))) if side else ri + .05*noise.noise(Vector((u*4, t*4, sd)))
                    row.append(bm.verts.new(pt(u*(1 if side else .93), t*(1 if side else .93), r)))
                rows.append(row)
            c = bm.verts.new(pt(0, 0, ro if side else ri))
            for k in range(n): bm.faces.new((c, rows[0][k], rows[0][(k+1) % n]))
            for q in range(rings-1):
                for k in range(n): bm.faces.new((rows[q][k], rows[q+1][k], rows[q+1][(k+1) % n], rows[q][(k+1) % n]))
            L.append(rows[-1])
        for k in range(n): bm.faces.new((L[0][k], L[1][k], L[1][(k+1) % n], L[0][(k+1) % n]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    m = bpy.data.meshes.new('shard'); bm.to_mesh(m); bm.free(); m.materials.append(mt['chip']); return m
lib = [shard(i) for i in range(45)]; big = []
C = np.array([.20, WY, .002]); n = 900
for i in range(n):
    age = rng.random()**1.5*.020                                   # seconds since it broke off
    sz = min(.0009*(1+rng.pareto(1.45)), .0078)
    v = np.array([rng.normal(13, 8), rng.normal(0, 6.0), rng.normal(1.5, 5.5)])*(1.1-.35*sz/.0078)
    p = C + np.array([rng.normal(.02, .015), rng.normal(0, .008), rng.normal(.0, .008)]) + v*age - np.array([0, 0, 4.9*age**2])
    if p[0] < .205 and abs(p[2]) < .05: continue
    o = link(bpy.data.objects.new('ice', lib[i % len(lib)])); o.location = p; o.scale = [sz*rng.uniform(.7, 1.3) for _ in range(3)]
    o.rotation_euler = rng.uniform(0, 6.28, 3)
    if sz > .003: big.append(o)
bpy.context.view_layer.update()
P, N = surface_points(big, 1500000, rng, None, 700)
needles('chipfrost', P, N + rng.normal(size=P.shape)*.5, rng.uniform(.0004, .0022, len(P)), rng.uniform(.0002, .0005, len(P)), mt['frost'], rng)
# powder: thousands of sub-millimetre grains, densest at the contact
n = 26000; age = rng.random(n)**1.8*.026
v = np.stack([rng.normal(9, 8, n), rng.normal(0, 6, n), rng.normal(1, 5.5, n)], 1)*rng.uniform(.3, 1.1, (n, 1))
p = C + rng.normal(size=(n, 3))*[.016, .007, .007] + v*age[:, None]
sw = np.stack([np.array(noise.noise_vector(Vector(q*22))) for q in p]); p += sw*.012*(age/.02)[:, None]
p = p[~((p[:, 0] < .205) & (np.abs(p[:, 2]) < .03))]
needles('powder', p, rng.normal(size=p.shape), .0003+.0011*rng.random(len(p))**2.5, .00016+.0005*rng.random(len(p))**2.5, mt['frost'], rng)
# ambient frost drifting in the air between camera and train
n = 1800; q = np.stack([rng.uniform(-3, 3, n), rng.uniform(-2.2, 6, n), rng.uniform(-.9, .9, n)], 1)
needles('drift', q, rng.normal(size=q.shape), rng.uniform(.0006, .0018, n), rng.uniform(.0003, .0008, n), mt['frost'], rng)

# --- the arc: a compact ragged plasma between wire and strip, just behind the leading edge
V, F = [], []; ax = .186; seg, ring = 40, 14
for i in range(seg):
    s = i/(seg-1); x = ax + .010 - .040*s; r = .0048*math.sin(math.pi*min(1, s*1.02+.03))**.6*(1+.55*noise.noise(Vector((s*9, 3, 1))))
    cy = WY + .004*noise.noise(Vector((s*6, 8, 2))) - .010; z = .0025 + .006*s + .003*noise.noise(Vector((s*7, 1, 5)))
    for j in range(ring): t = 2*math.pi*j/ring; rr = r*(1+.5*noise.noise(Vector((s*14, math.cos(t)*2, math.sin(t)*2)))); V.append((x, cy+math.cos(t)*rr*1.2, z+math.sin(t)*rr))
for i in range(seg-1):
    for j in range(ring): k = (j+1) % ring; F.append((i*ring+j, i*ring+k, (i+1)*ring+k, (i+1)*ring+j))
np_mesh('arc', V, F, emission('arc', (.55, .74, 1.0), 2600), True)
light('POINT', (ax-.005, WY-.022, .012), 9.0, (.50, .70, 1.0), .006)
light('POINT', (ax+.034, WY-.012, .030), 4.0, (.50, .72, 1.0), .004)
for i in range(46):                                                # molten copper/carbon sparks
    v = np.array([rng.normal(-6, 7), rng.normal(-1, 5), rng.normal(-2, 5)]); t = rng.random()**1.3*.016; p0 = np.array([ax, WY-.01, .0]) + v*t; p1 = p0 + v*rng.uniform(.0004, .0014)
    tube('spark', [p0, p1], rng.uniform(.00012, .00035), emission('sp', (1, rng.uniform(.38, .7), rng.uniform(.12, .35)), rng.uniform(60, 420)), 2)

# --- set behind: frosted dropper + clamp, messenger wire, cantilever and mast lost in fog
def frosted(o, dens, L):
    P, N = surface_points(o, dens, rng, lambda n, c: np.clip(.3 - n[:, 1], .05, 1), 60000)
    needles('fr', P, N + np.array([0, -.7, .2]) + rng.normal(size=P.shape)*.4, L*rng.uniform(.3, 1.2, len(P)), L*.10*np.ones(len(P)), mt['frost'], rng)
dr = [cyl('dropper', (.86, WY, .012), (.86, WY, 1.2), .0026, mt['copper']), box('clamp', (.86, WY, .012), (.030, .020, .030), mt['copper'], .003)]
frosted(dr, 700000, .008)
far = [tube('messenger', [(x, WY+4.6, 1.05+.012*(x*.35)**2) for x in np.linspace(-14, 14, 60)], .007, mt['copper']),
       tube('wire2', [(-14, 4.75, .02), (14, 4.55, .02)], .010, mt['frost']),
       box('mast', (-8.6, 4.2, -1), (.20, .20, 9), mt['steel'], .01),
       tube('cant1', [(-8.6, 4.1, .9), (-8.6, 1.4, .25)], .030, mt['alu']), tube('cant2', [(-8.6, 4.1, -.15), (-8.6, 1.3, .98)], .026, mt['alu'])]
frosted(far[2:], 9000, .03)
box('roof', (-3, 0, -1.12), (14, 2.7, .2), mt['paint'], .06)

# --- light: arc is the key; moon and lit fog behind; world is a soft fog gradient so silhouettes read
nt = sc.world.node_tree; bg = nt.nodes['Background']; bg.inputs[1].default_value = 1.0
tc = nt.nodes.new('ShaderNodeTexCoord'); dt = nt.nodes.new('ShaderNodeVectorMath'); dt.operation = 'DOT_PRODUCT'
g = Vector((-.80, .59, .03)).normalized(); dt.inputs[1].default_value = g; nt.links.new(tc.outputs['Generated'], dt.inputs[0])
rp = nt.nodes.new('ShaderNodeValToRGB'); e = rp.color_ramp.elements; e[0].position = .80; e[0].color = (.0008, .0013, .0026, 1); e[1].position = 1.0; e[1].color = (.020, .034, .062, 1)
m_ = e.new(.965); m_.color = (.0042, .0072, .0140, 1); nt.links.new(dt.outputs['Value'], rp.inputs[0]); nt.links.new(rp.outputs[0], bg.inputs[0])
light('SUN', (0, 0, 5), .9, (.62, .76, 1.0), .03, target=(2.2, -1.2, 3.6))
light('AREA', (1.3, 2.0, 1.3), 24, (.50, .68, 1.0), 1.4, target=(.7, 0, 0))     # arc light returned by fog, rims the iced wire
light('AREA', (-3.5, 3.5, .9), 9, (.5, .68, 1.0), 2.0, target=(.1, 0, 0))
light('AREA', (2.6, -.9, 1.5), 9.0, (.55, .7, 1.0), 2.0, target=(.3, 0, 0))
camera((2.45, -2.05, .62), (.225, .035, -.034), 135, 5.6, (.225, WY-.01, 0), .012)
sc.cycles.max_bounces = 12
sc.render.filepath = out; bpy.ops.render.render(write_still=True)
