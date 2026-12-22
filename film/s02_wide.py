"""Shot 2: the widest frame. A small storm of arc light crawls through freezing fog in the dark."""
import sys, os, math, random; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *; from plants import *; from track import *; from train import *
a = sys.argv[sys.argv.index('--')+1:]; out = a[0]; W, H, SPP = map(int, a[1:4]); rng = np.random.default_rng(2); random.seed(2)
sc = reset(W, H, SPP, .03); mt = mats(); HERE = os.path.dirname(os.path.abspath(__file__)); TX = float(os.environ.get('TX', -38))
dem = np.load(os.path.join(HERE, 'dem_lgv_est.npy')); 
def relief(x, y):
    u = np.clip(330+x/12.5, 1, 760); v = np.clip(400-y/12.5, 1, 760); i, j = np.floor(u).astype(int), np.floor(v).astype(int); f, g = u-i, v-j
    h = dem[j, i]*(1-f)*(1-g)+dem[j, i+1]*f*(1-g)+dem[j+1, i]*(1-f)*g+dem[j+1, i+1]*f*g; return h-dem[400, 330]
def ground(x, y):
    """Cutting on the camera side, open field falling away beyond, real relief for the large shape."""
    d = y-x**2/(2*R); n = np.array([noise.fractal(Vector((p*.035, q*.035, 0)), 1.0, 2.0, 5) for p, q in zip(np.ravel(x), np.ravel(y))]).reshape(np.shape(x))
    cut = np.interp(d, [-60, -27, -8.2, 8.2, 16, 40, 400], [11.0, 9.6, -1.25, -1.25, .4, 1.4, 3.]); w = np.clip((np.abs(d)-7.5)/14, 0, 1)
    return cut+w*(n*.55)+np.clip((np.abs(d)-40)/160, 0, 1)*relief(x, y)*.55
def grid(name, x0, x1, y0, y1, step, mat, cond=None):
    X, Y = np.meshgrid(np.arange(x0, x1+step, step), np.arange(y0, y1+step, step), indexing='ij'); Z = ground(X, Y); n, k = X.shape; i, j = np.meshgrid(np.arange(n-1), np.arange(k-1), indexing='ij')
    F = np.stack([i*k+j, (i+1)*k+j, (i+1)*k+j+1, i*k+j+1], 2).reshape(-1, 4); return np_mesh(name, np.stack([X, Y, Z], 2).reshape(-1, 3), F, mat, True)
gm = M('soil', Roughness=.95); gm.set('Base Color', gm.ramp(gm.noise(1.1, 10, .75), [(.36, (.07, .062, .05)), (.60, (.42, .47, .54))])); gm.set('Normal', gm.bump(gm.noise(7, 9, .75), .9, .06))
grid('far', -140, 420, -90, 330, 5, gm.m); 
CAM = np.array([-46., -19.5]); cz = float(ground(CAM[:1], CAM[1:])[0])+1.9
track(mt, -140, 420, rng); catenary(mt, -140, 400, 54, 12, detail=False, wire_r=.011, ice=True)
# --- plants
bark = M('twig', Roughness=.85); at = bark.n.new('ShaderNodeAttribute'); at.attribute_name = 'rad'; bark.set('Base Color', bark.ramp(at.outputs[2], [(.010, (.66, .72, .80)), (.06, (.09, .08, .075))]))
def rad(o):
    # radius per vertex ring: thick wood stays dark, fine twigs are white with frost
    v = np.empty(len(o.data.vertices)*3, np.float32); o.data.vertices.foreach_get('co', v); v = v.reshape(-1, 4, 3); r = np.linalg.norm(v-v.mean(1, keepdims=True), axis=2).mean(1); at_ = o.data.attributes.new('rad', 'FLOAT', 'POINT'); at_.data.foreach_set('value', np.repeat(r, 4).astype(np.float32)); return o
T = [rad(tree(f't{i}', bark.m, 30+i, h, st, sp)) for i, (h, st, sp) in enumerate(((16, 1, .5), (13, 1, .62), (17, 2, .45), (11, 3, .6), (14, 1, .55)))]; B = [rad(tree(f'b{i}', bark.m, 60+i, h, 7, .7, 3)) for i, h in enumerate((3.2, 4.4, 2.6))]
def put(src, n, box_, cond, **k):
    p = np.column_stack([rng.uniform(box_[0], box_[1], n), rng.uniform(box_[2], box_[3], n)]); d = p[:, 1]-p[:, 0]**2/(2*R); c = np.array([noise.noise(Vector((q[0]*.03, q[1]*.03, 4))) for q in p]); p = p[cond(p, d, c)]; scatter(src, np.column_stack([p, ground(p[:, 0], p[:, 1])-.05]), rng, **k); return len(p)
nt_ = put(T, 700, (-90, 400, 15, 190), lambda p, d, c: (d > 21) & (c > .10+.0*d) & (np.hypot(*(p-CAM).T) > 48), smin=.65, smax=1.25)
nt_ += put(T, 60, (90, 400, -70, -20), lambda p, d, c: (d < -24) & (c > -.1), smin=.6, smax=1.1)
put(B, 520, (-90, 330, -34, 90), lambda p, d, c: (np.abs(d) > 12.5) & (c > .02) & (np.hypot(*(p-CAM).T) > 26), smin=.5, smax=1.2)
gr = M('grass', Roughness=.8); gr.set('Base Color', gr.ramp(gr.noise(30, 4), [(.35, (.30, .29, .25)), (.62, (.68, .74, .82))])); G = [tuft(f'g{i}', gr.m, 80+i, 60, .42, .20, .6) for i in range(7)]
put(G, 17000, (-46, 10, -36, -7), lambda p, d, c: (np.abs(d) > 7.8) & (np.hypot(*(p-CAM).T) > 1.1), smin=.6, smax=1.5, tilt=.25); put(G, 9000, (10, 130, -30, 40), lambda p, d, c: np.abs(d) > 7.8, smin=.9, smax=2.0, tilt=.2)
st = M('stem', Base_Color=(.20, .16, .115), Roughness=.8).m; U = [umbel(f'u{i}', st, mt['frost'], 90+i, h) for i, h in enumerate((1.5, 1.25, 1.7, 1.4))]
fwd = np.array([.947, .32]); rt = np.array([.32, -.947]); fg = [(2.3, -.95), (2.9, -.55), (3.6, -1.45), (3.1, 1.25), (4.4, 1.75), (5.2, -1.1), (6.0, 2.6), (7.2, -2.9), (6.6, .3), (8.4, 1.4)]
pf = np.array([CAM+fwd*f+rt*s for f, s in fg]); scatter(U, np.column_stack([pf, ground(pf[:, 0], pf[:, 1])-.03]), rng, .85, 1.2, .10)
# --- train coming round the curve toward camera on the near track, tip at world x = TX, running -X
P0 = set(sc.objects); power_car(mt, os.path.dirname(out)+'/maps', .25); trailers(mt, 8); e = bpy.data.objects.new('train', None); sc.collection.objects.link(e)
x_tip = 52.+TX; c, an = path(x_tip+10, T1)
for o in set(sc.objects)-P0-{e}: o.parent = e
ct, _ = path(x_tip, T1); e.location = (ct[0], ct[1], 0); e.rotation_euler = (0, 0, math.pi+float(an))
Mw = lambda v: Vector(e.location)+Vector((-(v[0]*math.cos(an)-v[1]*math.sin(an)), -(v[0]*math.sin(an)+v[1]*math.cos(an)), v[2]))
# --- light. Arc at the pantograph; its fog glow is the picture. Headlights as two beams.
arc = Mw((-18.3, .08, 5.12)); L = light('POINT', arc, 34000, (.50, .70, 1.0), .05); L.data.use_custom_distance = False
bpy.ops.mesh.primitive_uv_sphere_add(radius=.07, location=arc); bpy.context.object.visible_shadow = False; bpy.context.object.data.materials.append(emission('arc', (.6, .78, 1.), 9000))
for s in (-1, 1): h = Mw((.35, s*.86, 1.32)); light('SPOT', h, 9000, (1, .93, .80), .06, target=Mw((60, s*1.2, .4)), spot_size=math.radians(17), spot_blend=.7)
nt = sc.world.node_tree; nt.nodes['Background'].inputs[0].default_value = (.15, .23, .40, 1); nt.nodes['Background'].inputs[1].default_value = .030; light('SUN', (0, 0, 50), .06, (.62, .76, 1.), .02, target=(-60, -80, 0))
# --- freezing fog: thicker near the ground, slow banks
fm = bpy.data.materials.new('fog'); fm.use_nodes = True; t = fm.node_tree; t.nodes.clear(); v = t.nodes.new('ShaderNodeVolumePrincipled'); o_ = t.nodes.new('ShaderNodeOutputMaterial'); t.links.new(v.outputs[0], o_.inputs['Volume']); v.inputs['Color'].default_value = (.93, .96, 1, 1); v.inputs['Anisotropy'].default_value = .55; v.inputs['Density'].default_value = float(os.environ.get('FOG', .0065))
f = box('fog', (140, 110, 19), (620, 460, 44), fm, 0); f.modifiers.clear()
sc.cycles.volume_bounces = 1; sc.cycles.max_bounces = 5
camera((*CAM, cz), (CAM[0]+80, CAM[1]+60-9, cz-3.6), 35, 5.6, (*pf[4], cz)) if os.environ.get('FGFOCUS') else camera((*CAM, cz), (CAM[0]+80, CAM[1]+27, cz-.6), 35, 4.0, tuple(Mw((0, 0, 2))))
print('trees', nt_, 'cam z', cz, 'dist', (Mw((0, 0, 2))-Vector((*CAM, cz))).length); sc.render.filepath = out; bpy.ops.render.render(write_still=True)
