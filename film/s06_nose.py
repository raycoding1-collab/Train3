"""Shot 6: first light. Full nose, sharp, caked in rime after the night's work."""
import sys, os, math, random; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *; from plants import *; from track import *; from train import *
a = sys.argv[sys.argv.index('--')+1:]; out = a[0]; W, H, SPP = map(int, a[1:4]); rng = np.random.default_rng(6); random.seed(6); D = float(os.environ.get('DETAIL', .6))
sc = reset(W, H, SPP, .03); mt = mats()
# train on track T1 heading +X, tip at x=0
P0 = set(sc.objects); power_car(mt, os.path.dirname(out)+'/maps', D, frost=1.0, on=.09); trailers(mt, 3); e = bpy.data.objects.new('train', None); sc.collection.objects.link(e)
hullo = [o for o in sc.objects if o.name.startswith('nose')]
for o in set(sc.objects)-P0-{e}: o.parent = e
e.location = (0, T1, 0); bpy.context.view_layer.update()
track(mt, -90, 30, rng, near=((-10, 4, int(3000*min(1, D/.6)), -3.6, 3.6), (-26, 3, int(1500*min(1, D/.6)), -6.6, -3.6))); catenary(mt, -250, 160, 54, -8.5, detail=True, ice=False)
# rime feathers on the leading surfaces, growing into the wind
P, N = surface_points(hullo, 60000, rng, lambda n, c: np.clip(n[:, 0]*1.35-.22, 0, 1)**1.3*(c[:, 0] > -3.4), int(420000*D/.6)); c = np.array([noise.noise(Vector(p*6))+.5*noise.noise(Vector(p*19)) for p in P])
ws = (P[:, 0] < -2.05) & (np.abs(P[:, 1]-T1) < .80) & (P[:, 2] > 2.0); lampz = (P[:, 0] < -.68) & (P[:, 0] > -1.75) & (P[:, 2] > 1.16) & (P[:, 2] < 1.60) & (np.abs(P[:, 1]-T1) > .55)
k = (rng.random(len(P)) < np.clip(.34+c*1.1+.35*N[:, 0], 0, 1)) & ~(ws & (rng.random(len(P)) < .97)) & ~(lampz & (rng.random(len(P)) < .93)); P, N, c = P[k], N[k], c[k]
needles('rime', P, N*.8+np.array([.9, 0, .05])+rng.normal(size=P.shape)*.35, (.0025+.012*np.clip(c+.3, 0, 1))*rng.uniform(.35, 1.2, len(P)), .0011+.0016*rng.random(len(P)), mt['frost'], rng)
# ground, frosted grass, shrubs, tree line
def gz(x, y): d = np.abs(np.asarray(y)); return np.interp(d, [0, 7.2, 9, 14, 40, 200], [-1.3, -1.12, -1.2, -.7, .3, 2.5])+np.array([noise.fractal(Vector((p*.08, q*.08, 3)), 1., 2., 5) for p, q in zip(np.ravel(x), np.ravel(y))]).reshape(np.shape(x))*np.clip((d-7)/8, 0, 1)*.35
gm = M('soil', Roughness=.95); gm.set('Base Color', gm.ramp(gm.noise(1.3, 10, .75), [(.36, (.10, .09, .072)), (.60, (.50, .54, .60))])); gm.set('Normal', gm.bump(gm.noise(9, 9, .75), .9, .05))
X, Y = np.meshgrid(np.arange(-260, 40, 1.5), np.arange(-60, 150, 1.5), indexing='ij'); n, m = X.shape; i, j = np.meshgrid(np.arange(n-1), np.arange(m-1), indexing='ij'); np_mesh('ground', np.stack([X, Y, gz(X, Y)], 2).reshape(-1, 3), np.stack([i*m+j, (i+1)*m+j, (i+1)*m+j+1, i*m+j+1], 2).reshape(-1, 4), gm.m, True)
bark = M('twig', Roughness=.85); at = bark.n.new('ShaderNodeAttribute'); at.attribute_name = 'rad'; bark.set('Base Color', bark.ramp(at.outputs[2], [(.010, (.66, .71, .78)), (.06, (.10, .088, .08))]))
def rad(o):
    v = np.empty(len(o.data.vertices)*3, np.float32); o.data.vertices.foreach_get('co', v); v = v.reshape(-1, 4, 3); r = np.linalg.norm(v-v.mean(1, keepdims=True), axis=2).mean(1); q = o.data.attributes.new('rad', 'FLOAT', 'POINT'); q.data.foreach_set('value', np.repeat(r, 4).astype(np.float32)); return o
T = [rad(tree(f't{i}', bark.m, 130+i, h, s, sp)) for i, (h, s, sp) in enumerate(((15, 1, .5), (12, 1, .62), (17, 2, .45), (10, 3, .6)))]; B = [rad(tree(f'b{i}', bark.m, 160+i, h, 7, .7, 3)) for i, h in enumerate((2.6, 3.6))]
def put(src, n, bx, cond, **kw):
    p = np.column_stack([rng.uniform(bx[0], bx[1], n), rng.uniform(bx[2], bx[3], n)]); c = np.array([noise.noise(Vector((q[0]*.04, q[1]*.04, 7))) for q in p]); p = p[cond(p, c)]; scatter(src, np.column_stack([p, gz(p[:, 0], p[:, 1])-.04]), rng, **kw)
put(T, 260, (-250, -25, 24, 140), lambda p, c: c > -.02, smin=.6, smax=1.2); put(B, 130, (-200, 5, 12, 50), lambda p, c: c > .05, smin=.5, smax=1.1)
gr = M('grass', Roughness=.8); gr.set('Base Color', gr.ramp(gr.noise(30, 4), [(.35, (.34, .31, .25)), (.62, (.70, .75, .82))])); G = [tuft(f'g{i}', gr.m, 180+i, 60, .38, .18, .6) for i in range(6)]; put(G, 9000, (-60, 6, 7.4, 34), lambda p, c: c > -.35, smin=.6, smax=1.5, tilt=.25)
# --- dawn: sun just under/at the horizon behind-left, warm band; cold sky dome above; fog
nt = sc.world.node_tree; bg = nt.nodes['Background']; tc = nt.nodes.new('ShaderNodeTexCoord'); sp = nt.nodes.new('ShaderNodeSeparateXYZ'); nt.links.new(tc.outputs['Generated'], sp.inputs[0])
def ramp(fac, stops):
    r = nt.nodes.new('ShaderNodeValToRGB'); el = r.color_ramp.elements
    while len(el) < len(stops): el.new(.5)
    for x, (p, c) in zip(el, stops): x.position = p; x.color = (*c, 1)
    nt.links.new(fac, r.inputs[0]); return r.outputs[0]
z = nt.nodes.new('ShaderNodeMath'); z.operation = 'MULTIPLY_ADD'; z.inputs[1].default_value = .5; z.inputs[2].default_value = .5; nt.links.new(sp.outputs[2], z.inputs[0])
cool = ramp(z.outputs[0], [(.0, (.03, .035, .045)), (.49, (.20, .235, .30)), (.54, (.27, .33, .44)), (.68, (.17, .235, .37)), (1., (.085, .13, .24))]); warm = ramp(z.outputs[0], [(.0, (.05, .04, .04)), (.495, (1.0, .60, .50)), (.525, (.95, .58, .52)), (.60, (.42, .32, .36)), (.80, (.12, .16, .27))])
dt = nt.nodes.new('ShaderNodeVectorMath'); dt.operation = 'DOT_PRODUCT'; dt.inputs[1].default_value = Vector((.10, .995, 0)); nt.links.new(tc.outputs['Generated'], dt.inputs[0]); mr = nt.nodes.new('ShaderNodeMapRange'); mr.interpolation_type = 'SMOOTHSTEP'; mr.inputs[1].default_value = -.15; mr.inputs[2].default_value = 1.; nt.links.new(dt.outputs['Value'], mr.inputs[0])
mx = nt.nodes.new('ShaderNodeMix'); mx.data_type = 'RGBA'; nt.links.new(mr.outputs[0], mx.inputs[0]); nt.links.new(cool, mx.inputs[6]); nt.links.new(warm, mx.inputs[7]); nt.links.new(mx.outputs[2], bg.inputs[0]); bg.inputs[1].default_value = .80
light('SUN', (0, 0, 40), 13.0, (1.0, .66, .46), .02, target=(-22, -33, 34.6))
fm = bpy.data.materials.new('fog'); fm.use_nodes = True; t = fm.node_tree; t.nodes.clear(); v = t.nodes.new('ShaderNodeVolumePrincipled'); o_ = t.nodes.new('ShaderNodeOutputMaterial'); t.links.new(v.outputs[0], o_.inputs['Volume']); v.inputs['Color'].default_value = (.95, .97, 1, 1); v.inputs['Anisotropy'].default_value = .5; v.inputs['Density'].default_value = float(os.environ.get('FOG', .0045))
f = box('fog', (-110, 45, 14), (330, 220, 34), fm, 0); f.modifiers.clear(); sc.cycles.volume_bounces = 1; sc.cycles.max_bounces = 7; sc.cycles.transmission_bounces = 6
cam = (8.9, T1-4.7, 1.62); camera(cam, (-2.35, T1+.05, 1.78), 62, 8, (-1.2, T1-.75, 1.4), .006)
sc.render.filepath = out; bpy.ops.render.render(write_still=True)
