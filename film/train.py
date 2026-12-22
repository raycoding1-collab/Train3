"""Hero train: unbranded French-style high-speed power car + articulated trailers.
Local frame: nose tip at x=0, body runs to -X, rail head z=0, Y left."""
import bpy, math, os, numpy as np, cv2
from mathutils import Vector
from lib import *

def pchip(x, y, q):
    x, y, q = map(lambda a: np.asarray(a, float), (x, y, q)); h = np.diff(x); d = np.diff(y)/h; m = np.zeros_like(y)
    for i in range(1, len(x)-1):
        if d[i-1]*d[i] > 0: w1, w2 = 2*h[i]+h[i-1], h[i]+2*h[i-1]; m[i] = (w1+w2)/(w1/d[i-1]+w2/d[i])
    m[0], m[-1] = d[0]*1.4, d[-1]; i = np.clip(np.searchsorted(x, q)-1, 0, len(h)-1); t = (q-x[i])/h[i]
    return (2*t**3-3*t**2+1)*y[i]+(t**3-2*t**2+t)*h[i]*m[i]+(-2*t**3+3*t**2)*y[i+1]+(t**3-t**2)*h[i]*m[i+1]

S   = [0,   .06, .18, .40, .80, 1.3, 2.0, 2.8, 3.6, 4.6, 5.8, 7.2, 22.]
TOP = [.97, 1.12,1.25,1.41,1.62,1.84,2.17,2.62,3.09,3.57,3.89,4.02,4.03]
BOT = [.93, .76, .62, .49, .37, .30, .27, .27, .27, .27, .27, .27, .27]
WID = [.004,.27, .49, .71, .935,1.10,1.245,1.34, 1.39,1.405,1.407,1.407,1.407]
MID = [.96, .95, .94, .94, .96, 1.00,1.08,1.20,1.34,1.48,1.56,1.60,1.60]
NU  = [2.0, 2.0, 2.05,2.1, 2.15,2.2, 2.25,2.3, 2.45,2.7, 3.0, 3.2, 3.2]
NL  = [2.0, 2.1, 2.3, 2.6, 3.0, 3.6, 4.4, 5.2, 6.0, 6.5, 7.0, 7.0, 7.0]

def section(s, n):
    """n points around the hull for each station s, starting bottom centre, going up the left side."""
    top, bot, wid, mid, nu, nl = (pchip(S, a, s)[:, None] for a in (TOP, BOT, WID, MID, NU, NL))
    t = np.linspace(-math.pi/2, 3*math.pi/2, n, endpoint=False)[None]; c, q = np.cos(t), np.sin(t)
    e = np.where(q > 0, 2/nu, 2/nl); hh = np.where(q > 0, top-mid, mid-bot)
    y = np.sign(c)*np.abs(c)**e*wid; z = mid+np.sign(q)*np.abs(q)**e*hh
    tumble = np.clip((z-1.75)/1.6, 0, 1); y = y*(1-.055*tumble**1.5)          # sides lean in above the waist
    return y, z

def side_y(s_, z_):
    y, z = section(np.array([float(s_)]), 1440); k = y[0] > 0; o = np.argsort(z[0][k]); return float(np.interp(z_, z[0][k][o], y[0][k][o]))
def top_z(s_, y_):
    y, z = section(np.array([float(s_)]), 1440); k = z[0] > pchip(S, MID, [s_])[0]; o = np.argsort(y[0][k]); return float(np.interp(y_, y[0][k][o], z[0][k][o]))

def hull(name, s0, s1, ns, nr, mat, nose=True):
    if nose: s = s0+(s1-s0)*np.linspace(0, 1, ns)**1.9
    else: s = np.linspace(s0, s1, ns)
    y, z = section(s, nr); 
    # respace points evenly along the perimeter so there is no pinching
    Y, Z = np.empty_like(y), np.empty_like(z)
    for i in range(ns):
        a, b = np.append(y[i], y[i, 0]), np.append(z[i], z[i, 0]); L = np.concatenate([[0], np.cumsum(np.hypot(np.diff(a), np.diff(b)))]); q = np.linspace(0, L[-1], nr, endpoint=False)
        Y[i], Z[i] = np.interp(q, L, a), np.interp(q, L, b)
    X = np.repeat(-s[:, None], nr, 1); V = np.stack([X, Y, Z], 2).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(ns-1), np.arange(nr), indexing='ij'); k = (j+1) % nr
    F = np.stack([i*nr+j, (i+1)*nr+j, (i+1)*nr+k, i*nr+k], 2).reshape(-1, 4)
    return np_mesh(name, V, F, mat, smooth=True)

# ---------- painted maps, millimetre scale ----------
PX = 640                      # pixels per metre (1.6 mm)
def rrect(img, pts, val, r=.0, th=-1):
    p = np.array([[u*PX, v*PX] for u, v in pts], np.float32)
    if r:
        q = []; n = len(p)
        for i in range(n):
            a, b, c = p[i-1], p[i], p[(i+1) % n]; u = (a-b)/np.linalg.norm(a-b); v = (c-b)/np.linalg.norm(c-b); R = min(r*PX, .45*np.linalg.norm(a-b), .45*np.linalg.norm(c-b))
            for t in np.linspace(0, 1, 9): q.append((1-t)**2*(b+u*R)+2*t*(1-t)*b+t*t*(b+v*R))
        p = np.array(q)
    p = np.round(p*16).astype(np.int32)
    if th < 0: cv2.fillPoly(img, [p], val, cv2.LINE_AA, 4)
    else: cv2.polylines(img, [p], True, val, th, cv2.LINE_AA, 4)

def paint(dirn, L=10.0):
    """side map: u=s, v=z. top map: u=s, v=y+1.5. Channels: glass, gap, dark livery, lamp."""
    os.makedirs(dirn, exist_ok=True); W = int(L*PX)
    sd = {k: np.zeros((int(4.3*PX), W), np.uint8) for k in ('gap', 'dark', 'lamp', 'glass', 'grille')}
    tp = {k: np.zeros((int(3.0*PX), W), np.uint8) for k in ('gap', 'glass', 'dark')}
    lamp = [(.70, 1.185), (1.02, 1.235), (1.60, 1.43), (1.70, 1.56), (1.22, 1.475), (.82, 1.325)]
    rrect(sd['lamp'], lamp, 255, .05); rrect(sd['gap'], lamp, 255, .05, 5)
    # nose hatch, skirt split, body panels
    for a, b in (((1.05, .29), (.93, 1.22)), ((2.35, .27), (2.35, 1.12)), ((4.15, .27), (4.15, 1.12)), ((7.35, .27), (7.35, 1.12)), ((9.3, .27), (9.3, 1.12))): cv2.line(sd['gap'], tuple(int(v*PX) for v in a), tuple(int(v*PX) for v in b), 255, 4, cv2.LINE_AA)
    p = np.array([(s, 1.12+.0*s) for s in np.linspace(1.9, 10, 60)]); cv2.polylines(sd['gap'], [np.round(p*PX).astype(np.int32)], False, 255, 4, cv2.LINE_AA)
    # cab side window and door
    win = [(4.02, 2.50), (4.72, 2.52), (4.72, 3.02), (4.42, 3.03)]; rrect(sd['glass'], win, 255, .07); rrect(sd['gap'], win, 255, .07, 6)
    door = [(5.15, 1.02), (5.80, 1.02), (5.80, 3.08), (5.15, 3.08)]; rrect(sd['gap'], door, 255, .09, 6)
    dw = [(5.29, 2.45), (5.66, 2.45), (5.66, 2.95), (5.29, 2.95)]; rrect(sd['glass'], dw, 255, .06); rrect(sd['gap'], dw, 255, .06, 4)
    for s0 in (6.5, 7.75, 9.0): g = [(s0, 2.25), (s0+.95, 2.25), (s0+.95, 3.05), (s0, 3.05)]; rrect(sd['grille'], g, 255, .03); rrect(sd['gap'], g, 255, .03, 4)
    # livery: dark lower body sweeping up to the lamps
    u = np.arange(W)/PX; lim = np.interp(u, [0, .5, 1.2, 2.2, 3.4, 5, 10], [1.02, 1.10, 1.17, 1.10, .98, .93, .93]); v = (np.arange(sd['dark'].shape[0])/PX)[:, None]
    sd['dark'] = (np.clip((lim[None]-v)*PX/2+.5, 0, 1)*255).astype(np.uint8)
    # windscreen in plan view
    ws = [(2.18, 1.5-.46), (2.40, 1.5-.63), (3.62, 1.5-.80), (3.80, 1.5-.66), (3.86, 1.5), (3.80, 1.5+.66), (3.62, 1.5+.80), (2.40, 1.5+.63), (2.18, 1.5+.46), (2.13, 1.5)]
    rrect(tp['glass'], ws, 255, .10); rrect(tp['gap'], ws, 255, .10, 9)
    ex = [(2.02, 1.5-.52), (2.32, 1.5-.72), (3.72, 1.5-.93), (4.05, 1.5-.80), (4.12, 1.5), (4.05, 1.5+.80), (3.72, 1.5+.93), (2.32, 1.5+.72), (2.02, 1.5+.52), (1.97, 1.5)]; rrect(tp['dark'], ex, 255, .12)
    h = [(-.2, 1.5-.62), (.50, 1.5-.60), (.93, 1.5-.40), (.99, 1.5), (.93, 1.5+.40), (.50, 1.5+.60), (-.2, 1.5+.62)]; rrect(tp['gap'], h, 255, .12, 5)
    cv2.line(tp['gap'], (0, int(1.5*PX)), (int(.99*PX), int(1.5*PX)), 255, 4, cv2.LINE_AA)
    for s0 in (4.9, 6.6, 8.3): cv2.line(tp['gap'], (int(s0*PX), 0), (int(s0*PX), tp['gap'].shape[0]), 255, 4)
    # screws along panel edges
    for s0 in np.arange(2.0, 10, .16): cv2.circle(sd['gap'], (int(s0*PX), int(1.16*PX)), 3, 170, -1, cv2.LINE_AA)
    for n, dct in (('side', sd), ('top', tp)):
        for k, im in dct.items(): cv2.imwrite(f'{dirn}/{n}_{k}.png', im[::-1])
    return dirn

def body_mat(dirn, frost=.0, L=10.0, color=(.50, .52, .55)):
    m = M('body', Roughness=.24, Coat_Weight=.7, Coat_Roughness=.06); n, l = m.n, m.l
    geo = n.new('ShaderNodeNewGeometry'); sx = n.new('ShaderNodeSeparateXYZ'); l.new(m.co, sx.inputs[0]); nx = n.new('ShaderNodeSeparateXYZ')
    nt = n.new('ShaderNodeVectorTransform'); nt.vector_type = 'NORMAL'; nt.convert_from = 'WORLD'; nt.convert_to = 'OBJECT'; fl = n.new('ShaderNodeVectorMath'); fl.operation = 'SCALE'; bk = n.new('ShaderNodeMath'); bk.operation = 'MULTIPLY_ADD'; bk.inputs[1].default_value = -2; bk.inputs[2].default_value = 1; l.new(geo.outputs['Backfacing'], bk.inputs[0]); l.new(geo.outputs['Normal'], fl.inputs[0]); l.new(bk.outputs[0], fl.inputs['Scale']); l.new(fl.outputs[0], nt.inputs[0]); l.new(nt.outputs[0], nx.inputs[0])
    def math_(op, a, b=None, c=None):
        k = n.new('ShaderNodeMath'); k.operation = op
        for i, v in enumerate((a, b, c)):
            if v is None: continue
            if isinstance(v, (int, float)): k.inputs[i].default_value = v
            else: l.new(v, k.inputs[i])
        return k.outputs[0]
    X, Y, Z = sx.outputs
    def tex(name, u, v):
        c = n.new('ShaderNodeCombineXYZ'); l.new(u, c.inputs[0]); l.new(v, c.inputs[1]); t = n.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(f'{dirn}/{name}.png', check_existing=True)
        t.image.colorspace_settings.name = 'Non-Color'; t.extension = 'EXTEND' if name == 'side_dark' else 'CLIP'; t.interpolation = 'Cubic'; l.new(c.outputs[0], t.inputs[0]); return t.outputs[0]
    su = math_('DIVIDE', math_('MULTIPLY', X, -1.0), L); sv = math_('DIVIDE', Z, 4.3); tv = math_('DIVIDE', math_('ADD', Y, 1.5), 3.0)
    up = n.new('ShaderNodeMapRange'); up.inputs[1].default_value = .42; up.inputs[2].default_value = .50; l.new(nx.outputs[2], up.inputs[0]); up = up.outputs[0]; side = math_('SUBTRACT', 1.0, up)
    both = lambda k: math_('MAXIMUM', math_('MULTIPLY', tex('side_'+k, su, sv), side), math_('MULTIPLY', tex('top_'+k, su, tv), up))
    gap, glass = both('gap'), both('glass'); dark = math_('MAXIMUM', tex('side_dark', su, sv), math_('MULTIPLY', tex('top_dark', su, tv), up)); lamp = tex('side_lamp', su, sv); gr = math_('MULTIPLY', tex('side_grille', su, sv), side)
    def mix(f, a, b):
        k = n.new('ShaderNodeMix'); k.data_type = 'RGBA'; k.clamp_factor = True
        l.new(f, k.inputs[0]) if not isinstance(f, float) else setattr(k.inputs[0], 'default_value', f)
        for i, v in ((6, a), (7, b)):
            if isinstance(v, tuple): k.inputs[i].default_value = (*v, 1)
            else: l.new(v, k.inputs[i])
        return k.outputs[2]
    # dirt: brake-dust brown low down, streaks swept back by the airflow, insects and salt on the nose
    streak = m.ramp(m.noise(3.2, 8, .68, (.22, 3, 3.4), .4), [(.42, .0), (.74, 1.)]); low = n.new('ShaderNodeMapRange'); low.inputs[1].default_value = 1.7; low.inputs[2].default_value = .3; l.new(Z, low.inputs[0])
    grime = math_('ADD', math_('MULTIPLY', streak, .34), math_('MULTIPLY', low.outputs[0], math_('ADD', .30, math_('MULTIPLY', m.ramp(m.noise(6, 8, .7), [(.35, 0.), (.7, 1.)]), .55))))
    spk = m.ramp(m.noise(85, 3, .5), [(.70, 0.), (.76, 1.)]); nose = n.new('ShaderNodeMapRange'); nose.inputs[1].default_value = -2.8; nose.inputs[2].default_value = -.1; l.new(X, nose.inputs[0]); grime = math_('ADD', grime, math_('MULTIPLY', math_('MULTIPLY', spk, nose.outputs[0]), .7)); grime = math_('MINIMUM', grime, .92)
    col = mix(dark, color, (.035, .040, .050)); col = mix(grime, col, (.105, .088, .072)); wv = n.new('ShaderNodeTexWave'); wv.bands_direction = 'Z'; wv.inputs['Scale'].default_value = 9; l.new(m.co, wv.inputs[0])
    col = mix(math_('MULTIPLY', gr, math_('GREATER_THAN', wv.outputs[1], .45)), col, (.008, .008, .009)); col = mix(gap, col, (.006, .006, .007)); m.set('Base Color', col)
    m.set('Roughness', math_('ADD', .20, math_('MULTIPLY', grime, .55)))
    # subtle waviness of the skin, orange peel, recessed gaps
    b = m.bump(m.noise(1.3, 2, .4), .30, .010); b = m.bump(m.noise(420, 2, .5), .05, .0004, b); b = m.bump(math_('SUBTRACT', 1.0, gap), 1.0, .006, b); b = m.bump(math_('MULTIPLY', gr, wv.outputs[1]), .8, .012, b); m.set('Normal', b)
    # glass: clear, slightly tinted, real transparency to the interior
    gl = n.new('ShaderNodeBsdfGlossy'); gl.inputs['Roughness'].default_value = .015; tr = n.new('ShaderNodeBsdfTransparent'); fr = n.new('ShaderNodeFresnel'); fr.inputs[0].default_value = 1.5; gm = n.new('ShaderNodeMixShader'); l.new(fr.outputs[0], gm.inputs[0]); l.new(tr.outputs[0], gm.inputs[1]); l.new(gl.outputs[0], gm.inputs[2])
    tint = mix(lamp, (.34, .38, .39), (.93, .94, .95)); l.new(tint, tr.inputs[0]); s = n.new('ShaderNodeMixShader'); l.new(math_('MULTIPLY', math_('MAXIMUM', glass, lamp), math_('SUBTRACT', 1.0, gap)), s.inputs[0]); l.new(m.b.outputs[0], s.inputs[1]); l.new(gm.outputs[0], s.inputs[2]); last = s.outputs[0]
    if frost:
        # rime: builds where air stagnates (faces ahead), breaks up into patches further back
        ram = n.new('ShaderNodeMapRange'); ram.inputs[1].default_value = .02; ram.inputs[2].default_value = .85; l.new(nx.outputs[0], ram.inputs[0]); rn = math_('ADD', math_('MULTIPLY', m.noise(7, 10, .72, None, .5), 1.0), math_('MULTIPLY', m.noise(46, 6, .7), .35)); f = math_('SUBTRACT', math_('ADD', math_('MULTIPLY', math_('POWER', ram.outputs[0], 1.5), .80*frost), rn), 1.02); fm = n.new('ShaderNodeMapRange'); fm.inputs[1].default_value = .0; fm.inputs[2].default_value = .22; l.new(f, fm.inputs[0])
        r = n.new('ShaderNodeBsdfPrincipled'); r.inputs['Base Color'].default_value = (.80, .85, .90, 1); r.inputs['Roughness'].default_value = .85; r.inputs['Subsurface Weight'].default_value = .5; r.inputs['Subsurface Scale'].default_value = .006; rb = n.new('ShaderNodeBump'); rb.inputs['Strength'].default_value = .9; rb.inputs['Distance'].default_value = .010; l.new(math_('ADD', fm.outputs[0], math_('MULTIPLY', m.noise(190, 6, .75), .55)), rb.inputs['Height']); l.new(rb.outputs[0], r.inputs['Normal'])
        z = n.new('ShaderNodeMixShader'); clr = math_('SUBTRACT', 1.0, math_('MULTIPLY', math_('MAXIMUM', glass, lamp), .93)); film = math_('MULTIPLY', m.ramp(m.noise(11, 8, .7, (.3, 1, 1)), [(.40, .02), (.75, .17)]), frost)
        l.new(math_('MULTIPLY', math_('MAXIMUM', math_('MULTIPLY', fm.outputs[0], .93), film), clr), z.inputs[0]); l.new(last, z.inputs[1]); l.new(r.outputs[0], z.inputs[2]); last = z.outputs[0]
    ins = n.new('ShaderNodeBsdfDiffuse'); ins.inputs[0].default_value = (.030, .031, .034, 1); q = n.new('ShaderNodeMixShader')
    l.new(math_('MULTIPLY', geo.outputs['Backfacing'], math_('SUBTRACT', 1.0, math_('MAXIMUM', glass, lamp))), q.inputs[0]); l.new(last, q.inputs[1]); l.new(ins.outputs[0], q.inputs[2]); l.new(q.outputs[0], m.out.inputs[0]); return m.m

def bogie(mt, x, motor=True):
    r = .46 if motor else .46; st = mt['steel']; P = []
    for dx in (-1.5, 1.5) if motor else (-1.5, 1.5):
        for s in (-1, 1):
            P += [cyl('wheel', (x+dx, s*.735, r), (x+dx, s*.87, r), r, st, 64), cyl('flange', (x+dx, s*.715, r), (x+dx, s*.74, r), r+.028, st, 64), box('axlebox', (x+dx, s*1.03, r), (.34, .22, .30), st, .02), cyl('spring', (x+dx-.22, s*1.05, r+.10), (x+dx-.22, s*1.05, r+.40), .075, st), cyl('spring', (x+dx+.22, s*1.05, r+.10), (x+dx+.22, s*1.05, r+.40), .075, st)]
        P += [cyl('axle', (x+dx, -.8, r), (x+dx, .8, r), .09, st)] + [cyl('disc', (x+dx, y-.05, r), (x+dx, y+.05, r), .32, st, 48) for y in (-.35, .35)]
    for s in (-1, 1): P += [box('frame', (x, s*1.05, r+.36), (3.9, .16, .20), st, .03), cyl('damper', (x-.6, s*1.24, r+.42), (x+.7, s*1.24, r+.46), .045, st), box('sand', (x+1.95, s*.80, .30), (.05, .06, .34), st, .01)]
    P.append(box('bolster', (x, 0, r+.40), (.7, 2.1, .22), st, .03)); return P

def lamps(mt, on=1.0, warm=(1.0, .95, .86)):
    """Housing, reflectors and LEDs behind the clear covers."""
    P = []; hb = M('hb', Base_Color=(.02, .02, .022), Roughness=.4).m; ref = M('ref', Base_Color=(.9, .9, .9), Metallic=1., Roughness=.08).m
    for s in (-1, 1):
        for u, z, r, p in ((.93, 1.285, .058, 1.), (1.14, 1.345, .054, .8), (1.36, 1.425, .036, .0)):
            c = Vector((-u-.13, s*(side_y(u+.13, z)-.105), z)); f = c+Vector((.085, s*.004, -.004)); P += [cyl('refl', c, f, r, ref, 40), cyl('ring', f, f+Vector((.010, 0, 0)), r*1.12, hb, 40)]
            P += [cyl('bulb', f+Vector((-.012, 0, 0)), f+Vector((.0145, 0, 0)), r*.46, emission('led', warm, 900*p*on+.02), 40), cyl('rim', f+Vector((.008, 0, 0)), f+Vector((.0125, 0, 0)), r*.98, M('lens', Base_Color=(.35, .36, .38), Metallic=.8, Roughness=.22).m, 40)]
        us = np.linspace(.70, 1.75, 14); V = [(-u, s*(side_y(u, zz)-d), zz) for u in us for z, d in ((1.13, .02), (1.15, .20), (1.62, .20), (1.64, .02)) for zz in (min(z, top_z(u, side_y(u, 1.25)*.80)-.02),)]
        P.append(np_mesh('back', V, [(i*4+j, i*4+j+1, (i+1)*4+j+1, (i+1)*4+j) for i in range(13) for j in range(3)], hb))
    return P

def cab(mt):
    d = M('cab', Base_Color=(.05, .052, .055), Roughness=.6).m; s = M('seat', Base_Color=(.03, .035, .05), Roughness=.85).m
    P = [box('desk', (-2.95, 0, 2.02), (.8, 1.7, .10), d, .03, (0, -.22, 0)), box('hood', (-2.75, 0, 2.17), (.35, .9, .16), d, .04), box('floor', (-4.2, 0, 1.25), (3.2, 2.3, .05), d, .0), box('bulk', (-5.1, 0, 2.2), (.06, 2.1, 2.0), d, 0), box('seat', (-3.95, 0, 1.95), (.5, .52, .14), s, .05), box('back', (-4.22, 0, 2.42), (.14, .50, .82), s, .05, (0, -.14, 0)), box('head', (-4.27, 0, 2.93), (.10, .30, .20), s, .04)]
    for y in (-.45, 0, .45): P.append(box('scr', (-2.92, y, 2.12), (.03, .30, .19), emission('scr', (.25, .55, .8), .06), .004, (0, -.5, 0)))
    return P

def wiper(mt):
    b = mt['rubber']; f = lambda s, y: Vector((-s, y, float(np.interp(s, S, TOP))))
    def surf(s, y): return Vector((-s, y, top_z(s, y)+.020))
    return [tube('arm', [surf(2.10, .06), surf(2.5, .10), surf(2.92, .16)], .011, b), tube('blade', [surf(2.45, -.34), surf(2.72, -.06), surf(2.97, .20), surf(3.22, .47)], .0085, b), cyl('piv', surf(2.10, .06)-Vector((0, 0, .03)), surf(2.10, .06)+Vector((0, 0, .02)), .03, b)]

def power_car(mt, dirn, detail=1.0, frost=0., on=1., panto=True):
    bm_ = body_mat(paint(dirn), frost); P = [hull('nose', .0, 10., int(700*detail), int(560*detail), bm_), hull('rear', 10., 22., int(80*detail)+4, int(360*detail), bm_, False)]
    dk = M('under', Base_Color=(.02, .02, .021), Roughness=.8).m; P += [box('tail', (-22, 0, 2.1), (.06, 2.6, 3.4), dk, .02), box('pan', (-12, 0, .75), (19, 2.2, .5), dk, .02)]
    P += lamps(mt, on)+cab(mt)+wiper(mt)+bogie(mt, -5.7)+bogie(mt, -17.0)
    if panto: P += pantograph(mt, (-18.4, 0, 5.08), roof=-1.02)
    return P

def trailers(mt, n, x0=-22.25, lit=0.0, L=18.7):
    P = []; g = M('win', Base_Color=(.01, .011, .013), Roughness=.05).m if not lit else emission('winlit', (1., .72, .42), lit); w = M('tb', Base_Color=(.42, .44, .47), Roughness=.32, Coat_Weight=.4).m; dk = M('gang', Base_Color=(.015, .015, .015), Roughness=.9).m
    for i in range(n):
        x = x0-i*(L+.25); o = hull('car', 10, 10+L, 6, 200, w, False); o.location.x = x+10; P.append(o); P.append(box('gang', (x+.12, 0, 2.0), (.5, 2.3, 3.2), dk, 0)); P += bogie(mt, x+.12, False) if i < 3 else []
        for s in (-1, 1):
            for k in range(9): P.append(box('w', (x-1.6-k*1.93, s*1.392, 2.30), (1.45, .03, .72), g, .012, (s*.03, 0, 0)))
    return P
