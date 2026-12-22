"""Winter vegetation: bare trees and shrubs carrying hoarfrost, dead umbellifers, frosted grass. Numpy meshes, instanced."""
import bpy, math, numpy as np
from lib import np_mesh, needles

def segs_to_mesh(name, A, B, ra, rb, mat, sides=4):
    A, B = np.asarray(A), np.asarray(B); ra, rb = np.asarray(ra), np.asarray(rb); n = len(A)
    d = B-A; d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    h = np.where(np.abs(d[:, 2:3]) > .9, [[1., 0, 0]], [[0, 0, 1.]]); u = np.cross(d, h); u /= np.linalg.norm(u, axis=1, keepdims=True); w = np.cross(d, u)
    V = np.empty((n, sides*2, 3))
    for i in range(sides):
        t = 2*math.pi*i/sides; q = u*math.cos(t)+w*math.sin(t); V[:, i] = A+q*ra[:, None]; V[:, i+sides] = B+q*rb[:, None]
    F = np.array([[i, (i+1) % sides, (i+1) % sides+sides, i+sides] for i in range(sides)])
    F = (F[None]+(np.arange(n)*sides*2)[:, None, None]).reshape(-1, 4)
    return np_mesh(name, V.reshape(-1, 3), F, mat, smooth=True)

def tree(name, mat, seed, height=15, stems=1, spread=.55, levels=4, budget=70000, upright=.35, frost=1.0):
    """Recursive growth with apical dominance, gravitropism and random dieback."""
    r = np.random.default_rng(seed); A, B, ra, rb = [], [], [], []
    def grow(p, d, L, R, lev):
        if len(A) > budget: return
        n = (16, 11, 8, 6, 5, 4)[lev]
        kids = []; q = p.copy(); dd = d.copy()
        for i in range(n):
            dd = dd + r.normal(size=3)*(.07 if lev == 0 else .16) + np.array([0, 0, upright*.10 if lev < 4 else -.05]); dd /= np.linalg.norm(dd)
            e = q+dd*L/n; f0, f1 = 1-.75*i/n, 1-.75*(i+1)/n; A.append(q); B.append(e); ra.append(R*f0); rb.append(R*f1)
            if lev < levels and (i/n > (.28 if lev == 0 else .12)) and r.random() < (.95, .85, .80, .75, .7, .6)[lev]: kids.append((e, dd.copy(), R*f1, 1-.62*i/n))
            q = e
        r.shuffle(order := list(range(len(kids))))
        for (e, k, Rk, s) in (kids[o] for o in order):
            for _ in range(2 if lev == 0 else 1):
                if r.random() < .08: continue
                h = np.cross(k, r.normal(size=3)); h /= np.linalg.norm(h); a = r.uniform(.55, 1.05)*(spread/.55)
                nd = k*math.cos(a)+h*math.sin(a); grow(e, nd/np.linalg.norm(nd), L*s*r.uniform(.42, .68), max(Rk*r.uniform(.42, .62), .0022), lev+1)
    for s in range(stems):
        a = r.uniform(0, 6.28); lean = r.uniform(0, .10 if stems == 1 else .5)
        grow(np.array([math.cos(a), math.sin(a), 0])*(.0 if stems == 1 else .25), np.array([math.cos(a)*lean, math.sin(a)*lean, 1.]), height*r.uniform(.72, .86), height*.0115/(stems**.5), 0)
    ra, rb = np.array(ra), np.array(rb); g = .0042*frost       # frost thickens the fine twigs most
    return segs_to_mesh(name, A, B, ra+g, rb+g, mat, 4)

def umbel(name, mat_stem, mat_frost, seed, h=1.35):
    """Dead hogweed / wild carrot: the classic winter roadside silhouette."""
    r = np.random.default_rng(seed); A, B, ra, rb = [], [], [], []; tips = []
    def line(p, q, a, b, n=6, sag=.0):
        prev = p
        for i in range(1, n+1):
            t = i/n; e = p+(q-p)*t+r.normal(size=3)*.004+np.array([0, 0, sag*math.sin(math.pi*t)]); A.append(prev); B.append(e); ra.append(a+(b-a)*(i-1)/n); rb.append(a+(b-a)*t); prev = e
        return prev
    def head(p, d, R):
        n = r.integers(12, 22); d = d/np.linalg.norm(d); u = np.cross(d, [1, .3, .1]); u /= np.linalg.norm(u); w = np.cross(d, u)
        for i in range(n):
            t = 6.28*i/n+r.normal()*.15; s = R*r.uniform(.55, 1.05); e = line(p, p+d*R*r.uniform(.45, .75)+(u*math.cos(t)+w*math.sin(t))*s, .0013, .0008, 4, .012)
            for k in range(r.integers(6, 11)):
                g = r.normal(size=3)*.6+d; f = e+g/np.linalg.norm(g)*r.uniform(.012, .024); A.append(e); B.append(f); ra.append(.0007); rb.append(.0005); tips.append(f)
    top = line(np.zeros(3), np.array([r.normal()*.10, r.normal()*.10, h]), .0065, .0032, 12); head(top, np.array([r.normal()*.3, r.normal()*.3, 1.]), r.uniform(.07, .11))
    for i in range(r.integers(2, 5)):
        z = r.uniform(.45, .85); a = r.uniform(0, 6.28); b = np.array([0, 0, 0])+(top)*z; e = line(b, b+np.array([math.cos(a)*.16, math.sin(a)*.16, r.uniform(.16, .30)]), .0034, .002, 6); head(e, np.array([math.cos(a)*.35, math.sin(a)*.35, 1.]), r.uniform(.04, .075))
    s = segs_to_mesh(name, A, B, np.array(ra)+.0004, np.array(rb)+.0004, mat_stem, 5)
    A, B = np.array(A), np.array(B); L = np.linalg.norm(B-A, axis=1); i = r.choice(len(A), 9000, p=L/L.sum()); t = r.random(9000)[:, None]
    P = np.concatenate([A[i]*(1-t)+B[i]*t, np.repeat(np.array(tips), 9, 0)]); D = r.normal(size=P.shape)+np.array([-.5, -.5, .6])
    f = needles(name+'_f', P, D, r.uniform(.0015, .0065, len(P)), r.uniform(.0004, .0009, len(P)), mat_frost, r)
    return s, f

def tuft(name, mat, seed, n=70, h=.35, spread=.12, lodged=.5):
    r = np.random.default_rng(seed); V, F = [], []
    for i in range(n):
        p = np.array([*r.normal(0, spread*.5, 2), 0]); a = r.uniform(0, 6.28); d = np.array([math.cos(a), math.sin(a), 0]); L = h*r.uniform(.4, 1.15); w = r.uniform(.0016, .0036); s = np.array([-d[1], d[0], 0])*w; bend = r.uniform(.3, 1.6)*lodged*2; k = len(V)
        for j in range(7):
            t = j/6; ang = bend*t**1.3; q = p+np.array([0, 0, 1.])*L*(math.sin(ang)/max(bend, .01) if bend > .01 else t)*.98+d*L*(1-math.cos(ang))/max(bend, .01)*1.2; f = 1-t**2*.92; V += [q-s*f, q+s*f]
            if j: F.append((k+2*j-2, k+2*j-1, k+2*j+1, k+2*j))
    return np_mesh(name, V, F, mat, smooth=True)

def scatter(src, pts, rng, smin=.8, smax=1.25, tilt=.06, coll=None):
    """Linked duplicates of random sources at pts (N,3)."""
    c = bpy.context.scene.collection
    for p in pts:
        g = src[rng.integers(len(src))]; g = g if isinstance(g, tuple) else (g,); rot = (rng.normal()*tilt, rng.normal()*tilt, rng.uniform(0, 6.28)); s = rng.uniform(smin, smax)
        for o in g:
            q = bpy.data.objects.new(o.name, o.data); q.location = p; q.rotation_euler = rot; q.scale = (s, s, s*rng.uniform(.9, 1.12)); c.objects.link(q)
    for g in src:
        for o in (g if isinstance(g, tuple) else (g,)): o.location = (0, 0, -500)
