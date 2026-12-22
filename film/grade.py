"""One grade for the whole film: scene-linear EXR -> display PNG. Bloom, halation, AgX-style curve, vignette, grain."""
import argparse
import cv2, OpenEXR, numpy as np
p = argparse.ArgumentParser(); p.add_argument('src'); p.add_argument('dst')
p.add_argument('--ev', type=float, default=0); p.add_argument('--bloom', type=float, default=.06)
p.add_argument('--wb', type=float, default=0, help='+warm / -cool'); p.add_argument('--grain', type=float, default=.012)
p.add_argument('--contrast', type=float, default=1.0); p.add_argument('--sat', type=float, default=1.0); p.add_argument('--seed', type=int, default=1)
a = p.parse_args()
ch = OpenEXR.File(a.src).channels()
im = next(c.pixels for k, c in ch.items() if c.pixels.ndim == 3 and c.pixels.shape[2] >= 3)[..., :3].astype(np.float32)
im = np.nan_to_num(np.maximum(im, 0), posinf=1e4) * 2**a.ev
im = im * np.array([1+a.wb*.12, 1, 1-a.wb*.12], np.float32)
h, w = im.shape[:2]; src = np.minimum(im, 400)
def blur(x, s):
    f = max(1, int(s/6)); y = cv2.resize(x, (max(8, w//f), max(8, h//f)), interpolation=cv2.INTER_AREA)
    y = cv2.GaussianBlur(y, (0, 0), s/f); return cv2.resize(y, (w, h), interpolation=cv2.INTER_CUBIC)
b = sum(g*blur(src, s*w/1920) for s, g in ((3, .45), (10, .28), (34, .16), (110, .08), (300, .03)))
hal = blur(src, 7*w/1920) * np.array([1, .28, .12], np.float32)
im = np.maximum(im*(1-a.bloom) + b*a.bloom + hal*a.bloom*.12, 0)
y, x = np.mgrid[0:h, 0:w]; r2 = ((x/w-.5)**2 + ((y/h-.5)*h/w)**2)/.31
im *= (1-.32*r2)[..., None].astype(np.float32)
I = np.array([[.842479, .0784336, .0792237], [.0423282, .878468, .0791661], [.0423757, .0784336, .879142]], np.float32)
O = np.array([[1.19688, -.0980209, -.0990297], [-.0528969, 1.1519, -.0989612], [-.0529716, -.0980435, 1.15107]], np.float32)
v = np.clip((np.log2(np.maximum(im @ I.T, 1e-10)) + 12.47393)/(12.47393+4.026069), 0, 1)
v2 = v*v; v4 = v2*v2
v = 15.5*v4*v2 - 40.14*v4*v + 31.96*v4 - 6.868*v2*v + .4298*v2 + .1191*v - .00232
l = (v @ np.array([.2126, .7152, .0722], np.float32))[..., None]; v = np.maximum(v, 0)**a.contrast
v = l**a.contrast*(1-a.sat) + v*a.sat if a.sat != 1 else v
v = np.clip(v @ O.T, 0, 1)
g = np.random.default_rng(a.seed).normal(size=(h, w, 3)).astype(np.float32); g = cv2.GaussianBlur(g, (0, 0), .7*w/1920+.2)
g = g*.6 + g.mean(2, keepdims=True)*.7; v = np.clip(v + g*a.grain*(1.2-v), 0, 1)
cv2.imwrite(a.dst, (v[..., ::-1]*255+.5).astype(np.uint8))
print('mean %.3f  p1 %.3f  p99 %.3f  clipped %.2f%%' % (v.mean(), np.percentile(v, 1), np.percentile(v, 99), 100*(v.min(2) > .995).mean()))
