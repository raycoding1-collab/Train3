# Phase 2: hero frames, status

Local look-dev only (CPU, 1080p, about 100 samples). Not final frames. No cloud GPU used, nothing bought.
Everything is built in code: no scans yet, because the scan libraries are blocked from this environment.
Not yet compared with reference photos: none could be downloaded.

Rebuild a frame: `film/r.sh s02_wide shot02 1920 1080 90 --ev -0.55 --contrast 1.22` (needs Blender 5.3; output goes to `out/`).

| Frame | Script | Biggest reasons it still looks CG |
|---|---|---|
| Shot 2, widest | `film/s02_wide.py` | Ballast is smooth, with no stones; near slope lacks readable frosted grass; masts are too clean and bare |
| Shot 5, main action | `film/s05_ice.py` | Plain blue background with no depth; some ice chips look like popcorn; pantograph parts too simple (few bolts, no cables) |
| Shot 6, train close-up | `film/s06_nose.py` | Nose is too smooth and egg-like, with few seams and fittings; rime reads partly as painted on; cab is almost empty |

## Untested
- Motion of any kind: no animation, simulation or slow-motion ramp exists yet.
- Denoiser flicker, GPU render time and cost.
- Shots 1, 3, 4 and 7 are not started (the brief says to wait for approval of these three).
