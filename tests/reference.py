"""numpy reference implementation of the flow-matching math, used to generate tests/fixtures.js.

It is deliberately written independently of js/flow.js: the conditional means use Lemma 6 in its
original form (not the c-dot shortcut), the dimension is generic (the same code serves the 1D view),
and the diffusion coefficients use the closed forms per schedule rather than the general formula.
Run:  python tests/reference.py      (writes tests/fixtures.js next to this file)
"""
import json
import pathlib
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
PI = np.pi


# ----------------------------------------------------------------------------- schedules
def sched_ab(name, t):
    t = float(t)
    if name == "linear":
        return 1 - t, t, -1.0, 1.0
    h = PI / 2
    return np.cos(h * t), np.sin(h * t), -h * np.sin(h * t), h * np.cos(h * t)


# ----------------------------------------------------------------------------- mixture
class GMM:
    def __init__(self, modes, d=2):
        self.pi = np.array([m.get("w", 1.0) for m in modes], float)
        self.pi /= self.pi.sum()
        keys = ("x", "y")[:d]
        self.m = np.array([[m[k] for k in keys] for m in modes], float)
        self.s = np.array([m["s"] for m in modes], float)
        self.d = d

    def mean(self):
        return self.pi @ self.m


def _parts(g, sched, t, x):
    a, b, da, db = sched_ab(sched, t)
    c = a * a + b * b * g.s ** 2                                  # (K,)
    r = x[None, :, :] - b * g.m[:, None, :]                       # (K,n,d)
    logN = (np.log(g.pi)[:, None] - 0.5 * (r ** 2).sum(-1) / c[:, None]
            - 0.5 * g.d * np.log(2 * PI * c)[:, None])
    mx = logN.max(0)
    w = np.exp(logN - mx)
    Z = w.sum(0)
    return a, b, da, db, c, r, w / Z, mx + np.log(Z)


def velocity(g, sched, t, x):
    a, b, da, db, c, r, w, _ = _parts(g, sched, t, x)
    ExT = g.m[:, None, :] + (b * g.s ** 2 / c)[:, None, None] * r   # Lemma 6
    Ex0 = (a / c)[:, None, None] * r
    vk = da * Ex0 + db * ExT
    return np.einsum("kn,knd->nd", w, vk), w


def score(g, sched, t, x):
    _, _, _, _, c, r, w, _ = _parts(g, sched, t, x)
    return -np.einsum("kn,knd->nd", w, r / c[:, None, None])


def logpdf(g, sched, t, x):
    return _parts(g, sched, t, x)[-1]


def solve(g, sched, x0, N, method, record=False):
    x, h = x0.copy(), 1.0 / N
    path = [x.copy()]
    for i in range(N):
        t = i * h
        k1 = velocity(g, sched, t, x)[0]
        if method == "euler":
            x = x + h * k1
        elif method == "heun":
            k2 = velocity(g, sched, t + h, x + h * k1)[0]
            x = x + h / 2 * (k1 + k2)
        else:
            k2 = velocity(g, sched, t + h / 2, x + h / 2 * k1)[0]
            k3 = velocity(g, sched, t + h / 2, x + h / 2 * k2)[0]
            k4 = velocity(g, sched, t + h, x + h * k3)[0]
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        path.append(x.copy())
    return (x, np.array(path)) if record else x


# ----------------------------------------------------------------------------- checks with closed forms
def diffusion_closed(sched, s):
    """Lecture Part IV coefficients in the diffusion clock s (s=0 data, s=1 prior), per-schedule closed forms."""
    if sched == "linear":
        return -1 / (1 - s), 2 * s / (1 - s)
    return -PI / 2 * np.tan(PI * s / 2), PI * np.tan(PI * s / 2)


def gauss_closed(mode, sched, t, x0):
    a, b, _, _ = sched_ab(sched, t)
    s = np.sqrt(a * a + b * b * mode["s"] ** 2)
    return b * np.array([mode["x"], mode["y"]]) + s * x0


def mc_given(g, sched, t, x, xT):
    """Self-normalized importance sampling with given data draws xT (n,2)."""
    a, b, da, db = sched_ab(sched, t)
    lw = -((x[None, :] - b * xT) ** 2).sum(1) / (2 * a * a)
    w = np.exp(lw - lw.max())
    u = da * (x[None, :] - b * xT) / a + db * xT
    W = w.sum()
    vhat = (w[:, None] * u).sum(0) / W
    se = np.sqrt(((w[:, None] / W) ** 2 * (u - vhat) ** 2).sum(0))
    spread = (w * ((u - vhat) ** 2).sum(1)).sum() / W
    return vhat, W * W / (w * w).sum(), se, spread


def sliced_w2(A, B, nd=32):
    th = np.arange(nd) * PI / nd
    D = np.stack([np.cos(th), np.sin(th)], 1)
    pa, pb = np.sort(A @ D.T, axis=0), np.sort(B @ D.T, axis=0)
    return float(np.sqrt(((pa - pb) ** 2).mean()))


def straightness(g, sched, x0, N):
    end, path = solve(g, sched, x0, N, "rk4", record=True)              # path: (N+1, n, 2)
    ts = np.arange(N + 1) / N
    V = np.array([velocity(g, sched, ts[i], path[i])[0] for i in range(N + 1)])   # (N+1, n, 2)
    wt = np.full(N + 1, 1.0 / N); wt[0] = wt[-1] = 0.5 / N              # trapezoid
    delta = path[-1] - path[0]
    S = (wt[:, None] * ((delta[None] - V) ** 2).sum(-1)).sum(0)
    sp = np.linalg.norm(V, axis=-1)
    L = (wt[:, None] * sp).sum(0)
    tt = (wt[:, None] * (sp - L[None]) ** 2).sum(0)
    shape = L ** 2 - (delta ** 2).sum(-1)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=-1).sum(0)
    lc = np.median(seg / np.linalg.norm(delta, axis=-1))
    return float(S.mean()), float(shape.mean()), float(tt.mean()), float(lc)


def off_mode(g, pts):
    d2 = np.min([((pts - m) ** 2).sum(1) / s ** 2 for m, s in zip(g.m, g.s)], 0)
    return float((d2 > 9).mean())


# ----------------------------------------------------------------------------- fixtures
PRESETS = {
    "avoid2": [dict(x=-2.5, y=2.5, s=0.5), dict(x=2.5, y=2.5, s=0.5)],
    "tri3": [dict(x=-2.5, y=1.5, s=0.6), dict(x=2.5, y=1.5, s=0.6), dict(x=0.0, y=-2.5, s=0.6)],
    "ring8": [dict(x=3 * np.cos(k * PI / 4), y=3 * np.sin(k * PI / 4), s=0.3) for k in range(8)],
    "single": [dict(x=2.0, y=1.0, s=0.6)],
    "weighted": [dict(x=-1.0, y=0.5, s=0.8, w=3.0), dict(x=2.0, y=-1.5, s=0.25, w=1.0)],
    "sharp": [dict(x=-2.0, y=1.0, s=0.1), dict(x=2.0, y=2.0, s=0.15), dict(x=0.0, y=-3.0, s=0.1)],
}


def main():
    rng = np.random.default_rng(20261206)
    pts = np.array([[0.0, 0.0], [1.3, -0.7], [-2.2, 1.9], [3.1, 2.4], [-0.4, -3.3], [6.0, -5.5]])
    times = [0.0, 0.13, 0.5, 0.87, 0.95, 0.99, 1.0]
    fx = {"presets": PRESETS, "points": pts.tolist(), "cases": [], "solve": [], "diffusion": [],
          "gauss": [], "oned": [], "mc": [], "straight": [], "offmode": []}

    for name, modes in PRESETS.items():
        g = GMM(modes)
        for sched in ("linear", "trig"):
            for t in times:
                v, w = velocity(g, sched, t, pts)
                fx["cases"].append(dict(preset=name, sched=sched, t=t, v=v.tolist(), w=w.T.tolist(),
                                        logp=logpdf(g, sched, t, pts).tolist(), score=score(g, sched, t, pts).tolist()))
    x0 = rng.standard_normal((8, 2))
    for name in ("avoid2", "ring8", "weighted", "sharp"):
        g = GMM(PRESETS[name])
        for sched in ("linear", "trig"):
            for method, N in (("euler", 1), ("euler", 2), ("euler", 7), ("heun", 1), ("heun", 3), ("rk4", 50)):
                fx["solve"].append(dict(preset=name, sched=sched, method=method, N=N, x0=x0.ravel().tolist(),
                                        end=solve(g, sched, x0, N, method).ravel().tolist()))
    for sched in ("linear", "trig"):
        for s in (0.01, 0.1, 0.37, 0.5, 0.9, 0.99):
            f, g2 = diffusion_closed(sched, s)
            fx["diffusion"].append(dict(sched=sched, s=s, f=float(f), g2=float(g2)))
    mode = PRESETS["single"][0]
    for sched in ("linear", "trig"):
        for t in (0.0, 0.25, 0.5, 0.8, 1.0):
            fx["gauss"].append(dict(sched=sched, t=t, x0=x0.ravel().tolist(),
                                    x=np.array([gauss_closed(mode, sched, t, p) for p in x0]).ravel().tolist()))
    modes1d = [dict(x=-2.0, s=0.4), dict(x=1.5, s=0.7, w=2.0)]
    g1 = GMM(modes1d, d=1)
    xs1 = np.array([[-3.0], [-0.5], [0.0], [0.8], [2.5]])
    for sched in ("linear", "trig"):
        for t in (0.0, 0.3, 0.7, 1.0):
            v, _ = velocity(g1, sched, t, xs1)
            fx["oned"].append(dict(modes=modes1d, sched=sched, t=t, x=xs1[:, 0].tolist(), v=v[:, 0].tolist(),
                                   p=np.exp(logpdf(g1, sched, t, xs1)).tolist()))
    for name, sched, t, x in (("tri3", "linear", 0.6, [0.8, 0.4]), ("ring8", "trig", 0.3, [-0.5, 1.1])):
        g = GMM(PRESETS[name])
        k = rng.choice(len(g.pi), 400, p=g.pi)
        xT = g.m[k] + g.s[k, None] * rng.standard_normal((400, 2))
        vhat, ess, se, spread = mc_given(g, sched, t, np.array(x), xT)
        fx["mc"].append(dict(preset=name, sched=sched, t=t, x=x, xT=xT.ravel().tolist(), v=vhat.tolist(),
                             ess=float(ess), se=se.tolist(), spread=float(spread)))
    x0s = rng.standard_normal((20, 2))
    for name in ("avoid2", "single"):
        for sched in ("linear", "trig"):
            S, shape, tt, lc = straightness(GMM(PRESETS[name]), sched, x0s, 120)
            fx["straight"].append(dict(preset=name, sched=sched, N=120, x0=x0s.ravel().tolist(),
                                       S=S, shape=shape, timetable=tt, lengthChord=lc))
    A, B = rng.standard_normal((50, 2)), rng.standard_normal((50, 2)) * 1.3 + 0.4
    fx["sw"] = dict(A=A.ravel().tolist(), B=B.ravel().tolist(), nd=32, value=sliced_w2(A, B, 32))
    g = GMM(PRESETS["tri3"])
    P = rng.standard_normal((300, 2)) * 2.5
    fx["offmode"].append(dict(preset="tri3", pts=P.ravel().tolist(), frac=off_mode(g, P)))

    out = pathlib.Path(__file__).with_name("fixtures.js")
    out.write_text("/* generated by tests/reference.py: do not edit */\nwindow.FIXTURES = "
                   + json.dumps(fx, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"wrote {out.name}: {out.stat().st_size / 1024:.0f} KB, {len(fx['cases'])} velocity cases, "
          f"{len(fx['solve'])} solver runs")


if __name__ == "__main__":
    main()
