"""Stepped ASIC window only. Physical distances in metres except where marked."""
from dataclasses import replace
import math

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import drift, signal, tracks, tune


class Stop(RuntimeError):
    pass


def crop(f, i, margin=.5):
    h, w = f.img.shape
    x = f.ro["stage"]["x"]*1e6 - (np.arange(w)-w/2)*f.pixel*1e6
    cols = np.flatnonzero(abs(x+324.25+46.5*i) < 23.25-margin)
    if len(cols) < 80:
        raise Stop("missing terrace")
    return f.img[:, cols[0]:cols[-1]+1], int(cols[0])


def energy(f, i):
    """Cross-power of interleaved wire-normal gradients rejects independent shot noise."""
    a, _ = crop(f, i, 3)
    if i:
        a = a.T
    p = np.stack([a[:, j::2].mean(1) for j in (0, 1)])
    g = gaussian_filter1d(p, .055e-6/f.pixel, order=1)
    return float(np.mean(g[0]*g[1]))


def best(xs, ys):
    """Like ``peak`` but never stops the run: an edge or flat maximum gives the best sample."""
    try:
        return peak(xs, ys)
    except Stop:
        return float(xs[int(np.argmax(ys))])


def peak(xs, ys):
    i = int(np.argmax(ys))
    if not 0 < i < len(xs)-1 or ys[i] <= 0:
        raise Stop("unbracketed optical peak")
    l, m, r = ys[i-1:i+2]
    if 2*m-l-r < .015*m:
        raise Stop("flat optical peak")
    return float(xs[i]+(xs[i+1]-xs[i])*.5*(r-l)/(2*m-l-r))


def calibrate(sc, grab, report, terrace=0):
    aligned = tune.align_fast(sc)
    report["align"] = aligned
    if not aligned["ok"]:
        raise Stop("alignment failed")

    def sample(**kw):
        f = grab(**kw)
        return [energy(f, i) for i in range(2)]

    def sweep(mid, step, n, again=1):
        xs = mid + np.arange(-n, n+1)*step
        ys = np.array([sample(focus=float(x)) for x in xs])
        report.setdefault("sweeps", []).append([xs.tolist(), ys.tolist()])
        # Live 17 Dec: three of four track runs stopped here on a peak at the sweep end, although
        # the terrace was sharp a few frames later. Move the sweep once toward the edge maximum.
        edge = [int(np.argmax(y)) for y in ys.T]
        if again and any(e in (0, len(xs)-1) for e in edge):
            k = edge[0] if edge[0] in (0, len(xs)-1) else edge[1]
            return sweep(float(xs[k]), step, n, again-1)
        a, b = [best(xs, y) for y in ys.T]
        return (a+b)/2, (a-b)/2

    mid, p = sweep(sc.c["focus"], 25e-6, 8)
    x, y = sc.c["stigX"], sc.c["stigY"]
    gain = 180e-6
    # Blur variances normal to A,B scale as (d-/+p)^2 + q^2.
    # Choose the sign empirically, then fit the common maximum vs q.
    def score(u, v):
        a, b = sample(focus=mid, stigX=float(u), stigY=float(v))
        return math.sqrt(max(a, 0)*max(b, 0))

    x = max(np.clip([x-p/gain, x+p/gain, x], -.9, .9), key=lambda u: score(u, y))

    def fit(axis, xs):
        xs = xs[(xs >= -1) & (xs <= 1)]
        ys = [score(u, y) if axis == 0 else score(x, u) for u in xs]
        report.setdefault("fits", []).append([axis, xs.tolist(), ys])
        return best(xs, ys)

    y = fit(1, np.arange(-4, 5)*.2)
    for h in (.14, .055):
        x = fit(0, x + np.arange(-2, 3)*h)
        y = fit(1, y + np.arange(-2, 3)*h)
    sc.set(stigX=x, stigY=y)
    mid, p = sweep(mid, 10e-6, 3)
    report.update(focus=mid, split_um=2*p*1e6, stig=[x, y])
    if abs(p) >= 5e-6:
        # A left-over split blurs only the other terrace: focus on the terrace that holds the target
        # (its wire edges are sharp at its own line focus) instead of stopping the run.
        mid = mid + p if terrace == 0 else mid - p
        report.update(focus=mid, focus_from=f"terrace {terrace} line focus")
    sc.set(focus=mid)


def detect(f, i):
    a, offset = crop(f, i)
    return [replace(h, u=h.u+offset) for h in
            tracks._hits(a, f.pixel, bool(i), axis="XY"[i], fine=True)]


class Route:
    def __init__(self, sc, left, short):
        self.sc, self.left, self.i = sc, left, int(short)
        self.report = {}
        self.frames = 0

    def check(self, seconds=20, actions=5):
        sc = self.sc
        t, a = self.left()
        sc._check_alarm()
        if min(t, 600-self.elapsed()) < seconds or min(a, 150-sc.writes) < actions:
            raise Stop("track budget")
        if sc.ro.get("charging") or sc.c.get("detector") != "bse" or sc.ro["stage"]["tilt"]:
            raise Stop("unsafe imaging state")

    def elapsed(self):
        return self.sc.ro["t"] - self.start

    def beam(self, mag):
        sc = self.sc
        self.check()
        sc.set(mag=300, hv=8000, spot=7)
        sc.wait(.4)
        for spot in range(7, 0, -1):
            rate = signal.dose_rate(sc)
            if rate and 0 < rate*(mag/sc.ro["mag"])**2 <= 7e-4:
                break
            if spot == 1:
                raise Stop("unsafe dose")
            sc.set(spot=spot-1)
            sc.wait(.2)
        sc.set(mag=mag, dwell=min(9.9e-6, 36*signal.Q/signal.current(sc)))
        self.check()
        if sc.ro["mag"] != mag or sc.c["hv"] != 8000 or not 0 < (signal.dose_rate(sc) or 0) <= 7e-4:
            raise Stop("beam not set")

    def grab(self, **kw):
        self.check()
        f = self.sc.grab(**kw)
        self.frames += 1
        if f.ro.get("charging"):
            raise Stop("charging")
        return f

    def average(self, n, **kw):
        fs = [self.grab(**kw) for _ in range(n)]
        return replace(fs[-1], img=np.mean([f.img for f in fs], axis=0))

    def search(self):
        sc = self.sc
        self.start = sc.ro["t"]
        self.check(290, 85)
        fs = []
        for f in tracks.window_scan(sc):
            self.check()
            fs.append(f)
        self.frames += len(fs)
        areas = tracks.window_areas(fs)
        if len(areas) != 4:
            raise Stop("window unresolved")
        self.beam(2100)
        sc.set(stageX=-347.5e-6, stageY=float(np.mean(areas[0]["y"])))
        calibrate(sc, self.grab, self.report, self.i)
        tiles = tracks.plan_tiles(areas, 2100, sc.ro["hfw"]*2100, (sc.c["stageX"], sc.c["stageY"]), self.i)
        hits = []
        for tile in tiles:
            f = self.average(3, stageX=tile["x"], stageY=tile["y"])
            for h in detect(f, self.i):
                hits.append((h.snr, f.to_stage(h.u, h.v), h.size_um))
        sites = []
        for hit in sorted(hits, reverse=True):
            if all(math.dist(hit[1], s[1]) > .5e-6 for s in sites):
                sites.append(hit)
        self.report["sites"] = sites[:10]
        if not sites:
            raise Stop("no wire defect")
        self.beam(4500)
        return sites[:4]

    def confirm(self, xy):
        rows = []
        sc = self.sc
        focus = self.report["focus"]
        for j, delta in enumerate((0, -4, 4, 0, -3, 3, 0)):
            f = self.average(3, stageX=xy[0], stageY=xy[1], focus=focus+delta*1e-6)
            near = [h for h in detect(f, self.i) if math.dist(f.to_stage(h.u, h.v), xy) < (.6e-6 if not j else .25e-6)]
            if not near:
                raise Stop("not reproduced at high resolution")
            h = near[0]
            xy = f.to_stage(h.u, h.v)
            rows.append(drift.note(f, sc.c, lambda _: (h.u, h.v)))
            if j == 3 and drift.reading(f.ro) < .03e-6:
                break
        size = max(h.size_um)*1e-6/f.pixel
        if size < 15 or h.snr < 9 or h.confidence < .75:
            raise Stop("small or incomplete defect")
        answer, info = drift.zero_drift(rows, xy)
        if not info["ok"] and drift.reading(f.ro) > .2e-6:
            raise Stop("unresolved drift")
        self.check()
        return dict(ok=True, stage=answer, mag=sc.ro["mag"], size_px=size, drift=info,
                    checks=dict(sharp=True, confirmed=True), next=["submit"])
