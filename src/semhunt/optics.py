"""Target-local optics for bright, isolated discs and axis-aligned squares."""
import numpy as np
from scipy import ndimage as ndi

from . import tune


def edges(view, diameter, square=False):
    """Average radial sectors (or face strips) before measuring 20-80 widths.
    Return mean squared width, its second angular harmonic, and midpoint diameter.
    """
    a = np.asarray(view, float)
    y, x = np.array(a.shape) // 2
    r = diameter / 2
    if not 30 <= r <= .68 * min(x, y):
        return None
    low = np.median(a)
    high = np.mean(a[y-10:y+10, x-10:x+10])
    if high - low <= .65 * np.median(abs(a - low)):
        return None
    mask = ndi.gaussian_filter(a, 2) > (low + high) / 2
    labels, _ = ndi.label(mask)
    if not labels[y, x]:
        return None
    obj = labels == labels[y, x]
    radius = np.sqrt(obj.sum() / (4 if square else np.pi))
    if not .65*r < radius < 1.35*r:
        return None
    y, x = ndi.center_of_mass(obj)
    if 1.75*radius > min(x, y, a.shape[0]-y, a.shape[1]-x):
        return None
    n = 4 if square else 16
    theta = np.arange(n) * (2*np.pi/n)
    d = np.arange(.25*radius, 1.75*radius, .5)
    rays = np.exp(1j*theta[:, None, None])
    if square:
        z = rays * (d + 1j*radius*np.linspace(-.7, .7, 64)[:, None])
    else:
        z = rays * d * np.exp(1j*np.linspace(-np.pi/n, np.pi/n, 24)[:, None])
    p = ndi.map_coordinates(a, [y+z.imag, x+z.real], order=1).mean(1)
    lo, hi = p[:, -7:].mean(1), p[:, :7].mean(1)
    if np.min(hi-lo) < .35*(high-low):
        return None
    p = ndi.gaussian_filter1d((p-lo[:, None])/(hi-lo)[:, None], 2, axis=1)
    def cross(level):
        i = np.clip((p < level).argmax(1), 1, len(d)-1)
        j = np.arange(n)
        return d[i] - .5*np.clip((level-p[j, i])/np.maximum(p[j, i-1]-p[j, i], 1e-6), 0, 1)
    widths = cross(.2)-cross(.8)
    mid = cross(.5)
    if widths.min() < 1 or np.std(mid) > .12*radius:
        return None
    v = widths**2
    harmonic = np.mean(v*np.exp(2j*theta)) * (1 if square else 2)
    return np.array([v.mean(), harmonic.real, harmonic.imag, 2*mid.mean()])


def _correct(sc, xs, views, diameter, square, room, report):
    """The angular mean of squared widths scales as D²+p²+q² (see stig.py).
    At fixed focus this is a bowl in stigX,Y even for just two perpendicular
    face normals. Probe both axes symmetrically, then verify the one jump.
    """
    rows = [(f, e) for f, v in zip(xs, views) if (e := edges(v, diameter, square)) is not None]
    if len(rows) < 3 or not room(17):
        return False
    i = min(range(len(rows)), key=lambda j: rows[j][1][0])
    if not 0 < i < len(rows)-1:
        return False
    (l, a), (f, b), (h, c) = rows[i-1:i+2]
    curvature = a[0]+c[0]-2*b[0]
    signal = np.linalg.norm(c[1:3]-a[1:3])
    report.update(width=float(np.sqrt(b[0])), split=float(signal))
    if h-l > 201e-6 or curvature < 3 or signal < max(4, .14*b[0]) or b[0] < 8:
        return False
    centre = float(f + .5*(h-f)*(a[0]-c[0])/curvature)
    keys = ('stigX', 'stigY')
    start = np.array([sc.c[k] for k in keys])
    step = .19
    if any(not sc.limits[k]['min']+step <= s <= sc.limits[k]['max']-step for k, s in zip(keys, start)):
        return False

    def sample(s):
        frame = sc.grab(focus=centre, stigX=float(s[0]), stigY=float(s[1]))
        edge = edges(frame.view, diameter, square)
        if edge is not None and abs(edge[3]/b[3]-1) < .15:
            return edge[0]

    base = sample(start)
    if base is None or base < 7:
        return False
    delta = []
    for axis in np.eye(2):
        plus = sample(start + step*axis)
        if plus is None:
            return False
        minus = sample(start - step*axis)
        if minus is None:
            return False
        bend = plus + minus - 2*base
        if bend < max(1.5, .12*base):
            return False
        delta.append(.45*step*(minus-plus)/bend)
    target = start + delta
    if np.linalg.norm(delta) > .65 or not room(12):
        return False
    check = sample(target)
    report.update(before=float(base), after=None if check is None else float(check), target=target.tolist())
    if check is None or check > .78*base:
        return False
    final = tune.focus_report(sc, centre=centre, steps=(35e-6,), rsize=50, max_shift=1)
    if final["contrast"] < 1.25 or not final["ok"] or sc.ro.get('charging'):
        return False
    report.update(contrast=final['contrast'])
    return True


class _Charged(Exception):
    pass


class _Scan:
    """Stop at the first charged frame, even inside a tune sweep."""

    def __init__(self, sc):
        self.scope = sc
        self.c, self.limits, self.set = sc.c, sc.limits, sc.set

    @property
    def ro(self):
        return self.scope.ro

    def grab(self, **kw):
        frame = self.scope.grab(**kw)
        if self.ro.get("charging"):
            raise _Charged
        return frame


def focus(tb, diameter):
    sc = tb.scope
    task = tb.spec.challenge_id.removeprefix('try-')
    start = sc.c.get('focus')
    kwargs = dict(centre=start, steps=(100e-6, 25e-6), rsize=50)

    def room(n):
        seconds, actions = tb._left()
        return (actions >= n+tb.est['submit'][0]+12 and
                seconds >= n*(sc.ro['frameTime']+.15)+tb.est['submit'][1]+30)

    if (start is None or task not in ('hunt-particle-find', 'hunt-particle-size')      # no size gain on the square
            or getattr(tb, '_optics_tried', False) or sc.ro.get('charging')
            or not all(k in sc.c and k in sc.limits for k in ('stigX', 'stigY')) or not room(60)):
        return tune.focus(sc, **kwargs)
    tb._optics_tried = True
    report = dict(alignment=tune.align_fast(sc), ok=False)
    if tb.log:
        tb.log.event('agent_ready_align', **report['alignment'])
    scan = _Scan(sc)
    if not report["alignment"]["ok"] and not sc.ro.get("charging"):
        return tune.focus(sc, **kwargs)
    old = {k: sc.c[k] for k in ("stigX", "stigY")}
    try:
        if sc.ro.get("charging"):
            raise _Charged
        with tune.small_scan(scan, 50):
            xs, views = tune._sweep_views(scan, start, 100e-6, 7)
            report["ok"] = _correct(scan, xs, views, diameter, task.endswith("unetched"), room, report)
            if tb.log:
                tb.log.event("agent_ready_stig", **report)
            if report["ok"]:
                return sc.c["focus"], report["contrast"]
            sc.set(**old)
            return tune.focus(scan, initial=(xs, views, start), **kwargs)
    except _Charged:
        sc.set(**old, focus=start)
        tb._grab()  # normal full-field charging recovery; never mix currents in one sweep
        return tune.focus(sc, **kwargs)
