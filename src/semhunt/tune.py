"""Focus, levels, astigmatism and column alignment without the locked automatic procedures.

The line-focus and meter-cone methods follow the official example 05_align_column.py
(Diogo Aguiam, Joana Santos, CeCILL-B).
"""
import math
import re
from contextlib import contextmanager

import numpy as np

from . import vision

MIN_ROBUST_CONTRAST = 1.1      # a robust curve must also rise this far above its median; significance is what counts
CONTRAST_LOG_GAIN = 0.028      # d ln(video gain) / d contrast, fitted to live frames (gain doubles per 25 units)
MAX_XY_STEPS = 1.5             # x or y alone, if clearly peaked, may sit this many sweep steps from the peak of the sum


@contextmanager
def small_scan(scope, rsize=25, *, move=None):
    """Temporarily scan only the centre of the frame, which is much faster."""
    old = {k: scope.c[k] for k in ("reduced", "rsize") if k in scope.c}
    scope.set(reduced=True, rsize=rsize, **(move or {}))
    try:
        yield
    finally:
        scope.set(**old)


def _peak(xs, q):
    """(position, is it inside the sweep): parabola through the best sample and its neighbours."""
    i = int(np.argmax(q))
    if i in (0, len(q) - 1):
        return float(xs[i]), False
    curve = q[i - 1] - 2 * q[i] + q[i + 1]
    shift = 0.5 * (q[i - 1] - q[i + 1]) / curve if curve < 0 else 0.0
    return float(xs[i] + shift * (xs[1] - xs[0])), True


def _sweep(scope, centre, step, n, diagonal=False):
    xs = centre + step * (np.arange(n) - n // 2)
    lim = scope.limits.get("focus", {})
    xs = xs[(xs >= lim.get("min", -np.inf)) & (xs <= lim.get("max", np.inf))]
    if len(xs) < 3:
        raise ValueError("focus sweep is outside the control range")
    q = [vision.directional_sharpness(scope.grab(focus=float(f)).view, diagonal) for f in xs]
    return xs, np.array(q)


def _quad(q):
    """Parabola through an evenly spaced curve by least squares: (vertex as a sample index, t), where t is how many
    standard errors the curvature is below zero, from the scatter of the points around the fit. None if it is not
    a peak (or fewer than 5 points)."""
    n = len(q)
    if n < 5:
        return None
    x = (np.arange(n) - (n - 1) / 2) / n
    X = np.stack([x ** 2, x, np.ones(n)], 1)
    coef = np.linalg.lstsq(X, q, rcond=None)[0]
    s2 = float(((q - X @ coef) ** 2).sum() / (n - 3)) + 1e-30
    a, b = coef[:2]
    if a >= 0:
        return None
    return float((-b / (2 * a)) * n + (n - 1) / 2), float(-a / np.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0]))


def _vertex(xs, q, min_t=3.0):
    """Peak position of a least-squares parabola through the whole curve, or None unless it is a peak inside the
    sweep whose curvature is ``min_t`` standard errors from zero."""
    f = _quad(q)
    if f is None or f[1] < min_t or not 0 <= f[0] <= len(q) - 1:
        return None
    return float(xs[0] + f[0] * (xs[-1] - xs[0]) / (len(xs) - 1)), f[1]


def _sweep_views(scope, centre, step, n):
    xs = centre + step * (np.arange(n) - n // 2)
    lim = scope.limits.get("focus", {})
    xs = xs[(xs >= lim.get("min", -np.inf)) & (xs <= lim.get("max", np.inf))]
    if len(xs) < 3:
        raise ValueError("focus sweep is outside the control range")
    return xs, [scope.grab(focus=float(f)).view for f in xs]


def peak_z(q, se):
    """Prominence of the best point of a robust curve in noise sigmas: (max - median) / se. About 2 for a curve that
    is only noise. It does not know that the scatter of a point also grows with the scene's own gradient energy,
    which is why a peak also needs a curvature that stands out from the scatter of the curve itself (``_quad``)."""
    return float((np.max(q) - np.median(q)) / se)


def curves(views, bins=(2, 4, 8, 16), plain_snr=3.0, diagonal=False):
    """Sharpness curves of a sweep at each bin: [{q, xy, se, bin, z, t}], finest first (xy: the two directions that
    add up to q). q is the noise-free gradient
    energy of the binned frames, se the scatter that pure noise leaves on each point, z the prominence of the best
    point (``peak_z``; about 2 for a curve that is only noise). When the scene's gradient energy at the finest
    bin is already ``plain_snr`` times that of the noise there is no noise problem, and the plain gradient energy
    at full resolution (bin 1, se 0) comes first: it resolves finer blur. Pixel-doubled frames are reduced to
    their scanned resolution first (``vision.native``). Raises ``vision.NoiseError`` when the noise cannot be
    measured at any bin."""
    views = [vision.native(im)[0] for im in views]
    found, why = [], None
    for k in bins:
        try:
            # each frame subtracts its own noise (the beam current, so the noise, can drift during a sweep) but all
            # share one unit, so that an error in one frame's noise estimate is not multiplied by a strong signal
            unit = float(np.median([np.mean(vision.noise_variance(im, k, diagonal)) for im in views]))
            xy = np.array([vision.robust_directional_sharpness(im, diagonal, k, scale=unit) for im in views])
            q = xy.sum(1)
            se = vision.robust_sharpness_error(views[0], k)
        except vision.NoiseError as e:
            why = why or e
            continue
        except ValueError:          # window too small for this bin
            continue
        t = _quad(q)
        found.append({"q": q, "xy": xy, "se": se, "bin": k, "z": peak_z(q, se), "t": t[1] if t else 0.0})
    if not found:
        if why:
            raise why
        raise ValueError("frames are too small for the noise-robust sharpness")
    if found[0]["q"].max() >= plain_snr:
        xy = np.array([vision.directional_sharpness(im, diagonal) for im in views])
        q = xy.sum(1)
        t = _quad(q)
        found.insert(0, {"q": q, "xy": xy, "se": 0.0, "bin": 1, "z": found[0]["z"], "t": t[1] if t else 0.0})
    return found


def real_peak(c, min_z=6.0, min_t=3.0, z_clear=40.0):
    """Is the curve ``c`` of ``curves`` a real peak? Its best point must stand ``min_z`` noise sigmas above the
    median and the curve must be peaked by more than its own scatter (``min_t``), unless the peak is so large
    (``z_clear`` sigmas) that no scatter can matter, as for a narrow peak in a clean image."""
    return c["z"] >= min_z and (c["t"] >= min_t or c["z"] >= z_clear)


def curve(views, bins=(2, 4, 8, 16), z_target=8.0, plain_snr=3.0, diagonal=False, min_z=6.0):
    """The sharpness curve of a sweep at the finest bin that shows a clear peak: the first of ``curves`` that is a
    ``real_peak`` and at least ``z_target`` sigmas prominent, else the real peak with the largest prominence, else
    the curve with the largest prominence (which is then not a peak)."""
    found = curves(views, bins, plain_snr, diagonal)
    ok = [f for f in found if real_peak(f, min_z)]
    good = [f for f in ok if f["z"] >= z_target]
    return good[0] if good else max(ok or found, key=lambda f: f["z"])


def xy_conflict(xs, c, min_t=3.0, max_steps=MAX_XY_STEPS):
    """Does one gradient direction alone point to another focus than the sum of both? Only a direction whose curve
    is clearly peaked (``min_t``) has a say. Horizontal line noise (streaks) adds to the y gradients only, and as it
    changes during a sweep it can draw a peak where there is none; the x gradients do not see it. Returns the
    distance in sweep steps of the worst such direction, or 0."""
    best, _ = _peak(xs, c["q"])
    worst = 0.0
    for q in c["xy"].T:
        f = _quad(q)
        if f and f[1] >= min_t:
            worst = max(worst, abs(_peak(xs, q)[0] - best) / abs(xs[1] - xs[0]))
    return worst if worst > max_steps else 0.0


def peak_contrast(q, se):
    """Best / median of a sharpness curve, with the noise scatter ``se`` added to both so that a curve that is
    all noise gives about 1 and a clean curve gives the plain ratio."""
    return float((np.max(q) + se) / max(max(float(np.median(q)), 0.0) + se, 1e-15))


def _focus_robust(scope, best, steps, ns, max_shift, bins, min_z, out, initial=None):
    """The sweeps of ``focus_report`` with the robust measure; fills ``out`` and returns the best focus.

    The first (coarse) sweep must show a peak of at least ``min_z`` sigmas; it is shifted when the peak is at its
    edge. Finer sweeps refine the position only when a parabola through the whole curve has a clearly negative
    curvature (``_vertex``), at the bin where that is clearest; otherwise the coarser position stands.
    """
    for stage, (step, count) in enumerate(zip(steps, ns)):
        if stage == 0:
            sig = inside = False
            for _ in range(max_shift):
                if initial is not None:
                    xs, views = initial[:2]
                    initial = None
                else:
                    xs, views = _sweep_views(scope, best, step, count)
                try:
                    c = curve(views, bins, min_z=min_z)
                except vision.NoiseError as e:
                    out["reason"] = str(e)
                    return best
                cont = peak_contrast(c["q"], c["se"])
                sig = real_peak(c, min_z) and cont >= MIN_ROBUST_CONTRAST
                out["curves"].append((xs, c["q"], c["bin"], c["z"]))
                if not sig:
                    out["reason"] = "no focus peak above the noise"
                    return best
                out.update(z=c["z"], bin=c["bin"], contrast=max(out["contrast"], cont))
                best, inside = _peak(xs, c["q"])
                if inside:
                    break
            if not inside:
                out["reason"] = f"peak is at the edge of the sweep after {max_shift} shifts"
                return best
            apart = xy_conflict(xs, c)
            if apart:
                out["reason"] = (f"x and y gradients peak {apart:.1f} sweep steps apart (line streaks or strong "
                                 "astigmatism): focus is uncertain")
                return best
            out["ok"] = True
        else:
            xs, views = _sweep_views(scope, best, step, count)
            try:
                cs = curves(views, bins)
            except vision.NoiseError as e:       # the sweep that should confirm the peak says nothing: no verdict
                out.update(ok=False, reason=str(e))
                return best
            fits = [(v[1], v[0], c) for c in cs if (v := _vertex(xs, c["q"]))]
            if not fits:
                out["reason"] = (f"no clear peak in the finer sweep (step {step * 1e6:.0f} um): "
                                 "precision is about the coarser step")
                out["curves"].append((xs, cs[-1]["q"], cs[-1]["bin"], cs[-1]["z"]))
                return best
            t, best, c = max(fits, key=lambda f: f[0])
            out["curves"].append((xs, c["q"], c["bin"], c["z"]))
            out["contrast"] = max(out["contrast"], peak_contrast(c["q"], c["se"]))
    return best


def quick_focus(scope, min_z):
    """Preparation only, inside small_scan; inspection will refocus on the actual target.

    Try the inner six points of the usual nine, centred on wd - 100 um. On weak
    evidence complete the original sweep in focus order without rescanning.
    """
    wd = scope.ro["stage"]["wd"]
    xs = wd + 200e-6 * np.arange(-4, 5)
    lim = scope.limits.get("focus", {})
    if xs[0] < lim.get("min", -np.inf) or xs[-1] > lim.get("max", np.inf):
        return focus_report(scope, steps=(200e-6, 60e-6), n=(9, 5), rsize=50, min_z=min_z)
    start = scope.c.get("focus")
    views = []
    for i in range(1, 8):
        views.append(scope.grab(focus=float(xs[i])).view)
        if i < 6:
            continue
        # One extra point gives the weak, broad peaks a longer baseline.
        try:
            c = curve(views, min_z=min_z)
        except vision.NoiseError:
            continue
        inner = xs[1:i + 1]
        peak, inside = _peak(inner, c["q"])
        contrast = peak_contrast(c["q"], c["se"])
        if (inside and wd - 250e-6 <= peak <= wd + 50e-6 and real_peak(c, max(8, min_z))
                and contrast >= (1.2 if i == 6 else 1.12)
                and not xy_conflict(inner, c) and not scope.ro.get("charging")):
            scope.set(focus=peak)
            return dict(ok=True, focus=peak, contrast=contrast, z=c["z"], reason="")
    views = [scope.grab(focus=float(xs[0])).view] + views + [scope.grab(focus=float(xs[-1])).view]
    return focus_report(scope, steps=(200e-6, 60e-6), n=(9, 5), rsize=50, min_z=min_z,
                        initial=(xs, views, start))


def focus_report(scope, centre=None, steps=(400e-6, 80e-6, 15e-6), n=7, rsize=25, max_shift=4, measure="robust",
                 bins=(2, 4, 8, 16), min_z=6.0, min_contrast=1.25, *, initial=None):
    """Coarse-to-fine focus sweep with an honest verdict.

    measure: "robust" (default) uses the noise-unbiased sharpness (``vision.robust_sharpness``), which still has a
    peak at a few electrons per pixel; "gradient" is the plain gradient energy (``vision.sharpness``), which on a
    shot-noise image only measures the noise. ``n`` may be a number or one number per step.

    Returns {ok, focus, contrast, z, bin, measure, curves, reason}. With the robust measure ``ok`` means that the
    coarse sweep had a peak, inside the sweep, at least ``min_z`` noise sigmas above the median of its curve
    (``min_contrast`` applies to the gradient measure only). When there is no peak the focus control goes back to
    the value it had at the start, instead of to a point picked by noise; ``reason`` says what was missing.
    The gradient measure has no verdict (ok is contrast >= min_contrast) and goes to the best sample like before.
    """
    # With a cached coarse sweep, restore the setting from before its first grab on failure.
    start = initial[2] if initial is not None else scope.c.get("focus")
    best = scope.ro["stage"]["wd"] if centre is None else centre
    ns = list(n) if isinstance(n, (list, tuple)) else [n] * len(steps)
    out = {"ok": False, "focus": best, "contrast": 1.0, "z": 0.0, "bin": None, "measure": measure, "curves": [],
           "reason": ""}
    with small_scan(scope, rsize):
        if measure == "gradient":
            for step, count in zip(steps, ns):
                for _ in range(max_shift):
                    xs, q = _sweep(scope, best, step, count)
                    total = q.sum(1)
                    best, inside = _peak(xs, total)
                    out["contrast"] = max(out["contrast"], float(total.max() / max(np.median(total), 1e-15)))
                    out["curves"].append((xs, total))
                    if inside:
                        break
            out["ok"], out["focus"] = out["contrast"] >= min_contrast, best
            out["reason"] = "" if out["ok"] else "gradient sharpness has no peak"
            scope.set(focus=best)
        elif measure == "robust":
            best = _focus_robust(scope, best, steps, ns, max_shift, bins, min_z, out, initial)
            out["focus"] = best if out["ok"] else (start if start is not None else best)
            scope.set(focus=out["focus"])
        else:
            raise ValueError(f"unknown sharpness measure {measure!r}")
    return out


def focus(scope, centre=None, steps=(400e-6, 80e-6, 15e-6), n=7, rsize=25, max_shift=4, measure="robust", **kw):
    """Coarse-to-fine focus sweep. Returns (focus, contrast); contrast near 1 means no usable peak.

    See ``focus_report`` for the measures and for the full verdict (use it when the reason for a failure matters).
    """
    r = focus_report(scope, centre, steps, n, rsize, max_shift, measure, **kw)
    return r["focus"], r["contrast"]


def auto_levels(scope, lo=0.1, hi=0.9, rounds=8, rsize=50, tol=0.06):
    """Closed-loop contrast and brightness. Returns True once the 1-99 % range is near lo..hi. When it does not get
    there, the setting that came closest is restored (1 write), not left wherever the last step went.

    The response fitted to the live frames of 2026-12-15 is ``out = 0.5 + g * (signal - 0.5) + brightness / 100`` with
    g = exp(CONTRAST_LOG_GAIN * contrast). So the contrast step is logarithmic in the wanted gain, and the
    brightness also undoes the shift that the new gain causes around mid grey.
    """
    best = None
    with small_scan(scope, rsize):
        for _ in range(rounds):
            p1, p99, dark, bright = vision.levels(scope.grab().view)
            err = abs(p1 - lo) + abs(p99 - hi) + dark + bright
            if best is None or err < best[0]:
                best = (err, scope.c["contrast"], scope.c["brightness"])
            if abs(p1 - lo) < tol and abs(p99 - hi) < tol:
                return True
            span = p99 - p1
            gain = float(np.clip((hi - lo) / max(span, 1e-3), 0.5, 2.0))
            if dark > 0.01 and bright > 0.01:
                gain = 0.6
            elif dark > 0.01 or bright > 0.01:      # clipped on one side: the true span is unknown, so only shift
                gain = min(gain, 1.0)
            c0, b0 = scope.c["contrast"], scope.c["brightness"]
            c1 = _clamp(scope, "contrast", c0 + math.log(gain) / CONTRAST_LOG_GAIN)
            gain = math.exp(CONTRAST_LOG_GAIN * (c1 - c0))          # what the (clamped) step will really do
            mid = 0.5 + gain * ((p1 + p99) / 2 - 0.5 - b0 / 100) + b0 / 100          # expected after that step
            scope.set(contrast=c1, brightness=_clamp(scope, "brightness", b0 + 100 * ((lo + hi) / 2 - mid)))
        if best:
            scope.set(contrast=best[1], brightness=best[2])
    return False


def _clamp(scope, key, value):
    lim = scope.limits.get(key, {})
    return float(np.clip(value, lim.get("min", 0), lim.get("max", 100)))


# ---- astigmatism
def line_split(scope, centre, step, n, diagonal):
    """(distance between the two line foci, their midpoint, contrast of the weaker curve)."""
    xs, q = _sweep(scope, centre, step, n, diagonal)
    (fa, ina), (fb, inb) = _peak(xs, q[:, 0]), _peak(xs, q[:, 1])
    contrast = float((q.max(0) / np.maximum(np.median(q, 0), 1e-15)).min())
    return fa - fb, (fa + fb) / 2, contrast if ina and inb else 0.0


def stigmate(scope, centre, step=20e-6, n=25, trial=0.2, rounds=2, rsize=25, min_contrast=1.2):
    """Null the line-focus split with stigX, then with stigY (scan rotated 45 degrees).

    Needs edges in two perpendicular directions in view. Returns {stigX, stigY, focus, ok}.
    """
    f, ok = centre, True
    srot = scope.c.get("srot", 0.0)
    with small_scan(scope, rsize):
        try:
            for key, diagonal in (("stigX", False), ("stigY", True)):
                scope.set(srot=math.pi / 4 if diagonal else 0.0)
                x0 = scope.c[key]
                d0, f0, c0 = line_split(scope, f, step, n, diagonal)
                x1 = x0 + (trial if x0 + trial <= 1 else -trial)
                scope.set(**{key: x1})
                d1, _, c1 = line_split(scope, f0 if c0 else f, step, n, diagonal)
                if min(c0, c1) < min_contrast or abs(d1 - d0) < step / 2:
                    scope.set(**{key: x0})
                    ok = False
                    continue
                slope, x, f = (d1 - d0) / (x1 - x0), x0 - d0 * (x1 - x0) / (d1 - d0), f0
                for _ in range(rounds):
                    x = float(np.clip(x, -1, 1))
                    scope.set(**{key: x})
                    d, mid, c = line_split(scope, f, step / 3, n, diagonal)
                    if c < min_contrast:
                        break
                    x, f = x - d / slope, mid
                scope.set(**{key: float(np.clip(x, -1, 1))})
        finally:
            scope.set(srot=srot, focus=f)
    return {"stigX": scope.c["stigX"], "stigY": scope.c["stigY"], "focus": f, "ok": ok}


# ---- aperture and stigmator centre, from the panel meters
def meter(scope, panel_key, **controls):
    scope.set(**controls)
    text = scope.wait(0.1)["panel"][panel_key]
    m = re.search(r"≈\s*([\d.]+)\s*px", text)
    if not m:
        raise ValueError(f"no meter value in {panel_key}: {text!r}")
    return float(m.group(1))


def null_meter(scope, panel_key, kx, ky, steps=(0.3, 0.1)):
    """The meter is a cone c*|p - a|; five readings give the apex a. Returns the remaining reading."""
    x, y = scope.c[kx], scope.c[ky]
    for h in steps:
        x, y = float(np.clip(x, -1 + h, 1 - h)), float(np.clip(y, -1 + h, 1 - h))
        e0, xp, xm, yp, ym = (meter(scope, panel_key, **{kx: x + dx, ky: y + dy}) ** 2
                              for dx, dy in ((0, 0), (h, 0), (-h, 0), (0, h), (0, -h)))
        c2 = (xp + xm - 2 * e0) / (2 * h * h)
        if c2 <= 0:
            raise RuntimeError(f"{panel_key} does not follow {kx}/{ky}")
        x = float(np.clip(x + (xm - xp) / (4 * c2 * h), -1, 1))
        y = float(np.clip(y + (ym - yp) / (4 * c2 * h), -1, 1))
    return meter(scope, panel_key, **{kx: x, ky: y})


def align_column(scope):
    return {"aperture": null_meter(scope, "apMeta", "apX", "apY"),
            "stig_centre": null_meter(scope, "scMeta", "scX", "scY")}


def align_fast(scope, steps=(0.3, 0.08), limits=(1.5, 1.5)):
    """Aperture and stigmator centring nulled together: each write moves both pairs and one reply shows both meters, so a
    round costs 5 writes instead of 10. Both meters are cones c*|p - a|, in pixels: use it at the working magnification.
    A second, finer round only while a reading is above ``limits`` [px]. The start values come back after a failure.
    Uncorrected, focus moved the image by 9 nm/um and the stigmator by up to 0.7 um (gap-particle, 2026-12-17)."""
    pairs = (("apMeta", "apX", "apY"), ("scMeta", "scX", "scY"))
    if not all(k in scope.limits and k in scope.c for _, x, y in pairs for k in (x, y)):
        return {"ok": False, "reason": "no alignment controls"}
    start = {k: scope.c[k] for _, x, y in pairs for k in (x, y)}

    def read(values):
        scope.set(**{k: float(np.clip(v, -1, 1)) for k, v in values.items()})
        panel = scope.wait(0.1)["panel"]
        got = [re.search(r"≈\s*([\d.]+)\s*px", panel.get(m, "")) for m, _, _ in pairs]
        if not all(got):
            raise ValueError("no meter value")
        return [float(g.group(1)) for g in got]

    at, before, now = dict(start), None, None
    try:
        for h in steps:
            for _, x, y in pairs:
                for k in (x, y):
                    at[k] = float(np.clip(at[k], -1 + h, 1 - h))
            shifts = ((0, 0), (h, 0), (-h, 0), (0, h), (0, -h))
            rows = np.array([read({k: at[k] + d for _, x, y in pairs for k, d in ((x, dx), (y, dy))}) for dx, dy in shifts]) ** 2
            before = before or np.sqrt(rows[0]).tolist()
            for i, (_, x, y) in enumerate(pairs):
                e0, xp, xm, yp, ym = rows[:, i]
                c2 = ((xp + xm - 2 * e0) + (yp + ym - 2 * e0)) / (4 * h * h)
                if c2 <= 0:
                    raise ValueError("meter does not follow the control")
                at[x] = float(np.clip(at[x] + (xm - xp) / (4 * c2 * h), -1, 1))
                at[y] = float(np.clip(at[y] + (ym - yp) / (4 * c2 * h), -1, 1))
            now = read(at)
            if all(v <= lim for v, lim in zip(now, limits)):
                break
        if not all(v <= b for v, b in zip(now, before)):
            raise ValueError("alignment did not improve")
    except ValueError as exc:
        scope.set(**start)
        return {"ok": False, "reason": str(exc), "before": before, "after": now}
    return {"ok": True, "before": before, "after": now, **at}
