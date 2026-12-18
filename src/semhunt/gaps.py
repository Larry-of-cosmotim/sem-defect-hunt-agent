"""Offline planning and shared acquisition helpers for a squared-up MEMS survey."""
import math

from semhunt import regions, signal, survey, tune

SEARCH_MAG = 1400               # 0.089 um/px: a 0.5 um particle is 5.6 px across
# Stigmator change / first pair (um^2) at focus +-40 um and a working distance of 10.96 mm: 21 live corrections, rms error 0.03
# (2026-12-17). The pair grows with the beam angle squared, so it scales with 1 / wd^2. The scored sample needed about twice the
# usual change; the blind trial steps saw no response there and gave up ("target not sharp").
STIG_PRIOR, STIG_PRIOR_WD = ((9.0, 0.0), (0.0, -8.9)), 10.96e-3
SURFACE_OFFSET = -84e-6         # m, true focus minus wd on the MEMS sensor: midway between the line foci of 22 runs
LINE_FOCUS = 40e-6              # m from there: the sweep found a line focus (they lie about 76 um away)
MIN_SEARCH_MAG = 1000           # 0.124 um/px: 4 px across, not lower
SAFE_DOSE_RATE = 7e-4           # C/m2/s, docs/CHARGING.md
MARGIN = 6e-6                   # m added around the found areas: covers the finger-tip gaps if the finder stops short
MAX_TILES = 30
FOCUS_WRITES = 16               # allowance for the refocus at the search magnification
CURRENT_STEPS = 2               # most spot steps down if a tile shows charging


def describe(area, to_stage, pixel):
    """A FingerArea of the survey mosaic in stage coordinates and um."""
    x0, y0, x1, y1 = area.bbox
    (xa, ya), (xb, yb) = to_stage(x0, y0), to_stage(x1, y1)
    um = pixel * 1e6
    return {"finger_axis": "X" if area.axis == "u" else "Y",
            "x": sorted([xa, xb]), "y": sorted([ya, yb]), "n_gaps": area.n_gaps,
            "pitch_um": area.pitch_px * um, "gap_um": area.gap_px * um,
            "gap_range_um": [g * um for g in area.gap_range_px], "gap_length_um": area.length_px * um}


def search_mag(scope):
    """The search magnification, held under the dose rate at which samples were seen to charge."""
    mag, rate = SEARCH_MAG, signal.dose_rate(scope)           # read at the current magnification
    if rate:
        mag = min(mag, scope.ro["mag"] * math.sqrt(SAFE_DOSE_RATE / rate))
    return max(float(math.floor(mag)), MIN_SEARCH_MAG)


def plan_tiles(areas, mag, hfw_times_mag, here, margin=MARGIN, overlap=.1):
    """[{x, y, area}] over every finger area, the area nearest ``here`` first. Image axes are the stage axes."""
    width = hfw_times_mag / mag
    tiles, at, left = [], here, list(range(len(areas)))
    while left:
        def far(i):
            return math.dist(at, [sum(areas[i]["x"]) / 2, sum(areas[i]["y"]) / 2])
        i = min(left, key=far)
        left.remove(i)
        a = areas[i]
        for x, y in survey.grid((a["x"][0] - margin, a["x"][1] + margin), (a["y"][0] - margin, a["y"][1] + margin),
                                width, width * 0.75, overlap=overlap, start=at):
            tiles.append({"x": x, "y": y, "area": i})
        at = (tiles[-1]["x"], tiles[-1]["y"])
    return tiles


def refocus(scope, out):
    """A short sweep on the first tile. The reduced area concentrates the dose, so it is kept large.

    The finger edges all run along the image rows, so with an astigmatic beam they are sharpest at a LINE focus. In 22 live
    runs the sweep ended at focus - wd of about -8, -85 or -160 um; the outer two (11 runs) are the line foci, true focus is
    half-way, and 5 of the 8 runs that found or kept no candidate had searched there. So a result near a line focus is replaced."""
    r = tune.focus_report(scope, centre=scope.c["focus"], steps=(40e-6, 12e-6), n=5, rsize=60)
    out["refocus"] = {k: r[k] for k in ("ok", "focus", "contrast", "z", "reason")}
    surface = scope.ro["stage"]["wd"] + SURFACE_OFFSET
    if abs(scope.c["focus"] - surface) > LINE_FOCUS:
        out["refocus"]["line_focus"] = scope.c["focus"]
        scope.set(focus=surface)
    scope.refresh()
    for _ in range(4):
        if not scope.ro.get("charging"):
            break
        scope.wait(2.0)


def finger_areas(image, pixel):
    """The combs; a second look with wider limits when none is found (one sensor of 42 has a pitch of 19.9 um, limit 20)."""
    return (regions.find_finger_gaps(image, pixel)
            or regions.find_finger_gaps(image, pixel, max_gap_m=17e-6, max_pitch_m=26e-6))


def plan(scope, frames, out, writes_left, *, overlap=.1):
    """Fill the collector summary and return the magnification and ordered tiles."""
    pixel = frames[0].pixel
    image, to_stage = survey.mosaic(frames, pixel)
    out["areas"] = [describe(a, to_stage, pixel) for a in finger_areas(image, pixel)]
    if not out["areas"]:
        out["stopped"] = "no finger gaps found in the survey"
        return None, []

    mag = search_mag(scope)
    hfw_times_mag = scope.ro["hfw"] * scope.ro["mag"]
    here = (scope.c["stageX"], scope.c["stageY"])
    tiles = plan_tiles(out["areas"], mag, hfw_times_mag, here, overlap=overlap)
    most = min(MAX_TILES, writes_left - 1)
    if len(tiles) > most and mag > MIN_SEARCH_MAG:
        mag = float(MIN_SEARCH_MAG)
        tiles = plan_tiles(out["areas"], mag, hfw_times_mag, here, overlap=overlap)
        out["notes"].append("search magnification lowered to fit the tiles into the limits")
    if len(tiles) > most:
        out["notes"].append(f"{len(tiles)} tiles planned, only the first {max(most, 0)} fit")
    out["search"] = {"mag": mag, "pixel_m": hfw_times_mag / mag / frames[0].img.shape[1]}
    out["tiles_planned"] = tiles
    return mag, tiles


def blob_shape(img, pixel, reach=1.5e-6):
    """Second moments of the particle nearest the frame centre in a horizontal gap: (major, minor, u, v, snr), metres and
    pixels, or None. An astigmatic beam smears a round particle into a line that turns by 90 degrees through focus."""
    from scipy import ndimage as ndi
    import numpy as np

    a = np.asarray(img, dtype=np.float32)
    h, w = a.shape
    ry, rx, pad = int(.75e-6 / pixel), int(reach / pixel), int(2 * reach / pixel)
    if ry < 3 or 2 * ry > h or 2 * pad > w:
        return None
    s = ndi.gaussian_filter(a, max(.7, .05e-6 / pixel))
    win = s[h//2-ry:h//2+ry, w//2-pad:w//2+pad]
    row = np.median(win, axis=1)
    full = np.median(s[:, w//2-pad:w//2+pad], axis=1)   # gap and finger levels from the whole frame height
    lo, hi = np.percentile(full, [5, 90])
    inside = row < lo + .35 * (hi - lo)                # gap rows only: no finger edge, no finger
    d = (win - row[:, None]) * inside[:, None]
    if inside.sum() < 3 or hi <= lo:
        return None
    noise = max(1.4826 * float(np.median(np.abs(d[inside]))), .02 * float(hi - lo))      # a gap clipped to black has no noise
    core = d[:, pad-rx:pad+rx]
    peak = float(core.max())
    labels, _ = ndi.label(d > max(.4 * peak, 2 * noise))
    cy, cx = np.unravel_index(core.argmax(), core.shape)
    k = labels[cy, cx + pad - rx]
    if not k:
        return None
    y, x = np.where(labels == k)
    weight = d[y, x]
    mx, my = np.average(x, weights=weight), np.average(y, weights=weight)
    cov = np.cov(np.vstack([x, y]), aweights=weight) if len(x) > 3 else np.eye(2)
    small, big = np.sqrt(np.maximum(np.linalg.eigvalsh(cov), 1/12)) * 4 * pixel
    return float(big), float(small), float(w//2-pad+mx), float(h//2-ry+my), peak / noise


def blob_axes(shape_frame, pixel, at, reach=.8e-6):
    """(p, q) = ((Sxx - Syy) / 2, Sxy) in um^2 of the particle near pixel ``at``, from the pixels above 40 % of its peak."""
    from scipy import ndimage as ndi
    import numpy as np

    a = ndi.gaussian_filter(np.asarray(shape_frame, dtype=np.float32), max(.7, .05e-6 / pixel))
    r, (u, v) = int(reach / pixel), (int(round(at[0])), int(round(at[1])))
    r = min(r, u, v, a.shape[1] - 1 - u, a.shape[0] - 1 - v)
    if r < 5:
        return None
    row = np.median(a[v-r:v+r+1, max(0, u-4*r):u+4*r+1], axis=1)
    d = a[v-r:v+r+1, u-r:u+r+1] - row[:, None]
    near = d[r-max(2, r//4):r+max(2, r//4)+1, r-max(2, r//4):r+max(2, r//4)+1]
    labels, _ = ndi.label(d > .4 * near.max())
    iy, ix = np.unravel_index(near.argmax(), near.shape)
    k = labels[r-max(2, r//4)+iy, r-max(2, r//4)+ix]
    y, x = np.where(labels == k)
    if not k or len(x) < 6:
        return None
    c = np.cov(np.vstack([x, y]), aweights=d[y, x]) * (pixel * 1e6) ** 2
    return float(c[0, 0] - c[1, 1]) / 2, float(c[0, 1])


def averaged(look, focus, n=2):
    """Same controls, no extra writes. Only for a stationary aligned field."""
    import copy
    import numpy as np

    frame = copy.copy(look(focus))
    if n > 1:
        frame.img = np.mean([frame.img] + [look(focus).img for _ in range(n-1)], axis=0, dtype=np.float32)
    return frame


def edge_widths(img):
    """Squared edge-width proxies: long finger sides and (when visible) tips.

    Integrated squared derivative of a Gaussian-blurred step scales as 1/sigma.
    Average along the edge before differentiating, and reject weak projections.
    """
    import numpy as np
    from scipy.ndimage import gaussian_filter1d

    rows, cols = img.mean(axis=1), img.mean(axis=0)
    contrast = max(np.ptp(rows), np.ptp(cols))
    widths = []
    for profile in (rows, cols):
        span = np.ptp(profile)
        g = gaussian_filter1d(profile, 1.5, order=1)
        energy = np.dot(g, g)
        widths.append(float((span**2 / energy)**2) if span > .18*contrast and energy > 0 else None)
    return widths


def joint_focus(look, centre, step=26e-6):
    """Independent symmetric check after correction. Reject a lone sharp line
    if the particle still rotates strongly or perpendicular edge peaks disagree."""
    import numpy as np

    widths, axes, sizes = [], [], []
    for sign in (-1, 0, 1):
        fr = averaged(look, centre + sign*step)
        widths.append(edge_widths(fr.img))
        b = blob_shape(fr.img, fr.pixel)
        axes.append(blob_axes(fr.img, fr.pixel, b[2:4]) if b and b[4] >= 5 else None)
        sizes.append(b[0]**2 + b[1]**2 if b and b[4] >= 5 else None)

    def vertex(values):
        if None in values:
            return None
        l, m, r = values
        curvature = l + r - 2*m
        if curvature <= .06*m or abs(l-r) > 2*curvature:
            return None
        return step * (l-r) / (2*curvature)

    side, tip = map(vertex, zip(*widths))
    particle = vertex(sizes)
    delta = None if None in axes else float(np.linalg.norm(np.subtract(axes[2], axes[0])))
    out = dict(side=side, tip=tip, particle=particle, rotation=delta, ok=False)
    if side is None or delta is None or delta > .005:
        return out
    if tip is not None and abs(tip-side) > 14e-6:
        return out
    if particle is not None and abs(particle-side) > 18e-6:
        return out
    shift = (side+tip)/2 if tip is not None else side
    if particle is not None:
        shift = .75*shift + .25*particle
    return dict(out, ok=True, focus=centre+shift)


def correct_stigmator(scope, look, focus, offset=40e-6, trial=.01, room=lambda writes: True, average=False, prior=None):
    """Null the astigmatism on the particle itself. Frames at focus +- offset: the difference of their (p, q) is
    proportional to the stigmator error (see stig.py). One trial step of stigX and one of stigY calibrate the 2 x 2 gain.
    Kept only if a check pair confirms it. Returns a dict for the log; the old values stay after any failure."""
    import numpy as np

    keys = ("stigX", "stigY")
    if not all(k in scope.limits and k in scope.c for k in keys):
        return {"ok": False, "reason": "no stigmator control"}
    start = np.array([float(scope.c[k]) for k in keys])
    lo, hi = (np.array([scope.limits[k][e] for k in keys], dtype=float) for e in ("min", "max"))
    out = {"ok": False, "start": start.tolist(), "pairs": []}

    def write(s, at_focus=focus + offset):  # combine controls in one write
        scope.set(**{k: float(x) for k, x in zip(keys, np.clip(s, lo, hi))}, focus=at_focus)

    def pair(repeat=False):
        got = []
        for sign in (1, -1):
            frame = averaged(look, focus + sign * offset, 2 if repeat else 1)
            shape = blob_shape(frame.img, frame.pixel)
            axes = blob_axes(frame.img, frame.pixel, shape[2:4]) if shape and shape[4] >= 5 else None
            if axes is None:
                return None
            got.append(axes)
        m = np.array(got[0]) - got[1]
        out["pairs"].append([round(float(x), 4) for x in m])
        return m

    def stop(reason):
        write(start, focus)
        out["reason"] = reason
        return out

    if not room(16):
        return stop("budget")
    base = pair()
    if base is None:
        return stop("particle lost off focus")
    size = float(np.hypot(*base))
    first = None
    if prior is not None and room(12):                 # known response: jump at once, keep it when the split falls by half
        guess = np.clip(start + np.asarray(prior, dtype=float) @ base, lo * .97, hi * .97)
        write(guess)
        m = pair(average)
        out["prior"] = None if m is None else round(float(np.hypot(*m)) / max(size, 1e-12), 3)
        if m is not None and np.hypot(*m) < .5 * size:
            first, gain = (m, guess), -np.linalg.inv(np.asarray(prior, dtype=float))
    if first is None:
        gain, tries = np.zeros((2, 2)), 0
        for i in range(2):
            while True:                                    # the strength is unknown: grow or shrink the step until it tells
                tries += 1
                if not room(8):
                    return stop("budget")
                if tries > 6:
                    return stop("no usable trial step")
                step = np.zeros(2)
                step[i] = trial if start[i] + trial <= hi[i] else -trial
                write(start + step)
                m = pair()
                change = None if m is None else float(np.hypot(*(m - base)))
                if change is None:
                    trial /= 4
                elif change < .25 * size and trial < .15:
                    trial *= min(4., max(2., .6 * size / max(change, 1e-6)))
                else:
                    break
            gain[:, i] = (m - base) / step[i]
    if np.linalg.cond(gain) > 8:
        return stop("stigmator response unclear")
    if size < 1e-8:
        return stop("no measurable astigmatism")
    best, left, at = None, base, start
    if first is not None:
        left, at = first
        best = (float(np.hypot(*left)), at)
    for _ in range(6):
        if best is not None and best[0] < .04 * size:
            break
        jump = -np.linalg.solve(gain, left)
        if not room(4):
            if best is None:
                return stop("budget")
            break
        # Live corrections need 0.36 to 0.55 of the control's range of +-1: a limit of 0.5 here stopped three runs at 7 to 14 %.
        if np.abs(at + jump - start).max() > 1.2 or np.any(at + jump < lo) or np.any(at + jump > hi):
            break
        previous = left
        at = at + jump
        write(at)
        left = pair(average and room(12))
        if left is None:
            break
        # Secant update in the measured direction: strong blur clips the
        # calibration particle, so the near-null gain can differ substantially.
        if np.dot(jump, jump) > 1e-5 and np.linalg.norm(left) < np.linalg.norm(previous):
            updated = gain + np.outer(left - previous - gain @ jump, jump) / np.dot(jump, jump)
            if np.linalg.cond(updated) < 5:
                gain = updated
        if best is None or np.hypot(*left) < best[0]:
            best = (float(np.hypot(*left)), at)
        if np.hypot(*left) < .04 * size:              # live: 4 % left is accepted as sharp (2 of 2), 7 % and more refused (6 of 6)
            break
    if best is None or best[0] > .6 * size:
        return stop("no setting better than the start")
    at = best[1]
    write(at, focus)
    out.update(ok=True, end=at.tolist(), residual=best[0] / size, trial=trial)
    return out


def least_confusion(rows):
    """Focus where a round particle is smallest, from [(focus, major, minor, u, v, snr)]. For any astigmatism the sum of the
    squared widths is a parabola in focus whose vertex is true focus, halfway between the two line foci. Returns
    (focus, (u, v) predicted there) or None. The vertex may lie one step outside the sweep, not farther."""
    import numpy as np

    rows = [r for r in rows if r[5] >= 5]
    if len(rows) < 4:
        return None
    t = np.array(rows, dtype=float)
    size = t[:, 1]**2 + t[:, 2]**2                     # far from focus the faint ends are cut off: keep to the middle
    near = t[np.abs(t[:, 0] - t[size.argmin(), 0]) < 65e-6]
    f, big, small, u, v, snr = (near if len(near) >= 3 else t).T
    f0, unit = f.mean(), 1e-4
    x, y, weight = (f - f0) / unit, (big**2 + small**2) * 1e12, np.sqrt(np.minimum(snr, 15))
    c = np.polyfit(x, y, 2, w=weight)
    if c[0] <= 0:
        return None
    best = -c[1] / (2 * c[0])
    step = np.median(np.diff(np.sort(x)))
    if not x.min() - step <= best <= x.max() + step:
        return None
    at = [float(np.polyval(np.polyfit(x, q, 1, w=weight), best)) for q in (u, v)]
    return float(f0 + best * unit), tuple(at)


def true_focus(look, start, lo, hi, step=30e-6, extra=3):
    """Sweep ``look(focus) -> Frame`` around ``start``; when the smallest image is near an end of the sweep, go on past
    that end. Returns (least_confusion result or None, rows)."""
    rows, done = [], []

    def add(f):
        f = float(min(max(f, lo), hi))
        if f not in done:
            done.append(f)
            frame = look(f)
            shape = blob_shape(frame.img, frame.pixel)
            if shape and shape[4] >= 5:
                rows.append((f, *shape))

    for i in range(-3, 4):
        add(start + i * step)
    # A faint elongated object clipped at a sweep endpoint can look
    # smaller than the actual particle. Prefer an interior bracketed minimum.
    inner = sorted(rows)[1:-1]
    if len(inner) >= 4:
        fit = least_confusion(inner)
        if fit and inner[0][0] < fit[0] < inner[-1][0]:
            return fit, rows
    for _ in range(extra):
        if not rows:
            break
        best = min(rows, key=lambda r: r[1]**2 + r[2]**2)[0]
        if best - min(done) < 1.5 * step:
            add(min(done) - step)
        elif max(done) - best < 1.5 * step:
            add(max(done) + step)
        else:
            break
    return least_confusion(rows), rows
