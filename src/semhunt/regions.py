"""Region-first defect finders: find the named structure, then look inside it.

Pure functions on a 2-D numpy image. Positions are full-frame pixels (u = column, v = row); pass `pixel`
(metres per pixel) to get physically meaningful size limits, and use Frame.to_stage(u, v) for the stage.

- find_cracks: compact, near-saturated, rectangular pads, then a thin dark line inside each.
- find_lens_defects: large bright discs (circle fit, the disc may be cut by the frame), then compact dark or
  bright blobs inside each, classed "square" or "round" by fitting both blurred shapes to the pixels. `level` is
  the signed difference from the lens (docs/LENS_SQUARES.md).
- find_finger_gaps: comb-finger areas, seen as a stack of thin parallel dark gaps at a regular pitch
  (docs/GAP_PARTICLE.md). Give it a stitched mosaic so that a comb cut by tile edges stays whole.

Sizes in metres assume survey frames (mag 300, about 0.4 um/px). The confidences are heuristic scores in
[0, 1] for ranking; they are not probabilities.
"""
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.special import erf, erfc

DEFAULT_PIXEL = 0.4134e-6       # survey pixel at mag 300


@dataclass(frozen=True)
class Pad:
    u: float
    v: float
    bbox: tuple[int, int, int, int]     # x0, y0, x1, y1 (exclusive)
    level: float
    rectangularity: float               # area / smallest enclosing rectangle, 1 = rectangle
    touches_border: bool


@dataclass(frozen=True)
class Crack:
    u: float                # midpoint
    v: float
    length_px: float
    width_px: float
    contrast: float         # (pad level - line level) / pad level
    confidence: float
    pad: Pad


@dataclass(frozen=True)
class Disc:
    u: float                # centre; may lie outside the frame
    v: float
    radius: float
    level: float            # median inside
    background: float       # median outside


@dataclass(frozen=True)
class Blob:
    u: float
    v: float
    shape: str              # "square" or "round"
    size_px: float          # square: side; round: diameter (from the model fit)
    shape_evidence: float   # squared-error gain of the square over the disc model, in noise variances
    solidity: float
    contrast: float         # (disc level - blob level) / (disc level - background)
    confidence: float
    touches_border: bool    # cut by the frame: the centre is then biased inwards
    disc: Disc
    level: float = 0.0      # signed (blob - lens) / (disc level - background): < 0 darker, > 0 brighter than the lens
    central: bool = False   # on the disc's centre without a clear square fit: the lens's own central zone


def _clip01(x):
    return float(min(1.0, max(0.0, x)))


def _noise(a):
    """Robust pixel noise from horizontal differences."""
    return float(np.median(np.abs(np.diff(a[::2], axis=1)))) * 1.4826 / np.sqrt(2)


def rectangularity(mask):
    """Area over the area of the smallest rectangle (any angle) around the mask."""
    yy, xx = np.nonzero(mask)
    if len(xx) < 3:
        return 0.0
    best = np.inf
    for t in np.radians(np.arange(0, 90, 3)):
        p = xx * np.cos(t) + yy * np.sin(t)
        q = -xx * np.sin(t) + yy * np.cos(t)
        best = min(best, (np.ptp(p) + 1) * (np.ptp(q) + 1))
    return float(len(xx) / best)


def _solidity(mask):
    """Area over convex hull area."""
    from scipy.spatial import ConvexHull

    yy, xx = np.nonzero(mask)
    corners = np.concatenate([np.column_stack([xx + dx, yy + dy]) for dx in (-.5, .5) for dy in (-.5, .5)])
    return float(len(xx) / ConvexHull(corners).volume)


# ---------------------------------------------------------------------------------------------------------
# Pads and cracks

def find_pads(img, pixel=DEFAULT_PIXEL, side_m=(25e-6, 100e-6)):
    """Compact, near-saturated, roughly rectangular bright regions. Traces narrower than 0.9 x the smallest pad are cut off.
    For a pad cut by the frame, only the side running along that edge has to reach the smallest size."""
    a = np.asarray(img, float)
    s = ndi.gaussian_filter(a, 2.0)
    bg, top = float(np.median(s)), float(np.percentile(s, 99.5))
    if top - bg <= max(3 * _noise(a), 0.1 * abs(top)):
        return []
    # The median is the pad level itself when pads fill most of the view, so take the low end as the floor then.
    if top - bg < 0.2 * top:
        bg = float(np.percentile(s, 5))
    mask = ndi.binary_fill_holes(s > bg + 0.6 * (top - bg))
    lo, hi = side_m[0] / pixel, side_m[1] / pixel
    k = max(3, int(0.9 * lo))
    opened = ndi.maximum_filter(ndi.minimum_filter(mask.astype(np.uint8), k, mode="nearest"), k, mode="nearest")
    labels, _ = ndi.label(opened & mask)
    h, w = a.shape
    out = []
    for i, (ys, xs) in enumerate(ndi.find_objects(labels), 1):
        m = labels[ys, xs] == i
        bh, bw = m.shape
        cut_x = xs.start == 0 or xs.stop == w           # cut by the left or right edge
        cut_y = ys.start == 0 or ys.stop == h
        border = cut_x or cut_y
        if max(bw, bh) > hi or (bw < lo and not cut_x) or (bh < lo and not cut_y):
            continue
        if max(bw, bh) > (3.0 if border else 1.6) * min(bw, bh):
            continue
        fill = rectangularity(m)
        if fill < 0.85:
            continue
        yy, xx = np.nonzero(m)
        out.append(Pad(float(xx.mean() + xs.start), float(yy.mean() + ys.start),
                       (xs.start, ys.start, xs.stop, ys.stop), float(np.median(s[ys, xs][m])), fill, border))
    return out


def find_crack(img, pad, margin=6, min_length=15):
    """The best thin dark line inside one pad, or None."""
    x0, y0, x1, y1 = pad.bbox
    a = np.asarray(img[y0:y1, x0:x1], float)
    s = ndi.gaussian_filter(a, 1.0)
    inside = np.zeros(a.shape, bool)
    inside[margin:-margin, margin:-margin] = True        # stay clear of the pad's own dark surround
    inside &= ndi.binary_erosion(ndi.binary_fill_holes(s > 0.5 * pad.level), iterations=margin, border_value=1)
    if inside.sum() < 100:
        return None
    level = float(np.median(s[inside]))
    drop = level - s
    noise = float(np.median(np.abs(drop[inside]))) * 1.4826
    dark = inside & (drop > max(5 * noise, 0.12 * level))
    labels, _ = ndi.label(ndi.binary_dilation(dark, np.ones((5, 5))), structure=np.ones((3, 3)))
    labels = labels * dark                               # short gaps in the line are bridged
    best = None
    for i, sl in enumerate(ndi.find_objects(labels), 1):
        if sl is None:
            continue
        yy, xx = np.nonzero(labels[sl] == i)
        if len(xx) < min_length:
            continue
        pts = np.column_stack([xx + sl[1].start, yy + sl[0].start]).astype(float)
        mean = pts.mean(0)
        axes = np.linalg.svd(pts - mean, full_matrices=False)[2]
        along, across = (pts - mean) @ axes[0], (pts - mean) @ axes[1]
        length = float(np.ptp(along)) + 1
        width = len(pts) / length
        if length < min_length or length < 4 * width or width > 12 or across.std() > 4:
            continue
        mid = mean + axes[0] * (along.max() + along.min()) / 2
        contrast = float(drop[labels == i].mean() / level)
        conf = _clip01(contrast / 0.3) * _clip01((length / width - 3) / 6) * _clip01((pad.rectangularity - .8) / .15)
        c = Crack(float(mid[0] + x0), float(mid[1] + y0), length, float(width), contrast, conf, pad)
        if best is None or c.confidence * c.length_px > best.confidence * best.length_px:
            best = c
    return best


def find_cracks(img, pixel=DEFAULT_PIXEL):
    """One crack at most per pad, best first."""
    found = [find_crack(img, p) for p in find_pads(img, pixel)]
    return sorted((c for c in found if c), key=lambda c: -c.confidence)


# ---------------------------------------------------------------------------------------------------------
# Lens discs and blobs

def _despeckle(a):
    """Remove the one-row scan streaks."""
    return ndi.median_filter(a, size=(3, 1))


def _deband(a, k=5.0):
    """Remove sudden row-to-row brightness steps (scan bands); slow shading and structures stay."""
    diff = np.sort(np.diff(a, axis=0), axis=1)
    n = diff.shape[1]
    d = diff[:, n // 4: n - n // 4].mean(axis=1)        # trimmed mean: a median sticks to the quantisation steps
    dev = np.abs(d - np.median(d))
    jumps = dev > k * max(float(np.median(dev)) * 1.4826, 1e-9)
    return a - np.concatenate([[0.0], np.cumsum(np.where(jumps, d, 0.0))])[:, None]


def _fit_circle(x, y):
    m = np.column_stack([x, y, np.ones_like(x)])
    c = np.linalg.lstsq(m, x * x + y * y, rcond=None)[0]
    u, v = c[0] / 2, c[1] / 2
    return u, v, float(np.sqrt(max(c[2] + u * u + v * v, 0)))


def _robust_circle(x, y, tol, tries=200):
    """Circle through most of the outline points; a notch or a touching structure must not bend the fit.
    Returns (u, v, radius, inliers, residuals)."""
    rng = np.random.default_rng(0)                      # fixed seed: same image, same answer
    best = np.ones(len(x), bool)
    most = 0
    for _ in range(tries):
        i = rng.choice(len(x), 3, replace=False)
        u, v, r = _fit_circle(x[i], y[i])
        near = np.abs(np.hypot(x - u, y - v) - r) <= tol
        if near.sum() > most:
            best, most = near, near.sum()
    for _ in range(3):
        u, v, r = _fit_circle(x[best], y[best])
        res = np.abs(np.hypot(x - u, y - v) - r)
        best = res <= tol
        if best.sum() < 3:
            break
    return u, v, r, best, res


def _otsu(values):
    hist, edges = np.histogram(values, 256)
    mid = (edges[:-1] + edges[1:]) / 2
    w = np.cumsum(hist)
    m = np.cumsum(hist * mid)
    var = (m[-1] * w - m * w[-1]) ** 2 / np.maximum(w * (w[-1] - w), 1)
    return float(mid[np.argmax(var)])


def find_discs(img, pixel=DEFAULT_PIXEL, radius_m=(60e-6, 300e-6)):
    """Large bright discs. A circle is fitted to the region's outline away from the frame border."""
    step = 4
    a = _deband(_despeckle(np.asarray(img, float)))
    h, w = a.shape
    s = ndi.gaussian_filter(a, 2.0)[step // 2::step, step // 2::step]
    out = []
    thr = _otsu(s)
    mask = ndi.binary_opening(s > thr, iterations=1)
    labels, n = ndi.label(ndi.binary_fill_holes(mask))
    for i in range(1, n + 1):
        region = labels == i
        if region.sum() < 300:
            continue
        edge = region & ~ndi.binary_erosion(region, border_value=1)     # frame-border pixels are not outline
        edge[[0, -1], :] = False
        edge[:, [0, -1]] = False
        yy, xx = np.nonzero(edge)
        if len(xx) < 30:
            continue
        x, y = xx * step + step / 2, yy * step + step / 2
        u, v, r, keep, res = _robust_circle(x, y, 1.5 * step)
        if not radius_m[0] / pixel <= r <= radius_m[1] / pixel or keep.mean() < 0.7:
            continue
        gy, gx = np.mgrid[0:s.shape[0], 0:s.shape[1]] * step + step / 2
        dist = np.hypot(gx - u, gy - v)
        within = dist < r - 2 * step
        # the fitted circle must be bright all over, and be what the region is
        if within.sum() < 300 or (s[within] > thr).mean() < 0.9 or (dist[region] < r + 3 * step).mean() < 0.85:
            continue
        outside = dist > r + 3 * step
        level = float(np.median(s[within]))
        back = float(np.median(s[outside])) if outside.any() else float(s.min())
        out.append(Disc(float(u), float(v), float(r), level, back))
    return out


def _model(shape, p, x, y):
    """Blurred unit square or disc. p = centre u, v, half side or radius, blur sigma[, angle]."""
    u, v, half, sigma = p[:4]
    dx, dy = x - u, y - v
    k = 1.0 / (np.sqrt(2) * sigma)
    if shape == "round":
        return 0.5 * erfc((np.hypot(dx, dy) - half) * k)
    c, s = np.cos(p[4]), np.sin(p[4])
    p1, q = dx * c + dy * s, dy * c - dx * s
    return 0.25 * (erf((p1 + half) * k) - erf((p1 - half) * k)) * (erf((q + half) * k) - erf((q - half) * k))


def _fit_shape(shape, data, x, y, u, v, half, play=10.0):
    """Least-squares fit; amplitude and offset are solved exactly inside each step. Returns (params, sse)."""
    def resid(p):
        m = _model(shape, p, x, y)
        mc = m - m.mean()
        amp = float(mc @ data) / max(float(mc @ mc), 1e-12)
        return data - data.mean() - amp * mc

    p0 = [u, v, half, 4.0] + ([0.0] if shape == "square" else [])
    lo = [u - play, v - play, 0.6 * half, 0.5] + ([-0.8] if shape == "square" else [])
    hi = [u + play, v + play, 1.5 * half, 0.4 * half] + ([0.8] if shape == "square" else [])
    fit = least_squares(resid, p0, bounds=(lo, hi), x_scale=[2, 2, 2, 1] + ([0.1] if shape == "square" else []),
                        max_nfev=40)
    return fit.x, float(2 * fit.cost)


def find_blobs(img, disc, pixel=DEFAULT_PIXEL, size_m=(8e-6, 60e-6), margin=12):
    """Compact blobs inside one disc, darker or brighter than it."""
    a = _despeckle(np.asarray(img, float))
    h, w = a.shape
    gy, gx = np.mgrid[0:h, 0:w]
    inside = np.hypot(gx - disc.u, gy - disc.v) < disc.radius - margin
    if inside.sum() < 1000:
        return []
    # Row by row inside the disc: this takes out the brightness bands, which only vary with the row.
    rows = np.ma.median(np.ma.array(a, mask=~inside), axis=1).filled(disc.level)
    out = []
    for sign in (-1, 1):                                 # darker than the lens, then brighter
        drop = np.where(inside, ndi.gaussian_filter(np.where(inside, sign * (a - rows[:, None]), 0.0), 3.0), 0.0)
        step = max(disc.level - disc.background, 1.0)
        noise = float(np.median(np.abs(drop[inside]))) * 1.4826
        threshold = max(4 * noise, 0.15 * step)
        labels, _ = ndi.label(drop > threshold)
        lo, hi = size_m[0] / pixel, size_m[1] / pixel
        for i, sl in enumerate(ndi.find_objects(labels), 1):
            core = labels[sl] == i
            if not 0.5 * lo <= max(core.shape) <= 1.5 * hi:
                continue
            depth = float(np.percentile(drop[sl][core], 90))
            # outline at half of the blob's own depth, so that shape and size do not depend on the threshold
            pad = 6
            big = (slice(max(sl[0].start - pad, 0), min(sl[0].stop + pad, h)),
                   slice(max(sl[1].start - pad, 0), min(sl[1].stop + pad, w)))
            half, _ = ndi.label(ndi.binary_fill_holes(drop[big] > max(0.5 * depth, 0.7 * threshold)))
            overlap = np.bincount(half[labels[big] == i], minlength=2)[1:]
            if not overlap.any():
                continue
            m = half == 1 + int(overlap.argmax())
            area = int(m.sum())
            yy, xx = np.nonzero(m)
            bw, bh = int(np.ptp(xx)) + 1, int(np.ptp(yy)) + 1
            cut = bool(xx.min() + big[1].start == 0 or yy.min() + big[0].start == 0
                       or xx.max() + big[1].start == w - 1 or yy.max() + big[0].start == h - 1)
            if not lo <= np.sqrt(area) <= hi or max(bw, bh) > (3.0 if cut else 1.5) * min(bw, bh):
                continue
            solid = _solidity(m)
            if solid < 0.85:
                continue
            # Shape and position: which fits the raw pixels better, a blurred square or a blurred disc?
            half_size = np.sqrt(area) / 2
            cu, cv = xx.mean() + big[1].start, yy.mean() + big[0].start
            reach = int(2.2 * half_size) + 6
            win = (slice(max(int(cv) - reach, 0), min(int(cv) + reach + 1, h)),
                   slice(max(int(cu) - reach, 0), min(int(cu) + reach + 1, w)))
            use = inside[win]
            data = (sign * (a[win] - rows[win[0], None]))[use]
            x, y = gx[win][use].astype(float), gy[win][use].astype(float)
            play = max(10.0, half_size) if cut else 10.0       # a cut blob's centre lies further out than it looks
            sq, sse_sq = _fit_shape("square", data, x, y, cu, cv, half_size, play)
            rd, sse_rd = _fit_shape("round", data, x, y, cu, cv, half_size * 2 / np.sqrt(np.pi), play)
            variance = max(min(sse_sq, sse_rd) / max(len(data) - 7, 1), 1e-9)
            evidence = (sse_rd - sse_sq) / variance          # > 0: square; in units of the pixel noise variance
            shape = "square" if evidence > 0 else "round"
            fit = sq if evidence > 0 else rd
            contrast = depth / step
            conf = (_clip01(contrast / 0.3) * _clip01((solid - .8) / .15) * _clip01(abs(evidence) / 40)
                    * (0.5 if cut else 1.0))
            core = ndi.binary_erosion(m, iterations=2)
            core = core if core.any() else m
            level = float(np.median((a[big] - rows[big[0], None])[core])) / step
            # The zone plate's middle (about 20 um across) reads as a dark "square" or dot; it sank a live run.
            central = bool(np.hypot(fit[0] - disc.u, fit[1] - disc.v) < 0.5 * 2 * fit[2] and evidence < 100)
            out.append(Blob(float(fit[0]), float(fit[1]), shape, float(2 * fit[2]), float(evidence), solid,
                            float(contrast), float(conf), cut, disc, level, central))
    return out


def find_lens_defects(img, pixel=DEFAULT_PIXEL):
    """Dark and bright blobs inside all lens discs: squares first, then by confidence."""
    found = [b for d in find_discs(img, pixel) for b in find_blobs(img, d, pixel)]
    return sorted(found, key=lambda b: (b.shape != "square", -b.confidence))


# ---------------------------------------------------------------------------------------------------------
# Comb fingers

@dataclass(frozen=True)
class FingerArea:
    axis: str                           # image axis the fingers run along: "u" (horizontal) or "v" (vertical)
    bbox: tuple[int, int, int, int]     # x0, y0, x1, y1 (exclusive) around the gaps, tip voids included or not
    n_gaps: int
    pitch_px: float                     # gap centre to gap centre = finger pitch of the interdigitated comb
    gap_px: float                       # median gap width
    gap_range_px: tuple[float, float]   # 10th and 90th percentile of the gap widths
    length_px: float                    # summed length of all gaps


def _gap_strips(a, noise, max_gap, min_length):
    """Thin dark strips along the columns: (u0, u1, centre v, width, length) each."""
    s = ndi.gaussian_filter(a, (0.7, 2.0))                  # strips are long: smooth mostly along them
    k = int(max_gap) | 1
    closed = ndi.minimum_filter1d(ndi.maximum_filter1d(s, k, axis=0), k, axis=0)    # fills dark gaps narrower than k
    lo, hi = np.percentile(s[::2, ::2], [0.5, 99.5])
    dark = closed - s > max(1.5 * noise, 0.2 * (hi - lo))   # 1.5 raw sigma is about 6 sigma after the smoothing
    length = int(min_length)
    if length >= a.shape[1]:
        return []
    dark = ndi.minimum_filter1d(dark.view(np.uint8), length, axis=1, mode="constant")     # opening along the strip
    dark = ndi.maximum_filter1d(dark, length, axis=1, mode="constant")
    labels, _ = ndi.label(dark)
    out = []
    for i, sl in enumerate(ndi.find_objects(labels), 1):
        ys, xs = sl
        m = labels[sl] == i
        span = xs.stop - xs.start
        width = float(m.sum()) / span
        if ys.stop - ys.start > k + 2 or width < 1.5 or span < 4 * width:
            continue
        yy = np.nonzero(m)[0]
        out.append((xs.start, xs.stop, float(yy.mean() + ys.start), width, span))
    return out


def _stacks(strips, max_pitch, min_gaps):
    """Group strips that lie above each other into combs with a regular pitch. Returns lists of rows of pieces."""
    n = len(strips)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted(range(n), key=lambda i: strips[i][2])
    for a, i in enumerate(order):
        for j in order[a + 1:]:
            p, q = strips[i], strips[j]
            if q[2] - p[2] > max_pitch:
                break
            if min(p[1], q[1]) - max(p[0], q[0]) >= 0.6 * min(p[4], q[4]):
                parent[root(i)] = root(j)
    groups = {}
    for i in order:
        groups.setdefault(root(i), []).append(strips[i])

    out = []
    for g in groups.values():
        rows = []                                           # pieces of one gap (cut by a particle or streak) together
        for st in g:
            if rows and st[2] - rows[-1][-1][2] < max(2.0, 0.6 * st[3]):
                rows[-1].append(st)
            else:
                rows.append([st])
        if len(rows) < min_gaps:
            continue
        v = np.array([np.mean([p[2] for p in r]) for r in rows])
        d = np.diff(v)
        pitch = float(np.median(d))
        start = 0
        for i in range(len(d) + 1):                         # cut where the spacing is irregular
            if i == len(d) or not 0.4 * pitch <= d[i] <= 2.4 * pitch:    # one narrow gap may be unseen
                if i + 1 - start >= min_gaps:
                    out.append(rows[start:i + 1])
                start = i + 1
    return out


def find_finger_gaps(img, pixel=DEFAULT_PIXEL, max_gap_m=12e-6, max_pitch_m=20e-6, min_length_m=15e-6,
                     min_gaps=5, min_height=0.45):
    """Comb-finger areas: at least ``min_gaps`` parallel dark strips, each at least ``min_length_m`` long and
    narrower than ``max_gap_m``, at a regular pitch. Both finger directions; largest total gap length first.
    Meant for survey frames or their mosaic (about 0.4 um/px).

    The stack must be at least ``min_height`` times as high as it is wide along the strips: a serpentine spring is also a
    stack of parallel gaps, but a flat one (seen: 3 to 4 times longer than high; combs 0.3 to 2)."""
    a = np.asarray(img, np.float32)
    noise = _noise(a)
    out = []
    for axis, b in (("u", a), ("v", a.T)):
        strips = _gap_strips(b, noise, max_gap_m / pixel, max(min_length_m / pixel, 8))
        for rows in _stacks(strips, max_pitch_m / pixel, min_gaps):
            pieces = [p for r in rows for p in r]
            v = [np.mean([p[2] for p in r]) for r in rows]
            widths = [float(np.mean([p[3] for p in r])) for r in rows]
            u0, u1 = min(p[0] for p in pieces), max(p[1] for p in pieces)
            v0 = min(p[2] - p[3] / 2 for p in pieces)
            v1 = max(p[2] + p[3] / 2 for p in pieces) + 1
            if v1 - v0 < min_height * (u1 - u0):
                continue
            box = (int(u0), int(v0), int(u1), int(np.ceil(v1)))
            if axis == "v":
                box = (box[1], box[0], box[3], box[2])
            out.append(FingerArea(axis, box, len(rows), float(np.median(np.diff(v))), float(np.median(widths)),
                                  (float(np.percentile(widths, 10)), float(np.percentile(widths, 90))),
                                  float(sum(p[4] for p in pieces))))
    return sorted(out, key=lambda f: -f.length_px)


@dataclass(frozen=True)
class GapParticle:
    u: float
    v: float
    size_px: float
    contrast: float
    snr: float
    confidence: float
    z: float | None = None  # robust centre-line response; independent of component SNR


def gap_lines(img, pixel):
    """Yield centre row, valid columns and signed matched-filter z for squared-up fingers."""
    a = np.asarray(img, dtype=np.float32)
    height, width = a.shape
    scale = .089e-6 / pixel
    p = ndi.gaussian_filter1d(np.median(a[:, width*33//100:width*68//100], axis=1), 1)
    low, high = np.percentile(p, [10, 75])
    threshold = (low + high) / 2
    d = max(2, round(7 * scale))
    bands = [s for (s,) in ndi.find_objects(ndi.label(p < threshold)[0])
             if d < s.start and s.stop < height-d and (s.stop-s.start)*pixel >= .72e-6]
    widths = np.array([s.stop-s.start for s in bands])
    narrow = np.ones(len(bands), bool)
    if len(bands) >= 3:
        parity = np.arange(len(bands)) % 2
        med = np.array([np.median(widths[parity == i]) for i in (0, 1)])
        if med.max() > 1.25 * med.min():
            narrow = parity == med.argmin()
    for band, w, use in zip(bands, widths, narrow):
        if not use or w * pixel > 3.2e-6 or w < 5:
            continue
        mid = (band.start + band.stop - 1) // 2
        h = w // 4
        # A single corrupted raster row cannot dominate the vertical median.
        line = np.median(a[mid-h:mid+h+1], axis=0)
        flank = [a[band.start-d:band.start-d//2], a[band.stop+d//2:band.stop+d]]
        valid = np.logical_and.reduce([ndi.gaussian_filter1d(b.mean(0), 8*scale) > threshold for b in flank])
        valid = ndi.binary_erosion(valid, iterations=max(5, round(25*scale)))
        if not valid.any():
            continue
        bg = ndi.median_filter(line, min(width, round(41*scale) | 1))
        flat = abs(bg - np.median(line[valid])) < .2 * (threshold - p.min())
        valid &= ndi.binary_erosion(flat, iterations=max(3, round(15*scale)))
        if valid.sum() < min(200, width//3):
            continue
        residual = line - ndi.median_filter(line, min(width, round(101*scale) | 1))
        f = ndi.gaussian_filter1d(residual, 3*scale)
        sd = 1.4826*np.median(abs(f[valid] - np.median(f[valid])))
        if sd > 0:
            yield mid, valid, f / sd, f


def find_gap_particles(img, pixel, min_snr=9, *, tracking=False, min_z=6, merge_z=0):
    """Merge line peaks with the more precise 2-D footprints when available."""
    out = _gap_components(img, pixel, min_snr, tracking=tracking)
    sigma = .267e-6 / pixel
    for y, valid, z, f in gap_lines(img, pixel):
        peaks = abs(z) == ndi.maximum_filter1d(abs(z), max(3, round(8*sigma)))
        for x in np.flatnonzero(valid & peaks & (abs(z) >= min_z)):
            score = float(abs(z[x]))
            for i, b in enumerate(out):
                if b.contrast*f[x] > 0 and np.hypot(b.u-x, b.v-y)*pixel < .45e-6:
                    if score < merge_z:  # exploratory line peaks must not demote a standalone component
                        break
                    # Segmentation can isolate just a few bright pixels of a faint core.
                    out[i] = replace(b, z=score, size_px=max(.5e-6/pixel, b.size_px))
                    break
            else:
                # Estimate unblurred FWHM, bounding the unresolved size prior.
                left = right = x
                while left and z[left-1]/z[x] > .5:
                    left -= 1
                while right+1 < len(z) and z[right+1]/z[x] > .5:
                    right += 1
                size = np.sqrt(max(0, (right-left+1)**2 - (2.355*sigma)**2))
                if size*pixel <= 1.7e-6:
                    size = np.clip(size, .5e-6/pixel, .95e-6/pixel)
                    out.append(GapParticle(float(x), float(y), float(size), float(f[x]),
                                           score, score/(score+10), score))
    return sorted(out, key=lambda b: -(b.z or b.snr))


def _gap_components(img, pixel, min_snr, *, tracking):
    """Compact residuals between horizontal fingers on a squared-up comb tile.
    SNR is integrated contrast / shot noise, not a calibrated false alarm probability.
    """
    a = np.asarray(img, dtype=float)
    um = 1e-6 / pixel
    profile = np.median(a, axis=1)
    dark, light = np.percentile(profile, [10, 85])
    step = light - dark
    out = []
    if step <= 0:
        return out
    # A full gap has a bright finger above and below it. Ignore clipped bands.
    bands = ndi.find_objects(ndi.label(profile < dark + .45 * step)[0])
    for (band,) in bands:
        lo, hi = band.start, band.stop
        if not lo or hi == len(a) or not .5 * um <= hi - lo <= 12 * um:
            continue
        residual = a[band] - profile[band, None]
        noise = max(np.median(abs(residual)) * 1.4826, .02 * step)
        if step < 2 * noise:
            continue
        # Vertical median suppresses single scan lines before segmentation.
        clean = ndi.median_filter(residual, (3, 1))
        smooth = ndi.gaussian_filter(clean, max(.8, .075 * um))
        cutoff = max(.25 * step, 1.15 * noise)
        for sign in (1, -1):
            # Remove thin tails before measuring the component footprint.
            peak = ndi.maximum_filter(sign * smooth, size=int(1.5 * um) | 1)
            mask = sign * smooth > np.maximum(cutoff, .5 * peak)
            core = ndi.binary_opening(mask, np.ones((3, 3)))
            labels, _ = ndi.label(core)
            for k, (ys, xs) in enumerate(ndi.find_objects(labels), 1):
                h, w = ys.stop - ys.start, xs.stop - xs.start
                # At zoom an already located core can spread along the scan axis.
                # Only allow horizontal broadening on a high-SNR tracking retry.
                wide = tracking and w > h
                limit = min(2 * um, 3.5 * h) if wide else min(1.45 * um, 2.5 * min(w, h))
                if min(w, h) < max(3, .24 * um) or max(w, h) > limit:
                    continue
                pad = round(1.2 * um)  # sample beyond the blurred shoulders
                guard = pad // 2
                if ys.start < 2 or ys.stop > hi - lo - 2 or xs.start < pad or xs.stop + pad > a.shape[1]:
                    continue
                # At a tip one of the two bounding fingers disappears locally.
                depth = max(3, round(.6 * um))
                if lo < depth or hi + depth > len(a) or any(
                    a[rows, xs].mean() < dark + .6 * step
                    for rows in (slice(lo-depth, lo), slice(hi, hi+depth))
                ):
                    continue
                if any(abs(residual[ys, side].mean()) > .2 * step for side in
                       (slice(xs.start-pad, xs.start-guard), slice(xs.stop+guard, xs.stop+pad))):
                    continue
                y, x = np.where(labels[ys, xs] == k)
                size = 2 * np.sqrt(len(x) / np.pi)
                if not .3 * um <= size <= 1.2 * um or len(x) < .5 * w * h:
                    continue
                values = residual[ys, xs][y, x]
                contrast = float(values.mean())
                snr = float(sign * contrast * np.sqrt(len(x)) / noise)
                if snr >= min_snr:
                    out.append(GapParticle(float(xs.start+x.mean()), float(lo+ys.start+y.mean()),
                                           float(size), contrast, snr, snr / (snr + 10)))
    return sorted(out, key=lambda b: -b.snr)
