"""Image measurements. Every function takes a plain 2-D array."""
import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

FULL = 65535.0


def directional_sharpness(img, diagonal=False, smooth=1.0, border=0.06):
    """Mean squared gradient along two perpendicular axes (x/y, or the diagonals)."""
    a = ndi.gaussian_filter(np.asarray(img, np.float64) / FULL, smooth)
    gy, gx = np.gradient(a)
    m = max(2, int(min(a.shape) * border))
    gx, gy = gx[m:-m, m:-m], gy[m:-m, m:-m]
    if diagonal:
        gx, gy = (gx + gy) / math.sqrt(2), (gx - gy) / math.sqrt(2)
    return float((gx ** 2).mean()), float((gy ** 2).mean())


def sharpness(img, **kw):
    return sum(directional_sharpness(img, **kw))


# ---- noise-robust sharpness and structure detection
#
# Gradient energy of a shot-noise image measures the noise, which does not depend on focus. The estimators below
# subtract the noise instead of just averaging it down. The frame is binned (``bin`` x ``bin`` raw pixels, the
# low-pass that lifts the scene out of the noise) and its mean squared gradient is taken; the noise part of that is
# measured on the same frame and removed. For the measurement the rows are split into two interleaved halves A and B
# that see the same scene but carry independent noise (shot noise is independent between rows, even when the
# detector smears it along a row): the scene cancels in A - B, which is pure noise, and the variance of the
# gradients of A - B (without its 1 % largest values, the edges that did not cancel), divided by 4, is the noise
# variance of the gradients of the binned frame (A + B) / 2, direction by direction. What is left after the subtraction is the gradient energy
# of the scene alone: 0 for a frame without structure, with a known scatter, NOISE_SE / sqrt(number of samples).
# Results are in units of the noise gradient variance, so they are comparable between frames.
NOISE_SE = 5.0         # std of (sx + sy) on frames without structure, times sqrt(N); measured on shot-noise frames
#
# The estimate only works when the two row halves carry independent noise and the pixels are not clipped. When it
# cannot be measured, the functions raise ``NoiseError``: there is no floor value to divide by. A 512x384 scan
# arrives as 1024x768 with every pixel doubled (A - B = 0); ``native`` undoes that first.
CLIPPED_BIN = 0.1      # a bin with more than this fraction of pixels at 0 or full scale says nothing about noise
MIN_UNCLIPPED = 0.2    # fraction of gradient samples that must be left for the noise estimate
NOISE_FLOOR = 1 / FULL ** 2 / 12      # quantisation noise of the 16-bit image; no real frame is below it


class NoiseError(ValueError):
    """The shot noise of a frame cannot be measured, so nothing can be said in noise sigmas."""


def _pair_offset(a):
    """0 or 1 when the rows of ``a`` come in identical pairs starting at that row, else None."""
    for o in (0, 1):
        n = (a.shape[0] - o) // 2 * 2
        if n >= 16 and (a[o:o + n:2] == a[o + 1:o + n:2]).mean() > 0.999:
            return o
    return None


def native(img):
    """(frame at the resolution it was scanned at, factor, (u0, v0)): undoes pixel doubling (a 512x384 scan
    delivered as 1024x768). A pixel (u, v) of the result is at (u * factor + u0, v * factor + v0) of ``img``."""
    a, f, u0, v0 = np.asarray(img), 1, 0, 0
    while min(a.shape) >= 32:
        ov, ou = _pair_offset(a), _pair_offset(a.T)
        if ov is None or ou is None:
            break
        a, u0, v0, f = a[ov::2, ou::2], u0 + ou * f, v0 + ov * f, f * 2
    return a, f, (u0, v0)


def _binned(img, k):
    """(C, D, good): the frame binned by ``k`` (even, >= 2), the difference of its two interleaved-row halves,
    and which bins are not clipped."""
    k = max(2, int(k) + int(k) % 2)
    a = np.asarray(img, np.float64) / FULL
    h, w = a.shape[0] - a.shape[0] % k, a.shape[1] - a.shape[1] % k
    if h < 4 * k or w < 4 * k:
        raise ValueError(f"image {a.shape} is too small to bin by {k}")
    a = a[:h, :w].reshape(h // k, k, w // k, k)
    A, B = a[:, 0::2].mean((1, 3)), a[:, 1::2].mean((1, 3))
    good = ((a <= 0) | (a >= 1)).mean((1, 3)) <= CLIPPED_BIN
    return (A + B) / 2, A - B, good


def _grads(X, diagonal=False):
    gx, gy = np.diff(X, axis=1)[:-1, :], np.diff(X, axis=0)[:, :-1]
    return ((gx + gy) / math.sqrt(2), (gx - gy) / math.sqrt(2)) if diagonal else (gx, gy)


def _mad2(d):
    """Variance of ``d`` without the 1 % largest deviations (edges that did not cancel), unbiased for Gaussian noise."""
    d2 = np.sort(((d - np.median(d)) ** 2).ravel())
    return float(d2[:max(1, int(d2.size * 0.99))].mean() / 0.9247)


def _noise(D, good, diagonal=False):
    g = good[:-1, :-1] & good[:-1, 1:] & good[1:, :-1]
    if g.mean() < MIN_UNCLIPPED:
        raise NoiseError(f"{1 - g.mean():.0%} of the frame is clipped to black or white: noise cannot be measured")
    d = [x[g] for x in _grads(D, diagonal)]
    if any((x == 0).mean() > 0.5 for x in d):
        raise NoiseError("the two interleaved row halves are identical (copied rows or a flat frame): "
                         "noise cannot be measured")
    v = tuple(_mad2(x) / 4 for x in d)
    if min(v) <= NOISE_FLOOR:
        raise NoiseError("the noise estimate is about zero: noise cannot be measured")
    return v


def noise_variance(img, bin=4, diagonal=False):
    """(vx, vy): variance of one gradient sample of the shot noise in the binned ``img``, in x and y.
    Raises ``NoiseError`` when it cannot be measured."""
    _, D, good = _binned(img, bin)
    return _noise(D, good, diagonal)


def robust_directional_sharpness(img, diagonal=False, bin=4, border=0.06, scale=None):
    """Noise-free counterpart of ``directional_sharpness``: (sx, sy), in units of the noise gradient variance.

    The frame's own noise is subtracted. ``scale`` replaces the unit (the mean of the frame's vx and vy): use the
    median over a focus sweep, which is steadier than a single frame, so that the error in one frame's noise
    estimate is not multiplied by a strong signal. Pure noise gives 0 +- ``robust_sharpness_error`` for sx + sy.
    """
    C, D, good = _binned(img, bin)
    vx, vy = _noise(D, good, diagonal)
    gx, gy = _grads(C, diagonal)
    m = max(1, int(min(gx.shape) * border))
    c = lambda a: a[m:-m, m:-m]
    v = (vx + vy) / 2 if scale is None else scale
    return float(((c(gx) ** 2).mean() - vx) / v), float(((c(gy) ** 2).mean() - vy) / v)


def robust_sharpness(img, bin=4, **kw):
    """Scene gradient energy with the shot noise removed (see above); ~0 for a frame without structure."""
    return sum(robust_directional_sharpness(img, bin=bin, **kw))


def robust_sharpness_error(img, bin=4, border=0.06):
    """Scatter (1 sigma) that ``robust_sharpness`` has on a frame without any structure."""
    h, w = np.asarray(img).shape
    k = max(2, int(bin) + int(bin) % 2)
    m = max(1, int(min(h // k, w // k) * border))
    return NOISE_SE / math.sqrt(max(1, (h // k - 1 - 2 * m) * (w // k - 1 - 2 * m)))


def _product_field(img, k):
    """Per-position scene gradient energy of the binned image, noise removed, in units of the noise variance."""
    C, D, good = _binned(img, k)
    vx, vy = _noise(D, good)
    gx, gy = _grads(C)
    return (gx ** 2 + gy ** 2 - vx - vy) / ((vx + vy) / 2)


def structure_map(img, bin=8, tiles=3):
    """Significance (z, in noise sigmas) of the structure in each of tiles x tiles regions of ``img``."""
    p = _product_field(img, bin)
    h, w = p.shape
    th, tw = h // tiles, w // tiles
    if th < 4 or tw < 4:
        raise ValueError("too many tiles for this image")
    t = p[:th * tiles, :tw * tiles].reshape(tiles, th, tiles, tw).mean((1, 3))
    return t / (NOISE_SE / math.sqrt(th * tw))


def structure(img, bins=(4, 8, 16), tiles=3):
    """Largest significance (in noise sigmas) of structure over scales and regions; ~N(0,1) on bare substrate.

    Above about 6 there is real structure (edges, pads, texture) somewhere in the frame. Bare substrate gave at
    most 2-4.5 on the real noisy frames (4 and 10 electrons per pixel), clear structure at least 7.
    -inf when the noise cannot be measured (or the frame is too small): no claim of structure.
    """
    img = native(img)[0]
    best = -np.inf
    for k in bins:
        try:
            best = max(best, float(structure_map(img, k, tiles).max()))
        except ValueError:
            continue
    return best


def has_structure(img, z_min=6.0, **kw):
    """True when ``img`` shows structure above the noise (a focus sweep on a bare patch would find nothing)."""
    return structure(img, **kw) >= z_min


def find_structure(img, window, bin=8, count=1):
    """Windows of ``window`` = (width, height) raw pixels with the most structure, best first.

    Returns [(u, v, z)]: window centre in pixels of ``img`` and its significance in noise sigmas.
    Windows that overlap a better one are skipped. [] when the noise cannot be measured.
    """
    img, f, (u0, v0) = native(img)
    window = (window[0] / f, window[1] / f)
    k = max(2, int(bin) + int(bin) % 2)
    try:
        p = _product_field(img, k)
    except NoiseError:
        return []
    wh, ww = max(4, int(window[1] // k)), max(4, int(window[0] // k))
    wh, ww = min(wh, p.shape[0]), min(ww, p.shape[1])
    mean = ndi.uniform_filter(p, size=(wh, ww), mode="constant")
    z = mean / (NOISE_SE / math.sqrt(wh * ww))
    # uniform_filter centres the window on each sample; keep the ones that lie fully inside
    mask = np.zeros_like(z, bool)
    mask[wh // 2:p.shape[0] - (wh - 1) // 2, ww // 2:p.shape[1] - (ww - 1) // 2] = True
    z = np.where(mask, z, -np.inf)
    out = []
    for _ in range(count):
        i = int(np.argmax(z))
        iy, ix = divmod(i, z.shape[1])
        if not np.isfinite(z[iy, ix]):
            break
        out.append(((ix + 1.0) * k * f + u0, (iy + 1.0) * k * f + v0, float(z[iy, ix])))
        z[max(0, iy - wh):iy + wh + 1, max(0, ix - ww):ix + ww + 1] = -np.inf
    return out


def levels(img):
    """(p1, p99, fraction at 0, fraction at full scale), percentiles as fractions of full scale."""
    a = np.asarray(img)
    lo, hi = np.percentile(a, (1, 99)) / FULL
    return float(lo), float(hi), float((a <= 0).mean()), float((a >= FULL).mean())


@dataclass
class Blob:
    u: float
    v: float
    area: int
    width: int
    height: int
    contrast: float       # robust sigmas above (or below) the background

    @property
    def diameter(self):
        return 2 * math.sqrt(self.area / math.pi)

    @property
    def fill(self):
        return self.area / (self.width * self.height)


def blobs(img, polarity=1, sigmas=5.0, smooth=1.0, min_area=9, background=None, level=None):
    """Connected regions that stand out from the background, strongest first.

    polarity: 1 bright, -1 dark. background: median-filter size [px] for uneven scenes; None = global median.
    level: absolute threshold as a fraction of full scale, instead of ``sigmas`` (for patterned scenes).
    """
    a = ndi.gaussian_filter(np.asarray(img, np.float64), smooth)
    if background:
        k = max(1, background // 16)            # median on a reduced copy, for speed
        small = ndi.median_filter(a[::k, ::k], size=max(3, background // k))
        zoom = np.repeat(np.repeat(small, k, 0), k, 1)[:a.shape[0], :a.shape[1]]
        d = a - zoom
    else:
        d = a - np.median(a)
    d *= polarity
    noise = 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-9
    mask = d > sigmas * noise if level is None else polarity * (a - level * FULL) > 0
    lab, _ = ndi.label(mask)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        m = lab[sl] == i
        area = int(m.sum())
        if area < min_area:
            continue
        vv, uu = np.nonzero(m)
        out.append(Blob(uu.mean() + sl[1].start, vv.mean() + sl[0].start, area,
                        m.shape[1], m.shape[0], float(d[sl][m].mean() / noise)))
    return sorted(out, key=lambda b: -b.contrast)


def shift(a, b):
    """(du, dv, peak): displacement in px of the content of ``b`` relative to ``a``, by phase correlation."""
    a = a.astype(np.float32) - a.mean()
    b = b.astype(np.float32) - b.mean()
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    F, G = np.fft.rfft2(a * w), np.fft.rfft2(b * w)
    r = np.fft.irfft2(np.conj(F) * G / (np.abs(F * G) + 1e-9), s=a.shape)
    v, u = np.unravel_index(np.argmax(r), r.shape)
    return (int(u - a.shape[1] if u > a.shape[1] // 2 else u), int(v - a.shape[0] if v > a.shape[0] // 2 else v),
            float(r.max()))
