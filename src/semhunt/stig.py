"""Astigmatism correction from a few frames, from the anisotropy of the blur.

Measurement. A frame's power spectrum is the scene's spectrum times the beam's transfer function squared. For a
Gaussian beam of covariance S (pixel units) that factor is exp(-4 pi^2 k^T S k), so the *ratio* of the spectra of two
frames of the same scene is exp(-4 pi^2 k^T dS k) with the scene cancelled exactly, whatever its own anisotropy.
``blur_anisotropy(img, ref)`` fits that log-ratio (a linear regression on kx^2, kx*ky, ky^2) over the frequencies
where the signal stands clear of the shot noise, whose flat floor is estimated in the high-frequency corner and
subtracted before the logarithm. Windowed tiles are averaged (Welch), and the error comes from the scatter between
spatial blocks of the frame. Without ``ref`` it fits the log spectrum alone and assumes an isotropic scene.
It returns the two traceless components ax = (Sxx - Syy) / 2 and ay = Sxy, and a confidence.

Correction. With defocus D and stigmator errors p, q (the blur is M M^T, M = [[D + p, q], [q, D - p]]) the traceless
part is *exactly* linear: ax = 2 D p, ay = 2 D q. So the pair of frames at focus +d and -d gives m = (ax+ - ax-,
ay+ - ay-) = 4 d (p, q) (the scene cancels, and so does a focus error). One trial step of stigX calibrates the gain
(as one complex number, so that a sign, a scale and a rotation of the axes, for instance from the scan rotation,
are all learned), and one jump lands on the zero. A third pair checks it; the best setting seen is kept.
About 6 frames and 7 writes.
"""
import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import tune

NOMINAL_ANGLE = 5e-3     # beam half-angle [rad] assumed only to size the default focus offset; the gain is calibrated


class Aniso:
    """Result of ``blur_anisotropy``: blur covariance (pixel^2) traceless part and a confidence."""

    def __init__(self, ax, ay, se_x, se_y, trace, bins, kmax, ok, reason=""):
        self.ax, self.ay, self.se_x, self.se_y = float(ax), float(ay), float(se_x), float(se_y)
        self.trace, self.bins, self.kmax, self.ok, self.reason = float(trace), int(bins), float(kmax), ok, reason

    @property
    def magnitude(self):
        return math.hypot(self.ax, self.ay)

    @property
    def z(self):
        """Distance from zero in standard errors (about 1.3 for a pure-noise measurement)."""
        return math.hypot(self.ax / max(self.se_x, 1e-30), self.ay / max(self.se_y, 1e-30)) if self.ok else 0.0

    @property
    def angle(self):
        """Orientation of the elongation, in radians from image x (the covariance's major axis)."""
        return 0.5 * math.atan2(self.ay, self.ax)

    def __repr__(self):
        return (f"Aniso(ax={self.ax:.3g}, ay={self.ay:.3g}, se=({self.se_x:.2g}, {self.se_y:.2g}), z={self.z:.1f}, "
                f"bins={self.bins}, ok={self.ok})")


def _bad(reason):
    return Aniso(0, 0, np.inf, np.inf, 0, 0, 0, False, reason)


def _spectra(img, tile=128, groups=8):
    """Welch power spectra: (pooled P, per-block P, tiles per block, ky, kx), half plane (rfft)."""
    a = np.asarray(img, float)
    h, w = a.shape
    tile = int(min(tile, 2 ** int(np.log2(max(min(h, w), 2)))))
    if tile < 16:
        raise ValueError("frame too small for the anisotropy measurement")
    step = tile // 2
    win = np.hanning(tile + 1)[:tile]
    win = np.outer(win, win)
    # Pre-whitening: take the first differences along x and along y of each (tile+1)-square tile, and add the two
    # power spectra. That multiplies the spectrum by the known W(k) = 4 sin^2(pi kx) + 4 sin^2(pi ky), which is
    # divided out again below; it removes the huge low-frequency power that would otherwise leak through the window
    # into the frequencies the fit uses. Ratios of two frames are unaffected by it.
    t = sliding_window_view(a, (tile + 1, tile + 1))[::step, ::step].reshape(-1, tile + 1, tile + 1)
    gx, gy = np.diff(t[:, :tile, :], axis=2), np.diff(t[:, :, :tile], axis=1)
    p = 0
    for g in (gx, gy):
        f = np.fft.rfft2((g - g.mean((1, 2), keepdims=True)) * win)
        p = p + f.real ** 2 + f.imag ** 2
    ky, kx = np.fft.fftfreq(tile)[:, None], np.fft.rfftfreq(tile)[None, :]
    wk = 4 * np.sin(np.pi * kx) ** 2 + 4 * np.sin(np.pi * ky) ** 2
    wk[0, 0] = 1.0
    p = p / wk
    n = len(p)
    g = int(max(1, min(groups, n // 6)))
    idx = (np.arange(n) * g) // n
    blocks = np.stack([p[idx == i].mean(0) for i in range(g)])
    return p.mean(0), blocks, np.bincount(idx).astype(float), ky, kx


def _floor(p, ky, kx):
    """Flat noise floor of a spectrum: median of the high-frequency corner (both frequencies above 0.3 cycle/px)."""
    corner = (np.abs(ky) > 0.3) & (kx > 0.3)
    return float(np.median(p[corner])) if corner.any() else float(np.median(p))


def _wls(x, y, w):
    xw = x * w[:, None]
    cov = np.linalg.pinv(x.T @ xw)
    return cov @ (xw.T @ y), cov


def blur_anisotropy(img, ref=None, tile=128, kmin=0.04, kmax=0.45, min_snr=2.0, min_bins=40, nuisance=False):
    """Anisotropy of the beam blur in ``img`` (relative to ``ref`` when given).

    With ``ref`` (another frame of the same scene) the result is S(img) - S(ref) in pixel^2 and the scene, with its
    own anisotropy, cancels exactly. Without it the scene's spectrum is assumed isotropic (a power law) and the
    result is S(img) up to that assumption. ``ax`` = (Sxx - Syy) / 2 and ``ay`` = Sxy: an elongation along x is
    positive ``ax``, along the diagonal (x = y) positive ``ay``. ``trace`` is (Sxx + Syy) / 2 (about the focus
    error when ``ref`` is the frame at the opposite offset; unreliable without ``ref``). ``z`` (see ``Aniso``) is
    the confidence; ``ok`` is False when the frame has no usable structure above the noise.
    """
    try:
        imgs = [img] if ref is None else [img, ref]
        sp = [_spectra(i, tile) for i in imgs]
    except ValueError as e:
        return _bad(str(e))
    ky, kx = sp[0][3], sp[0][4]
    kr = np.hypot(kx, ky)
    floors = [_floor(s[0], ky, kx) for s in sp]
    snr = [(s[0] - fl) / fl for s, fl in zip(sp, floors)]
    band = (kr > kmin) & (kr < kmax)
    for r in snr:
        band &= r > min_snr
    if band.sum() < min_bins:
        return _bad(f"no usable structure: only {int(band.sum())} frequency bins stand {min_snr:g}x above the noise")
    kxb, kyb, krb = np.broadcast_to(kx, kr.shape)[band], np.broadcast_to(ky, kr.shape)[band], kr[band]
    cols = [-4 * np.pi ** 2 * kxb ** 2, -8 * np.pi ** 2 * kxb * kyb, -4 * np.pi ** 2 * kyb ** 2, np.ones_like(kxb)]
    if ref is None:
        cols.append(np.log(krb))
    if nuisance:
        cols.append(krb ** 4)
    x = np.stack(cols, 1)

    def fit(spectra, counts):
        ds = [np.maximum(s[band] - fl, 0.05 * fl) for s, fl in zip(spectra, floors)]
        y = np.log(ds[0]) if ref is None else np.log(ds[0] / ds[1])
        var = sum((s[band] / d) ** 2 for s, d in zip(spectra, ds)) / counts
        return _wls(x, y, 1.0 / var)

    coef, cov = fit([s[0] for s in sp], 0.5 * len(sp[0][1]) * float(sp[0][2].mean()))
    blocks = [fit([s[1][i] for s in sp], 0.5 * sp[0][2][i]) for i in range(len(sp[0][1]))]
    comp = lambda c: np.array([(c[0] - c[2]) / 2, c[1]])
    est = comp(coef)
    if len(blocks) >= 3:
        scatter = np.std([comp(b[0]) for b in blocks], 0, ddof=1) / math.sqrt(len(blocks))
    else:
        scatter = np.zeros(2)
    formal = np.sqrt([(cov[0, 0] + cov[2, 2]) / 4 - cov[0, 2] / 2, cov[1, 1]])
    se = np.maximum(scatter, formal)
    return Aniso(est[0], est[1], se[0], se[1], (coef[0] + coef[2]) / 2, band.sum(), float(krb.max()), True)


# ---- the correction
def _clip(scope, key, v):
    lim = scope.limits[key]
    return float(np.clip(v, lim.get("min", -1.0), lim.get("max", 1.0)))


def default_offset(scope, px=None, blur_px=2.0, lo=15e-6, hi=400e-6):
    """Focus offset [m] that blurs by about ``blur_px`` pixels with the nominal beam angle."""
    px = px if px is not None else scope.ro.get("pixel")
    if not px:
        return 80e-6
    return float(np.clip(blur_px * px / NOMINAL_ANGLE, lo, hi))


def correct(scope, offset=None, step=0.05, tol=0.01, max_frames=10, z_min=4.0, touch_up=False, tile=128):
    """Correct stigX and stigY from about 6 frames. Returns a dict:

    ok (stigmators believed good now), status ("corrected" | "within_noise" | "no_structure" | "locked" |
    "no_response" | "no_improvement"), stigX, stigY, start (the stigmators and focus at entry), frames, writes,
    residual_before / residual_after (estimated stigmator error, in control units, from the calibrated gain; None
    before the gain is known), anisotropy_before / anisotropy_after (|m| in pixel^2, the pair measure), z_before,
    z_after, gain (complex, pixel^2 per control unit), focus_shift (the focus change the pair suggests, only
    meaningful with the nominal beam angle; applied only when ``touch_up``), notes.

    It writes only focus, stigX and stigY, leaves the focus where it started (or at the touched-up value) and
    refuses to move the stigmators unless the first pair shows an anisotropy ``z_min`` standard errors from zero.
    ``offset``: focus offset of the two frames (default sized from the pixel); ``step``: trial stigX step.
    """
    writes0 = scope.writes
    lim = scope.limits
    f0, s0 = scope.c.get("focus"), np.array([scope.c.get("stigX", 0.0), scope.c.get("stigY", 0.0)], float)
    out = {"ok": False, "status": "", "stigX": float(s0[0]), "stigY": float(s0[1]), "start": {"stigX": float(s0[0]),
           "stigY": float(s0[1]), "focus": f0}, "frames": 0, "writes": 0, "residual_before": None,
           "residual_after": None, "anisotropy_before": None, "anisotropy_after": None, "z_before": None,
           "z_after": None, "gain": None, "focus_shift": None, "notes": []}

    def done(status, ok=False, note=None):
        if note:
            out["notes"].append(note)
        out.update(status=status, ok=ok, writes=scope.writes - writes0)
        return out

    if not all(k in lim for k in ("stigX", "stigY", "focus")) or f0 is None:
        return done("locked", note="stigX, stigY or focus is not available in this session")
    d = float(offset) if offset else default_offset(scope)
    if f0 - d < lim["focus"].get("min", -np.inf) or f0 + d > lim["focus"].get("max", np.inf):
        d = min(d, f0 - lim["focus"].get("min", 0.0), lim["focus"].get("max", np.inf) - f0)
    if d <= 0:
        return done("locked", note="no room for a focus offset")
    out["offset"] = d
    sw = [(lim[k].get("min", -1.0), lim[k].get("max", 1.0)) for k in ("stigX", "stigY")]
    frames = []

    def grab(sign, s):
        fr = scope.grab(focus=f0 + sign * d, stigX=float(s[0]), stigY=float(s[1]))
        out["frames"] += 1
        return fr.view

    def pair(s):
        plus, minus = grab(+1, s), grab(-1, s)
        r = blur_anisotropy(plus, minus, tile=tile)
        frames.append((np.array(s, float), r))
        return r

    def finish(s, status, ok, note=None):
        s = np.array([_clip(scope, "stigX", s[0]), _clip(scope, "stigY", s[1])])
        new = {"focus": f0}
        if (s != [scope.c["stigX"], scope.c["stigY"]]).any():
            new.update(stigX=float(s[0]), stigY=float(s[1]))
        if touch_up and out["focus_shift"]:
            new["focus"] = f0 + out["focus_shift"]
        scope.set(**new)
        out.update(stigX=float(scope.c["stigX"]), stigY=float(scope.c["stigY"]))
        return done(status, ok, note)

    try:
        m0 = pair(s0)
        out.update(anisotropy_before=m0.magnitude, z_before=m0.z)
        if not m0.ok:
            return finish(s0, "no_structure", False, m0.reason)
        out["focus_shift"] = m0.trace / (4 * d * NOMINAL_ANGLE ** 2 / (scope.ro.get("pixel") or 1) ** 2) \
            if scope.ro.get("pixel") else None
        if m0.z < z_min:
            return finish(s0, "within_noise", False,
                          f"anisotropy {m0.magnitude:.3g} px^2 is within the noise (z={m0.z:.1f} < {z_min:g}); "
                          "stigmators left alone")
        # trial step in stigX: the response of m gives the gain as one complex number
        delta = step if s0[0] + step <= sw[0][1] else -step
        s1 = s0 + [delta, 0.0]
        m1 = pair(s1)
        if not m1.ok:
            return finish(s0, "no_structure", False, m1.reason)
        c0, c1 = complex(m0.ax, m0.ay), complex(m1.ax, m1.ay)
        g = (c1 - c0) / delta
        se_g = math.hypot(max(m0.se_x, m0.se_y), max(m1.se_x, m1.se_y)) / abs(delta)
        out["gain"] = g
        if abs(g) < 3 * se_g:
            return finish(s0, "no_response", False,
                          f"a stigX step of {delta:g} changed the anisotropy by less than 3 standard errors")
        if abs(math.atan2(g.imag, g.real)) > 0.6:
            out["notes"].append(f"gain is rotated by {math.degrees(math.atan2(g.imag, g.real)):.0f} degrees "
                                "(expected near 0 for an unrotated scan); handled as a rotation")
        G = np.array([[g.real, -g.imag], [g.imag, g.real]])
        vec = lambda r: np.array([r.ax, r.ay])
        s, m = s1, m1
        for _ in range(3):
            if out["frames"] + 2 > max_frames:
                break
            s_try = s - np.linalg.solve(G, vec(m))
            s_try = np.array([np.clip(s_try[0], *sw[0]), np.clip(s_try[1], *sw[1])])
            m_new = pair(s_try)
            if not m_new.ok:
                break
            ds, dm = s_try - s, vec(m_new) - vec(m)
            if np.dot(ds, ds) > 1e-12:
                G = G + np.outer(dm - G @ ds, ds) / np.dot(ds, ds)         # Broyden update
            s, m = s_try, m_new
            if np.linalg.norm(np.linalg.solve(G, vec(m))) < tol:
                break
        best_s, best = min(frames, key=lambda t: t[1].magnitude)
        out["anisotropy_after"], out["z_after"] = best.magnitude, best.z
        out["residual_before"] = float(np.linalg.norm(np.linalg.solve(G, vec(m0))))
        out["residual_after"] = float(np.linalg.norm(np.linalg.solve(G, vec(best))))
        if best.magnitude > 0.8 * m0.magnitude:
            return finish(s0, "no_improvement", False, "no setting tried was clearly better than the start")
        return finish(best_s, "corrected", True)
    except Exception:
        # whatever happens, hand the focus back and leave the stigmators where they were
        scope.set(focus=f0, stigX=float(s0[0]), stigY=float(s0[1]))
        raise
