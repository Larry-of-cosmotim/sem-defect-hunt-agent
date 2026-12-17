"""Seeded measurements on 2-D SEM images. Coordinates are (column, row), in pixels.

Angles are radians, clockwise from image +column (+row is down). Fit diagnostics
describe image evidence, not stage calibration or confidence in object identity.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.special import erfc, ndtr

from . import vision


@dataclass(frozen=True)
class Centre:
    centre: tuple[float, float]
    contrast: float


@dataclass(frozen=True)
class Diameter:
    diameter: float
    centre: tuple[float, float]
    residual: float     # RMS radial deviation of retained edges [px]
    roundness: float    # smallest / largest second-moment radius, 1 for a circle
    coverage: float     # fraction of sampled spokes retained


@dataclass(frozen=True)
class EdgeFit:
    """Disc diameter [px] under several edge definitions (see `edge_diameter`)."""
    diameter: float       # shaded-disc edge model: position of the half-height of the local edge step
    local_half: float     # per-ray half-height crossing against the shoulder just inside the edge
    gradient: float       # radial gradient peak (equivalent_diameter); biased low when the disc is shaded
    centre_half: float    # half-way between the disc centre level and the background; biased by shading and clipping
    foot: float           # 10 % level, the outer foot of the edge
    centre: tuple[float, float]
    sigma: float          # edge blur of the model [px]
    misfit: float         # model RMS residual / edge step height
    roundness: float
    coverage: float
    cut: bool             # the edge or its background ring leaves the frame
    saturated: float      # fraction of the disc at the detector maximum


@dataclass(frozen=True)
class Square:
    side: float
    centre: tuple[float, float]
    angle: float       # modulo pi/2, in [-pi/4, pi/4)
    quality: float     # fitted step contrast / residual RMS


@dataclass(frozen=True)
class Line:
    centre: tuple[float, float]
    length: float
    angle: float       # modulo pi
    contrast: float    # axial profile step / robust profile noise


@dataclass(frozen=True)
class Radii:
    top: float
    base: float
    centre: tuple[float, float]
    residual: float    # worst RMS across rings [px]
    coverage: float    # worst spoke coverage across rings


@dataclass(frozen=True)
class Taper:
    angle: float
    spread: float | None  # robust pillar-to-pillar scatter [rad], None for one pillar
    count: int


def _crop(img, seed, radius):
    a = np.asarray(img)
    if a.ndim != 2 or radius <= 0:
        raise ValueError("expected a 2-D image and positive search radius")
    x, y = seed
    h, w = a.shape
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError("seed outside image")
    x0, y0 = max(0, int(np.floor(x-radius))), max(0, int(np.floor(y-radius)))
    x1, y1 = min(w, int(np.ceil(x+radius))+1), min(h, int(np.ceil(y+radius))+1)
    return a[y0:y1, x0:x1].astype(float), np.array([x0, y0])


def _mad(a):
    return float(1.4826 * np.median(np.abs(a - np.median(a))))


def _flatten(a):
    """Robust affine background from the crop perimeter."""
    y, x = np.indices(a.shape, dtype=float)
    x -= x.mean()
    y -= y.mean()
    border = (abs(x) >= x.max()-2) | (abs(y) >= y.max()-2)
    z = a[border]
    design = np.column_stack([np.ones(len(z)), x[border], y[border]])
    p = np.linalg.lstsq(design, z, rcond=None)[0]
    p = least_squares(lambda p: design @ p-z, p, loss="soft_l1",
                      f_scale=max(1, _mad(z-design @ p))).x
    return a - (p[0]+p[1]*x+p[2]*y)


def _blob(a, seed, polarity, smooth):
    if polarity not in (-1, 0, 1):
        raise ValueError("polarity must be +1, -1 or 0 (auto)")
    candidates = [(b, sign) for sign in ((polarity,) if polarity else (1, -1))
                  for b in vision.blobs(a, polarity=sign, sigmas=3, smooth=smooth)]
    if not candidates:
        raise ValueError("no compact component detected")
    return min(candidates, key=lambda p: np.hypot(p[0].u-seed[0], p[0].v-seed[1])
               / np.sqrt(max(1, p[0].contrast)))


def compact_centre(img, seed, search_radius, *, polarity=0, smooth=1.3):
    """Contrast-weighted centre near a seed. Include background around the object.

    Use +1/-1 for bright/dark in patterned scenes; auto considers both.
    """
    a, off = _crop(img, seed, search_radius)
    a = _flatten(a)
    b, sign = _blob(a, np.asarray(seed)-off, polarity, smooth)
    s = sign * ndi.gaussian_filter(a, smooth)
    y, x = np.indices(a.shape)
    region = ((x-b.u)/(b.width/2+3*smooth))**2 + ((y-b.v)/(b.height/2+3*smooth))**2 <= 1
    background = np.median(s)
    weight = np.where(region, np.maximum(s-background-2*_mad(s), 0), 0)
    if not weight.sum():
        raise ValueError("insufficient compact-object contrast")
    c = np.array([(x*weight).sum(), (y*weight).sum()])/weight.sum()
    return Centre(tuple(c+off), b.contrast)


def _sample(a, x, y):
    return ndi.map_coordinates(a, [y, x], order=1, mode="constant", cval=np.nan)


def _ring(a, centre, lo, hi, sign=0, spokes=120):
    """Fit a circle to subpixel radial gradient extrema in a radius bracket."""
    if not 0 < lo < hi or hi-lo < 2:
        raise ValueError("radius bracket must be positive and at least 2 px wide")
    u, v = centre
    r = np.linspace(lo, hi, max(9, int((hi-lo)*4)+1))
    phi = np.arange(spokes)*2*np.pi/spokes
    unit = np.column_stack([np.cos(phi), np.sin(phi)])
    p = np.asarray(centre)[None, None, :] + unit[:, None, :]*r[None, :, None]
    profiles = _sample(a, p[..., 0], p[..., 1])
    g = np.gradient(profiles, axis=1)
    g = g*sign if sign else np.abs(g)
    # Find interior local maxima only; in clipped profiles keep usable spokes.
    local = (g[:, 1:-1] >= g[:, :-2]) & (g[:, 1:-1] > g[:, 2:]) & (g[:, 1:-1] > 0)
    scored = np.where(local, g[:, 1:-1], -np.inf)
    j = np.argmax(scored, axis=1)+1
    i = np.arange(spokes)
    good = np.isfinite(scored[i, j-1])
    if good.sum() < spokes*0.45:
        raise ValueError("insufficient visible ring")
    i, j = i[good], j[good]
    l, m, h = g[i, j-1], g[i, j], g[i, j+1]
    rr = r[j] + (r[1]-r[0])*0.5*(l-h)/(l-2*m+h)
    pts = np.asarray(centre) + unit[i]*rr[:, None]

    def err(q, points):
        return np.linalg.norm(points-q[:2], axis=1)-q[2]

    q = least_squares(err, [u, v, np.median(rr)], args=(pts,),
                      loss="soft_l1", f_scale=1).x
    e = err(q, pts)
    keep = np.abs(e-np.median(e)) <= max(1.2, 3*_mad(e))
    # Reject points whose gradient is very weak relative to the dominant edge.
    keep &= m >= 0.22*np.median(m)
    if keep.sum() < spokes*0.45:
        raise ValueError("inconsistent ring edges")
    q = least_squares(err, q, args=(pts[keep],), loss="soft_l1", f_scale=1).x
    e = err(q, pts[keep])
    angles = np.sort(np.arctan2(*(pts[keep]-q[:2]).T[::-1]))
    if np.max(np.diff(np.r_[angles, angles[0]+2*np.pi])) >= np.pi/2:
        raise ValueError("ring edges do not cover all quadrants")
    return q[:2], q[2], float(np.sqrt(np.mean(e**2))), keep.sum()/spokes, pts[keep]


def equivalent_diameter(img, seed, search_radius, *, polarity=0, radius=None, smooth=1.4):
    """Area-equivalent diameter from a radial edge contour, near a compact blob.

    Supply an approximate radius [px] if thresholded blob area is misleading.
    Gradients point outward for a dark object and inward for a bright one.
    Missing/rejected spokes are interpolated, so reject low coverage/non-round fits.
    """
    a, off = _crop(img, seed, search_radius)
    a = _flatten(a)
    b, sign = _blob(a, np.asarray(seed)-off, polarity, smooth)
    r = radius if radius is not None else max(b.diameter/2, (b.width+b.height)/4)
    a = ndi.gaussian_filter(a, smooth)
    c, _, rms, coverage, pts = _ring(a, (b.u, b.v), max(1, .60*r), 1.42*r, -sign)
    d = pts-c
    phi = np.arctan2(d[:, 1], d[:, 0])
    grid = np.linspace(0, 2*np.pi, 360, endpoint=False)
    rr = np.interp(grid, phi, np.linalg.norm(d, axis=1), period=2*np.pi)
    xy = np.array([np.cos(grid), np.sin(grid)])
    cov = (xy * rr**4) @ xy.T
    eig = np.linalg.eigvalsh(cov)
    return Diameter(float(2*np.sqrt(np.mean(rr**2))), tuple(c+off), rms,
                    float(np.sqrt(eig[0]/eig[1])), coverage)


def edge_diameter(img, seed, search_radius, *, smooth=2.0):
    """Diameter of a bright (or dark) shaded disc with a soft edge, under four edge definitions.

    Real particles in the simulator are domes: brightest in the middle, falling towards the rim, with an edge
    blurred over several pixels and a thin dark halo outside. The edge is then not at half of (centre level -
    background) and not at the gradient peak either (the shading slope shifts it inwards). The estimate
    (`diameter`) fits  bg + (a0 - a2 (r/R)^2) * 0.5 erfc((r-R) / (sqrt(2) sigma))  to the mean radial profile:
    R is where the *local* edge step is at half height, which is the silhouette of a blurred disc. The other
    definitions are returned so that the caller can report the spread between them as uncertainty.
    """
    raw = np.asarray(img)
    seed_fit = equivalent_diameter(raw, seed, search_radius)          # centre, size and polarity from the ring fit
    a = raw.astype(float)
    c = np.asarray(seed_fit.centre)
    r0 = seed_fit.diameter / 2
    h, w = a.shape
    g = ndi.gaussian_filter(a, smooth)
    r = np.arange(0, 2.0*r0, 0.25)
    phi = np.arange(180)*2*np.pi/180
    x, y = c[0]+np.cos(phi)[:, None]*r, c[1]+np.sin(phi)[:, None]*r
    P = ndi.map_coordinates(g, [y, x], order=1, mode="constant", cval=np.nan)
    inside = (x >= 0) & (x <= w-1) & (y >= 0) & (y <= h-1)
    ring = (r > 1.4*r0) & (r < 1.9*r0)
    cut = bool(np.any(~inside[:, r <= 1.45*r0]) or (~inside[:, ring]).mean() > 0.35)
    mean_p = np.nanmean(P, axis=0)
    centre_level = np.nanmedian(P[:, r < .4*r0])
    bg = np.nanmedian(P[:, ring]) if np.isfinite(P[:, ring]).any() else np.nanmedian(P[:, r > 1.3*r0])
    sign = 1.0 if centre_level > bg else -1.0
    P, mean_p, centre_level, bg = sign*P, sign*mean_p, sign*centre_level, sign*bg      # bright-object convention
    win = (r > 1) & (r < 1.35*r0) & np.isfinite(mean_p)

    def model(q):
        R, s_, b, a0, a2 = q
        return b + (a0-a2*(r[win]/R)**2)*0.5*erfc((r[win]-R)/(np.sqrt(2)*s_))

    fit = least_squares(lambda q: model(q)-mean_p[win], [r0, 5., bg, centre_level, 0.2*(centre_level-bg)],
                        bounds=([.5*r0, .8, -np.inf, -np.inf, -np.inf], [1.5*r0, .25*r0, np.inf, np.inf, np.inf]))
    R, sig, b, a0, a2 = fit.x
    misfit = float(np.sqrt(np.mean(fit.fun**2)) / max(1e-9, abs(a0-a2)))

    def ray_edge(level_of):
        out = []
        for p in P:
            lvl = level_of(p)
            below = np.flatnonzero((p < lvl) & (r > .5*r0) & np.isfinite(p))
            if not len(below) or below[0] == 0:
                out.append(np.nan)
                continue
            i = below[0]
            out.append(r[i-1]+(r[i]-r[i-1])*(p[i-1]-lvl)/(p[i-1]-p[i]))
        out = np.array(out)
        ok = np.isfinite(out)
        if ok.sum() < 90:
            return float("nan"), ok.mean()
        med = np.median(out[ok])
        out = np.where(ok & (abs(out-med) <= max(3., 3*_mad(out[ok]))), out, med)
        return float(2*np.sqrt(np.mean(out**2))), ok.mean()

    shoulder = (r > R-3*sig-2) & (r < R-2*sig)

    def local_level(p):                                              # NaN (no edge) for a ray that leaves the frame
        q = p[shoulder]
        q = q[np.isfinite(q)]
        return .5*(q.mean()+b) if len(q) else np.nan

    local, cov = ray_edge(local_level)
    centre_half, _ = ray_edge(lambda p: .5*(centre_level+bg))
    foot, _ = ray_edge(lambda p: bg+.1*(centre_level-bg))
    top = float(np.iinfo(raw.dtype).max) if np.issubdtype(raw.dtype, np.integer) else float(np.nanmax(a))
    disc = np.hypot(*(np.indices(a.shape)[::-1]-c[:, None, None])) < .85*R
    saturated = float(np.mean(a[disc] >= top)) if disc.any() else 0.0
    return EdgeFit(float(2*R), local, seed_fit.diameter, centre_half, foot, tuple(seed_fit.centre), float(sig),
                   misfit, seed_fit.roundness, float(min(seed_fit.coverage, cov)), cut, saturated)


def uniform_square(img, seed, side_guess, *, pitch=None, mode="texture", angle_guess=None):
    """Fit a rotated soft-edged square to a quiet patch within a textured array.

    Seed and side should be approximate (side within ~30%); pitch is the
    surrounding repeat spacing in px. Use mode='brightness' for a strong mean
    intensity step, with optional pitch for smoothing periodic background.
    Include an intact margin around each edge; angle is modulo pi/2.
    """
    if side_guess < 8 or (pitch is not None and pitch <= 0):
        raise ValueError("square needs a side guess >= 8 px and positive pitch")
    a, off = _crop(img, seed, 0.94*side_guess + (pitch or 0))
    p = np.asarray(seed)-off
    if mode == "texture":
        scale = max(1.4, (pitch or 8)/3)
        hp = a-ndi.gaussian_filter(a, scale)
        # Smooth energy rather than its square root to preserve linear mixing.
        feature = ndi.gaussian_filter(hp**2, max(1.4, (pitch or 8)*.55))
    elif mode == "brightness":
        feature = ndi.gaussian_filter(a, max(1, (pitch or 0)*.32))
    else:
        raise ValueError("mode must be texture or brightness")
    yy, xx = np.indices(a.shape, dtype=float)
    step = max(1, int(side_guess/65))
    x, y, z = (t[::step, ::step].ravel() for t in (xx, yy, feature))
    x, y = x-p[0], y-p[1]
    z = (z-np.median(z))/max(1., np.percentile(z, 90)-np.percentile(z, 10))
    mid = np.hypot(x, y) < side_guess/4
    far = np.hypot(x, y) > .92*side_guess
    if not np.any(far):
        raise ValueError("insufficient square background")
    base = np.median(z[far])
    amp = np.median(z[mid])-base
    sg = side_guess
    blur = max(1.2, (pitch or 8)*.55) if mode == "texture" else max(1.2, (pitch or 0)*.32)
    def model(q):
        dx, dy, side, theta, sigma, a0, contrast, bx, by = q
        c, s = np.cos(theta), np.sin(theta)
        u = (x-dx)*c+(y-dy)*s
        v = -(x-dx)*s+(y-dy)*c
        f = lambda t: ndtr((side/2-t)/sigma)-ndtr((-side/2-t)/sigma)
        return a0+contrast*f(u)*f(v)+bx*x/sg+by*y/sg

    # Analytic Jacobian avoids repeated image-sized model evaluations.
    def jac(q):
        dx, dy, side, theta, sigma, _, contrast, _, _ = q
        c, s = np.cos(theta), np.sin(theta)
        u, v = (x-dx)*c+(y-dy)*s, -(x-dx)*s+(y-dy)*c
        def terms(t):
            hi, lo = (side/2-t)/sigma, (-side/2-t)/sigma
            gh, gl = np.exp(-hi**2/2)/np.sqrt(2*np.pi)/sigma, np.exp(-lo**2/2)/np.sqrt(2*np.pi)/sigma
            return ndtr(hi)-ndtr(lo), gl-gh, (gh+gl)/2, lo*gl-hi*gh
        fu, du, hu, su = terms(u)
        fv, dv, hv, sv = terms(v)
        U, V = contrast*du*fv, contrast*dv*fu
        return np.column_stack([-c*U+s*V, -s*U-c*V, contrast*(hu*fv+hv*fu),
                                v*U-u*V, contrast*(su*fv+sv*fu), np.ones_like(x),
                                fu*fv, x/sg, y/sg])

    limits = ([-.32*sg, -.32*sg, .62*sg, -np.inf, .65, -np.inf, -np.inf, -np.inf, -np.inf],
              [.32*sg, .32*sg, 1.48*sg, np.inf, max(1.8*blur, 2), np.inf, np.inf, np.inf, np.inf])
    angles = [angle_guess] if angle_guess is not None else np.arange(4)*np.pi/8
    starts = [[0, 0, sg, t, blur, base, amp, 0, 0] for t in angles]
    start = min(starts, key=lambda q: np.mean((model(q)-z)**2))
    fit = least_squares(lambda q: model(q)-z, start, jac=jac, bounds=limits,
                        loss="soft_l1", f_scale=.15, max_nfev=60)
    dx, dy, side, theta, _, _, contrast, _, _ = fit.x
    centre = p+np.array([dx, dy])
    extent = side/2*(abs(np.sin(theta))+abs(np.cos(theta)))
    if np.any(centre-extent < 1) or np.any(centre+extent > np.array(a.shape[::-1])-2):
        raise ValueError("square clipped by image or crop")
    quality = abs(contrast)/max(1e-9, np.sqrt(np.mean(fit.fun**2)))
    return Square(float(side), tuple(centre+off), float((theta+np.pi/4)%(np.pi/2)-np.pi/4),
                  float(quality))


def line_midpoint(img, seed, search_radius, *, gap=False, polarity=-1, angle=None,
                  width=4., smooth=1.2):
    """Measure a mostly straight finite line (or one complete gap in a wire).

    Use the *wire* polarity in gap mode. Width is approximate [px]; supply angle
    if neighboring lines dominate orientation. Crop/seed must include both
    feature ends and, for a gap, intact wire on both sides. Length is chord length.
    """
    if polarity not in (-1, 1) or width <= 0:
        raise ValueError("choose a line polarity (+/-1) and positive width")
    a, off = _crop(img, seed, search_radius)
    a = polarity * ndi.gaussian_filter(_flatten(a), smooth)
    p = np.asarray(seed, dtype=float)-off
    if angle is None:
        gy, gx = np.gradient(a)
        y, x = np.indices(a.shape)
        w = np.exp(-((x-p[0])**2+(y-p[1])**2)/(2*(search_radius*.55)**2))
        angle = .5*np.arctan2(2*np.sum(w*gx*gy), np.sum(w*(gx**2-gy**2)))+np.pi/2
    t = np.array([np.cos(angle), np.sin(angle)])
    n = np.array([-t[1], t[0]])
    span = np.linspace(-search_radius, search_radius, max(17, int(4*search_radius)+1))
    cross = np.linspace(-1.8*width, 1.8*width, max(11, int(8*width)+1))
    xy = p + span[:, None, None]*t + cross[None, :, None]*n
    grid = _sample(a, xy[..., 0], xy[..., 1])
    valid = np.all(np.isfinite(grid), axis=1)
    span, grid = span[valid], grid[valid]
    if len(span) < 16:
        raise ValueError("line profiling region clipped")
    centre_zone = abs(span) <= search_radius*.28
    flanks = abs(span) >= search_radius*.50
    if not np.any(flanks):
        raise ValueError("no intact flanks for baseline")
    g = grid[flanks if gap else centre_zone].mean(axis=0)
    k = np.argmax(np.where(abs(cross) <= width, g, -np.inf))
    if not 0 < k < len(cross)-1:
        raise ValueError("no transverse line maximum")
    l, m, h = g[k-1:k+2]
    delta = np.clip(.5*(l-h)/min(-1e-9, l-2*m+h), -.5, .5)
    offset = cross[k]+delta*(cross[1]-cross[0])
    inner = abs(cross-offset) <= width*.35
    outer = abs(cross-offset) >= width*1.1
    profile = grid[:, inner].mean(axis=1)-grid[:, outer].mean(axis=1)
    if gap:
        profile = -profile
    # Refine axial baseline from both intact flanks (or both sides of the crack).
    runs = np.flatnonzero(flanks)
    left, right = runs[span[runs] < 0], runs[span[runs] > 0]
    if not len(left) or not len(right):
        raise ValueError("both line ends must be visible")
    baseline = np.interp(span, [np.mean(span[left]), np.mean(span[right])],
                         [np.median(profile[left]), np.median(profile[right])])
    profile -= baseline
    peak = np.percentile(profile[centre_zone], 85)
    noise = max(1e-9, _mad(profile[flanks]))
    if peak < 2*noise or peak <= 0:
        raise ValueError("no distinct line or gap along seed")
    level = peak/2
    j = np.argmax(np.where(centre_zone, profile, -np.inf))
    lo = np.flatnonzero(profile[:j] < level)
    hi = np.flatnonzero(profile[j+1:] < level)+j+1
    if not len(lo) or not len(hi):
        raise ValueError("line feature extends outside profiling region")
    def crossing(i, j):
        return span[i]+(span[j]-span[i])*(level-profile[i])/(profile[j]-profile[i])
    a0, a1 = crossing(lo[-1], lo[-1]+1), crossing(hi[0], hi[0]-1)
    return Line(tuple(p+off+t*(a0+a1)/2+n*offset), float(a1-a0), float(angle%np.pi),
                float(peak/noise))


def taper_angle(top_radius, base_radius, height):
    """Sidewall angle from vertical [rad] for a circular, concentric frustum.

    Use equal length units. An orthographic top-down image directly gives the
    radii *if* detected boundaries are the true top rim and substrate contact,
    not detector-dependent halos or shadows. Assumes a wider base and straight wall.
    """
    if not 0 < top_radius <= base_radius or not height > 0:
        raise ValueError("require 0 < top radius <= base radius and positive height")
    return float(np.arctan2(base_radius-top_radius, height))


def tilted_taper_angle(top_semiaxis, base_semiaxis, height, tilt, *, along_tilt_axis=True):
    """Recover taper from identifiable projected top/base ellipses [rad].

    Orthographic tilt by tilt radians about an in-plane axis preserves the
    semiaxis parallel to that axis, compressing the perpendicular semiaxis by
    cos(tilt). Height shifts rim centres independently and does not change their
    widths. Measure each rim independently; a combined silhouette alone is not
    sufficient. Inputs are semiaxes (half widths), in the same units as height.
    """
    if not abs(tilt) < np.pi/2:
        raise ValueError("require |tilt| < pi/2")
    scale = 1 if along_tilt_axis else np.cos(tilt)
    return taper_angle(top_semiaxis/scale, base_semiaxis/scale, height)


def pillar_radii(img, seed, top_range, base_range, *, edge_signs=(0, 0), smooth=1.1):
    """Find two resolved, concentric top-down edges in separate radius brackets.

    Ranges are min/max radii in px around a close seed. Edge signs are radial
    intensity gradient signs (-1 falling, +1 rising, 0 either).
    """
    if top_range[1] >= base_range[0] or any(s not in (-1, 0, 1) for s in edge_signs):
        raise ValueError("use disjoint ordered radius brackets and valid edge signs")
    a, off = _crop(img, seed, base_range[1]+4*smooth)
    a = ndi.gaussian_filter(_flatten(a), smooth)
    c, top, e1, f1, _ = _ring(a, np.asarray(seed)-off, *top_range, edge_signs[0])
    d, base, e2, f2, _ = _ring(a, c, *base_range, edge_signs[1])
    if top >= base or np.linalg.norm(c-d) > max(1.5, 3*max(e1, e2)):
        raise ValueError("pillar rims are not concentric and ordered")
    return Radii(top, base, tuple((c+d)/2+off), max(e1, e2), min(f1, f2))


def aggregate_taper(radii, pixel, height, *, min_coverage=.65, max_residual=1.5):
    """Median per-pillar taper [rad], excluding poor edge fits. Pixel and height in metres."""
    if not pixel > 0:
        raise ValueError("pixel size must be positive")
    angles = [taper_angle(r.top*pixel, r.base*pixel, height) for r in radii
              if r.coverage >= min_coverage and r.residual <= max_residual]
    if not angles:
        raise ValueError("no usable pillar measurements")
    return Taper(float(np.median(angles)), _mad(np.asarray(angles)) if len(angles)>1 else None,
                 len(angles))


def pixel_length(length, pixel, relative_tolerance, *, edge_error=.5):
    """Return (metres, undersampled). Heuristic allows +/- edge_error px per end."""
    if not (length > 0 and pixel > 0 and 0 < relative_tolerance < 1 and edge_error >= 0):
        raise ValueError("invalid length, pixel size, tolerance or edge error")
    return float(length*pixel), bool(2*edge_error >= relative_tolerance*length)
