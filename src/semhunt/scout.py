"""Find pattern breaks in fresh SEM pixels, with optional DINOv2.

DINO uses ~14 px patches: aim for a high-contrast defect at least one patch
across (14–28 px for weaker targets). The pixel path can see sharp high-
contrast particles or gaps ~4–6 px across and cracks ~2 px wide if extended.
Period comparison needs resolved repeat units and multiple intact repeats.
Multiply these scales by metres/pixel; blur or weak contrast raises the limit.
For reduced scans pass only the fresh region and add its origin to coordinates.
"""
from dataclasses import dataclass, replace
from math import hypot

import numpy as np
from scipy import fft, ndimage as ndi


@dataclass(frozen=True)
class Candidate:
    u: float
    v: float
    size_px: tuple[int, int]  # width, height
    size_m: tuple[float, float] | None
    score: float
    sources: tuple[str, ...]
    polarity: int
    contrast: float  # mean minus local surround, in raw intensity units
    aspect: float
    area: int        # detector support, px²
    touches_border: bool
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 (exclusive upper bounds)


def _candidate(a, pixel, box, u, v, area, score, source, border_weight=.65):
    x, y, X, Y = box
    w, h = X-x, Y-y
    H, W = a.shape
    p = max(3, min(16, max(w, h)//2))
    outer = a[max(0,y-p):min(H,Y+p), max(0,x-p):min(W,X+p)]
    inner = a[y:Y, x:X]
    n = outer.size-inner.size
    contrast = float(inner.mean()-(outer.sum(dtype=float)-inner.sum(dtype=float))/n) if n else 0.
    border = x == 0 or y == 0 or X == W or Y == H
    return Candidate(float(u), float(v), (w,h), None if pixel is None else (w*pixel,h*pixel),
                     float(score*(border_weight if border else 1)), (source,), 1 if contrast >= 0 else -1,
                     contrast, max(w,h)/min(w,h), area, border, box)


def _periods(a):
    """Find strong short autocorrelation peaks in up to two directions."""
    h, w = a.shape
    r = min(64, min(h,w)//4)
    if r < 6:
        return []
    b = a-ndi.gaussian_filter(a, 9)
    ac = fft.fftshift(fft.irfft2(abs(fft.rfft2(b))**2, s=b.shape))
    ac = ac[h//2-r:h//2+r+1, w//2-r:w//2+r+1]
    ac /= max(float(ac[r,r]), 1e-6)
    y, x = np.mgrid[-r:r+1, -r:r+1]
    rad = np.hypot(x,y)
    keep = ((ac == ndi.maximum_filter(ac, 5)) & (ac > .52) &
            (ac-ndi.minimum_filter(ac, 5) > .08) & (rad >= 5) & (rad < r) &
            ((x > 0) | ((x == 0) & (y > 0))))
    options = sorted(zip(y[keep],x[keep],ac[keep]), key=lambda q: hypot(*q[:2])/q[2])
    axes = []
    for dy, dx, _ in options:
        if all(abs(dy*ex-dx*ey) > .4*hypot(dy,dx)*hypot(ey,ex) for ey,ex in axes):
            axes.append((int(dy),int(dx)))
        if len(axes) == 2:
            break
    return axes


def _lattice(a, axes):
    """Predict each pixel from its translated neighbours, without wraparound."""
    h, w = a.shape
    refs = []
    for dy, dx in axes:
        for k in (-3,-2,-1,1,2,3):
            y,x = k*dy,k*dx
            if abs(y) >= h or abs(x) >= w:
                continue
            ref = np.full_like(a, np.inf)
            ref[max(0,y):min(h,h+y),max(0,x):min(w,w+x)] = a[max(0,-y):min(h,h-y),max(0,-x):min(w,w-x)]
            refs.append(ref)
    stack = np.stack(refs, axis=-1)
    count = np.isfinite(stack).sum(axis=-1)
    stack.sort(axis=-1)
    lower = np.take_along_axis(stack, (np.maximum(count-1,0)//2)[...,None], axis=-1)[...,0]
    upper = np.take_along_axis(stack, (count//2)[...,None], axis=-1)[...,0]
    return np.where(count >= 2, (lower+upper)*.5, a)


def _regions(a, pixel, evidence, threshold, source, join=0):
    mask = evidence > threshold
    linked = ndi.maximum_filter(mask, 2*join+1) if join else mask
    labels, _ = ndi.label(linked, structure=np.ones((3,3)))
    out = []
    for i, s in enumerate(ndi.find_objects(labels), 1):
        yy, xx = np.where((labels[s] == i) & mask[s])
        n = len(xx)
        if n < 7:
            continue
        xx += s[1].start
        yy += s[0].start
        box = (int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1))
        if box[2]-box[0] > a.shape[1]*.8 or box[3]-box[1] > a.shape[0]*.8:
            continue
        weights = evidence[yy,xx]
        # Reward coherent support without letting sheer area dominate.
        score = np.log1p(weights.mean()/threshold)*(min(n,250)/12)**.20
        out.append(_candidate(a,pixel,box,np.average(xx,weights=weights),
                              np.average(yy,weights=weights),n,score,source))
    return out


def _blobs(a, pixel, floor, span):
    """Whole compact bright or dark discs a few to ~100 px across. The 'local' detector sees only the rim of a flat
    disc wider than ~10 px (a particle is a flat white disc under BSE), so it reports fragments of it."""
    h, w = a.shape
    s = ndi.gaussian_filter(a, 1.5)
    r = 4
    small = ndi.median_filter(s[::r, ::r], size=13, mode="nearest")
    bg = np.repeat(np.repeat(small, r, 0), r, 1)
    bg = np.pad(bg, ((0, max(0, h-bg.shape[0])), (0, max(0, w-bg.shape[1]))), mode="edge")[:h, :w]
    d = s-bg
    noise = float(np.median(np.abs(d[::3, ::3])))*1.4826
    threshold = max(5*noise, .1*span, floor)
    out = []
    for sign in (1, -1):
        labels, _ = ndi.label(sign*d > threshold, structure=np.ones((3, 3)))
        for i, sl in enumerate(ndi.find_objects(labels), 1):
            m = labels[sl] == i
            n = int(m.sum())
            bh, bw = m.shape
            if n < 25 or max(bw, bh) > 100 or n < .6*bw*bh or max(bw, bh) > 1.6*min(bw, bh):
                continue
            yy, xx = np.nonzero(m)
            box = (sl[1].start, sl[0].start, sl[1].stop, sl[0].stop)
            level = float((sign*d[sl][m]).mean())
            out.append(_candidate(a, pixel, box, xx.mean()+sl[1].start, yy.mean()+sl[0].start, n,
                                  np.log1p(level/threshold)*(min(n, 250)/12)**.20+.35, "blob"))
    return out


def _classical(a, pixel):
    smooth = ndi.gaussian_filter(a, 1.)
    noise = float(np.median(np.abs((a-smooth)[::3,::3])))*1.4826
    span = float(np.ptp(np.percentile(a[::3,::3], [2,98])))
    floor = max(4*noise,.035*span,1.)
    axes = _periods(smooth)
    out = []
    if axes:
        # Fixed broad high pass removes drift without expensive large kernels.
        flat = smooth-ndi.gaussian_filter(smooth, 12)
        residual = abs(flat-_lattice(flat,axes))
        threshold = max(floor, 4*float(np.median(residual[::3,::3])), .11*span)
        join = round(min(hypot(*t) for t in axes)*.35) if len(axes) == 2 else 0
        out.extend(_regions(a,pixel,residual,threshold,"periodic",join))
    detail = smooth-ndi.gaussian_filter(smooth, 4)
    threshold = max(floor, 4*float(np.median(abs(detail[::3,::3]))), .08*span)
    for sign in (1,-1):
        out.extend(_regions(a,pixel,sign*detail,threshold,"local"))
    out.extend(_blobs(a,pixel,floor,span))
    return out


def _dino(a, pixel):
    from .embed import anomaly_map, patch_features

    if min(a.shape) < 70:
        return []
    scores = anomaly_map(patch_features(a))
    h, w = a.shape
    dy, dx = h/scores.shape[0], w/scores.shape[1]
    base = float(np.median(scores))
    spread = max(.008, float(np.median(abs(scores-base)))*1.4826)
    threshold = max(base+2.5*spread,float(np.percentile(scores,96)))
    labels, _ = ndi.label(scores > threshold, structure=np.ones((3,3)))
    smooth = ndi.gaussian_filter(a,1.)
    detail = abs(smooth-ndi.gaussian_filter(smooth,3.))
    out = []
    for i, (ys,xs) in enumerate(ndi.find_objects(labels),1):
        mask = labels[ys,xs] == i
        hot = np.where(mask, scores[ys,xs], -np.inf)
        py, px = np.unravel_index(hot.argmax(),hot.shape)
        peak = hot[py,px]
        py,px = py+ys.start,px+xs.start
        edge_peak = py in (0,scores.shape[0]-1) or px in (0,scores.shape[1]-1)
        x,y,X,Y = round(xs.start*dx),round(ys.start*dy),round(xs.stop*dx),round(ys.stop*dy)
        # Backproject the connected patch support, then refine with pixel contrast.
        pu = np.clip(((np.arange(x,X)+.5)/dx).astype(int),xs.start,xs.stop-1)
        pv = np.clip(((np.arange(y,Y)+.5)/dy).astype(int),ys.start,ys.stop-1)
        heat = np.maximum(scores[pv[:,None],pu]-threshold,.1*spread)*(labels[pv[:,None],pu] == i)
        d = detail[y:Y,x:X]
        weights = heat*np.maximum(d-np.median(d),0.)
        if not weights.any():
            weights = heat
        total = weights.sum()
        u = weights.sum(axis=0) @ np.arange(x,X)/total
        v = weights.sum(axis=1) @ np.arange(y,Y)/total
        score = np.log1p((peak-base)/spread)
        out.append(_candidate(a,pixel,(x,y,X,Y),u,v,round(mask.sum()*dx*dy),score,"dino",
                              border_weight=.65 if edge_peak else .92))
    return out


def _duplicate(a,b):
    x,y,X,Y = a.bbox
    u,v,U,V = b.bbox
    intersection = max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,v))
    distance = hypot(a.u-b.u,a.v-b.v)
    return distance <= 6 or (intersection >= .5*min((X-x)*(Y-y),(U-u)*(V-v))
                             and distance <= max(12,.6*max(min(a.size_px),min(b.size_px))))


def _merge(candidates, top):
    out = []
    for c in sorted(candidates,key=lambda c: -c.score):
        for i, other in enumerate(out):
            if _duplicate(c,other):
                sources = tuple(sorted(set(c.sources+other.sources)))
                fit = c if other.sources == ("dino",) and c.sources != ("dino",) else other
                bonus = .16*(len(sources)-len(other.sources))
                out[i] = replace(fit,sources=sources,score=other.score+bonus,
                                 touches_border=other.touches_border or c.touches_border)
                break
        else:
            out.append(c)
    return sorted(out,key=lambda c: -c.score)[:top]


def find(img, pixel=None, top=8, use_dino=True):
    """Return up to top proposals. Missing optional ML imports use pixels only."""
    a = np.asarray(img,dtype=np.float32)
    if a.ndim != 2 or min(a.shape) < 3:
        raise ValueError("expected a 2-D grayscale frame of at least 3×3 pixels")
    if top <= 0:
        return []
    candidates = _classical(a,pixel)
    if use_dino:
        try:
            candidates += _dino(a,pixel)
        except ImportError:
            pass
    return _merge(candidates,top)


def crop(img, candidate, pad=12):
    """Return a centred, percentile-stretched uint8 crop with replicated edges."""
    if pad < 0:
        raise ValueError("pad must be nonnegative")
    a = np.asarray(img)
    x,y,X,Y = candidate.bbox
    u,v = round(candidate.u),round(candidate.v)
    rx,ry = max(u-x,X-1-u)+pad,max(v-y,Y-1-v)+pad
    x,y,X,Y = u-rx,v-ry,u+rx+1,v+ry+1
    h,w = a.shape
    cut = a[max(0,y):min(h,Y),max(0,x):min(w,X)]
    lo,hi = np.percentile(cut,[1,99])
    if hi <= lo:
        lo,hi = cut.min(),cut.max()
    out = (255*np.clip((cut.astype(np.float32)-lo)/max(float(hi-lo),1e-9),0,1)).astype(np.uint8)
    return np.pad(out,((max(0,-y),max(0,Y-h)),(max(0,-x),max(0,X-w))),mode="edge")
