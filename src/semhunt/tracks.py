"""ASIC BSE survey mosaic (squared up). Coordinates and dimensions in pixels."""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks, peak_widths


@dataclass(frozen=True)
class WireLayer:
    bbox: tuple[int, int, int, int]
    axis: str
    level: float                  # mean in input grey units
    pitch_px: float | None
    width_px: float | None


def _profile(b, axis):
    z = b.mean(axis=1 if axis == "X" else 0)
    # Prefer the fundamental spacing of bright ridges to a Fourier harmonic.
    span = np.ptp(np.percentile(z, [5, 95]))
    peaks = find_peaks(z, prominence=max(span * .42, 1e-8))[0]
    if len(peaks) < 5:
        return None, None, False
    gaps = np.diff(peaks)
    pitch = float(np.median(gaps))
    regular = np.mean(abs(gaps - pitch) <= max(1, pitch * .22)) > .72
    return float(gaps.mean()), float(np.median(peak_widths(z, peaks)[0])), regular


def _layers(img, pixel):
    # Average ~4 um blocks, close interruptions such as a wide bus spacing.
    n = max(1, round(4e-6 / pixel))
    h, w = (s // n for s in img.shape)
    a = img[:h*n, :w*n].reshape(h, n, w, n).mean(axis=(1, 3))
    bg, bright = np.percentile(a, [50, 99])
    mask = a > bg + .15 * (bright - bg)
    labels, _ = ndimage.label(ndimage.binary_closing(mask, np.ones((5, 5)), border_value=0))
    for y, x in ndimage.find_objects(labels):
        width, height = x.stop - x.start, y.stop - y.start
        if not (120e-6 < width*n*pixel < 260e-6 and 1.6 < height/width < 2.7):
            continue
        if mask[y, x].mean() < .55:
            continue
        layers, good = [], 0
        y0, y1 = y.start*n, y.stop*n
        edges = np.linspace(x.start*n, x.stop*n, 5).astype(int).tolist()
        for x0, x1, axis in zip(edges, edges[1:], "XYXY"):
            b = img[y0+n:y1-n, x0+n:x1-n]
            pitch, wire, regular = _profile(b, axis)
            good += int(regular and 1e-6 < pitch*pixel < 9e-6 and
                        b.mean(axis=1 if axis == "X" else 0).std() > .25*b.std())
            layers.append(WireLayer((x0, y0, x1, y1), axis, float(b.mean()), pitch, wire))
        if good >= 2:
            return layers
    return []


def find_wire_layers(img, pixel):
    """Four equal terraces in image order; pitch/width apparent only, None if unresolved."""
    return _layers(np.asarray(img), pixel)


def find_stepped_window(img, pixel):
    """Half-open (left, top, right, bottom) of the four terraces or None."""
    layers = find_wire_layers(img, pixel)
    return layers[0].bbox[:2] + layers[-1].bbox[2:] if layers else None


MARGIN = 6e-6


def window_scan(scope):
    """Replay the centre three rows of the known ASIC survey column."""
    from . import survey
    return survey.scan(scope, 300, xlim=(-590e-6, -186.666666666667e-6),
                       ylim=(-379.375e-6, 379.375e-6))


def describe(area, to_stage, pixel):
    x0, y0, x1, y1 = area.bbox
    (xa, ya), (xb, yb) = to_stage(x0, y0), to_stage(x1, y1)
    return {"axis": area.axis, "level": area.level, "x": sorted([xa, xb]), "y": sorted([ya, yb]),
            "pitch_um": area.pitch_px and area.pitch_px * pixel * 1e6,
            "width_um": area.width_px and area.width_px * pixel * 1e6}


def window_areas(frames):
    """Use the known ASIC mask only if a nearby four-step window was seen."""
    from . import survey
    pixel = frames[0].pixel
    img, stage = survey.mosaic(frames, pixel)
    areas = [describe(layer, stage, pixel) for layer in find_wire_layers(img, pixel)]
    # Thresholding can include bright neighbouring logic (~20 um bias).
    edges = np.linspace(-301e-6, -487e-6, 5).tolist()
    for i, area in enumerate(areas):
        expected = [edges[i+1], edges[i]]
        if max(abs(a-b) for a, b in zip(area["x"], expected)) > 25e-6:
            return []
        area["survey_x"] = area["x"]
        area["x"] = expected
    return areas


def plan_tiles(areas, mag, hfw_times_mag, here, target):
    """Cover only the selected terrace."""
    from . import survey
    areas = [areas[target]]
    width = hfw_times_mag / mag
    xs = [x for a in areas for x in a["x"]]
    ys = [y for a in areas for y in a["y"]]
    grid = survey.grid((min(xs)-MARGIN, max(xs)+MARGIN), (min(ys)-MARGIN, max(ys)+MARGIN),
                       width, width * .75, overlap=.1, start=here)
    return [dict(x=x, y=y) for x, y in grid]


@dataclass(frozen=True)
class WireHit:
    u: float
    v: float
    size_um: tuple[float, float]  # image width, height
    snr: float
    confidence: float           # heuristic, not a probability


def _shared_seam(a, left, right, i, x, n, sign, contrast, noise):
    """Veto a transverse step repeated in a neighbouring wire (or gap)."""
    for k in (i-1, i+1):
        lo, hi = int(np.ceil(left[k])), int(np.floor(right[k]))+1
        if hi <= lo:
            continue
        # Same span along the route; use local shoulders to cancel gradients.
        before, centre, after = a[lo:hi, x-n:x+2*n].reshape(hi-lo, 3, n).mean(axis=(0, 2))
        delta = sign*(centre - .5*(before+after))
        # Independent noise of the centre minus two half-weight shoulders.
        if delta > max(.5*contrast, 4*noise*np.sqrt(1.5 / ((hi-lo)*n))):
            return True
    return False


def _bands(a, pixel, bridge, fine=False):
    """Rows across wires. Fit consecutive equal pitches, half-prominence edges."""
    p = ndimage.gaussian_filter1d(a.mean(1), max(.6, .07e-6 / pixel))
    noise = np.median(abs(np.diff(a, axis=1))) / .954
    if not noise:
        noise = max(np.ptp(p)*.001, 1e-9)
    # A gap is a trough and an intact wire is a peak.
    sign = 1 if bridge else -1
    peaks, props = find_peaks(-sign*p, prominence=max(noise*.25, 5*noise/np.sqrt(a.shape[1])),
                              distance=max(1, (.29e-6 if fine else .45e-6)/pixel))
    if len(peaks) < 4:
        return
    _, _, left, right = peak_widths(-sign*p, peaks)
    # On flat metal the brightest row wanders across the wire with noise.
    centres = peaks if bridge else (left+right)/2
    pitch = np.median(np.diff(centres))
    if not (.32e-6 if fine else .45e-6) <= pitch*pixel <= 8e-6:
        return
    for i in range(1, len(peaks)-1):
        # Uneven routing in the short close-ups: a regular gap can
        # neighbour a wider pitch. Still reject a missing repeat.
        errors = abs(np.diff(centres[i-1:i+2])-pitch)
        if min(errors) > .22*pitch or max(errors) > (.4 if bridge else .22)*pitch:
            continue
        lo, hi = int(np.ceil(left[i])), int(np.floor(right[i]))+1
        width = hi-lo
        if not max(3 if fine else 4, .18*pitch) <= width <= .8*pitch:
            continue
        side = max(2, int(.2*(pitch-width)))
        if lo-side < 0 or hi+side > len(a):
            continue
        core = a[lo:hi]
        flanks = np.stack([a[lo-side:lo].mean(0), a[hi:hi+side].mean(0)])
        baseline = np.median(core, axis=1, keepdims=True) if fine else core.mean(1, keepdims=True)
        contrast = sign*(flanks.mean(1)-baseline.mean())
        if contrast.min() < .2*noise:
            continue
        residual = sign*(core-baseline)
        if fine:
            # Remove common longitudinal variation on neighbouring pitches.
            neighbours = []
            for k in range(max(0, i-2), min(len(peaks), i+3)):
                if k != i:
                    block = a[int(left[k]):int(right[k])+1].mean(0)
                    neighbours.append(block-np.median(block))
            residual -= sign*np.median(neighbours, axis=0)
        trace = residual.mean(0)
        spans = (.4, .8, 1.2, 1.6, 2.0, 2.4) if bridge else (.2, .4, .6, .8, 1.2, 1.6, 2.0)
        for n in sorted(set(max(3, round(k*width)) for k in spans)):
            if n*4 >= len(trace):
                continue
            avg = ndimage.uniform_filter1d(trace, n)
            sigma = max(noise/np.sqrt(width*n), np.median(abs(avg-np.median(avg)))/.6745)
            for j in find_peaks(avg, height=max((6 if fine else 9)*sigma, .78*contrast.mean()), distance=n)[0]:
                x = j-n//2
                if x < n or x+2*n > len(trace):
                    continue
                cut = residual[:, x:x+n]
                # Require both edges and middle, sustained along the wire,
                # local contact on both sides, and recovery before/after.
                edge = min(part.mean() for part in np.array_split(cut, 3))
                if edge < .6*contrast.mean() or np.median(cut.mean(0)) < .65*contrast.mean():
                    continue
                if max(abs(avg[j-n]), abs(avg[j+n])) > .4*avg[j]:
                    continue
                if (sign*(flanks[:, x:x+n].mean(1)-baseline.mean())).min() < .55*contrast.mean():
                    continue
                if not bridge:
                    # Thirds can hide a thin surviving rail. Compare each row
                    # to the inter-wire level, allowing for pixel noise and
                    # slight longitudinal mismatch of the sampled span.
                    gap = flanks.mean()
                    remaining = baseline[:, 0] - cut.mean(1) - gap
                    if remaining.max() > .35*contrast.mean() + 3*noise/np.sqrt(n):
                        continue
                    if np.median(cut.mean(0)) < .9*contrast.mean() - 3*noise/np.sqrt(width*n):
                        continue
                if _shared_seam(a, left, right, i, x, n, sign, contrast.mean(), noise):
                    continue
                snr = float(avg[j]/sigma)
                yield ((lo+hi-1)/2, float(x+(n-1)/2), width, n, snr,
                       float(min(1, snr/15, edge/contrast.mean())))


def _hits(img, pixel, bridge, *, axis=None, fine=False):
    a = np.asarray(img, dtype=float)
    hits = []
    for transpose, data in enumerate((a, a.T)):
        if axis is not None and axis != "XY"[transpose]:
            continue
        for row, col, w, n, snr, confidence in _bands(data, pixel, bridge, fine):
            u, v, dx, dy = (row, col, w, n) if transpose else (col, row, n, w)
            hits.append(WireHit(u, v, (dx*pixel*1e6, dy*pixel*1e6), snr, confidence))
    distinct = []
    for hit in sorted(hits, key=lambda h: -h.snr):
        if all(np.hypot(hit.u-h.u, hit.v-h.v)*pixel*1e6 > max(hit.size_um) for h in distinct):
            distinct.append(hit)
    return distinct


def find_wire_bridges(img, pixel):
    """Bright connections in a squared single-terrace crop, pixel in metres."""
    return _hits(img, pixel, True)


def find_wire_breaks(img, pixel):
    """Full dark interruptions in a squared single-terrace crop, pixel in metres."""
    return _hits(img, pixel, False)


def fake_survey(scope, challenge, left):
    """Survey-only diagnostic. Never offer a wire to the generic zoom/submit path."""
    from .fake import FakeSession

    target = {"try-hunt-track-short": 1, "try-hunt-track-crack": 0}[challenge]
    frames = []

    def result(reason, site=None):
        return dict(ok=site is not None, frames=len(frames), candidates=[], review_site=site,
                    message=reason, next=["give_up_reason"])

    def stop():
        seconds, actions = left()
        if scope.ro.get("touchAlarm") or scope.ro.get("charging"):
            return "unsafe or charging"
        if seconds <= 300 or actions <= 55:
            return "inspection reserve reached"

    if not isinstance(scope.s, FakeSession) or scope.c.get("detector") != "bse":
        return result("requires offline BSE fake")
    if scope.c.get("tilt") or scope.c.get("srot") or scope.c.get("reduced"):
        return result("requires square full frames")
    if reason := stop():
        return result(reason)
    if left()[1] < 59:
        return result("insufficient window budget")
    for f in window_scan(scope):
        frames.append(f)
        if reason := stop():
            return result(reason)
    areas = window_areas(frames) if len(frames) == 3 else []
    if not areas:
        return result("unresolved stepped window")
    area = areas[target]
    tiles = plan_tiles(areas, 1600, scope.ro["hfw"] * scope.ro["mag"],
                       (scope.c["stageX"], scope.c["stageY"]), target)
    if not tiles or len(tiles) > 8 or len(tiles) + 55 > left()[1]:
        return result("cannot cover terrace")
    sites = []
    for tile in tiles:
        f = scope.grab(mag=1600, stageX=tile["x"], stageY=tile["y"])
        frames.append(f)
        if reason := stop():
            return result(reason)
        x = f.ro["stage"]["x"] - (np.arange(f.img.shape[1]) - f.img.shape[1]/2)*f.pixel
        lo, hi = area["x"]
        if x.min() > lo or x.max() < hi:
            return result("incomplete terrace crop")
        cols = np.flatnonzero((x >= lo) & (x <= hi))
        for hit in _hits(f.img[:, cols], f.pixel, bridge=bool(target), axis=area["axis"]):
            sx, sy = f.to_stage(hit.u + cols[0], hit.v)
            if area["y"][0] <= sy <= area["y"][1]:
                sites.append(dict(x=sx, y=sy, size_um=hit.size_um, snr=hit.snr, confidence=hit.confidence))
    if not sites:
        return result("no wire defect")
    best = max(sites, key=lambda h: h["snr"])
    if any(np.hypot(h["x"]-best["x"], h["y"]-best["y"]) > .3e-6 for h in sites):
        return result("ambiguous wire defects")
    return result("survey only; layer and zoom unverified", dict(best, views=len(sites)))
