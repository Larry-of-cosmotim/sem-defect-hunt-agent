"""Offline metalens test-square and bright-wall measurements. Lengths in metres."""
import numpy as np
from scipy import ndimage as ndi


def find_test_area(img, pixel, high_pct=99):
    """Return (column, row, side_px) for one complete bright ~60 um square, else None."""
    step = max(1, round(1.2e-6 / pixel))
    smooth = ndi.gaussian_filter(img[::step, ::step].astype(float), 2)
    low, high = np.percentile(smooth, [20, high_pct])
    labels, _ = ndi.label(smooth > (low + high) / 2)
    found = []
    for i, (y, x) in enumerate(ndi.find_objects(labels), 1):
        patch = labels[y, x]
        h, w = patch.shape
        if min(x.start, y.start) == 0 or x.stop == labels.shape[1] or y.stop == labels.shape[0]:
            continue
        if not (50e-6 < min(h, w)*step*pixel and max(h, w)*step*pixel < 70e-6):
            continue
        if min(h, w) < .88*max(h, w) or np.mean(patch == i) < .85:
            continue
        found.append(((x.start+(w-1)/2)*step, (y.start+(h-1)/2)*step, step*(w+h)/2))
    return found[0] if len(found) == 1 else None


def pillar_wall_angle(img, pixel, height=0.6e-6):
    """Median angle and robust single-pillar scatter (rad), count and quality warnings.

    Model: isolated round pillars with a bright annulus above BOTH top and floor.
    Measure the two half steps separately, not the FWHM relative to the floor.
    """
    if pixel <= 0 or height <= 0:
        raise ValueError("positive pixel and height required")
    a = ndi.gaussian_filter(np.asarray(img, float), 1)
    floor, peak = np.percentile(a, [10, 99])
    mask = ndi.binary_fill_holes(a > floor + .55*(peak-floor))
    labels, _ = ndi.label(mask)
    widths = []
    for i, (y, x) in enumerate(ndi.find_objects(labels), 1):
        h, w = y.stop-y.start, x.stop-x.start
        if min(h, w) < 14 or min(h, w) < .8*max(h, w):
            continue
        yy, xx = np.where(labels[y, x] == i)
        if len(xx) < .6*w*h:
            continue
        u, v = x.start+xx.mean(), y.start+yy.mean()
        r = np.sqrt(len(xx)/np.pi)
        pad = int(np.ceil(r))+5
        if min(u, v, a.shape[1]-u, a.shape[0]-v) < pad+1:
            continue
        ys, xs = slice(int(v)-pad, int(v)+pad+1), slice(int(u)-pad, int(u)+pad+1)
        dy, dx = np.mgrid[ys, xs]
        bins = np.hypot(dx-u, dy-v).astype(int).ravel()
        profile = np.bincount(bins, a[ys, xs].ravel())[:pad]/np.bincount(bins)[:pad]
        k = int(profile.argmax())
        top, wall, base = np.median(profile[:3]), profile[k], np.median(profile[-3:])
        if min(wall-top, wall-base) < .25*(peak-floor):
            continue
        left = np.flatnonzero(profile[:k] < (top+wall)/2)
        right = np.flatnonzero(profile[k:] < (base+wall)/2)
        if not left.size or not right.size:
            continue
        l, b = left[-1], k+right[0]
        inner = l + ((top+wall)/2-profile[l])/(profile[l+1]-profile[l])
        outer = b - ((base+wall)/2-profile[b])/(profile[b-1]-profile[b])
        if abs(outer+.5-r) < 3:
            widths.append(outer-inner)
    problems = []
    if len(widths) < 10:
        problems.append("too few bright rings")
    if not widths:
        return dict(angle=None, spread=None, n=0, problems=problems)
    angles = np.arctan(np.array(widths)*pixel/height)
    angle = np.median(angles)
    spread = 1.4826*np.median(abs(angles-angle))
    if np.median(widths) < 5:
        problems.append("wall under five pixels; blur bias")
    if 2.5*spread/np.sqrt(len(widths)) > .1*angle:
        problems.append("large random error")
    return dict(angle=float(angle), spread=float(spread), n=len(widths), problems=problems)


def lattice(img, tilt):
    """Reciprocal rows in cycles/pixel. Second row may be a square-grid hypothesis."""
    a = np.asarray(img, float)
    h, w = a.shape
    f = np.fft.fft2(a-a.mean())
    power = abs(f)
    y, x = np.where(power == ndi.maximum_filter(power, 5, mode="wrap"))
    scale = np.median(power)
    peaks = []
    for i in np.argsort(power[y, x])[::-1][:100]:
        v, u = y[i], x[i]
        if power[v, u] <= max(1e-9, 6*scale):
            break
        bins = np.array([(u+w//2)%w-w//2, (v+h//2)%h-h//2])
        if np.linalg.norm(bins) < 5:
            continue
        # Complex three-bin interpolation for a rectangular FFT window.
        def shift(dx, dy):
            m, p = f[(v-dy)%h, (u-dx)%w], f[(v+dy)%h, (u+dx)%w]
            den = 2*f[v,u]-m-p
            return np.clip(((m-p)/den).real, -.5, .5) if den else 0.
        peaks.append((bins+[shift(1, 0), shift(0, 1)])/[w, h])
    if not peaks:
        return None, False
    # For a square lattice the reciprocal axes are orthogonal after undoing tilt.
    c = np.cos(tilt)
    for a in peaks:
        b = np.array([-a[1]*c, a[0]/c])
        for other in peaks:
            if min(np.linalg.norm((other-target)*[w, h]) for target in (b, [-a[1], a[0]])) < .45:
                return np.array([a, other]), True
    a = peaks[0]
    b = np.array([-a[1]*c, a[0]/c])
    # The second fundamental can be weaker than the sum/difference reflection.
    for other in peaks:
        for sign in (-1, 1):
            candidate = other+sign*a
            if np.linalg.norm((candidate-b)*[w, h]) < .45:
                return np.array([a, candidate]), True
    return np.array([a, b]), False


def fold(img, freq):
    """Bin pixels by phase; return cell in lattice coordinates and two half-frame cells."""
    h, w = img.shape
    n = round(abs(np.linalg.det(freq))**-.5)
    y, x = np.ogrid[:h, :w]
    def index(row):
        return np.rint(n*(row[0]*x+row[1]*y)).astype(int) % n
    idx = index(freq[0])+n*index(freq[1])
    def sums(sl):
        ids = idx[sl].ravel()
        return (np.bincount(ids, img[sl].ravel(), minlength=n*n),
                np.bincount(ids, minlength=n*n))
    a, b = sums(slice(None, h//2))
    d, e = sums(slice(h//2, None))
    def cell(total, count):
        return (total/np.maximum(count, 1)).reshape(n, n)
    return cell(a+d, b+e), cell(a, b), cell(d, e)


def _profile_width(cell, freq, pixel, height, tilt):
    # Centre the bright crescent using circular moments, then sample in image axes.
    n = len(cell)
    smooth = ndi.gaussian_filter(cell, 1., mode="wrap")
    low, high = np.percentile(smooth, [10, 99])
    weights = np.maximum(smooth-low-.55*(high-low), 0)
    phase = np.exp(2j*np.pi*np.arange(n)/n)
    moments = np.array([weights.sum(axis=i) @ phase for i in (0, 1)])
    if np.min(abs(moments)) < .25*weights.sum() or not weights.sum():
        return None
    centre = np.angle(moments)/(2*np.pi)
    y, x = np.mgrid[-n//2:n//2, -n//2:n//2]
    coords = freq @ np.stack([x.ravel(), y.ravel()]) + centre[:, None]
    img = ndi.map_coordinates(cell, n*coords[::-1], mode="grid-wrap", order=1).reshape(y.shape)
    a = ndi.gaussian_filter(np.asarray(img, float), .8)
    low, high = np.percentile(a, [10, 99])
    span = high-low
    labels, _ = ndi.label(a > low + .55*span)
    widths = []
    for i, (y, x) in enumerate(ndi.find_objects(labels), 1):
        # The bright crescent is symmetric about the central column, not row.
        w = x.stop-x.start
        if w < 12 or x.start == 0 or x.stop == a.shape[1] or y.start < 6 or y.stop+6 > len(a):
            continue
        mid = (x.start+x.stop)//2
        p = a[y.start-6:y.stop+6, mid-2:mid+3].mean(axis=1)
        inside = labels[y.start-6:y.stop+6, mid] == i
        runs = ndi.find_objects(ndi.label(inside)[0])
        if not runs:
            continue
        run, = max(runs, key=lambda r: r[0].stop-r[0].start)
        l, r = run.start, run.stop
        if r-l < 5:
            continue
        wall = np.median(p[l+1:r-1])
        left, right = np.median(p[l-6:l-2]), np.median(p[r+2:r+6])
        # Reject far-side fragments (below geometric minimum) and flat tops.
        if wall-max(left, right) < .25*span or abs(left-right) < .12*span:
            continue
        def crossing(profile, k, level):
            idx = np.flatnonzero(profile[:k] < level)
            if not idx.size or profile[k] <= level:
                return np.nan
            j = idx[-1]
            return j + (level-profile[j])/(profile[j+1]-profile[j])
        k = (l+r)//2
        width = (len(p)-1 - crossing(p, k, (left+wall)/2)
                 - crossing(p[::-1], len(p)-1-k, (right+wall)/2))
        if width >= 5 and width*pixel/height > np.sin(tilt)-2*pixel/height:
            widths.append(width)
    return np.median(widths) if widths else None


def tilted_wall_angle(img, pixel, height=0.6e-6, tilt=0.0):
    """Bright isolated walls, srot=0, either Y polarity. SI lengths and radians."""
    if not (pixel > 0 and height > 0 and 0 <= tilt < np.pi/2):
        raise ValueError("positive lengths and tilt in [0, pi/2) required")
    if not tilt:
        return pillar_wall_angle(img, pixel, height)
    freq, independent = lattice(img, tilt)
    result = dict(angle=None, spread=None, n=0, problems=[])
    if freq is None:
        result["problems"].append("no periodic signal")
        return result
    result["vectors_px"] = np.linalg.inv(freq).T.tolist()
    result["independent"] = independent
    n = result["n"] = round(img.size*abs(np.linalg.det(freq)))
    if not independent or n < 25 or n*5**2 > img.size:
        result["problems"].append("missing second axis or insufficient sampling")
        return result
    cells = fold(img, freq)
    _, upper, lower = cells
    power = np.mean((upper-upper.mean())*(lower-lower.mean()))
    residual = np.var(img)-power
    if power > 0 and residual > 0:
        result["periodic_snr"] = float(np.sqrt(power/residual))
    if n*24**2 > img.size:
        result["problems"].append("insufficient cell sampling")
        return result
    widths = [_profile_width(cell, freq, pixel, height, tilt) for cell in cells]
    if None in widths:
        result["problems"].append("no resolved near wall in full cell or halves")
        return result
    angle, left, right = np.arctan((np.array(widths)*pixel/height-np.sin(tilt))/np.cos(tilt))
    result["spread"] = float(max(abs(left-angle), abs(right-angle)))
    if result["spread"] >= .1*angle:
        result["problems"].append("half frames disagree")
    if .35*pixel > .1*angle*height*np.cos(tilt)/np.cos(angle)**2:
        result["problems"].append("insufficient taper precision")
    if not result["problems"]:
        result["angle"] = float(angle)
    return result


def tilted_test_area(frame):
    """Rectify a centred overview into an inscribed stage-aligned square."""
    m = frame.matrix()
    centre = np.asarray(frame.img.shape[::-1]) / 2
    radius = int(np.min((centre-1) / np.abs(m).sum(axis=1)))
    offset = centre - m @ [radius, radius]
    image = ndi.affine_transform(frame.img, m[::-1, ::-1], offset[::-1],
                                 output_shape=(2*radius, 2*radius), order=1)
    area = find_test_area(image, frame.pixel, high_pct=99.8)
    if area:
        u, v, side = area
        x, y = frame.to_stage(*(offset + m @ [u, v]))
        return dict(x=x, y=y, side_m=side*frame.pixel)


def pillar_peaks(frame, central=False):
    """Matched Fourier amplitudes at the two projected 770 nm fundamentals.

    Express in units of white-noise RMS Fourier amplitude (conservative
    when the lattice itself contributes to variance). No peak hunting.
    """
    a = np.asarray(frame.view, float)
    if central:
        h = len(a)
        a = a[h//4:3*h//4]
    a = a - a.mean()
    h, w = a.shape
    scale = a.std()*np.sqrt(a.size)
    if not scale:
        return [0., 0.]
    freq = np.linalg.inv(frame.matrix()) * (frame.pixel / .77e-6)
    x = np.exp(-2j*np.pi*freq[:, :1]*np.arange(w))
    y = np.exp(-2j*np.pi*freq[:, 1:]*np.arange(h))
    return (np.abs(((y @ a)*x).sum(axis=1))/scale).tolist()


def joint_rim_angle(views, pixel, edge_sigma, registration_sigma):
    """Fit one registered circular pillar, or return angle=None on weak evidence.

    Each view: (tilt_rad, azimuth_rad, top_xy, base_xy). Coordinates are
    (column,row) pixel offsets from the predicted base centre; positive tilt
    shifts the top towards negative rows. Azimuth rotates sample into camera.
    Pixel pitch in metres; independent edge and per-view shift SDs in pixels.
    """
    from scipy.optimize import least_squares

    def reject(reason):
        return dict(angle=None, problems=[reason])

    if not np.isfinite([pixel, edge_sigma, registration_sigma]).all() or (
            pixel <= 0 or edge_sigma <= 0 or registration_sigma < 0):
        raise ValueError("invalid scale or noise")
    height = 600e-9 / pixel
    points, labels, shifts = [], [], []
    for tilt, az, top, base in views:
        if not np.isfinite([tilt, az]).all() or abs(tilt) >= np.deg2rad(75):
            return reject("invalid pose")
        c, s = np.cos(az), np.sin(az)
        undo = np.array([[c, -s], [s, c]])
        undo[1] /= np.cos(tilt)
        start = len(labels)
        for rim, xy in enumerate((top, base)):
            xy = np.asarray(xy, float)
            if xy.size == 0:
                continue
            if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
                return reject("invalid rim")
            offset = [0, 0 if rim else height*np.sin(tilt)]
            points.extend((xy + offset) @ undo)
            labels.extend([rim]*len(xy))
        shifts.append((slice(start, len(labels)), undo))
    if min(labels.count(i) for i in (0, 1)) < 8:
        return reject("missing rim support")
    p, rim = np.asarray(points), np.asarray(labels)
    radii = np.linalg.norm(p, axis=1)
    initial = [0, 0, *(np.median(radii[rim == i]) for i in (0, 1))]

    def residual(x):
        return np.linalg.norm(p-x[:2], axis=1) - x[2+rim]

    fit = least_squares(residual, initial)
    if not fit.success or np.linalg.cond(fit.jac) > 30 or min(fit.x[2:]) <= 0:
        return reject("ill-conditioned arcs")
    for i in (0, 1):
        dx, dy = (p[rim == i]-fit.x[:2]).T
        phase = np.sort(np.arctan2(dy, dx))
        if np.diff(phase, append=phase[0]+2*np.pi).max() > 5*np.pi/3:
            return reject("less than 60 degrees of rim")
    width = fit.x[3]-fit.x[2]
    if width <= 0:
        return reject("no outward flare")
    # Linear sensitivity of radius difference to each deprojected residual.
    influence = np.array([0, 0, -1, 1]) @ np.linalg.pinv(fit.jac)
    variance = 0.
    for sl, undo in shifts:
        if sl.start == sl.stop:
            continue
        normal = fit.jac[sl, :2] @ undo.T
        stretch = np.linalg.norm(normal, axis=1)
        squared = (fit.fun[sl]/stretch)**2
        rms = max(np.sqrt(squared[rim[sl] == i].mean()) for i in np.unique(rim[sl]))
        if rms > 3*np.hypot(edge_sigma, registration_sigma):
            return reject("inconsistent rims")
        sensitivity = influence[sl, None]*normal
        variance += max(edge_sigma, rms)**2*np.sum(sensitivity**2)
        variance += registration_sigma**2*np.sum(sensitivity.sum(axis=0)**2)
    angle = np.arctan(width/height)
    sigma = np.sqrt(variance)/height/(1+(width/height)**2)
    if 2*sigma > .1*angle:
        return reject("uncertainty exceeds tolerance")
    return dict(angle=float(angle), sigma=float(sigma), problems=[])


def line_foci(xs, peaks):
    """Local log-parabola (Gaussian MTF) on a uniform focus grid, metres."""
    dx = np.diff(xs)
    if len(dx) < 2 or dx.min() <= 0 or not np.allclose(dx, dx[0], atol=1e-10):
        return None
    lines = []
    for q in np.asarray(peaks).T:
        i = int(q.argmax())
        if i in (0, len(xs)-1) or q[i] < 5 or q[i] < 1.25*np.min(q):
            return None
        a, b, c = np.log(np.maximum(1., q[i-1:i+2]))
        curvature = 2*b-a-c
        if curvature < .01:
            return None
        lines.append(float(xs[i]+dx[0]*(c-a)/(2*curvature)))
    return lines
