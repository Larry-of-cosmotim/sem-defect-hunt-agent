"""Phase-register a flat BSE burst, then fit an annulus with unknown yields and PSF."""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import j1

N = 96
PITCH = 770.


def register(images, pixel, rotation):
    """Return a unit cell for each half burst. Lattice phase from both fundamentals.
    The shared half-period ambiguity is resolved by the radial fit.
    """
    h, w = images[0].shape
    c, s = np.cos(rotation), np.sin(rotation)
    y, x = np.indices((h, w), dtype=float)
    uv = np.stack([c*x+s*y, c*y-s*x]).reshape(2, -1)*(pixel*1e9/PITCH)
    basis = np.exp(-2j*np.pi*uv)
    cells = []
    for image in images:
        a = np.asarray(image, float).ravel()
        a = a-a.mean()
        amp = basis@a
        if min(abs(amp)) <= 7*np.linalg.norm(a):
            raise ValueError("weak registration")
        u, v = np.rint(N*(uv+np.angle(amp)[:, None]/(2*np.pi))).astype(int)%N
        index = u+N*v
        count = np.bincount(index, minlength=N*N)
        if count.min() < 2:
            raise ValueError("insufficient phase coverage")
        cells.append((np.bincount(index, a)/count).reshape(N, N))
    return [np.mean(group, axis=0) for group in np.array_split(cells, 2)]


def fit(cell):
    # Fourier transform of a uniform disk; no rasterized edges or threshold bias.
    v, u = np.indices(cell.shape)
    u, v = [(i+N//2)%N-N//2 for i in (u, v)]
    take = ((u > 0) | ((u == 0) & (v > 0))) & (np.hypot(u, v) <= 13)
    k = 2*np.pi*np.hypot(u[take], v[take])/PITCH
    aperture = np.sinc(u[take]/N)*np.sinc(v[take]/N)
    z = (np.fft.fft2(cell)/cell.size)[take]
    z /= np.linalg.norm(z)

    def disk(r):
        return r*j1(k*r)/k/1e4

    def residual(p):
        top, width, sigma = p
        mtf = np.exp(-.5*(k*sigma)**2)*aperture
        design = np.column_stack([disk(top), disk(top+width)])*mtf[:, None]
        return design@np.linalg.lstsq(design, target, rcond=None)[0]-target

    best = None
    for sign in (1, -1):
        target = z.real*sign**(u[take]+v[take]+2*N)
        seeds = [(r, d, 22) for r in range(45, 336, 25) for d in (30, 80, 145) if r+d < 385]
        for seed in sorted(seeds, key=lambda p: np.linalg.norm(residual(p)))[:3]:
            sol = least_squares(residual, seed, bounds=([20, 5, 7], [355, 185, 70]))
            if best is None or sol.cost < best.cost:
                best = sol
    r, d, blur = best.x
    # Include non-radial residuals and registration errors, not shot noise alone.
    loss = np.sqrt(2*best.cost+np.sum(z.imag**2))
    cov = np.linalg.inv(best.jac.T@best.jac)*loss**2/len(k)
    return dict(top_nm=float(r), base_nm=float(r+d), blur_nm=float(blur),
                angle=float(np.arctan(d/600)), residual=float(loss),
                relative=float(2*np.sqrt(cov[1, 1])/d))


def estimate(images, pixel, rotation, path=None):
    try:
        if len(images) < 4:
            raise ValueError("short burst")
        cells = register(images, pixel, rotation)
        mean = np.mean(cells, axis=0)
        if path is not None:
            np.save(path, mean)
        out = fit(mean)
        halves = [fit(cell) for cell in cells]
        spread = abs(halves[0]["angle"]-halves[1]["angle"])/out["angle"]
        out["relative"] = max(out["relative"], spread, .025)
        # Narrow rings trade width against blur and both yields. Local
        # covariance misses competing minima: require resolved edges too.
        if out["base_nm"]-out["top_nm"] < max(58., 2.5*out["blur_nm"]):
            out["relative"] = max(out["relative"], .15)
        out["ok"] = bool(out["relative"] <= .08 and out["residual"] < .12
                         and out["base_nm"] < 380 and 9 < out["blur_nm"] < 50
                         and .03 < out["angle"] < .28)
        return out
    except (ValueError, np.linalg.LinAlgError) as exc:
        return dict(ok=False, error=str(exc))
