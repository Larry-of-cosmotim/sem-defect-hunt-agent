"""Synthetic registered edge observations, not an SEM detector."""
import numpy as np
from scipy.special import ndtr

from semhunt.cone import joint_rim_angle


def simulate(seed, angle=.055, blur=1.5, shift=.6):
    rng = np.random.default_rng(seed)
    for degrees, rotation in [(15, 0), (30, 0), (30, 90)]:
        t, a = np.deg2rad([degrees, rotation])
        registration = rng.normal(0, shift, 2)
        rims = []
        for top in (True, False):
            phi = np.linspace(-np.pi, np.pi, 96, endpoint=False)
            theta = phi+a
            # Fixed neighbouring obstruction and far-side base self-shadow.
            visible = np.cos(phi) > -.2
            if not top:
                visible &= np.sin(theta) > -np.tan(angle)/np.tan(t)
            u = np.stack([np.cos(theta[visible]), np.sin(theta[visible])], axis=1)
            radius = 48 if top else 48+300*np.tan(angle)
            xy = radius*u*[1, np.cos(t)] + registration
            if top:
                xy[:, 1] -= 300*np.sin(t)
            # Gaussian PSF on local unit steps; interpolate noisy half crossings.
            normal = u/[1, np.cos(t)]
            normal /= np.linalg.norm(normal, axis=1)[:, None]
            d = np.arange(-8, 9)+rng.uniform(-.5, .5, (len(u), 1))
            signal = ndtr(d/blur)+rng.normal(0, .065, d.shape)
            errors = [np.interp(.5, np.maximum.accumulate(y), x)
                      for x, y in zip(d, signal)]
            rims.append(xy+normal*np.asarray(errors)[:, None])
        yield t, a, *rims


def test_view_budget():
    for angle in (.03, .055, .09):
        for indices in ([0], [0, 1], [0, 2], [0, 1, 2]):
            errors = []
            for seed in range(40):
                views = list(simulate(seed, angle))
                result = joint_rim_angle([views[i] for i in indices], 2e-9, .3, .6)
                if result["angle"] is not None:
                    errors.append(abs(result["angle"]/angle-1))
            print(angle, indices, len(errors), np.percentile(errors, [50, 100]) if errors else '-')
            assert all(e <= .1 for e in errors)
            if angle >= .055:
                assert len(errors) >= 36


def test_abstain():
    t, a, top, base = next(simulate(1))
    for x, y in [(top, []), (top[:9], base[:9]), (top, base+20)]:
        assert joint_rim_angle([(t, a, x, y)], 2e-9, .3, .6)["angle"] is None
    for views, noise, shift in [(simulate(2, angle=.012, blur=5), 1.5, .6),
                                (simulate(1, angle=.025, shift=9), .3, 9)]:
        assert joint_rim_angle(views, 2e-9, noise, shift)["angle"] is None
