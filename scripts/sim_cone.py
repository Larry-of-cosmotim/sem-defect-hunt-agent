"""Offline geometry comparison. Tilt is an optimistic, perfectly registered meridian."""
import numpy as np
from scipy.special import ndtr
from scipy.optimize import least_squares
from semhunt.cone_fit import estimate


def tilted(angle, blur, electrons, contrast, seed, shift=0):
    rng = np.random.default_rng(seed)
    beta = np.deg2rad(25.4)
    parallax = 600*np.sin(beta)
    width = parallax+600*np.tan(np.deg2rad(angle))*np.cos(beta)
    y = np.arange(-125, 560, 13.33585)

    def signal(offset, size, psf, top, wall, base):
        return (top+(wall-top)*ndtr((y-offset)/psf)
                +(base-wall)*ndtr((y-offset-size)/psf))

    n = 200*electrons
    obs = rng.poisson(signal(0, width+shift, blur, .75, .5+contrast, .5)*n)/n
    sol = least_squares(lambda p: signal(*p)-obs, [0, 330, 22, .75, .9, .5],
                        bounds=([-80, 150, 7, 0, 0, 0], [80, 520, 60, 2, 2, 2]))
    return np.rad2deg(np.arctan((sol.x[1]-parallax)/(600*np.cos(beta))))


if __name__ == "__main__":
    import runpy
    from pathlib import Path
    burst = runpy.run_path(str(Path(__file__).parents[1]/"tests/test_cone_fit.py"))["burst"]
    print("degrees flat% max, accepted, bad accepts, tilted% max, tilted+5nm% max")
    for angle in (2, 3, 4, 5, 6, 8, 10, 12, 15):
        errors = []
        for seed, (blur, e, contrast) in enumerate((b, n, c) for b in (15, 30)
                                                   for n in (40, 200) for c in (.35, .55)):
            args = (angle, blur, e, contrast, seed)
            result = estimate(list(burst(*args)), 13.33585e-9, .489)
            err = abs(np.rad2deg(result.get("angle", 0))/angle-1)
            if result["ok"] and err > .08:
                print("warning", args, result)
            errors.append([err*100, result["ok"], result["ok"] and err > .1,
                           *(100*abs(tilted(*args, shift=d)/angle-1) for d in (0, 5))])
        arr = np.asarray(errors)
        print(angle, round(max(arr[:, 0]), 2), *arr[:, 1:3].sum(0), *arr[:, 3:].max(0).round(2), flush=True)
