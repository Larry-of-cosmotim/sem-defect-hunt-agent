"""Noisy SEM-like fixtures with fractional geometry and a real-frame check."""
import warnings
from pathlib import Path
from unittest import SkipTest

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from semhunt import measure as m


def render(scene, *, seed=4, blur=1.5, noise=3700, shape=(170, 180)):
    # Integrate on a 5x finer grid so the truth is not rounded to whole pixels.
    y, x = np.indices((shape[0]*5, shape[1]*5), dtype=float)
    x, y = (x-2)/5, (y-2)/5
    a = scene(x, y) + 28500 + 32*x - 23*y + 450*np.cos(x/30+y/45)
    a = ndi.gaussian_filter(a, blur*5).reshape(shape[0], 5, shape[1], 5).mean((1, 3))
    a += np.random.default_rng(seed).normal(0, noise, shape)
    return np.clip(a, 0, 65535).astype(np.uint16)


def dist(uv, truth):
    return np.linalg.norm(np.asarray(uv)-truth)


def angle_error(a, b, period=np.pi):
    return abs((a-b+period/2)%period-period/2)


def test_compact_and_diameter():
    c, r = (84.37, 81.72), 30.27
    for sign in (1, -1):
        a = render(lambda x, y: sign*21500*(np.hypot(x-c[0], y-c[1]) < r))
        centre = m.compact_centre(a, (81, 84), 44)
        d = m.equivalent_diameter(a, (81, 84), 44, polarity=sign)
        print("object", sign, "centre", dist(centre.centre, c), "diameter",
              d.diameter, "fit centre error", dist(d.centre, c), d)
        assert dist(centre.centre, c) < .5
        assert dist(d.centre, c) < .5
        assert abs(d.diameter/(2*r)-1) < .015
        assert d.roundness > .97 and d.coverage > .9 and d.residual < .8


def test_rotated_square():
    c, side, t, pitch = (89.35, 84.73), 57.37, .31, 9.5

    def scene(x, y, brightness):
        X, Y = x-c[0], y-c[1]
        u = np.cos(t)*X+np.sin(t)*Y
        v = -np.sin(t)*X+np.cos(t)*Y
        inside = np.maximum(abs(u), abs(v)) < side/2
        rad = np.hypot((x+pitch/2)%pitch-pitch/2, (y+pitch/2)%pitch-pitch/2)
        pillars = 30000*(rad < 2.9)-30000*np.pi*2.9**2/pitch**2
        return np.where(inside, brightness, pillars)

    for mode, contrast in (("texture", 0), ("brightness", -10000)):
        a = render(lambda x, y: scene(x, y, contrast))
        s = m.uniform_square(a, (87, 87), 55, pitch=pitch, mode=mode)
        print("square", mode, "side", s.side, "centre error", dist(s.centre, c),
              "angle error", angle_error(s.angle, t, np.pi/2), s)
        assert abs(s.side/side-1) < .015
        assert dist(s.centre, c) < .5
        assert angle_error(s.angle, t, np.pi/2) < .025
        assert s.quality > 2


def test_crack_and_gap():
    t, c = .49, (87.38, 82.65)
    for gap, length, width in [(False, 42.73, 5.), (True, 19.47, 6.)]:
        def scene(x, y):
            X, Y = x-c[0], y-c[1]
            u = np.cos(t)*X+np.sin(t)*Y
            v = -np.sin(t)*X+np.cos(t)*Y
            segment = abs(u) < length/2
            line = abs(v) < width/2
            if gap:
                neighbors = (abs(v-16) < width/2) | (abs(v+16) < width/2)
                return 25000*((line & ~segment) | neighbors)
            return -23500*(line & segment)

        a = render(scene, seed=29)
        result = m.line_midpoint(a, (87.5, 82.5), 51, gap=gap, width=width,
                                 polarity=1 if gap else -1)
        print("line", gap, "length", result.length, "centre error", dist(result.centre, c),
              "angle error", angle_error(result.angle, t), result)
        assert dist(result.centre, c) < .5
        assert abs(result.length-length) < 1
        assert angle_error(result.angle, t) < .035
        assert result.contrast > 5


def test_taper():
    pixel, height = 7.5e-9, .6e-6
    top, base = 18.13, 30.62
    fits = []
    for i in range(5):
        c = (85.26+i*.21, 81.63-i*.34)

        def scene(x, y):
            r = np.hypot(x-c[0], y-c[1])
            return 12000*(r < base)+17500*(r < top)

        a = render(scene, seed=i)
        f = m.pillar_radii(a, (85, 81), (14, 22), (26, 35), edge_signs=(-1, -1))
        print("rims", i, f.top-top, f.base-base, "centre error", dist(f.centre, c))
        assert abs(f.top-top) < .45 and abs(f.base-base) < .45
        assert dist(f.centre, c) < .5
        fits.append(f)
    expected = np.arctan((base-top)*pixel/height)
    a = m.aggregate_taper(fits, pixel, height)
    print("taper", a, "truth", expected, "relative error", a.angle/expected-1)
    assert a.count == 5
    assert abs(a.angle/expected-1) < .05
    t = .44
    np.testing.assert_allclose(m.tilted_taper_angle(top*pixel, base*pixel, height, t), expected)
    np.testing.assert_allclose(m.tilted_taper_angle(top*pixel*np.cos(t), base*pixel*np.cos(t),
                                                  height, t, along_tilt_axis=False), expected)


def test_pixel_length():
    assert m.pixel_length(60, 1e-8, .04) == (6e-7, False)
    assert m.pixel_length(20, 1e-8, .04) == (2e-7, True)


def test_real_particle_crop_stability():
    path = Path(__file__).resolve().parents[1] / "runs/20261215-141511-sandbox-mems-7/0022.png"
    if not path.is_file():
        raise SkipTest("local sandbox frame is not present in this checkout")
    with Image.open(path) as im:
        a = np.array(im)
    estimates = [m.equivalent_diameter(a, (975, 225), r, polarity=1) for r in (45, 60)]
    c = m.compact_centre(a, (975, 225), 50, polarity=1)
    print("real", estimates, "weighted centre", c)
    d0, d1 = estimates
    assert 995 < d0.centre[0] < 1004 and 226 < d0.centre[1] < 237
    assert dist(d0.centre, d1.centre) < .5
    assert abs(d0.diameter/d1.diameter-1) < .02
    assert dist(d0.centre, c.centre) < 2


def _shaded_disc(radius=60., blur=5., shade=0.4, size=(400, 300), centre=(200, 150), seed=0):
    from scipy.ndimage import gaussian_filter
    y, x = np.indices(size[::-1], dtype=float)
    r = np.hypot(x-centre[0], y-centre[1])
    dome = 1 - shade*(r/radius)**2
    img = 2000 + 8000*dome*(r <= radius)
    img = gaussian_filter(img, blur) + np.random.default_rng(seed).normal(0, 150, img.shape)
    return img.astype("uint16")


def test_edge_diameter_finds_a_shaded_soft_disc_silhouette():
    img = _shaded_disc()
    e = m.edge_diameter(img, (205, 148), 90)
    assert abs(e.diameter-120) / 120 < 0.01
    assert abs(e.local_half-120) / 120 < 0.03      # the shoulder just inside a strongly shaded edge sits high
    assert e.gradient < e.diameter and e.centre_half < e.diameter < e.foot     # the definitions order as on real edges
    assert not e.cut and e.saturated == 0 and e.misfit < 0.05


def test_edge_diameter_flags_a_disc_cut_by_the_frame():
    img = _shaded_disc(centre=(200, 150), size=(400, 190))                       # 40 px of frame below the disc
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                           # rays with no shoulder are expected
        fit = m.edge_diameter(img, (200, 150), 90)
    assert fit.cut


def _measure_tool(monkeypatch, scans, sigma=10.0):
    """The diameter tool's judgement alone: ``scans`` gives the model diameter [px] of each of three scans."""
    from types import SimpleNamespace

    from semhunt.agent import Toolbox

    fits = iter(m.EdgeFit(d, .915*d, .865*d, .875*d, 1.127*d, (512., 384.), sigma, .02, .92, .99, False, 0.)
                for d in scans)
    monkeypatch.setattr(m, "edge_diameter", lambda img, centre, radius: next(fits))
    tb = object.__new__(Toolbox)
    tb.spec = SimpleNamespace(tolerance=0.04, tolerance_unit="relative")
    tb._frame = {"centre": (512, 384), "size_px": (188, 184), "pixel": 23.7e-9}
    tb._grabs = lambda: [SimpleNamespace(img=None)]*3
    return tb, tb._measure_diameter()


def test_a_soft_edge_is_a_note_not_a_failed_measurement(monkeypatch):
    from semhunt.agent.tools import REPORTED_DEFINITION

    tb, r = _measure_tool(monkeypatch, (181.7, 182.0, 181.5))
    assert r["ok"] and r["problems"] is None and r["value_um"] == r["definitions_um"][REPORTED_DEFINITION]
    assert "soft" in r["notes"][0] and "gradient" in r["notes"][0] and r["uncertainty_pct"] < 1
    assert len(tb._scan_definitions) == 3 and set(tb._scan_definitions[0]) == set(r["definitions_um"])


def test_scans_that_disagree_are_still_a_problem(monkeypatch):
    _, r = _measure_tool(monkeypatch, (178., 182., 186.))
    assert not r["ok"] and r["problems"] == ["three scans disagree by 4.4%"]
