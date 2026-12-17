"""The fast locate step: a coarse block map of where something is. All offline."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage as ndi

from semhunt import Frame, Scope, hunt, locate, pilot, signal

sys.path.insert(0, str(Path(__file__).parent))
from test_signal import NoisyFake  # noqa: E402

from semhunt.fake import H, W  # noqa: E402

RUNS = Path(__file__).resolve().parents[1] / "runs"
FRAMES = [("20261215-160102-signal-try-hunt-particle-find", 25, 10),     # (run, frame, e-/px)
          ("20261215-155430-collect-try-hunt-particle-find", 39, 4)]


def real_frame(run, i):
    d = RUNS / run
    if not d.exists():
        pytest.skip("run logs not available")
    rows = [json.loads(line) for line in open(d / "events.jsonl")]
    ro = [r for r in rows if r["kind"] == "frame"][i]["readouts"]
    return Frame(np.array(Image.open(d / f"{i:04d}.png")), ro, srot=-ro["stage"]["rot"])


def pixel_of(frame, xy):
    st = frame.ro["stage"]
    h, w = frame.img.shape
    return np.array(frame.matrix() @ [st["x"] - xy[0], st["y"] - xy[1]]) / frame.pixel + [w / 2, h / 2]


# ---- (a) the real frames
@pytest.mark.parametrize("run,i,e", FRAMES)
def test_real_frame_marks_the_pads_and_not_the_bare_area(run, i, e):
    f = real_frame(run, i)
    r = locate.analyse([f])
    g = r["grids"][0]
    k = g["k"]
    mask = g["mask"]
    bare_cols = int(330 / k)                           # the die edge is at about u = 358 px; the left is off the die
    assert mask[:, :bare_cols].sum() == 0, "the bare area on the left is marked"
    assert mask[-3:, bare_cols:].sum() >= 6            # the bond pads along the bottom edge
    assert r["n_marked"] < 0.2 * r["n_blocks"]         # a few features, not the whole die
    u, v = pixel_of(f, r["best"])
    assert u > 360 and 0 <= v < f.img.shape[0], (u, v)  # on the die
    assert v > 0.85 * f.img.shape[0]                   # in the pad row, the best structured thing in the frame


# ---- (b) synthetic blurred, noisy patches
def synthetic(e, seed, patches=True, correlated=False, shape=(768, 1024)):
    """Radiance 1 with bright pads (+60 %) and a dark trench (-40 %), blurred by 6 px, Poisson noise of e per pixel."""
    r = np.random.default_rng(seed)
    a = np.ones(shape)
    boxes = []
    if patches:
        for (y, x, hh, ww, lv) in [(150, 200, 96, 96, 1.6), (500, 700, 96, 160, 1.6), (300, 600, 64, 300, 0.6)]:
            a[y:y + hh, x:x + ww] = lv
            boxes.append((y, x, hh, ww))
    a = ndi.gaussian_filter(a, 6)
    n = r.poisson(e * a).astype(float)
    if correlated:                                     # noise correlated along the scan line, as at short dwell
        n = e * a + ndi.uniform_filter1d(n - e * a, 4, axis=1) * 2
    return np.clip(n / (2.5 * e), 0, 1) * 65535, boxes


def frame_of(img):
    ro = {"stage": {"x": 0.0, "y": 0.0, "wd": 0.01, "tilt": 0, "rot": 0}, "pixel": 0.127 / 100 / img.shape[1],
          "hfw": 0.127 / 100, "mag": 100}
    return Frame(img, ro)


@pytest.mark.parametrize("correlated", [False, True])
@pytest.mark.parametrize("e", [4, 18])
def test_patches_are_found_in_noisy_blurred_images(e, correlated):
    for seed in range(3):
        img, boxes = synthetic(e, seed, correlated=correlated)
        f = frame_of(img)
        r = locate.analyse([f])
        g = r["grids"][0]
        k = g["k"]
        truth = np.zeros_like(g["mask"])
        inner = np.zeros_like(g["mask"])
        for (y, x, hh, ww) in boxes:
            truth[y // k:(y + hh) // k + 1, x // k:(x + ww) // k + 1] = True
            inner[(y + 12) // k:(y + hh - 12) // k + 1, (x + 12) // k:(x + ww - 12) // k + 1] = True
        assert g["mask"][inner & ~(ndi.binary_dilation(~truth, iterations=1))].mean() >= 0.8   # centres of patches
        assert (g["mask"] & ~ndi.binary_dilation(truth, iterations=2)).sum() == 0              # nothing elsewhere
        u, v = pixel_of(f, r["best"])
        assert truth[int(v // k), int(u // k)]


def test_pure_noise_gives_an_empty_map():
    marked = total = 0
    for e in (4, 18):
        for corr in (False, True):
            for seed in range(40):
                f = frame_of(synthetic(e, 1000 + seed, patches=False, correlated=corr)[0])
                r = locate.analyse([f])
                marked += r["n_marked"]
                total += r["n_blocks"]
                assert r["best"] is None
    rate = marked / total
    print(f"false-positive rate on noise: {marked} marked of {total} blocks ({rate:.2e})")
    assert rate < 1e-4


# ---- (c) the fake microscope
class ZoneFake(NoisyFake):
    """NoisyFake whose structure sits in one disc, which is also a coarse bright patch; bare substrate elsewhere."""

    def _scan(self):
        super()._scan()
        c = self.c
        f = c["rsize"] / 100 if c["reduced"] else 1.0
        bw, bh = int(W * f), int(H * f)
        x0, y0 = (W - bw) // 2, (H - bh) // 2
        px, cs, sn = 0.127 / c["mag"] / W, np.cos(c["srot"]), np.sin(c["srot"])
        du = (np.arange(bw) + x0 - W / 2)[None, :] * px
        dv = (np.arange(bh) + y0 - H / 2)[:, None] * px
        x, y = c["stageX"] - (cs * du + sn * dv), c["stageY"] - (-sn * du + cs * dv)
        inside = np.hypot(x - self.zone[0], y - self.zone[1]) < self.zone[2]
        sl = np.s_[y0:y0 + bh, x0:x0 + bw]
        self.img[sl] = np.clip(self.img[sl].astype(float) + inside * 0.3 * 65535, 0, 65535)


ZONE = (-2.5e-4, 3.5e-4, 2.5e-4)
WRITTEN = {"stageX", "stageY", "mag", "focus", "reduced"}


def test_locate_on_the_fake_microscope():
    s = ZoneFake(seed=3, zone=ZONE)
    s.c["mag"] = 950.0
    scope = Scope(s)
    signal.boost(scope)
    s.sets.clear()
    w0 = scope.writes
    t0 = s.t
    r = locate.locate(scope)
    assert r["ok"] and r["frames"] == 2
    assert r["writes"] == scope.writes - w0 <= 4 and len(s.sets) == r["writes"] == 2
    assert all(set(w) <= WRITTEN for w in s.sets), s.sets          # never wd or tilt
    assert set(s.sets[0]) >= {"stageY", "mag", "focus"}             # centre, zoom out and focus = wd in ONE write
    assert s.c["stageX"] == 0 and s.sets[0]["mag"] == 100 and s.sets[0]["focus"] == s.c["wd"]
    assert r["seconds"] == pytest.approx(s.t - t0) and 0 < r["seconds"] < 10
    x, y = r["best"]
    assert np.hypot(x - ZONE[0], y - ZONE[1]) < ZONE[2] * 1.3, r["best"]
    assert 0 < r["map"]["non_empty"] < 0.4 * r["map"]["blocks"]
    print(f"locate on the fake: {r['writes']} writes, {r['frames']} frames, {r['seconds']:.1f} s simulated")


def test_locate_says_so_when_there_is_nothing():
    s = NoisyFake(seed=4, bare=True)
    scope = Scope(s)
    signal.boost(scope)
    r = locate.locate(scope)
    assert not r["ok"] and r["best"] is None and r["map"]["non_empty"] == 0 and r["notes"]


def test_prepare_leaves_the_stage_at_the_located_position():
    s = ZoneFake(seed=3, zone=ZONE)
    s.c["mag"] = 950.0
    s.c["tilt"], s.c["rot"], s.c["srot"] = 0.4, 0.3, 0.0
    scope = Scope(s)
    t0 = s.t
    r = hunt.prepare(scope)
    assert r["ok"], r
    assert abs(r["focus"] - (s.c["wd"] + s.SURFACE)) < 20e-6
    assert r["located"] and (s.c["stageX"], s.c["stageY"]) == pytest.approx((r["located"]["x"], r["located"]["y"]))
    assert np.hypot(r["located"]["x"] - ZONE[0], r["located"]["y"] - ZONE[1]) < ZONE[2] * 1.3
    assert r["locate"]["ok"] and r["locate"]["writes"] <= 4 and r["locate"]["frames"] == 2
    assert r["writes"] == scope.writes == len(s.sets)
    assert s.c["mag"] == 950.0 and s.c["tilt"] == 0 and s.c["reduced"] is False
    assert not any({"wd", "rot"} & w.keys() for w in s.sets) and all(w["tilt"] == 0 for w in s.sets if "tilt" in w)
    print(f"prepare on the fake: {r['writes']} writes, {s.t - t0:.1f} s simulated, locate {r['locate']['writes']} "
          f"writes and {r['locate']['seconds']:.1f} s")


def test_prepare_does_not_sweep_focus_on_nothing():
    s = NoisyFake(seed=4, bare=True)
    scope = Scope(s)
    r = hunt.prepare(scope)
    assert not r["ok"]
    assert r["located"] is None and any("nothing found" in n for n in r["notes"])
    assert s.c["focus"] == 11.2e-3 and (s.c["stageX"], s.c["stageY"]) == (0, 0)
    assert not any(w.keys() & {"wd"} for w in s.sets)
