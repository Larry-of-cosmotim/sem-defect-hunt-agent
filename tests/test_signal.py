"""Signal, noise-robust sharpness and focus on shot-noise images. All offline."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage as ndi

from semhunt import Scope, hunt, signal, tune, vision
from semhunt.fake import FakeSession, H, W

RUNS = Path(__file__).resolve().parents[1] / "runs"
STAGE_KEYS = {"stageX", "stageY", "wd", "tilt", "rot"}


# ---- synthetic focus series
def scene(h=384, w=512, amp=0.4):
    """Radiance map of a die-like scene: pads with leads, a striped bar, crosses, on a flat substrate."""
    a = np.full((h, w), 0.4)
    for x in range(30, w - 40, 90):
        a[h // 2 - 18:h // 2 + 18, x:x + 36] = 0.85
        a[h // 2 + 18:h // 2 + h // 3, x + 16:x + 19] = 0.55
    a[20:90, 40:w // 2] = 0.55
    for x in range(44, w // 2, 12):
        a[20:90, x:x + 4] = 0.75
    for cy, cx in ((h - 50, w // 3), (h - 50, 2 * w // 3)):
        a[cy - 12:cy + 12, cx - 1:cx + 2] = 0.9
        a[cy - 1:cy + 2, cx - 12:cx + 12] = 0.9
    a[h - 30:h - 27, :] = 0.6
    return 0.4 + amp * (a - 0.4)


def noisy_frame(sc, defocus_um, e, seed, scale_um=35.0):
    """Blur of sigma = |defocus| / scale_um pixels (at least 0.5), then Poisson noise with a mean of ``e`` per pixel."""
    blur = ndi.gaussian_filter(sc, np.hypot(0.5, abs(defocus_um) / scale_um))
    counts = np.random.default_rng(seed).poisson(e * blur / blur.mean()).astype(float)
    return np.clip(counts / (2 * e) * 65535, 0, 65535).astype(np.uint16)


@pytest.mark.parametrize("e", [4, 18])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_robust_sharpness_has_a_peak_where_the_gradient_measure_has_none(e, seed):
    sc, defocus = scene(), np.arange(-600, 601, 100)
    views = [noisy_frame(sc, d, e, 100 * seed + i) for i, d in enumerate(defocus)]      # 512 x 384, a 50 % scan
    old = np.array([vision.sharpness(v) for v in views])
    assert old.max() / np.median(old) < 1.25                          # no usable peak
    c = tune.curve(views)
    assert tune.real_peak(c) and c["z"] >= 10 and tune.peak_contrast(c["q"], c["se"]) >= 1.2    # a clear peak
    assert abs(defocus[np.argmax(c["q"])]) <= 100


def test_noise_alone_has_no_peak_and_no_structure():
    r = np.random.default_rng(0)
    for e in (4, 18):
        flat = [np.clip(r.poisson(e, (192, 256)) / (2 * e) * 65535, 0, 65535).astype(np.uint16) for _ in range(7)]
        c = tune.curve(flat)
        assert not tune.real_peak(c)
        assert not vision.has_structure(flat[0])
        assert abs(np.mean([vision.robust_sharpness(f) for f in flat])) < 3 * c["se"]
    assert vision.has_structure(noisy_frame(scene(), 0, 18, 5))
    assert vision.structure(noisy_frame(scene(), 0, 4, 5)) > vision.structure(flat[0]) + 4


def test_robust_sharpness_keeps_the_clean_case():
    sc = scene(amp=1.0)
    views = [noisy_frame(sc, d, 1e5, i)[96:288, 128:384] for i, d in enumerate(np.arange(-600, 601, 100))]
    q = np.array([vision.robust_sharpness(v, 2) for v in views])
    old = np.array([vision.sharpness(v) for v in views])
    assert q.argmax() == old.argmax() == 6 and q.max() / np.median(q) > 3


# ---- structure on the real noisy frames (runs/ is not in git: skipped when absent)
REAL = {  # run directory: (frames with visible structure, frames of bare substrate), judged by looking at the frames
    "20261215-155430-collect-try-hunt-particle-find": ([40, 41, 42, 43, 44, 51, 52, 56, 57, 58, 59], [47, 48, 49, 54, 55]),
    "20261215-160102-signal-try-hunt-particle-find": ([26, 27, 28, 29, 30, 31, 36, 37, 38, 39, 42, 43, 44, 45],
                                                      [33, 34, 35, 41]),
}


@pytest.mark.parametrize("run", REAL)
def test_structure_separates_the_real_frames(run):
    if not (RUNS / run).exists():
        pytest.skip("run logs not available")
    seen, bare = REAL[run]
    load = lambda i: np.array(Image.open(RUNS / run / f"{i:04d}.png"))
    z_seen = [vision.structure(load(i)) for i in seen]
    z_bare = [vision.structure(load(i)) for i in bare]
    assert min(z_seen) > 6 > max(z_bare), (z_seen, z_bare)
    assert all(vision.has_structure(load(i)) for i in seen) and not any(vision.has_structure(load(i)) for i in bare)


def test_find_structure_points_at_the_structure():
    img = noisy_frame(scene(), 0, 18, 1)
    (u, v, z), = vision.find_structure(img, (128, 96), bin=4)
    assert z > 6 and 30 < v < 380 and 0 < u < 512
    bare = np.random.default_rng(2).poisson(18, (384, 512)) / 36 * 65535
    assert vision.find_structure(bare, (128, 96), bin=4)[0][2] < 6


# ---- a microscope with a beam current and shot noise
class NoisyFake(FakeSession):
    """FakeSession with what it lacks: a spot control, a beam current that depends on hv and spot (a different law
    from the one signal.boost assumes), shot noise from the electrons per pixel, and an optional bare substrate."""

    def __init__(self, seed=0, hidden=(), bare=False, zone=None, **kw):
        super().__init__(seed, **kw)
        self.hidden, self.bare, self.zone, self.sets = set(hidden), bare, zone, []     # zone: (x, y, radius) [m]
        self.c.update(hv=4000.0, dwell=6e-7, spot=6, contrast=50.0)        # the bad start: ~4 e-/px
        self.c["focus"] = 11.2e-3

    def current(self):
        return 0.55e-12 * 1.9 ** (self.c["spot"] - 4) * (self.c["hv"] / 15e3) ** 0.35

    def electrons(self):
        return self.current() * self.c["dwell"] / 1.602e-19

    def schema(self):
        out = super().schema()
        out["controls"].append({"key": "spot", "kind": "number", "min": 1, "max": 10, "value": self.c["spot"]})
        out["controls"] = [x for x in out["controls"] if x["key"] not in self.hidden]
        return out

    def set(self, **v):
        assert not self.hidden & v.keys(), "a locked control was written"
        self.sets.append(dict(v))
        if "spot" in v:
            v["spot"] = float(np.clip(v["spot"], 1, 10))
        return super().set(**v)

    def readouts(self):
        r = super().readouts()
        return r | {"probeCurrent": self.current(), "dwell": self.c["dwell"], "hv": self.c["hv"], "spot": self.c["spot"]}

    def _scan(self):
        super()._scan()
        c = self.c
        f = c["rsize"] / 100 if c["reduced"] else 1.0
        bw, bh = int(W * f), int(H * f)
        sl = np.s_[(H - bh) // 2:(H + bh) // 2, (W - bw) // 2:(W + bw) // 2]
        a = np.full((bh, bw), 0.5) if self.bare else self.img[sl].astype(float) / 65535
        if self.zone:                       # structure only inside a disc; bare substrate elsewhere
            px, cs, sn = 0.127 / c["mag"] / W, np.cos(c["srot"]), np.sin(c["srot"])
            du = (np.arange(bw) + (W - bw) // 2 - W / 2)[None, :] * px
            dv = (np.arange(bh) + (H - bh) // 2 - H / 2)[:, None] * px
            x, y = c["stageX"] - (cs * du + sn * dv), c["stageY"] - (-sn * du + cs * dv)
            a = np.where(np.hypot(x - self.zone[0], y - self.zone[1]) < self.zone[2], a, 0.5 + 0.0 * a)
        e = self.electrons()
        n = self.rng.poisson(e * np.clip(a, 0, 1) / 0.5)
        self.img[sl] = np.clip(n / (2 * e), 0, 1) * 65535


def test_boost_picks_sensible_settings_and_never_writes_the_stage():
    s = NoisyFake(seed=1)
    scope = Scope(s)
    e0 = s.electrons()
    assert e0 < 6
    r = signal.boost(scope, target_e=40)
    assert r["set"]["hv"] == 15000 and r["set"]["spot"] == 8
    assert 0.6 * 40 < s.electrons() < 1.6 * 40 and r["electrons_per_px"] == pytest.approx(s.electrons())
    assert r["writes"] <= 2 and scope.writes == r["writes"] == len(s.sets)
    assert s.sets[0].keys() == {"hv", "spot", "dwell"}                 # one write sets all three
    assert not any(STAGE_KEYS & w.keys() for w in s.sets)
    assert r["frame_time"] <= 2.0
    again = signal.boost(scope, target_e=40)                           # already good: nothing to write
    assert again["writes"] == 0


def test_boost_skips_locked_controls_and_respects_the_frame_time():
    s = NoisyFake(seed=1, hidden=("spot", "hv"))
    r = signal.boost(Scope(s), target_e=40)
    assert set(r["skipped"]) == {"hv", "spot"} and s.c["hv"] == 4000 and s.c["spot"] == 6
    assert r["electrons_per_px"] > 10 and not any(w.keys() - {"dwell"} for w in s.sets)
    s = NoisyFake(seed=1, hidden=("dwell", "spot", "hv"))
    r = signal.boost(Scope(s))
    assert r["writes"] == 0 and r["skipped"] and s.sets == []
    s = NoisyFake(seed=1)
    r = signal.boost(Scope(s), target_e=4000, max_frame_time=1.0)        # asks for the impossible
    assert r["frame_time"] <= 1.05 and r["notes"]


def test_boost_without_a_current_readout_still_raises_the_dwell():
    class Blind(NoisyFake):
        def readouts(self):
            return {k: v for k, v in super().readouts().items() if k != "probeCurrent"}

    s = Blind(seed=1)
    r = signal.boost(Scope(s))
    assert r["electrons_per_px"] is None and 6e-7 < s.c["dwell"] <= 1.6e-6 and r["notes"]


def test_focus_report_says_so_when_there_is_nothing_to_focus_on():
    s = NoisyFake(seed=2, bare=True)
    signal.boost(Scope(s))
    scope = Scope(s)
    start = s.c["focus"]
    r = tune.focus_report(scope, steps=(200e-6, 60e-6), n=(9, 5), rsize=50)
    assert not r["ok"] and r["reason"] and s.c["focus"] == start and r["contrast"] == 1.0
    assert len(r["curves"]) == 1                                         # gave up after the first sweep


def test_prepare_on_a_noisy_microscope():
    s = NoisyFake(seed=3)
    s.c["mag"] = 950.0
    s.c["tilt"], s.c["rot"], s.c["srot"] = 0.4, 0.3, 0.0
    scope = Scope(s)
    home = {k: s.c[k] for k in ("mag", "wd")}
    r = hunt.prepare(scope)
    truth = s.c["wd"] + s.SURFACE
    assert r["ok"], r
    assert abs(r["focus"] - truth) < 20e-6 and abs(s.c["focus"] - r["focus"]) < 1e-12
    assert r["focus_contrast"] > 1.1 and 0.6 * 40 < r["electrons_per_px"] < 1.6 * 40
    assert r["writes"] == scope.writes == len(s.sets) and r["writes"] <= 35, r["writes"]
    assert {k: s.c[k] for k in home} == home                              # same zoom and height as at the start
    assert (s.c["stageX"], s.c["stageY"]) == pytest.approx((r["located"]["x"], r["located"]["y"]))   # stays on the sample
    assert s.c["tilt"] == 0 and not s.readouts()["touchAlarm"]
    assert not any({"wd", "rot"} & w.keys() for w in s.sets)                # never the height; tilt only to 0
    assert all(w["tilt"] == 0 for w in s.sets if "tilt" in w)
    assert s.c["reduced"] is False


def test_prepare_reports_failure_on_bare_substrate_and_keeps_the_start_focus():
    s = NoisyFake(seed=4, bare=True)
    scope = Scope(s)
    r = hunt.prepare(scope)
    assert not r["ok"] and r["notes"] and s.c["focus"] == 11.2e-3 and r["writes"] <= 40


def test_prepare_leaves_a_clean_microscope_alone_where_it_can():
    s = FakeSession(seed=5)                                              # no spot, no current read-out
    scope = Scope(s)
    r = hunt.prepare(scope)
    assert r["ok"] and abs(r["focus"] - (s.c["wd"] + s.SURFACE)) < 20e-6 and r["electrons_per_px"] is None


# ---- honest verdict when the noise cannot be measured (docs/FOCUS_VERDICT.md)
def doubled(img):
    """A 512x384 scan as the instrument delivers it at 1024x768: every pixel doubled."""
    return np.repeat(np.repeat(img, 2, 0), 2, 1)


def sweep_views(e=18, amp=0.4):
    return [noisy_frame(scene(192, 256, amp), d, e, i) for i, d in enumerate(np.arange(-400, 401, 100))]


def test_native_undoes_pixel_doubling():
    img = noisy_frame(scene(), 0, 18, 1)
    for off in (0, 1):
        a, f, (u0, v0) = vision.native(doubled(img)[off:, off:])
        assert f == 2 and (u0, v0) == (off, off) and np.array_equal(a, img[off:, off:])
    assert vision.native(img)[1] == 1
    (u, v, z), = vision.find_structure(img, (128, 96), bin=4)
    assert vision.find_structure(doubled(img), (256, 192), bin=4) == [(2 * u, 2 * v, z)]


def test_a_pixel_doubled_sweep_has_the_same_finite_z():
    views = sweep_views()
    a, b = tune.curve(views), tune.curve([doubled(v) for v in views])
    assert b["z"] == pytest.approx(a["z"]) and b["z"] < 1e3 and np.allclose(a["q"], b["q"])


def test_an_unmeasurable_noise_is_an_error_not_a_number():
    img = noisy_frame(scene(), 0, 18, 1)
    for bad in (np.repeat(img[::2], 2, 0),                 # copied rows only: A - B = 0
                np.zeros_like(img), np.full_like(img, 65535),
                np.where(np.random.default_rng(0).random(img.shape) < 0.9, 0, img).astype(np.uint16)):
        with pytest.raises(vision.NoiseError):
            tune.curve([bad] * 7)
        assert not vision.has_structure(bad) and vision.find_structure(bad, (128, 96), bin=4) == []


def test_noise_around_the_clip_level_gives_no_peak():
    r = np.random.default_rng(0)
    for mean in (-0.05, 0.02, 0.98, 1.05):
        views = [(np.clip(mean + r.normal(0, 0.06, (192, 256)), 0, 1) * 65535).astype(np.uint16) for _ in range(9)]
        try:
            assert not tune.real_peak(tune.curve(views))
        except vision.NoiseError:
            pass


class DoubledFake(NoisyFake):
    """Frames come out pixel-doubled, like a 512x384 scan."""

    def image(self):
        img = self.img.copy()
        r = self.c["rsize"] / 100 if self.c["reduced"] else 1.0
        bw, bh = int(W * r), int(H * r)
        sl = np.s_[(H - bh) // 2:(H + bh) // 2, (W - bw) // 2:(W + bw) // 2]
        img[sl] = doubled(img[sl][::2, ::2])
        return img


@pytest.mark.parametrize("bare", [False, True])
def test_focus_report_on_a_pixel_doubled_microscope(bare):
    s = DoubledFake(seed=3, bare=bare)
    signal.boost(Scope(s))
    s.c["mag"] = 300.0
    start = s.c["focus"]
    r = tune.focus_report(Scope(s), steps=(200e-6, 60e-6), n=(9, 5), rsize=50)
    assert r["z"] < 1e4
    if bare:
        assert not r["ok"] and r["reason"] and s.c["focus"] == start
    else:
        assert r["ok"], r["reason"]
        assert abs(r["focus"] - (s.c["wd"] + s.SURFACE)) < 40e-6


def test_focus_report_refuses_a_clipped_image():
    s = NoisyFake(seed=3)
    s.c.update(mag=300.0, brightness=-100.0, contrast=10.0)
    start = s.c["focus"]
    r = tune.focus_report(Scope(s), rsize=50)
    assert not r["ok"] and "clipped" in r["reason"] and r["z"] == 0 and s.c["focus"] == start


def test_a_clearly_peaked_direction_elsewhere_is_a_conflict():
    xs, i = np.arange(9.0), np.arange(9)
    bell = lambda at: np.exp(-((i - at) / 2.5) ** 2)
    c = lambda x, y: {"q": x + y, "xy": np.stack([x, y], 1)}
    assert tune.xy_conflict(xs, c(bell(3), 5 * bell(7))) == pytest.approx(4, abs=0.5)     # y (streaks) owns the sum
    assert tune.xy_conflict(xs, c(bell(4), bell(5))) == 0                                # a small line-focus split
    flat = 0.01 * np.random.default_rng(1).random(9)
    assert tune.xy_conflict(xs, c(flat, bell(6))) == 0                  # edges in one direction only: no objection


# the recorded sweeps: nine coarse frames from ``first`` (runs/ is not in git: skipped when absent)
def recorded_sweep(run, first):
    if not (RUNS / run).exists():
        pytest.skip("run logs not available")
    load = lambda i: np.array(Image.open(RUNS / run / f"{i:04d}.png"))[192:576, 256:768]     # rsize 50
    return [load(i) for i in range(first, first + 9)]


def test_recorded_pixel_doubled_sweep():
    c = tune.curve(recorded_sweep("20261215-233635-collect-try-hunt-track-crack", 5))
    assert tune.real_peak(c) and 10 < c["z"] < 100 and np.argmax(c["q"]) == 4
    assert tune.xy_conflict(np.arange(9.0), c) == 0


def test_recorded_healthy_sweep_is_unchanged():
    c = tune.curve(recorded_sweep("20261215-224018-collect-try-hunt-pad-crack", 10))
    assert c["bin"] == 4 and c["z"] == pytest.approx(23, abs=2) and tune.real_peak(c)
    assert tune.peak_contrast(c["q"], c["se"]) == pytest.approx(3.1, abs=0.2)
    assert tune.xy_conflict(np.arange(9.0), c) == 0


def test_recorded_streaked_sweep_gets_no_verdict():
    views = recorded_sweep("20261215-233946-collect-try-hunt-patch-etched", 10)
    s = NoisyFake(seed=1)
    start, xs = s.c["focus"], []

    class Recorded(Scope):                     # hands out the recorded frames in sweep order
        def grab(self, **controls):
            self.set(**controls)
            xs.append(controls["focus"])
            return type("F", (), {"view": views[len(xs) - 1]})

    r = tune.focus_report(Recorded(s), steps=(200e-6,), n=9)
    assert not r["ok"] and "x and y" in r["reason"] and s.c["focus"] == start


# ---- levels
class GainFake(FakeSession):
    """A microscope with the video response fitted to the live frames: gain exponential in contrast."""

    def __init__(self, signal_map, c0, start, drift=0.0):
        super().__init__(0)
        self.sig, self.c0, self.drift, self.frames = signal_map, c0, drift, 0
        self.c["contrast"], self.c["brightness"] = start

    def _scan(self):
        g = np.exp(0.028 * (self.c["contrast"] - self.c0))
        a = 0.5 + g * (self.sig - 0.5) + self.c["brightness"] / 100 + self.drift * self.frames
        self.frames += 1
        self.img = (np.clip(a, 0, 1) * 65535).astype(np.uint16)


def pads_signal():
    """Signal whose 1-99 % range is 0.1..0.9 at contrast 74 and brightness 37, like the pad-crack run."""
    r = np.random.default_rng(0)
    out = np.where(r.random((H, W)) < 0.15, 0.75, 0.3) + r.normal(0, 0.07, (H, W))
    p1, p99 = np.percentile(out[H // 4:-H // 4, W // 4:-W // 4], (1, 99))
    return 0.5 + (0.1 + (out - p1) * 0.8 / (p99 - p1)) - 0.37 - 0.5


@pytest.mark.parametrize("start", [(60, 4), (50, 4), (95, 30)])
@pytest.mark.parametrize("drift", [0.0, 0.015])
def test_auto_levels_converges_on_an_exponential_gain(start, drift):
    s = GainFake(pads_signal(), 74, start, drift)
    assert tune.auto_levels(Scope(s)) and s.frames <= (6 if start[0] > 90 else 4), (s.frames, s.c["contrast"], s.c["brightness"])


def test_auto_levels_keeps_the_best_setting_when_it_cannot_converge():
    class Stuck(GainFake):          # a floor that no setting moves
        seen = []

        def _scan(self):
            super()._scan()
            self.img = np.maximum(self.img, 20000)
            p1, p99, dark, bright = vision.levels(self.img[H // 4:-H // 4, W // 4:-W // 4])
            self.seen.append((abs(p1 - 0.1) + abs(p99 - 0.9) + dark + bright,
                              self.c["contrast"], self.c["brightness"]))

    s = Stuck(pads_signal(), 74, (60, 4))
    assert not tune.auto_levels(Scope(s))
    assert (s.c["contrast"], s.c["brightness"]) == min(s.seen, key=lambda x: x[0])[1:]


@pytest.mark.parametrize("run,frame,c0,b0,start", [
    ("20261215-224018-collect-try-hunt-pad-crack", 7, 69.79, 40.57, (60, 4)),
    ("20261215-233946-collect-try-hunt-patch-etched", 8, 74.19, 33.09, (50, 4))])
def test_auto_levels_on_a_recorded_frame(run, frame, c0, b0, start):
    if not (RUNS / run).exists():
        pytest.skip("run logs not available")
    img = np.array(Image.open(RUNS / run / f"{frame:04d}.png")) / 65535
    s = GainFake(0.5 + (img - 0.5 - b0 / 100), c0, start)
    assert tune.auto_levels(Scope(s)) and s.frames <= 4
