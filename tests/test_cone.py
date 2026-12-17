"""Offline cone measurement and practice collector checks."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import gaussian_filter

from semhunt import cone, survey
from semhunt.agent.fake_task import make_fake
from semhunt.runlog import RunLog
from semhunt.scope import Frame, UnsafeMove

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("collect_cone", ROOT/"scripts/collect_cone.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)


def render(degrees, nm):
    rng = np.random.default_rng(16)
    width = 600*np.tan(np.deg2rad(degrees))/nm
    size = int(2*(150/nm+width+10))
    y, x = np.indices((size*5, size*5))
    r = np.hypot(x % size-size/2+.3, y % size-size/2-.1)
    mean = np.where(r < 150/nm, .5, np.where(r < 150/nm+width, 1., .25))
    return rng.poisson(40*gaussian_filter(mean, .85))


@pytest.mark.parametrize("degrees,nm", [(3, 6), (6, 12), (10, 20), (20, 30)])
def test_angle(degrees, nm):
    result = cone.pillar_wall_angle(render(degrees, nm), nm*1e-9, .6e-6)
    print(degrees, result)
    assert result["n"] >= 20 and not result["problems"]
    assert result["angle"] == pytest.approx(np.deg2rad(degrees), rel=.1)


def test_unresolved():
    assert cone.pillar_wall_angle(render(3, 25), 25e-9)["problems"]
    assert cone.pillar_wall_angle(np.zeros((100, 100)), 25e-9)["angle"] is None


@pytest.mark.parametrize("stamp,xy", [("062106", (-284, 87)), ("053600", (-235, -74)), ("092142", (-268, -26))])
def test_saved(stamp, xy):
    run = next((ROOT/"runs").glob(f"20261216-{stamp}-agent-try-hunt-patch-*"), None)
    if not run:
        pytest.skip("local practice survey absent")
    rows = [json.loads(line) for line in (run/"events.jsonl").read_text().splitlines()]
    tiles = [r for r in rows if r["kind"] == "frame" and r["readouts"]["mag"] == 300][-20:]
    frames = []
    for row in tiles:
        ro = row["readouts"]
        frames.append(Frame(np.asarray(Image.open(run/row["file"])), ro, -ro["stage"]["rot"]))
    pixel = frames[0].pixel
    img, stage = survey.mosaic(frames, pixel)
    u, v, size = cone.find_test_area(img, pixel)
    assert np.array(stage(u, v))*1e6 == pytest.approx(xy, abs=2)
    assert 58 < size*pixel*1e6 < 65


@pytest.mark.parametrize("charge_at", [None, 4500, 9300])
def test_ladder(tmp_path, monkeypatch, charge_at):
    s, _ = make_fake(0, "locate")
    s.enable_dose_charging()
    log = RunLog("cone", tmp_path)
    scope = cc.GuardedScope(s, log)
    scope.limits["dwell"]["max"] = 10e-6
    original = scope.grab
    charged = False
    scores = iter([1, 1, 3, 1, 4, 2])

    def grab(**kw):
        nonlocal charged
        if log.n:
            assert json.loads((log.dir/"cone.json").read_text())["saved_frames"] == log.n
        f = original(**kw)
        if kw["mag"] == charge_at and not charged:
            f.ro["charging"] = charged = True
        return f

    monkeypatch.setattr(scope, "grab", grab)
    monkeypatch.setattr(cc.vision, "robust_sharpness", lambda img: 0 if scope.ro["charging"] else next(scores))
    monkeypatch.setattr(cc.hunt, "prepare", lambda scope: {})
    monkeypatch.setattr(cc.survey, "scan", lambda scope, mag: [scope.grab(mag=mag)])
    monkeypatch.setattr(cc.cone, "find_test_area", lambda img, pixel: (200, 150, 155))
    out = cc.collect_cone(scope)
    assert json.loads((log.dir/"cone.json").read_text())["area"]
    assert out["stopped"] is None
    rows = out["frames"]
    clean = [r for r in rows if not r["charging"]]
    assert [r["mag"] for r in clean] == [1000, 2200, 4500, 9300, 9300, 9300]
    assert [r["spot"] for r in clean[:4]] == [7, 6, 2 if charge_at == 4500 else 3, 1]
    assert all(r["detector"] == "bse" and r["rate"] <= cc.SAFE_RATE for r in rows)
    assert clean[0]["electrons"] == pytest.approx(clean[1]["electrons"])
    assert clean[-1]["dwell"] == 10e-6
    assert out["best_frame"] == clean[4]["frame"]
    assert scope.c["focus"] == clean[4]["focus"]
    assert scope.writes < 20
    if charge_at:
        assert charged and len(rows) == 7
        assert scope.c["stageX"] - out["area"]["x"] == pytest.approx(.127/9300)


def test_live_square():
    run = next((ROOT/"runs").glob("20261216-104112-cone-try-hunt-cone-angle"), None)
    if not run:
        pytest.skip("local cone run absent")
    img = np.asarray(Image.open(run/"0038.png"))
    assert cone.pillar_wall_angle(img, .127/1024/1000) == dict(
        angle=None, spread=None, n=0, problems=["too few bright rings"])


def test_termination(tmp_path, monkeypatch):
    from types import SimpleNamespace
    released = []
    monkeypatch.setattr(cc, "from_env", lambda: SimpleNamespace(challenge=lambda name: {}))
    monkeypatch.setattr(cc.briefmod, "parse", lambda d: SimpleNamespace(scored=False, answer_type="measure"))
    monkeypatch.setattr(cc, "_open", lambda *a: SimpleNamespace(schema=lambda: {}))
    monkeypatch.setattr(cc, "RunLog", lambda name: RunLog(name, tmp_path))
    monkeypatch.setattr(cc, "_release", lambda *a: released.append(a))
    def terminate(*args):
        cc.os_signal.raise_signal(cc.os_signal.SIGTERM)
    monkeypatch.setattr(cc, "GuardedScope", terminate)
    with pytest.raises(SystemExit):
        cc.main(["try-hunt-cone-angle"])
    assert len(released) == 1


def test_guards(monkeypatch):
    with pytest.raises(SystemExit):
        cc.main(["hunt-cone-angle"])
    from types import SimpleNamespace
    monkeypatch.setattr(cc, "from_env", lambda: SimpleNamespace(challenge=lambda name: {}))
    monkeypatch.setattr(cc.briefmod, "parse", lambda d: SimpleNamespace(scored=True))
    with pytest.raises(SystemExit):
        cc.main(["try-scored"])
    s, _ = make_fake(0, "locate")
    scope = cc.GuardedScope(s, max_writes=0)
    with pytest.raises(cc.Stop):
        scope.set(mag=1234)
    for change in (dict(wd=.01), dict(tilt=.1)):
        with pytest.raises(UnsafeMove):
            scope.set(**change)
    scope.ro["touchAlarm"] = True
    with pytest.raises(UnsafeMove):
        scope._check_alarm()
    assert scope.alarm


@pytest.mark.parametrize("a,b,nm", [(3, 5, 6), (6, 10, 10), (10, 20, 13), (20, 30, 16),
                                     (10, 25.3966, 13.3), (20, 5, 13)])
def test_tilted_measurement(a, b, nm):
    alpha, beta = np.radians([a, b])
    c, s = np.cos(beta), np.sin(beta)
    # Project stacked circular slices. A top disc occludes the side.
    size = int(1300/nm)
    y, x = (np.indices((size, size))-size/2)*nm
    wall = np.zeros_like(x, dtype=bool)
    for z in np.linspace(0, 600, 101):
        wall |= x*x + ((y+(z-300)*s)/c)**2 <= (150+(600-z)*np.tan(alpha))**2
    top = x*x + ((y+300*s)/c)**2 <= 150**2
    tile = np.where(top, 20., np.where(wall, 40., 10.))
    img = np.random.default_rng(8).poisson(gaussian_filter(np.tile(tile, (6, 6)), .85))
    for view in (img, img[::-1]):
        result = cone.tilted_wall_angle(view, nm*1e-9, .6e-6, beta)
        assert result["angle"] == pytest.approx(alpha, rel=.1), result
        assert not result["problems"], result


def test_tilt_limits():
    assert cc._limit(0, None) == 0
    assert cc._limit(.44, None) == .44
    for value in (-1, 26, np.nan):
        with pytest.raises(UnsafeMove):
            cc._limit(.44, value)
    with pytest.raises(SystemExit):
        cc.main(["try-hunt-cone-angle", "--max-tilt-deg", "35.1"])


def test_step_alarm(monkeypatch):
    s, _ = make_fake(0, "locate")
    scope = cc.GuardedScope(s)
    scope.c.update(wd=.01, tilt=0.)
    scope.wd_floor = .01
    scope.ro.update(stage=dict(wd=.01, tilt=0.), wdMin=.003, touchAlarm=False,
                    panel={"stageMeta": "Z limit ≥ 3.00 mm (touch alarm) · eucentric"})
    scope.limits["tilt"] = {"max": .785}
    scope.tilt_ceiling = .06
    scope.target = .06
    for b in (-.01, .061, np.nan):
        with pytest.raises(UnsafeMove):
            scope.set(tilt=b)
    assert not scope.writes
    monkeypatch.setattr(s, "set", lambda **kw: {"applied": kw})
    monkeypatch.setattr(s, "wait", lambda seconds: {"readouts": dict(scope.ro, touchAlarm=True)})
    with pytest.raises(UnsafeMove, match="touch alarm"):
        scope.set(tilt=.05)
    assert scope.alarm
    with pytest.raises(UnsafeMove):
        scope.set(tilt=0.)
    assert scope.writes == 1


def test_tilt_center():
    img = np.zeros((300, 400))
    img[102:206, 146:266] = 1
    f = Frame(img, dict(pixel=.5e-6, stage=dict(x=0, y=0, tilt=np.pi/6)))
    assert cc._recenter(f) == pytest.approx((-5.5*.5e-6, -3.5*.5e-6/np.cos(np.pi/6)))


def test_clearance_planning(capsys):
    assert cc._clearance_table(90) == pytest.approx(31)
    assert cc._clearance_table(20) == pytest.approx(14.5505, abs=.001)
    scope = cc.GuardedScope(make_fake(0, "locate")[0])
    scope.ro["wdMin"] = .003
    scope.c.update(tilt=.44, wd=.010729)
    scope.limits.update(wd=dict(min=.003, max=.03), tilt=dict(max=.785))
    assert cc._preflight(scope, None) == cc._preflight(scope, 0) == 0
    with pytest.raises(UnsafeMove, match="insufficient"):
        cc._preflight(scope, 20)
    with pytest.raises(UnsafeMove, match="unknown holder"):
        cc._preflight(scope, 5)
    scope.limits["wd"]["max"] = .012
    with pytest.raises(UnsafeMove, match="outside schema"):
        cc._preflight(scope, 20)
    with pytest.raises(SystemExit):
        cc.main(["try-hunt-cone-angle", "--max-tilt-deg", "90"])
    assert "90 deg: 6.850 16.000 31.000" in capsys.readouterr().out
    assert not scope.writes


def opening_scope(monkeypatch, **kwargs):
    s, _ = make_fake(0, "locate")
    s.enable_dose_charging()
    s.c.update(tilt=.4433, srot=.2)
    scope = cc.GuardedScope(s, **kwargs)
    scope.ro["panel"]["stageMeta"] = "eucentric"
    scope.limits["dwell"]["max"] = 10e-6
    send = s.set

    def checked(**kw):
        assert not {"tilt", "wd", "stageZ", "rot"}.intersection(kw)
        return send(**kw)

    monkeypatch.setattr(s, "set", checked)
    return scope


def test_opening_ladder(monkeypatch, tmp_path):
    scope = opening_scope(monkeypatch, log=RunLog("cone", tmp_path))
    monkeypatch.setattr(cone, "tilted_test_area", lambda f: dict(x=-250e-6, y=80e-6, side_m=60e-6))
    out = cc.collect_cone(scope, tilted_start=True)
    assert out["stopped"] is None
    assert out["start"]["tilt_rad"] == .4433
    assert out["frames"][-1]["mag"] == 9300
    assert len(out["geometry"]) == scope.log.n
    assert all(r["tilt_rad"] == .4433 and "wall" in r for r in out["geometry"])
    assert scope.c["stageX"] == -250e-6 and scope.c["srot"] == 0
    assert scope.writes <= 119 and scope.seconds() < 275
    assert "ok" in out["prepare"]["alignment"]
    assert min(r["mag"] for r in out["frames"]) >= 2000
    assert [r["mag"] for r in out["frames"] if r.get("effective_electrons", 0) >= 40] == [4500, 9300]


def test_opening_flat(monkeypatch):
    scope = cc.GuardedScope(make_fake()[0])
    monkeypatch.setattr(cc, "_run", lambda scope, out: out.update(flat=True))
    out = cc.collect_cone(scope, tilted_start=True)
    assert out["flat"] and "below 10" in out["fallback"]


@pytest.mark.parametrize("case", ["write", "time", "alarm", "short"])
def test_opening_stops(monkeypatch, case):
    scope = opening_scope(monkeypatch, max_writes=1 if case == "write" else 119,
                          max_seconds=0 if case == "time" else 275)
    if case == "alarm":
        monkeypatch.setattr(scope.s, "wait", lambda seconds: {"readouts": dict(scope.ro, touchAlarm=True)})
    if case == "short":
        scope.ro["stage"]["wd"] = .0059
    out = cc.collect_cone(scope, tilted_start=True)
    assert ("WD below" if case == "short" else case) in out["stopped"]
    assert scope.writes <= (0 if case in ("time", "short") else 2)
    if case == "alarm":
        assert scope.alarm
        with pytest.raises(UnsafeMove):
            scope.set(mag=400)


def test_rectified_square():
    f = Frame(np.zeros((768, 1024)), dict(pixel=1.24e-6, stage=dict(x=0., y=0., rot=.78, tilt=.57)))
    v, u = np.indices(f.img.shape)
    x, y = np.linalg.solve(f.matrix(), np.array([512-u, 384-v]).reshape(2, -1)*f.pixel)
    f.img[:] = (np.maximum(abs(x+270e-6), abs(y-90e-6)) < 30e-6).reshape(f.img.shape)
    area = cone.tilted_test_area(f)
    assert (area["x"], area["y"]) == pytest.approx((-270e-6, 90e-6), abs=2e-6)


def test_rotated_noisy_lattice():
    # 8 independent scans at ~5 incident electrons/pixel, ideal bright wall.
    beta, alpha = .4433, np.radians(14)
    c, s = np.cos(beta), np.sin(beta)
    rot, pitch, nm = -.489, 1100, 13.33
    y, x = np.indices((768, 1024))*nm
    u = (x*np.cos(rot)+y*np.sin(rot)/c) % pitch - pitch/2
    v = (-x*np.sin(rot)+y*np.cos(rot)/c) % pitch - pitch/2
    x, y = u*np.cos(rot)-v*np.sin(rot), c*(u*np.sin(rot)+v*np.cos(rot))
    top = x*x+((y+300*s)/c)**2 <= 140**2
    wall = np.zeros_like(top)
    for z in np.linspace(0, 600, 41):
        wall |= x*x+((y+(z-300)*s)/c)**2 <= (140+(600-z)*np.tan(alpha))**2
    mean = gaussian_filter(np.where(top, 2.5, np.where(wall, 5., 1.25)), .85)
    img = np.random.default_rng(12).poisson(mean*8)/8
    result = cone.tilted_wall_angle(img, nm*1e-9, tilt=beta)
    assert result["angle"] == pytest.approx(alpha, rel=.1), result
    assert result["spread"] < .1*alpha


@pytest.mark.parametrize("persistent", [False, True])
def test_clipped_retry(monkeypatch, tmp_path, persistent):
    scope = opening_scope(monkeypatch, log=RunLog("cone", tmp_path))
    monkeypatch.setattr(cone, "tilted_test_area", lambda f: dict(x=-250e-6, y=80e-6, side_m=60e-6))
    original = scope.grab
    failed = []

    def clipped(**kw):
        frame = original(**kw)
        if kw.get("mag") == 9300 and (persistent or not failed):
            failed.append(scope.c["contrast"])
            frame.img[:] = 0
        return frame

    monkeypatch.setattr(scope, "grab", clipped)
    out = cc.collect_cone(scope, tilted_start=True)
    assert len(failed) == 1+int(persistent)
    assert scope.c["contrast"] < failed[0]
    assert out["stopped"] == ("noise still unmeasurable after levels retry" if persistent else None)


def test_stripes_are_not_walls():
    y, x = np.indices((384, 512))
    stripes = np.cos(2*np.pi*(16*x/512-7*y/384))
    noisy = stripes+np.random.default_rng(22).normal(0, 3, stripes.shape)
    result = cone.tilted_wall_angle(noisy, 27.56e-9, tilt=.4433)
    assert result["angle"] is None and result["problems"]


def test_tilted_optical_search(monkeypatch):
    # Fixed noise and a tilted square grating. Residual astigmatism
    # attenuates one reflection more than the other; focus varies by row.
    scope = opening_scope(monkeypatch)
    scope.fixed_tilt = scope.c["tilt"]
    start = scope.c["focus"]
    scope.set(stigX=0., stigY=0.)
    y, x = np.indices((192, 256))
    noise = np.random.default_rng(71).normal(size=x.shape)
    frame = Frame(noise, dict(pixel=.77e-6/12, stage=dict(tilt=.4433, rot=-.489)))
    u, v = np.linalg.inv(frame.matrix()) @ np.stack([x, y]).reshape(2, -1)
    a, b = np.cos(np.pi*np.array([u, v])/6).reshape(2, *x.shape)
    calls = []

    def capture(mag, **kw):
        calls.append(kw)
        scope.set(mag=mag, **kw)
        c = scope.c
        d = (c["focus"]-start)*1e6 - 15 + (y-96)*.1
        residual = (c["stigX"]-.3)**2 + (c["stigY"]+.1)**2
        frame.img = noise + np.exp(-(d/25)**2)*(a + .55*b*np.exp(-9*residual))
        return dict(peaks=cone.pillar_peaks(frame), band=cone.pillar_peaks(frame, True))

    cc._optics(scope, capture, 2200, capture(2200), True)
    assert scope.c["focus"] == pytest.approx(start+15e-6, abs=3e-6)
    assert scope.c["stigX"] == pytest.approx(.3)
    assert scope.c["stigY"] == pytest.approx(-.1)
    assert len(calls) <= 65 and scope.writes <= 80


def approach_scope(monkeypatch):
    s, _ = make_fake(0, "locate")
    s.enable_dose_charging()
    s.c.update(wd=.010729, tilt=.4433, mag=100, focus=.01071)
    scope = cc.GuardedScope(s)
    scope.fixed_tilt = s.c["tilt"]
    scope.opening_rot = 0.
    scope.ro["panel"]["stageMeta"] = "eucentric"
    scope.limits["dwell"]["max"] = 10e-6
    scope.moves = []
    send = s.set

    def checked(**kw):
        assert not {"tilt", "stageZ", "rot"}.intersection(kw)
        if "wd" in kw:
            assert len(kw) == 1 and kw["wd"] >= .007
            assert 0 < s.c["wd"]-kw["wd"] <= (.0011 if scope.moves else .0005)+1e-12
            scope.moves.append(kw["wd"])
        return send(**kw)

    monkeypatch.setattr(s, "set", checked)
    monkeypatch.setattr(cone, "tilted_test_area", lambda f: dict(
        x=f.ro["stage"]["x"]+1e-6, y=0., side_m=60e-6))
    return scope


def test_wd_path(monkeypatch):
    scope = approach_scope(monkeypatch)
    out = cc.collect_cone(scope, True, .007)
    assert out["stopped"] is None
    assert len(scope.moves) == len(out["approach"]) == 4
    assert scope.moves[-1] == scope.wd_floor == .007
    assert scope.moves == pytest.approx(np.linspace(.010229, .007, 4))
    assert [r["recenter"] for r in out["approach"]] == [False, False, False, True]
    assert all(r["alarm"] is False for r in out["approach"])
    assert scope.writes <= 119
    with pytest.raises(UnsafeMove):
        scope.set(wd=.0071)


def test_wd_rejected(monkeypatch):
    scope = approach_scope(monkeypatch)
    with pytest.raises(UnsafeMove):
        scope.set(wd=.0105)
    with pytest.raises(UnsafeMove):
        scope.check_target(.00699)
    scope.approach_target = .007
    with pytest.raises(UnsafeMove):
        scope._wd_step(.010)
    scope.approved_step = .0011
    with pytest.raises(UnsafeMove):
        scope._wd_step(.009529)
    scope.fixed_tilt = np.radians(27)
    with pytest.raises(UnsafeMove):
        scope.check_target(.007)
    assert not scope.writes


@pytest.mark.parametrize("fault", ["alarm", "missing", "wd", "minimum", "tilt", "lost"])
def test_wd_fault(monkeypatch, fault):
    scope = approach_scope(monkeypatch)
    read = scope.s.readouts

    def faulty():
        r = read()
        if len(scope.moves) == 2:
            if fault == "alarm":
                r["touchAlarm"] = True
            elif fault == "missing":
                del r["touchAlarm"]
            elif fault == "minimum":
                r["wdMin"] = .005
            elif fault in ("wd", "tilt"):
                r["stage"][fault] += .0001
        return r

    monkeypatch.setattr(scope.s, "readouts", faulty)
    if fault == "lost":
        monkeypatch.setattr(cone, "tilted_test_area", lambda frame: None)
    out = {}
    with pytest.raises((cc.Stop, UnsafeMove)):
        cc._approach(scope, out, .007)
    assert len(scope.moves) == (1 if fault == "lost" else 2)
    if fault != "lost":
        with pytest.raises(UnsafeMove):
            scope.set(mag=300)
        assert scope.writes == 3


def test_wd_large_shift_falls_back(monkeypatch):
    scope = approach_scope(monkeypatch)
    # Alternating large shifts avoid running out of XY travel.
    monkeypatch.setattr(cone, "tilted_test_area", lambda f: dict(
        x=f.ro["stage"]["x"]+260e-6*(-1)**len(scope.moves), y=0., side_m=60e-6))
    cc._approach(scope, {}, .007)
    assert len(scope.moves) == 8
    assert scope.moves[-1] == .007
    assert max(-np.diff(scope.moves)) <= .0005+1e-12
    assert scope.writes == 24


def test_wd_small_shift_cost(monkeypatch):
    scope = approach_scope(monkeypatch)
    cc._approach(scope, {}, .007)
    assert len(scope.moves) == 4 and scope.writes == 9


def test_charged_trial_restores_discharges_and_goes_on(monkeypatch):
    scope = opening_scope(monkeypatch)
    scope.fixed_tilt = scope.c["tilt"]
    start, calls, done = {k: scope.c[k] for k in ("focus", "stigX", "stigY")}, [], []

    def capture(mag, **kw):
        calls.append((mag, kw))
        scope.set(**kw)
        if kw:
            raise cc.ChargedTrial("charged")
        return dict(peaks=[5., 5.], band=[5., 5.])

    row = capture(1000)
    assert cc._optics(scope, capture, 1000, row, False, lambda: done.append(1)) is row and len(calls) == 1   # no trials
    cc._optics(scope, capture, 2200, row, True, lambda: done.append(1))
    assert done == [1] and calls[-1] == (2200, {}) and len(calls) == 3
    assert {k: scope.c[k] for k in start} == start
