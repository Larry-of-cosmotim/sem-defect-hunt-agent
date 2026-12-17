import importlib.util
import json
import pathlib

import numpy as np
import pytest

from semhunt.agent.fake_task import fake_brief, make_fake
from semhunt.runlog import RunLog
from semhunt.scope import UnsafeMove

from semhunt import tracks, survey
from semhunt.scope import Frame
from PIL import Image

SHORT = "try-hunt-track-short"
ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("collect_tracks", ROOT / "scripts" / "collect_tracks.py")
cg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cg)


def _session(**kw):
    s, _ = make_fake(0, "locate")
    sent = []
    plain = s.set

    def record(**values):
        sent.append(values)
        return plain(**values)

    s.set, s.sent = record, sent
    return s


def test_write_limit_stops_cleanly_and_still_writes_the_summary(tmp_path):
    s = _session()
    log = RunLog("gaps-fake", tmp_path, save_frames=False)
    out = cg.collect_tracks(cg.GuardedScope(s, log, max_writes=6), SHORT)
    assert out["stopped"] == "write limit of 6" and len(s.sent) <= 6
    assert json.loads((log.dir / "tracks.json").read_text())["stopped"] == out["stopped"]


def test_time_limit_stops_cleanly():
    t = iter(range(0, 100000, 20))
    s = _session()
    out = cg.collect_tracks(cg.GuardedScope(s, max_seconds=100, clock=lambda: next(t)), SHORT)
    assert out["stopped"] == "time limit of 100 s" and len(s.sent) <= 6


def test_touch_alarm_stops_at_once():
    s = _session()
    plain = s.readouts
    s.readouts = lambda: plain() | {"touchAlarm": len(s.sent) >= 3}
    scope = cg.GuardedScope(s)
    out = cg.collect_tracks(scope, SHORT)
    assert out["touchAlarm"] and out["stopped"].startswith("unsafe")
    n = len(s.sent)
    with pytest.raises(UnsafeMove):
        scope.set(stageX=0.0)
    assert len(s.sent) == n


def test_guard_refuses_z_and_tilt_and_clips_the_stage():
    s = _session()
    scope = cg.GuardedScope(s)
    for bad in ({"wd": 0.009}, {"tilt": 0.1}):
        with pytest.raises(UnsafeMove):
            scope.set(**bad)
    assert s.sent == []
    scope.set(stageX=1.0, stageY=-1.0)
    assert s.sent[-1] == {"stageX": 6e-4, "stageY": -6e-4}


@pytest.mark.parametrize("flag", [True, False])
def test_refuse(monkeypatch, flag):
    def no_server():
        raise AssertionError("the server must not be contacted")

    monkeypatch.setattr(cg, "from_env", no_server)
    with pytest.raises(SystemExit):
        cg.main(["hunt-track-short"])

    class Client:
        def challenge(self, _):
            return fake_brief("locate", scored=True) | {"id": "try-hunt-track-short", "scored": flag}

        def start(self, _):
            raise AssertionError("a scored run must not be started")

    monkeypatch.setattr(cg, "from_env", Client)
    with pytest.raises(SystemExit):
        cg.main(["try-hunt-track-short"])


@pytest.mark.parametrize("alarm, released", [(False, 1), (True, 0), (None, 1)])
def test_main_frees_the_slot_except_after_a_touch_alarm(monkeypatch, tmp_path, alarm, released):
    s = _session()
    if alarm:
        plain = s.readouts
        s.readouts = lambda: plain() | {"touchAlarm": True}

    class Client:
        def challenge(self, _):
            return fake_brief("locate") | {"id": SHORT}

        def start(self, _):
            return s

    def run(scope, challenge):
        if alarm is None:
            cg.os_signal.raise_signal(cg.os_signal.SIGTERM)
        return {"areas": [], "tiles_planned": [], "tiles_taken": [], "writes": 0, "seconds": 0, "stopped": None}

    freed = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cg, "from_env", Client)
    monkeypatch.setattr(cg, "collect_tracks", run)
    monkeypatch.setattr(cg, "_release", lambda *a: freed.append(a) or "released")
    if alarm is None:
        with pytest.raises(SystemExit):
            cg.main([SHORT])
    elif alarm:
        with pytest.raises(UnsafeMove):
            cg.main(["try-hunt-track-short"])
    else:
        cg.main(["try-hunt-track-short"])
    assert len(freed) == released and s.sent == []


def field():
    a = np.random.default_rng(22).normal(80, 15, (1000, 800))
    for i, pitch in enumerate((12, 10, 8, 6)):
        b = a[100:900, 200+i*100:300+i*100]
        b += 80 * (np.indices(b.shape)[i % 2] % pitch < pitch//2)
    return a


def test_synthetic():
    a = field()
    assert tracks.find_stepped_window(a, 5e-7) == pytest.approx((200, 100, 600, 900), abs=8)
    layers = tracks.find_wire_layers(a, 5e-7)
    assert [l.pitch_px for l in layers] == pytest.approx([12, 10, 8, 6], abs=.3)
    assert [l.width_px for l in layers] == pytest.approx([6, 5, 4, 3], abs=.4)
    assert not tracks.find_wire_layers(np.ones_like(a), 5e-7)


@pytest.mark.parametrize("name", ["track-crack", "track-short", "pad-crack", "gap-particle", "patch-etched", "particle-find"])
def test_saved(name):
    run = next((ROOT/"runs").glob("*-collect-try-hunt-"+name+"/collect.json"), None)
    if not run:
        pytest.skip("saved survey not installed")
    info = json.loads(run.read_text())["survey"]
    first = info["first_frame"]
    frames = []
    for line in (run.parent/"events.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("kind") == "frame" and first <= int(r["file"][:4]) < first+info["tiles"]:
            ro = r["readouts"]
            frames.append(Frame(np.asarray(Image.open(run.parent/r["file"])), ro, -ro["stage"]["rot"]))
    pixel = frames[0].pixel
    img, stage = survey.mosaic(frames, pixel)
    areas = [cg.describe(l, stage, pixel) for l in tracks.find_wire_layers(img, pixel)]
    if not name.startswith("track"):
        assert not areas
        return
    assert [a["axis"] for a in areas] == list("XYXY")
    assert areas[0]["pitch_um"] == pytest.approx(5.2, abs=.3)
    assert areas[0]["x"][1] == pytest.approx(-301e-6, abs=5e-6)
    assert areas[-1]["x"][0] == pytest.approx(-488e-6, abs=5e-6)
    assert areas[0]["y"] == pytest.approx([-148e-6, 249e-6], abs=5e-6)
    assert len(cg.plan_tiles(areas, cg.SEARCH_MAG, .127, (0, 0), 1)) == 8


def test_collect(monkeypatch, tmp_path):
    scope = cg.GuardedScope(_session(), RunLog("tracks", tmp_path, save_frames=False))
    monkeypatch.setattr(cg.hunt, "prepare", lambda s: {})
    monkeypatch.setattr(cg.survey, "scan", lambda s, mag, **kw: [Frame(field(), {"hfw": .0004, "pixel": 5e-7}, 0)])
    monkeypatch.setattr(cg.survey, "mosaic", lambda fs, p: (field(), lambda x, y: (-201e-6-x*p, y*p)))
    monkeypatch.setattr(scope, "grab", scope.set)
    out = cg.collect_tracks(scope, SHORT)
    assert out["tiles_planned"] and len(out["tiles_taken"]) == len(out["tiles_planned"])
    assert out["stopped"] is None


@pytest.mark.parametrize("transpose", [True, False])
@pytest.mark.parametrize("bridge", [True, False])
def test_wire(transpose, bridge):
    a = np.random.default_rng(7).normal(50, 10, (320, 320))
    a[np.arange(320)%20 < 10] += 80
    a[141:146, 70:80] -= 80  # edge remains
    a[160:170, 100:112] -= 32  # shallow scratch
    find = tracks.find_wire_bridges if bridge else tracks.find_wire_breaks
    assert not find(a, 7.75e-8)
    y = 190 if bridge else 180
    a[y:y+10, 205:213] += 80 if bridge else -80
    hit, = find(a.T if transpose else a, 7.75e-8)
    xy = (208.5, y+4.5)
    assert (hit.u, hit.v) == pytest.approx(xy[::-1] if transpose else xy, abs=1)
    assert hit.snr >= 9 and hit.confidence > .5


@pytest.mark.parametrize("stamp,short,count", [("104407", True, 7), ("105113", False, 10)])
def test_closeups(stamp, short, count):
    run = next((ROOT/"runs").glob(f"20261216-{stamp}-tracks-*/events.jsonl"), None)
    if not run:
        pytest.skip("saved tiles not installed")
    frames = []
    for line in run.read_text().splitlines():
        r = json.loads(line)
        if r["kind"] == "frame":
            ro = r["readouts"]
            frames.append(Frame(np.asarray(Image.open(run.parent/r["file"])), ro, -ro["stage"]["rot"]))
    subset = [f for f in frames[24:44] if abs(f.ro["stage"]["x"]+388e-6)<2e-6
              and abs(f.ro["stage"]["y"]) < .0003]
    p = subset[0].pixel
    mosaic, stage = survey.mosaic(subset, p)
    layers = [tracks.describe(l, stage, p) for l in tracks.find_wire_layers(mosaic, p)]
    assert len(layers) == 4
    assert len(tracks.plan_tiles(layers, 1600, .127, (0, 0), int(short))) == 8
    for order in (subset, subset[::-1]):
        planned = tracks.plan_tiles(tracks.window_areas(order), 1600, .127, (0, 0), int(short))
        assert len(planned) == 8
        assert planned[0]["x"]*1e6 == pytest.approx(-370.75 if short else -324.25)
    assert len(frames[49:]) == count
    for f in frames[49:]:
        x = f.ro["stage"]["x"] - (np.arange(1024)-512)*f.pixel
        left, right = (-394, -348) if short else (-348, -301)
        crop = f.img[:, (x >= left*1e-6) & (x <= right*1e-6)]
        if crop.size:
            find = tracks.find_wire_bridges if short else tracks.find_wire_breaks
            assert not find(crop, f.pixel)


def test_checkpoint_after_each_tile(monkeypatch, tmp_path):
    log = RunLog("tracks", tmp_path, save_frames=False)
    scope = cg.GuardedScope(_session(), log)
    monkeypatch.setattr(scope, "grab", scope.set)
    out = {"tiles_taken": []}
    for i in range(2):
        cg.take(scope, {"x": i*1e-5, "y": 0}, out)
        assert len(json.loads((log.dir/"tracks.json").read_text())["tiles_taken"]) == i+1


def test_round_bridges_on_saved_short_backgrounds():
    run = next((ROOT/"runs").glob("20261216-104407-tracks-*/events.jsonl"), None)
    if not run:
        pytest.skip("saved tiles not installed")
    events = map(json.loads, run.read_text().splitlines())
    frames = [r for r in events if r["kind"] == "frame"]
    # Nominal B troughs, separated along the routes to avoid seam vetoes.
    sites = [75, 113, 143, 181, 211, 249, 318, 387, 425, 455]
    matched = 0
    for frame in frames[50:56]:
        img = np.asarray(Image.open(run.parent/frame["file"]), float)[:, :509]
        rows, cols = np.indices(img.shape)
        centres = [(x, 70+65*i) for i, x in enumerate(sites)]
        for x, y in centres:
            img[(cols-x)**2 + (rows-y)**2 <= 7**2] += 35*256
        hits = tracks.find_wire_bridges(img, 7.7515e-8)
        found = sum(any(np.hypot(h.u-x, h.v-y)*.077515 <= .6 for h in hits)
                    for x, y in centres)
        assert len(hits) == found
        matched += found
    assert matched >= 50


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("length", [3, 12, 18, 30])
def test_full_break_requires_loss_across_every_row(transpose, length):
    a = np.random.default_rng(18).normal(50, 6, (320, 320))
    a[np.arange(320) % 30 < 15] += 80

    def cuts(start, stop, depth):
        b = a.copy()
        b[start:stop, 100:100+length] -= depth
        return tracks.find_wire_breaks(b.T if transpose else b, 7.75e-8)

    assert not cuts(150, 164, 80)
    assert not cuts(151, 165, 80)
    assert not cuts(150, 165, 65)
    hit, = cuts(150, 165, 80)
    xy = (100+(length-1)/2, 157)
    assert (hit.u, hit.v) == pytest.approx(xy[::-1] if transpose else xy, abs=1)


def test_full_breaks_on_saved_crack_backgrounds():
    run = next((ROOT/"runs").glob("20261216-105113-tracks-*/events.jsonl"), None)
    if not run:
        pytest.skip("saved tiles not installed")
    frames = [r for r in map(json.loads, run.read_text().splitlines()) if r["kind"] == "frame"]
    matched = 0
    for f in frames[50:56]:
        x_um = f["readouts"]["stage"]["x"]*1e6 - (np.arange(1024)-512)*.077515
        img = np.asarray(Image.open(run.parent/f["file"]), float)
        a = img[:, (x_um >= -348) & (x_um <= -301)] / 256
        profile = tracks.ndimage.gaussian_filter1d(a.mean(1), 1)
        peaks = tracks.find_peaks(profile, prominence=5, distance=6)[0]
        sites = [(60+52*i, y) for i, y in enumerate(peaks[2:22:2])]
        assert len(sites) == 10
        for x, y in sites:
            a[y-8:y+9, x:x+17] -= 25
        hits = tracks.find_wire_breaks(a, 7.7515e-8)
        found = sum(any(np.hypot(h.u-x-8, h.v-y)*.077515 <= .6 for h in hits)
                    for x, y in sites)
        assert len(hits) == found
        matched += found
    assert matched >= 36
