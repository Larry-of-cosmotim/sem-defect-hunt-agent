"""scripts/collect_gaps.py on the fake microscope with two comb areas and a 0.8 um particle in one gap."""
import importlib.util
import json
import pathlib

import numpy as np
import pytest

from semhunt.agent.fake_task import fake_brief, make_fake
from semhunt.runlog import RunLog
from semhunt.scope import UnsafeMove

ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("collect_gaps", ROOT / "scripts" / "collect_gaps.py")
cg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cg)


def _session(**kw):
    s, _ = make_fake(0, "locate")
    s.add_combs()
    sent = []
    plain = s.set

    def record(**values):
        sent.append(values)
        return plain(**values)

    s.set, s.sent = record, sent
    return s


@pytest.mark.slow
def test_full_run_covers_the_gaps_and_keeps_the_rules(tmp_path):
    s = _session()
    log = RunLog("gaps-fake", tmp_path)
    out = cg.collect_gaps(cg.GuardedScope(s, log))
    assert out["stopped"] is None and not out["touchAlarm"]
    assert out["writes"] <= cg.MAX_WRITES and out["writes"] == len(s.sent)
    assert not any("wd" in w or w.get("tilt", 0.0) != 0.0 for w in s.sent)

    assert len(out["areas"]) == 2 and {a["finger_axis"] for a in out["areas"]} == {"X"}
    for a, (cx, cy, hw, hh) in zip(sorted(out["areas"], key=lambda a: a["x"][0]), s.combs):
        assert abs(sum(a["x"]) / 2 - cx) < 3e-6 and abs(sum(a["y"]) / 2 - cy) < 5e-6
        assert abs(a["pitch_um"] - 7.0) < 0.3 and abs(a["gap_um"] - 2.5) < 1.0

    assert len(out["tiles_taken"]) == len(out["tiles_planned"]) > 0
    width = 0.127 / out["search"]["mag"]
    x, y = s.truth["particle"]
    seen = [t for t in out["tiles_taken"] if abs(t["x"] - x) < width / 2 and abs(t["y"] - y) < 0.375 * width]
    assert seen and (log.dir / f"{seen[0]['frame']:04d}.png").exists()
    assert json.loads((log.dir / "gaps.json").read_text())["writes"] == out["writes"]


def test_write_limit_stops_cleanly_and_still_writes_the_summary(tmp_path):
    s = _session()
    log = RunLog("gaps-fake", tmp_path, save_frames=False)
    out = cg.collect_gaps(cg.GuardedScope(s, log, max_writes=6))
    assert out["stopped"] == "write limit of 6" and len(s.sent) <= 6
    assert json.loads((log.dir / "gaps.json").read_text())["stopped"] == out["stopped"]


def test_time_limit_stops_cleanly():
    t = iter(range(0, 100000, 20))
    s = _session()
    out = cg.collect_gaps(cg.GuardedScope(s, max_seconds=100, clock=lambda: next(t)))
    assert out["stopped"] == "time limit of 100 s" and len(s.sent) <= 6


def test_touch_alarm_stops_at_once():
    s = _session()
    plain = s.readouts
    s.readouts = lambda: plain() | {"touchAlarm": len(s.sent) >= 3}
    scope = cg.GuardedScope(s)
    out = cg.collect_gaps(scope)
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


def test_tiles_cover_every_area_with_margin():
    areas = [{"x": [40e-6, 145e-6], "y": [-82e-6, 34e-6]}, {"x": [-247e-6, -140e-6], "y": [-75e-6, 40e-6]}]
    tiles = cg.plan_tiles(areas, 1400, 0.127, (0.0, 0.0))
    w, h = 0.127 / 1400, 0.75 * 0.127 / 1400
    assert len(tiles) == 8                                   # 2 x 2 per comb at mag 1400
    for i, a in enumerate(areas):
        for x in np.linspace(*a["x"], 25):
            for y in np.linspace(*a["y"], 25):
                assert any(t["area"] == i and abs(t["x"] - x) <= w / 2 and abs(t["y"] - y) <= h / 2 for t in tiles)


def test_refuses_anything_but_practice(monkeypatch):
    def no_server():
        raise AssertionError("the server must not be contacted")

    monkeypatch.setattr(cg, "from_env", no_server)
    with pytest.raises(SystemExit):
        cg.main(["hunt-gap-particle"])

    class Client:
        def challenge(self, _):
            return fake_brief("locate", scored=True) | {"id": "try-hunt-looks-like-practice", "scored": True}

        def start(self, _):
            raise AssertionError("a scored run must not be started")

    monkeypatch.setattr(cg, "from_env", Client)
    with pytest.raises(SystemExit):
        cg.main(["try-hunt-looks-like-practice"])


@pytest.mark.parametrize("alarm, released", [(False, 1), (True, 0)])
def test_main_frees_the_slot_except_after_a_touch_alarm(monkeypatch, tmp_path, alarm, released):
    s = _session()
    if alarm:
        plain = s.readouts
        s.readouts = lambda: plain() | {"touchAlarm": True}

    class Client:
        def challenge(self, _):
            return fake_brief("locate")

        def start(self, _):
            return s

    def run(scope):
        return {"areas": [], "tiles_planned": [], "tiles_taken": [], "writes": 0, "seconds": 0, "stopped": None}

    freed = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cg, "from_env", Client)
    monkeypatch.setattr(cg, "collect_gaps", run)
    monkeypatch.setattr(cg, "_release", lambda *a: freed.append(a) or "released")
    if alarm:
        with pytest.raises(UnsafeMove):
            cg.main(["try-hunt-fake-locate"])
    else:
        cg.main(["try-hunt-fake-locate"])
    assert len(freed) == released and s.sent == []


def test_agent_gap_search():
    from semhunt.agent import Toolbox
    from semhunt.scope import Scope

    session = _session()
    session.enable_dose_charging()
    brief = fake_brief()
    brief["brief"] = "Find the centre of a particle smaller than 1 µm in a gap between the fingers of the MEMS sensor."
    brief["answer_format"]["tolerance"] = .45e-6
    brief["budget"].update(time=600, actions=150, attempts=1)
    tb = Toolbox(Scope(session), brief)
    tb.call("read_task")
    assert tb.call("prepare")["ok"]
    result = tb.call("survey")
    assert result["ok"], result
    cid = result["suggested"]
    assert tb.cands[cid]["cand"].sources == ("regions:gap",)
    inspect = tb.call("inspect", {"candidate_id": cid})
    assert inspect["ok"], inspect
    assert np.linalg.norm(np.array([session.c["stageX"], session.c["stageY"]]) - session.truth["particle"]) < .45e-6
    assert tb.call("submit", {"candidate_id": cid})["ok"]
    assert session.c["spot"] < 8 and session.c["dwell"] > 1e-6
    assert not any({"stageZ", "tilt", "wd"} & w.keys() for w in session.sent)
    assert len(session.sent) < 150 and tb.scope.ro["t"] < 600


@pytest.mark.parametrize("left", [(301, 65), (350, 45)])
def test_gap_reserve(monkeypatch, left):
    from semhunt import gaps
    from semhunt.agent import Toolbox
    from semhunt.scope import Scope

    tb = Toolbox(Scope(_session()), fake_brief())
    budget = iter([(400, 75), left])
    monkeypatch.setattr(tb, "_left", lambda: next(budget))
    monkeypatch.setattr(gaps, "plan", lambda *a, **kw: (1400, [dict(x=0, y=0)]))
    monkeypatch.setattr(gaps, "refocus", lambda *a: None)
    assert tb._gap_search([], []) == (0, True)


@pytest.mark.parametrize("stamp", ["110010", "114535"])
def test_gap_faint_zoom(stamp):
    from PIL import Image
    from scipy import ndimage as ndi
    from semhunt import regions
    from semhunt.agent import Toolbox
    from semhunt.scope import Frame, Scope

    run = ROOT / f"runs/20261216-{stamp}-agent-try-hunt-gap-particle"
    if not run.exists():
        pytest.skip("saved gap tiles absent")
    ro = next(r["readouts"] for r in map(json.loads, (run/"events.jsonl").read_text().splitlines())
              if r.get("file") == "0050.png")
    img = np.asarray(Image.open(run/"0050.png"))
    b, = regions.find_gap_particles(img, ro["pixel"])
    assert 6 <= b.z < 9
    brief = fake_brief()
    brief["brief"] = "Find a particle in a gap between fingers."
    tb = Toolbox(Scope(_session()), brief)
    tb._region_pick = tb._region_bright = True
    for factor in (2, 3):
        zoom = ndi.affine_transform(img.astype(float), np.eye(2)/factor,
                                    offset=[b.v-384/factor, b.u-512/factor], mode="reflect", order=1)
        f = Frame(zoom, dict(ro, pixel=ro["pixel"]/factor))
        picked = tb._pick(f, b.size_px*ro["pixel"])
        assert picked and np.linalg.norm(np.array(picked[1]) - [512, 384])*f.pixel < .45e-6


@pytest.mark.parametrize("confirm", [False, True])
def test_gap_weak_confirmation(monkeypatch, confirm):
    from semhunt import gaps, regions, signal
    from semhunt.agent import Toolbox
    from semhunt.scope import Frame, Scope

    sc = Scope(_session())
    brief = fake_brief()
    brief["brief"] = "Find a particle in a gap between fingers."
    tb = Toolbox(sc, brief)
    sc.ro.update(frameTime=1, mag=1400, charging=False)
    sc.c.update(spot=8, dwell=1e-6)
    sc.limits["spot"] = {"key": "spot", "kind": "number", "min": 1, "max": 10}
    monkeypatch.setattr(tb, "_left", lambda: (400, 75))
    monkeypatch.setattr(gaps, "plan", lambda *a, **kw: (1400, [dict(x=0, y=0)]))
    monkeypatch.setattr(gaps, "refocus", lambda *a: None)
    monkeypatch.setattr(signal, "dose_rate", lambda scope: gaps.SAFE_DOSE_RATE)
    scans = []

    def grab(**controls):
        scans.append(controls)
        return Frame(np.zeros((32, 32)), dict(pixel=.1e-6, stage=dict(x=0, y=0)))

    hit = regions.GapParticle(16, 16, 7, 1, 7, .4, 7)
    monkeypatch.setattr(sc, "grab", grab)
    monkeypatch.setattr(regions, "find_gap_particles", lambda *a, **kw: [hit] if len(scans) == 1 or confirm else [])
    keep = []
    assert tb._gap_search([], keep) == (2, False)
    assert bool(keep) == confirm
    assert scans[1]["mag"] == 2600 and scans[1]["spot"] <= 5


def _astigmatic(focus, true=.01088, pixel=27e-9, seed=0):
    """A round 0.4 um particle in a 1.6 um gap; the two line foci are 60 um apart and the image shifts 9 nm/um."""
    from scipy import ndimage as ndi

    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:768, :1024]
    u, v = 512 - (focus-true)*.009/pixel, 384.
    a = np.where(abs(y-384)*pixel < .8e-6, 40., 160.) + 70.*(np.hypot(x-u, y-v)*pixel < .2e-6)
    sx, sy = (abs(focus-true+s*30e-6)*.004/pixel + 2 for s in (1, -1))
    return (ndi.gaussian_filter(a, (sy, sx)) + rng.normal(0, 14, a.shape)) * 200, u


@pytest.mark.parametrize("start", [0, -40e-6, 70e-6])
def test_particle_shape_gives_true_focus_despite_astigmatism(start):
    from types import SimpleNamespace

    from semhunt import gaps

    true, n = .01088, []

    def look(f):
        n.append(f)
        return SimpleNamespace(img=_astigmatic(f, seed=len(n))[0], pixel=27e-9)

    best, _ = gaps.true_focus(look, true+start, .005, .02)
    assert len(n) <= 10
    assert best and abs(best[0]-true) < 20e-6                 # 20 um of focus = 0.18 um of image shift


def test_empty_gap_has_no_true_focus():
    from semhunt import gaps

    rng, y = np.random.default_rng(1), np.mgrid[:768, :1024][0]
    a = np.where(abs(y-384)*27e-9 < .8e-6, 40., 160.)
    rows = []
    for i in range(7):
        s = gaps.blob_shape((a+rng.normal(0, 14, a.shape))*200, 27e-9)
        if s:
            rows.append((i*30e-6, *s))
    assert gaps.least_confusion(rows) is None


@pytest.mark.parametrize("strength,error", [
    (g, e) for g in (300e-6, 4e-3) for e in ((60e-6, -120e-6), (-70e-6, 20e-6))
] + [(180e-6, (76e-6, 0)), (180e-6, (0, -76e-6))])
def test_stigmator_is_corrected_on_the_particle(strength, error):
    """Unknown strength (a factor 13 apart) and axes turned by the scan rotation; noise as in the live frames."""
    from types import SimpleNamespace

    from scipy import ndimage as ndi

    from semhunt import gaps

    pixel, true, n = 27e-9, .01088, [0]
    turn = np.array([[.6, .8], [-.8, .6]]) * strength
    goal = np.array([.01, -.02]) - np.linalg.solve(turn, error)
    c = {"stigX": .01, "stigY": -.02, "focus": true}
    lim = {"min": -1, "max": 1}
    sc = SimpleNamespace(c=c, limits={"stigX": lim, "stigY": lim}, set=lambda **kw: c.update(kw))
    y, x = np.mgrid[:768, :1024]
    ky, kx = np.fft.fftfreq(768)[:, None], np.fft.rfftfreq(1024)[None]

    def astig():
        return turn @ (np.array([c["stigX"], c["stigY"]]) - goal)

    def look(f):
        c["focus"] = f
        n[0] += 1
        p, q = astig()
        d = f - true
        m = 1.8e-3 * np.array([[d+p, q], [q, d-p]]) / pixel
        s = m @ m.T + np.eye(2) * 2.5
        a = np.where(abs(y-384)*pixel < .9e-6, 40., 160.) + 110.*(np.hypot(x-512, y-384)*pixel < .2e-6)
        otf = np.exp(-2*np.pi**2*(s[0, 0]*kx**2 + 2*s[0, 1]*kx*ky + s[1, 1]*ky**2))
        a = np.fft.irfft2(np.fft.rfft2(a)*otf, s=a.shape) + np.random.default_rng(n[0]).normal(0, 12, a.shape)
        return SimpleNamespace(img=ndi.gaussian_filter(a, .4)*200, pixel=pixel)

    before = np.hypot(*astig())
    if strength == 180e-6:
        out = gaps.correct_stigmator(sc, look, true, trial=.12, average=True)
        assert out["ok"] and np.linalg.norm(astig()) < 8e-6
        check = gaps.joint_focus(look, true + 7e-6)
        assert check["ok"] and abs(check["focus"] - true) < 6e-6
        return
    out = gaps.correct_stigmator(sc, look, true)
    assert out["ok"], out
    assert np.hypot(*astig()) < .3 * before and n[0] <= 22
    assert c["focus"] == true


def test_gap_handoff_before_next_move(monkeypatch):
    """131916: a slow move after an accepted hit lost the entire survey."""
    from PIL import Image
    from semhunt import gaps
    from semhunt.agent import Toolbox
    from semhunt.scope import Frame, Scope

    run = ROOT / "runs/20261216-131916-agent-try-hunt-gap-particle"
    if not run.exists():
        pytest.skip("saved gap tiles absent")
    rows = [e for e in map(json.loads, (run/"events.jsonl").read_text().splitlines())
            if e.get("file") in ("0056.png", "0057.png", "0058.png")]
    tiles = [dict(x=r["readouts"]["stage"]["x"], y=r["readouts"]["stage"]["y"]) for r in rows]
    sc = Scope(_session())
    brief = fake_brief()
    brief["brief"] = "Find a particle in a gap between fingers."
    tb = Toolbox(sc, brief)
    monkeypatch.setattr(tb, "_left", lambda: (400, 79))
    monkeypatch.setattr(gaps, "plan", lambda *a, **kw: (1400, tiles))
    monkeypatch.setattr(gaps, "refocus", lambda *a: None)
    monkeypatch.setattr(sc, "set", lambda **kw: None)

    def grab(**controls):
        row = rows.pop(0)
        ro = row["readouts"]
        return Frame(np.asarray(Image.open(run/row["file"])), ro, -ro["stage"]["rot"])

    monkeypatch.setattr(sc, "grab", grab)
    keep = []
    assert tb._gap_search([], keep) == (2, True)
    assert len(keep) == 1 and keep[0]["gap_z"] > 10
    tb._make_candidates(keep)
    assert tb.cands and rows[0]["file"] == "0058.png"


@pytest.mark.parametrize("stamp,start,n,expected", [
    ("123957", 50, 8, (120., -24.73)),
    ("125549", 49, 10, None),
])
def test_gap_faint_repeat_replay(monkeypatch, stamp, start, n, expected):
    """Saved misses: repeatable bright peak vs isolated peaks, not confirmed truth."""
    from PIL import Image
    from semhunt import gaps
    from semhunt.agent import Toolbox
    from semhunt.scope import Frame, Scope

    run = ROOT / f"runs/20261216-{stamp}-agent-try-hunt-gap-particle"
    if not run.exists():
        pytest.skip("saved gap tiles absent")
    rows = {e["file"]: e["readouts"] for e in map(json.loads, (run/"events.jsonl").read_text().splitlines())
            if e["kind"] == "frame"}
    files = [f"{i:04}.png" for i in range(start, start + 3*n)]
    tiles = [dict(x=rows[k]["stage"]["x"], y=rows[k]["stage"]["y"]) for k in files[:n]]
    sc = Scope(_session())
    brief = fake_brief()
    brief["brief"] = "Find a particle in a gap between fingers."
    tb = Toolbox(sc, brief)
    monkeypatch.setattr(tb, "_left", lambda: (400, 79))
    monkeypatch.setattr(gaps, "plan", lambda *a, **kw: (1400, tiles))
    monkeypatch.setattr(gaps, "refocus", lambda *a: None)
    monkeypatch.setattr(sc, "set", lambda **kw: None)

    def grab(**controls):
        key = files.pop(0)
        ro = rows[key]
        return Frame(np.asarray(Image.open(run/key)), ro, -ro["stage"]["rot"])

    monkeypatch.setattr(sc, "grab", grab)
    keep = []
    count, _ = tb._gap_search([], keep)
    if expected is None:
        assert not keep and count == 3*n
    else:
        hit, = keep
        assert count == n+2 and 4.5 <= hit["gap_z"] < 6
        assert np.allclose(np.array([hit["x"], hit["y"]])*1e6, expected, atol=.2)
        tb._make_candidates(keep)
        assert tb.cands


@pytest.mark.parametrize("repeat,dx,accepted", [(7, 0, True), (5, 3, False), (-5, 0, False), (0, 0, False)])
def test_gap_faint_requires_independent_bright_repeat(monkeypatch, repeat, dx, accepted):
    from semhunt import gaps, regions
    from semhunt.agent import Toolbox
    from semhunt.scope import Frame, Scope

    sc = Scope(_session())
    brief = fake_brief()
    brief["brief"] = "Find a particle in a gap between fingers."
    tb = Toolbox(sc, brief)
    monkeypatch.setattr(tb, "_left", lambda: (400, 75))
    monkeypatch.setattr(gaps, "plan", lambda *a, **kw: (1400, [dict(x=0, y=0)] * 2))
    monkeypatch.setattr(gaps, "refocus", lambda *a: None)
    monkeypatch.setattr(sc, "set", lambda **kw: None)
    scans = []

    def grab(**controls):
        scans.append(controls)
        return Frame(np.zeros((32, 32)), dict(pixel=.1e-6, stage=dict(x=0, y=0)))

    def detect(*args, **kw):
        first = len(scans) <= 2
        z = 5 if first else repeat
        x = 16 if first else 16+dx
        return [regions.GapParticle(x, 16, 7, z, abs(z), .4, abs(z))] if z else []

    monkeypatch.setattr(sc, "grab", grab)
    monkeypatch.setattr(regions, "find_gap_particles", detect)
    keep = []
    count, _ = tb._gap_search([], keep)
    assert bool(keep) == accepted
    assert count == (4 if accepted else 6)


@pytest.mark.parametrize("seconds,actions,cost,frames,reason", [
    (125, 100, 4, 0, "budget"),       # 45 + (16 + 4) * (2.5 + 1.5)
    (200, 28, 4, 0, "budget"),        # 16 + 12 actions reserved
    (126, 29, 17, 2, "budget"),       # slow pair: no trial
    (126, 29, 10, 4, "budget"),       # stop between calibration axes
    (126, 29, 8.2, 6, "budget"),        # no time to verify a jump
    (126, 30, 5, 8, None),            # verified jump, skip finer focus
    (126, 30, 4, 8, None),            # enough for finer focus too
])
def test_gap_stigmator_budget(monkeypatch, seconds, actions, cost, frames, reason):
    """Run the actual agent reserve checks with a linear particle response and a simulated clock."""
    from types import SimpleNamespace

    from semhunt import gaps
    from semhunt.agent.tools import Toolbox

    focus = .01088
    start = dict(focus=focus, stigX=.01, stigY=-.02)
    c = start.copy()
    writes, grabs, sweeps, events = [], [], [], []

    def set_controls(**kw):
        if any(c[k] != v for k, v in kw.items()):
            writes.append(kw)
            c.update(kw)

    def grab():
        grabs.append(c.copy())
        sign = np.sign(c["focus"] - focus)
        return SimpleNamespace(img=sign * np.array([c["stigX"], c["stigY"]]), pixel=27e-9)

    def sweep(look, start, lo, hi, **kw):
        sweeps.append(start)
        return (focus, (0, 0)), []

    blind = gaps.correct_stigmator                     # the fallback with trial steps, without the known response
    monkeypatch.setattr(gaps, "correct_stigmator", lambda *a, prior=None, **kw: blind(*a, **kw))
    monkeypatch.setattr(gaps, "true_focus", sweep)
    monkeypatch.setattr(gaps, "blob_shape", lambda img, pixel: (1, 1, 0, 0, 10))
    monkeypatch.setattr(gaps, "blob_axes", lambda img, pixel, centre: img)
    fine = []
    monkeypatch.setattr("semhunt.tune.focus_report", lambda sc, **kw: fine.append(kw) or dict(ok=True, focus=focus))
    scope = SimpleNamespace(c=c, set=set_controls, ro={"frameTime": 2.5, "stage": {"wd": focus - gaps.SURFACE_OFFSET}},
                            limits={k: {"min": -1, "max": 1} for k in c})
    agent = SimpleNamespace(scope=scope, _grab=grab, spec=SimpleNamespace(scored=False),
                            _left=lambda: (seconds - cost * len(grabs), actions - len(writes)),
                            log=SimpleNamespace(event=lambda name, **kw: events.append(kw)))
    assert Toolbox._gap_focus(agent)
    assert len(grabs) == frames
    assert len(writes) == frames + int(frames > 0)
    assert len(sweeps) == 1 and len(fine) == int(frames == 8 and cost == 4)      # finer focus only with time left
    result = events[-1]
    assert result.get("reason") == reason
    if reason:
        assert not result["ok"] and c == start
    else:
        assert result["ok"] and result["residual"] < 1e-10
        assert c == pytest.approx(dict(focus=focus, stigX=0., stigY=0.))


@pytest.mark.parametrize("found, used", [(-8e-6, -84e-6), (-160e-6, -84e-6), (-95e-6, -95e-6)])
def test_search_focus_is_not_left_on_a_line_focus(monkeypatch, found, used):
    from types import SimpleNamespace

    from semhunt import gaps

    c = {"focus": .0109}
    sc = SimpleNamespace(c=c, ro={"stage": {"wd": .011}, "charging": False}, set=lambda **kw: c.update(kw), refresh=lambda: None)

    def report(scope, **kw):
        c["focus"] = .011 + found
        return dict(ok=True, focus=c["focus"], contrast=2., z=20., reason="")

    monkeypatch.setattr(gaps.tune, "focus_report", report)
    out = {}
    gaps.refocus(sc, out)
    assert c["focus"] == pytest.approx(.011 + used) and ("line_focus" in out["refocus"]) == (found != used)


@pytest.mark.parametrize("shape, edges, ok, want, how", [
    (-82e-6, -90e-6, True, -90e-6, "edges"), (-50e-6, -80e-6, True, -80e-6, "edges"),
    (-50e-6, -20e-6, True, -84e-6, "surface"), (-82e-6, -90e-6, False, -82e-6, "shape")])
def test_last_gap_focus_prefers_edges_once_the_stigmator_is_right(monkeypatch, shape, edges, ok, want, how):
    from semhunt import gaps, tune
    from semhunt.agent import Toolbox
    from semhunt.scope import Scope

    sc = Scope(_session())
    wd = sc.ro["stage"]["wd"]
    events = []
    tb = Toolbox(sc, fake_brief())
    tb.log = type("L", (), {"event": lambda self, k, **d: events.append((k, d))})()
    monkeypatch.setattr(tb, "_left", lambda: (400, 90))
    monkeypatch.setattr(tune, "align_fast", lambda s: {"ok": True})
    monkeypatch.setattr(gaps, "true_focus", lambda *a, **k: ((wd + shape, (0, 0)), []))
    monkeypatch.setattr(gaps, "correct_stigmator", lambda *a, **k: {"ok": True})

    def report(scope, **kw):
        scope.set(focus=wd + edges)
        return dict(ok=ok, focus=wd + edges)

    monkeypatch.setattr(tune, "focus_report", report)
    assert tb._gap_focus()
    assert sc.c["focus"] - wd == pytest.approx(want, abs=1e-9) and events[-1][1]["focus_from"] == how


@pytest.mark.parametrize("scored", [False, True])
def test_gap_shape_fallback_is_practice_only_when_stigmator_fails(monkeypatch, scored):
    from dataclasses import replace

    from semhunt import gaps, tune
    from semhunt.agent import Toolbox
    from semhunt.scope import Scope

    sc = Scope(_session())
    tb = Toolbox(sc, fake_brief())
    tb.spec = replace(tb.spec, scored=scored)
    monkeypatch.setattr(tb, "_left", lambda: (400, 90))
    monkeypatch.setattr(tune, "align_fast", lambda s: {"ok": True})
    focus = sc.ro["stage"]["wd"] + gaps.SURFACE_OFFSET
    monkeypatch.setattr(gaps, "true_focus", lambda *a, **k: ((focus, (0, 0)), []))
    monkeypatch.setattr(gaps, "correct_stigmator",
                        lambda *a, **k: {"ok": False, "reason": "no usable trial step"})

    assert tb._gap_focus() is (not scored)


def test_wide_pitch_comb_is_found_on_the_second_look():
    from semhunt import gaps, regions

    rng, px = np.random.default_rng(5), .413e-6
    a = rng.normal(40, 12, (900, 1100))
    for k in range(9):                                 # finger pairs every 20.6 um, narrow gap 2 um
        for dy in (0, 12):
            y = 200 + round(k * 20.6e-6 / px) + dy
            a[y:y+7, 300:470] += 90
    assert not regions.find_finger_gaps(a, px)
    area, = gaps.finger_areas(a, px)
    assert area.axis == "u" and area.bbox[0] < 320 and area.bbox[2] > 450


def test_search_goes_on_once_after_a_rejected_candidate(monkeypatch):
    from semhunt.agent import Toolbox
    from semhunt.scope import Scope

    brief = fake_brief()
    brief["brief"] = "Find a particle in a gap between fingers."
    tb = Toolbox(Scope(_session()), brief)
    tb._gap_frames, calls = [object()], []
    monkeypatch.setattr(tb, "_left", lambda: (500, 90))
    monkeypatch.setattr(tb, "_gap_search", lambda frames, keep: calls.append(list(tb._gap_rejected)) or keep.append(1) or (1, False))
    monkeypatch.setattr(tb, "_make_candidates", lambda keep: tb.cands.update({1: {}}))
    tb.tried.add(1)
    assert tb._search_gaps_again({"x": 1., "y": 2.}) and calls == [[(1., 2.)]] and not tb.tried
    assert not tb._search_gaps_again({"x": 1., "y": 2.}) and len(calls) == 1


@pytest.mark.parametrize("error", [(.5, .05), (-.85, .6)])
def test_known_stigmator_response_needs_no_trial_steps(error):
    """Pairs saturate for strong astigmatism, as on the scored sample of 2026-12-17."""
    from types import SimpleNamespace

    from semhunt import gaps

    prior = np.array(gaps.STIG_PRIOR)
    goal, writes = np.array(error), []
    c = {"stigX": 0., "stigY": 0., "focus": .01}
    lim = {"min": -1, "max": 1}

    def put(**kw):
        writes.append(kw)
        c.update(kw)

    sc = SimpleNamespace(c=c, limits={"stigX": lim, "stigY": lim}, set=put)

    def axes(img, pixel, at):
        e = np.linalg.inv(prior) @ (goal - [c["stigX"], c["stigY"]]) / 2
        return tuple(np.sign(c["focus"] - .01) * .06 * np.tanh(np.hypot(*e) / .06) * e / max(np.hypot(*e), 1e-12))

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gaps, "blob_shape", lambda *a, **k: (1., 1., 0., 0., 20.))
        mp.setattr(gaps, "blob_axes", axes)
        look = lambda f: c.update(focus=f) or SimpleNamespace(img=np.zeros((4, 4)), pixel=1e-8)
        out = gaps.correct_stigmator(sc, look, .01, prior=prior)
    assert out["ok"] and out["residual"] < .05 and len(writes) <= 5, out
    assert np.hypot(c["stigX"] - goal[0], c["stigY"] - goal[1]) < .05
