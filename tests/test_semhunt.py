import json
import math

import numpy as np
import pytest

from semhunt import Scope, hunt, pilot, survey, tune, vision
from semhunt.fake import FakeSession
from semhunt.runlog import RunLog
from semhunt.scope import UnsafeMove


@pytest.fixture
def s():
    return FakeSession(seed=3)


def in_focus(s):
    s.c["focus"] = s.c["wd"] + s.SURFACE
    s.c["stigX"], s.c["stigY"] = s.truth["stig"]


def test_survey_finds_and_centres_particle(s):
    in_focus(s)
    scope = Scope(s)
    found = None
    for f in survey.scan(scope, 300):
        hits = [b for b in vision.blobs(f.view, level=0.9) if b.fill > 0.5 and 4e-6 < b.diameter * f.pixel < 9e-6]
        if hits:
            found = f.to_stage(hits[0].u, hits[0].v)
            break
    assert found and math.dist(found, s.truth["particle"]) < 1e-6
    scope.goto(*found)
    b = min(vision.blobs(scope.grab(mag=2000).view, level=0.9), key=lambda b: math.hypot(b.u - 512, b.v - 384))
    assert math.hypot(b.u - 512, b.v - 384) < 15


@pytest.mark.parametrize("offset", [-1.5e-3, 1.2e-3])
def test_focus(s, offset):
    s.c["stigX"], s.c["stigY"] = s.truth["stig"]
    s.c["mag"] = 1000
    s.c["focus"] += offset
    scope = Scope(s)
    best, contrast = tune.focus(scope, centre=s.c["wd"] + offset)
    assert abs(best - (s.c["wd"] + s.SURFACE)) < 10e-6
    assert contrast > 1.2
    assert s.c["reduced"] is False


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_stigmate(seed):
    s = FakeSession(seed)
    s.c["mag"] = 1000
    r = tune.stigmate(Scope(s), s.c["wd"] + s.SURFACE)
    assert r["ok"]
    assert math.dist((r["stigX"], r["stigY"]), s.truth["stig"]) < 0.05
    assert s.c["srot"] == 0


def test_align_column(s):
    tune.align_column(Scope(s))
    assert math.dist((s.c["apX"], s.c["apY"]), s.truth["ap"]) < 0.02
    assert math.dist((s.c["scX"], s.c["scY"]), s.truth["sc"]) < 0.02


@pytest.mark.parametrize("contrast,brightness", [(10, 0), (95, 30), (50, -40)])
def test_levels(s, contrast, brightness):
    in_focus(s)
    s.c.update(mag=1000, contrast=contrast, brightness=brightness)
    assert tune.auto_levels(Scope(s))


def test_safety_and_write_saving(s):
    scope = Scope(s)
    with pytest.raises(UnsafeMove):
        scope.set(wd=3.2e-3)
    assert s.writes == 0
    scope.set(mag=300)
    assert s.writes == 0
    with pytest.raises(ValueError):
        scope.act("autoFocus")
    with pytest.raises(RuntimeError):
        scope.submit_here()


@pytest.mark.parametrize("srot", [0.0, 0.5, -1.1])
def test_to_stage_with_scan_rotation(s, srot):
    in_focus(s)
    s.c["stageX"], s.c["stageY"] = s.truth["particle"][0] + 60e-6, s.truth["particle"][1] - 35e-6
    scope = Scope(s)
    f = scope.grab(mag=600, srot=srot)
    b = max(vision.blobs(f.view, level=0.9), key=lambda b: b.area)
    assert math.dist(f.to_stage(b.u, b.v), s.truth["particle"]) < 1e-6


def test_to_stage_matches_the_live_measurement():
    from semhunt.scope import Frame
    ro = {"pixel": 1e-6, "stage": {"x": 0.0, "y": 0.0, "tilt": 0.4, "rot": 1.0}}
    f = Frame(np.zeros((768, 1024), np.uint16), ro)
    # live: +40 um in stage X moved the content by (+52, +75) px of 0.4134 um, i.e. (0.540, 0.775) per unit
    x, y = f.to_stage(512 + 54.0, 384 + 77.5)
    assert (x, y) == pytest.approx((-100e-6, 0.0), abs=1.5e-6)


def test_grid_covers_area():
    tiles = survey.grid((-6e-4, 6e-4), (-6e-4, 6e-4), 4e-4, 3e-4)
    for p in np.random.default_rng(0).uniform(-6e-4, 6e-4, (500, 2)):
        assert any(abs(p[0] - x) <= 2e-4 + 1e-12 and abs(p[1] - y) <= 1.5e-4 + 1e-12 for x, y in tiles)


def test_mosaic_geometry(s):
    in_focus(s)
    x, y = s.truth["particle"]
    frames = list(survey.scan(Scope(s), 600, (x - 2e-4, x + 1e-4), (y - 1e-4, y + 2e-4)))
    img, to_stage = survey.mosaic(frames, 0.5e-6)
    b = max((b for b in vision.blobs(img, level=0.9) if b.fill > 0.5 and b.diameter < 20), key=lambda b: b.contrast)
    assert math.dist(to_stage(b.u, b.v), (x, y)) < 1.5e-6


def test_log(s, tmp_path):
    log = RunLog("t", tmp_path)
    Scope(s, log).grab(mag=500)
    kinds = [json.loads(x)["kind"] for x in (log.dir / "events.jsonl").read_text().splitlines()]
    assert kinds == ["open", "set", "wait", "frame"]
    assert (log.dir / "0000.png").exists()


def test_pilot_levels_scans_and_approaches(s):
    s.c["stigX"], s.c["stigY"] = s.truth["stig"]
    s.c["tilt"] = 0.4
    scope = Scope(s)
    with pytest.raises(UnsafeMove):
        scope.set(wd=9e-3)                      # closer than the start, without a measured gap
    with pytest.raises(UnsafeMove):
        scope.set(tilt=0.5)
    with pytest.raises(UnsafeMove):
        pilot.height_scan(scope)                # not level yet
    assert pilot.level(scope) == pytest.approx(0.4) and s.c["tilt"] == 0
    spots = pilot.height_scan(scope)
    assert len(spots) == 5 and all(p.ok for p in spots)
    assert all(abs(p.gap - (10e-3 + s.SURFACE)) < 40e-6 for p in spots)
    r = pilot.approach(scope, spots)
    assert abs(r["gap"] - pilot.MIN_GAP) < 60e-6 and r["stages"] == 3
    assert abs(s.c["wd"] + s.SURFACE - r["gap"]) < 40e-6      # the true gap is what we think it is
    assert not s.readouts()["touchAlarm"]
    with pytest.raises(UnsafeMove):
        scope.set(wd=s.c["wd"] - 1e-4)          # still no closer than the approached position


def test_pilot_goes_back_when_the_gap_is_not_as_predicted(s):
    s.c["stigX"], s.c["stigY"] = s.truth["stig"]
    scope = Scope(s)
    spots = pilot.height_scan(scope)
    spots = [pilot.Spot(p.x, p.y, p.gap + 1e-3, p.contrast, p.ok) for p in spots]   # a wrong height map
    with pytest.raises(UnsafeMove):
        pilot.approach(scope, spots)
    assert s.c["wd"] == pytest.approx(10e-3)


def test_quick_approach(s):
    s.c["stigX"], s.c["stigY"] = s.truth["stig"]
    scope = Scope(s)
    before = s.writes
    r = pilot.quick_approach(scope)
    assert r["stages"] == 1 and abs(r["gap"] - 6e-3) < 60e-6
    assert abs(s.c["wd"] + s.SURFACE - r["gap"]) < 40e-6 and not s.readouts()["touchAlarm"]
    assert s.writes - before < 35
    with pytest.raises(UnsafeMove):
        scope.set(wd=s.c["wd"] - 1e-4)


def test_collect_saves_a_survey_and_sends_no_answer(s, tmp_path):
    s.c["stigX"], s.c["stigY"] = s.truth["stig"]
    s.c["tilt"], s.c["srot"], s.c["mag"] = 0.4, 0.7, 900
    scope = Scope(s, RunLog("t", root=tmp_path))
    r = hunt.collect(scope)
    assert s.c["tilt"] == 0 and s.c["srot"] == 0 and s.submitted is None
    g = r["geometry_check"]
    assert abs(g["du"] - g["expected_px"]) < 2 and abs(g["dv"]) < 2
    assert r["survey"]["tiles"] >= 12 and not r["touchAlarm"]
    assert (scope.log.dir / "collect.json").exists()


def test_level_zeroes_the_beam_shift_in_the_same_write(s):
    scope = Scope(s)
    scope.limits["bsX"] = scope.limits["bsY"] = {"min": -5e-5, "max": 5e-5}
    scope.c.update(bsX=-1.07e-5, bsY=1.38e-5, tilt=0.4)
    scope.tilt_ceiling = 0.4
    sent = []
    s.set = lambda **v: sent.append(v) or {"ok": True, "applied": v, "errors": {}}
    pilot.level(scope)
    assert len(sent) == 1 and sent[0]["bsX"] == 0.0 and sent[0]["bsY"] == 0.0 and sent[0]["tilt"] == 0.0


def test_align_fast_needs_few_writes_and_restores_after_failure(s):
    from semhunt import tune

    scope = Scope(s)
    n = scope.writes
    r = tune.align_fast(scope)
    assert r["ok"], r
    assert scope.writes - n <= 12 and all(a <= max(1.5, .2 * b) for a, b in zip(r["after"], r["before"]))
    del scope.limits["scX"]
    assert not tune.align_fast(scope)["ok"]
