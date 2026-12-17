"""Charging during inspect (docs/CHARGING.md): less beam current, longer dwell, on the fake microscope's switch."""
import json
import math

import pytest

from semhunt import Scope, signal
from semhunt.agent import Toolbox, tools
from semhunt.agent.fake_task import make_fake
from semhunt.runlog import RunLog

SPOT8 = 4.9e-12      # A, the fake's current at spot 8; a factor 1.75 less per step


def inspected(tmp_path, above, seed=1, kind="measure"):
    """prepare, survey, inspect of the suggested candidate, with the fake charging above ``above`` A * mag."""
    s, brief = make_fake(seed, kind)
    s.enable_charging(above, spot=5)                  # prepare's signal boost raises it to 8, as live
    log = RunLog("t", tmp_path, save_frames=False)
    tb = Toolbox(Scope(s, log), brief, log)
    tb.call("read_task")
    assert tb.call("prepare")["ok"] and s.c["spot"] == 8
    cid = tb.call("survey")["suggested"]
    electrons = signal.electrons_per_px(tb.scope)
    w0, z = tb.scope.writes, (s.c["wd"], s.c["tilt"])
    r = tb.call("inspect", {"candidate_id": cid})
    assert (s.c["wd"], s.c["tilt"]) == z             # charging never moves the stage closer or tilts it
    events = [json.loads(x) for x in (log.dir / "events.jsonl").read_text().splitlines()]
    return s, tb, r, [e for e in events if e["kind"] == "agent_charging"], electrons, tb.scope.writes - w0


@pytest.mark.slow
def test_inspect_recovers_from_charging(tmp_path):
    _, _, plain, none, _, writes_plain = inspected(tmp_path / "a", above=1.0)        # never charges
    assert plain["ok"] and not none
    # at spot 8 it charges above half the final magnification; one current step is enough to stop that
    s, tb, r, events, electrons, writes = inspected(tmp_path / "b", above=SPOT8 * plain["mag"] / 1.4)
    assert r["ok"], r
    assert [e["step"] for e in events] == [2] and events[0]["cleared"] and not events[0]["charging"]
    assert s.c["spot"] == 6 and tb.scope.ro["charging"] is False
    assert signal.electrons_per_px(tb.scope) == pytest.approx(electrons, rel=0.05)    # same signal, longer dwell
    assert writes - writes_plain <= 4
    m = tb.call("measure", {"kind": "diameter"})
    assert m["ok"], m
    assert abs(m["value_m"] - 6e-6) / 6e-6 < 0.04
    assert math.dist(r["stage"], s.truth["particle"]) < 2e-6


@pytest.mark.slow
def test_inspect_fails_with_a_reason_when_charging_stays(tmp_path):
    s, tb, r, events, electrons, _ = inspected(tmp_path, above=SPOT8 * 50)           # charges even at mag 300
    assert not r["ok"] and r["rejected"] and r["error"] == "target is charging"
    assert [e["step"] for e in events] == [2] and not any(e["cleared"] for e in events)
    assert s.c["spot"] == 6 and tb.charge_steps == 2
    assert signal.electrons_per_px(tb.scope) == pytest.approx(electrons, rel=0.05)    # later candidates keep signal


def test_lower_current_keeps_the_electrons():
    s, _ = make_fake(1)
    assert signal.lower_current(Scope(s)) == {}                                       # no spot control: nothing to do
    s.enable_charging(1.0, spot=8)
    sc = Scope(s)
    new = signal.lower_current(sc)
    assert new["spot"] == 7 and new["dwell"] == pytest.approx(sc.c["dwell"] * signal.SPOT_STEP)
    s.enable_charging(1.0, spot=1)
    assert signal.lower_current(Scope(s)) == {}


def dose_run(tmp_path, radius=None, threshold=0.009, kind="measure", seed=1):
    """prepare, survey, inspect with the fake's dose-rate charging (threshold None: a sample that never charges but
    has the same read-outs)."""
    s, brief = make_fake(seed, kind)
    if radius:
        s.truth["radius"] = radius
    s.enable_dose_charging(threshold if threshold else math.inf, spot=5)
    log = RunLog("t", tmp_path, save_frames=False)
    tb = Toolbox(Scope(s, log), brief, log)
    tb.call("read_task")
    assert tb.call("prepare")["ok"]
    cid = tb.call("survey")["suggested"]
    r = tb.call("inspect", {"candidate_id": cid})
    events = lambda: [e for e in map(json.loads, (log.dir / "events.jsonl").read_text().splitlines())
                      if e["kind"] == "agent_charging"]
    return s, tb, r, events


def rate(tb):
    return signal.dose_rate(tb.scope)


@pytest.mark.slow
def test_a_large_particle_is_measured_without_ever_charging(tmp_path):
    s, tb, r, events = dose_run(tmp_path, radius=5e-6)
    assert r["ok"], r
    assert rate(tb) <= tools.SAFE_DOSE_RATE * 1.02 and s.c["spot"] == 8      # no current step, only a wider field
    assert min(r["size_px"]) >= tools.MEASURE_PX
    for _ in range(3):                                                       # staying on the spot stays clean
        m = tb.call("measure", {"kind": "diameter"})
        assert m["ok"], m
    assert not events() and abs(m["value_m"] - 1e-5) / 1e-5 < 0.04


@pytest.mark.slow
def test_a_small_particle_takes_both_steps_at_once_and_is_measured(tmp_path):
    # 6 um: 80 px needs more current per area than the safe rate, and this insulator is worse than the saved ones
    s, tb, r, events = dose_run(tmp_path, threshold=0.004)
    assert r["ok"], r
    m = tb.call("measure", {"kind": "diameter"})
    assert m["ok"], m
    assert [e["step"] for e in events()] == [2] and s.c["spot"] == 6 and not tb.scope.ro["charging"]
    assert abs(m["value_m"] - 6e-6) / 6e-6 < 0.04


@pytest.mark.slow
def test_a_charged_frame_is_retaken_not_measured(tmp_path):
    s, tb, r, events = dose_run(tmp_path, radius=5e-6)
    assert r["ok"] and not events()
    s.q = 1.0 * s.charge_dose + 0.002                                        # charged when measure starts
    m = tb.call("measure", {"kind": "diameter"})
    assert m["ok"], m
    assert [e["step"] for e in events()] == [2] and not tb.scope.ro["charging"]
    s.charge_dose = 0.0                                                      # now it charges whatever we do
    assert tb.call("measure", {"kind": "diameter"})["error"] == "target is charging"


@pytest.mark.slow
def test_the_dose_limit_leaves_locate_tasks_alone(tmp_path):
    _, tb, r, _ = dose_run(tmp_path / "a", radius=5e-6, threshold=None, kind="locate")
    _, tb2, r2, _ = dose_run(tmp_path / "b", radius=5e-6, threshold=None, kind="measure")
    # A locate target is no longer zoomed to 192 px: finer pixels were refused as "not sharp" live. Its pixel follows the
    # tolerance (2 um / 20 = 100 nm) or size / 80, whichever is smaller, and not the dose.
    assert r["ok"] and r2["ok"] and r["pixel_nm"] == pytest.approx(100, rel=.03)
