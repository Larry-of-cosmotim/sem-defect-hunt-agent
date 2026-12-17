"""scripts/diameter_calibrate.py, offline: the fake microscope with a stub that judges the submissions."""
import importlib.util
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from semhunt import Scope, vision
from semhunt.agent import Toolbox
from semhunt.agent.fake_task import make_fake
from semhunt.scope import Frame

ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("diameter_calibrate", ROOT / "scripts" / "diameter_calibrate.py")
cal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cal)

# the values measured in runs/20261216-061554-agent-try-hunt-particle-size
REAL = {"model": 4.307, "local_half": 3.94, "gradient": 3.728, "centre_half": 3.774, "foot": 4.854}


class Judge:
    """Server stand-in for the verdicts: 4 % around ``truth_um``, three attempts, then the run is over."""

    def __init__(self, truth_um, fail_first=False):
        self.truth, self.sent, self.fail_first = truth_um, [], fail_first

    def __call__(self, **answer):
        self.sent.append(answer["value"])
        if self.fail_first and len(self.sent) == 1:
            raise TimeoutError("server timed out")
        ok = abs(answer["value"] * 1e6 - self.truth) / self.truth <= 0.04
        left = 3 - len(self.sent)
        return {"correct": ok, "reason": "within tolerance" if ok else "value off", "attempts_left": left,
                "status": "solved" if ok else "open" if left else "failed"}


def _submit(tmp_path, truth, **kw):
    """The submission logic alone, with the real run's definitions."""
    s, brief = make_fake(0, "measure")
    s.submit = judge = Judge(truth, **kw)
    tb = Toolbox(Scope(s), brief)
    state = {"definitions_um": dict(REAL), "submissions": [], "accepted": None, "verdict": None}
    cal.submit_definitions(tb, 0.04, state)
    return state, judge


@pytest.mark.parametrize("truth,tried", [(4.31, ["model"]), (3.73, ["model", "gradient"]),
                                         (4.85, ["model", "gradient", "foot"])])
def test_stops_at_the_first_correct_verdict(tmp_path, truth, tried):
    state, judge = _submit(tmp_path, truth)
    assert [s["definition"] for s in state["submissions"]] == tried and len(judge.sent) == len(tried)
    assert state["accepted"].startswith(tried[-1])
    line = cal.calibration_line(state)
    assert line.startswith(f"calibration: ACCEPTED {tried[-1]}") and "\n" not in line


def test_three_refusals_name_the_values_and_what_is_not_excluded(tmp_path):
    state, judge = _submit(tmp_path, 4.02)                 # near local_half, outside the other three
    assert len(judge.sent) == 3 and state["accepted"] is None
    assert state["still_possible"] == ["local_half"]
    line = cal.calibration_line(state)
    assert line.startswith("calibration: NONE accepted") and "not excluded: local_half 3.940" in line
    for v in ("4.307", "3.728", "4.854"):
        assert v in line


def test_a_failed_submission_does_not_stop_the_others(tmp_path):
    state, judge = _submit(tmp_path, 3.73, fail_first=True)
    assert state["submissions"][0]["correct"] is None and "TimeoutError" in state["submissions"][0]["reason"]
    assert state["accepted"].startswith("gradient")


def test_near_identical_values_are_tried_last():
    defs = {"model": 6.0, "gradient": 6.01, "foot": 6.5, "local_half": 5.99, "centre_half": 5.7}
    assert cal.next_definition(defs, ["model"]) == "foot"
    assert cal.next_definition(defs, ["model", "foot"]) == "centre_half"
    assert cal.next_definition(defs, ["model", "foot", "centre_half"]) == "gradient"


class Client:
    """The part of semtwin.Client the script uses; ``opened`` records every session it hands out."""

    def __init__(self, session, brief, restart_refused=False):
        self.s, self.brief, self.restart_refused, self.opened = session, brief, restart_refused, []

    def challenge(self, cid):
        return dict(self.brief, id=cid)

    def start(self, cid):
        self.opened.append("start")
        return self.s

    def restart(self, cid):
        if self.restart_refused:
            raise RuntimeError("409 challenge not started yet: start it first")
        self.opened.append("restart")
        return self.s


@pytest.mark.parametrize("cid,change", [("hunt-particle-size", {}), ("try-hunt-x", {"scored": True})])
def test_refuses_scored_runs_before_opening_a_session(cid, change):
    s, brief = make_fake(0, "measure")
    client = Client(s, dict(brief, **change))
    with pytest.raises(SystemExit):
        cal.main([cid, "--restart"], client=client)
    assert client.opened == [] and s.answers == []


def test_refuses_a_locate_task():
    s, brief = make_fake(0, "locate")
    client = Client(s, brief)
    with pytest.raises(SystemExit):
        cal.main([brief["id"]], client=client)
    assert client.opened == []


def _last_line(capsys):
    return capsys.readouterr().out.strip().splitlines()[-1]


def _main(tmp_path, s, brief, **kw):
    client = Client(s, brief, **kw)
    state = cal.main([brief["id"], "--restart"], client=client, log_root=tmp_path)
    run_dir = next(tmp_path.iterdir())
    return client, state, run_dir


def test_an_error_after_the_session_opens_still_ends_with_the_line(tmp_path, capsys):
    s, brief = make_fake(0, "measure")
    s.submit = judge = Judge(6.0)

    def broken():
        raise ConnectionError("server gone")
    s.schema = broken
    _, state, run_dir = _main(tmp_path, s, brief)
    line = _last_line(capsys)
    assert line.startswith("calibration: NONE accepted, nothing submitted") and "server gone" in line
    assert len(judge.sent) == 3 and set(judge.sent) == {0.0}             # only the dummy answers that free the slot
    assert json.loads((run_dir / "result.json").read_text())["submitted"] is None


@pytest.mark.slow
def test_full_run_on_the_fake_microscope(tmp_path, capsys):
    s, brief = make_fake(2, "measure")
    s.submit = judge = Judge(6.0)
    client, state, run_dir = _main(tmp_path, s, brief, restart_refused=True)
    assert client.opened == ["start"]                                    # never started: restart falls back to start
    assert state["accepted"].startswith("model") and len(judge.sent) == 1
    assert _last_line(capsys).startswith("calibration: ACCEPTED model")
    saved = json.loads((run_dir / "diameter_calibration.json").read_text())
    assert set(saved["definitions_um"]) == set(cal.ORDER) and len(saved["scan_definitions_um"]) == 3
    assert saved["scan_spread_pct"]["model"] >= 0 and saved["submissions"][0]["attempts_left"] == 2
    assert json.loads((run_dir / "result.json").read_text())["verdict"]["correct"] is True
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_summary.py"), str(run_dir)],
                         capture_output=True, text=True, check=True).stdout
    assert "submit {'value'" in out and "measure ok=" in out and "touch alarm: False" in out


@pytest.mark.slow
def test_touch_alarm_stops_at_once(tmp_path, capsys):
    s, brief = make_fake(2, "measure")
    s.submit = judge = Judge(6.0)
    readouts = s.readouts
    s.readouts = lambda: dict(readouts(), touchAlarm=s.writes > 40)      # trips part-way through the run
    _, state, _ = _main(tmp_path, s, brief)
    assert state["stopped"] == "touch alarm" and judge.sent == []        # no answer, not even a dummy one
    assert _last_line(capsys).startswith("calibration: NONE accepted, nothing submitted; stopped: touch alarm")


# ---------------------------------------------------------------- a particle lost to clipped levels
SIZE_RUN = ROOT / "runs" / "20261216-064544-calibrate-try-hunt-particle-size"


def _clipped_inspect(monkeypatch, found_after_relevel=True):
    """Inspect on the fake with levels that turn hot after the first zoom step (live, the background rose with the
    magnification). The fake's clean noise still shows a clipped particle, so the live miss is imposed on ``_pick``."""
    s, brief = make_fake(2, "measure")
    s.c["focus"] = s.c["wd"] + s.SURFACE
    tb = Toolbox(Scope(s), brief)
    tb.refocus, tb.approached = False, True
    pick = tb._pick

    def blind_when_clipped(frame, expected, loose=False):
        if loose and (vision.levels(frame.img)[3] >= 0.01 or not found_after_relevel):
            return None
        out = pick(frame, expected, loose)
        if not loose:
            s.c["brightness"] = 75.0
        return out
    monkeypatch.setattr(tb, "_pick", blind_when_clipped)
    (x, y), d = s.truth["particle"], 2 * s.truth["radius"]
    return s, tb._zoom_and_centre({"x": x, "y": y, "size_m": (d, d), "pixel": 4e-7})


def test_a_target_lost_on_a_clipped_frame_gets_new_levels(monkeypatch):
    s, info = _clipped_inspect(monkeypatch)
    assert info["ok"], info
    assert s.c["brightness"] < 60


def test_the_old_levels_return_when_the_target_stays_lost(monkeypatch):
    s, info = _clipped_inspect(monkeypatch, found_after_relevel=False)
    assert not info["ok"] and "no matching object" in info["error"]
    assert (s.c["contrast"], s.c["brightness"]) == (50, 75.0)


def test_the_saved_frame_that_lost_the_particle_is_a_clipped_one():
    """The particle is in the middle of frame 0068, the detector misses it, and the retry's condition holds."""
    if not (SIZE_RUN / "0068.png").exists():
        pytest.skip("saved run not available")
    ro = {r["file"]: r["readouts"] for r in map(json.loads, (SIZE_RUN / "events.jsonl").read_text().splitlines())
          if r.get("kind") == "frame"}
    img = np.asarray(Image.open(SIZE_RUN / "0068.png"))
    s, brief = make_fake(0, "measure")
    tb = Toolbox(Scope(s), brief)
    assert tb._pick(Frame(img, ro["0068.png"], 0.0), 5.9e-6, loose=True) is None
    assert vision.levels(img)[3] > 0.05 and np.median(img[334:434, 462:562]) == 65535
