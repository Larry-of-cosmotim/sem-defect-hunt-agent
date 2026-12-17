import importlib.util
import json
from pathlib import Path

import pytest

from semhunt.fake import FakeSession
from semhunt.runlog import RunLog
from test_track_survey import setup_survey

path = Path(__file__).resolve().parents[1]/"scripts"/"collect_tracks2.py"
spec = importlib.util.spec_from_file_location("collect_tracks2", path)
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
SHORT = "try-hunt-track-short"


@pytest.mark.parametrize("short,xy", [(True, (-370., 12.)), (False, (-324., 11.6))])
def test_matrix(tmp_path, short, xy):
    s = setup_survey(short, [xy]).scope.s
    s.enable_dose_charging()
    wires = s.image
    # Use FakeSession optics for locate/prepare, then the existing synthetic ASIC.
    s.image = lambda: FakeSession.image(s) if s.c["mag"] < 300 or s.c["reduced"] else wires()
    log = RunLog("asic", root=tmp_path, save_frames=False)
    sc = c.Guard(s, log)
    out = c.collect(sc, SHORT if short else "try-hunt-track-crack")
    assert out["stopped"] is None and out["prepare"]["ok"]
    assert len(out["scan"]) == len(out["tiles"]) == 8
    assert out["stig"]["frames"] >= 2 and not out["stig"]["ok"]
    assert [r["hv"] for r in out["matrix"]] == [15000, 8000, 5000]
    assert all(r["dose"] == pytest.approx(36) and r["rate"] <= c.MAX_RATE for r in out["matrix"])
    assert sc.c["hv"] == max(out["matrix"], key=lambda r: r["score"])["hv"]
    hit, = [h for row in out["scan"] for h in row["hits"]]
    assert (hit["x"]*1e6, hit["y"]*1e6) == pytest.approx(xy, abs=.3)
    assert s.writes == out["writes"] <= 127 and out["seconds"] == s.t < 380
    assert not s.answers and json.loads((log.dir/"tracks2.json").read_text())["scan"]
    print(short, s.writes, s.t, log.n)


@pytest.mark.parametrize("reason", ["charging", "touch", "time", "write", "dose", "stage"])
def test_guard(reason):
    s = FakeSession(budget={})
    s.enable_charging(1.)
    sc = c.Guard(s)
    if reason == "charging":
        s.charge_above = 0
    elif reason == "touch":
        s.c["wd"] = .002
    elif reason == "time":
        s.t = 379.95
    elif reason == "write":
        s.writes = 127
    before = s.writes
    with pytest.raises((c.Stop, c.UnsafeMove)):
        if reason == "time":
            sc.wait(.1)
        elif reason == "stage":
            sc.set(stageZ=0)
        else:
            sc.set(mag=1600 if reason == "dose" else 100)
    with pytest.raises(c.Stop):
        sc.set(focus=.012)
    assert s.writes == before
    assert sc.alarm == (reason == "touch")


def test_refuse_scored(monkeypatch):
    monkeypatch.setattr(c, "from_env", lambda: pytest.fail("client opened"))
    with pytest.raises(SystemExit):
        c.main(["hunt-track-short"])


def test_verified_correction():
    s = FakeSession(budget={})
    s.enable_dose_charging(spot=7)
    x, y = s.truth["stig"]
    s.c.update(mag=1600, focus=s.c["wd"] + s.SURFACE, stigX=x+.05, stigY=y-.03, dwell=2e-6)
    sc = c.Guard(s)
    result = c.correct(sc, {})
    assert result["ok"]
    assert (sc.c["stigX"], sc.c["stigY"]) == pytest.approx((x, y), abs=.01)
    assert sc.c["focus"] == s.c["wd"] + s.SURFACE
