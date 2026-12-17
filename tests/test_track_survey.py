import numpy as np
import pytest

from semhunt.agent.fake_task import make_fake
from semhunt.agent.tools import Toolbox
from semhunt.scope import Scope


def setup_survey(short, defects, window=True, wrong_axis=False):
    session, brief = make_fake()
    brief["id"] = "try-hunt-track-short" if short else "try-hunt-track-crack"
    session.c["detector"] = "bse"
    rng = np.random.default_rng(11)

    def image():
        ro = session.readouts()
        p = ro["pixel"] * 1e6
        x = ro["stage"]["x"]*1e6 - (np.arange(1024)-512)*p
        y = ro["stage"]["y"]*1e6 - (np.arange(768)[:, None]-384)*p
        a = rng.normal(60, 6, (768, 1024))
        if ro["mag"] == 300:
            if window:
                for i in range(4):
                    mask = ((x <= -301-i*46.5) & (x > -301-(i+1)*46.5) & (y > -148) & (y < 249))
                    a += mask * (75 + 35*np.cos((x if i % 2 else y)*np.pi/2))
        else:
            across = x if short != wrong_axis else y
            a += 80*(across % 1.6 < .8)
            for sx, sy in defects:
                a += (80 if short else -80)*((abs(x-sx) < .43) & (abs(y-sy) < .43))
        return (a*256).astype(np.uint16)

    session.image = image
    box = Toolbox(Scope(session), brief)
    box.prepared = True
    return box


@pytest.mark.parametrize("short,xy", [(True, (-370., 12.)), (False, (-324., 11.6))])
def test_fake_wire_site(short, xy):
    box = setup_survey(short, [xy])
    out = box.call("survey")
    assert out["ok"], out
    site = out["review_site"]
    assert (site["x"]*1e6, site["y"]*1e6) == pytest.approx(xy, abs=.3)
    assert out["frames"] == 11
    assert not box.cands
    assert not box.call("inspect", {"candidate_id": 1})["ok"]
    assert not box.call("submit")["ok"]


@pytest.mark.parametrize("window,defects,reason", [
    (False, [], "unresolved"), (True, [], "no wire"),
    (True, [(-324., 11.6), (-335., 11.6)], "ambiguous")])
def test_abstain(window, defects, reason):
    box = setup_survey(False, defects, window)
    out = box.call("survey")
    assert not out["ok"] and reason in out["message"], out
    writes = box.scope.writes
    assert box.call("survey") == out
    assert box.scope.writes == writes and not box.cands


def test_no_budget():
    box = setup_survey(True, [])
    box.spec.budget["time"] = 290
    assert not box.call("survey")["ok"]
    assert box.scope.writes == 0


@pytest.mark.parametrize("condition", ["charging", "etd", "tilted"])
def test_bad_imaging_state(condition):
    box = setup_survey(True, [])
    if condition == "charging":
        box.scope.s.charge_above = 0
    elif condition == "etd":
        box.scope.s.c["detector"] = "etd"
    else:
        box.scope.s.c["tilt"] = .1
    assert not box.call("survey")["ok"]
    assert not box.scope.writes


def test_overlap_is_one_review_site():
    box = setup_survey(True, [(-370., 0.)])
    out = box.call("survey")
    assert out["ok"], out
    assert out["review_site"]["views"] == 2


def test_wrong_wire_orientation():
    box = setup_survey(False, [(-324.4, 12.)], wrong_axis=True)
    assert not box.call("survey")["ok"]
