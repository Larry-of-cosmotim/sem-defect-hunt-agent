import numpy as np
import pytest

from semhunt.agent.fake_task import make_fake
from semhunt.agent.tools import Toolbox
from semhunt.scope import Scope
from semhunt import tracks


def wire_session(short):
    s, brief = make_fake(stigmated=False)
    brief["id"] = "try-hunt-track-" + ("short" if short else "crack")
    brief["budget"].update(time=600, actions=150)
    s.enable_dose_charging()
    s.c.update(detector="bse", focus=s.c["wd"]-40e-6, contrast=25)
    s.truth["stig"] = (.36, -.24)
    s.ASTIG = 180e-6
    s.truth["particle"] = (-370e-6, 12e-6) if short else (-324e-6, 12e-6)
    # Fake clock's linear frame time is not the instrument's logarithmic one.
    read = s.readouts
    s.readouts = lambda: dict(read(), frameTime=2.)
    s.current = lambda: 1.27e-12*1.75**(s.c["spot"]-7)

    def pattern(x, y):
        a = np.full_like(x, .18)
        for i in range(4):
            inside = (abs(x+(324.25+46.5*i)*1e-6) < 23.25e-6) & (abs(y-50e-6)<199e-6)
            pitch = 4e-6 if s.c["mag"] == 300 else 1.4e-6
            d = x+370e-6 if i%2 else y-12e-6
            wire = abs((d+pitch/2)%pitch-pitch/2) < pitch/4
            a[inside] = .36+.22*(~wire if i%2 else wire)[inside]
        u, v = s.truth["particle"]
        a[(abs(x-u)<.41e-6)&(abs(y-v)<.41e-6)] = .58 if short else .36
        return a

    s.wire_pattern = pattern
    return Toolbox(Scope(s), brief)


@pytest.mark.parametrize("short", [True, False])
def test_tracks(short):
    box = wire_session(short)
    prepared = box.call("prepare")
    assert prepared["ok"], prepared
    r = box.call("survey")
    assert r["ok"], r
    r = box.call("inspect", {"candidate_id": 1})
    assert r["ok"], r
    r = box.call("submit", {"candidate_id": 1})
    print(box.scope.writes, box.scope.ro["t"], box.scope.c["stigX"], box.scope.c["stigY"])
    assert r["verdict"]["error"] < .6e-6
    assert box.scope.writes < 115


def test_no_scratch():
    y, x = np.indices((300, 300))
    a = 1.*(y%20 < 10)
    a[:, 120:128] = 0
    assert not tracks._hits(a, 50e-9, False, axis="X", fine=True)


def test_full_break_only():
    y, x = np.indices((300, 300))
    for rail in range(5):
        a = 1.*(y%20 < 10)
        a[140+rail:150, 120:128] = 0
        assert bool(tracks._hits(a, 50e-9, False, axis="X", fine=True)) == (rail == 0)


def test_refuted_hit():
    from semhunt.track_route import Route
    box = wire_session(True)
    box.prepared = box.surveyed = True
    route = Route(box.scope, box._left, True)
    route.start = 0
    route.report["focus"] = box.scope.c["focus"]
    box.cands = {i: dict(route=route, rank=3-i, xy=(-370e-6, 50e-6)) for i in (1, 2)}
    route.beam(4500)
    result = box.call("inspect", {"candidate_id": 1})
    assert result["rejected"] and "inspect(candidate_id=2)" in result["next"]
    assert not box.call("submit", {"candidate_id": 1})["ok"]
    assert not box.scope.s.answers
