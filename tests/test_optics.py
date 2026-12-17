import numpy as np
import pytest
from scipy import ndimage as ndi

from semhunt import Scope, optics
from semhunt.agent import Toolbox
from semhunt.agent.fake_task import make_fake


def target(seed=0):
    s, brief = make_fake(seed, "measure", stigmated=False)
    brief["id"] = "try-hunt-particle-size"
    sc = Scope(s)
    tb = Toolbox(sc, brief)
    x, y = s.truth["particle"]
    sc.grab(stageX=x, stageY=y, mag=1700, focus=.00994, contrast=25)
    return s, tb, 6e-6 / sc.ro["pixel"]


def test_correct_disc():
    s, tb, size = target()
    f, contrast = optics.focus(tb, size)
    assert contrast >= 1.25 and abs(f-.00992) < 5e-6
    for key, tol in (("stig", .05), ("ap", .01), ("sc", .01)):
        assert np.linalg.norm(np.array([s.c[key+"X"], s.c[key+"Y"]])-s.truth[key]) < tol
    assert not s.c["reduced"]
    assert s.writes <= 31


@pytest.mark.parametrize("failure", ["budget", "check", "charging"])
def test_keep_original_stig(monkeypatch, failure):
    s, tb, size = target()
    if failure == "budget":
        monkeypatch.setattr(tb, "_left", lambda: (25, 150))
    else:
        real = optics.edges
        calls = []
        def edge(*args):
            calls.append(1)
            if len(calls) == 13:
                if failure == "charging":
                    raise optics._Charged
                return None
            return real(*args)
        monkeypatch.setattr(optics, "edges", edge)
    optics.focus(tb, size)
    if failure != "budget":
        assert len(calls) == 13
    else:
        assert s.c["apX"] == 0
    assert s.c["stigX"] == s.c["stigY"] == 0
    assert not s.c["reduced"]


def test_square_faces():
    a = np.zeros((384, 512))
    a[96:288, 160:352] = 1
    v, x, y, size = optics.edges(ndi.gaussian_filter(a, (2, 5)), 192, True)
    assert x > 20 and abs(y) < 1e-6 and v > x
    assert abs(size-192) < .1
    assert optics.edges(a*0, 192, True) is None
