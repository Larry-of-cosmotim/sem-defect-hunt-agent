"""Charge drift: the target's position at zero drift."""
import numpy as np
import pytest

from semhunt import drift


def test_reading():
    ro = lambda t: {"panel": {"stageMeta": f"Z limit ≥ 3.00 mm (touch alarm) · eucentric · charge drift {t}"}}
    assert drift.reading(ro("1.95 µm")) == pytest.approx(1.95e-6)
    assert drift.reading(ro("117 nm")) == pytest.approx(117e-9)
    assert drift.reading({"panel": {}}) == drift.reading({}) == 0


def rows(n=14, size=2e-6, angle=2., slope=.9, jump=0., bad=(), seed=0):
    rng, out = np.random.default_rng(seed), []
    for i, d in enumerate(np.linspace(.1, 1, n) * size):
        state = (0,) if i < 4 else (1,)                # alignment changed after four views and moved the image by ``jump``
        f = .01 + (30e-6 if i % 2 else -30e-6)
        x = 1e-4 + slope * d * np.cos(angle) + 8e-3 * (f - .01) + (0 if i < 4 else jump) + rng.normal(0, 15e-9)
        y = -2e-4 + slope * d * np.sin(angle) + rng.normal(0, 15e-9)
        out.append((d, f, x + (3e-6 if i in bad else 0), y, state))
    return out


@pytest.mark.parametrize("kw", [{}, {"jump": .4e-6}, {"bad": (6,)}, {"angle": -.7, "slope": .8}])
def test_position_goes_back_to_zero_drift(kw):
    r = rows(**kw)
    last = r[-1]
    (x, y), rep = drift.zero_drift(r, (last[2], last[3]))
    f_term = 8e-3 * (last[1] - .01)
    assert rep["ok"], rep
    assert np.hypot(x - 1e-4 - kw.get("jump", 0) - f_term, y + 2e-4) < .12e-6


@pytest.mark.parametrize("r, why", [([], "no drift"), (rows(size=1e-8), "no drift"), (rows(slope=.1), "fit not convincing"),
                                    (rows(n=4), "too few views")])
def test_unconvincing_fit_leaves_the_answer_alone(r, why):
    at, rep = drift.zero_drift(r, (1., 2.))
    assert at == (1., 2.) and not rep["ok"] and rep["reason"] == why


def test_stigmator_changes_do_not_split_the_fit():
    class F:
        ro = {"panel": {"stageMeta": "charge drift 0.50 µm"}, "focus": .01}

        def to_stage(self, u, v):
            return 0., 0.

    a = drift.note(F(), {"stigX": 0., "apX": .1}, lambda f: (0, 0))
    b = drift.note(F(), {"stigX": .4, "apX": .1}, lambda f: (0, 0))
    assert a[4] == b[4] != drift.note(F(), {"apX": .2}, lambda f: (0, 0))[4] and a[0] == pytest.approx(.5e-6)
