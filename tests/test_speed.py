"""Offline checks of the optional prepare/survey shortcut."""
from types import SimpleNamespace

import numpy as np
import pytest

from semhunt import Scope, tune
from semhunt.agent import Toolbox, run
from semhunt.agent.fake_task import make_fake
from semhunt.agent.scripted import ScriptedModel


def test_uncertain_preparation_completes_the_original_sweep(monkeypatch):
    start = .00995
    scope = SimpleNamespace(c=dict(focus=start, reduced=True, rsize=50), limits={}, ro={"stage": {"wd": .01}})
    scope.set = scope.c.update
    offsets = []

    def grab(focus):
        scope.set(focus=focus)
        offsets.append(round((focus - .01) * 1e6))
        return SimpleNamespace(view=offsets[-1])

    def flat(views, *args, **kw):
        return dict(q=np.ones(len(views)), z=0., t=0., bin=1, se=1.)

    scope.grab = grab
    monkeypatch.setattr(tune, "curve", flat)
    assert not tune.quick_focus(scope, 6)["ok"]
    assert sorted(offsets) == list(range(-800, 801, 200))
    assert scope.c["focus"] == start


@pytest.mark.slow
def test_particle_shortcut_with_decoys():
    session, brief = make_fake(1, "locate", decoys=4)
    brief["id"] = "try-hunt-particle-find"
    tb = Toolbox(Scope(session), brief)
    assert tb._quick_task()
    result = run(tb, ScriptedModel(), "test prompt", 20)
    assert result["verdict"]["correct"]
    assert tb._overview


def test_particle_hints_are_merged_limited_and_need_no_charging(monkeypatch):
    from semhunt.agent import tools
    from semhunt.agent.fake_task import fake_brief

    brief = fake_brief()
    brief["id"] = "try-hunt-particle-find"
    tb = Toolbox(SimpleNamespace(ro={}, writes=0), brief)
    disc = SimpleNamespace(touches_border=False, polarity=1, aspect=1., size_m=(6e-6, 6e-6), contrast=10.)
    monkeypatch.setattr(tools.scout, "find", lambda *a, **kw: [disc])
    monkeypatch.setattr(tools, "_drop_pattern", lambda found: found)
    monkeypatch.setattr(tools, "_neighbours", lambda *a: (False, 0))
    frame = SimpleNamespace(ro={"mag": 100}, img=np.ones((32, 32)), pixel=1e-6)
    disc.u = disc.v = 16
    tb._overview = [SimpleNamespace(**vars(frame), to_stage=lambda u, v: (0., 0.)),
                    SimpleNamespace(**vars(frame), to_stage=lambda u, v: (100e-6, 0.))]
    assert tb._survey_hints()[1] == [(0., 0.), (100e-6, 0.)]          # both must be imaged before a decision
    tb._overview = [SimpleNamespace(**vars(frame), to_stage=lambda u, v, i=i: (i * 100e-6, 0.)) for i in range(4)]
    assert tb._survey_hints() == (None, [])
    del tb._overview[1:]
    assert tb._survey_hints()[1] == [(0., 0.)]
    frame.ro["charging"] = True
    assert tb._survey_hints() == (None, [])


def test_loop_budget_bound(monkeypatch):
    from unittest.mock import Mock
    session, brief = make_fake()
    brief["timing"] = "wall"
    scope = Scope(session)
    state = Mock(wraps=session.state)
    monkeypatch.setattr(session, "state", state)
    tb = Toolbox(scope, brief)
    scope.set(mag=600)
    assert tb._room(300, 50) and state.call_count == 1
    assert not tb._room(300, 420) and state.call_count == 2
    tb._snapshot = (0, 0, 0, 0)
    monkeypatch.setattr("semhunt.agent.tools.time.monotonic", lambda: 25.)
    assert tb._room(300, 50) and state.call_count == 3


def test_wait_supplies_grab_timing(monkeypatch):
    from unittest.mock import Mock
    session, _ = make_fake()
    scope = Scope(session)
    scope.set(dwell=2e-6, stageX=.0001)
    scope.wait(.3)
    # FakeSession itself uses readouts() within wait, unlike the public API.
    session.wait = Mock(wraps=session.wait)
    session.readouts = Mock(wraps=session.readouts)
    scope.grab()
    session.wait.assert_called_once_with(pytest.approx(2.6 + .05 + .3))
    assert session.readouts.call_count == 1
