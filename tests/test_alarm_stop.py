"""A touch alarm stops the agent's tool layer for the rest of the run (the operator's rule)."""
import json
import pathlib
from types import SimpleNamespace

from semhunt.agent import Toolbox

BRIEF = pathlib.Path(__file__).resolve().parents[1] / "briefs" / "try-hunt-particle-find.json"


def _toolbox(alarm):
    scope = SimpleNamespace(limits={"stageX": {"min": -6e-4, "max": 6e-4}, "stageY": {"min": -6e-4, "max": 6e-4}},
                            ro={"t": 0, "touchAlarm": alarm}, c={}, writes=0)
    return Toolbox(scope, json.loads(BRIEF.read_text()))


def test_after_a_touch_alarm_every_tool_but_give_up_is_refused():
    tb = _toolbox(True)
    first = tb.call("read_task")
    assert not first["ok"] and "touch alarm" in first["error"]
    for name in ("prepare", "survey", "status"):
        r = tb.call(name)
        assert not r["ok"] and "touch alarm" in r["error"], name
    assert tb.call("give_up_reason", {"text": "touch alarm"})["ok"]


def test_without_an_alarm_the_tools_work():
    assert _toolbox(False).call("read_task")["ok"]
