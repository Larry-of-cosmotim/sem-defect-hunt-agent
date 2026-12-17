"""The agent layer, offline: the scripted model drives the tools on the fake microscope."""
import json
import math
import pathlib

import pytest

from semhunt import Scope, hunt
from semhunt.agent import Toolbox, run
from semhunt.agent.fake_task import make_fake
from semhunt.agent.scripted import ScriptedModel, call
from semhunt.runlog import RunLog
from semhunt.scope import UnsafeMove

PROMPT = "test prompt"



def names(result):
    """Tool names in a result's ``next`` list, which holds ready-to-copy calls like inspect(candidate_id=1)."""
    return [step.split("(")[0] for step in result["next"]]

def box(seed=1, kind="locate", scored=False, decoys=0, **kw):
    s, brief = make_fake(seed, kind, scored, decoys=decoys)
    return s, Toolbox(Scope(s), brief, **kw)


def ready(tb, inspect=True):
    """Drive a toolbox by hand up to a successful inspect of the suggested candidate."""
    tb.call("read_task")
    assert tb.call("prepare")["ok"]
    r = tb.call("survey")
    assert r["ok"], r
    if inspect:
        i = tb.call("inspect", {"candidate_id": r["suggested"]})
        assert i["ok"], i
        assert i["id"] == r["suggested"]
    return r


# ---------------------------------------------------------------- end to end with the scripted model
def test_scripted_locate_is_correct(tmp_path):
    s, brief = make_fake(1, "locate", decoys=4)
    log = RunLog("t", tmp_path)
    tb = Toolbox(Scope(s, log), brief, log)
    r = run(tb, ScriptedModel(), PROMPT, 20)
    assert r["completed"] and r["errors"] == 0 and r["stopped"] == "submitted"
    assert r["verdict"]["correct"] is True
    assert math.dist((r["submitted"]["x"], r["submitted"]["y"]), s.truth["particle"]) < 2e-6
    kinds = [json.loads(x)["kind"] for x in (log.dir / "events.jsonl").read_text().splitlines()]
    assert kinds.count("agent_tool") == r["tool_calls"] and "agent_summary" in kinds and "agent_message" in kinds
    assert s.c["tilt"] == 0 and s.c["wd"] == pytest.approx(0.01)       # no tool moved the stage closer


def test_scripted_measure_is_correct():
    s, brief = make_fake(2, "measure")
    r = run(Toolbox(Scope(s), brief), ScriptedModel(), PROMPT, 20)
    assert r["completed"] and r["verdict"]["correct"] is True
    assert abs(r["submitted"]["value"] - 6e-6) / 6e-6 < 0.04


def test_scored_task_needs_a_human_switch():
    s, tb = box(scored=True)
    ready(tb)
    refused = tb.call("submit", {"candidate_id": tb.inspected["id"]})
    assert not refused["ok"] and "scored" in refused["error"] and s.submitted is None and not tb.finished
    assert tb.call("read_task")["submit_enabled"] is False
    s2, tb2 = box(scored=True, allow_scored=True)
    r = run(tb2, ScriptedModel(), PROMPT, 20)
    assert r["verdict"]["correct"] is True and s2.submitted is not None


def test_approach_goes_through_the_pilot_and_stays_safe():
    s, tb = box(1, approach_below=1.0)             # force the closer approach
    ready(tb, inspect=False)
    i = tb.call("inspect", {"candidate_id": 1})
    assert i["ok"] and i["approached"]
    # pilot.quick_approach either got closer (6 mm gap) or its own check refused and put the stage back
    assert (s.c["wd"] < 0.0075 or s.c["wd"] == pytest.approx(0.01)) and not s.readouts()["touchAlarm"]
    assert tb.call("submit", {"candidate_id": 1})["verdict"]["correct"] is True


# ---------------------------------------------------------------- refusals
def test_submit_before_inspect_is_refused():
    s, tb = box()
    assert not tb.call("submit", {"candidate_id": 1})["ok"]
    ready(tb, inspect=False)
    r = tb.call("submit", {"candidate_id": 1})
    assert not r["ok"] and names(r) == ["inspect"] and s.submitted is None


def test_measure_task_needs_a_measurement():
    s, tb = box(kind="measure")
    ready(tb)
    cid = tb.inspected["id"]
    r = tb.call("submit", {"candidate_id": cid})
    assert not r["ok"] and names(r) == ["measure"] and s.submitted is None
    assert not tb.call("measure", {"kind": "side_length"})["ok"]           # the task asks for the diameter
    assert tb.call("measure", {"kind": "diameter"})["ok"]
    assert tb.call("submit", {"candidate_id": cid})["ok"]


def test_second_submit_is_refused_and_nothing_more_runs():
    s, tb = box()
    ready(tb)
    cid = tb.inspected["id"]
    assert tb.call("submit", {"candidate_id": cid})["ok"]
    again = tb.call("submit", {"candidate_id": cid})
    assert not again["ok"] and len(s.answers) == 1
    assert not tb.call("survey")["ok"] and not tb.call("give_up_reason", {"text": "x"})["ok"]
    assert tb.call("status")["ok"]


def test_wrong_candidate_id_is_refused():
    s, tb = box()
    ready(tb)
    other = 7 if tb.inspected["id"] != 7 else 6
    assert not tb.call("submit", {"candidate_id": other})["ok"] and s.submitted is None
    assert not tb.call("inspect", {"candidate_id": 99})["ok"]


def test_order_is_enforced():
    s, tb = box()
    assert not tb.call("survey")["ok"] and not tb.call("inspect", {"candidate_id": 1})["ok"]
    assert not tb.call("measure", {"kind": "diameter"})["ok"]
    assert s.writes == 0                              # refusals cost nothing


@pytest.mark.parametrize("actions,seconds,tool", [(60, 1200, "prepare"), (500, 100, "prepare"), (20, 1200, "survey")])
def test_low_budget_is_refused_before_acting(actions, seconds, tool):
    s, brief = make_fake(1)
    brief["budget"] = {"time": seconds, "actions": actions, "attempts": 3}
    s.budget = brief["budget"]
    tb = Toolbox(Scope(s), brief)
    if tool == "survey":
        tb.prepared = True
    r = tb.call(tool)
    assert not r["ok"] and "budget" in r["error"] and names(r) == ["give_up_reason"]
    assert s.writes == 0


def test_budget_reserve_protects_the_submit():
    s, tb = box()
    ready(tb)
    cid = tb.inspected["id"]
    s.t += 1180                                       # nearly out of time, but the inspected target is in hand
    r = tb.call("inspect", {"candidate_id": 1 if cid != 1 else 2})
    assert not r["ok"] and names(r) == ["submit"]
    assert tb.call("submit", {"candidate_id": cid})["ok"]


def test_inspect_rejects_a_wrong_object_before_spending_actions():
    s, tb = box(1, decoys=4)
    tb.call("read_task")
    tb.call("prepare")
    r = tb.call("survey")
    best = r["suggested"]
    speck = dict(tb.cands[best], size_m=tuple(v * 0.3 for v in tb.cands[best]["size_m"]))   # "large" task: too small
    tb.cands[99] = speck
    before = s.writes
    out = tb.call("inspect", {"candidate_id": 99})
    assert not out["ok"] and "larger" in out["error"] and out["next"][0] == f"inspect(candidate_id={best})"
    assert s.writes == before                          # the judgement uses the survey: no action spent
    gap = dict(tb.cands[best], aspect=10.0)           # the task describes a particle, not a line
    tb.cands[98] = gap
    out = tb.call("inspect", {"candidate_id": 98})
    assert not out["ok"] and "elongated" in out["error"]
    tb.cands[97] = dict(tb.cands[best], repeats=50)
    assert "pattern" in tb.call("inspect", {"candidate_id": 97})["error"]
    assert tb.call("inspect", {"candidate_id": best})["ok"]


def test_next_steps_are_exact_calls():
    _, tb = box(1)
    assert tb.call("read_task")["next"] == ["prepare()"]
    tb.call("prepare")
    r = tb.call("survey")
    assert r["next"] == [f"inspect(candidate_id={r['suggested']})"]
    i = tb.call("inspect", {"candidate_id": r["suggested"]})
    assert i["next"] == [f"submit(candidate_id={r['suggested']})"]
    assert "no measure" in i["message"]


# ---------------------------------------------------------------- errors come back as results
def test_unsafe_move_and_bad_arguments_become_results(monkeypatch):
    s, tb = box()

    def boom(scope):
        raise UnsafeMove("wd below the floor")
    monkeypatch.setattr(hunt, "prepare", boom)
    r = tb.call("prepare")
    assert r["ok"] is False and "safety" in r["error"]
    assert not tb.call("nonsense")["ok"]
    assert not tb.call("inspect", {"candidate_id": "abc"})["ok"]
    assert not tb.call("inspect", {"candidate_id": 1, "wd": 0.001})["ok"]       # no raw controls
    assert not tb.call("measure", {"kind": "taper"})["ok"]
    assert not tb.call("give_up_reason", {})["ok"]
    assert tb.call("inspect", {"candidate_id": "3"})["error"].startswith("survey")      # "3" is accepted as 3
    assert tb.call("status", "not json")["ok"] is False


def test_there_is_no_raw_control_tool():
    _, tb = box()
    names = set(tb.tool_names())
    assert names == {"read_task", "prepare", "survey", "inspect", "measure", "status", "submit", "give_up_reason"}
    for sch in tb.schemas():
        assert not {"wd", "tilt", "control", "value"} & set(sch["function"]["parameters"]["properties"])


def test_tool_schemas_are_json_schema():
    _, tb = box()
    for sch in tb.schemas():
        assert sch["type"] == "function"
        f = sch["function"]
        assert f["name"] and f["description"]
        p = f["parameters"]
        assert p["type"] == "object" and isinstance(p["properties"], dict) and set(p["required"]) <= set(p["properties"])
        for spec in p["properties"].values():
            assert spec["type"] in {"integer", "string", "number", "boolean"}
        json.dumps(sch)
        try:
            import jsonschema
        except ImportError:
            continue
        jsonschema.Draft202012Validator.check_schema(p)


def test_a_real_brief_parses_into_the_read_task_text():
    path = pathlib.Path(__file__).parent.parent / "docs/requirements/2026-12-15/challenge-briefs/try-hunt-particle-find.json"
    s, _ = make_fake(0)
    tb = Toolbox(Scope(s), json.loads(path.read_text()))
    r = tb.call("read_task")
    assert r["ok"] and r["answer"] == "locate" and "2 um" in r["tolerance"] and r["submit_enabled"]


# ---------------------------------------------------------------- the loop
def test_loop_survives_malformed_calls_then_finishes():
    s, tb = box()
    script = iter([
        {"content": "I will start.", "tool_calls": []},                                     # prose, no call
        {"content": "", "tool_calls": [{"name": "does_not_exist", "arguments": {}}]},
        {"content": "", "tool_calls": [{"name": None, "arguments": None}]},
        {"content": "", "tool_calls": [{"name": "inspect", "arguments": "{not json"}]},
        {"content": "", "tool_calls": [{"name": "read_task", "arguments": {"x": 1}}]},
        call("read_task"), call("prepare"), call("survey"),
        {"content": "", "tool_calls": [{"name": "inspect", "arguments": {"candidate_id": 1}},
                                       {"name": "give_up_reason", "arguments": {"text": "x"}}]},   # two calls at once
    ])
    state = {}

    def model(messages, tools):
        reply = next(script)
        if reply["tool_calls"] and reply["tool_calls"][0]["name"] == "inspect" and "first" not in state:
            state["first"] = True
        return reply
    # after the scripted part, finish with the rule-based model, which reads the same messages
    rule = ScriptedModel()

    def both(messages, tools):
        try:
            return model(messages, tools)
        except StopIteration:
            return rule(messages, tools)
    r = run(tb, both, PROMPT, 40)
    assert r["completed"] and r["gave_up"] is None, r
    assert r["errors"] >= 5


def test_loop_stops_at_the_step_limit():
    _, tb = box()
    r = run(tb, lambda m, t: call("status"), PROMPT, 5)
    assert r["steps"] == 5 and r["stopped"] == "step limit" and not r["completed"] and r["errors"] == 0


def test_loop_stops_after_too_many_consecutive_errors():
    _, tb = box()
    r = run(tb, lambda m, t: call("inspect", candidate_id=1), PROMPT, 50, max_errors=4)
    assert r["stopped"] == "too many consecutive errors" and r["steps"] == 4 and not r["completed"]


def test_loop_reports_a_dead_model_without_raising():
    _, tb = box()

    def dead(messages, tools):
        raise ConnectionError("no server")
    r = run(tb, dead, PROMPT, 5)
    assert r["stopped"].startswith("model error") and not r["completed"]


def test_ollama_model_parses_tool_calls():
    import httpx

    from semhunt.agent.ollama import OllamaModel

    def handler(request):
        body = json.loads(request.content)
        assert body["model"] == "gemma4:e4b" and body["think"] is False and body["options"]["temperature"] == 0
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "read_task", "arguments": {}}}]}})
    m = OllamaModel()
    m.client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://x")
    assert m([{"role": "user", "content": "hi"}], []) == {"content": "", "tool_calls": [
        {"name": "read_task", "arguments": {}}]}


# ---------------------------------------------------------------- "large" and the stop rule
def _fake_cand(size_um, aspect=1.0, rank=1.0, linked=False, repeats=1):
    from types import SimpleNamespace
    return {"size_m": (size_um * 1e-6, size_um * 1e-6 / aspect), "aspect": aspect, "repeats": repeats,
            "rank": rank, "linked": linked, "cand": SimpleNamespace(size_px=(20, 20))}


def test_large_is_compared_only_with_plausible_candidates():
    s, tb = box()
    tb.words = {"large": True, "small": False, "elongated": False, "compact": True}
    tb.cands = {1: _fake_cand(7, rank=1.0), 2: _fake_cand(2.5, rank=0.9)}
    assert not tb._fit(2)[0]                                    # dust-sized, and 1 is a plausible, larger candidate
    tb.cands[2] = _fake_cand(5, rank=0.9)
    assert tb._fit(2)[0]                                        # above dust size: "large" is not a reason to refuse
    tb.cands[2] = _fake_cand(2.5, rank=0.9)
    tb.tried = {1}                                              # 1 failed its inspect: no longer a reason
    assert tb._fit(2)[0]
    tb.tried = set()
    tb.cands[1]["linked"] = True                                # part of the layout, not a target
    assert tb._fit(2)[0]
    tb.cands[1].update(linked=False, rank=0.1)                  # ranked far below: not a plausible target
    assert tb._fit(2)[0]
    tb.cands[1].update(rank=1.0, repeats=5)                     # a pattern
    assert tb._fit(2)[0]


def _failing_toolbox(monkeypatch, decoys=8):
    s, tb = box(1, decoys=decoys)
    ready(tb, inspect=False)
    def nothing(cand):
        return {"ok": False, "error": "no matching object at this position; the candidate may be noise",
                "next": ["inspect another candidate", "give_up_reason"]}
    monkeypatch.setattr(tb, "_zoom_and_centre", nothing)
    return s, tb


def test_failed_inspect_names_the_next_untried_candidate_and_never_repeats(monkeypatch):
    s, tb = _failing_toolbox(monkeypatch)
    first = tb._choices()[0]
    r = tb.call("inspect", {"candidate_id": first})
    assert not r["ok"] and r["rejected"] and tb.counts["errors"] == 0
    nxt = tb._choices()[0]
    assert nxt != first and r["next"] == [f"inspect(candidate_id={nxt})"]
    before = (dict(s.c), tb.scope.writes)
    again = tb.call("inspect", {"candidate_id": first})          # refused cheaply: the stage does not move
    assert not again["ok"] and not again.get("rejected") and (dict(s.c), tb.scope.writes) == before
    assert names(again)[0] == "inspect"


def test_inspections_are_bounded_by_the_toolbox_not_by_the_error_counter(monkeypatch):
    from semhunt.agent.tools import MAX_FAILED
    s, tb = _failing_toolbox(monkeypatch)
    r = tb.call("inspect", {"candidate_id": tb._choices()[0]})
    assert r["rejected"] and tb.counts["errors"] == 0 and r["next"][0].startswith("inspect(")
    tb.failed = MAX_FAILED - 1                                   # the next failure is the last one allowed
    r = tb.call("inspect", {"candidate_id": tb._choices()[0]})
    assert r["rejected"] and r["next"] == ["give_up_reason(text=<the reason>)"] and tb.counts["errors"] == 0
    late = tb.call("inspect", {"candidate_id": tb._untried()[0]})
    assert not late["ok"] and names(late) == ["give_up_reason"]
    while tb._choices():                                         # (cannot happen) nothing is offered any more
        raise AssertionError("choices must be empty after the bound")


def test_exhausted_candidate_list_gives_the_give_up_hint(monkeypatch):
    s, tb = _failing_toolbox(monkeypatch)
    while tb._choices():
        r = tb.call("inspect", {"candidate_id": tb._choices()[0]})
        assert r["rejected"]
    assert names(r) == ["give_up_reason"] and tb.counts["errors"] == 0


def test_loop_survives_many_expected_rejections(monkeypatch):
    s, tb = _failing_toolbox(monkeypatch)
    tb.prepared = tb.surveyed = True
    seen = []

    def model(messages, tools):
        last = json.loads(messages[-1]["content"]) if messages[-1]["role"] == "tool" else {}
        if not last.get("next"):
            return call("status")
        step = last["next"][0]
        name, _, rest = step.partition("(")
        if name == "give_up_reason":
            return call("give_up_reason", text="nothing fits")
        seen.append(step)
        return call("inspect", candidate_id=int(rest.split("=")[1].rstrip(")")))
    r = run(tb, model, PROMPT, max_steps=40, max_errors=3)          # 3 consecutive errors would have stopped the old loop
    assert r["stopped"] == "gave up" and len(seen) >= 4 and r["errors"] == 0


def test_loop_still_stops_on_repeated_refused_calls():
    s, tb = box()
    r = run(tb, lambda m, t: call("survey"), PROMPT, max_steps=20, max_errors=4)       # survey before prepare
    assert r["stopped"] == "too many consecutive errors"
