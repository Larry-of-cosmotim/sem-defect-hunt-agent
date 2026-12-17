import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from semhunt.agent.fake_task import make_fake
from semhunt.agent.scripted import ScriptedModel, call

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("scored_run", ROOT / "scripts/scored_run.py")
sr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sr)
ID = "hunt-particle-find"
TRY = "try-" + ID
ARGS = ["scored", ID, "--confirm", ID]


def read(task):
    return json.loads((ROOT / "briefs" / (task + ".json")).read_text())


@pytest.fixture
def client(tmp_path, monkeypatch):
    c = Mock()
    c.sessions.return_value = []
    c.challenge.return_value = read(ID)
    monkeypatch.setattr(sr, "connect", lambda: c)
    monkeypatch.setattr(sr, "RUNS", tmp_path)
    monkeypatch.setattr(sr, "GO", tmp_path / "go.json")
    sr.GO.write_text(json.dumps({ID: dict(go_by="operator", go_at="2026-12-16T10:00", commit="a" * 40)}))
    monkeypatch.setattr(sr, "git", lambda *_: "")
    monkeypatch.setattr(sr, "git_ok", Mock(return_value=True))
    monkeypatch.setattr(sr, "OllamaModel", lambda _: ScriptedModel())
    monkeypatch.setattr(sr, "_release", Mock(side_effect=AssertionError("no cleanup")))
    return c


@pytest.mark.parametrize("case", ["id", "brief", "go", "who", "date", "commit", "dirty",
                                  "confirm", "missing", "sessions", "prior", "live", "tries", "restart",
                                  "text", "answer", "unknown", "changed", "untracked"])
def test_refusal(client, monkeypatch, case):
    args = ARGS.copy()
    if case == "id":
        args[1] = TRY
    elif case == "brief":
        monkeypatch.setattr(sr, "scored_brief", lambda *_: False)
    elif case == "go":
        sr.GO.write_text("{}")
    elif case in ("who", "date", "commit"):
        d = json.loads(sr.GO.read_text())
        d[ID][dict(who="go_by", date="go_at", commit="commit")[case]] = ""
        sr.GO.write_text(json.dumps(d))
    elif case in ("unknown", "changed", "untracked"):
        sr.git_ok.side_effect = [True] * ["unknown", "changed", "untracked"].index(case) + [False]
    elif case in ("text", "answer"):
        client.challenge.return_value["brief" if case == "text" else "answer"] = "different"
    elif case == "dirty":
        monkeypatch.setattr(sr, "git", lambda *_: "abc")
    elif case == "confirm":
        args[-1] = TRY
    elif case == "missing":
        args = args[:2]
    elif case == "sessions":
        client.sessions.return_value = [SimpleNamespace(id="1", challenge=None)]
    elif case == "prior":
        (sr.RUNS / ("old-agent-" + ID)).mkdir()
    elif case == "live":
        client.challenge.return_value["scored"] = False
    elif case == "tries":
        client.challenge.return_value["tries"] = 1
    else:
        args.append("--restart")
    with pytest.raises(SystemExit):
        sr.main(args)
    client.start.assert_not_called()
    client.restart.assert_not_called()
    sr._release.assert_not_called()


def test_guard():
    g = sr.Guard()
    g.session = Mock()
    g.session.submit.return_value = {"correct": False}
    g.set(x=1, y=2)
    g.act("beamOn")
    g.wait(12)
    assert g.writes == 2
    g.writes = 148
    with pytest.raises(sr.Stop):
        g.set(x=1)
    g.submit(x=1)
    with pytest.raises(sr.Stop):
        g.submit(x=2)
    assert g.writes == 149
    g.session.submit.assert_called_once()
    h = sr.Guard()
    h.origin -= 571
    with pytest.raises(sr.Stop, match="time"):
        h.act("beamOn")


def test_rehearse(client, monkeypatch):
    s, _ = make_fake(1)
    s.challenge = TRY
    client.challenge.return_value = read(TRY)
    client.restart.return_value = s
    cleanup = Mock()
    monkeypatch.setattr(sr, "_release", cleanup)
    client.challenge.return_value["brief"] = "practice text"
    toolbox = Mock(wraps=sr.Toolbox)
    monkeypatch.setattr(sr, "Toolbox", toolbox)
    out = sr.main(["rehearse", TRY, "--restart"])
    d = toolbox.call_args.args[1]
    assert not toolbox.call_args.kwargs["allow_scored"] and not sr.brief.parse(d).scored
    assert d["budget"] == sr.LIMIT and d["brief"] == read(ID)["brief"]
    assert out["passed"] and out["attempts"] == len(s.answers) == 1
    assert out["estimated_range_at_t"][0] > 0
    assert json.loads(next(sr.RUNS.rglob("scored_rehearsal.json")).read_text()) == out
    cleanup.assert_called_once_with(s, TRY, "locate")
    assert not sr.prior(ID)


@pytest.mark.parametrize("case", ["alarm", "start", "giveup", "lost", "normal"])
def test_scored(client, monkeypatch, case):
    s, _ = make_fake(1)
    s.challenge = ID
    client.start.return_value = s
    if case == "alarm":
        s.state = Mock(return_value={"readouts": {"touchAlarm": True}})
    if case == "start":
        client.start.side_effect = TimeoutError()
    if case == "giveup":
        model = Mock(vision=False, return_value=call("give_up_reason", text="no match"))
        monkeypatch.setattr(sr, "OllamaModel", lambda _: model)
        s.submit = Mock()
    if case == "lost":
        s.submit = Mock(side_effect=TimeoutError())
    out = sr.main(ARGS)
    if case == "giveup":
        s.submit.assert_not_called()
        assert out["stopped"] == "gave up"
    assert out["passed"] == (case == "normal")
    assert out["attempts"] == int(case in ("lost", "normal"))
    if case == "lost":
        s.submit.assert_called_once()
    assert next(sr.RUNS.rglob("scored_result.json")).exists()
    with pytest.raises(SystemExit):
        sr.main(ARGS)
    client.start.assert_called_once_with(ID)
    client.restart.assert_not_called()
    sr._release.assert_not_called()


def test_transport(monkeypatch):
    c = Mock()
    patient = c.request
    raw = Mock(side_effect=TimeoutError())
    monkeypatch.setattr(sr, "from_env", lambda: c)
    monkeypatch.setattr(sr.Client, "request", raw)
    guarded = sr.connect()
    for path in ("/v1/challenges/x/start", "/v1/sessions/x/submit"):
        with pytest.raises(TimeoutError):
            guarded.request("POST", path)
    assert raw.call_count == 2
    patient.assert_not_called()
    guarded.request("GET", "/v1/sessions")
    patient.assert_called_once()


def test_touch_after_wait():
    g = sr.Guard()
    g.session = Mock()
    g.session.wait.return_value = {"readouts": {"touchAlarm": True}}
    with pytest.raises(sr.Stop, match="touch alarm"):
        g.wait(1)
    with pytest.raises(sr.Stop):
        g.submit(x=1)
    g.session.submit.assert_not_called()


def test_prior(client):
    (sr.RUNS / ("20261216-072528-agent-" + TRY)).mkdir()
    assert not sr.prior(ID)
    (sr.RUNS / ("scored-" + ID)).mkdir()
    assert sr.prior(ID)


def test_agent_defaults_and_live_input(client, monkeypatch):
    with monkeypatch.context() as m:
        capture = Mock()
        m.setattr(sys, "argv", ["semhunt", "agent", TRY])
        m.setattr(sr.cli, "agent_cmd", capture)
        sr.cli.main()
    args = capture.call_args.args[0]
    model = Mock()
    loop = Mock(return_value={"stopped": "done"})
    toolbox = Mock(wraps=sr.Toolbox)
    monkeypatch.setattr(sr, "OllamaModel", model)
    monkeypatch.setattr(sr, "run", loop)
    monkeypatch.setattr(sr, "Toolbox", toolbox)
    session, _ = make_fake(1)
    session.challenge = ID
    client.start.return_value = session
    sr.main(ARGS)
    model.assert_called_once_with(args.model)
    assert loop.call_args.args[3] == args.max_steps
    assert toolbox.call_args.args[1] is client.challenge.return_value
    commit = "a" * 40
    assert [c.args for c in sr.git_ok.call_args_list] == [
        ("cat-file", "-e", commit + "^{commit}"),
        ("diff", "--quiet", commit, "HEAD", "--", "src/", "prompts/"),
        ("cat-file", "-e", "HEAD:scripts/scored_run.py"),
    ]
