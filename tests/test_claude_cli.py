"""The Claude CLI connector with the subprocess replaced: no process, network or login is used."""
import json
import subprocess
from types import SimpleNamespace

import pytest

from semhunt.agent import claude_cli
from semhunt.agent.claude_cli import ClaudeCliModel

TOOLS = [{"type": "function", "function": {"name": n, "description": n, "parameters": {"type": "object"}}}
         for n in ("read_task", "inspect")]
MESSAGES = [{"role": "system", "content": "SYSTEM PROMPT"}, {"role": "user", "content": "Begin."},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_task", "arguments": {}}}]},
            {"role": "tool", "tool_name": "read_task", "content": '{"ok":true}'}]


def cli(monkeypatch, reply=None, *, stdout=None, stderr="", returncode=0):
    seen = {}

    def fake(argv, **kw):
        seen.update(kw, argv=argv)
        return SimpleNamespace(stdout=json.dumps(reply) if stdout is None else stdout, stderr=stderr,
                               returncode=returncode)
    monkeypatch.setattr(claude_cli.subprocess, "run", fake)
    return seen


def test_parses_the_call_and_sends_the_conversation_without_api_keys(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_TEST"):
        monkeypatch.setenv(k, "dummy")
    seen = cli(monkeypatch, {"structured_output": {"tool": "inspect", "arguments": {"candidate_id": 2}, "note": "n"}})
    m = ClaudeCliModel("some-model")
    assert m(MESSAGES, TOOLS) == {"content": "n", "tool_calls": [{"name": "inspect", "arguments": {"candidate_id": 2}}]}
    assert not {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_TEST"} & set(seen["env"]) and "PATH" in seen["env"]
    argv = seen["argv"]
    assert argv[argv.index("--model")+1] == "some-model" and argv[argv.index("--tools")+1] == ""
    assert json.loads(argv[argv.index("--json-schema")+1])["properties"]["tool"]["enum"] == ["read_task", "inspect"]
    assert "SYSTEM PROMPT" in argv[argv.index("--system-prompt")+1] and "SYSTEM PROMPT" not in seen["input"]
    assert '[you called] [{"tool": "read_task"' in seen["input"] and "[result of read_task]" in seen["input"]
    assert len(m.usage) == 1


def test_prose_is_returned_without_a_call(monkeypatch):
    cli(monkeypatch, {"result": "thinking", "structured_output": None})
    assert ClaudeCliModel()(MESSAGES, TOOLS) == {"content": "thinking", "tool_calls": []}


@pytest.mark.parametrize("kw, text", [
    (dict(stdout="", stderr="not logged in", returncode=1), "not logged in"),
    (dict(reply={"is_error": True, "result": "limit reached"}), "limit reached"),
    (dict(reply=["unexpected"]), "unexpected"),
])
def test_cli_failures_are_short_runtime_errors(monkeypatch, kw, text):
    cli(monkeypatch, **kw)
    with pytest.raises(RuntimeError, match=text):
        ClaudeCliModel()(MESSAGES, TOOLS)


def test_a_timeout_does_not_put_the_prompt_in_the_error(monkeypatch):
    def slow(argv, timeout, **kw):
        raise subprocess.TimeoutExpired(argv, timeout)
    monkeypatch.setattr(claude_cli.subprocess, "run", slow)
    with pytest.raises(RuntimeError, match="timed out after 3 s") as e:
        ClaudeCliModel(timeout=3)(MESSAGES, TOOLS)
    assert "SYSTEM PROMPT" not in str(e.value)
