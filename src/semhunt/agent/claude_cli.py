"""Model callable that uses the Claude Code CLI (subscription login), with the same prompt, messages and tool
descriptions as the local model. No built-in tools, MCP servers or settings: Claude only picks the next step.

One CLI process per step, so each call resends the whole conversation and pays the start-up time.
"""
import json
import os
import subprocess
import tempfile

FORMAT = """

# How to answer
You drive the instrument through the tools below. You cannot run them yourself: name the ONE next tool and its arguments,
and the result comes back in the next message. Use only these tools.

"""


class ClaudeCliModel:
    vision = False

    def __init__(self, model="claude-haiku-5-5", timeout=120.0, command="claude"):
        self.model, self.timeout, self.command = model, timeout, command
        self.usage = []                                # per call: what the CLI reports

    def _schema(self, tools):
        return {"type": "object", "additionalProperties": False, "required": ["tool", "arguments"],
                "properties": {"tool": {"type": "string", "enum": [t["function"]["name"] for t in tools]},
                               "arguments": {"type": "object"}, "note": {"type": "string"}}}

    def _text(self, messages):
        out = []
        for m in messages:
            if m["role"] == "system":
                continue
            if m["role"] == "assistant":
                calls = [c["function"] for c in m.get("tool_calls") or []]
                body = json.dumps([{"tool": c["name"], "arguments": c["arguments"]} for c in calls]) if calls else m["content"]
                out.append(f"[you called] {body}")
            elif m["role"] == "tool":
                out.append(f"[result of {m.get('tool_name')}] {m['content']}")
            else:
                out.append(f"[user] {m['content']}")
        return "\n\n".join(out) + "\n\nGive the next tool call."

    def __call__(self, messages, tools):
        system = "\n".join(m["content"] for m in messages if m["role"] == "system") + FORMAT + json.dumps(
            [t["function"] for t in tools], ensure_ascii=False)
        argv = [self.command, "-p", "--model", self.model, "--output-format", "json", "--tools", "", "--strict-mcp-config",
                "--setting-sources", "", "--no-session-persistence", "--system-prompt", system,
                "--json-schema", json.dumps(self._schema(tools))]
        # The subscription login must be used, never an API key that happens to be in the environment.
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
               and not k.startswith("CLAUDE")}
        with tempfile.TemporaryDirectory() as cwd:     # no project files or CLAUDE.md in reach
            try:
                p = subprocess.run(argv, input=self._text(messages), capture_output=True, text=True,
                                   timeout=self.timeout, cwd=cwd, env=env)
            except subprocess.TimeoutExpired:          # its own message repeats argv, i.e. the whole prompt
                raise RuntimeError(f"claude timed out after {self.timeout:g} s") from None
        try:
            r = json.loads(p.stdout)
        except ValueError:
            raise RuntimeError(f"claude exit {p.returncode}: {(p.stderr or p.stdout)[-300:]}") from None
        if not isinstance(r, dict):
            raise RuntimeError(f"claude: unexpected output {p.stdout[:300]}")
        if r.get("is_error"):
            raise RuntimeError(f"claude: {str(r.get('result'))[:300]}")
        self.usage.append({"ms": r.get("duration_ms"), "api_ms": r.get("duration_api_ms"), "usd": r.get("total_cost_usd"),
                           "models": list(r.get("modelUsage") or {})})
        got = r.get("structured_output")
        if not isinstance(got, dict) or not got.get("tool"):
            return {"content": str(r.get("result") or ""), "tool_calls": []}
        return {"content": got.get("note") or "", "tool_calls": [{"name": got["tool"], "arguments": got.get("arguments") or {}}]}
