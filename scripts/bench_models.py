"""Matched comparison of step-choosing models on the offline fake microscope: same seeds, samples, prompt and tools.
Never contacts the microscope server. The Claude models use the CLI's subscription login.

    HF_HUB_OFFLINE=1 uv run --extra vision python scripts/bench_models.py --seeds 5 --out /tmp/bench.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_agent_fake import ROOT, PhantomToolbox  # noqa: E402

from semhunt import Scope  # noqa: E402
from semhunt.agent import Toolbox, run  # noqa: E402
from semhunt.agent.claude_cli import ClaudeCliModel  # noqa: E402
from semhunt.agent.fake_task import make_fake  # noqa: E402
from semhunt.agent.ollama import OllamaModel  # noqa: E402
from semhunt.agent.scripted import ScriptedModel  # noqa: E402

CASES = {"locate": dict(kind="locate"), "measure": dict(kind="measure"),
         "phantom": dict(kind="locate", decoys=6, phantom=True),             # the suggested candidate is not there
         "no-hint": dict(kind="locate", decoys=6, suggest=False)}            # unranked list, the model must choose


class Timed:
    def __init__(self, model):
        self.model, self.vision, self.seconds, self.calls = model, False, 0.0, []

    def __call__(self, messages, tools):
        t = time.monotonic()
        try:
            r = self.model(messages, tools)
        finally:
            self.seconds += time.monotonic() - t
        self.calls += [c["name"] + json.dumps(c["arguments"], sort_keys=True) for c in r["tool_calls"][:1]] or ["-"]
        return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--models", nargs="+", default=["scripted", "gemma4:e4b", "claude-haiku-5-5"])
    ap.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    ap.add_argument("--out", default="/tmp/bench_models.json")
    a = ap.parse_args()
    prompt, rows = (ROOT / "prompts" / "agent.md").read_text(), []
    for case in a.cases:
        o = CASES[case]
        for seed in range(a.seeds):
            for name in a.models:
                s, brief = make_fake(seed, o["kind"], decoys=o.get("decoys", 0))
                tb = (PhantomToolbox if o.get("phantom") else Toolbox)(Scope(s), brief, suggest=o.get("suggest", True))
                m = Timed(ScriptedModel() if name == "scripted" else ClaudeCliModel(name) if name.startswith("claude")
                          else OllamaModel(name))
                r = run(tb, m, prompt, 30)
                rows.append(dict(case=case, seed=seed, model=name, correct=bool((r["verdict"] or {}).get("correct")),
                                 answered=r["submitted"] is not None, stopped=r["stopped"], steps=r["steps"], errors=r["errors"],
                                 writes=tb.scope.writes, model_s=round(m.seconds, 1), calls=m.calls))
                print({k: v for k, v in rows[-1].items() if k != "calls"}, flush=True)
                Path(a.out).write_text(json.dumps(rows, indent=1))
    print("\ncase | model | correct | wrong answers | no answer | steps | errors | writes | model s per run")
    for case in [*a.cases, "ALL"]:
        for name in a.models:
            q = [r for r in rows if r["model"] == name and case in (r["case"], "ALL")]
            avg = lambda k: sum(r[k] for r in q) / len(q)
            print(f"{case} | {name} | {sum(r['correct'] for r in q)}/{len(q)} | "
                  f"{sum(r['answered'] and not r['correct'] for r in q)} | {sum(not r['answered'] for r in q)} | "
                  f"{avg('steps'):.1f} | {avg('errors'):.1f} | {avg('writes'):.0f} | {avg('model_s'):.1f}")


if __name__ == "__main__":
    main()
