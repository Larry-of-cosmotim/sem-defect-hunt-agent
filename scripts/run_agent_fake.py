"""Run the local Ollama model against the offline fake microscope. Contacts only http://localhost:11434.

    uv run --extra vision python scripts/run_agent_fake.py [--seeds 5] [--kind locate] [--model gemma4:e4b]
"""
import argparse
import math
import time
from pathlib import Path

from semhunt import Scope
from semhunt.agent import Toolbox, run
from semhunt.agent.fake_task import make_fake
from semhunt.agent.ollama import OllamaModel
from semhunt.agent.scripted import ScriptedModel
from semhunt.runlog import RunLog

ROOT = Path(__file__).resolve().parent.parent


class PhantomToolbox(Toolbox):
    """Stress test: the survey list starts with a candidate that is not there (bare substrate, 80 um from the
    best one), so the first inspect fails and the model has to recover by trying another."""

    def _survey(self):
        out = super()._survey()
        if out.get("ok") and out.get("candidates"):
            best = max(self.cands.values(), key=lambda c: c["rank"])
            ghost = dict(best, x=best["x"] + 80e-6, y=best["y"] + 80e-6)
            worst = min(self.cands, key=lambda i: self.cands[i]["rank"])
            kept = [c for i, c in self.cands.items() if i != worst]
            self.cands = {i: c for i, c in enumerate([ghost] + kept[:self.max_list - 1], 1)}
            if self.suggest:                    # the ghost is what the tools suggest
                out["suggested"] = 1
            out["candidates"] = self._rows()
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--kind", default="locate", choices=["locate", "measure"])
    ap.add_argument("--model", default="gemma4:e4b")
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--prompt", default=str(ROOT / "prompts" / "agent.md"))
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--decoys", type=int, default=0, help="dust specks added to the fake sample")
    ap.add_argument("--no-suggest", action="store_true", help="unranked list, no suggested id (hard mode)")
    ap.add_argument("--phantom", action="store_true", help="first listed candidate is a phantom (recovery test)")
    ap.add_argument("--dino", action="store_true", help="use DINOv2 in the scout (slower)")
    ap.add_argument("--vision", action="store_true", help="send crops/sheets of candidates to the model")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--scripted", action="store_true", help="no model: the rule-based baseline")
    ap.add_argument("--log-root", default=str(ROOT / "runs"))
    a = ap.parse_args()
    prompt = Path(a.prompt).read_text()
    rows = []
    for seed in range(a.first_seed, a.first_seed + a.seeds):
        s, brief = make_fake(seed, a.kind, decoys=a.decoys)
        log = RunLog(f"agent-fake-{a.kind}-{seed}", a.log_root)
        tb = (PhantomToolbox if a.phantom else Toolbox)(Scope(s, log), brief, log, use_dino=a.dino, vision=a.vision, suggest=not a.no_suggest)
        model = ScriptedModel() if a.scripted else OllamaModel(a.model, a.url, think=a.think, vision=a.vision)
        r = run(tb, model, prompt, a.max_steps)
        v = r["verdict"] or {}
        rows.append({**r, "correct": bool(v.get("correct")), "seed": seed})
        print(f"seed {seed}: finished={r['completed']} submitted={r['submitted'] is not None} "
              f"correct={rows[-1]['correct']} steps={r['steps']} tool_calls={r['tool_calls']} "
              f"errors={r['errors']} seconds={r['seconds']} stopped={r['stopped']!r} log={log.dir.name}", flush=True)
    n = len(rows)
    print(f"SUMMARY {a.kind} model={'scripted' if a.scripted else a.model}: runs={n} "
          f"finished={sum(r['completed'] for r in rows)} submitted={sum(r['submitted'] is not None for r in rows)} "
          f"correct={sum(r['correct'] for r in rows)} mean_steps={sum(r['steps'] for r in rows) / n:.1f} "
          f"mean_errors={sum(r['errors'] for r in rows) / n:.1f} mean_seconds={sum(r['seconds'] for r in rows) / n:.1f}")


if __name__ == "__main__":
    main()
