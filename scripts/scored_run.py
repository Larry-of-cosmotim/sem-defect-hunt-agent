"""Single-shot SEM agent runner. See docs/SCORED_RUNS.md."""
import argparse
import json
import math
import re
import signal
import subprocess
import time
from unittest.mock import patch
from pathlib import Path

from semtwin import Client
from semhunt import Scope, brief, cli
from semhunt.agent import Toolbox, run
from semhunt.agent.ollama import OllamaModel
from semhunt.cli import _release
from semhunt.client import from_env
from semhunt.runlog import RunLog

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
GO = ROOT / "docs/SCORED_GO.json"
LIMIT = {"time": 600, "actions": 150, "attempts": 1, "dose": None}
CUTOFF = 570


class Stop(BaseException):
    """Safety stops must cross the agent's recoverable Exception handlers."""


def require(label, ok):
    print(f"{label}: {'OK' if ok else 'REFUSED'}", flush=True)
    if not ok:
        raise SystemExit(2)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def git_ok(*args):
    return subprocess.run(["git", *args], cwd=ROOT).returncode == 0


def agent_defaults():
    # cli.main builds and dispatches its parser inline. Capture args instead of running agent_cmd.
    with patch("sys.argv", ["semhunt", "agent", "try-defaults"]), patch.object(cli, "agent_cmd") as capture:
        cli.main()
    return capture.call_args.args[0]


def scored_brief(d, task):
    return (d["id"] == task and brief.parse(d).scored and d["budget"] == LIMIT
            and d["restart"] is False and d["timing"] == "wall"
            and not d["scoring"]["custom"] and d["scoring"]["dose_ref"] is None
            and d["scoring"]["base"] == 1000 and d["scoring"]["t_ref"] == 900)


def prior(task):
    return any(p.is_dir() and task in p.name.replace("try-" + task, "")
               for p in RUNS.rglob("*"))


def authorize(task, confirm):
    record = json.loads(GO.read_text()).get(task)
    require("operator go", isinstance(record, dict) and record.get("go_by") == "operator"
            and isinstance(record.get("go_at"), str) and record["go_at"].strip())
    commit = record.get("commit")
    require("validated commit exists", isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit)
            and git_ok("cat-file", "-e", commit + "^{commit}"))
    require("code identical to validated commit",
            git_ok("diff", "--quiet", commit, "HEAD", "--", "src/", "prompts/"))
    require("runner committed", git_ok("cat-file", "-e", "HEAD:scripts/scored_run.py"))
    require("clean code", not git("status", "--porcelain", "--untracked-files=all",
                                  "--", "src/", "scripts/", "prompts/"))
    require("confirmation", confirm == task)
    require("no prior scored folder", not prior(task))


def connect():
    c = from_env()
    patient = c.request

    def request(method, path, **kw):
        # Bypass PatientClient's retry loop only for irreversible operations.
        if path.endswith(("/start", "/restart", "/submit")):
            return Client.request(c, method, path, **kw)
        return patient(method, path, **kw)

    c.request = request
    return c


class Guard:
    def __init__(self):
        self.origin = time.monotonic()
        self.writes = self.attempts = 0
        self.alarm = False
        self.verdict = self.end = None
        self.session = None

    def seconds(self):
        return self.end if self.end is not None else time.monotonic() - self.origin

    def timeout(self, *_):
        raise Stop("time margin")

    def call(self, name, *args, **kw):
        if self.alarm or self.attempts:
            raise Stop("instrument stopped")
        if self.seconds() >= CUTOFF:
            self.timeout()
        if name in ("set", "act", "submit"):
            # Leave one action unused and reserve one for the answer.
            if self.writes >= (149 if name == "submit" else 148):
                raise Stop("action margin")
            self.writes += 1
        if name == "submit":
            self.attempts = 1
        try:
            result = getattr(self.session, name)(*args, **kw)
        except Exception as exc:
            raise Stop(f"{name} failed: {type(exc).__name__}") from exc
        if isinstance(result, dict):
            if result.get("touchAlarm") or (result.get("readouts") or {}).get("touchAlarm"):
                self.alarm = True
                raise Stop("touch alarm")
            usage = result.get("run") or {}
            self.writes = max(self.writes, usage.get("actions_used", 0))
            if usage.get("attempts_used", 0) and name != "submit":
                raise Stop("prior attempt")
            used = usage.get("time_used")
            if isinstance(used, (int, float)) and used >= 0:
                # The server's count is the one that scores and expires. It leaves out waiting for the engine page, so it
                # can run far behind our clock (87 s against 506 s live, 2026-12-16); between replies we add our own time.
                self.origin = time.monotonic() - used
                if used >= CUTOFF:
                    self.timeout()
                signal.setitimer(signal.ITIMER_REAL, CUTOFF - used)
        if name == "submit":
            self.verdict, self.end = result, self.seconds()
        return result

    def __getattr__(self, name):
        if name == "challenge":
            return self.session.challenge
        if name in ("state", "schema", "set", "act", "wait", "readouts", "image", "submit"):
            return lambda *args, **kw: self.call(name, *args, **kw)
        raise AttributeError(name)


def report(g, twin, scored, reason):
    t, v = g.seconds(), g.verdict or {}
    passed = (g.attempts == 1 and v.get("correct") is True and not g.alarm
              and g.writes <= 150 and t <= 600)
    s = twin["scoring"]
    q = v.get("q")
    factor = s["base"] * math.exp(-t / s["t_ref"])
    score = 0 if not passed else None if q is None else factor * q
    if g.attempts and g.verdict is None:
        score = None  # lost reply; server may have accepted it
    if scored:
        score = v.get("score", None if g.attempts else 0)
    return dict(verdict=g.verdict, stopped=reason, passed=passed, attempts=g.attempts,
                writes=g.writes, seconds=t, actions_left=150-g.writes, seconds_left=600-t,
                score=score, formula=s["formula"], inputs=dict(s, q=q, t=t, alarms=int(g.alarm),
                attempt=g.attempts, charge=None), estimated_range_at_t=(
                    [factor/2, factor] if passed and not scored and q is None else None))


def execute(c, task, restart, scored, d, twin, log, model, prompt, max_steps):
    g = Guard()
    reason = None
    old = signal.signal(signal.SIGALRM, g.timeout)
    try:
        signal.setitimer(signal.ITIMER_REAL, CUTOFF)
        if restart and not scored:
            try:
                session = c.restart(task)
            except Exception as exc:
                if "not started" not in str(exc):
                    raise
                session = c.start(task)
        else:
            session = c.start(task)
        ch = session.challenge
        if (ch.get("id") if isinstance(ch, dict) else ch) != task:
            raise Stop("unexpected session")
        g.session = session
        tb = Toolbox(Scope(g, log), d, log, allow_scored=scored)
        result = run(tb, model, prompt, max_steps)
        reason = result["stopped"]
        (log.dir / "result.json").write_text(json.dumps(result, indent=2, default=str))
    except (Stop, Exception, KeyboardInterrupt, SystemExit) as exc:
        reason = str(exc) if isinstance(exc, Stop) else type(exc).__name__
        print("STOP:", reason, "No retry.")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    out = report(g, twin, scored, reason)
    mode = "scored" if scored else "rehearsal"
    line = f"{mode}: {'PASS' if out['passed'] else 'FAIL'} {task} {log.dir}"
    out["summary"] = line
    filename = "scored_result.json" if scored else "scored_rehearsal.json"
    try:
        data = json.dumps(out, indent=2)
        (log.dir / filename).write_text(data + "\n")
        print(data)
        print(line)
    finally:
        if not scored and task.startswith("try-hunt-") and g.session is not None and not g.alarm:
            print("slot:", _release(g.session, task, brief.parse(d).answer_type))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    modes = parser.add_subparsers(dest="mode", required=True)
    practice = modes.add_parser("rehearse")
    practice.add_argument("task")
    practice.add_argument("--restart", action="store_true")
    real = modes.add_parser("scored", allow_abbrev=False)
    real.add_argument("task")
    real.add_argument("--confirm")
    a = parser.parse_args(argv)
    task, scored = a.task, a.mode == "scored"
    require("task id", re.fullmatch(("hunt-" if scored else "try-hunt-") + "[a-z0-9-]+", task))
    key = task.removeprefix("try-")
    path = ROOT / "briefs" / (key + ".json")
    require("local twin", path.is_file())
    twin = json.loads(path.read_text())
    require("scored brief", scored_brief(twin, key))
    if scored:
        authorize(task, a.confirm)
    c = connect()
    if scored:
        sessions = [(x.id, x.challenge) for x in c.sessions()]
        print("sessions:", sessions)
        require("zero sessions", not sessions)
    live = c.challenge(task)
    if scored:
        require("live scored, unstarted", scored_brief(live, task) and live.get("tries") == 0
                and live.get("status") == "available" and live.get("attempts_left") == 1
                and live["scoring"] == twin["scoring"])
        require("live brief and answer match local twin",
                live["brief"] == twin["brief"] and live["answer"] == twin["answer"])
        d = live
    else:
        require("live practice", live["id"] == task and not brief.parse(live).scored
                and live["scoring"]["formula"] == "0" and live["timing"] == "wall"
                and live["answer"] == twin["answer"])
        # Rehearse the scored text and budget while retaining the live practice identity.
        d = dict(live, brief=twin["brief"], budget=twin["budget"], restart=False)
    prompt = (ROOT / "prompts/agent.md").read_text()
    defaults = agent_defaults()
    model = OllamaModel(defaults.model)
    root = RUNS
    if scored:
        root = RUNS / ("scored-" + task)
        root.mkdir(parents=True, exist_ok=False)  # permanent, even on lost start reply
    log = RunLog("agent-" + task, root)
    (log.dir / "brief.json").write_text(json.dumps(d, indent=2))
    return execute(c, task, getattr(a, "restart", False), scored, d, twin, log, model, prompt, defaults.max_steps)


if __name__ == "__main__":
    raise SystemExit(0 if main()["passed"] else 1)
