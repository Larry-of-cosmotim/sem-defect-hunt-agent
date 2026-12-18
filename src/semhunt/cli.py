"""Command line. Nothing here starts a scored run."""
import argparse
import getpass
import json
from pathlib import Path

from semtwin import Client, TwinError

from . import brief, hunt, pilot, tune
from .client import ENV_FILE, from_env, register, save_env
from .runlog import RunLog
from .scope import Scope

URL = "https://virtual-sem-hackathon.bracara-photonics.com"


def register_cmd(_):
    """Register this team once; the key goes to .env and is not shown."""
    team = input("Team name (letters, digits, - and _): ").strip()
    operator = input("Operator name (e.g. agent1): ").strip()
    invite = getpass.getpass("Invite code (hidden): ").strip()
    try:
        register(URL, team, operator, invite)
    except TwinError as e:
        raise SystemExit(f"Not registered: {e.code}: {e.detail}") from None
    print(f"Registered. Key and team code saved in {ENV_FILE}. Back them up in a password manager.")


def set_key_cmd(_):
    """Store a key you already have in .env; nothing is echoed or printed."""
    if ENV_FILE.exists() and input(f"{ENV_FILE} exists. Replace it? [y/N] ").strip().lower() != "y":
        raise SystemExit("Left .env unchanged.")
    key = getpass.getpass("API key (hidden): ").strip()
    if not key:
        raise SystemExit("No key entered; nothing saved.")
    team_code = getpass.getpass("Team code (hidden, Enter to skip): ").strip()
    save_env(URL, key, team_code)
    print(f"Saved to {ENV_FILE} (owner-only). Run `semhunt check` to test it.")


def check(_):
    """Confirm the saved key works, without showing it."""
    try:
        me = from_env().me()
    except TwinError as e:
        raise SystemExit(f"Key rejected: {e.code}: {e.detail}") from None
    safe = {k: v for k, v in me.items() if not any(w in k.lower() for w in ("key", "token", "code", "secret"))} \
        if isinstance(me, dict) else str(type(me))
    print("Key works.", json.dumps(safe, indent=2, default=str))


def briefs(_):
    """Save the full public description of every challenge (read-only)."""
    c, out = from_env(), Path("briefs")
    out.mkdir(exist_ok=True)
    for ch in c.challenges():
        d = c.challenge(ch["id"])
        (out / f"{ch['id']}.json").write_text(json.dumps(d, indent=2))
        print(f"\n## {d['id']} [{d['status']}] {d['title']} ({d['answer']}, {d['specimen']})\n{d['brief']}")
        print(f"budget {d['budget']}  timing {d.get('timing')}  t_ref {d['scoring'].get('t_ref')}")


def sandbox(a):
    """Open a sandbox, focus, save frames, close it."""
    c = from_env()
    s = c.session(a.specimen, a.seed)
    try:
        log = RunLog(f"sandbox-{a.specimen}-{a.seed}")
        scope = Scope(s, log)
        (log.dir / "schema.json").write_text(json.dumps(s.schema(), indent=2))
        scope.grab()
        print("focus, contrast:", tune.focus(scope))
        scope.grab()
        print("saved", log.dir)
    finally:
        s.close()


def approach(a):
    """Sandbox only: level, height scan, staged approach; report the cost and the gain."""
    import time
    c = from_env()
    s = c.session(a.specimen, a.seed)
    try:
        log = RunLog(f"approach-{a.specimen}-{a.seed}")
        scope = Scope(s, log)
        probe = lambda: {k: v for k, v in scope.wait(0.05)["panel"].items() if "robe" in v or "epth" in v}
        t0, sim0 = time.time(), scope.ro["t"]
        print("start: wd", scope.c["wd"], "wdMin", scope.ro.get("wdMin"), "tilt", scope.c.get("tilt"))
        pilot.level(scope)
        print("panel before:", probe())
        if a.quick:
            print("result:", pilot.quick_approach(scope, gap=a.gap))
        else:
            spots = pilot.height_scan(scope)
            for p in spots:
                print(f"  spot x={p.x * 1e6:7.1f} um y={p.y * 1e6:7.1f} um gap={p.gap * 1e3:.4f} mm "
                      f"contrast={p.contrast:.2f} ok={p.ok}")
            print(f"height scan: {scope.writes} writes, {time.time() - t0:.0f} s wall")
            print("result:", pilot.approach(scope, spots, min_gap=a.gap))
        print(f"total: {scope.writes} writes, {time.time() - t0:.0f} s wall, {scope.ro['t'] - sim0:.1f} s instrument")
        print("panel after:", probe())
        tune.focus(scope, centre=scope.c["focus"], steps=(80e-6, 15e-6))
        scope.grab(mag=a.mag)
        print("touchAlarm", scope.ro.get("touchAlarm"), "stage", scope.ro["stage"], "saved", log.dir)
    finally:
        s.close()


def collect(a):
    """Practice only: start (or continue) a practice challenge and save survey frames. No answer is sent."""
    if not a.challenge.startswith("try-"):
        raise SystemExit("collect only runs practice challenges (ids that start with try-)")
    c = from_env()
    d = c.challenge(a.challenge)
    spec = brief.parse(d)
    if spec.scored:
        raise SystemExit("this challenge is scored; collect does not start scored runs")
    s = _open(c, a.challenge, a.restart)
    log = RunLog(f"collect-{a.challenge}")
    (log.dir / "brief.json").write_text(json.dumps(d, indent=2))
    scope = Scope(s, log)
    (log.dir / "schema.json").write_text(json.dumps(s.schema(), indent=2))
    try:
        print(json.dumps(hunt.collect(scope), indent=2, default=str))
    finally:
        print("frames saved in", log.dir)
        print("slot:", _release(s, a.challenge, spec.answer_type))


def _open(c, challenge, restart):
    """Start a practice run; with ``restart`` a new sample, falling back to a plain start for a challenge that was
    never started (the server answers 409 to a restart then)."""
    def go():
        if not restart:
            return c.start(challenge)
        try:
            return c.restart(challenge)
        except Exception as e:
            if "not started" not in str(e):
                raise
            return c.start(challenge)
    try:
        return go()
    except Exception as e:
        if "429" not in str(e):
            raise
        print("slots:", _sweep(c))            # both slots held: clear stale practice runs, then one more try
        return go()


def _sweep(c):
    """Free session slots held by practice runs. A run whose time budget is spent stays listed, and keeps its slot,
    until something touches it (seen live 2026-12-16: two frames-only runs blocked every start for 45 minutes). Each
    listed practice run gets `_release`; a scored run is never touched."""
    out = []
    for s in c.sessions():
        ch = getattr(s, "challenge", None) or ""
        if not ch.startswith("try-"):
            out.append(f"{ch or 'sandbox'}: left alone")
            continue
        try:
            kind = brief.parse(c.challenge(ch)).answer_type
        except Exception:
            kind = "locate"
        out.append(f"{ch}: {_release(s, ch, kind)}")
    return "; ".join(out) or "no sessions listed"


def _release(s, challenge, answer_type):
    """Practice only: end a run that is still open, so that it does not hold one of the two session slots for the
    rest of its 20 minutes. A challenge run cannot be closed and give-up may lock the task, so the remaining practice
    attempts are spent on a dummy answer (practice scores 0, no attempt penalty, restart allowed). Never for a scored
    run. Returns a short text for the log."""
    if not challenge.startswith("try-"):
        return "scored run: left as it is"
    answer = {"value": 0.0} if answer_type == "measure" else {} if answer_type == "align" else {"x": 0.0, "y": 0.0}
    try:
        for _ in range(3):
            v = s.submit(**answer)
            if v.get("status") != "open" or not v.get("attempts_left"):
                return f"released ({v.get('status')})"
        return "still open after 3 dummy answers"
    except Exception as e:                    # already over (solved, failed, out of budget): nothing holds the slot
        return f"already closed ({str(e)[:60]})"


def agent_cmd(a):
    """Practice only: let a model drive the tools from start to a submitted answer (practice answers score 0)."""
    from .agent import Toolbox, run
    from .agent.ollama import OllamaModel
    from .agent.scripted import ScriptedModel
    if not a.challenge.startswith("try-"):
        raise SystemExit("agent only runs practice challenges (ids that start with try-); scored runs need the operator's go")
    c = from_env()
    d = c.challenge(a.challenge)
    if brief.parse(d).scored:
        raise SystemExit("this challenge is scored; not started")
    s = _open(c, a.challenge, a.restart)
    log = RunLog(f"agent-{a.challenge}")
    (log.dir / "brief.json").write_text(json.dumps(d, indent=2))
    tb = Toolbox(Scope(s, log), d, log, allow_scored=False, use_dino=a.dino)
    model = ScriptedModel() if a.scripted else OllamaModel(a.model)
    prompt = (Path(__file__).resolve().parents[2] / "prompts" / "agent.md").read_text()
    try:
        r = run(tb, model, prompt, a.max_steps)
        (log.dir / "result.json").write_text(json.dumps(r, indent=2, default=str))
        print(json.dumps(r, indent=2, default=str))
    finally:
        if not getattr(tb, "alarm", False) and not tb.scope.ro.get("touchAlarm"):
            print("slot:", _release(s, a.challenge, brief.parse(d).answer_type))
        print("log:", log.dir)


def main():
    p = argparse.ArgumentParser(prog="semhunt")
    sub = p.add_subparsers(required=True)
    sub.add_parser("info", help="server info, no key").set_defaults(
        fn=lambda _: print(json.dumps(Client.info(URL), indent=2)))
    sub.add_parser("register", help="register the team (asks for the invite code)").set_defaults(fn=register_cmd)
    sub.add_parser("set-key", help="save an existing API key to .env (hidden input)").set_defaults(fn=set_key_cmd)
    sub.add_parser("check", help="test the saved key").set_defaults(fn=check)
    sub.add_parser("briefs", help="save all challenge descriptions").set_defaults(fn=briefs)
    q = sub.add_parser("sandbox", help="practice session smoke test")
    q.add_argument("--specimen", default="mems")
    q.add_argument("--seed", type=int, default=7)
    q.set_defaults(fn=sandbox)
    q = sub.add_parser("approach", help="sandbox test of the safe approach to the sample")
    q.add_argument("--specimen", default="mems")
    q.add_argument("--seed", type=int, default=7)
    q.add_argument("--gap", type=float, default=None, help="final gap [m]; default: instrument minimum + 3 mm")
    q.add_argument("--mag", type=float, default=2000)
    q.add_argument("--quick", action="store_true", help="one estimate, one move, one refocus")
    q.set_defaults(fn=approach)
    q = sub.add_parser("collect", help="practice only: save survey frames of a try-* challenge, no answer")
    q.add_argument("challenge")
    q.add_argument("--restart", action="store_true", help="new sample (the challenge must have been started before)")
    q.set_defaults(fn=collect)
    q = sub.add_parser("agent", help="practice only: a model drives the tools to a submitted answer")
    q.add_argument("challenge")
    q.add_argument("--restart", action="store_true", help="new sample (the challenge must have been started before)")
    q.add_argument("--model", default="gemma4:e4b", help="local Ollama model")
    q.add_argument("--scripted", action="store_true", help="rule-based baseline instead of a model")
    q.add_argument("--dino", action="store_true", help="use DINOv2 in the scout")
    q.add_argument("--max-steps", type=int, default=30)
    q.set_defaults(fn=agent_cmd)
    a = p.parse_args()
    a.fn(a)
