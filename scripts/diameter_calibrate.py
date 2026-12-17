"""Practice only: which edge definition of a particle's diameter does the server accept? Rule-driven, no language model.

    HF_HUB_OFFLINE=1 uv run --extra vision python scripts/diameter_calibrate.py try-hunt-particle-size --restart

One run: find and inspect the particle, measure it once, then submit up to three different edge definitions, one per
practice attempt, until the server accepts one. Writes diameter_calibration.json and result.json (for
scripts/run_summary.py) to the run folder. The last line printed starts with "calibration:".
"""
import argparse
import json
import math
import time
from statistics import median

from semhunt import Scope, brief as briefmod
from semhunt.agent import Toolbox
from semhunt.agent.tools import REPORTED_DEFINITION
from semhunt.cli import _open, _release
from semhunt.client import from_env
from semhunt.runlog import RunLog

# Which to try first. These three lie furthest apart on the real particle (4.31, 3.73, 4.85 um), so their 4 % windows
# do not overlap; local_half (3.94 um) sits between the first two and is what remains if all three are refused.
ORDER = ("model", "gradient", "foot", "local_half", "centre_half")
ATTEMPTS = 3
INSPECTIONS = 4
DISTINCT = 0.02          # relative: a value closer than this to one already tried tells us next to nothing


class Stop(Exception):
    pass


def next_definition(definitions, tried):
    """The next definition to submit: first in ORDER whose value differs from all those tried, else first untried."""
    left = [k for k in ORDER if k not in tried and definitions.get(k)]
    far = [k for k in left if all(abs(definitions[k] / definitions[t] - 1) > DISTINCT for t in tried)]
    return (far or left or [None])[0]


def still_possible(definitions, submissions, tolerance):
    """Untried definitions that could be the server's, given the verdicts (assuming it uses one of them)."""
    tried = {s["definition"] for s in submissions}
    out = []
    for k, d in definitions.items():
        if k in tried or not d:
            continue
        judged = [s for s in submissions if s.get("correct") is not None]
        if all((abs(s["value_um"] - d) / d <= tolerance) == s["correct"] for s in judged):
            out.append(k)
    return out


def calibration_line(state):
    subs, defs = state["submissions"], state["definitions_um"]

    def one(s):
        verdict = {True: "correct", False: "wrong"}.get(s.get("correct"), "no verdict")
        return f"{s['definition']} {s['value_um']:.3f} {verdict}"
    tried = ", ".join(one(s) for s in subs)
    possible = ", ".join(f"{k} {defs[k]:.3f}" for k in state.get("still_possible", []))
    if state.get("accepted"):
        line = f"calibration: ACCEPTED {state['accepted']} (tried, um: {tried})"
        if possible:
            line += f"; also within tolerance: {possible}"
    elif subs:
        line = f"calibration: NONE accepted (tried, um: {tried})"
        if possible:
            line += f"; not excluded: {possible}"
    else:
        line = "calibration: NONE accepted, nothing submitted"
    if state.get("stopped") not in (None, "submitted"):
        line += f"; stopped: {state['stopped']}"
    return " ".join(line.split())


def alarmed(tb):
    return bool(getattr(tb, "alarm", False) or (tb.scope.ro or {}).get("touchAlarm"))


def call(tb, name, **arguments):
    """One tool call, logged like the agent loop does. A touch alarm stops the run at once."""
    r = tb.call(name, arguments)
    if tb.log:
        tb.log.event("agent_tool", name=name, arguments=arguments, args=arguments, result=r)
    if alarmed(tb) or "touch alarm" in str(r.get("error", "")):
        tb.alarm = True
        raise Stop("touch alarm")
    return r


def inspect_once(tb):
    """Prepare, survey and inspect, switching candidates on rejection."""
    call(tb, "read_task")
    r = call(tb, "prepare")
    if not r.get("ok"):
        r = call(tb, "prepare")
    if not r.get("ok"):
        raise Stop(f"prepare failed: {r.get('error')}")
    r = call(tb, "survey")
    if not r.get("ok"):
        raise Stop(f"survey failed: {r.get('error')}")
    cid, tried = r.get("suggested") or next(iter(tb.cands)), []
    while True:
        tried.append(cid)
        r = call(tb, "inspect", candidate_id=cid)
        if r.get("ok"):
            break
        rest = [i for i in tb.cands if i not in tried]
        if not rest or len(tried) >= INSPECTIONS:
            raise Stop(f"no candidate passed the checks ({len(tried)} inspected): {r.get('error')}")
        cid = rest[0]


def measure_once(tb, state):
    inspect_once(tb)
    r = call(tb, "measure", kind="diameter")           # once; its "problems" do not stop the calibration
    scans = getattr(tb, "_scan_definitions", [])
    state["scan_definitions_um"] = [{k: round(v * 1e6, 3) if math.isfinite(v) else None for k, v in s.items()}
                                    for s in scans]
    for k in (scans[0] if scans else {}):
        values = [s[k] for s in scans]
        if all(map(math.isfinite, values)):
            state["scan_spread_pct"][k] = round(100 * (max(values) - min(values)) / median(values), 2)
    state.update(definitions_um={k: v for k, v in (r.get("definitions_um") or {}).items() if v},
                 spread_pct=r.get("spread_pct"), problems=r.get("problems"), notes=r.get("notes"))
    if not state["definitions_um"]:
        raise Stop(f"measurement failed: {r.get('error')}")


def submit_definitions(tb, tolerance, state):
    """Up to three different definitions, one per attempt; stop at the first correct verdict."""
    defs, subs = state["definitions_um"], state["submissions"]
    while len(subs) < ATTEMPTS:
        key = next_definition(defs, [s["definition"] for s in subs])
        if key is None:
            break
        tb.scope.refresh()
        if alarmed(tb):
            tb.alarm = True
            raise Stop("touch alarm")
        row = {"definition": key, "value_um": defs[key], "correct": None, "reason": None, "attempts_left": None}
        subs.append(row)
        try:
            v = tb.scope.submit_value(defs[key] * 1e-6)
        except Exception as e:                          # no verdict for this one; the next may still get through
            row["reason"] = f"{type(e).__name__}: {e}"[:200]
            tb.counts["errors"] += 1
            v = {}
        row.update({k: v[k] for k in ("correct", "reason", "attempts_left", "status") if k in v})
        if row["correct"] is not None:
            row["correct"] = bool(row["correct"])
        state["verdict"] = v or state["verdict"]
        if tb.log:
            tb.log.event("agent_tool", name="submit", arguments={"definition": key},
                         result={"ok": bool(v), "submitted": {"value": defs[key] * 1e-6}, "verdict": v or row["reason"]})
        print(f"submitted {key} = {defs[key]:.3f} um: correct={row['correct']} reason={row['reason']} "
              f"attempts_left={row['attempts_left']}", flush=True)
        if row["correct"]:
            state["accepted"] = f"{key} = {defs[key]:.3f} um"
            break
        if row["attempts_left"] == 0 or row.get("status") not in (None, "open"):
            break
    state["still_possible"] = still_possible(defs, subs, tolerance)


def _safely(what, fn):
    try:
        fn()
    except BaseException as e:
        print(f"could not {what}: {type(e).__name__}: {e}")


def run(session, challenge, d, log_root="runs"):
    """Everything after the session is open. Never raises; the last line printed is the calibration result."""
    t0, log, tb = time.monotonic(), None, None
    state = {"challenge": challenge, "reported_definition": REPORTED_DEFINITION, "tolerance": None,
             "definitions_um": {}, "scan_definitions_um": [], "scan_spread_pct": {}, "spread_pct": None,
             "problems": None, "notes": None, "submissions": [], "accepted": None, "still_possible": [],
             "verdict": None, "stopped": None}
    try:
        log = RunLog(f"calibrate-{challenge}", log_root)
        (log.dir / "brief.json").write_text(json.dumps(d, indent=2))
        spec = briefmod.parse(d)
        state["tolerance"] = spec.tolerance if spec.tolerance_unit == "relative" and spec.tolerance else 0.04
        tb = Toolbox(Scope(session, log), d, log, allow_scored=False)
        measure_once(tb, state)
        print("definitions, um:", json.dumps(state["definitions_um"]))
        print("spread between scans, %:", json.dumps(state["scan_spread_pct"]), "| problems:", state["problems"],
              flush=True)
        submit_definitions(tb, state["tolerance"], state)
        state["stopped"] = "submitted"
    except Stop as e:
        state["stopped"] = str(e)
    except BaseException as e:
        state["stopped"] = f"error: {type(e).__name__}: {e}"[:300]
    finally:
        def release():
            subs = state["submissions"]
            if (tb is not None and alarmed(tb)) or "touch alarm" in str(state["stopped"]):
                print("slot: left open (touch alarm: nothing more is sent)")
            elif state["accepted"] or (subs and subs[-1].get("attempts_left") == 0):
                print("slot: the run is over")
            else:
                print("slot:", _release(session, challenge, "measure"))

        def save():
            state["line"] = calibration_line(state)
            (log.dir / "diameter_calibration.json").write_text(json.dumps(state, indent=2, default=str))
            sent = [s for s in state["submissions"]]
            result = {"completed": state["stopped"] == "submitted",
                      "submitted": {"value": sent[-1]["value_um"] * 1e-6} if sent else None,
                      "verdict": state["verdict"],
                      "gave_up": None if sent else state["stopped"],
                      "tool_calls": (tb.counts["calls"] if tb else 0) + len(sent),
                      "errors": tb.counts["errors"] if tb else 1, "stopped": state["stopped"],
                      "seconds": round(time.monotonic() - t0, 1), "calibration": state["line"]}
            (log.dir / "result.json").write_text(json.dumps(result, indent=2, default=str))

        _safely("release the slot", release)
        _safely("save the results", save)
        if log:
            print("log:", log.dir)
        _safely("print the calibration line", lambda: print(calibration_line(state), flush=True))
    return state


def main(argv=None, client=None, log_root="runs"):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("challenge")
    p.add_argument("--restart", action="store_true", help="new sample")
    a = p.parse_args(argv)
    if not a.challenge.startswith("try-"):
        raise SystemExit("only practice challenges (ids that start with try-); nothing started")
    c = client or from_env()
    d = c.challenge(a.challenge)
    spec = briefmod.parse(d)
    if spec.scored:
        raise SystemExit("this challenge is scored; not started")
    if spec.answer_type != "measure" or spec.quantity != "diameter":
        raise SystemExit("this challenge does not ask for a diameter; not started")
    return run(_open(c, a.challenge, a.restart), a.challenge, d, log_root)


if __name__ == "__main__":
    main()
