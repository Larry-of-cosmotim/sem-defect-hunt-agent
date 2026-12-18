"""Practice-only calibration. Bias here is the required correction: truth / measured - 1.

Assume the unmodified measurement would pass and correction is constant across samples.
A low probe M*(1-t)*cut passes iff truth/M <= cut within that prior.
C, WC, WWC, WWW split a uniform prior into quarters (2 bits, 2.25 answers).
--bisect instead halves each time (1.75 bits, 1.75 answers). Neither interval
accounts for sample variation: compare separate --root cohorts before applying.
"""
import argparse
import json
from pathlib import Path

from semhunt import Scope, brief
from semhunt.agent import Toolbox
from semhunt.agent.tools import REPORTED_DEFINITION
from semhunt.cli import _open
from semhunt.client import from_env
from semhunt.runlog import RunLog

if __package__:
    from .diameter_calibrate import Stop, alarmed, call, inspect_once
else:
    from diameter_calibrate import Stop, alarmed, call, inspect_once

TASKS = {"try-hunt-cone-angle": ("angle", .10, "flat-bse-v1"),
         "try-hunt-particle-size": ("diameter", .04, REPORTED_DEFINITION),
         "try-hunt-patch-unetched": ("side_length", .03, "brightness")}


def analyse(challenge, rows):
    """Intersect verdict constraints from raw answers; return fractional correction and bounds."""
    _, t, definition = TASKS[challenge]
    lo, hi = 1/(1+t), 1/(1-t)
    for row in rows:
        if (row["challenge"], row["definition"], row["tolerance"]) != (challenge, definition, t):
            raise ValueError("incompatible calibration")
        correct = row["verdict"].get("correct")
        if not isinstance(correct, bool):
            continue
        ratio = row["sent_m"] / row["measured_m"]
        if not 0 < ratio <= 1:
            raise ValueError("not a low probe")
        cut = ratio/(1-t)
        if correct:
            hi = min(hi, cut)
        else:
            lo = max(lo, cut)
        if lo >= hi:
            raise ValueError("inconsistent verdicts; check sample variation")
    return {"bias": (lo+hi)/2-1, "low": lo-1, "high": hi-1}


def history(root, challenge):
    rows = []
    for path in sorted(Path(root).glob(f"*-bracket-{challenge}*/events.jsonl")):
        for line in path.read_text().splitlines():
            event = json.loads(line)
            if event["kind"] == "size_probe":
                rows.append(event)
    return rows


def run(session, d, log, rows, bisect=False):
    spec = brief.parse(d)
    challenge = spec.challenge_id
    if challenge not in TASKS:
        raise Stop("unsupported practice ID")
    validate(challenge, d)
    active = session.challenge
    if isinstance(active, dict):
        if active.get("scored") or active.get("practice") is False:
            raise Stop("scored session")
        active = active.get("id")
    if active != challenge:
        raise Stop("session mismatch")
    kind, t, definition = TASKS[challenge]
    (log.dir / "brief.json").write_text(json.dumps(d, indent=2))
    tb = Toolbox(Scope(session, log), d, log, allow_scored=False)
    if kind == "angle":
        call(tb, "read_task")
        result = call(tb, "measure_cone")
        if not result.get("ok") or not result.get("relative", 1) <= .08:
            raise Stop(f"unverified cone: {result}")
        value = result["value_rad"]
        frames = ["cell.npy"]
    else:
        inspect_once(tb)
        if kind == "side_length" and not tb._region_bright:
            raise Stop("not a bright square")
        start = log.n
        result = call(tb, "measure", kind=kind)
        if not result.get("ok") or log.n-start < 3:      # a scan may be retaken while the sample charges
            raise Stop(f"need three clean scans and a good measurement: {result}")
        frames = [f"{i:04d}.png" for i in range(log.n-3, log.n)]
        value = result.get("raw_m", result["value_m"])      # history rows are ratios to the uncorrected fit
    for remaining in (3, 2, 1):
        prior = analyse(challenge, rows)
        cut = 1 + prior["low"] + (prior["high"]-prior["low"]) / (2 if bisect else remaining+1)
        sent = value*(1-t)*cut
        if kind == "angle":
            tb.scope.refresh()
        if alarmed(tb) or not 0 < sent <= value:
            raise Stop("alarm or invalid value")
        row = dict(challenge=challenge, definition=definition, tolerance=t, prior=prior,
                   frames=frames, measured_m=value, sent_m=sent)
        log.event("size_plan", **row)
        verdict = tb.scope.submit_value(sent)
        row["verdict"] = verdict
        log.event("size_probe", **row)
        rows.append(row)
        print(log.dir, frames, sent, verdict, flush=True)
        if (verdict.get("correct") is not False or verdict.get("attempts_left") == 0
                or verdict.get("status") not in (None, "open")):
            break
    return analyse(challenge, rows)


def validate(challenge, d):
    spec = brief.parse(d)
    kind, t, _ = TASKS[challenge]
    if (spec.challenge_id != challenge or spec.scored or spec.answer_type != "measure"
            or (spec.quantity or "").replace(" ", "_") != kind
            or spec.tolerance_unit != "relative" or spec.tolerance != t):
        raise Stop("expected matching practice measurement brief")


def main(argv=None, client=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("challenge", choices=TASKS)
    p.add_argument("--root", default="runs")
    p.add_argument("--bisect", action="store_true")
    p.add_argument("--restart", action="store_true", help="start ONE fresh practice run; default offline analysis")
    a = p.parse_args(argv)
    rows = history(a.root, a.challenge)
    result = analyse(a.challenge, rows)
    if a.restart:
        c = client or from_env()
        d = c.challenge(a.challenge)
        validate(a.challenge, d)
        log = RunLog(f"bracket-{a.challenge}", a.root)
        session = _open(c, a.challenge, True)
        result = run(session, d, log, rows, a.bisect)
    print(f"{len(rows)} probes; correction {result['bias']:+.3%} "
          f"[{result['low']:+.3%}, {result['high']:+.3%}]")
    return result


if __name__ == "__main__":
    main()
