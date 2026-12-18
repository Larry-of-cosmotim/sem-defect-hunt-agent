"""Practice only: save metalens test-square frames, never an answer."""
import argparse
import json
import signal as os_signal

from semhunt import hunt, cone, survey, vision
from semhunt import brief as briefmod
from semhunt.cli import _open, _release
from semhunt.client import from_env
from semhunt.runlog import RunLog
from semhunt.scope import UnsafeMove

from semhunt import cone_collect as acquisition
from semhunt.cone_collect import (GuardedScope, Stop, ChargedTrial, SAFE_RATE,
                                  _approach, _clearance_table, _limit, _optics,
                                  _preflight, _recenter, _run, HARD_CAP_DEG, MIN_WD)


def collect_cone(scope, tilted_start=False, approach=None):
    return acquisition.collect_cone(scope, tilted_start, approach, fallback=_run)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("challenge")
    p.add_argument("--restart", action="store_true", help="new sample (the challenge must have been started before)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--tilted-start", action="store_true")
    mode.add_argument("--max-tilt-deg", type=float, help="flat by default; positive values for clearance planning only")
    p.add_argument("--approach-wd-mm", type=float)
    a = p.parse_args(argv)
    if a.approach_wd_mm is not None:
        p.error("WD changes disabled")
    if a.max_tilt_deg is not None and not 0 <= a.max_tilt_deg <= HARD_CAP_DEG:
        if HARD_CAP_DEG < a.max_tilt_deg <= 90:
            required = _clearance_table(a.max_tilt_deg)
            if required > 30:
                p.error("planning WD exceeds saved 30 mm schema and tilt cap")
        p.error("tilt must be 0 to 35 degrees")
    if not a.challenge.startswith("try-"):
        raise SystemExit("collect_cone only runs practice challenges (ids that start with try-)")
    c = from_env()
    d = c.challenge(a.challenge)
    spec = briefmod.parse(d)
    if spec.scored:
        raise SystemExit("this challenge is scored; collect_cone does not start scored runs")
    s = scope = log = None
    alarm = pending = False

    def terminate(signum, frame):
        nonlocal pending
        if s is None:  # finish opening so we have a session handle to release
            pending = True
        else:
            raise SystemExit(128 + signum)

    old = os_signal.signal(os_signal.SIGTERM, terminate)
    try:
        s = _open(c, a.challenge, a.restart)
        if pending:
            raise SystemExit(128 + os_signal.SIGTERM)
        log = RunLog(f"cone-{a.challenge}")
        (log.dir / "brief.json").write_text(json.dumps(d, indent=2))
        (log.dir / "schema.json").write_text(json.dumps(s.schema(), indent=2))
        scope = GuardedScope(s, log)
        scope.max_writes, scope.max_seconds = 140, 515
        try:
            scope.require_tilt = a.tilted_start
            scope.target = _preflight(scope, a.max_tilt_deg)
        except UnsafeMove as exc:
            raise Stop(str(exc)) from exc
        out = collect_cone(scope, True) if a.tilted_start else acquisition.flat_measure(scope)
        print(json.dumps(out, indent=2, default=str))
    except UnsafeMove:                    # a touch alarm already at the start: the scope was never built
        alarm = True
        raise
    finally:
        os_signal.signal(os_signal.SIGTERM, os_signal.SIG_IGN)
        try:
            if alarm or (scope is not None and scope.alarm):
                print("slot: not released after a touch alarm")
            elif s is not None:
                print("slot:", _release(s, a.challenge, spec.answer_type))
            if log:
                print("frames saved in", log.dir)
        finally:
            os_signal.signal(os_signal.SIGTERM, old)


if __name__ == "__main__":
    main()
