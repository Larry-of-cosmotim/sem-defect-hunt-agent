"""Practice only: save magnified frames of the comb-finger gaps of the MEMS sensor. Frames only, no answer.

    HF_HUB_OFFLINE=1 uv run --extra vision python scripts/collect_gaps.py try-hunt-gap-particle --restart

prepare, the normal survey (mag 300), ``regions.find_finger_gaps`` on the stitched survey, a short refocus, then
one frame per planned tile over the finger areas (docs/GAP_PARTICLE.md). Every frame and its read-outs go to the run
log; <run>/gaps.json lists the areas, the tiles planned and taken, and the writes and seconds used. It stops at 120
control writes or 450 s, and at once on a touch alarm. Stage Z, tilt and wd are never changed, except that prepare
levels the tilt to zero.
"""
import argparse
import json
import math
import time

from semhunt import hunt, signal, survey
from semhunt.gaps import CURRENT_STEPS, FOCUS_WRITES, MAX_TILES, plan, plan_tiles, refocus
from semhunt import brief as briefmod
from semhunt.cli import _open, _release
from semhunt.client import from_env
from semhunt.runlog import RunLog
from semhunt.scope import Scope, UnsafeMove

MAX_WRITES, MAX_SECONDS = 120, 450.0
SURVEY_MAG = 300


class Stop(Exception):
    """A limit was reached: stop cleanly."""


class GuardedScope(Scope):
    """A Scope that cannot leave the stage rules or the run's limits."""

    def __init__(self, session, log=None, max_writes=MAX_WRITES, max_seconds=MAX_SECONDS, clock=time.monotonic):
        self.clock, self.t0 = clock, clock()
        self.max_writes, self.max_seconds, self.alarm = max_writes, max_seconds, False
        super().__init__(session, log)
        self._check_alarm()

    def seconds(self):
        return self.clock() - self.t0

    def _check_alarm(self):
        if self.ro.get("touchAlarm"):
            self.alarm = True
        super()._check_alarm()

    def _check_time(self):
        if self.seconds() >= self.max_seconds:
            raise Stop(f"time limit of {self.max_seconds:g} s")

    def set(self, **values):
        if self.alarm:
            raise UnsafeMove("touch alarm: no further control writes")
        if "wd" in values or values.get("tilt", 0.0) != 0.0:
            raise UnsafeMove("this script never changes stage Z, wd or tilt")
        for k in ("stageX", "stageY"):
            if k in values:
                lim = self.limits.get(k, {})
                values[k] = float(min(max(values[k], lim.get("min", -math.inf)), lim.get("max", math.inf)))
        if any(k not in self.c or self.c[k] != v for k, v in values.items()):
            if self.writes >= self.max_writes:
                raise Stop(f"write limit of {self.max_writes}")
            self._check_time()
        return super().set(**values)

    def act(self, name):
        raise UnsafeMove("this script presses no buttons")

    def wait(self, seconds):
        self._check_time()
        return super().wait(seconds)


def take(scope, tile, out):
    scope.grab(stageX=tile["x"], stageY=tile["y"])
    charging = bool(scope.ro.get("charging"))
    row = dict(tile, frame=scope.log.n - 1 if scope.log else None, charging=charging)
    out["tiles_taken"].append(row)
    return charging


def _run(scope, out):
    prep = hunt.prepare(scope)
    out["prepare"] = {k: v for k, v in prep.items() if k != "locate"}
    out["writes_prepare"] = scope.writes
    if "res" in scope.limits and scope.c.get("res") != "1024x768":
        scope.set(res="1024x768")

    first = scope.log.n if scope.log else 0
    frames = []
    for f in survey.scan(scope, SURVEY_MAG):
        frames.append(f)
    out["survey"] = {"first_frame": first, "tiles": len(frames), "mag": SURVEY_MAG}
    out["writes_survey"] = scope.writes - out["writes_prepare"]

    mag, tiles = plan(scope, frames, out, scope.max_writes - scope.writes)
    if not tiles:
        return
    if scope.max_writes <= scope.writes + 1:
        raise Stop("no writes left for the search tiles")

    scope.set(mag=mag, stageX=tiles[0]["x"], stageY=tiles[0]["y"])
    if scope.max_writes - scope.writes >= FOCUS_WRITES + len(tiles):
        refocus(scope, out)
    else:
        out["notes"].append("refocus skipped: not enough writes left")

    steps = 0
    for tile in tiles[:MAX_TILES]:
        if take(scope, tile, out) and steps < CURRENT_STEPS:
            # less current, longer dwell (same electrons per pixel), rest, then the same tile again
            less = signal.lower_current(scope)
            if less:
                steps += 1
                scope.set(**less)
                scope.wait(3.0)
                out["notes"].append(f"charging: spot lowered to {less['spot']}, tile retaken")
                take(scope, tile, out)
    if len(tiles) > MAX_TILES:
        out["stopped"] = f"tile limit of {MAX_TILES}"


def collect_gaps(scope):
    """Run the whole collection on an open GuardedScope. Returns the summary and writes <run>/gaps.json, also when
    it is cut short."""
    out = {"areas": [], "search": None, "tiles_planned": [], "tiles_taken": [], "stopped": None, "notes": []}
    try:
        _run(scope, out)
    except Stop as e:
        out["stopped"] = str(e)
    except UnsafeMove as e:
        out["stopped"] = f"unsafe: {e}"
    except BaseException as e:
        out["stopped"] = f"error: {type(e).__name__}: {str(e)[:200]}"
        raise
    finally:
        out.update(writes=scope.writes, seconds=round(scope.seconds(), 1), touchAlarm=scope.alarm)
        if scope.log:
            (scope.log.dir / "gaps.json").write_text(json.dumps(out, indent=2, default=str))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("challenge")
    p.add_argument("--restart", action="store_true", help="new sample (the challenge must have been started before)")
    a = p.parse_args(argv)
    if not a.challenge.startswith("try-"):
        raise SystemExit("collect_gaps only runs practice challenges (ids that start with try-)")
    c = from_env()
    d = c.challenge(a.challenge)
    spec = briefmod.parse(d)
    if spec.scored:
        raise SystemExit("this challenge is scored; collect_gaps does not start scored runs")
    s = _open(c, a.challenge, a.restart)
    scope = log = None
    alarm = False
    try:
        log = RunLog(f"gaps-{a.challenge}")
        (log.dir / "brief.json").write_text(json.dumps(d, indent=2))
        (log.dir / "schema.json").write_text(json.dumps(s.schema(), indent=2))
        scope = GuardedScope(s, log)
        out = collect_gaps(scope)
        print(json.dumps({k: v for k, v in out.items() if k not in ("tiles_planned", "tiles_taken", "prepare")},
                         indent=2, default=str))
        print(f"gaps: {len(out['areas'])} finger areas, {len(out['tiles_taken'])} of {len(out['tiles_planned'])} "
              f"tiles, {out['writes']} writes, {out['seconds']} s, stopped: {out['stopped']}")
    except UnsafeMove:                    # a touch alarm already at the start: the scope was never built
        alarm = True
        raise
    finally:
        if log:
            print("frames saved in", log.dir)
        if alarm or (scope is not None and scope.alarm):
            print("slot: not released after a touch alarm")
        else:
            print("slot:", _release(s, a.challenge, spec.answer_type))


if __name__ == "__main__":
    main()
