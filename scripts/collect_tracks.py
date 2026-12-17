"""Practice only: save ASIC BSE frames across the stepped window. No answers. See docs/TRACKS.md."""
import argparse
import json
import math
import signal as os_signal
import time

from semhunt import hunt, tracks, signal, survey
from semhunt import brief as briefmod
from semhunt.cli import _open, _release
from semhunt.client import from_env
from semhunt.runlog import RunLog
from semhunt.scope import Scope, UnsafeMove

MAX_WRITES, MAX_SECONDS = 119, 270.0
SURVEY_MAG = 300
SEARCH_MAG = 1600
MAX_TILES = 30
CURRENT_STEPS = 2               # most spot steps down if a tile shows charging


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


    def refresh(self):
        self._check_time()
        state = super().refresh()
        self._check_alarm()
        return state

    def grab(self, **controls):
        # Scope.grab otherwise reads frameTime without checking that read-out for alarm.
        self._check_time()
        self.set(**controls)
        if self._frame_time is None:
            self.ro = self.s.readouts()
            self._check_alarm()
            self._frame_time = self.ro["frameTime"]
        return super().grab()


describe = tracks.describe
plan_tiles = tracks.plan_tiles


def checkpoint(scope, out):
    out.update(writes=scope.writes, seconds=round(scope.seconds(), 1), touchAlarm=scope.alarm)
    if scope.log:
        tmp = scope.log.dir / "tracks.json.tmp"
        tmp.write_text(json.dumps(out, indent=2, default=str))
        tmp.replace(scope.log.dir / "tracks.json")


def take(scope, tile, out):
    scope.grab(stageX=tile["x"], stageY=tile["y"])
    charging = bool(scope.ro.get("charging"))
    row = dict(tile, frame=scope.log.n - 1 if scope.log else None, charging=charging)
    out["tiles_taken"].append(row)
    checkpoint(scope, out)
    return charging


def _run(scope, out):
    prep = hunt.prepare(scope)
    out["prepare"] = {k: v for k, v in prep.items() if k != "locate"}
    out["writes_prepare"] = scope.writes
    if "res" in scope.limits and scope.c.get("res") != "1024x768":
        scope.set(res="1024x768")

    first = scope.log.n if scope.log else 0
    frames = []
    for f in tracks.window_scan(scope):
        frames.append(f)
    out["survey"] = {"first_frame": first, "tiles": len(frames), "mag": SURVEY_MAG}
    out["writes_survey"] = scope.writes - out["writes_prepare"]

    out["areas"] = tracks.window_areas(frames)
    if not out["areas"]:
        out["stopped"] = "no stepped window found in the survey"
        return

    mag = SEARCH_MAG
    hfw_times_mag = scope.ro["hfw"] * scope.ro["mag"]
    here = (scope.c["stageX"], scope.c["stageY"])
    tiles = plan_tiles(out["areas"], mag, hfw_times_mag, here, out["target_index"])
    most = min(MAX_TILES, scope.max_writes - scope.writes - 1)
    if len(tiles) > most:
        out["notes"].append(f"{len(tiles)} tiles planned, only the first {max(most, 0)} fit")
    out["search"] = {"mag": mag, "pixel_m": hfw_times_mag / mag / frames[0].img.shape[1]}
    out["tiles_planned"] = tiles
    if not tiles[:max(most, 0)]:
        raise Stop("no writes left for the search tiles")

    scope.set(mag=mag, stageX=tiles[0]["x"], stageY=tiles[0]["y"])
    checkpoint(scope, out)  # retain prepare focus; avoid a second sweep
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


def collect_tracks(scope, challenge):
    """Run the whole collection on an open GuardedScope. Returns the summary and writes <run>/tracks.json, also when
    it is cut short."""
    target = {"try-hunt-track-short": 1, "try-hunt-track-crack": 0}[challenge]
    out = {"target_index": target, "areas": [], "search": None, "tiles_planned": [], "tiles_taken": [], "stopped": None, "notes": []}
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
        checkpoint(scope, out)
    return out


def _interrupt(signum, frame):
    raise SystemExit(128 + signum)


def main(argv=None):
    # Interrupt even a retry sleep. Leave time for release; don't interrupt
    # release with the acquisition timer.
    old = {sig: os_signal.signal(sig, _interrupt) for sig in (os_signal.SIGTERM, os_signal.SIGALRM)}
    os_signal.setitimer(os_signal.ITIMER_REAL, MAX_SECONDS)
    try:
        return _main(argv)
    finally:
        os_signal.setitimer(os_signal.ITIMER_REAL, 0)
        for sig, handler in old.items():
            os_signal.signal(sig, handler)


def _main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("challenge")
    p.add_argument("--restart", action="store_true", help="new sample (the challenge must have been started before)")
    a = p.parse_args(argv)
    if a.challenge not in ("try-hunt-track-short", "try-hunt-track-crack"):
        raise SystemExit("collect_tracks only runs practice challenges (ids that start with try-)")
    c = from_env()
    d = c.challenge(a.challenge)
    spec = briefmod.parse(d)
    if spec.scored or d.get("id") != a.challenge or str(d.get("scoring", {}).get("formula")).strip() not in ("0", "0.0"):
        raise SystemExit("this challenge is scored; collect_tracks does not start scored runs")
    s = _open(c, a.challenge, a.restart)
    scope = log = None
    alarm = False
    try:
        log = RunLog(f"tracks-{a.challenge}")
        (log.dir / "brief.json").write_text(json.dumps(d, indent=2))
        (log.dir / "schema.json").write_text(json.dumps(s.schema(), indent=2))
        scope = GuardedScope(s, log)
        out = collect_tracks(scope, a.challenge)
        print(json.dumps({k: v for k, v in out.items() if k not in ("tiles_planned", "tiles_taken", "prepare")},
                         indent=2, default=str))
        print(f"tracks: {len(out['areas'])} layers, {len(out['tiles_taken'])} of {len(out['tiles_planned'])} "
              f"tiles, {out['writes']} writes, {out['seconds']} s, stopped: {out['stopped']}")
    except UnsafeMove:                    # a touch alarm already at the start: the scope was never built
        alarm = True
        raise
    finally:
        os_signal.setitimer(os_signal.ITIMER_REAL, 20)  # bound release retries too
        os_signal.signal(os_signal.SIGTERM, os_signal.SIG_IGN)
        if log:
            print("frames saved in", log.dir)
        if alarm or (scope is not None and scope.alarm):
            print("slot: not released after a touch alarm")
        else:
            print("slot:", _release(s, a.challenge, spec.answer_type))


if __name__ == "__main__":
    main()
