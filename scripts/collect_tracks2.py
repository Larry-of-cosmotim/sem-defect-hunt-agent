"""Practice ASIC imaging only. Never submit detections; _release consumes dummy practice attempts."""
import argparse
import json
import math
import signal as os_signal
from dataclasses import replace

import numpy as np

from semhunt import brief, hunt, signal, stig, tracks
from semhunt.cli import _open, _release
from semhunt.client import from_env
from semhunt.runlog import RunLog
from semhunt.scope import Scope, UnsafeMove

TARGET = {"try-hunt-track-short": 1, "try-hunt-track-crack": 0}
MAG, ELECTRONS = 1600, 36
MAX_RATE = 7e-4


class Stop(RuntimeError):
    pass


class Guard(Scope):
    """Latch faults, including during stig.correct's exception cleanup. Reserve release room."""
    alarm = False
    stopped = None
    seconds = 0.
    used = 0

    def stop(self, reason):
        self.stopped = reason
        raise Stop(reason)

    def _check_alarm(self):
        if self.ro.get("touchAlarm"):
            self.alarm = True
            self.stopped = "touch alarm"
        super()._check_alarm()
        if self.ro.get("charging"):
            self.stop("charging")
        rate = signal.dose_rate(self)
        if not rate or not 0 < rate <= MAX_RATE:
            self.stop("unknown or excessive dose rate")

    def refresh(self):
        state = super().refresh()
        self._check_alarm()
        return state

    def check(self, wait=0., write=False):
        if self.stopped:
            raise Stop(self.stopped)
        self._check_alarm()
        run = self.budget() or {}
        self.seconds = float(run.get("time_used", math.inf))
        self.used = max(self.used, self.writes, int(run.get("actions_used", 0)))
        if not 0 <= self.seconds < 380 - wait:
            self.stop("server time limit or unavailable budget")
        if write and self.used >= 127:
            self.stop("write limit")

    def set(self, **values):
        if {"stageZ", "wd", "rot"} & values.keys() or values.get("tilt", 0) != 0:
            self.stop("unsafe stage change")
        if any(self.c.get(k) != v for k, v in values.items()):
            self.check(write=True)
            # Predict zoom dose before moving; change beam at low mag only.
            mag = values.get("mag", self.c["mag"])
            if mag > 300 and ({"hv", "spot"} & values.keys() or
                              signal.dose_rate(self)*(mag/self.ro["mag"])**2 > MAX_RATE):
                self.stop("unsafe zoom or beam change")
        return super().set(**values)

    def act(self, name):
        self.stop("no actions")

    def wait(self, seconds):
        self.check(wait=seconds)
        return super().wait(seconds)

    def grab(self, **controls):
        self.set(**controls)
        if self._frame_time is None:
            self.check()  # fresh frame time after a dwell change
        f = super().grab()
        self.check()
        return f

    def _submit(self, **answer):
        self.stop("no answers")


def checkpoint(sc, out):
    out.update(writes=sc.writes, actions_used=sc.used, seconds=sc.seconds, touchAlarm=sc.alarm)
    if sc.log:
        tmp = sc.log.dir / "tracks2.json.tmp"
        tmp.write_text(json.dumps(out, indent=2, default=str))
        tmp.replace(sc.log.dir / "tracks2.json")


def average(sc, n=2, **controls):
    f = sc.grab(**controls)
    total = f.img.astype(float)
    for _ in range(n-1):
        total += sc.grab().img
    return replace(f, img=total/n)


class Pairs:
    """Average both signs independently, retaining stig.correct's gain and verification tests."""
    def __init__(self, sc):
        self.sc = sc

    def __getattr__(self, key):
        return getattr(self.sc, key)

    def grab(self, **controls):
        return average(self.sc, 3, **controls)


def crop(f, area):
    x = f.ro["stage"]["x"] - (np.arange(f.img.shape[1])-f.img.shape[1]/2)*f.pixel
    lo, hi = area["x"]
    cols = np.flatnonzero((x >= lo) & (x <= hi))
    if len(cols) < 128:
        raise Stop("missing terrace")
    return f.img[:, cols], int(cols[0])


def quality(f, area):
    """Wire-normal gradient power in the 0.45–3 um band, relative to shot noise."""
    a, _ = crop(f, area)
    p = a[:, 16:-16].mean(axis=1 if area["axis"] == "X" else 0)
    power = abs(np.fft.rfft((p-p.mean())*np.hanning(len(p))))**2
    k = np.fft.rfftfreq(len(p), f.pixel*1e6)
    band = (k > 1/3) & (k < 1/.45)
    noise = max(1., np.mean(power[k > 4]))
    return float(np.mean(k[band]**2*(power[band]/noise-1)))


def beam(sc, hv):
    sc.set(mag=300, spot=7, hv=hv)
    sc.wait(.4)
    sc.set(dwell=ELECTRONS*signal.Q/signal.current(sc))
    sc.check()
    if sc.c["hv"] != hv or abs(signal.electrons_per_px(sc)/ELECTRONS-1) > .03:
        raise Stop("cannot match dose")
    sc.set(mag=MAG)
    sc.check()
    if sc.ro["mag"] != MAG:
        raise Stop("zoom unavailable")


def sweep(sc, out, step):
    centre = sc.c["focus"]
    rows = []
    out.setdefault("sweeps", []).append(rows)
    for i in (0, -2, -1, 1, 2):
        f = sc.grab(focus=centre+i*step)
        scores = [quality(f, a) for a in out["areas"][:2]]
        rows.append(dict(focus=sc.c["focus"], scores=scores, score=sum(scores)))
        checkpoint(sc, out)
    sc.set(focus=max(rows, key=lambda r: r["score"])["focus"])


def correct(sc, out):
    pairs = Pairs(sc)
    result = stig.correct(pairs, offset=30e-6, step=.01, max_frames=8)
    if result["status"] == "no_response" and sc.c["stigX"]-.05 >= sc.limits["stigX"]["min"]:
        # A significant first pair but no calibrated gain: try a larger step the other way.
        out["first_trial"] = result
        checkpoint(sc, out)
        result = stig.correct(pairs, offset=30e-6, step=-.05, max_frames=8)
    return result


def run(sc, out):
    sc.check()
    sc.set(mag=300, reduced=False)
    prep = hunt.prepare(sc)
    out["prepare"] = {k: v for k, v in prep.items() if k != "locate"}
    checkpoint(sc, out)
    if not prep["ok"] or sc.c["detector"] != "bse" or sc.c["reduced"]:
        raise Stop("prepare failed")
    survey = list(tracks.window_scan(sc))
    if not np.allclose(survey[0].matrix(), np.eye(2), atol=1e-6):
        raise Stop("not squared")
    areas = out["areas"] = tracks.window_areas(survey)
    checkpoint(sc, out)
    if len(areas) != 4:
        raise Stop("window not found")
    idx = out["target_index"]
    area = areas[idx]
    sc.goto(areas[0]["x"][0], float(np.mean(area["y"])))
    beam(sc, 15000)
    sweep(sc, out, 40e-6)
    out["stig"] = correct(sc, out)
    checkpoint(sc, out)
    sweep(sc, out, 15e-6)
    for hv in (15000, 8000, 5000):
        if hv != 15000:
            beam(sc, hv)
        first = sc.log.n if sc.log else None
        f = average(sc, 3)
        out["matrix"].append(dict(hv=hv, first=first, count=3, score=quality(f, area),
                                  dose=signal.electrons_per_px(sc), rate=signal.dose_rate(sc)))
        checkpoint(sc, out)
    best = max(out["matrix"], key=lambda row: row["score"])
    out["best"] = best
    if best["score"] <= 0:
        raise Stop("no wire signal")
    if best["hv"] != sc.c["hv"]:
        beam(sc, best["hv"])
    tiles = out["tiles"] = tracks.plan_tiles(areas, MAG, f.ro["mag"]*f.ro["hfw"],
                                             (sc.c["stageX"], sc.c["stageY"]), idx)
    checkpoint(sc, out)
    detect = tracks.find_wire_bridges if idx else tracks.find_wire_breaks
    for tile in tiles:
        first = sc.log.n if sc.log else None
        f = average(sc, 3, stageX=tile["x"], stageY=tile["y"])
        a, offset = crop(f, area)
        hits = []
        for h in detect(a, f.pixel):
            x, y = f.to_stage(h.u+offset, h.v)
            if area["y"][0] <= y <= area["y"][1]:
                hits.append(dict(x=x, y=y, size_um=h.size_um, snr=h.snr, confidence=h.confidence))
        out["scan"].append(dict(**tile, first=first, count=3, hits=hits))
        checkpoint(sc, out)
    sc.check()


def collect(sc, challenge):
    out = dict(target_index=TARGET[challenge], matrix=[], scan=[], stopped=None)
    try:
        run(sc, out)
    except (Stop, UnsafeMove) as e:
        out["stopped"] = str(e)
    except BaseException as e:
        out["stopped"] = type(e).__name__
        raise
    finally:
        checkpoint(sc, out)
    return out


def interrupt(signum, frame):
    raise SystemExit(128+signum)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("challenge", choices=TARGET)
    p.add_argument("--restart", action="store_true")
    args = p.parse_args(argv)
    c = from_env()
    d = c.challenge(args.challenge)
    spec = brief.parse(d)
    if spec.scored or d.get("id") != args.challenge or str(d.get("scoring", {}).get("formula")).strip() not in ("0", "0.0"):
        raise SystemExit("practice only")
    s = _open(c, args.challenge, args.restart)
    sc = None
    old = os_signal.signal(os_signal.SIGTERM, interrupt)
    try:
        log = RunLog("tracks2-"+args.challenge)
        print(log.dir, flush=True)
        (log.dir/"brief.json").write_text(json.dumps(d, indent=2))
        (log.dir/"schema.json").write_text(json.dumps(s.schema(), indent=2))
        sc = Guard(s, log)
        print(json.dumps(collect(sc, args.challenge), default=str))
    finally:
        os_signal.signal(os_signal.SIGTERM, os_signal.SIG_IGN)
        try:
            if sc is not None and (sc.alarm or sc.used > 127 or sc.seconds >= 400):
                print("slot: not released: alarm or insufficient budget")
            else:
                print("slot:", _release(s, args.challenge, spec.answer_type))
        finally:
            os_signal.signal(os_signal.SIGTERM, old)


if __name__ == "__main__":
    main()
