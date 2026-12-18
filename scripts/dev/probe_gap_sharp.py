"""Practice only: what focus does the server accept as sharp on the gap particle? Runs the normal tools to a good inspect, sweeps the
focus finely at the final magnification, then uses the three practice answers at chosen offsets from the fitted focus."""
import argparse
import json

import numpy as np

from semhunt import Scope, brief, gaps
from semhunt.agent import Toolbox
from semhunt.cli import _open, _release
from semhunt.client import from_env
from semhunt.runlog import RunLog

TASK = "try-hunt-gap-particle"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offsets", type=float, nargs=3, default=[0, -12, 12], help="um from the fitted focus, one per answer")
    ap.add_argument("--pixel", type=float, default=None, help="final pixel in nm (default: the tools' choice)")
    ap.add_argument("--stig", type=float, nargs=2, help="start values of stigX, stigY, to test a stronger astigmatism")
    a = ap.parse_args()
    c = from_env()
    d = c.challenge(TASK)
    assert d["id"] == TASK and not brief.parse(d).scored and d["scoring"]["formula"] == "0"
    s = _open(c, TASK, True)
    log = RunLog("probe-sharp-" + TASK)
    (log.dir / "brief.json").write_text(json.dumps(d, indent=2))
    print(log.dir, flush=True)
    sc = Scope(s, log)
    if a.stig:
        sc.set(stigX=a.stig[0], stigY=a.stig[1])
    tb = Toolbox(sc, d, log)
    try:
        for name in ("read_task", "prepare", "survey"):
            r = tb.call(name, {})
            if not r.get("ok"):
                return print("stopped at", name, r.get("error"))
        r = tb.call("inspect", {"candidate_id": r["suggested"]})
        print("inspect", {k: r.get(k) for k in ("ok", "error", "size_um", "pixel_nm", "centre_error_px")}, flush=True)
        tb._watch_charging = True
        if not r.get("ok"):
            if r.get("error") not in ("could not centre the target", "failed checks: centred"):
                return
            frame = tb._grab()
            b = gaps.blob_shape(frame.img, frame.pixel)
            if not b or b[4] < 5:
                return print("no reliable particle for recovery")
            frame, b = tb._gap_final(frame, b[2:4])
            if not b:
                return print("particle lost on recovery")
        if a.pixel:
            sc.set(mag=float(int(sc.ro["mag"] * sc.ro["pixel"] * 1e9 / a.pixel)))
        f0, rows = sc.c["focus"], []
        for k in range(-5, 6):
            sc.set(focus=f0 + k * 6e-6)
            f = tb._grab()
            b = gaps.blob_shape(f.img, f.pixel, reach=.9e-6)
            if b:
                rows.append((f0 + k * 6e-6, b[0] ** 2 + b[1] ** 2, b[4]))
        if len(rows) < 3:
            return print("too few reliable frames for sweep")
        x, y, z = np.array(rows).T
        fit = np.polyfit((x - f0) * 1e5, y * 1e12, 2)
        best = f0 - fit[1] / (2 * fit[0]) * 1e-5 if fit[0] > 0 else x[z.argmax()]
        best = float(np.clip(best, f0 - 30e-6, f0 + 30e-6))
        log.event("sharp_sweep", start=f0, best=best, rows=[[round(p * 1e3, 4), round(q * 1e12, 3), round(w, 1)] for p, q, w in rows])
        print("tools' focus %.4f mm, fitted %.4f mm" % (f0 * 1e3, best * 1e3), [[round((p - f0) * 1e6), round(q * 1e12, 3), round(w)] for p, q, w in rows])
        for off in a.offsets:
            sc.set(focus=best + off * 1e-6)
            f = tb._grab()
            b = gaps.blob_shape(f.img, f.pixel, reach=.9e-6)
            if not b:
                print("particle lost at", off)
                continue
            X, Y = f.to_stage(b[2], b[3])
            sc.set(stageX=X, stageY=Y)
            v = sc.submit_here()
            log.event("sharp_probe", offset_um=off, focus=sc.c["focus"], wd=sc.ro["stage"]["wd"], pixel=f.pixel, shape=b, verdict=v)
            print("offset %+.0f um: focus - wd %.1f um, size %.2f x %.2f um, %.1f nm/px ->" % (
                off, (sc.c["focus"] - sc.ro["stage"]["wd"]) * 1e6, b[0] * 1e6, b[1] * 1e6, f.pixel * 1e9), v.get("reason"), flush=True)
            if v.get("correct") or v.get("status") not in (None, "open"):
                break
    finally:
        if not sc.ro.get("touchAlarm"):
            print("slot:", _release(s, TASK, "locate"))


if __name__ == "__main__":
    main()
