"""Signal: bring the beam from the deliberately bad start state to enough electrons per pixel.

A challenge starts at about 4 kV, low beam current and a short dwell: roughly 4 electrons per pixel, which is
almost pure shot noise. Live (2026-12-15) hv 15000 V with spot 8 raised the current from 1.1 pA to 4.9 pA, and the
panel read-out from 4.0 to 18.4 e-/px at the same dwell. Electrons per pixel = I * dwell / e, so more dwell gives
more electrons in proportion. The frame time grows much slower than the dwell (measured at 1024x768: 1.06 s at
0.6 us, 1.30 s at 1 us, 1.83 s at 3 us, about 0.48 s per factor e), so dwell is the cheap way to more signal.

Only hv, spot and dwell are ever written here, and only those that exist in ``scope.limits`` (a challenge can lock
or hide controls). Stage controls (stageX, stageY, wd, tilt, rot) are never touched.
"""
import math
import re

Q = 1.602e-19                  # C, electron charge
SPOT_STEP = 1.75               # beam current factor per spot number (0.52 pA at spot 4 to 4.9 pA at spot 8, 15 kV)
HV_EXPONENT = 0.3              # beam current ~ hv ** 0.3 (1.1 pA at 4 kV spot 6 and 4.9 pA at 15 kV spot 8 agree)
FALLBACK_DWELL = 2e-6          # s, used when the beam current cannot be read
TOUCHES = ("hv", "spot", "dwell")


def current(scope):
    """Beam current [A] from the read-outs, or None."""
    i = scope.ro.get("probeCurrent")
    return float(i) if isinstance(i, (int, float)) and i > 0 else None


def electrons_per_px(scope):
    """Electrons per pixel, from probeCurrent and dwell (I * dwell / e); the panel text is only the fallback,
    because it can lag one step behind a control change."""
    i, dwell = current(scope), scope.c.get("dwell")
    if i is not None and dwell:
        return i * float(dwell) / Q
    m = re.search(r"([\d.]+)\s*e.{0,2}/px", str(scope.ro.get("panel", {}).get("spotMeta", "")))
    return float(m.group(1)) if m else None


def _clip(scope, key, value):
    lim = scope.limits.get(key, {})
    lo, hi = lim.get("min"), lim.get("max")
    value = float(value)
    if lo is not None:
        value = max(value, float(lo))
    if hi is not None:
        value = min(value, float(hi))
    return value


def _frame_time(scope):
    """Time of one full-size scan at the current settings [s]; None if unknown."""
    try:
        ft = float(scope.s.readouts()["frameTime"])
    except Exception:
        return None
    if scope.c.get("reduced"):
        ft /= max((float(scope.c.get("rsize", 100)) / 100) ** 2, 1e-3)
    return ft


def dose_rate(scope):
    """Beam current per scanned field area [A/m2 = C/m2/s] from the read-outs (4:3 frame), or None. This, not the
    current or the dwell alone, decides whether a sample charges (docs/CHARGING.md)."""
    i, hfw = current(scope), scope.ro.get("hfw")
    return i / (0.75 * float(hfw) ** 2) if i and hfw else None


def lower_current(scope, steps=1):
    """``steps`` down in beam current: {"spot", "dwell"} with the dwell raised by the same factor, so that the
    electrons per pixel stay about the same. {} when spot or dwell is locked or the spot is at its minimum.
    Nothing is written here (charging fix, operator 2026-12-16: less current, longer exposure)."""
    if "spot" not in scope.limits or "dwell" not in scope.limits or "spot" not in scope.c or not scope.c.get("dwell"):
        return {}
    spot = int(round(_clip(scope, "spot", scope.c["spot"] - steps)))
    if spot >= scope.c["spot"]:
        return {}
    factor = SPOT_STEP ** (scope.c["spot"] - spot)
    return {"spot": spot, "dwell": _clip(scope, "dwell", float(scope.c["dwell"]) * factor)}


def dwell_for(scope, electrons, fallback):
    """The dwell that gives ``electrons`` per pixel at the measured current, within the limits."""
    i = current(scope)
    return _clip(scope, "dwell", electrons * Q / i if i and electrons else fallback)


def boost(scope, target_e=40.0, max_frame_time=2.0, hv=15000.0, spot=8, settle=0.3):
    """Raise the beam signal to about ``target_e`` electrons per pixel with as few writes as possible.

    hv and spot are only raised (never lowered), to ``hv`` and ``spot`` clipped to the control limits, and are
    written together with the dwell in a single write. The dwell is predicted from the current before the change
    (current ~ 1.75 per spot number, ~ hv ** 0.3), so that one write is normally enough, and is capped so that the
    frame time of a full-size scan stays below ``max_frame_time`` (assuming the frame time grows at most in
    proportion to the dwell, which is safe: it grows slower). After a short wait the measured current is read, and
    the dwell is corrected (one more write each, at most two) when the result is more than 30 % below the target or
    the frame time is too long. Nothing is written when hv, spot and dwell are already good. Controls that are
    not in ``scope.limits`` are skipped. Returns {set, electrons_per_px, current, dwell, frame_time, writes,
    skipped, notes}; ``electrons_per_px`` is None when it cannot be read.
    """
    w0, notes, skipped = scope.writes, [], []
    i0, c = current(scope), scope.c
    e0, ft0 = electrons_per_px(scope), _frame_time(scope)
    cap = lambda dwell, ft: dwell * max_frame_time / ft if ft else float("inf")
    plan = {}
    for key, goal in (("hv", hv), ("spot", spot)):
        if key not in scope.limits:
            skipped.append(key)
        elif key in c and float(c[key]) < _clip(scope, key, goal):
            plan[key] = _clip(scope, key, goal)
    if "spot" in plan:
        plan["spot"] = int(round(plan["spot"]))
    if "dwell" not in scope.limits:
        skipped.append("dwell")
    else:
        dwell0 = float(c.get("dwell") or 0)
        if i0 is not None:
            # predicted current after the change, then the dwell that gives the target
            i1 = i0 * SPOT_STEP ** (plan.get("spot", c.get("spot", 0)) - c.get("spot", 0)) * \
                (plan.get("hv", c.get("hv", 1)) / c.get("hv", 1)) ** HV_EXPONENT
            want = target_e * Q / i1
            notes.append(f"predicted {i1 * 1e12:.2f} pA")
        else:
            want = max(dwell0, FALLBACK_DWELL)
            notes.append("beam current is not readable: dwell raised to a fixed value")
        if not plan and e0 is not None and 0.7 * target_e <= e0 and (ft0 is None or ft0 <= max_frame_time):
            want = dwell0                                    # nothing to change: do not write for a few percent
        plan["dwell"] = _clip(scope, "dwell", min(want, cap(dwell0, ft0)) if dwell0 else want)
    plan = {k: v for k, v in plan.items() if k not in c or abs(c[k] - v) > 0.05 * abs(v)}
    if plan:
        scope.set(**plan)
        if settle:
            scope.wait(settle)

    for _ in range(2):
        if "dwell" in skipped:
            break
        e, ft, dwell = electrons_per_px(scope), _frame_time(scope), float(scope.c["dwell"])
        if ft is not None and ft > 1.02 * max_frame_time:
            # in proportion to the dwell, or by the logarithmic law seen live (0.48 s per factor e): the smaller
            new = dwell * min(max_frame_time / ft, math.exp(-(ft - max_frame_time) / 0.48))
        elif e is not None and e < 0.7 * target_e and current(scope):
            new = min(target_e * Q / current(scope), cap(dwell, ft))
        else:
            break
        new = _clip(scope, "dwell", new)
        if abs(new - dwell) <= 0.05 * dwell:
            break
        scope.set(dwell=new)
        if settle:
            scope.wait(settle)
    e, ft = electrons_per_px(scope), _frame_time(scope)
    if e is not None and e < 0.7 * target_e:
        notes.append(f"only {e:.1f} e-/px (target {target_e:g}) within the limits and frame time")
    return {"set": {k: scope.c[k] for k in TOUCHES if k in scope.c and k not in skipped}, "electrons_per_px": e,
            "current": current(scope), "dwell": scope.c.get("dwell"), "frame_time": ft,
            "writes": scope.writes - w0, "skipped": skipped, "notes": notes}
