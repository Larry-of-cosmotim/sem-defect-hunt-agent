"""Charge drift: a charging sample slides the whole image, and a locate answer taken from it is off by up to 2 um.

The panel states the size of the shift ("charge drift 1.95 um"), not its direction. During an inspection the drift grows
while the target stays in view, so the target's apparent stage position is a straight line in the drift; its value at zero
drift is the true position. Checked on the three scored locate runs of 2026-12-17: the correction would have been 0.14, 1.47
and 1.86 um, the errors implied by the scores are 0.16, 1.69 and 1.77 um.
"""
import math
import re

import numpy as np
from scipy import ndimage as ndi

UNIT = {"p": 1e-12, "n": 1e-9, "µ": 1e-6, "μ": 1e-6, "u": 1e-6, "m": 1e-3}
OPTICS = ("apX", "apY", "scX", "scY")        # once these are aligned the stigmator and the focus move nothing (0.02 um, 10 runs)


def reading(ro):
    """Charge drift [m] from the stage panel; 0 when it shows none."""
    m = re.search(r"charge drift\s*([\d.]+)\s*(\S)", (ro.get("panel") or {}).get("stageMeta") or "")
    return float(m.group(1)) * UNIT.get(m.group(2), 0.0) if m else 0.0


def centre(frame):
    """(u, v) of the object under the middle of the frame, at half level between it and the surround, or None."""
    s = ndi.gaussian_filter(np.asarray(frame.img, dtype=np.float32), 2)
    h, w = s.shape
    back, mid = np.median(s), np.median(s[h//2-12:h//2+12, w//2-12:w//2+12])
    labels, _ = ndi.label(s > (back + mid) / 2 if mid > back else s < (back + mid) / 2)
    k = labels[h//2, w//2]
    if not k:
        return None
    v, u = ndi.center_of_mass(labels == k)
    return float(u), float(v)


def note(frame, controls, find=centre):
    """One row for ``zero_drift``: (drift, focus, x, y, optics state) or None."""
    at = find(frame)
    if at is None:
        return None
    x, y = frame.to_stage(*at)
    return reading(frame.ro), float(frame.ro["focus"]), float(x), float(y), tuple(round(float(controls.get(k) or 0), 4) for k in OPTICS)


def zero_drift(rows, answer):
    """(corrected (x, y), report). Fits position = offset(optics state) + slope * drift + shift * focus; the correction is slope
    times the last drift. The answer is returned unchanged when the drift is small or the fit is not convincing."""
    rows = [r for r in rows if r]
    out = {"ok": False, "n": len(rows), "drift_um": round(rows[-1][0] * 1e6, 3) if rows else None}

    def no(reason):
        return answer, dict(out, reason=reason)

    if not rows or rows[-1][0] < .03e-6:
        return no("no drift")
    last = rows[-1]
    rows = [r for r in rows if abs(r[1] - last[1]) < 130e-6 and math.hypot(r[2] - last[2], r[3] - last[3]) < 6e-6]
    states = [s for s in dict.fromkeys(r[4] for r in rows) if sum(r[4] == s for r in rows) >= 2]
    rows = [r for r in rows if r[4] in states]
    if len(rows) < len(states) + 4:
        return no("too few views")
    d, f, x, y = (np.array([r[i] for r in rows]) * 1e6 for i in range(4))
    if np.ptp(d) < max(.04, .25 * last[0] * 1e6):
        return no("drift hardly changed")
    m = np.c_[d, (f - last[1] * 1e6) / 100, np.array([[r[4] == s for s in states] for r in rows], dtype=float)]
    keep = np.ones(len(rows), bool)
    for _ in range(3):                                 # drop views where something else was picked
        if np.linalg.matrix_rank(m[keep]) < m.shape[1]:
            return no("fit not determined")
        c, *_ = np.linalg.lstsq(m[keep], np.c_[x, y][keep], rcond=None)
        r = np.hypot(*(np.c_[x, y] - m @ c).T)
        new = r <= max(3 * np.median(r[keep]), .05)
        if (new == keep).all() or new.sum() < len(states) + 4:
            break
        keep = new
    slope, rms = float(np.hypot(*c[0])), float(np.sqrt(np.mean(r[keep] ** 2)))
    out.update(n=int(keep.sum()), slope=round(slope, 3), angle=round(math.degrees(math.atan2(c[0, 1], c[0, 0]))), rms_um=round(rms, 3))
    if not .5 <= slope <= 1.25 or rms > max(.05, .2 * last[0] * 1e6):
        return no("fit not convincing")
    shift = c[0] * last[0]
    out.update(ok=True, shift_um=[round(float(v) * 1e6, 3) for v in shift])
    return (answer[0] - float(shift[0]), answer[1] - float(shift[1])), out
