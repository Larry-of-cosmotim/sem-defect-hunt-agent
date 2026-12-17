"""Pilot: bring the sample closer to the lens without touching it.

The stage Z read-out says where the stage is, not where the top of the sample is, so the gap is
measured: once an image is sharp, the focus value is the lens-to-surface distance at that spot,
sample thickness included. The approach is

1. level()        tilt to flat, so no edge sticks up (tilt is only ever reduced)
2. height_scan()  focus at several spots; the smallest focused distance is the highest known point
3. approach()     move up in stages at the highest point; after each stage refocus and check that
                  the gap shrank by the distance moved, otherwise go back and stop

``min_gap`` is measured from the highest scanned point and is the allowance for what the scan did
not see (loose particles, a fibre, sample outside the stage travel).

NOTE (optimise later): this costs time and writes. Each focus frame is one write, so a 5-point
scan plus a 3-stage approach is roughly 60-90 of the 150 writes of a scored run. Ideas: fewer
points, skip the approach when the probe size already suits the tolerance, reuse the scan frames
for the defect search, set focus and stage in one write.
"""
import math
from dataclasses import dataclass

from . import tune, vision
from .scope import UnsafeMove

SPACER = 3e-3         # m, kept on top of the instrument's minimum working distance (operator: no surface
                      # feature should stand more than 3 mm proud)
MIN_GAP = 6e-3        # m, default measured lens-to-surface gap: 3 mm instrument minimum + SPACER
MAX_STAGE = 1.5e-3    # m, largest single Z move
TOLERANCE = 150e-6    # m, allowed difference between predicted and refocused gap after a stage


@dataclass
class Spot:
    x: float
    y: float
    gap: float         # focused distance [m]
    contrast: float    # focus peak contrast; near 1 means there was nothing to focus on
    ok: bool


def min_gap(scope, spacer=SPACER):
    """Smallest lens-to-surface gap we approach to: the instrument's minimum working distance plus the spacer."""
    return float(scope.ro.get("wdMin", MIN_GAP - SPACER)) + spacer


def level(scope, square=True):
    """Tilt to flat and, with ``square``, turn the scan so the image axes are the stage axes. One write.

    Returns the tilt removed [rad]. The sample itself is not rotated (that would move the target and
    cost time); instead the scan rotation is set to minus the stage rotation, so that a stage step in X
    moves the image along its rows again (see Frame.matrix). The caller should check this with one
    stage step, because scan and stage rotation were only measured separately.
    """
    tilt = float(scope.c.get("tilt", 0.0) or 0.0)
    new = {"tilt": 0.0} if abs(tilt) > 1e-6 else {}
    if square:
        want = -float(scope.c.get("rot", 0.0) or 0.0)
        want = (want + math.pi) % (2 * math.pi) - math.pi
        lim = scope.limits.get("srot", {})
        if want < lim.get("min", -math.pi):
            want += 2 * math.pi
        if abs(want - float(scope.c.get("srot", 0.0) or 0.0)) > 1e-9:
            new["srot"] = want
    # Beam shift moves the image without moving the stage. A run starts with about 10-15 um of it, and a locate
    # answer is the stage position, so it must be zero (found live: 17 um off, verdict "not at the target").
    for k in ("bsX", "bsY"):
        if k in scope.limits and abs(scope.c.get(k, 0.0) or 0.0) > 0:
            new[k] = 0.0
    if new:
        scope.set(**new)
        if "tilt" in new:
            scope.tilt_ceiling = 0.0
    return tilt


def _spots(scope, frame, grid=4):
    """Stage positions of the most textured tile in each quadrant of an overview frame.

    A spot of bare substrate gives no focus peak, so the spots go where there is structure.
    """
    img = frame.img
    h, w = img.shape
    th, tw = h // grid, w // grid
    best = {}
    for i in range(grid):
        for j in range(grid):
            score = vision.sharpness(img[i * th:(i + 1) * th, j * tw:(j + 1) * tw], border=0.0)
            quad = (i >= grid // 2, j >= grid // 2)
            if score > best.get(quad, (0.0,))[0]:
                best[quad] = (score, (j + 0.5) * tw, (i + 0.5) * th)
    lim = scope.limits
    clip = lambda k, v: float(min(max(v, lim.get(k, {}).get("min", -1.0)), lim.get(k, {}).get("max", 1.0)))
    out = []
    for _, u, v in best.values():
        x, y = frame.to_stage(u, v)
        out.append((clip("stageX", x), clip("stageY", y)))
    return out


def _focus(scope, min_contrast, **kw):
    """Focus sweep with the verdict of ``tune.focus_report``: (focus, contrast, ok).

    ``ok`` is the report's own verdict (a real peak above the noise for the robust measure), not a contrast
    threshold, which a shot-noise image can pass by chance. ``min_contrast`` only applies to the gradient measure.
    """
    r = tune.focus_report(scope, min_contrast=min_contrast, **kw)
    return r["focus"], r["contrast"], bool(r["ok"])


def height_scan(scope, mag=300, overview_mag=100, points=None, min_contrast=1.25, coarse=(400e-6, 80e-6),
                fine=(80e-6,)):
    """Focus at the current position, then at one textured spot per quadrant of a low-magnification
    overview. Returns [Spot]; the first is the current position. The stage returns to where it started.

    The stage must be level.
    """
    if abs(scope.c.get("tilt", 0.0) or 0.0) > 1e-6:
        raise UnsafeMove("level the stage before the height scan")
    home = (scope.c.get("stageX", 0.0), scope.c.get("stageY", 0.0))
    scope.set(mag=mag)
    f, c, ok = _focus(scope, min_contrast, steps=coarse)
    out = [Spot(*home, f, c, ok)]
    scope._event("height", x=home[0], y=home[1], gap=f, contrast=c, ok=out[0].ok)
    guess = f
    pts = points if points is not None else _spots(scope, scope.grab(mag=overview_mag))
    scope.set(mag=mag)
    for x, y in pts:
        scope.goto(x, y)
        f, c, ok = _focus(scope, min_contrast, centre=guess, steps=fine)
        out.append(Spot(x, y, f, c, ok))
        if ok:
            guess = f
        scope._event("height", x=x, y=y, gap=f, contrast=c, ok=ok)
    scope.goto(*home)
    scope.set(focus=out[0].gap if out[0].ok else guess)
    return out


def approach(scope, spots, min_gap=None, max_stage=MAX_STAGE, tolerance=TOLERANCE, min_contrast=1.25,
             min_spots=3):
    """Move the stage up until the highest scanned point is ``min_gap`` from the lens.

    Returns {"moved", "gap", "wd", "stages"}. Raises UnsafeMove, after going back one stage, when a
    refocus does not confirm the move.
    """
    min_gap = globals()["min_gap"](scope) if min_gap is None else min_gap
    good = [s for s in spots if s.ok]
    if len(good) < min_spots:
        raise UnsafeMove(f"only {len(good)} of {len(spots)} spots gave a focus peak; the height map is too thin")
    top = min(good, key=lambda s: s.gap)            # highest known point: it sets how far we may go
    ref = max(good, key=lambda s: s.contrast)       # strongest focus peak: the moves are checked here
    here = spots[0]
    gap, at_ref, z0 = top.gap, ref.gap, float(scope.c["wd"])
    z, stages = z0, 0
    if gap - min_gap < 50e-6:
        return {"moved": 0.0, "gap": gap, "wd": z, "stages": 0}
    scope.goto(ref.x, ref.y)
    try:
        while gap - min_gap >= 50e-6:
            step = min(max_stage, gap - min_gap)
            scope.wd_floor = z - step
            scope.set(wd=z - step)
            f, c, ok = _focus(scope, min_contrast, centre=at_ref - step, steps=(80e-6,))
            scope._event("approach", wd=z - step, predicted=at_ref - step, measured=f, contrast=c)
            if not ok or abs(f - (at_ref - step)) > tolerance:
                scope.set(wd=z, focus=at_ref)
                scope.wd_floor = z
                raise UnsafeMove(f"after moving to wd {z - step:.4g} m the focus is at {f:.4g} m (contrast {c:.2f}), "
                                 f"expected {at_ref - step:.4g} m; went back to wd {z:.4g} m")
            z, gap, at_ref, stages = z - step, gap + (f - at_ref), f, stages + 1
    finally:
        scope.wd_floor = float(scope.c["wd"])
        scope.goto(here.x, here.y)
    if here.ok:
        scope.set(focus=here.gap - (z0 - z))
    return {"moved": z0 - z, "gap": gap, "wd": z, "stages": stages}


def quick_approach(scope, gap=None, mag=300, min_contrast=1.5, tolerance=TOLERANCE):
    """Simplified approach (operator, 2026-12-15): one distance estimate from far away, one move, one refocus.

    1. Focus where we are, at the starting (far) distance: the focus value is the gap to the surface.
    2. Move up in a single step so that the gap becomes ``gap`` (the safe spacer above the surface).
    3. Refocus, starting from the previous focus minus the distance moved, and check the result.

    The spacer has to cover everything a single spot cannot see: surface height differences across
    the sample, loose particles, and the error of the first focus. The stage must be level.
    Returns {"moved", "gap", "wd", "stages"}; raises UnsafeMove (after going back) if the refocus disagrees.
    """
    if abs(scope.c.get("tilt", 0.0) or 0.0) > 1e-6:
        raise UnsafeMove("level the stage before the approach")
    gap = min_gap(scope) if gap is None else gap
    scope.set(mag=mag)
    far, c, ok = _focus(scope, min_contrast, steps=(400e-6, 80e-6))
    scope._event("height", x=scope.c.get("stageX"), y=scope.c.get("stageY"), gap=far, contrast=c, ok=ok)
    if not ok:
        raise UnsafeMove(f"no clear focus here (contrast {c:.2f}), so the distance to the sample is unknown")
    z, move = float(scope.c["wd"]), far - gap
    if move < 50e-6:
        return {"moved": 0.0, "gap": far, "wd": z, "stages": 0}
    scope.wd_floor = z - move
    scope.set(wd=z - move, focus=far - move)
    f, c2, ok2 = _focus(scope, min_contrast, centre=far - move, steps=(80e-6,))
    scope._event("approach", wd=z - move, predicted=far - move, measured=f, contrast=c2)
    if not ok2 or abs(f - (far - move)) > tolerance:
        scope.set(wd=z, focus=far)
        scope.wd_floor = z
        raise UnsafeMove(f"after moving to wd {z - move:.4g} m the focus is at {f:.4g} m (contrast {c2:.2f}), "
                         f"expected {far - move:.4g} m; went back to wd {z:.4g} m")
    scope.wd_floor = float(scope.c["wd"])
    return {"moved": move, "gap": f, "wd": z - move, "stages": 1}
