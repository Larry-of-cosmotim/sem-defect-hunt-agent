"""Runs on a challenge. Nothing here submits an answer."""
import json

from . import locate as locate_mod
from . import pilot, signal, survey, tune, vision


def _clip_stage(scope, x, y):
    lim = scope.limits
    clip = lambda k, v: float(min(max(v, lim.get(k, {}).get("min", -float("inf"))),
                                  lim.get(k, {}).get("max", float("inf"))))
    return clip("stageX", x), clip("stageY", y)


def _choose_place(scope, mag, focus_mag, rsize, z_min, notes):
    """Where to focus: stage (x, y) at the most structured spot of a quick low-magnification frame, or None.

    Returns (x, y, z, home_z): the best window, and the significance of the window at the current position.
    Spends one write (the magnification) when the starting magnification is higher than the overview's.
    """
    if mag is not None and mag > 1.5 * 100 and "mag" in scope.limits:
        scope.set(mag=float(max(100, scope.limits["mag"].get("min", 100))))
    over = scope.grab()
    h, w = over.img.shape
    ratio = float(scope.c["mag"]) / focus_mag * rsize / 100            # focus window as a fraction of the frame
    win = (max(32.0, w * ratio), max(24.0, h * ratio))
    best = vision.find_structure(over.img, win, bin=4)
    if not best:
        notes.append("overview too small to search for structure")
        return None
    u, v, z = best[0]
    cu, cv = int(w / 2), int(h / 2)
    hw, hh = int(win[0] // 2), int(win[1] // 2)
    try:
        home_z = vision.structure(over.img[cv - hh:cv + hh, cu - hw:cu + hw], bins=(4,), tiles=1)
    except ValueError:
        home_z = float("-inf")
    if home_z >= z_min and home_z >= 0.6 * z:
        return None, home_z, z
    x, y = over.to_stage(u, v)
    return _clip_stage(scope, x, y), home_z, z


def _stop_charging(scope, notes):
    """An insulating sample charges under the SE detectors: line streaks, a false focus peak and a drifting image
    (live on the metalens, 2026-12-16: 6 to 23 um of drift; `charging` went False at once with the BSE detector, at
    any voltage; the low-vacuum detector charged too and coating is refused in a run). One write, only when the
    instrument reports charging. Returns True when the detector was changed."""
    if not scope.ro.get("charging") or "detector" not in scope.limits or scope.c.get("detector") == "bse":
        return False
    try:
        scope.set(detector="bse")
    except Exception as e:                                # locked or refused: carry on, the notes say so
        notes.append(f"sample is charging and the BSE detector was refused ({str(e)[:60]})")
        return False
    notes.append("sample was charging: switched to the BSE detector")
    return True


def prepare(scope, target_e=40.0, focus_mag=300, rsize=50, z_min=6.0, *, overview=None, quick=False):
    """Make the image usable: level and square up, enough signal, locate the sample, levels, focus. No answer is sent.

    Returns a dict with at least: ok (bool), focus [m], focus_contrast, electrons_per_px (or None),
    writes (used by this call), notes (list of str), located ({"x", "y"} [m] where the sample was found and
    the stage was left, or None) and locate (summary of ``locate.locate``). Stable interface: the agent tool
    layer calls this.

    Order: level and square up (1 write), boost the signal (``signal.boost``, 1-3 writes), ``locate.locate``
    (centre, minimum magnification, focus = wd, 2 frames: about 2 writes), move to the best place and the
    fine-focus magnification (1 write), set levels, focus with the noise-robust sweep at ``focus_mag``
    (``tune.focus_report``), and restore the start magnification and scan size (1 write); the stage stays at the
    located position. ``ok`` means that the focus sweep found a real peak. If locate finds nothing there is no
    sweep: the notes say so, and focus, magnification and stage go back to their start values (1 write).
    """
    w0, notes = scope.writes, []
    c = scope.c
    home = {k: c[k] for k in ("stageX", "stageY", "mag", "focus", "reduced", "rsize") if k in c}
    pilot.level(scope)
    if "res" in scope.limits and c.get("res") != "1024x768":
        scope.set(res="1024x768")                         # a smaller scan arrives pixel-doubled: no noise estimate
        notes.append("scan resolution set to 1024x768")
    if "detector" in scope.limits and c.get("detector") not in (None, "bse"):
        # An insulating sample charges under the SE detector once the beam dwells on it at higher magnification:
        # the frame whites out, shows line streaks and drifts (live on the metalens, 2026-12-16). The instrument only
        # reports `charging` after it has started, so waiting for the flag is too late. BSE did not charge at 1-15 kV.
        try:
            scope.set(detector="bse")
            notes.append("detector set to BSE (the SE detector charges insulating samples)")
        except Exception as e:
            notes.append(f"BSE detector refused ({str(e)[:60]})")
    sig = signal.boost(scope, target_e=target_e)
    notes += sig["notes"] + [f"skipped locked controls: {', '.join(sig['skipped'])}"] * bool(sig["skipped"])
    loc = locate_mod.locate(scope, overview=overview)
    summary = {k: v for k, v in loc.items() if k not in ("blocks", "grids")}
    notes += loc["notes"]
    out = {"ok": False, "focus": None, "focus_contrast": 1.0, "electrons_per_px": signal.electrons_per_px(scope),
           "writes": 0, "notes": notes, "focus_z": 0.0, "levels_ok": False, "located": None, "locate": summary}
    if not loc["ok"]:
        scope.set(**home)                                  # nothing to focus on: back where it was, no sweep
        out.update(focus=scope.c.get("focus"), writes=scope.writes - w0)
        return out
    x, y = loc["best"]
    out["located"] = {"x": x, "y": y}
    move = {"stageX": x, "stageY": y}
    if "mag" in scope.limits:
        move["mag"] = float(focus_mag)
    if scope.ro.get("charging"):  # preserve the original recovery order
        scope.set(**move)
        _stop_charging(scope, notes)
        move = None
    scan = {k: c[k] for k in ("reduced", "rsize") if k in c}
    start_levels = {k: c[k] for k in ("contrast", "brightness") if k in c}
    with tune.small_scan(scope, rsize, move=move):               # one reduced scan for both: no write in between
        levels = tune.auto_levels(scope, rsize=rsize)
        if not levels:
            # A flat window (one plain pad) asks for a huge gain that clips everything brighter than itself, so the
            # "closest" setting is not usable for the rest of the sample: go back to the start levels.
            scope.set(**start_levels)
            notes.append("levels did not converge: start contrast and brightness restored")
        if (quick and rsize == 50 and focus_mag == 300
                and scope.c.get("detector") == "bse" and not scope.ro.get("charging")):
            r = tune.quick_focus(scope, z_min)
        else:
            r = tune.focus_report(scope, steps=(200e-6, 60e-6), n=(9, 5), rsize=rsize, min_z=z_min)
        if r["reason"]:
            notes.append(r["reason"])
        back = {k: home[k] for k in ("mag",) if k in home}   # the stage stays at the located position
        scope.set(**back, **scan)                     # start magnification, original scan size, in the same write
    out.update(ok=bool(r["ok"]), focus=r["focus"], focus_contrast=r["contrast"], writes=scope.writes - w0,
               electrons_per_px=signal.electrons_per_px(scope), focus_z=r["z"], levels_ok=bool(levels),
               structure=out["located"])
    return out


def collect(scope, survey_mag=300, overview_mag=100, step=0.08):
    """``prepare`` (level, signal boost, locate, levels, focus), then save an overview and a full survey.
    No answer is sent.

    The frames go to the run log; they are the real defect images that the offline tools are tuned on.
    Returns a summary dict (also written to the log).
    """
    out = {"start": {k: scope.c.get(k) for k in ("stageX", "stageY", "rot", "tilt", "srot", "wd", "focus", "mag",
                                                  "hv", "spot", "detector", "res")},
           "wdMin": scope.ro.get("wdMin")}
    prep = prepare(scope)                                  # the same first step as the agent's `prepare` tool
    out["prepare"] = {k: v for k, v in prep.items() if k != "locate"}
    f, c = prep["focus"], prep["focus_contrast"]
    out["focus"], out["focus_contrast"], out["gap_minus_wd"] = f, c, (f - scope.c["wd"]) if f is not None else None
    out["levels_ok"] = prep.get("levels_ok")
    if "res" in scope.limits and scope.c.get("res") != "1024x768":
        scope.set(res="1024x768")
    out["probe"] = {k: v for k, v in scope.ro.get("panel", {}).items() if "robe" in v}

    # One stage step of ``step`` field widths checks that the image axes are the stage axes after squaring
    # up. On a finely periodic sample the measured shift is only known modulo the pattern period.
    x0, y0 = scope.c["stageX"], scope.c["stageY"]
    base = scope.grab()
    sx = step * base.ro["hfw"] * (-1 if x0 > 0 else 1)   # towards the middle of the travel
    moved = scope.grab(stageX=x0 + sx)
    du, dv, peak = vision.shift(base.img, moved.img)
    out["geometry_check"] = {"expected_px": sx / base.pixel, "du": du, "dv": dv, "peak": peak}
    scope.set(stageX=x0)

    over = scope.grab(mag=overview_mag)
    out["overview"] = {"frame": scope.log.n - 1 if scope.log else None, "pixel": over.pixel,
                       "stage": over.ro["stage"]}
    first = scope.log.n if scope.log else 0
    tiles = [f.ro["stage"] for f in survey.scan(scope, survey_mag)]
    out["survey"] = {"first_frame": first, "tiles": len(tiles), "mag": survey_mag}
    scope.goto(x0, y0)
    out["writes"], out["budget"] = scope.writes, scope.budget()
    out["touchAlarm"] = scope.ro.get("touchAlarm")
    if scope.log:
        (scope.log.dir / "collect.json").write_text(json.dumps(out, indent=2, default=str))
    return out
