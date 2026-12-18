"""High-level tools for a small model that operates the microscope.

Each tool does a whole step deterministically, returns a compact JSON-able dict and says what to do next.
The model only makes bounded choices (which candidate, which measurement). It has no way to set raw
controls, move the stage closer (only ``pilot.quick_approach``, called from inside ``inspect`` by code
rules, may do that), exceed the budgets, submit twice, or submit to a scored task unless a human built
the Toolbox with ``allow_scored=True``.
"""
import base64
import io
import json
import math
import re
import time
from dataclasses import dataclass, replace
from statistics import median

import numpy as np
from PIL import Image, ImageDraw

from .. import brief as briefmod
from ..fake import FakeSession
from .. import drift, gaps, hunt, measure, optics, pilot, scout, signal, survey, tune, vision
from ..brief import TaskSpec
from ..scope import UnsafeMove

# Default cost of one tool call: (actions, seconds). Replaced by 1.25 x what was observed after the first call.
ESTIMATE = {"prepare": (60, 100.0), "survey": (25, 40.0), "inspect": (30, 60.0), "measure": (4, 20.0),
            "submit": (2, 5.0)}
KINDS = {"diameter": "diameter", "side_length": "side length"}
# Edge definitions of a particle's diameter (name in "definitions_um" -> field of measure.EdgeFit). On a soft edge they
# differ by far more than the tolerance, and only the server's verdict says which one it calls the diameter.
EDGE_DEFINITIONS = {"model": "diameter", "local_half": "local_half", "gradient": "gradient",
                    "centre_half": "centre_half", "foot": "foot"}
REPORTED_DEFINITION = "model"   # NOT calibrated yet: set it from the verdicts of scripts/diameter_calibrate.py
# Largest (max - min) / median of the three scans, as a part of the relative tolerance. On the soft real particle single
# scans spread 1.3 to 2.6 % while the medians of three measurements agreed to 0.2 % (live, 2026-12-16).
SCAN_SPREAD_PART = 0.75
# Least roundness (smallest / largest second-moment radius) a diameter is reported for. The real particle, a slightly
# irregular dome, read 0.90 to 0.93 (live, 2026-12-16), so 0.9 sat inside its own scatter. 0.85 is about an ellipse of
# axis ratio 1.18 (synthetic: 1.1 gives 0.91, 1.2 gives 0.83), where the area and mean-axis diameters still agree to
# well under 1 %. It is not a shape test: a square reads 0.99.
MIN_ROUNDNESS = 0.85
_ELONGATED = ("crack", "track", "line", "wire", "trench", "groove", "scratch")
DIAMETER_CENTRE_PX = 38.0                       # 5 % of the 768 px frame height; only for diameter tasks
MAX_FAILED = 6                                  # failed inspections allowed before the tools say give_up_reason
REPEATS = 4                                     # this many look-alikes = a pattern, not a defect
DUST_M = 3e-6                                   # objects this small or smaller are dust, not a "large" particle
_COMPACT = ("particle", "dot", "pillar", "speck", "cone", "hole", "bead", "sphere", "grain")
SAFE_KEYS = {"mag", "stageX", "stageY"}          # the only controls the tools set themselves
# Charging (docs/CHARGING.md): the only other controls written are spot (down), dwell (up) and, to clear, mag.
CHARGE_STEPS = 2                # current steps per run; each is a factor of about 1.75
CHARGE_MAG = 300                # the field the beam rests on while the sample discharges
CHARGE_WAIT = 8                 # s, longest wait per step (seen live: gone after about 3 s at mag 300)
# Charge builds with the current per field area and leaks away in some seconds; insulating objects raise the flag after
# a few seconds at 0.0019 C/m2/s and up. At this rate they stay at about half the onset. A diameter is therefore measured
# at a field wide enough for that, with the particle at least MEASURE_PX across (saved frames: same diameter at 80 px).
# True / measured particle diameter, bracketed with practice verdicts on four samples (2026-12-17, scripts/bracket_size.py):
# over 1.022 (4.3 um), over 1.022 (10.0 um), under 1.027 (8.5 um), 1.032 to 1.037 (9.7 um). The edge fit sits inside the rim.
DIAMETER_CORRECTION = 1.028
GAP_FOCUS_PIXEL = 27e-9         # m: focus and centring of a gap particle
GAP_FINAL_PIXEL = (17e-9, 30e-9)        # m: at submission, size / 21 within these limits
SAFE_DOSE_RATE = 7e-4           # C/m2/s
MEASURE_PX = 80


class _Charging(Exception):
    """The target still charges at the lowest current this run may use."""


def _tool(name, description, properties=None, required=()):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": list(required)}}}



def pick_dark_on_bright(img, pixel, expected, narrow, loose=False):
    """A dark object on a bright field (a crack in a pad, a bare square in a lens) near the frame centre, as a scout
    candidate with (u, v) at the centre of its bounding box, or None. ``expected``: its long dimension [m];
    ``narrow``: its short one [m], which sets the smoothing. The generic blob picker cannot see such an object: it is as
    dark as the substrate around the structure, so it is not an outlier of the whole frame.

    The threshold is half way between the bright field and the darkest smoothed level in a window around the centre.
    Dark areas that reach the edge of the search window (the substrate beside the structure) are left out.
    """
    from scipy import ndimage as ndi
    H, W = img.shape
    L, n = expected / pixel, max(narrow / pixel, 1.0)
    f = int(max(1, min(8, n // 12)))                       # bin so that the narrow dimension stays >= 12 px
    a = img[:H // f * f, :W // f * f].astype(np.float32).reshape(H // f, f, W // f, f).mean((1, 3))
    a = ndi.gaussian_filter(a, max(1.0, 0.15 * n / f))
    h, w = a.shape
    half = int(min(max((2.0 if loose else 1.5) * L / f, 40), 0.48 * min(h, w)))
    y0, x0 = h // 2 - half, w // 2 - half
    win = a[y0:y0 + 2 * half, x0:x0 + 2 * half]
    # the bright field may fill less than half the window (a lens with substrate around it), and a crack is about
    # 1 % of it: so the 90th percentile for the field and the 0.3rd for the dark level, not the median and the minimum
    # Levels come from a tight window (1.5 x the long dimension), which holds the object and the field next to it but
    # little of the substrate beyond the structure: the substrate can be much darker than a shallow crack.
    t = int(min(max(0.75 * L / f, 12), half))
    tight = a[h // 2 - t:h // 2 + t, w // 2 - t:w // 2 + t]
    bright, dark = float(np.percentile(tight, 90)), float(np.percentile(tight, 0.3))
    if bright - dark < 0.08 * max(bright, 1e-9):
        return None
    lab, k = ndi.label(win < (bright + dark) / 2)
    best = None
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        ys, xs = sl
        if ys.start == 0 or xs.start == 0 or ys.stop == 2 * half or xs.stop == 2 * half:
            continue                                       # reaches the window edge: substrate, not the defect
        bw, bh = (xs.stop - xs.start) * f, (ys.stop - ys.start) * f
        size, area = max(bw, bh), int((lab[sl] == i).sum()) * f * f
        if not (0.25 if loose else 0.4) * L <= size <= (4.0 if loose else 2.5) * L or area < 0.2 * L * n:
            continue
        u = (x0 + (xs.start + xs.stop) / 2) * f - 0.5
        v = (y0 + (ys.start + ys.stop) / 2) * f - 0.5
        dist = math.hypot(u - W / 2, v - H / 2)
        if best is None or dist < best[0]:
            best = (dist, u, v, bw, bh, area, xs, ys)
    if best is None:
        return None
    _, u, v, bw, bh, area, xs, ys = best
    if max(bw, bh) <= 1.5 * min(bw, bh) and area >= 0.6 * bw * bh:    # a compact blob; a crack keeps the mask's centre
        u, v = _edge_centre(img, u, v, bw, bh, 1.5 * f + 2)
    box = ((x0 + xs.start) * f, (y0 + ys.start) * f, (x0 + xs.stop) * f, (y0 + ys.stop) * f)
    return scout.Candidate(float(u), float(v), (bw, bh), (bw * pixel, bh * pixel), REGION_SCORE, ("regions:pick",), -1,
                           -(bright - dark), max(bw, bh) / max(1, min(bw, bh)), area, False, box)


def _edge_centre(img, u, v, bw, bh, reach):
    """Centre of a compact dark object from its four edges at full resolution; (u, v) comes from a binned mask.

    The binned mask's box moves in steps of half a bin (4 px at a 192 px square), coarser than the 3 px centring
    limit, so centring passed or failed by chance (live, 2026-12-16: 3.5 to 5.7 px off a square already centred).
    Per axis: the median profile across the middle 60 % of the object (scan line streaks and lens rings drop out),
    then the steepest fall and rise within ``reach`` of the coarse edges. An axis without both edges, or whose edge
    distance disagrees with the mask's size, keeps the coarse value.
    """
    from scipy import ndimage as ndi
    out = []
    for a, c, o, size, across in ((img, u, v, bw, bh), (img.T, v, u, bh, bw)):
        band = a[int(max(0, o - 0.3 * across)):int(o + 0.3 * across) + 1]
        lo = int(max(0, c - size / 2 - reach - 6))
        line = np.median(band[:, lo:int(c + size / 2 + reach + 7)].astype(np.float32), axis=0)
        slope = np.gradient(ndi.gaussian_filter1d(line, 2.0))
        edges = []
        for guess, sign in ((c - size / 2, -1), (c + size / 2, 1)):          # falling edge, then rising edge
            i0, i1 = max(1, int(guess - reach) - lo), min(len(slope) - 1, int(guess + reach) - lo + 2)
            if i1 - i0 < 3:
                break
            i = i0 + int(np.argmax(sign * slope[i0:i1]))
            l, m, r = sign * slope[i - 1:i + 2]
            if m <= 0 or l > m or r > m:                                     # no peak inside the search range
                break
            curve = l - 2 * m + r
            edges.append(lo + i + (0.5 * (l - r) / curve if curve < 0 else 0.0))
        ok = len(edges) == 2 and abs(edges[1] - edges[0] - size) <= reach
        out.append(float(sum(edges) / 2) if ok else float(c))
    return out[0], out[1]


REGION_SCORE = 1e6          # a detection inside the structure the task names outranks every generic one


def pick_bright_on_dark(img, pixel, expected, narrow, loose=False):
    """The mirror of ``pick_dark_on_bright``: a bright object on a darker field (the unetched square in a lens)."""
    a = np.asarray(img, np.float32)
    c = pick_dark_on_bright(float(a.max()) - a, pixel, expected, narrow, loose)
    return replace(c, polarity=1, contrast=-c.contrast) if c else None


def _square_polarity(desc):
    """Which lens square the task means: -1 darker than the lens, +1 brighter, 0 unknown (keep both).

    BSE frames of 2026-12-16 (docs/LENS_SQUARES.md), level = (square - lens) / (lens - substrate):
    film and pillars missing: -0.45 to -0.52, three samples, confirmed by correct verdicts;
    unetched (flat film): +1.3 (clipped white), one sample, by eye and physics only, no verdict yet.
    """
    if "unetched" in desc:                  # first: "unetched" contains "etched"
        return 1
    return -1 if "missing" in desc or "etched" in desc else 0


def _from_region(c):
    """True for a scout candidate that came from the region detector, not from the generic blob search."""
    return any(x.startswith("regions:") for x in getattr(c, "sources", ()))


def _gap_task(desc):
    return all(word in desc for word in ("particle", "gap", "fingers"))


def _region_task(desc):
    """True when the region detector is what finds the task's target: a crack in a pad, a square on a lens. (Other
    tasks that mention a lens, such as the pillar angle, only get its blobs as extra candidates.)"""
    return ("crack" in desc and "pad" in desc) or ("lens" in desc and "square" in desc)


def _region_candidates(img, pixel, desc, *, tracking=False, gap_scores=None, faint=False):
    """Task-specific detections (``semhunt.regions``) as scout candidates: find the structure the task names, then
    the defect inside it. A crack in a pad for "crack ... pad"; for "lens", a square inside the disc of the polarity
    ``_square_polarity`` gives (or, if the task does not say square, any dark blob). Empty for every other task, and whenever nothing is found."""
    from semhunt import regions
    H, W = img.shape
    out = []

    def add(u, v, w, h, aspect, contrast, conf, source, border, polarity=-1):
        half = max(w, h) / 2 + 2
        box = (int(max(0, u - half)), int(max(0, v - half)), int(min(W, u + half + 1)), int(min(H, v + half + 1)))
        w, h = max(1, round(w)), max(1, round(h))
        out.append(scout.Candidate(float(u), float(v), (w, h), (w * pixel, h * pixel),
                                   REGION_SCORE * (0.5 + conf) * (0.65 if border else 1.0), (source,), polarity,
                                   polarity * abs(float(contrast)), float(aspect), w * h, bool(border), box))
    try:
        if _gap_task(desc):
            opts = {"tracking": True, "min_snr": 15, "min_z": 5} if tracking else {}
            if faint:
                opts = {"min_z": 4.5, "merge_z": 6}
            for b in regions.find_gap_particles(img, pixel, **opts):
                add(b.u, b.v, b.size_px, b.size_px, 1., b.contrast, b.confidence,
                    "regions:gap", False, 1 if b.contrast > 0 else -1)
                if gap_scores is not None:
                    gap_scores[b.u, b.v] = b.z
        elif "crack" in desc and "pad" in desc:
            for k in regions.find_cracks(img, pixel):
                add(k.u, k.v, k.width_px, k.length_px, k.length_px / max(k.width_px, 1.0), k.contrast * k.pad.level,
                    k.confidence, "regions:crack", k.pad.touches_border)
        if "lens" in desc:
            # never the lens's own central zone: it was submitted as "the square" (run 20261216-061849)
            blobs = [b for b in regions.find_lens_defects(img, pixel) if not b.central]
            if "square" in desc:
                want = _square_polarity(desc)
                blobs = [b for b in blobs if b.shape == "square" and b.level * want >= 0]
            else:
                blobs = [b for b in blobs if b.level < 0]
            for b in blobs:
                add(b.u, b.v, b.size_px, b.size_px, 1.0, b.contrast * (b.disc.level - b.disc.background),
                    b.confidence, "regions:" + b.shape, b.touches_border, 1 if b.level > 0 else -1)
    except Exception:                     # a detector fault must not stop the survey; the generic list remains
        return out
    return out


class Toolbox:
    def __init__(self, scope, brief, log=None, *, allow_scored=False, use_dino=False, survey_mag=300,
                 refocus=True, approach_below=0.1e-6, vision=False, max_list=8, suggest=True):
        self.scope, self.log = scope, log
        self.spec = brief if isinstance(brief, TaskSpec) else briefmod.parse(brief)
        self.allow_scored, self.use_dino, self.survey_mag = allow_scored, use_dino, survey_mag
        self.refocus, self.approach_below, self.vision, self.max_list = refocus, approach_below, vision, max_list
        self.suggest = suggest          # False: list in survey order with no suggestion (a harder test of the model)
        self.est = dict(ESTIMATE)
        self.prepare_tries = 0
        self._overview = []
        self._wire_review = None
        self.prepared = self.surveyed = self.approached = False
        self.read = False
        self.cands: dict[int, dict] = {}
        self.tried = set()            # candidate ids already inspected (or refused as the wrong object)
        self.sharp_retry = None       # id that may be inspected once more after failing only on sharpness
        self._region_pick = None      # narrow dimension [m] of a region candidate under inspection, else None
        self._region_bright = False   # that candidate is brighter than the structure around it
        self.failed = 0               # inspections that ended with "not this one"
        self.charge_steps = 0         # beam current steps taken because of charging
        self._watch_charging = False  # true while inspect runs
        self.words = {}               # what the task words ask for: large/small/elongated/compact
        self.inspected = None         # dict of the last successful or failed inspect
        self.measured = None
        self.measure_tries = 0
        self.submitted = None         # the answer dict once sent
        self.verdict = None
        self.gave_up = None
        self.images: list[bytes] = []
        self.counts = {"calls": 0, "errors": 0}
        self._frame = None
        self._wall_budget = isinstance(brief, dict) and brief.get("timing") == "wall"
        self._t0 = self._used()

    # ------------------------------------------------------------------ schemas
    def _cone_task(self):
        return (self.spec.challenge_id in ("try-hunt-cone-angle", "hunt-cone-angle")
                and self.spec.answer_type == "measure" and self.spec.quantity == "angle")

    def _measure_cone(self):
        from ..cone_collect import GuardedScope, flat_measure
        if not self.read or self.scope.writes or self.measure_tries:
            return self._error("requires fresh cone task after read_task", ["give_up_reason"])
        self.measure_tries += 1
        seconds, actions = self._left()
        self.scope._check_alarm()
        if seconds < 330 or actions < 145:
            return self._error("insufficient cone reserve", ["give_up_reason"])
        self.scope = GuardedScope(self.scope.s, self.log, max_writes=140, max_seconds=515)
        result = flat_measure(self.scope)
        if not result.get("ok") or not result.get("relative", math.inf) <= .08:
            return self._error(result.get("error", "unreliable cone fit"), ["give_up_reason"])
        self.inspected = dict(ok=True, id=1)
        self.measured = dict(result, value_rad=result["angle"])
        return dict(self.measured, id=1, next=["submit"])

    def schemas(self):
        kinds = sorted(KINDS)
        schemas = [
            _tool("read_task", "Read the task in plain words: what to find or measure, the tolerance, where to "
                  "look, what to ignore, and the budgets. Call this first."),
            _tool("prepare", "Make the image usable (level the stage, set signal levels, focus). Takes one call. "
                  "Needed before survey."),
            _tool("survey", "Scan the whole sample at low magnification and return a numbered short list of "
                  "candidate objects with size, brightness, shape and location. Needed before inspect."),
            _tool("inspect", "Go to one candidate, zoom in, focus, centre it and check it. Returns its measured "
                  "size and whether it passes the checks. Needed before measure or submit.",
                  {"candidate_id": {"type": "integer", "description": "number from the survey list"}},
                  ["candidate_id"]),
            _tool("measure", "Measure the inspected target (only for measure tasks). Returns a value with a "
                  "quality flag.",
                  {"kind": {"type": "string", "enum": kinds, "description": "what to measure"}}, ["kind"]),
            _tool("status", "Show time and actions used and left, and what has been done so far."),
            _tool("submit", "Send the final answer. Works once only and only after a successful inspect (and "
                  "measure for measure tasks). There is no second try.",
                  {"candidate_id": {"type": "integer", "description": "the id you inspected"}}, ["candidate_id"]),
            _tool("give_up_reason", "Stop without submitting, with the reason. Use when no candidate matches, "
                  "checks keep failing, or the budget is nearly spent.",
                  {"text": {"type": "string", "description": "why you stop"}}, ["text"]),
        ]
        if self._cone_task():
            schemas = [x for x in schemas if x["function"]["name"] in
                       ("read_task", "status", "give_up_reason", "submit")]
            schemas.append(_tool("measure_cone", "Level, survey, inspect and measure pillar taper in radians."))
        return schemas


    def tool_names(self):
        return [s["function"]["name"] for s in self.schemas()]

    @property
    def finished(self):
        return self.submitted is not None or self.gave_up is not None

    def take_images(self):
        out, self.images = self.images, []
        return out

    # ------------------------------------------------------------------ calling
    def call(self, name, arguments=None):
        """Run one tool. Never raises: every problem comes back as an error result for the model."""
        self.counts["calls"] += 1
        # the operator's rule: any touch alarm is a stop. Once seen, every tool except the give-up is refused for the rest of
        # the run (the scope already aborts the call in which the alarm appears).
        if getattr(self, "alarm", False) and name != "give_up_reason":
            return {"ok": False, "error": "touch alarm: the run is stopped; no further instrument action is allowed",
                    "next": ["give_up_reason(text=touch alarm)"]}
        result = self._dispatch(name, arguments)
        if (getattr(self.scope, "ro", None) or {}).get("touchAlarm") and not getattr(self, "alarm", False):
            self.alarm = True
            if self.log:
                self.log.event("agent_alarm_stop", tool=name)
            if name != "give_up_reason":
                return {"ok": False, "error": "touch alarm: the run is stopped; no further instrument action is allowed",
                        "next": ["give_up_reason(text=touch alarm)"]}
        if not result.get("ok", True) and not result.get("rejected"):
            self.counts["errors"] += 1
        if result.get("rejected"):         # "not this one": name the next untried candidate, best first, or stop
            choices = self._choices()
            steps = [x for x in result.get("next", []) if x != "give_up_reason"]
            if choices and "inspect again" not in steps:
                steps = ["inspect another candidate"]
            elif not choices and "inspect again" not in steps:
                steps = ["give_up_reason"]
            result["next"] = steps
            if not choices and "inspect again" not in steps:
                result["message"] = ("no candidate left that fits the task, or too many inspections failed"
                                     if self.failed < MAX_FAILED else f"{self.failed} inspections failed")
        if "next" in result:
            result["next"] = list(dict.fromkeys(self._concrete(x) for x in result["next"]))
        return result

    def _untried(self):
        """Untried candidate ids, best first, whether or not they fit the task words."""
        return [i for i in sorted(self.cands, key=lambda i: -self.cands[i]["rank"]) if i not in self.tried]

    def _choices(self):
        """Untried candidate ids that fit the task words, best first."""
        if self.failed >= MAX_FAILED:
            return []                 # the tools bound the number of inspections, not the model
        return [i for i in self._untried() if self._fit(i)[0]]

    def _concrete(self, step):
        """Turn a next-step word into the exact call a small model should make, with real argument values."""
        cid = self.inspected.get("id") if self.inspected else None
        untried = self._choices()
        want = (self.spec.quantity or "diameter").replace(" ", "_")
        known = {"prepare": "prepare()", "survey": "survey()", "status": "status()",
                 "measure": f"measure(kind={want})", "submit": f"submit(candidate_id={cid})",
                 "give_up_reason": "give_up_reason(text=<the reason>)",
                 "inspect": f"inspect(candidate_id={untried[0] if untried else '<an id from the list>'})",
                 "inspect another candidate": f"inspect(candidate_id={untried[0]})" if untried
                 else "give_up_reason(text=<no candidate matched>)",
                 "inspect again": f"inspect(candidate_id={cid})"}
        return known.get(step, step)

    def _dispatch(self, name, arguments):
        arguments = arguments if arguments is not None else {}
        schemas = {s["function"]["name"]: s["function"]["parameters"] for s in self.schemas()}
        if name not in schemas:
            return self._error(f"unknown tool {name!r}", [f"call one of: {', '.join(schemas)}"])
        args, problem = _validate(arguments, schemas[name])
        if problem:
            return self._error(f"bad arguments for {name}: {problem}", [f"call {name} again with valid arguments"])
        if self.finished and name not in ("status", "read_task"):
            return self._error("the run is finished; nothing more can be done", [])
        try:
            result = getattr(self, "_" + name)(**args)
        except UnsafeMove as e:
            result = self._error(f"safety guard refused: {e}", ["do not retry the same step; "
                                                                "give_up_reason if nothing else is possible"])
        except Exception as e:                     # a tool bug must not end the run
            result = self._error(f"{name} failed: {type(e).__name__}: {e}", ["try a different step, or "
                                                                              "give_up_reason"])
        return result

    def _error(self, message, next_steps):
        return {"ok": False, "error": message, "next": next_steps, "left": self._left_text()}

    # ------------------------------------------------------------------ budget
    def _used(self):
        run = self._snapshot = None
        start = time.monotonic()
        try:
            run = self.scope.budget()
        except Exception:
            pass
        t = float(self.scope.ro.get("t", 0.0))
        a = int(self.scope.writes)
        if run:
            t, a = float(run.get("time_used", t)), max(a, int(run.get("actions_used", a)))
            if self._wall_budget and run.get("timing", "wall") == "wall" and "time_used" in run and "actions_used" in run:
                self._snapshot = start, t, a, self.scope.writes
        return t, a

    def _room(self, seconds, actions):
        """Prove a loop reserve without a state trip. Never use estimates for model reports.

        Count even queueing, from BEFORE the state request, plus every local write since.
        Re-sync periodically (runner timeout) and whenever the bound could refuse a step.
        """
        if self._snapshot:
            start, t, a, writes = self._snapshot
            elapsed = time.monotonic() - start
            delta = self.scope.writes - writes
            if 0 <= elapsed < 20 and 0 <= delta < 8:
                lt, la = self._left((t + elapsed + 1, a + delta))
                if lt >= seconds and la >= actions:
                    return True
        lt, la = self._left()
        return lt >= seconds and la >= actions

    def _left(self, used=None):
        t, a = self._used() if used is None else used
        b = self.spec.budget
        return (float(b["time"]) - t if b.get("time") else math.inf,
                int(b["actions"]) - a if b.get("actions") else math.inf)

    def _left_text(self, used=None):
        t, a = self._left(used)
        return {"seconds": None if math.isinf(t) else round(t), "actions": None if math.isinf(a) else int(a)}

    def _later(self, tool):
        """Steps that still have to fit after ``tool`` for a safe finish."""
        order = ["prepare", "survey", "inspect"] + (["measure"] if self.spec.answer_type == "measure" else []) + \
                ["submit"]
        i = order.index(tool)
        later = order[i + 1:]
        if self.inspected and self.inspected.get("ok") and tool in ("prepare", "survey", "inspect"):
            later = [s for s in later if s not in ("survey", "inspect")]
        return later

    def _guard(self, tool, before):
        """None if the budget allows ``tool`` and a safe finish after it, else the refusal result."""
        left_t, left_a = self._left(before)
        steps = [tool] + self._later(tool)
        need_a = sum(self.est[s][0] for s in steps)
        need_t = sum(self.est[s][1] for s in steps)
        if left_a >= need_a and left_t >= need_t:
            return None
        ready = bool(self.inspected and self.inspected.get("ok")
                     and (self.spec.answer_type != "measure" or (self.measured and self.measured["ok"])))
        return {"ok": False, "error": f"budget too low for {tool}: it and a safe finish need about {need_a} "
                f"actions and {need_t:.0f} s, left {self._left_text(before)['actions']} actions and "
                f"{self._left_text(before)['seconds']} s",
                "next": ["submit"] if ready else ["give_up_reason"], "left": self._left_text(before)}

    def _spent(self, tool, before):
        t, a = self._used()
        dt, da = t - before[0], a - before[1]
        d_a, d_t = ESTIMATE[tool]
        self.est[tool] = (max(da * 1.25, d_a * 0.5), max(dt * 1.25, d_t * 0.5))
        return self._left_text((t, a))

    # ------------------------------------------------------------------ tools
    def _read_task(self):
        s = self.spec
        self.read = True
        out = {"ok": True, "goal": _goal(s), "target": s.target_description, "answer": s.answer_type,
               "tolerance": _tolerance_text(s), "where": s.region_hint or "anywhere on the sample",
               "ignore": s.ignore or ["dust and tiny specks"], "facts": s.stated_facts,
               "min_target_px": s.min_target_px or 15,
               "budget": {k: v for k, v in s.budget.items() if v},
               "submit_enabled": (not s.scored) or self.allow_scored,
               "next": ["prepare"]}
        if s.answer_type == "measure":
            if self._cone_task():
                out.update(next=["measure_cone"], cone=True)
            out["quantity"] = s.quantity
            out["unit"] = s.quantity_unit
        if s.answer_type == "align":
            out["ok"], out["error"], out["next"] = False, "align tasks are not supported by these tools", \
                ["give_up_reason"]
        out["left"] = self._left_text()
        return out

    def _prepare(self):
        if self.prepared:
            return {"ok": True, "message": "already prepared", "next": ["survey"], "left": self._left_text()}
        if self.prepare_tries >= 2:
            return self._error("prepare failed twice", ["give_up_reason"])
        before = self._used()
        refuse = self._guard("prepare", before)
        if refuse:
            return refuse
        self.prepare_tries += 1
        self._overview.clear()
        if self._quick_task():
            r = hunt.prepare(self.scope, overview=self._overview, quick=True)
        else:
            r = hunt.prepare(self.scope)
        left = self._spent("prepare", before)
        self.prepared = bool(r.get("ok"))
        out = {"ok": self.prepared, "focus_contrast": round(float(r.get("focus_contrast") or 0), 2),
               "electrons_per_px": r.get("electrons_per_px"), "actions_used": r.get("writes"),
               "notes": r.get("notes", [])}
        if self.prepared:
            out["message"] = "image is levelled, has signal and is focused"
            out["next"] = ["survey"]
        else:
            out["error"] = "the image is still not usable (no clear focus peak)"
            out["next"] = ["prepare"] if self.prepare_tries < 2 else ["give_up_reason"]
        out["left"] = left
        return out

    def _gap_search(self, frames, keep):
        from semhunt import gaps

        sc = self.scope
        seconds, actions = self._left()
        if seconds < 350 or actions < 65:
            return 0, True
        mag, tiles = gaps.plan(sc, frames, {"notes": []}, actions - 45 - gaps.FOCUS_WRITES, overlap=.2)
        if not tiles:
            return 0, False
        sc.set(mag=mag, stageX=tiles[0]["x"], stageY=tiles[0]["y"])
        gaps.refocus(sc, {})
        count = 0
        weak = []
        faint_first = []
        rejected = getattr(self, "_gap_rejected", [])

        def room(n=1, factor=1):
            return self._room(300 + n * (2 + factor * sc.ro["frameTime"]), 46)

        def record(f, target=None, *, averaged=False):
            scores = {}
            for c in _region_candidates(f.img, f.pixel, self._desc(), gap_scores=scores, faint=target is None):
                x, y = f.to_stage(c.u, c.v)
                z = scores[c.u, c.v]
                if any(math.hypot(x - p[0], y - p[1]) < 1e-6 for p in rejected):
                    continue
                hit = dict(c=c, x=x, y=y, span=float(np.ptp(np.percentile(f.img, [2, 98]))) or 1.,
                           pixel=f.pixel, frame=f.img, linked=False, clutter=0, gap_z=z)

                def agrees(prev, radius=.45e-6):
                    return (prev["frame"] is not f.img and prev["c"].polarity == c.polarity
                            and math.hypot(prev["x"]-x, prev["y"]-y) < radius
                            and .5 <= max(c.size_m)/max(prev["c"].size_m) <= 2)

                # Below the normal line threshold, only match bright peaks
                # across disjoint passes. Never trigger a zoom from one or
                # accept two overlapping first-pass tiles as confirmation.
                if averaged and any(agrees(prev, .25e-6) for prev in faint_first):
                    keep.append(hit)
                elif z is not None and z < 6:
                    if c.polarity > 0 and not averaged:
                        faint_first.append(hit)
                elif target is not None:
                    if agrees(target):
                        keep.append(hit)
                # A hit without a line response lies in a wide gap, where no particle has been so far: a noise speck
                # with SNR 12 ended a search there (105233). Only a very strong one counts without a second view.
                elif (z is None and c.score >= REGION_SCORE * (.5 + 20 / 30)) or (z or 0) >= 9 or any(map(agrees, weak)):
                    keep.append(hit)
                else:
                    weak.append(hit)

        for tile in tiles[:gaps.MAX_TILES]:
            if not room():
                return count, True
            f = sc.grab(stageX=tile["x"], stageY=tile["y"])
            count += 1
            if sc.ro.get("charging"):
                return count, True
            record(f)
            # As on the averaged pass, hand an accepted hit to inspect now.
            # A slow stage move can consume the runner's remaining wall time
            # even when the simulator reports ample time (131916).
            if keep:
                return count, count < len(tiles)

        # Two NEW frames form an independent observation. Never count an
        # average containing the original weak detection as corroboration.
        if not keep and not weak:
            for tile in reversed(tiles[:gaps.MAX_TILES]):
                if not room(2):
                    return count, True
                f = sc.grab(stageX=tile["x"], stageY=tile["y"])
                count += 1
                if sc.ro.get("charging") or not room():
                    return count, True
                other = sc.grab()
                count += 1
                if sc.ro.get("charging"):
                    return count, True
                f.img = (f.img.astype(float) + other.img) / 2
                record(f, averaged=True)
                if keep:
                    break

        if weak and not keep:
            target = max(weak, key=lambda h: h["gap_z"] or 0)
            zoom = min(2600, sc.limits["mag"]["max"])
            rate = signal.dose_rate(sc)
            if not rate:
                return count, True
            ratio = rate / SAFE_DOSE_RATE * (zoom / sc.ro["mag"])**2
            less = signal.lower_current(sc, steps=math.ceil(math.log(ratio, signal.SPOT_STEP))) if ratio > 1 else {}
            factor = signal.SPOT_STEP ** (sc.c["spot"] - less["spot"]) if less else 1
            if ratio > factor or not room(factor=factor):
                return count, True
            f = sc.grab(mag=zoom, stageX=target["x"], stageY=target["y"], **less)
            count += 1
            if sc.ro.get("charging"):
                return count, True
            record(f, target)
        return count, len(tiles) > gaps.MAX_TILES

    def _search_gaps_again(self, cand):
        """After a rejected gap candidate: once more through the gaps without that place, while the budget allows it."""
        seconds, actions = self._left()
        if not _gap_task(self._desc()) or getattr(self, "_gap_again", False) or not getattr(self, "_gap_frames", None) \
                or seconds < 380 or actions < 78:
            return False
        self._gap_again = True
        self._gap_rejected = [(cand["x"], cand["y"])]
        keep = []
        try:
            self._gap_search(self._gap_frames, keep)
        except Exception as e:                         # the first result stands
            if self.log:
                self.log.event("agent_gap_again", error=str(e)[:200])
            return False
        if self.log:
            self.log.event("agent_gap_again", found=len(keep))
        if not keep:
            return False
        self._make_candidates(keep)
        self.tried.clear()
        return bool(self.cands)

    def _quick_task(self):
        if self.max_list < 2 or not self.suggest or self.use_dino or not self.refocus or self.survey_mag != 300:
            return False
        return self.spec.challenge_id.removeprefix("try-") in {
            "hunt-pad-crack", "hunt-patch-etched", "hunt-patch-unetched",
            "hunt-particle-find", "hunt-particle-size",
        }

    def _survey_hints(self):
        """Prioritise tile centres nearest overview evidence. Never exclude a tile."""
        if not self._overview or any(f.ro.get("charging") or f.ro.get("mag") != 100 for f in self._overview):
            return None, []
        desc = self._desc()
        if _region_task(desc):
            from .. import regions
            points = [f.to_stage(c.u, c.v) for f in self._overview
                      for c in _region_candidates(f.img, f.pixel, desc) if not c.touches_border]
            if not points:
                finder = regions.find_discs if "lens" in desc else regions.find_pads
                points = [f.to_stage(c.u, c.v) for f in self._overview for c in finder(f.img, f.pixel)]
            if points:
                return lambda xy: min(math.dist(xy, p) for p in points), []
            return None, []
        # Loose particles are isolated bright discs. Reject traces, pads and tiny dust.
        hints = []
        for f in self._overview:
            span = float(np.ptp(np.percentile(f.img[::3, ::3], [2, 98]))) or 1.
            found = _drop_pattern(scout.find(f.img, f.pixel, top=150, use_dino=False))
            for c in found:
                if (not c.touches_border and c.polarity > 0 and c.aspect <= 1.4
                        and 3.5e-6 <= max(c.size_m) <= 14e-6 and c.contrast >= .5 * span
                        and not any(_neighbours(c, found))):
                    hints.append(f.to_stage(c.u, c.v))
        spots = []                                     # the same object in both overview frames counts once
        for p in hints:
            if all(math.dist(p, q) > 8e-6 for q in spots):
                spots.append(p)
        # Two or three spots (3 of 10 saved particle-find runs): image all of them before any decision. More: no shortcut.
        if not 1 <= len(spots) <= 3:
            return None, []
        return lambda xy: min(math.dist(xy, p) for p in spots), spots

    def _clear_target(self, keep, hints):
        """Only stop on an intact region or a dominant disc confirmed at both scales."""
        if not keep or (not hints and not any(_from_region(m["c"]) for m in keep)):
            return False
        self._make_candidates(keep.copy())
        first = self.cands[1]
        if first["border"]:
            return False
        if _region_task(self._desc()):
            return (_from_region(first["cand"]) and first["score"] >= REGION_SCORE
                    and not any(_from_region(m["cand"]) for i, m in self.cands.items() if i != 1))
        return (bool(hints) and first["rank"] >= 1.7 and first["rank"] >= 1.1 * self.cands.get(2, {}).get("rank", 0)
                and first["polarity"] > 0 and not first["linked"] and not first["clutter"]
                and first["contrast_pct"] >= 55 and first["aspect"] <= 1.2
                and 4.5e-6 <= max(first["size_m"]) <= 13e-6
                and any(math.dist((first["x"], first["y"]), p) <= 4e-6 for p in hints))

    def _survey(self):
        if not self.prepared:
            return self._error("prepare has not succeeded yet", ["prepare"])
        if self._wire_review is not None:
            return dict(self._wire_review)
        if self.surveyed:
            return {"ok": True, "message": "already surveyed; the list is unchanged", "candidates": self._rows(),
                    "next": ["inspect"], "left": self._left_text()}
        before = self._used()
        refuse = self._guard("survey", before)
        if refuse:
            return refuse
        if (self.spec.challenge_id in ("try-hunt-track-short", "try-hunt-track-crack")
                and isinstance(self.scope.s, FakeSession) and not self.spec.scored and "spot" not in self.scope.c):
            from .. import tracks
            self._wire_review = tracks.fake_survey(self.scope, self.spec.challenge_id, self._left)
            self._spent("survey", before)
            self.surveyed = True
            return dict(self._wire_review)
        task = self.spec.challenge_id.removeprefix("try-")
        if task in ("hunt-track-short", "hunt-track-crack"):
            from ..track_route import Route, Stop
            route = Route(self.scope, self._left, task.endswith("short"))
            self.surveyed = True
            try:
                sites = route.search()
                self.cands = {i: dict(rank=z, route=route, xy=xy) for i, (z, xy, _) in enumerate(sites, 1)}
                rows = [f"{i}: {w:.2f}x{h:.2f} um wire defect SNR {z:.1f}"
                        for i, (z, _, (w, h)) in enumerate(sites, 1)]
                self._wire_review = dict(ok=True, frames=route.frames, candidates=rows, suggested=1, next=["inspect"])
            except Stop as e:
                self._wire_review = dict(ok=False, message=str(e), next=["give_up_reason"])
            finally:
                if self.log:
                    self.log.event("agent_tracks", **route.report)
            return dict(self._wire_review)
        keep, frames, truncated = [], 0, False
        reserve = {k: v for k, v in self.est.items()}
        comb = _gap_task(self._desc())
        mosaic_frames = []
        try:
            priority, hints = self._survey_hints()
        except Exception:  # Optional overview analysis must not prevent a normal survey.
            priority, hints = None, []
        unseen = list(hints)
        for f in survey.scan(self.scope, self.survey_mag, priority=priority):
            frames += 1
            if unseen:                                 # well inside this tile, so not cut by its edge
                (h_, w_), st_, m_ = f.img.shape, f.ro["stage"], 12e-6
                unseen = [p for p in unseen if abs(p[0] - st_["x"]) > w_ / 2 * f.pixel - m_
                          or abs(p[1] - st_["y"]) > h_ / 2 * f.pixel - m_]
            if comb:
                mosaic_frames.append(f)
                if not self._room(350, 65):
                    truncated = True
                    break
                continue  # no fallback to unrelated survey dust for this single-attempt task
            span = float(np.ptp(np.percentile(f.img[::3, ::3], [2, 98]))) or 1.0
            found = _drop_pattern(scout.find(f.img, f.pixel, top=150, use_dino=self.use_dino))
            for c in found:
                x, y = f.to_stage(c.u, c.v)
                linked, clutter = _neighbours(c, found)
                keep.append({"c": c, "x": x, "y": y, "span": span, "pixel": f.pixel, "frame": f.img,
                             "linked": linked, "clutter": clutter})
            for c in _region_candidates(f.img, f.pixel, self._desc()):
                x, y = f.to_stage(c.u, c.v)
                keep.append({"c": c, "x": x, "y": y, "span": span, "pixel": f.pixel, "frame": f.img,
                             "linked": False, "clutter": 0})
            if priority and not unseen and not f.ro.get("charging") and self._clear_target(keep, hints):
                break
            if not self._room(sum(reserve[s][1] for s in ("inspect", "submit")) + 5,
                              sum(reserve[s][0] for s in ("inspect", "submit")) + 4):
                truncated = True
                break
        self._gap_frames = mosaic_frames
        if comb and mosaic_frames and not truncated:
            count, truncated = self._gap_search(mosaic_frames, keep)
            frames += count
        left = self._spent("survey", before)
        self.surveyed = True
        self._make_candidates(keep)
        out = {"ok": bool(self.cands), "frames": frames, "candidates": self._rows(),
               "next": ["inspect"] if self.cands else ["give_up_reason"], "left": left}
        if self.cands:
            if self.suggest:
                out["suggested"] = next(iter(self.cands))
                out["hint"] = ("sorted best first by detector score, adjusted for the words in the task; "
                               "a candidate may be a pattern feature, dust or noise: inspect shows what it is")
            else:
                out["hint"] = "listed in scan order; a candidate may be a pattern feature, dust or noise"
            self._montage()
        else:
            out["error"] = "nothing stood out at survey magnification"
        if truncated:
            out["warning"] = "the survey stopped early to keep a reserve for inspect and submit"
        return out

    def _inspect(self, candidate_id):
        if not self.surveyed:
            return self._error("survey has not been run yet", ["survey"])
        if candidate_id not in self.cands:
            return self._error(f"no candidate {candidate_id}; valid ids: {list(self.cands)}",
                               ["inspect one of the listed ids"])
        retry = candidate_id == self.sharp_retry
        self.sharp_retry = None
        if candidate_id in self.tried and not retry:  # cheap refusal: no stage move, no budget guard
            return self._error(f"candidate {candidate_id} was already inspected and rejected; do not repeat it",
                               ["inspect another candidate", "give_up_reason"])
        if self.failed >= MAX_FAILED:
            return self._error(f"{self.failed} inspections failed; stop here", ["give_up_reason"])
        if "route" in self.cands[candidate_id]:
            from ..track_route import Stop
            c = self.cands[candidate_id]
            self.tried.add(candidate_id)
            self.inspected = None
            try:
                self.inspected = dict(c["route"].confirm(c["xy"]), id=candidate_id)
                return dict(self.inspected)
            except Stop as e:
                self.failed += 1
                return dict(ok=False, rejected=True, error=str(e), next=["inspect another candidate"])
        before = self._used()
        refuse = self._guard("inspect", before)
        if refuse:
            return refuse
        fits, why, better = self._fit(candidate_id)       # judged from the survey, before spending any action
        if not fits:
            self.tried.add(candidate_id)
            self.failed += 1
            return {"ok": False, "rejected": True, "id": candidate_id,
                    "error": "wrong object for this task: " + why,
                    "checks": {"matches_task_words": False}, "left": self._left_text(),
                    "next": ["inspect another candidate", "give_up_reason"]}
        cand = self.cands[candidate_id]
        self.tried.add(candidate_id)
        src = cand["cand"].sources[0] if cand["cand"].sources else ""
        self._region_pick = min(cand["size_m"]) if src.startswith("regions:") else None    # its narrow dimension
        self._region_bright = bool(self._region_pick) and cand["polarity"] > 0
        self.measured, self.measure_tries, self._frame = None, 0, None
        self._watch_charging = True
        views = []
        self.scope.on_frame = lambda f: views.append((f, dict(self.scope.c)))
        try:
            info = self._zoom_and_centre(cand)
        except _Charging:
            info = {"ok": False, "error": "target is charging"}
        finally:
            self._watch_charging = False
            self.scope.on_frame = None
        if info["ok"] and self.spec.answer_type == "locate" and drift.reading(self.scope.ro) > .03e-6:
            gap = _gap_task(self._desc())

            def particle(f):                           # between bright fingers the half-level outline does not work
                b = gaps.blob_shape(f.img, f.pixel)
                return b[2:4] if b and b[4] >= 6 else None

            rows = [drift.note(f, c, particle if gap else drift.centre) for f, c in views
                    if f.ro["mag"] > (2000 if gap else 1.2 * self.survey_mag)]
            info["stage"], report = drift.zero_drift(rows, info["stage"])
            if self.log:
                self.log.event("agent_drift", **report)
        left = self._spent("inspect", before)
        info["id"] = candidate_id
        info["left"] = left
        self.inspected = info if info["ok"] else dict(info, ok=False)
        if info["ok"]:
            self.inspected.update(id=candidate_id)
            info["next"] = ["measure"] if self.spec.answer_type == "measure" else ["submit"]
            info["message"] = ("target found, centred and checked" +
                               ("; now measure it" if self.spec.answer_type == "measure"
                                else "; this is a locate task, so submit now (no measure)"))
        else:
            self.failed += 1
            info["rejected"] = True                    # the procedure working, not a malfunction
            if self._search_gaps_again(cand):
                info.update(candidates=self._rows(), suggested=1, next=["inspect"], left=self._left_text(),
                            message="that was not the particle; the search went on and the list is new")
                return info
            if [k_ for k_, v_ in checks_of(info).items() if not v_] == ["sharp"] and not retry:
                self.sharp_retry = candidate_id         # one more try, then another candidate
            info["next"] = info.get("next") or ["inspect another candidate", "give_up_reason"]
        return info

    def _measure(self, kind):
        if not self.inspected or not self.inspected.get("ok"):
            return self._error("no successful inspect yet", ["inspect"])
        if self.spec.answer_type != "measure":
            return self._error("this is a locate task: do not call measure; the inspected position is the answer",
                               ["submit"])
        want = (self.spec.quantity or "").replace(" ", "_")
        if want and want not in KINDS:         # e.g. an angle: a diameter must never be submitted in its place
            return self._error(f"measuring {want} is not supported yet", ["give_up_reason"])
        if want and want in KINDS and kind != want:
            return self._error(f"the task asks for {want}, not {kind}", [f"measure with kind={want}"])
        before = self._used()
        refuse = self._guard("measure", before)
        if refuse:
            return refuse
        if self.measure_tries >= 3:
            return self._error("measure failed three times", ["give_up_reason"])
        self.measure_tries += 1
        res = self._measure_diameter() if kind == "diameter" else self._measure_side()
        if res.get("ok") and kind == "diameter":       # raw_m is what the edge fit gave: calibration scripts use it
            res["raw_m"] = res["value_m"]
            res["value_m"] *= DIAMETER_CORRECTION
            res["value_um"] = round(res["value_m"] * 1e6, 3)
        left = self._spent("measure", before)
        res.update(kind=kind, left=left)
        self.measured = res
        if res["ok"]:
            res["next"] = ["submit"]
        else:
            res["next"] = ["measure"] if self.measure_tries < 3 else ["give_up_reason"]
        return res

    def _status(self):
        t, a = self._used()
        return {"ok": True, "used": {"seconds": round(t - self._t0[0]), "actions": a - self._t0[1]},
                "left": self._left_text(),
                "done": {"read_task": self.read, "prepare": self.prepared, "survey": self.surveyed,
                         "approach": self.approached,
                         "inspected": self.inspected and self.inspected.get("id"),
                         "inspect_ok": bool(self.inspected and self.inspected.get("ok")),
                         "measured": self.measured and self.measured.get("value_um"),
                         "submitted": self.submitted is not None, "gave_up": self.gave_up is not None},
                "stage": self._stage_text(), "next": self._next()}

    def _submit(self, candidate_id):
        s = self.spec
        if s.scored and not self.allow_scored:
            return self._error("submit is disabled for a scored task (a human must enable it)",
                               ["give_up_reason"])
        if not self.inspected or not self.inspected.get("ok"):
            return self._error("no successful inspect yet; an answer needs an inspected, centred, sharp target",
                               ["inspect"])
        if candidate_id != self.inspected["id"]:
            return self._error(f"candidate {candidate_id} was not the one inspected (that was "
                               f"{self.inspected['id']})", [f"inspect {candidate_id}", f"submit "
                                                           f"{self.inspected['id']}"])
        if s.answer_type == "measure" and not (self.measured and self.measured["ok"]):
            return self._error("no good measurement yet", ["measure"])
        if s.answer_type == "align":
            return self._error("align tasks are not supported", ["give_up_reason"])
        self.counts["submit_calls"] = self.counts.get("submit_calls", 0) + 1
        if self.submitted is not None:
            return self._error("an answer was already submitted", [])
        sc = self.scope
        if s.answer_type == "locate":
            ins = self.inspected
            sc.set(stageX=ins["stage"][0], stageY=ins["stage"][1], mag=ins["mag"])   # no-op if already there
            answer = {"x": float(sc.c["stageX"]), "y": float(sc.c["stageY"])}
            self.submitted = answer
            self.verdict = sc.submit_here()
        else:
            if self._cone_task():
                if not self.measured.get("relative", math.inf) <= .08 or min(self._left()) < 1:
                    return self._error("cone uncertainty or budget", ["give_up_reason"])
                sc._check_alarm()
            answer = {"value": float(self.measured["value_rad" if self._cone_task() else "value_m"])}
            self.submitted = answer
            self.verdict = sc.submit_value(answer["value"])
        if self.log:
            self.log.event("agent_submit", answer=answer, verdict=self.verdict)
        return {"ok": True, "submitted": answer, "verdict": self.verdict,
                "message": "answer sent; the run is over", "next": []}

    def _give_up_reason(self, text):
        self.gave_up = text
        if self.log:
            self.log.event("agent_give_up", text=text)
        return {"ok": True, "message": "stopped without submitting", "next": []}

    # ------------------------------------------------------------------ survey helpers
    def _desc(self):
        return f"{self.spec.target_description} {self.spec.region_hint or ''}".lower()

    def _make_candidates(self, keep):
        """Merge detections of the same object from overlapping tiles, rank, number."""
        # Region detections first: one cut by the frame must not be swallowed by a generic detection around it (a pad).
        keep.sort(key=lambda k: (not _from_region(k["c"]), k["c"].touches_border, -k["c"].score))
        merged = []
        for k in keep:                    # the same object seen in overlapping tiles: compare stage positions
            size = max(k["c"].size_m or (0, 0))
            for m in merged:
                if math.hypot(k["x"] - m["x"], k["y"] - m["y"]) < max(size, max(m["c"].size_m or (0, 0))) \
                        + 3 * k["pixel"]:
                    m["linked"] = m["linked"] or k["linked"]
                    m["clutter"] = max(m["clutter"], k["clutter"])
                    break
            else:
                merged.append(dict(k))
        if not merged:
            return
        sizes = top = None
        desc = self._desc()
        wants_large = bool(re.search(r"\b(large|big|biggest|largest|major)\b", desc))
        wants_small = bool(re.search(r"\b(small|tiny|smallest|minor)\b", desc))
        elongated = any(w in desc for w in _ELONGATED)
        compact = any(w in desc for w in _COMPACT)
        self.words = {"large": wants_large, "small": wants_small, "elongated": elongated, "compact": compact}
        lo, hi = min(self.scope.limits["stageX"]["min"], -6e-4), max(self.scope.limits["stageX"]["max"], 6e-4)

        for m in merged:                  # a pattern repeats; a defect does not
            c = m["c"]
            m["repeats"] = sum(1 for o in merged if _similar(c, o["c"]))

        loose = [m for m in merged if m["repeats"] < REPEATS] or merged       # sizes are compared among these
        sizes = [max(m["c"].size_m) for m in loose]
        top = max(sizes)

        def rank(m):
            c, size = m["c"], max(m["c"].size_m)
            r = c.score
            if m["repeats"] >= REPEATS:
                r *= 0.1
            if max(c.size_px) < 6:
                r *= 0.3
            if elongated != (c.aspect > 2.5):
                r *= 0.4 if (compact and c.aspect > 2.5) else 0.7
            if compact and not elongated:
                # a loose particle is round, bright against its surround, alone, and not part of the layout
                r *= 1.0 / (1.0 + max(c.aspect - 1.3, 0.0))
                r *= 0.5 + min(abs(c.contrast) / m["span"], 1.5) / 1.5          # local contrast, 0.5 .. 1.5
                if m["linked"]:
                    r *= 0.25                     # touches a long straight structure: a pad, a lead, a cross
                if m["clutter"] >= 3:
                    r *= 0.5                      # sits among many other detections: layout, not a loose object
                if max(c.size_px) >= 90:
                    r *= 0.3                      # huge in the survey frame
            if wants_large:
                r *= min(size / top, 1.0) ** 0.3          # mild: "large" is relative and sizes are rough
            if wants_small:
                r *= min(min(sizes) / size, 1.0) ** 0.3
            return r
        merged = sorted(merged, key=rank, reverse=True)[:self.max_list]
        if not self.suggest:
            merged.sort(key=lambda m: (round(m['y'] / 1e-4), m['x']))
        limx, limy = self.scope.limits["stageX"], self.scope.limits["stageY"]
        self.cands = {}
        for i, m in enumerate(merged[:self.max_list], 1):
            c = m["c"]
            self.cands[i] = {"linked": m["linked"], "clutter": m["clutter"], "x": m["x"], "y": m["y"], "size_m": c.size_m, "aspect": c.aspect,
                             "polarity": c.polarity, "contrast_pct": round(100 * abs(c.contrast) / m["span"]),
                             "border": c.touches_border, "score": c.score, "pixel": m["pixel"], "cand": c,
                             "frame": m["frame"], "repeats": m["repeats"], "rank": rank(m), "where": (_third(m["x"], limx), _third(m["y"], limy))}

            if "gap_z" in m:
                self.cands[i]["gap_z"] = m["gap_z"]

    def _rows(self):
        rows = []
        for i, c in self.cands.items():
            w, h = (v * 1e6 for v in c["size_m"])
            flags = []
            if c.get("gap_z") is not None:
                flags.append(f'z={c["gap_z"]:.1f}')
            if max(c["cand"].size_px) < 6:
                flags.append("tiny")
            if c["border"]:
                flags.append("cut by frame edge")
            if c["repeats"] >= REPEATS:
                flags.append(f"repeats {c['repeats']}x (pattern?)")
            shape = "round" if c["aspect"] < 1.4 else f"elongated {c['aspect']:.1f}:1" if c["aspect"] > 2.5 \
                else "oval"
            rows.append(f"{i}: {w:.1f}x{h:.1f} um, {'bright' if c['polarity'] > 0 else 'dark'}, {shape}, "
                        f"contrast {c['contrast_pct']}%, x {c['where'][0]} y {c['where'][1]}"
                        + (f", {' '.join(flags)}" if flags else ""))
        return rows

    def _montage(self):
        if not self.vision:
            return
        tiles = []
        for i, c in self.cands.items():
            a = scout.crop(c["frame"], c["cand"], pad=max(6, max(c["cand"].size_px)))
            im = Image.fromarray(a).resize((96, 96))
            ImageDraw.Draw(im).text((3, 2), str(i), fill=255)
            tiles.append(im)
        cols = 4
        sheet = Image.new("L", (96 * cols, 96 * math.ceil(len(tiles) / cols)))
        for n, t in enumerate(tiles):
            sheet.paste(t, (96 * (n % cols), 96 * (n // cols)))
        self.images.append(_png(sheet))

    def _fit(self, cid):
        """(fits, reason, better id): does this candidate match the task words, compared with the other candidates?
        The same judgement the prompt asks the model to make, done in code so that a wrong pick is caught."""
        c, w = self.cands[cid], self.words
        if "route" in c:
            return True, "", None
        if _region_task(self._desc()) and not _from_region(c["cand"]):
            # Live 2026-12-16: after the square (or crack) failed, a bright dot and the pad itself passed every check
            # and were submitted. With nothing from the region detector at all, the generic list stays usable.
            found = [i for i, o in self.cands.items() if _from_region(o["cand"])]
            if found:
                return False, "it was not found inside the structure the task names; only candidate " \
                              f"{', '.join(map(str, found))} can be the target", found[0]
        if c["repeats"] >= REPEATS:
            return False, "it has many look-alikes: it is the sample's pattern, not a defect", None
        long_ = c["aspect"] > 2.5
        if w.get("compact") and long_ and not w.get("elongated"):
            return False, "the task describes a compact object but this one is elongated", None
        if w.get("elongated") and c["aspect"] < 1.5:
            return False, "the task describes an elongated object but this one is round", None
        size = max(c["size_m"])
        # "large"/"small" tell the target from dust: compare only with candidates that are themselves still
        # plausible targets (untried, not pattern, same shape class, not tiny, not part of the layout, and ranked
        # not far below this one). A candidate that failed an inspect is never a reason to reject another.
        top = max([o["rank"] for i, o in self.cands.items() if i not in self.tried] or [0.0])
        peers = {i: max(o["size_m"]) for i, o in self.cands.items()
                 if i != cid and i not in self.tried and o["repeats"] < REPEATS
                 and (o["aspect"] > 2.5) == long_ and max(o["cand"].size_px) >= 6
                 and not o.get("linked") and o["rank"] >= 0.5 * top}
        if w.get("large") and peers and size <= DUST_M:       # size only separates the target from dust
            i = max(peers, key=peers.get)
            if peers[i] > size / 0.7:
                return False, f"the task says large, and candidate {i} is clearly larger ({peers[i] * 1e6:.1f} um " \
                              f"vs {size * 1e6:.1f} um)", i
        if w.get("small") and peers:
            i = min(peers, key=peers.get)
            if peers[i] < size * 0.7:
                return False, f"the task says small, and candidate {i} is clearly smaller", i
        return True, "", None

    # ------------------------------------------------------------------ inspect helpers
    def _grab(self, **controls):
        assert set(controls) <= SAFE_KEYS, controls
        frame = self.scope.grab(**controls)
        if self._watch_charging and self.scope.ro.get("charging"):
            frame = self._uncharge(frame)
        return frame

    def _uncharge(self, charged):
        """The frame just taken charged the sample: less beam current and a longer dwell for the same electrons per
        pixel, wait at low magnification until `charging` clears, then take the frame again at the same place and
        magnification. Two writes per step when levels stay good. Raises _Charging when it cannot be cleared.

        The charge leaks away in some seconds once the current per field area is low (or with a stage move), see
        docs/CHARGING.md. A diameter task takes all its current steps in one. Stage Z, tilt and wd are never written.
        """
        sc = self.scope
        mag = float(sc.c["mag"])
        electrons = signal.electrons_per_px(sc)
        planned = sc.c.get("dwell")                  # dwell owed for the current spot; written with the next mag
        while True:
            # a diameter needs a small field, so it takes all the current steps at once instead of charging again
            steps = CHARGE_STEPS - self.charge_steps if self._diameter_task() else 1
            new = signal.lower_current(sc, steps) if self.charge_steps < CHARGE_STEPS else {}
            if not new or self._left()[1] < self.est["submit"][0] + 3:
                if planned != sc.c.get("dwell"):     # keep the signal for the candidates that follow
                    sc.set(dwell=signal.dwell_for(sc, electrons, planned))
                raise _Charging
            self.charge_steps += steps
            planned *= new["dwell"] / sc.c["dwell"]
            sc.set(spot=new["spot"], mag=min(mag, CHARGE_MAG))
            waited = 0
            while True:
                sc.wait(1.0)
                waited += 1
                if not sc.ro.get("charging") or waited >= CHARGE_WAIT:
                    break
            cleared = not sc.ro.get("charging")
            frame = None
            if cleared:
                frame = sc.grab(mag=mag, dwell=signal.dwell_for(sc, electrons, planned))
                planned = sc.c.get("dwell")
                if not sc.ro.get("charging") and self._levels_moved(charged, frame):
                    tune.auto_levels(sc, rsize=50)
                    frame = sc.grab()
            again = bool(sc.ro.get("charging"))
            if self.log:
                self.log.event("agent_charging", step=self.charge_steps, spot=sc.c["spot"], dwell=sc.c["dwell"],
                               mag=mag, waited_s=waited, cleared=cleared, charging=again,
                               electrons_per_px=signal.electrons_per_px(sc))
            if frame is not None and not again:
                return frame

    def _levels_moved(self, before, after):
        """True when the retaken frame needs new contrast and brightness: its median (the background) moved by more
        than a tenth of full scale. Never for a region target. Clipping alone is not the test: a bright particle
        clips by nature, and a clipped frame that loses the target is handled by ``_relevel``."""
        if self._region_pick or "contrast" not in self.scope.limits:
            return False
        return abs(float(np.median(after.img)) - float(np.median(before.img))) > 0.1 * vision.FULL

    def _plan(self, cand):
        """Final magnification, and whether the task needs a closer approach to the sample."""
        ro = self.scope.ro
        k = ro["pixel"] * ro["mag"]
        size, small = max(cand["size_m"]), max(min(cand["size_m"]), cand["pixel"])
        need_px = max(20.0, 1.3 * (self.spec.min_target_px or 15))
        p_view = size / (0.25 * 768)                # the target spans at most a quarter of the frame height
        p_tol = briefmod.required_pixel(self.spec) or math.inf
        if self.spec.answer_type == "measure" and self.spec.tolerance_unit == "relative" and self.spec.tolerance:
            p_tol = min(p_tol, size * self.spec.tolerance / 2)
        p_small = small / need_px
        needed = min(p_tol, p_small)
        lim = self.scope.limits.get("mag", {})
        if _gap_task(self._desc()):
            p_view, needed = math.inf, GAP_FOCUS_PIXEL      # focus and centre here; _gap_final sets the last zoom
        elif self.spec.answer_type == "locate" and not self._region_pick:
            # Every "target not sharp" came at 35 nm/px or finer, none at 40 or coarser (docs/NIGHT_PLAN.md, N1)
            p_view = max(p_view, min(size / 80, (self.spec.tolerance or 2e-6) / 20))
            needed = max(needed, p_view)
        mag = k / min(p_view, needed)
        mag = float(min(max(mag, self.scope.c["mag"]), lim.get("max", 5e5)))
        if self._diameter_task() and "charging" in ro and signal.dose_rate(self.scope):
            safe = ro["mag"] * math.sqrt(SAFE_DOSE_RATE / signal.dose_rate(self.scope))
            fine = briefmod.required_pixel(self.spec)
            mag = min(mag, float(max(safe, k * MEASURE_PX / size, k / fine if fine else 0)))
        return mag, k, needed < self.approach_below and not _gap_task(self._desc())

    def _diameter_task(self):
        return self.spec.answer_type == "measure" and self.spec.quantity == "diameter"

    def _centre_tol_px(self, pixel):
        """Centring accuracy that is worth a stage move: a few pixels, but never tighter than 3 % of the answer
        tolerance, and up to 6 px while that stays within 10 % of it (5.2 px at 35 nm/px failed a live run). (A fixed
        2 px at 12 nm/px is below the noise of the blob centre and sent the loop in circles.)
        A region target gets 20 %: the image of the lens drifts 0.3 to 0.4 um between two grabs (live, 2026-12-16),
        which is as much as the 3 px limit at 110 to 140 nm/px, so a limit that tight passes only by chance."""
        tol = self.spec.tolerance if self.spec.tolerance_unit == "m" and self.spec.tolerance else 0.0
        if self._diameter_task():          # the answer is a size, not a position: whole and near the middle is enough
            return DIAMETER_CENTRE_PX      # (two live runs lost a sharp particle at 3.1 and 3.3 px, limit 3.0)
        share = 0.2 if getattr(self, "_region_pick", None) else 0.1
        return max(3.0, min(6.0, share * tol / pixel), 0.03 * tol / pixel)

    def _pick(self, frame, expected, loose=False):
        """The detection nearest the frame centre with a plausible size; (candidate, (u, v)) or None.
        ``loose``: after the first zoomed frame the target is known to be there, so the size window and the
        distance from the centre are generous and the nearest detection wins."""
        if self._region_pick:                          # a defect inside a named bright structure (pad, lens)
            if _gap_task(self._desc()):
                h, w = frame.img.shape
                for retry in (False, True):
                    options = _region_candidates(frame.img, frame.pixel, self._desc(), tracking=retry)
                    radius = .45e-6 if retry else 2e-6    # refocusing alone can shift the image by 0.7 um
                    matches = [c for c in options if (c.polarity > 0) == self._region_bright
                               and .5 * expected <= max(c.size_m) <= 1.6 * expected
                               and math.hypot(c.u-w/2, c.v-h/2) * frame.pixel < radius]
                    if matches:
                        break
                c = min(matches, key=lambda c: math.hypot(c.u-w/2, c.v-h/2), default=None)
                return (c, (c.u, c.v)) if c else None
            pick = pick_bright_on_dark if self._region_bright else pick_dark_on_bright
            c = pick(frame.img, frame.pixel, expected, self._region_pick, loose)
            return (c, (c.u, c.v)) if c else None
        h, w = frame.img.shape
        best = None
        lo, hi, far = (0.25, 4.0, 0.45) if loose else (0.4, 2.5, 0.3)
        for c in self._detect(frame, expected):
            size = max(c.size_m or (0, 0))
            d = math.hypot(c.u - w / 2, c.v - h / 2)
            if not (lo * expected <= size <= hi * expected) or d > far * h:
                continue
            key = d / max(c.score, 0.1)
            if best is None or key < best[0]:
                best = (key, c)
        if best is None:
            return None
        c = best[1]
        u, v = c.u, c.v
        if c.aspect < 2.5:
            try:
                ru, rv = measure.compact_centre(frame.img, (c.u, c.v), 0.9 * max(c.size_px) + 3).centre
                # On a clipped or noisy frame the refinement can lock onto a noise speck far from the object
                # (151 px off a 260 px particle, live 2026-12-16): it may only adjust the detection's centre.
                if math.hypot(ru - c.u, rv - c.v) <= max(3.0, 0.15 * max(c.size_px)):
                    u, v = ru, rv
            except ValueError:
                pass
        return c, (float(u), float(v))

    def _detect(self, frame, expected):
        """Detections in a frame. Small targets (<= 25 px): the scout. Larger ones: connected blobs of the binned
        frame, because the scout is tuned for objects a few to a few tens of pixels across."""
        px = expected / frame.pixel
        if px <= 25:
            return scout.find(frame.img, frame.pixel, top=10, use_dino=self.use_dino)
        f = int(min(4, max(1, px // 50)))
        h, w = frame.img.shape
        small = frame.img[:h // f * f, :w // f * f].astype(np.float32).reshape(h // f, f, w // f, f).mean((1, 3))
        out = []
        for pol in (1, -1):
            for b in vision.blobs(small, polarity=pol, sigmas=4):
                bw, bh = b.width * f, b.height * f
                u, v = (b.u + 0.5) * f - 0.5, (b.v + 0.5) * f - 0.5
                out.append(Hit(u, v, (bw, bh), (bw * frame.pixel, bh * frame.pixel), max(bw, bh) / max(1, min(bw, bh)),
                               pol, float(np.sqrt(max(b.contrast, 0.0))) / 4,
                               (int(u - bw / 2), int(v - bh / 2), int(u + bw / 2), int(v + bh / 2))))
        return out

    def _relevel(self, frame, expected):
        """A target seen one step earlier is gone from a frame that clips: set levels on this view and look again.

        Live 2026-12-16 (particle-size): ``prepare`` had set contrast 82, brightness 50 on a flat window (40, -13 on a
        good sample). The background rose from 47 to 81 % of full scale between mag 1500 and 5760, the particle
        clipped, and its remaining step was below the detection threshold, although it was centred in the frame.
        Returns (frame, found); the old levels are restored when the target is still not found.
        """
        sc = self.scope
        if self._region_pick or "contrast" not in sc.limits or vision.levels(frame.img)[3] < 0.01:
            return frame, None
        old = {k: sc.c[k] for k in ("contrast", "brightness")}
        tune.auto_levels(sc, rsize=50)
        frame = self._grab()
        found = self._pick(frame, expected, loose=True)
        if not found:
            sc.set(**old)
        return frame, found

    def _zoom_and_centre(self, cand):
        sc, h = self.scope, 768
        fail = lambda msg, **kw: {"ok": False, "error": msg, **kw}
        mag_final, k, want_approach = self._plan(cand)
        if want_approach and not self.approached:
            self._approach()
        gap = _gap_task(self._desc())
        if gap:
            rate = signal.dose_rate(sc)
            ratio = (rate or SAFE_DOSE_RATE) / SAFE_DOSE_RATE * (mag_final / sc.ro["mag"]) ** 2
            if ratio > 1:
                less = signal.lower_current(sc, steps=math.ceil(math.log(ratio, signal.SPOT_STEP)))
                if less:
                    sc.set(**less)
        expected = max(cand["size_m"])
        mags = _mag_steps(sc.c["mag"], mag_final, k, expected)
        x, y = cand["x"], cand["y"]
        focused, sharp, contrast = not self.refocus, None, None
        frame = found = None
        plan, steps_before = mags + [mag_final] * 3, self.charge_steps
        recentred = False                  # the last grab was a pure recentring move at the final magnification
        for i, mag in enumerate(plan):
            if self.charge_steps > steps_before and len(plan) < len(mags) + 5:
                plan += [mag_final] * 2              # the image drifts while the charge goes: two more tries
            if not self._room(0, self.est["submit"][0] + 1):
                return fail("budget ran out while centring", next=["give_up_reason"])
            frame = self._grab(stageX=x, stageY=y, mag=mag)
            found = self._pick(frame, expected, loose=i > 0)
            if not found and i > 0:
                frame, found = self._relevel(frame, expected)
            if not found:
                return fail("no matching object at this position; the candidate may be noise or a pattern "
                            "feature", next=["inspect another candidate", "give_up_reason"])
            c, (u, v) = found
            expected = max(c.size_m)
            h, w = frame.img.shape
            off = math.hypot(u - w / 2, v - h / 2)
            size_px = max(c.size_px)
            # Focus at the final magnification: at a lower one the depth of field hides the error (live, 1105x:
            # a +-120 um sweep was flat). The 50 % window holds the edge of a target a quarter frame across.
            if not focused and abs(mag - mag_final) < 1e-6 * mag_final and off < 0.1 * h:
                if gap:
                    sharp, focused = self._gap_focus(), True
                    if not sharp:
                        return fail("gap focus or stigmator correction was not verified",
                                    next=["inspect another candidate", "give_up_reason"])
                else:
                    with_rs = optics.focus(self, size_px)
                    contrast, focused = with_rs[1], True
                    sharp = contrast >= 1.25
                frame = self._grab()
                found = self._pick(frame, expected, loose=True)
                if not found:
                    frame, found = self._relevel(frame, expected)
                if not found and gap:                  # faint particle: the shape fit on an averaged frame still sees it
                    frame = gaps.averaged(lambda _: self._grab(), None, 3)
                    blob_ = gaps.blob_shape(frame.img, frame.pixel)
                    if blob_ and blob_[4] >= 6:
                        found = c, blob_[2:4]
                if not found:
                    return fail("lost the target while focusing", next=["inspect another candidate"])
                c, (u, v) = found
                off = math.hypot(u - w / 2, v - h / 2)
            at_final = abs(mag - mag_final) < 1e-6 * mag_final and i >= len(mags) - 1
            if at_final and off <= self._centre_tol_px(frame.pixel):
                break
            du = dv = 0.0
            if recentred and self._diameter_task():   # what is left after a recentring move is drift: lead it
                lead = min(1.0, 0.1 * h / max(off, 1e-9))
                du, dv = lead * (u - w / 2), lead * (v - h / 2)
            x, y = frame.to_stage(u + du, v + dv)
            recentred = focused and at_final
        else:
            return fail("could not centre the target", next=["inspect another candidate", "give_up_reason"])
        if not focused:                               # large target: focus on whatever edges the window holds
            contrast = tune.focus(sc, centre=sc.c.get("focus"), steps=(40e-6,), rsize=100)[1]
            sharp, frame = contrast >= 1.25, self._grab()
            found = self._pick(frame, expected, loose=True) or found
        blob = None
        if gap:
            frame, blob = self._gap_final(frame, found[1])
            if blob is None:
                return fail("lost the target at the final magnification", next=["inspect another candidate",
                                                                                 "give_up_reason"])
            found = found[0], blob[2:4]
            off = math.hypot(blob[2] - frame.img.shape[1] / 2, blob[3] - frame.img.shape[0] / 2)
        sharp = bool(sharp if sharp is not None else True)
        sharp_measured = sharp
        if not sharp and not self.spec.scored:
            # Practice only: our own sharpness test is not yet calibrated against the server's, and a practice
            # answer costs nothing, so let the server judge. A scored run still needs a measured focus peak.
            sharp = True
        c, (u, v) = found
        size_px = (max(c.size_px), min(c.size_px)) if blob is None else tuple(round(q / frame.pixel) for q in blob[:2])
        min_px = self.spec.min_target_px or 15
        # "at least 15 px across" is the target's extent: for a crack or a wire that is its length. Its width only has to
        # be resolved (3 px); asking 15 px of a 1.2 um crack failed two live runs in which it was centred and sharp.
        long_thin = max(size_px) > 2.5 * max(1, min(size_px))
        big = (size_px[0] >= min_px and size_px[1] >= 3) if long_thin else size_px[1] >= min_px
        if blob is not None:                           # noisy outline of a round particle: judge the mean diameter
            big = math.sqrt(size_px[0] * size_px[1]) >= min_px
        checks = {"centred": off <= self._centre_tol_px(frame.pixel), "big_enough": big, "sharp": sharp,
                  "in_view": 0 < u < w and 0 < v < h}
        notes_sharp = None if sharp_measured else "focus peak not confirmed (contrast %.2f); allowed in practice only" % (contrast or 0)
        pix = frame.pixel
        need_pix = briefmod.required_pixel(self.spec)
        if need_pix:
            checks["fine_enough"] = pix <= need_pix
        ok = all(checks.values())
        self._frame = {"img": frame.img, "pixel": pix, "centre": (u, v), "cand": c, "size_px": size_px}
        if self.vision:
            self.images.append(_png(Image.fromarray(scout.crop(frame.img, c, pad=max(8, max(size_px) // 4)))))
        st = sc.ro["stage"]
        info = {"ok": ok, "size_um": [round(v_ * 1e6, 2) for v_ in c.size_m], "pixel_nm": round(pix * 1e9, 1),
                "mag": round(float(sc.c["mag"])), "size_px": list(size_px),
                "tone": "bright" if c.polarity > 0 else "dark",
                "shape": "round" if c.aspect < 1.4 else f"elongated {c.aspect:.1f}:1" if c.aspect > 2.5 else "oval",
                "centre_error_px": round(off, 1), "focus_contrast": None if contrast is None else round(contrast, 2),
                "checks": checks, "stage": tuple(map(float, frame.to_stage(u, v))) if self.spec.answer_type == "locate"
                else (float(st["x"]), float(st["y"])), "approached": self.approached}
        if notes_sharp:
            info["sharp_note"] = notes_sharp
        if not ok:
            failed = [k_ for k_, v_ in checks.items() if not v_]
            info["error"] = "failed checks: " + ", ".join(failed)
            info["next"] = (["inspect again"] if "sharp" in failed else []) + ["inspect another candidate",
                                                                               "give_up_reason"]
        return info

    def _gap_focus(self):
        """True focus from the particle itself. The finger edges are all horizontal, so with an astigmatic beam they are
        sharpest at a line focus: live, 2026-12-16, 75 um off, which moved the image by 0.67 um ("not at the target")."""
        sc = self.scope
        aligned = tune.align_fast(sc) if self._left()[1] > 45 else {"ok": False, "reason": "budget"}
        if self.log:
            self.log.event("agent_align", **aligned)
        start, lim = sc.c["focus"], sc.limits["focus"]

        def look(f):
            sc.set(focus=f)
            return self._grab()

        best, rows = gaps.true_focus(look, start, lim["min"], lim["max"])
        if not best and self._left()[0] > 300 and self._left()[1] > 55:
            once = look                                # faint particle (survey z about 7, live twice): average three scans

            def look(f):
                return gaps.averaged(once, f, 3)

            sc.set(focus=start)
            best, rows = gaps.true_focus(look, start, lim["min"], lim["max"], extra=1)
        if self.log:
            self.log.event("agent_gap_focus", start=start, best=best and best[0],
                           rows=[[round(f * 1e3, 4), round(a * 1e6, 2), round(b * 1e6, 2), round(s, 1)]
                                 for f, a, b, _, _, s in rows])
        sc.set(focus=best[0] if best else start)
        if not best:
            return False
        # The shape of a faint particle gives the focus to about 25 um only (live: -50 to -105 um from wd, depth of field 7).
        surface = float(sc.ro["stage"]["wd"]) + gaps.SURFACE_OFFSET
        f0 = best[0] if abs(best[0] - surface) <= 25e-6 else surface
        # "target not sharp" (live, 2026-12-16 13:12) at true focus: the beam itself is astigmatic.
        def room(writes):                              # time and writes left after the final zoom, centring and answer
            seconds, actions = self._left()
            each = 1.5 + float(sc.ro.get("frameTime") or 2.5)
            return actions > writes + 12 and seconds > 45 + (writes + 4) * each

        # Live gain is weak (~180 um/unit); a .01 trial is below shot noise.
        prior = np.array(gaps.STIG_PRIOR) * (float(sc.ro["stage"]["wd"]) / gaps.STIG_PRIOR_WD) ** 2
        fixed = gaps.correct_stigmator(sc, look, f0, trial=.12, room=room, average=True, prior=prior)
        sc.set(focus=f0)
        how = "shape" if f0 == best[0] else "surface"
        if fixed["ok"] and fixed.get("pairs") and fixed.get("residual", 1) < .25 and room(9):
            check = gaps.joint_focus(look, surface)
            fixed["joint"] = check
            good = check["ok"] and abs(check["focus"] - surface) <= 15e-6
            sc.set(focus=check["focus"] if good else surface)
            how = "joint" if good else "surface"
        elif fixed["ok"] and fixed.get("residual", 0) < .1 and room(8):       # line foci gone: now the finger edges, strong and long, show the true focus
            r = tune.focus_report(sc, centre=f0, steps=(8e-6,), n=7, rsize=60, max_shift=2)
            if r["ok"] and abs(r["focus"] - surface) <= 35e-6:
                how = "edges"
            else:
                sc.set(focus=f0)
        if self.log:
            self.log.event("agent_gap_stig", **fixed, focus=sc.c["focus"], focus_from=how,
                           focus_um=round((sc.c["focus"] - surface + gaps.SURFACE_OFFSET) * 1e6, 1))
        # A shape-based focus estimate does not correct astigmatism. The scored
        # Dec 17 run rejected this fallback despite passing local centring and size checks.
        return fixed["ok"] or not self.spec.scored

    def _gap_final(self, frame, at):
        """Zoom until even a 0.3 um particle spans 15 px (live: 'target too small in the image' at 40 nm/px) and centre."""
        sc, k = self.scope, frame.pixel * self.scope.ro["mag"]
        seen = gaps.blob_shape(frame.img, frame.pixel, reach=.9e-6)
        size = math.sqrt(seen[0] * seen[1]) if seen else .4e-6
        # 15 px are needed, but finer pixels only make the same blur count as "not sharp" (17 nm/px, twice live)
        pixel = min(max(size / 21, GAP_FINAL_PIXEL[0]), GAP_FINAL_PIXEL[1])
        mag = float(math.floor(min(k / pixel, sc.limits["mag"]["max"])))
        x, y = frame.to_stage(*at)
        steps = math.ceil(2 * math.log(max(mag / sc.ro["mag"], 1)) / math.log(signal.SPOT_STEP))
        less = signal.lower_current(sc, steps=steps) if steps else {}
        for _ in range(4):
            if less:                                   # current down before the smaller field, never after
                sc.set(**less)
                less = {}
            frame = self._grab(stageX=x, stageY=y, mag=mag)
            blob = gaps.blob_shape(frame.img, frame.pixel, reach=.9e-6)
            if (blob is None or blob[4] < 6) and self._left()[0] > 55:
                frame.img = np.mean([frame.img, self._grab().img, self._grab().img], axis=0).astype(frame.img.dtype)
                blob = gaps.blob_shape(frame.img, frame.pixel, reach=.9e-6)
            if blob is None or blob[4] < 4:
                return frame, None
            if math.hypot(blob[2] - frame.img.shape[1] / 2, blob[3] - frame.img.shape[0] / 2) * frame.pixel < .08e-6:
                break
            x, y = frame.to_stage(*blob[2:4])
        return frame, blob

    def _approach(self):
        """Closer approach for higher resolution, by the pilot's guarded routine. Once only."""
        self.approached = True
        refuse = self.est["inspect"][0] + 40 > self._left()[1]       # (seconds, actions)
        if refuse:
            return
        try:
            pilot.quick_approach(self.scope)
        except UnsafeMove as e:
            if self.log:
                self.log.event("agent_approach_refused", reason=str(e))

    # ------------------------------------------------------------------ measure helpers
    def _grabs(self, n=3):
        return [self._grab() for _ in range(n)]            # same settings: costs time, not actions

    def _measure_diameter(self):
        """Diameter of the inspected disc from three fresh scans.

        Real particles are shaded domes with a soft edge (10 to 90 % over 12 to 30 px at 24 to 54 nm/px), so the
        diameter depends on the edge definition by several percent, up to 25 %: the gradient peak and the
        centre-level half-maximum are small, the outer foot is large, the half-height of the *local* edge step
        (`measure.edge_diameter`, a fit of a blurred disc with shading) lies between. That disagreement is a property
        of the sample, not a failed measurement, so it is a note; which definition is reported is
        ``REPORTED_DEFINITION``. "problems" holds only what makes the reported value itself unreliable.
        """
        f = self._frame
        u, v = f["centre"]
        radius = 0.75 * max(f["size_px"])
        tol = self.spec.tolerance if self.spec.tolerance_unit == "relative" and self.spec.tolerance else 0.04
        self._scan_definitions = []          # per scan, definition -> diameter [m]; read by the calibration script
        fits = []
        self._watch_charging = True          # a frame taken while the sample charges is retaken, never measured
        try:
            frames = self._grabs()
        except _Charging:
            return {"ok": False, "error": "target is charging"}
        finally:
            self._watch_charging = False
        for fr in frames:
            try:
                fits.append(measure.edge_diameter(fr.img, (u, v), radius))
            except ValueError as e:
                return {"ok": False, "error": f"edge fit failed: {e}"}
        px = f["pixel"]
        self._scan_definitions = [{k: getattr(d, a) * px for k, a in EDGE_DEFINITIONS.items()} for d in fits]
        by_def = {}                          # median over the scans; None if a scan could not find that edge
        for k in EDGE_DEFINITIONS:
            values = [scan[k] for scan in self._scan_definitions]
            by_def[k] = float(median(values)) if all(map(math.isfinite, values)) else None
        val = by_def[REPORTED_DEFINITION]
        if val is None:
            return {"ok": False, "error": f"edge fit failed: the {REPORTED_DEFINITION} edge was not found"}
        est = [scan[REPORTED_DEFINITION] for scan in self._scan_definitions]
        spread = (max(est) - min(est)) / val
        d_px = val / px
        sigma = float(median(d.sigma for d in fits))
        cov, rnd = min(d.coverage for d in fits), min(d.roundness for d in fits)
        problems, notes = [], []
        if any(d.cut for d in fits):
            problems.append("the particle or its background ring is cut by the frame edge; zoom out or centre it")
        if val < 1e-12 or d_px < 25 / (tol / 0.04) or d_px < 6 * sigma:
            problems.append(f"too small in pixels ({d_px:.0f} px across, edge blur {sigma:.1f} px) for a "
                            f"{tol:.0%} tolerance; zoom in")
        if max(d.misfit for d in fits) > 0.08:
            problems.append("the edge model fits poorly (not a smooth disc edge)")
        if cov < 0.8:
            problems.append(f"only {cov:.0%} of the edge was found")
        if rnd < MIN_ROUNDNESS:
            problems.append(f"not round (roundness {rnd:.2f}); a diameter may not mean much")
        if spread > SCAN_SPREAD_PART * tol:
            problems.append(f"three scans disagree by {spread:.1%}")
        found = [x for x in by_def.values() if x is not None]
        range_def = (max(found) - min(found)) / val
        if range_def > 0.5 * tol:
            listed = ", ".join(f"{k} {x * 1e6:.3f}" for k, x in by_def.items() if x is not None)
            notes.append(f"the edge is soft: the diameter ranges {range_def:.1%} across edge definitions ({listed} um); "
                         f"the {REPORTED_DEFINITION} definition is reported")
        sat = max(d.saturated for d in fits)
        if sat > 0.05:
            notes.append(f"{sat:.0%} of the particle is at the detector maximum; the edge position is still sound")
        unc = max(spread / 2, 0.5 / d_px)    # repeatability and resolution; the choice of definition is in the note
        out = {"ok": not problems, "value_m": val, "value_um": round(val * 1e6, 3),
               "uncertainty_pct": round(100 * unc, 1), "spread_pct": round(100 * spread, 2),
               "definitions_um": {k: None if x is None else round(x * 1e6, 3) for k, x in by_def.items()},
               "edge_blur_px": round(sigma, 1), "edge_coverage": round(cov, 2), "roundness": round(rnd, 2),
               "problems": problems or None}
        if notes:
            out["notes"] = notes
        return out

    def _measure_side(self):
        f = self._frame
        u, v = f["centre"]
        vals = []
        # A bright square is an intensity step: the default texture fit read it 11 % small (19.1 vs 21.5 um on the
        # saved frame), with high fit quality and no spread, so nothing would have flagged it.
        mode = "brightness" if self._region_bright else "texture"
        for fr in self._grabs():
            try:
                vals.append(measure.uniform_square(fr.img, (u, v), 0.8 * max(f["size_px"]), mode=mode))
            except ValueError as e:
                return {"ok": False, "error": f"square fit failed: {e}"}
        side = [q.side * f["pixel"] for q in vals]
        val = float(median(side))
        spread = (max(side) - min(side)) / val
        quality = min(q.quality for q in vals)
        problems = ([f"weak fit (quality {quality:.1f})"] if quality < 2 else []) + \
                   ([f"three scans disagree by {spread:.1%}"] if spread > 0.02 else [])
        return {"ok": not problems, "value_m": val, "value_um": round(val * 1e6, 3),
                "spread_pct": round(100 * spread, 2), "fit_quality": round(quality, 1),
                "problems": problems or None}

    # ------------------------------------------------------------------ misc
    def _stage_text(self):
        st = self.scope.ro.get("stage", {})
        return {"x_um": round(st.get("x", 0) * 1e6, 1), "y_um": round(st.get("y", 0) * 1e6, 1),
                "mag": round(float(self.scope.c.get("mag", 0)))}

    def _next(self):
        if self.finished:
            return []
        if not self.prepared:
            return ["prepare"]
        if not self.surveyed:
            return ["survey"]
        if not (self.inspected and self.inspected.get("ok")):
            return ["inspect"]
        if self.spec.answer_type == "measure" and not (self.measured and self.measured["ok"]):
            return ["measure"]
        return ["submit"]


@dataclass(frozen=True)
class Hit:
    """A detection from the blob path, with the fields of scout.Candidate that the tools use."""
    u: float
    v: float
    size_px: tuple
    size_m: tuple
    aspect: float
    polarity: int
    score: float
    bbox: tuple


# ---------------------------------------------------------------------- module helpers
def checks_of(info):
    return info.get("checks") or {}



def _goal(s):
    if s.answer_type == "locate":
        return f"Find the centre of: {s.target_description}. Answer = stage X and Y of its centre."
    if s.answer_type == "measure":
        return f"Measure the {s.quantity or 'quantity'} of: {s.target_description}. Answer = one value."
    return f"Task type {s.answer_type}: {s.target_description}"


def _tolerance_text(s):
    if s.tolerance is None:
        return "not stated"
    if s.tolerance_unit == "m":
        return f"within {s.tolerance * 1e6:g} um of the true centre"
    if s.tolerance_unit == "relative":
        return f"relative error at most {s.tolerance:.0%}"
    return f"{s.tolerance:g} {s.tolerance_unit}"


def _similar(a, b):
    # DINO-only extents are quantized to the patch grid, not measured object sizes.
    # Compare them with each other, never with pixel fits (including corroborated fits).
    if (getattr(a, "sources", ()) == ("dino",)) != (getattr(b, "sources", ()) == ("dino",)):
        return False
    return (a.polarity == b.polarity and abs(max(a.size_m) - max(b.size_m)) <= 0.12 * max(a.size_m)
            and abs(a.aspect - b.aspect) <= 0.3)


def _drop_pattern(cands, keep=2):
    """Within one frame, thin out look-alikes: a repeating pattern floods the detector's list and hides the
    defect. Every unique object stays; of each group of REPEATS or more look-alikes only ``keep`` stay."""
    out, kept = [], {}
    for i, c in enumerate(cands):
        group = [j for j, o in enumerate(cands) if _similar(c, o)]
        if len(group) < REPEATS:
            out.append(c)
        elif kept.setdefault(min(group), 0) < keep:
            kept[min(group)] += 1
            out.append(c)
    return out


def _neighbours(c, found):
    """(linked, clutter) of one detection among the detections of its frame: linked = it touches a long straight
    structure (a lead, a waveguide, a bar); clutter = how many other detections lie around it."""
    x0, y0, x1, y1 = c.bbox
    linked = any(o is not c and o.aspect > 2.5 and max(o.size_px) >= 30 and o.bbox[0] - 4 <= x1 and
                 x0 - 4 <= o.bbox[2] and o.bbox[1] - 4 <= y1 and y0 - 4 <= o.bbox[3] for o in found)
    reach = 1.2 * max(c.size_px) + 20
    clutter = sum(1 for o in found if o is not c and math.hypot(o.u - c.u, o.v - c.v) < reach)
    return linked, clutter


def _third(v, lim):
    f = (v - lim["min"]) / max(lim["max"] - lim["min"], 1e-12)
    return "low" if f < 1 / 3 else "mid" if f < 2 / 3 else "high"


def _mag_steps(cur, final, k, size):
    """Magnifications to visit before the final one: ratio <= 5 per zoom-in step, and always one where the target
    is ~70 px across (the refocus stage: the focus window must hold the whole target and its edges), also when
    that means zooming out from where an earlier inspect left the scope."""
    marks = [final]
    focus_mag = k / (size / 70)
    if focus_mag < final / 1.2:
        marks.insert(0, focus_mag)
    out, m = [], cur
    for target in marks:
        while target > m * 5:
            m *= 5
            out.append(m)
        out.append(target)
        m = target
    return out[:-1]                      # the final magnification is added by the caller


def _png(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def b64(png):
    return base64.b64encode(png).decode()


def _validate(args, params):
    """(clean args, problem text or None). Accepts strings for numbers and booleans, which small models send."""
    if isinstance(args, str):
        try:
            args = json.loads(args or "{}")
        except ValueError:
            return None, "arguments are not valid JSON"
    if not isinstance(args, dict):
        return None, "arguments must be an object"
    props = params.get("properties", {})
    unknown = sorted(set(args) - set(props))
    if unknown:
        return None, f"unknown argument(s) {unknown}; allowed: {sorted(props) or 'none'}"
    out = {}
    for key, spec in props.items():
        if key not in args:
            if key in params.get("required", []):
                return None, f"missing required argument {key!r}"
            continue
        val, t = args[key], spec.get("type")
        if t == "integer":
            if isinstance(val, str) and re.fullmatch(r"\s*-?\d+\s*", val):
                val = int(val)
            elif isinstance(val, float) and val.is_integer():
                val = int(val)
            if not isinstance(val, int) or isinstance(val, bool):
                return None, f"{key} must be an integer"
        elif t == "string":
            if not isinstance(val, str) or not val.strip():
                return None, f"{key} must be a non-empty string"
            val = val.strip()
        if "enum" in spec and val not in spec["enum"]:
            return None, f"{key} must be one of {spec['enum']}"
        out[key] = val
    return out, None
