"""Guarded test-square acquisition. Only flat_measure is used by the agent."""
import json
import math
import time

import numpy as np
from scipy import ndimage as ndi
from semhunt import hunt, cone, signal, survey, tune, vision
from semhunt.scope import Scope, UnsafeMove

MAX_WRITES, MAX_SECONDS = 119, 275.0
SURVEY_MAG = 300
SAFE_RATE = 7e-4
TARGETS = (1000, 2200, 4500, 9300)


MIN_WD = .007
WD_STEP = .0005
WD_MAX_STEP = .0011
HARD_CAP_DEG = 35
STEP = math.radians(5)


def _clearance_table(deg, floor_mm=6.):
    """Planning cases only: travel corner, hypothetical holder and stage."""
    print("Required axial WD (mm); unverified R (mm): 0.85 / 10 / 25")
    for b in sorted({5, 10, 20, 30, 45, 60, 90, deg}):
        row = [floor_mm + r*math.sin(math.radians(b)) for r in (.85, 10, 25)]
        print(f"{b:g} deg:", *(f"{x:.3f}" for x in row))
        if b == deg:
            required = row[-1]
    return required


def _preflight(scope, deg):
    if deg is None:
        return 0.  # level() locks out any subsequent positive tilt
    wd = scope.limits.get("wd", {})
    floor = max(.003, scope.ro.get("wdMin", math.inf)) + .003
    required = _clearance_table(deg, floor*1000)/1000
    if not wd.get("min", math.inf) <= required <= wd.get("max", -math.inf):
        raise UnsafeMove("planning WD outside schema or missing limits")
    target = _limit(scope.c.get("tilt", 0.), deg)
    if target > scope.limits.get("tilt", {}).get("max", -1):
        raise UnsafeMove("outside tilt schema")
    if target:
        if not scope.c.get("wd", 0.) >= required:
            raise UnsafeMove("insufficient current WD for 25 mm planning case")
        raise UnsafeMove("unknown holder envelope; level locks tilt at zero")
    return target


def _limit(start, requested):
    if not 0 <= start <= math.pi/4:
        raise UnsafeMove("invalid start tilt")
    if requested is None:
        return min(start, math.radians(HARD_CAP_DEG))
    if not 0 <= requested <= HARD_CAP_DEG or requested > math.degrees(start) + 1e-10:
        raise UnsafeMove("outside start tilt or hard cap; no override authorized")
    return min(start, math.radians(requested))


class Stop(Exception):
    """A limit was reached: stop cleanly."""


class ChargedTrial(Stop):
    """An optical trial charged the sample: ``_optics`` restores, discharges once and goes on without more trials."""


class GuardedScope(Scope):
    """A Scope that cannot leave the stage rules or the run's limits."""

    def __init__(self, session, log=None, max_writes=MAX_WRITES, max_seconds=MAX_SECONDS, clock=time.monotonic):
        self.clock, self.t0 = clock, clock()
        self.max_writes, self.max_seconds, self.alarm = max_writes, max_seconds, False
        super().__init__(session, log)
        self._check_alarm()

    fixed_tilt = None
    approach_target = None
    approved_step = WD_STEP
    pending_wd = None
    pose_failed = False
    opening_rot = None
    approach_min = None

    def check_target(self, target):
        lim = self.limits.get("wd", {})
        if (self.fixed_tilt is None or not 0 <= self.fixed_tilt <= math.radians(26)
                or not MIN_WD <= target <= self.wd_floor
                or not lim.get("min", math.inf) <= target <= lim.get("max", -1)
                or not target >= self.ro.get("wdMin", math.inf) + .003):
            raise UnsafeMove("invalid approach WD, clearance or tilt")

    def _wd_step(self, wd):
        self._check_alarm()
        if (self.approach_target is None or not self.approach_target <= wd < self.wd_floor
                or self.wd_floor-wd > min(self.approved_step, WD_MAX_STEP)+1e-12 or self.c["mag"] != 100):
            raise UnsafeMove("outside WD approach or oversize step")
        self.check_target(wd)
        if self.writes >= self.max_writes or self.seconds()+2 >= self.max_seconds:
            raise Stop("no budget for WD step")
        previous = self.wd_floor
        self.pending_wd = wd
        try:
            # Scope.set's floor is relaxed only for this exact, single-key step.
            self.wd_floor = wd
            try:
                super().set(wd=wd)
            finally:
                self.wd_floor = previous
            self.wait(.4)
            state = self.refresh()
            if not {"wd", "tilt"} <= state["controls"].keys():
                raise UnsafeMove("missing fresh WD or tilt control")
            self.wd_floor = wd
        except BaseException:
            self.pose_failed = True
            raise
        finally:
            self.pending_wd = None

    focusing = False
    progress = None
    target = 0.0

    def clearance(self, expected):
        ro = self.ro
        self._check_alarm()
        st = ro.get("stage", {})
        panel = ro.get("panel", {}).get("stageMeta", "")
        if (ro.get("touchAlarm") is not False or "eucentric" not in panel.split(" · ")
                or not math.isclose(st.get("tilt", -1), expected, abs_tol=1e-8)
                or not math.isclose(self.c["tilt"], expected, abs_tol=1e-8)
                or not math.isclose(st.get("wd", -1), self.wd_floor, abs_tol=1e-9)
                or self.c["wd"] != self.wd_floor
                or not self.wd_floor >= ro.get("wdMin", math.inf)+.003):
            raise UnsafeMove("unverified tilt, eucentricity or clearance")


    def grab(self, **controls):
        frame = super().grab(**controls)
        if getattr(self, "flat_fit", False) and frame.ro.get("charging") is not False:
            raise Stop("charging or missing readout")
        if self.progress is not None:
            row = dict(frame=self.log.n-1 if self.log else None, pixel_m=float(frame.pixel), pixel_nm=float(frame.pixel)*1e9,
                       charging=frame.ro.get("charging"), **_geometry(self, frame.ro))
            if self.fixed_tilt is not None:
                if self.focusing:
                    h, w = frame.img.shape
                    x0, _, x1, _ = frame.box
                    frame.box = (x0, h*7//16, x1, h*9//16)
                row["wall"] = None if getattr(self, "flat_fit", False) else cone.tilted_wall_angle(
                    frame.view, frame.pixel, tilt=row["tilt_rad"])
            self.progress.setdefault("geometry", []).append(row)
            _save(self, self.progress)
        return frame

    def seconds(self):
        return self.clock() - self.t0

    def _check_alarm(self):
        if self.ro.get("touchAlarm"):
            self.alarm = True
        if self.pose_failed:
            raise UnsafeMove("pose verification failed; writes locked")
        super()._check_alarm()
        if self.fixed_tilt is not None:
            st = self.ro.get("stage", {})
            wd = self.pending_wd if self.pending_wd is not None else self.wd_floor
            minimum = self.ro.get("wdMin")

            def matches(data, key, expected):
                value = data.get(key)
                return isinstance(value, (float, int)) and math.isclose(value, expected, abs_tol=1e-9)

            if (self.ro.get("touchAlarm") is not False
                    or not all(matches(data, "tilt", self.fixed_tilt) and matches(data, "wd", wd)
                               for data in (st, self.c))
                    or (self.opening_rot is not None and not matches(st, "rot", self.opening_rot))
                    or (self.approach_min is not None and
                        (not matches(self.ro, "wdMin", self.approach_min)
                         or not 0 < minimum <= wd-.003
                         or st["wd"] < MIN_WD or self.c["wd"] < MIN_WD))):
                self.pose_failed = True
                raise UnsafeMove("lost start pose or alarm readout")

    def _check_time(self):
        if self.seconds() >= self.max_seconds:
            raise Stop(f"time limit of {self.max_seconds:g} s")

    def set(self, **values):
        if self.alarm:
            raise UnsafeMove("touch alarm: no further control writes")
        self._check_alarm()
        if {"wd", "stageZ", "rot"} & values.keys():
            raise UnsafeMove("no Z, wd or rotation writes")
        if self.fixed_tilt is not None and "tilt" in values:
            raise UnsafeMove("start tilt locked")
        b = values.get("tilt", 0.)
        if b != 0:
            if (not 0 < b <= min(self.target, self.tilt_ceiling, math.radians(HARD_CAP_DEG),
                                 self.limits.get("tilt", {}).get("max", 0))
                    or len(values) != 1 or not 0 < b-self.c["tilt"] <= STEP+1e-10):
                raise UnsafeMove("outside tilt ladder")
            self.clearance(self.c["tilt"])
        for k in ("stageX", "stageY"):
            if k in values:
                lim = self.limits.get(k, {})
                values[k] = float(min(max(values[k], lim.get("min", -math.inf)), lim.get("max", math.inf)))
        if any(k not in self.c or self.c[k] != v for k, v in values.items()):
            if self.writes >= self.max_writes:
                raise Stop(f"write limit of {self.max_writes}")
            self._check_time()
        moving = "tilt" in values and b != self.c.get("tilt")
        result = super().set(**values)
        if moving:
            self.wait(.4)
            if b or self.target:
                self.clearance(b)
        return result

    def act(self, name):
        raise UnsafeMove("this script presses no buttons")

    def wait(self, seconds):
        self._check_time()
        if self.seconds() + seconds >= self.max_seconds:
            raise Stop("not enough time for next scan")
        return super().wait(seconds)

    def refresh(self):
        self._check_time()
        state = super().refresh()
        self._check_alarm()
        return state


def _geometry(scope, ro):
    st = ro.get("stage", {})
    return dict(tilt_rad=st.get("tilt"), rot_rad=st.get("rot"), z_m=scope.c.get("wd"), wd_m=st.get("wd"),
                lensMeta=ro.get("panel", {}).get("lensMeta"), touchAlarm=ro.get("touchAlarm"))


def _recenter(frame):
    # With srot=0 the square may be rotated. Gate by projected area, not aspect.
    a = ndi.gaussian_filter(frame.view.astype(float), 3)
    labels, _ = ndi.label(a > np.mean(np.percentile(a, [20, 99])))
    candidates = []
    h, w = a.shape
    for i, (y, x) in enumerate(ndi.find_objects(labels), 1):
        if min(x.start, y.start, w-x.stop, h-y.stop) < 2:
            continue
        v, u = np.where(labels[y, x] == i)
        side = frame.pixel*math.sqrt(len(v)/math.cos(frame.ro["stage"]["tilt"]))
        if 50e-6 < side < 70e-6:
            u, v = x.start+u.mean(), y.start+v.mean()
            if math.hypot(u-w/2, v-h/2)*frame.pixel < 10e-6:
                candidates.append(frame.to_stage(u, v))
    if len(candidates) != 1:
        raise Stop("cannot verify tilted square")
    return candidates[0]


def _tilt(scope, out):
    area = out["area"]
    scope.set(stageX=area["x"], stageY=area["y"], srot=0., detector="bse", mag=SURVEY_MAG)
    scope.wait(.4)
    b = 0.
    for n in range(1, math.ceil(scope.target/STEP)+1):
        scope.clearance(b)
        b = min(n*STEP, scope.target)
        scope.set(tilt=b)
        frame = scope.grab()
        scope.clearance(b)
        if frame.ro.get("charging") or abs(frame.srot) > 1e-8 or scope.c["detector"] != "bse":
            raise Stop("unusable tilt registration")
        x, y = _recenter(frame)
        area.update(x=x, y=y)
        scope.set(stageX=x, stageY=y)
        scope.wait(.4)
        _save(scope, out)


def _run(scope, out):
    if scope.target:
        scope.clearance(scope.c["tilt"])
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

    pixel = frames[0].pixel
    image, to_stage = survey.mosaic(frames, pixel)
    area = cone.find_test_area(image, pixel)
    if not area:
        raise Stop("no unique test square")
    u, v, side = area
    x, y = to_stage(u, v)
    out["area"] = dict(x=x, y=y, side_m=side*pixel)
    if scope.target:
        _tilt(scope, out)
    _ladder(scope, out)


def _save(scope, out):
    out.update(writes=scope.writes, seconds=round(scope.seconds(), 1), touchAlarm=scope.alarm)
    if scope.log:
        out["saved_frames"] = scope.log.n
        path = scope.log.dir / "cone.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=2, default=str))
        tmp.replace(path)


def _lower(scope, steps):
    change = signal.lower_current(scope, steps)
    if not change:
        return False
    old = scope.c["spot"]
    scope.set(**change)
    scope.refresh()
    if scope.c["spot"] >= old:
        raise Stop("current reduction refused")
    return True


def _plan(scope, target):
    scope.refresh()
    limit = 3.5e-4 if scope.fixed_tilt is not None and target == 2200 else SAFE_RATE
    first = True
    while True:
        rate = signal.dose_rate(scope)
        if not rate or scope.c.get("reduced"):
            raise Stop("unknown full-frame dose")
        cap = scope.ro["mag"] * math.sqrt(limit / rate)
        if cap >= target and not first:
            return target
        steps = max(1, math.ceil(2*math.log(target/cap, signal.SPOT_STEP)))
        if not _lower(scope, steps):
            return min(target, math.floor(cap))
        first = False


def _recover(scope, area):
    # At low zoom the entire square fits in the scanned field. Move by
    # one final field instead; no unexposed patch is guaranteed there.
    if getattr(scope, "flat_fit", False):
        raise Stop("charging on flat square")
    width = scope.ro["hfw"]
    offset = width if width*1.5 <= area["side_m"]*.47 else width*scope.ro["mag"]/TARGETS[-1]
    if offset*1.5 > area["side_m"]*.47:
        raise Stop("no room for recovery")
    _lower(scope, 1)  # already at the floor on the final rung
    scope.set(mag=SURVEY_MAG)
    scope.set(stageX=area["x"]+offset, stageY=area["y"])
    for _ in range(6):
        if not scope.wait(2).get("charging"):
            return
    raise Stop("charging did not clear")


def _relevel(scope, view):
    """One auto_levels gain step, without switching to a high-dose reduced field."""
    lo, hi, dark, bright = vision.levels(view)
    gain = .6 if min(dark, bright) > .01 else .8
    c, b = scope.c["contrast"], scope.c["brightness"]
    new = tune._clamp(scope, "contrast", c + math.log(gain)/tune.CONTRAST_LOG_GAIN)
    gain = math.exp((new-c)*tune.CONTRAST_LOG_GAIN)
    mid = .5 + gain*((lo+hi)/2-.5-b/100) + b/100
    scope.set(contrast=new, brightness=tune._clamp(scope, "brightness", b+100*(.5-mid)))


def _optics(scope, capture, mag, row, middle, discharge=None):
    """Trials only from 2000x: at 1000x the pillars are 6 px apart, and three scans at 90 e-/px charged the square
    (run 20261217-030512). After a charged trial: start values back, discharge, one fresh baseline."""
    if mag < 2000:
        return row
    keys = [k for k in ("focus", "stigX", "stigY") if k in scope.c]
    start = {k: scope.c[k] for k in keys}
    try:
        return _trials(scope, capture, mag, row, middle)
    except ChargedTrial:
        if discharge is None:
            raise
        discharge()
        scope.set(**start)
        return capture(mag)


def _split_bound(xs, peaks):
    """Weighted log-amplitude fits, allowing one Fourier noise unit per peak."""
    centres, variances = [], []
    origin = np.mean(xs)
    grid = (np.asarray(xs)-origin)*1e6
    for q in np.array(peaks).T:
        use = q >= max(4., .2*q.max())
        if use.sum() < 5:
            return None
        x, w = grid[use], q[use]
        design = np.vander(x, 3)*w[:, None]
        target = np.log(w)*w
        a, b, c = np.linalg.lstsq(design, target, rcond=None)[0]
        if a >= 0 or not x.min() < -b/(2*a) < x.max():
            return None
        gradient = np.array([b/(2*a*a), -1/(2*a), 0])
        rss = np.sum((design@[a,b,c]-target)**2)
        variances.append(gradient@np.linalg.inv(design.T@design)@gradient*max(1., rss/(len(w)-3)))
        centres.append(origin-b/(2*a)*1e-6)
    return [float(v) for v in centres], float(abs(centres[0]-centres[1])*1e6+2*np.sqrt(sum(variances)))


def _trials(scope, capture, mag, row, middle):
    """A split alone cannot constrain two stig controls. Also maximize
    the product of both fundamentals at the circle of least confusion."""
    start = scope.c["focus"]

    def quality(r):
        a, b = r["peaks"]
        return a*b if min(a, b) >= 3 else 0.

    if not middle:
        step = 20e-6 if mag <= 2200 else 8e-6
        candidates = [(row, start)]
        for sign in (-1, 1):
            f = tune._clamp(scope, "focus", start + sign*step)
            candidates.append((capture(mag, focus=f), f))
        best, f = max(candidates, key=lambda pair: quality(pair[0]))
        scope.set(focus=f)
        return best

    report = row["line_search"] = {"sweeps": [], "ok": False}

    def scan(centre, step, radius):
        xs = [tune._clamp(scope, "focus", centre+i*step)
              for i in range(-radius, radius+1)]
        peaks = [capture(mag, focus=f)["peaks"] for f in xs]
        lines = cone.line_foci(xs, peaks)
        report["sweeps"].append(dict(focus=xs, peaks=peaks, lines=lines))
        return lines

    lines = scan(start, 20e-6, 7)
    if lines is None:
        scope.set(focus=start)
        return row
    mid = sum(lines)/2
    best = capture(mag, focus=mid)
    keys = ("stigX", "stigY")
    if not all(k in scope.limits and k in scope.c for k in keys):
        return best
    original = {k: scope.c[k] for k in keys}
    baseline = best
    # When the lines are far apart the midpoint lies below the noise
    # floor for BOTH directions (092446). Find the basin before local
    # refinement. A line moves about 180 um per control unit.
    if getattr(scope, "flat_fit", False) or not quality(best) or abs(lines[0]-lines[1]) > 100e-6:
        radius = np.clip(abs(lines[0]-lines[1])/360e-6, .36, .65)
        at = np.array(list(original.values()))
        origin = at.copy()
        report["pairs"] = []

        def pair(point):
            if max(abs(point-origin)) > .9:
                return -math.inf
            controls = {k: float(x) for k, x in zip(keys, point)}
            if any(tune._clamp(scope, k, x) != x for k, x in controls.items()):
                return -math.inf
            q = [capture(mag, focus=mid+d, **controls)["peaks"] for d in (-18e-6, 18e-6)]
            report["pairs"].append(dict(**controls, peaks=q))
            return float(np.log(np.maximum(q, 1.)).sum())

        points = [at] + [at+radius*np.array([np.cos(a), np.sin(a)])
                         for a in np.arange(8)*np.pi/4]
        at = max(points, key=pair)
        for step in (.18, .1):
            for axis in np.eye(2):
                delta = step*axis
                a, b, c = (pair(at+i*delta) for i in (-1, 0, 1))
                curvature = 2*b-a-c
                shift = ((c-a)/(2*curvature) if np.isfinite(curvature) and curvature > .08
                         else np.argmax([a,b,c])-1)
                at = at+np.clip(shift, -1, 1)*delta
        best = capture(mag, focus=mid, **dict(zip(keys, at.tolist())))
        check = scan(mid, 12e-6, 5)
        if getattr(scope, "flat_fit", False):
            sweep = report["sweeps"][-1]
            fitted = _split_bound(sweep["focus"], sweep["peaks"])
            if fitted:
                report.update(verified_lines_m=fitted[0], split_bound_um=fitted[1])
            check = fitted[0] if fitted and fitted[1] < 10 else None
        if check and abs(check[0]-check[1]) < 10e-6 and quality(best) >= max(25., .95*quality(baseline)):
            mid = sum(check)/2
            report.update(ok=True, midpoint=mid, **{k: scope.c[k] for k in keys})
            return capture(mag, focus=mid)
        scope.set(focus=mid, **original)
        return baseline
    for step in (.2, .1, .05):
        for key in keys:
            value = current = scope.c[key]
            for sign in (-1, 1):
                trial = tune._clamp(scope, key, current+sign*step)
                candidate = capture(mag, **{key: trial})
                if quality(candidate) > quality(best)*1.02:
                    best, value = candidate, trial
            scope.set(**{key: value})
        check = scan(mid, 20e-6, 5)
        if check is not None:
            mid = sum(check)/2
            best = capture(mag, focus=mid)
            if step <= .1 and abs(check[0]-check[1]) < 10e-6 and quality(best) >= .95*quality(baseline) and quality(best):
                report.update(ok=True, midpoint=mid, **{k: scope.c[k] for k in keys})
                return best
        else:
            scope.set(focus=mid)
    scope.set(focus=sum(lines)/2, **original)
    return baseline


def _ladder(scope, out):
    area = out["area"]
    flat = getattr(scope, "flat_fit", False)
    if not flat:
        scope.set(stageX=area["x"], stageY=area["y"], detector="bse")
    if scope.c["detector"] != "bse":
        raise Stop("BSE unavailable")
    recovered = False

    def capture(mag, burst=None, **controls):
        nonlocal recovered
        retried = False
        while True:
            frame = scope.grab(mag=mag, **controls)
            ro = frame.ro
            try:
                score = float(vision.robust_sharpness(frame.view))
            except vision.NoiseError:
                score = None
            row = dict(frame=scope.log.n-1 if scope.log else None,
                       detector=scope.c["detector"], mag=ro["mag"], pixel_m=float(frame.pixel), pixel_nm=float(frame.pixel)*1e9,
                       charging=ro.get("charging"), rate=signal.dose_rate(scope),
                       spot=scope.c["spot"], electrons=signal.electrons_per_px(scope),
                       dwell=scope.c["dwell"], focus=scope.c["focus"],
                       sharpness=score,
                       stageMeta=ro.get("panel", {}).get("stageMeta"), **_geometry(scope, ro))
            if scope.fixed_tilt is not None:
                row["wall"] = out["geometry"][-1]["wall"]
                row.update(peaks=cone.pillar_peaks(frame), band=cone.pillar_peaks(frame, True),
                           stigX=scope.c.get("stigX"), stigY=scope.c.get("stigY"))
            out["frames"].append(row)
            _save(scope, out)
            if controls and scope.fixed_tilt is not None and (row["charging"] or score is None):
                kind = ChargedTrial if row["charging"] else Stop
                raise kind("invalid optical trial: charging or clipping")
            if not row["charging"]:
                if score is not None:
                    if burst is not None:
                        burst.append(frame.view.astype(float))
                    return row
                if retried:
                    raise Stop("noise still unmeasurable after levels retry")
                retried = True
                if burst is not None:
                    burst.clear()
                _relevel(scope, frame.view)
                continue
            if burst is not None:
                burst.clear()
            if recovered:
                raise Stop("charging recurred after recovery")
            recovered = True
            _recover(scope, area)

    def discharge():
        nonlocal recovered
        if recovered:
            raise Stop("charging recurred after recovery")
        recovered = True
        _recover(scope, area)

    previous = SURVEY_MAG
    last = None
    for target in TARGETS:
        if scope.fixed_tilt is not None and target < 2000:
            continue
        mag = _plan(scope, min(target, scope.limits["mag"]["max"]))
        if mag <= previous:
            raise Stop("magnification capped")
        if scope.fixed_tilt is not None and "dwell" in scope.limits:
            scope.set(dwell=signal.dwell_for(scope, 90, scope.c["dwell"]))
        if scope.fixed_tilt is not None and target == 2200:
            if mag < 2000:
                raise Stop("below optical search floor")
            if flat:
                scope.set(mag=mag, stageX=area["x"], stageY=area["y"])
            else:
                scope.set(mag=mag)
            out["prepare"]["alignment"] = tune.align_fast(scope)
        row = capture(mag)
        if scope.fixed_tilt is not None:
            row = _optics(scope, capture, mag, row, target == 2200, discharge)
        if flat and target == 2200 and not any(r.get("line_search", {}).get("ok") for r in out["frames"]):
            raise Stop("unverified stigmator split")
        if target == TARGETS[-1]:
            best = row
            if scope.fixed_tilt is None and row["sharpness"] < last["sharpness"] and "focus" in scope.limits:
                lim = scope.limits["focus"]
                for delta in (-20e-6, 20e-6):
                    focus = row["focus"] + delta
                    if lim["min"] <= focus <= lim["max"]:
                        trial = capture(mag, focus=focus)
                        if trial["sharpness"] > best["sharpness"]:
                            best = trial
                scope.set(focus=best["focus"])
            out["best_frame"] = best["frame"]
        if flat and target == 4500:
            previous, last = mag, row
            continue
        if scope.fixed_tilt is not None and target >= 4500:
            # Independent full-field repeats only at the selected focus. Never
            # combine across a recovery move or a gain change.
            burst = []
            total = 0.
            for _ in range(12):
                if scope.max_seconds-scope.seconds() < (60 if target == 4500 else 10):
                    break
                repeat = capture(mag, burst=burst)
                if len(burst) == 1:
                    total = 0.
                total += repeat["electrons"] or 0.
                if len(burst) >= (4 if target == 4500 else 8) and total >= 40:
                    break
            if total < 40:
                raise Stop("insufficient averaged signal")
            repeat["effective_electrons"] = total
            if flat:
                from .cone_fit import estimate
                path = scope.log.dir / "cell.npy" if scope.log else None
                out["fit"] = estimate(burst, repeat["pixel_m"], scope.opening_rot, path)
            elif len(burst) > 1:
                repeat["average"] = dict(count=len(burst), wall=cone.tilted_wall_angle(
                    np.mean(burst, axis=0), repeat["pixel_m"], tilt=scope.fixed_tilt))
                _save(scope, out)
        previous, last = mag, row
        if mag < target:
            raise Stop("magnification capped")


def _band_focus(scope, short=False):
    scope.focusing = True
    try:
        report = tune.focus_report(scope, steps=(60e-6,) if short else (200e-6, 60e-6), n=(5,) if short else (9, 5),
                                   rsize=50, max_shift=1, bins=(2, 4, 8))
        return {k: report[k] for k in ("ok", "focus", "reason")}
    finally:
        scope.focusing = False


def _approach(scope, out, target):
    scope.check_target(target)
    scope.approach_min = scope.ro["wdMin"]
    scope.approach_target = target
    steps = out["approach"] = []
    offset = np.zeros(2)
    scope.approved_step = WD_STEP
    try:
        while scope.wd_floor > target:
            old = scope.wd_floor
            wd = target if old-target <= scope.approved_step+1e-12 else old-scope.approved_step
            focus = scope.c["focus"] + (wd-old)
            if not scope.limits["focus"]["min"] <= focus <= scope.limits["focus"]["max"]:
                raise Stop("predicted focus out of range")
            record = dict(requested=wd, shift_px=None)
            steps.append(record)
            try:
                scope._wd_step(wd)
                frame = scope.grab(focus=focus)
                if not math.isclose(scope.c["focus"], focus, abs_tol=1e-8):
                    raise Stop("WD focus tracking refused")
                area = cone.tilted_test_area(frame)
                if not area or frame.ro.get("charging"):
                    raise Stop("lost array during WD approach")
                delta = []
                for axis in ("x", "y"):
                    key = "stage"+axis.upper()
                    lim = scope.limits[key]
                    if not lim["min"] <= area[axis] <= lim["max"]:
                        raise Stop("array outside travel")
                    delta.append(area[axis]-frame.ro["stage"][axis])
                centre = frame.matrix() @ delta / frame.pixel
                shift = centre - offset
                size = np.asarray(frame.img.shape[::-1])
                half = np.abs(frame.matrix()).sum(axis=1)*area["side_m"]/(2*frame.pixel)
                recenter = wd == target or not np.all(abs(centre)+half <= size/8)
                record.update(shift_px=shift.tolist(), offset_px=centre.tolist(), recenter=recenter)
                if recenter:
                    scope.set(stageX=area["x"], stageY=area["y"])
                    offset = np.zeros(2)
                else:
                    offset = centre
                # Predict the entire projected square, including any residual
                # offset when we saved an XY write. Never extrapolate twice.
                remaining = wd-target
                candidate = remaining/max(1, math.ceil(remaining/WD_MAX_STEP))
                predicted = offset + shift*(candidate/(old-wd))
                scope.approved_step = candidate if np.all(abs(predicted)+half <= size/4) else WD_STEP
                out["area"] = area
            finally:
                st = scope.ro.get("stage", {})
                record.update(wd=scope.c.get("wd"), stage_wd=st.get("wd"), tilt=st.get("tilt"),
                              alarm=scope.ro.get("touchAlarm"), focus=scope.c.get("focus"),
                              wdMin=scope.ro.get("wdMin"))
                _save(scope, out)
    finally:
        scope.approach_target = None
        scope.approved_step = WD_STEP


def _start_view(scope, out, approach=None, fallback=_run):
    start = out["start"] = _geometry(scope, scope.ro)
    _save(scope, out)
    b = start["tilt_rad"]
    if b is None or not 0 <= b <= math.pi/4 or not math.isclose(b, scope.c["tilt"], abs_tol=1e-8):
        raise UnsafeMove("invalid opening tilt")
    if approach is not None and not math.radians(10) <= b <= math.radians(26):
        raise UnsafeMove("WD approach requires opening tilt 10 to 26 degrees")
    if b < math.radians(10) and getattr(scope, "require_tilt", False):
        raise Stop("opening tilt too low")
    if b < math.radians(10) and not getattr(scope, "flat_fit", False):
        out["fallback"] = "start tilt below 10 degrees; using flat path"
        _save(scope, out)
        return fallback(scope, out)
    if not (start["wd_m"] or 0) >= .006:
        raise UnsafeMove("start WD below 6 mm")
    if b > math.radians(HARD_CAP_DEG) or not math.isfinite(start["rot_rad"]):
        raise UnsafeMove("outside start pose limits")
    scope.clearance(b)
    for key in ("stageX", "stageY"):
        lim = scope.limits[key]
        if not -.0006 <= lim["min"] <= 0 <= lim["max"] <= .0006:
            raise UnsafeMove("unexpected XY travel")
    scope.fixed_tilt = b
    scope.opening_rot = start["rot_rad"]
    if approach is not None:
        scope.check_target(approach)
    controls = {k: 0. for k in ("bsX", "bsY") if k in scope.limits}
    if "res" in scope.limits:
        controls["res"] = "1024x768"
    scope.set(detector="bse", srot=0., reduced=False, mag=SURVEY_MAG,
              stageX=-90e-6, stageY=0., **controls)
    if scope.c["detector"] != "bse" or scope.c["srot"] != 0:
        raise Stop("BSE or zero scan rotation unavailable")
    prep = out["prepare"] = dict(signal=signal.boost(scope), focus_band="centre 1/8 of rows")
    prep["levels_ok"] = tune.auto_levels(scope, rsize=50)
    prep["focus"] = _band_focus(scope)
    out["writes_prepare"] = scope.writes
    overview = scope.grab(mag=100, stageX=0., stageY=0.)
    out["survey"] = dict(tiles=1, mag=100)
    if overview.ro.get("charging"):
        raise Stop("charging in tilted survey")
    area = out["area"] = cone.tilted_test_area(overview)
    if not area:
        raise Stop("no unique tilted test square")
    for axis in ("x", "y"):
        lim = scope.limits["stage"+axis.upper()]
        if not lim["min"] <= area[axis] <= lim["max"]:
            raise Stop("square outside travel")
    if approach is not None:
        scope.set(stageX=area["x"], stageY=area["y"])
        _approach(scope, out, approach)
        area = out["area"]
    if not getattr(scope, "flat_fit", False):
        scope.set(stageX=area["x"], stageY=area["y"], mag=SURVEY_MAG)
    scope.set(focus=tune._clamp(scope, "focus", scope.ro["stage"]["wd"]-90e-6))
    _ladder(scope, out)


def collect_cone(scope, tilted_start=False, approach=None, fallback=_run):
    out = {"area": None, "frames": [], "stopped": None}
    scope.progress = out
    try:
        if tilted_start:
            _start_view(scope, out, approach, fallback)
        elif approach is not None:
            raise UnsafeMove("approach needs tilted start")
        else:
            _run(scope, out)
    except Stop as e:
        out["stopped"] = str(e)
    except UnsafeMove as e:
        out["stopped"] = f"unsafe: {e}"
    except BaseException as e:
        out["stopped"] = f"error: {type(e).__name__}: {str(e)[:200]}"
        raise
    finally:
        scope.progress = None
        _save(scope, out)
    return out



def flat_measure(scope):
    """Only reduce tilt. Lock the level pose before searching the square."""
    scope.flat_fit = True
    if not 0 <= scope.c["tilt"] <= math.pi/4:
        raise UnsafeMove("unexpected opening tilt")
    scope.set(tilt=0.)
    scope.refresh()
    scope.clearance(0.)
    out = collect_cone(scope, tilted_start=True)
    if out["stopped"]:
        return dict(ok=False, error=out["stopped"])
    return out.get("fit", dict(ok=False, error="missing fit"))
