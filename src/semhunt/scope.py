"""Scope: one SEM session with logging, stage geometry, safety checks and few round trips."""
import math
from dataclasses import dataclass

import numpy as np

SETTLE = 0.3          # s; the image settles about 0.2 s after a stage move
SCAN_KEYS = {"dwell", "res", "reduced", "rsize", "tvScan", "tvres"}   # these change frameTime


class UnsafeMove(RuntimeError):
    pass


@dataclass
class Frame:
    img: np.ndarray        # (H, W) uint16
    ro: dict               # read-outs at acquisition
    srot: float = 0.0
    box: tuple | None = None   # (x0, y0, x1, y1) that is freshly scanned; None = all of it

    @property
    def pixel(self):
        return self.ro["pixel"]

    @property
    def view(self):
        """Only the freshly scanned pixels."""
        if self.box is None:
            return self.img
        x0, y0, x1, y1 = self.box
        return self.img[y0:y1, x0:x1]

    def matrix(self):
        """2x2 M with image shift [px * pixel] = M @ stage shift [m].

        Measured on the live simulator (scripts/geometry_probe.py, 2026-12-15): M = R(srot) T(tilt) R(rot),
        R(a) = [[cos a, -sin a], [sin a, cos a]], T = diag(1, cos tilt). The tilt axis is the image X axis.
        srot alone, rot alone, tilt alone and rot with tilt were measured; srot combined with the others is assumed.
        """
        st = self.ro["stage"]
        rot = lambda a: np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        return rot(self.srot) @ np.diag([1.0, math.cos(st.get("tilt", 0.0) or 0.0)]) @ rot(st.get("rot", 0.0) or 0.0)

    def to_stage(self, u, v):
        """Stage (x, y) that centres full-frame pixel (u, v), for any scan rotation, stage rotation and tilt."""
        h, w = self.img.shape
        st = self.ro["stage"]
        dx, dy = np.linalg.solve(self.matrix(), [(u - w / 2) * self.pixel, (v - h / 2) * self.pixel])
        return float(st["x"] - dx), float(st["y"] - dy)


class Scope:
    def __init__(self, session, log=None, wd_margin=1e-3):
        self.s, self.log, self.wd_margin = session, log, wd_margin
        state = session.state()
        self.c, self.ro = dict(state["controls"]), state["readouts"]
        self._frame_time = self.ro["frameTime"]
        self._settle = False
        self.writes = 0          # control changes, button presses and answers sent (the action budget)
        # Closest stage Z and largest tilt allowed. They start at the run's own start values, which are the
        # only ones known to be safe; only pilot.approach() lowers wd_floor, after measuring the real gap.
        self.wd_floor = self.c.get("wd")
        self.tilt_ceiling = abs(self.c.get("tilt", 0.0) or 0.0)
        schema = session.schema()
        self.limits = {x["key"]: x for x in schema["controls"]}
        self.actions = set(schema["actions"])
        self._event("open", controls=self.c, readouts=self.ro, actions=sorted(self.actions))

    def _event(self, kind, **data):
        if self.log:
            self.log.event(kind, **data)

    # ---- controls
    def set(self, **values):
        """Set only the controls that change; a no-op costs no write."""
        new = {k: v for k, v in values.items() if k not in self.c or self.c[k] != v}
        if not new:
            return {}
        if "wd" in new:
            floor = self.ro.get("wdMin", 0.0) + self.wd_margin
            if self.wd_floor is not None:
                floor = max(floor, self.wd_floor - 1e-9)
            if new["wd"] < floor:
                raise UnsafeMove(f"wd {new['wd']:.4g} m is below the safe floor {floor:.4g} m")
        if "tilt" in new and abs(new["tilt"]) > self.tilt_ceiling + 1e-9:
            raise UnsafeMove(f"tilt {new['tilt']:.4g} rad is above the allowed {self.tilt_ceiling:.4g} rad")
        self.writes += 1
        applied = self.s.set(**new)["applied"]
        self.c.update(applied)
        if SCAN_KEYS & new.keys():
            self._frame_time = None
        if {"stageX", "stageY", "wd", "tilt", "rot"} & new.keys():
            self._settle = True
        self._event("set", requested=new, applied=applied)
        return applied

    def act(self, name):
        if name not in self.actions:
            raise ValueError(f"{name} is locked or unknown in this session")
        self._event("act", name=name)
        self.writes += 1
        r = self.s.act(name)
        self.refresh()
        return r

    def wait(self, seconds):
        r = self.s.wait(seconds)
        self.ro = r["readouts"]
        if "controls" in r:
            self.c.update(r["controls"])
        self._frame_time = self.ro.get("frameTime")  # wait returns fresh timing, even after changing dwell
        self._event("wait", seconds=seconds, t=self.ro["t"])
        self._check_alarm()
        return self.ro

    def refresh(self):
        st = self.s.state()
        self.c.update(st["controls"])
        self.ro, self._frame_time = st["readouts"], st["readouts"]["frameTime"]
        return st

    def budget(self):
        """Budget used so far in a scored run, or None in the sandbox."""
        return self.refresh().get("run")

    def _check_alarm(self):
        if self.ro.get("touchAlarm"):
            self._event("touch_alarm", stage=self.ro["stage"])
            raise UnsafeMove("touch alarm: the stage is too near the lens")

    # ---- imaging
    def grab(self, **controls):
        """Set controls, scan one full fresh frame, return it. Settling is included in the same wait."""
        self.set(**controls)
        if self._frame_time is None:
            self._frame_time = self.s.readouts()["frameTime"]
        left = self._frame_time + 0.05 + (SETTLE if self._settle else 0.0)
        while left > 0:
            self.wait(min(left, 60.0))
            left -= 60.0
        self._settle = False
        img = self.s.image()
        if self.log:
            self.log.frame(img, self.ro)
        frame = Frame(img, self.ro, float(self.c.get("srot", 0.0) or 0.0), self._box(img.shape))
        if self.on_frame:
            self.on_frame(frame)
        return frame

    on_frame = None                 # called with every new frame, for example to follow the charge drift

    def _box(self, shape):
        if not self.c.get("reduced"):
            return None
        h, w = shape
        f = float(self.c.get("rsize", 100)) / 100
        bw, bh = int(w * f), int(h * f)
        return (w - bw) // 2, (h - bh) // 2, (w + bw) // 2, (h + bh) // 2

    # ---- stage
    def goto(self, x, y):
        return self.set(stageX=float(x), stageY=float(y))

    def centre_on(self, frame, u, v):
        return self.goto(*frame.to_stage(u, v))

    # ---- answers (these spend an attempt)
    def submit_here(self):
        """Submit the current stage position as a locate answer."""
        st = self.refresh()["readouts"]["stage"]
        return self._submit(x=st["x"], y=st["y"])

    def submit_value(self, value):
        return self._submit(value=float(value))

    def submit_alignment(self):
        return self._submit()

    def _submit(self, **answer):
        if getattr(self.s, "challenge", None) is None:
            raise RuntimeError("a sandbox session takes no answers")
        self._event("submit", answer=answer)
        r = self.s.submit(**answer)
        self._event("verdict", result=r)
        return r
