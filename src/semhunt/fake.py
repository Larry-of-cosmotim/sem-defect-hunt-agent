"""Offline stand-in for semtwin.Session, for testing code paths without a key.

It copies the documented geometry and API. Optics, detector response and the specimen are
invented, so results here say nothing about performance on the real simulator.
"""
import math

import numpy as np

H, W = 768, 1024
NUM = {"hv": (1e3, 3e4, 15e3), "mag": (100, 5e5, 300), "focus": (1.5e-3, 0.04, 11.2e-3), "dwell": (1e-7, 1e-4, 1e-6),
       "contrast": (0, 100, 50), "brightness": (-100, 100, 0), "stigX": (-1, 1, 0), "stigY": (-1, 1, 0),
       "stageX": (-6e-4, 6e-4, 0), "stageY": (-6e-4, 6e-4, 0), "wd": (2e-3, 0.04, 0.01), "tilt": (-1, 1, 0),
       "srot": (-math.pi, math.pi, 0), "apX": (-1, 1, 0), "apY": (-1, 1, 0), "scX": (-1, 1, 0), "scY": (-1, 1, 0),
       "rsize": (10, 100, 25)}

BOND_PADS = ((-2.72e-4, -5.12e-4), (8.8e-5, -5.12e-4), (-1.12e-4, 5.28e-4), (2.88e-4, 5.28e-4))
BOND_HALF = 60e-6      # m; bond pads like those along the edges of the real die. Their edges fall in the gaps
                       # of the 40 um pattern, so they cut no pattern cell in half


class FakeSession:
    ANGLE, ASTIG, SURFACE = 5e-3, 300e-6, -80e-6     # beam half angle, focus split per stig unit, surface height

    def __init__(self, seed=0, challenge=None, budget=None):
        r = np.random.default_rng(seed)
        self.rng, self.challenge, self.id = r, challenge, "fake"
        self.extras = []            # decoys: (x, y, radius, level) discs drawn like the particle
        self.budget = budget        # e.g. {"time": 1200, "actions": 420, "attempts": 3}: state() then reports "run"
        self.answers = []
        self.combs = []             # test switch (add_combs): (x, y, half width, half height) of comb-finger areas
        self.c = {k: v[2] for k, v in NUM.items()} | {"reduced": False, "detector": "etd"}
        self.truth = {"particle": tuple(r.uniform(-4e-4, 4e-4, 2)), "radius": 3e-6,
                      "stig": tuple(r.uniform(-0.3, 0.3, 2)), "ap": tuple(r.uniform(-0.4, 0.4, 2)),
                      "sc": tuple(r.uniform(-0.4, 0.4, 2))}
        self.t, self.img, self.writes = 0.0, np.zeros((H, W), np.uint16), 0
        self.submitted = None
        self.charge_above = None    # A * magnification above which the sample charges; None = never (no spot control)
        self.charge_dose, self.charge_tau, self.q = None, 10.0, 0.0      # C/m2 at which it charges, leak [s], charge

    def enable_charging(self, above, spot=8):
        """Test switch: adds a spot control; `charging` is True, and the particle and decoys are not drawn, while
        beam current x magnification > ``above``."""
        self.charge_above, self.c["spot"] = above, spot

    def enable_dose_charging(self, threshold=0.009, tau=10.0, spot=8):
        """Test switch, the model fitted to the saved runs: charge builds with beam current / field area [C/m2/s],
        leaks with ``tau`` and is dropped by a stage move of more than 5 um; `charging` while it is >= ``threshold``."""
        self.charge_above, self.c["spot"] = math.inf, spot
        self.charge_dose, self.charge_tau = threshold, tau

    def add_combs(self, centres=((-1.2e-4, 0.0), (1.2e-4, 0.0)), half=(48e-6, 55e-6), radius=0.4e-6):
        """Test switch: comb fingers along X (pitch 7 um, gaps 2.5 um, in a dark trench) and the particle, made
        small, in the middle of one gap of the first comb."""
        self.combs = [(x, y, *half) for x, y in centres]
        x, y = centres[0]
        self.truth["particle"], self.truth["radius"] = (x + 11e-6, y + 2 * 7e-6 + 5.75e-6), radius

    def current(self):
        return 4.9e-12 * 1.75 ** (self.c["spot"] - 8)

    def charging(self):
        if self.charge_dose is not None:
            return self.q >= self.charge_dose
        return self.charge_above is not None and self.current() * self.c["mag"] > self.charge_above

    def schema(self):
        ctl = [{"key": k, "kind": "number", "min": a, "max": b, "value": self.c[k]} for k, (a, b, _) in NUM.items()]
        ctl += [{"key": "reduced", "kind": "bool", "value": self.c["reduced"]},
                {"key": "detector", "kind": "select", "options": ["etd", "bse"], "value": self.c["detector"]}]
        if self.charge_above is not None:
            ctl.append({"key": "spot", "kind": "number", "min": 1, "max": 10, "value": self.c["spot"]})
        return {"controls": ctl, "actions": ["home", "photo"]}

    def set(self, **v):
        self.writes += 1
        if math.hypot(*(v.get(k, self.c[k]) - self.c[k] for k in ("stageX", "stageY"))) > 5e-6:
            self.q = 0.0
        for k, x in v.items():
            self.c[k] = float(np.clip(x, *NUM[k][:2])) if k in NUM else x
        return {"ok": True, "applied": {k: self.c[k] for k in v}, "errors": {}}

    def act(self, name):
        self.writes += 1
        return {"ok": True}

    def readouts(self):
        c, t = self.c, self.truth
        hfw = 0.127 / c["mag"]
        area = (c["rsize"] / 100) ** 2 if c["reduced"] else 1.0
        swing = lambda kx, ky, a: 25 * math.hypot(c[kx] - a[0], c[ky] - a[1])
        beam = {} if self.charge_above is None else {"probeCurrent": self.current(), "charging": self.charging()}
        return beam | {"t": self.t, "mag": c["mag"], "hfw": hfw, "pixel": hfw / W, "focus": c["focus"],
                "frameTime": 1.3 * c["dwell"] / 1e-6 * area, "wdMin": 3e-3, "touchAlarm": c["wd"] < 3e-3,
                "stage": {"x": c["stageX"], "y": c["stageY"], "wd": c["wd"], "tilt": c["tilt"], "rot": 0},
                "panel": {"apMeta": f"Wobble image swing ≈ {swing('apX', 'apY', t['ap']):.1f} px",
                          "scMeta": f"Image shift on stigmating ≈ {swing('scX', 'scY', t['sc']):.1f} px"}}

    def state(self):
        out = {"readouts": self.readouts(), "controls": dict(self.c)}
        if self.budget is not None:
            out["run"] = {"time_used": self.t, "wall_used": self.t, "sim_used": self.t, "timing": "wall",
                          "actions_used": self.writes, "attempts_used": len(self.answers)}
        return out

    def wait(self, seconds):
        self.t += seconds
        if self.charge_dose is not None:
            rate = self.current() / (0.75 * (0.127 / self.c["mag"]) ** 2)
            leak = math.exp(-seconds / self.charge_tau)
            self.q = self.q * leak + rate * self.charge_tau * (1 - leak)
        self._scan()
        return {"ok": True, "t": self.t, **self.state()}

    def image(self):
        return self.img.copy()

    def submit(self, **answer):
        """Judge like the practice server: a position within 2 um, or a diameter within 4 % (loosely)."""
        self.submitted = answer
        self.answers.append(answer)
        t = self.truth
        if "x" in answer and "y" in answer:
            err = math.hypot(answer["x"] - t["particle"][0], answer["y"] - t["particle"][1])
            ok = err <= 2e-6
        elif "value" in answer:
            err = abs(answer["value"] - 2 * t["radius"]) / (2 * t["radius"])
            ok = err <= 0.04
        else:
            return {"correct": None, "reason": "fake session: not judged", "score": 0.0}
        return {"correct": bool(ok), "error": err, "score": 0.0}

    def _scan(self):
        c, t = self.c, self.truth
        px = 0.127 / c["mag"] / W
        f = c["rsize"] / 100 if c["reduced"] else 1.0
        bw, bh = int(W * f), int(H * f)
        x0, y0 = (W - bw) // 2, (H - bh) // 2
        du = (np.arange(x0, x0 + bw) - W / 2)[None, :] * px
        dv = (np.arange(y0, y0 + bh) - H / 2)[:, None] * px
        cs, sn = math.cos(c["srot"]), math.sin(c["srot"])
        x, y = c["stageX"] - (cs * du + sn * dv), c["stageY"] - (-sn * du + cs * dv)   # as measured live
        pads = ((x % 40e-6) < 16e-6) & ((y % 40e-6) < 16e-6)
        a = 0.35 + 0.25 * pads
        for bx, by in BOND_PADS:                      # coarse features, visible even blurred at low magnification
            a = np.where((np.abs(x - bx) < BOND_HALF) & (np.abs(y - by) < BOND_HALF), 0.72, a)
        for cx, cy, hw, hh in self.combs:             # bars 4.5 um, then a 2.5 um gap
            inside = (np.abs(x - cx) < hw) & (np.abs(y - cy) < hh)
            a = np.where(inside, np.where((y - cy) % 7e-6 < 4.5e-6, 0.6, 0.15), a)
        if not self.charging():                       # a charging sample blanks the objects
            a = np.where(np.hypot(x - t["particle"][0], y - t["particle"][1]) < t["radius"], 0.95, a)
        for ex, ey, er, lv in [] if self.charging() else self.extras:
            a = np.where(np.hypot(x - ex, y - ey) < er, lv, a)
        if getattr(self, "wire_pattern", None):
            a = self.wire_pattern(x, y)
        # beam: Gaussian with covariance M M^T, M = angle * (defocus I + astigmatism)
        d = c["focus"] - (c["wd"] + self.SURFACE)
        p, q = (self.ASTIG * (c[k] - s) for k, s in zip(("stigX", "stigY"), t["stig"]))
        M = self.ANGLE * np.array([[d + p, q], [q, d - p]]) / px
        S = M @ M.T + np.eye(2) * (3e-9 / px) ** 2
        ky, kx = np.fft.fftfreq(bh)[:, None], np.fft.rfftfreq(bw)[None, :]
        otf = np.exp(-2 * np.pi ** 2 * (S[0, 0] * kx ** 2 + 2 * S[0, 1] * kx * ky + S[1, 1] * ky ** 2))
        a = np.fft.irfft2(np.fft.rfft2(a) * otf, s=(bh, bw))
        a += self.rng.normal(0, 0.02 * math.sqrt(1e-6 / c["dwell"]), a.shape)
        a = 0.5 + (a - 0.5) * c["contrast"] / 25 + c["brightness"] / 100
        self.img[y0:y0 + bh, x0:x0 + bw] = np.clip(a * 65535, 0, 65535).astype(np.uint16)
