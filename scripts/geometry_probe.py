"""Sandbox only: how do srot, rot and tilt change the stage-to-image mapping and the clearance read-outs?"""
import json
import sys

import numpy as np

from semhunt import Scope
from semhunt.client import from_env
from semhunt.runlog import RunLog
from semhunt import tune


def shift(a, b):
    """(du, dv) in px by which the content of b is displaced relative to a (phase correlation)."""
    a = a.astype(np.float32) - a.mean(); b = b.astype(np.float32) - b.mean()
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    F = np.fft.rfft2(a * w); G = np.fft.rfft2(b * w)
    r = np.fft.irfft2(np.conj(F) * G / (np.abs(F * G) + 1e-9), s=a.shape)
    v, u = np.unravel_index(np.argmax(r), r.shape)
    return int(u - a.shape[1] if u > a.shape[1] // 2 else u), int(v - a.shape[0] if v > a.shape[0] // 2 else v), round(float(r.max()), 3)


c = from_env()
s = c.session("mems", 7)
out = []
try:
    scope = Scope(s, RunLog("geometry-mems-7"))
    scope.tilt_ceiling = 0.45          # sandbox experiment at the start distance; scored runs start tilted like this
    scope.set(mag=300)
    tune.focus(scope, steps=(400e-6, 80e-6))
    d = 40e-6
    for name, st in [("flat", {}), ("srot0.6", {"srot": 0.6}), ("rot1.0", {"rot": 1.0}), ("tilt0.4", {"tilt": 0.4}),
                     ("tilt0.4+rot1.0", {"tilt": 0.4, "rot": 1.0})]:
        scope.set(srot=0.0, rot=0.0, tilt=0.0, stageX=0.0, stageY=0.0)
        scope.set(**st)
        base = scope.grab()
        ro = base.ro
        fx = scope.grab(stageX=d)
        fy = scope.grab(stageX=0.0, stageY=d)
        px = ro["pixel"]
        mx, my = shift(base.img, fx.img), shift(base.img, fy.img)
        row = {"state": name, "wdMin": ro.get("wdMin"), "touchAlarm": ro.get("touchAlarm"), "stage": ro["stage"],
               "hfw": ro["hfw"], "expected_px": d / px,
               "dX_px": mx, "dY_px": my}
        out.append(row); print(json.dumps(row), flush=True)
    scope.set(srot=0.0, rot=0.0, tilt=0.0, stageX=0.0, stageY=0.0)
    print("writes", scope.writes, "dir", scope.log.dir)
finally:
    s.close()
