"""Offline only. Run with uv run python scripts/dev/ready_optics.py [runs/<directory> ...].

Fake results are paired means for identical initial states. Replay estimates
are projections, not observations of a corrected column or submitted sizes.
"""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from semhunt import Scope, measure, optics
from semhunt.agent import Toolbox
from semhunt.agent.fake_task import make_fake


def fake(seed, task, mag, enable):
    s, brief = make_fake(seed, "measure", stigmated=False)
    brief["id"] = "try-hunt-" + task
    sc = Scope(s)
    tb = Toolbox(sc, brief)
    tb._optics_tried = not enable
    square = task == "patch-unetched"
    x, y = (8e-6, 8e-6) if square else s.truth["particle"]
    sc.grab(stageX=x, stageY=y, mag=mag, focus=.00994, brightness=0, contrast=25, dwell=1e-6)
    size = (16e-6 if square else 6e-6) / sc.ro["pixel"]
    t, w = s.t, s.writes
    optics.focus(tb, size)
    cost = s.t-t, s.writes-w
    img = sc.grab().img
    v = optics.edges(img[192:576, 256:768], size, square)
    got = v[3] if square else measure.edge_diameter(img, (512, 384), 180).diameter
    residual = np.linalg.norm(np.array([s.c["stigX"], s.c["stigY"]])-s.truth["stig"])
    return [s.ASTIG*1e6*residual, abs(got/size-1)*100, *cost, np.sqrt(v[0])]


def replay(path):
    with (path/"events.jsonl").open() as stream:
        events = list(map(json.loads, stream))
    frames = [e for e in events if e["kind"] == "frame"]
    size = next(max(e["result"]["size_px"]) for e in events
                if e.get("name") == "inspect" and e.get("result", {}).get("size_px"))
    fs = np.array([e["readouts"]["focus"]*1e6 for e in frames])
    i = next(j for j in reversed(range(len(frames)-6)) if np.allclose(np.diff(fs[j:j+7]), 100))
    rows = []
    for frame in frames[i:i+7]:
        with Image.open(path/frame["file"]) as img:
            v = optics.edges(np.array(img)[192:576, 256:768], size, "patch" in path.name)
        rows.append(v if v is not None else np.full(4, np.nan))
    rows = np.array(rows)
    j = np.nanargmin(rows[:, 0])
    if j in (0, 6):
        return None
    a, b, c = rows[j-1:j+2]
    curvature = a[0] + c[0] - 2*b[0]
    if not curvature > 0:
        return None
    # W² = floor + k(D²+p²+q²), angular harmonic = 2kD(p,q).
    # Orthogonal square faces only constrain p. Regress midpoint on W²
    # locally as a sensitivity check; focus and stig are not interchangeable.
    pq = 50*(c[1:3]-a[1:3])/curvature
    removable = curvature*(pq @ pq)/20000
    slope = np.polyfit(rows[j-1:j+2, 0], rows[j-1:j+2, 3], 1)[0]
    return np.round([*pq, np.sqrt(b[0]), np.sqrt(max(3, b[0]-removable)), -100*slope*removable/b[3]], 2)


if __name__ == "__main__":
    print("Replay: p q (um), before/projected RMS widths (px), projected midpoint shift (%)")
    for arg in sys.argv[1:]:
        print(arg, replay(Path(arg)))
    print("Fake before/after: stig (um), absolute size error (%), seconds, writes, RMS 20-80 width (px)")
    for task, mag in [("particle-find", 3600), ("particle-size", 1700), ("patch-unetched", 1450)]:
        values = [[fake(i, task, mag, enabled) for enabled in [False, True]] for i in range(8)]
        print(task, np.mean(values, axis=0).round(3))
