"""Replay the survey of a saved `semhunt collect` run offline: candidates as the agent's survey tool would list them.

Usage: HF_HUB_OFFLINE=1 uv run --extra vision python scripts/replay_collect.py runs/<collect run> [--dino] [--top 8]
Prints the top candidates and writes <run>/replay_sheet.png: the survey tiles in scan order (half size) with the
top candidates circled and numbered, to judge by eye whether the true defect is among them. No server contact.
"""
import argparse
import json
import math
import pathlib
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from semhunt import scout
from semhunt.agent import Toolbox
from semhunt.agent.tools import _drop_pattern, _neighbours, _region_candidates
from semhunt.scope import Frame


def replay(run, use_dino=False):
    run = pathlib.Path(run)
    info = json.loads((run / "collect.json").read_text())
    first, n = info["survey"]["first_frame"], info["survey"]["tiles"]
    names = {f"{i:04d}.png" for i in range(first, first + n)}
    rows = [json.loads(x) for x in (run / "events.jsonl").read_text().splitlines()]
    tiles = [r for r in rows if r.get("kind") == "frame" and r.get("file") in names]
    scope = SimpleNamespace(limits={"stageX": {"min": -6e-4, "max": 6e-4}, "stageY": {"min": -6e-4, "max": 6e-4}},
                            ro={"t": 0}, c={}, writes=0)
    tb = Toolbox(scope, json.loads((run / "brief.json").read_text()))
    keep, frames = [], {}
    for t in tiles:
        ro = t["readouts"]
        f = Frame(np.asarray(Image.open(run / t["file"])), ro, -ro["stage"]["rot"])     # squared up: srot = -rot
        frames[t["file"]] = f.img
        span = float(np.ptp(np.percentile(f.img[::3, ::3], [2, 98]))) or 1.0
        found = _drop_pattern(scout.find(f.img, f.pixel, top=150, use_dino=use_dino))
        for c in found:
            x, y = f.to_stage(c.u, c.v)
            linked, clutter = _neighbours(c, found)
            keep.append({"c": c, "x": x, "y": y, "span": span, "pixel": f.pixel, "frame": f.img,
                         "linked": linked, "clutter": clutter, "tile": t["file"]})
        for c in _region_candidates(f.img, f.pixel, tb._desc()):
            x, y = f.to_stage(c.u, c.v)
            keep.append({"c": c, "x": x, "y": y, "span": span, "pixel": f.pixel, "frame": f.img,
                         "linked": False, "clutter": 0, "tile": t["file"]})
    tb._make_candidates(keep)
    return tb, keep, frames


def sheet(run, tb, keep, frames, top=8, cols=5):
    order = sorted(frames)
    h, w = next(iter(frames.values())).shape
    s = 2 if w > 600 else 1
    tw, th = w // s, h // s
    out = Image.new("RGB", (tw * cols, th * math.ceil(len(order) / cols)))
    for n, name in enumerate(order):
        a = frames[name].astype(float)
        lo, hi = np.percentile(a, [0.5, 99.5])
        a = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255
        out.paste(Image.fromarray(a.astype(np.uint8)).resize((tw, th)).convert("RGB"), (tw * (n % cols), th * (n // cols)))
    draw = ImageDraw.Draw(out)
    for n, name in enumerate(order):
        draw.text((tw * (n % cols) + 4, th * (n // cols) + 4), name[:4], fill=(255, 255, 0))
    for rank, (i, c) in enumerate(list(tb.cands.items())[:top], 1):
        k = min(keep, key=lambda e: math.dist((e["x"], e["y"]), (c["x"], c["y"])))
        n = order.index(k["tile"])
        u, v = k["c"].u / s + tw * (n % cols), k["c"].v / s + th * (n // cols)
        r = 14
        draw.ellipse((u - r, v - r, u + r, v + r), outline=(255, 0, 0), width=2)
        draw.text((u + r + 2, v - r), str(rank), fill=(255, 0, 0))
    out.save(pathlib.Path(run) / "replay_sheet.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--dino", action="store_true")
    p.add_argument("--top", type=int, default=8)
    a = p.parse_args()
    tb, keep, frames = replay(a.run, a.dino)
    print(len(keep), "raw detections,", len(tb.cands), "candidates")
    for row in tb._rows()[:a.top]:
        print(row)
    sheet(a.run, tb, keep, frames, a.top)
