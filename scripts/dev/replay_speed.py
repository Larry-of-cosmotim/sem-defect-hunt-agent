"""Offline regression: replay correct agent surveys and estimate savings from recorded budget deltas.

No new images can be synthesised at the alternative focus. Replay the focus
decision separately, and feed the unmodified saved tiles to the real survey.
"""
import json
import math
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from semhunt import survey, tune
from semhunt.agent import Toolbox
from semhunt.scope import Frame


def replay(path, events):
    def frame(e):
        ro = e["readouts"]
        with Image.open(path / e["file"]) as im:
            return Frame(np.asarray(im), ro, -ro["stage"]["rot"])

    scope = SimpleNamespace(limits={k: dict(min=-.0006, max=.0006) for k in ("stageX", "stageY")},
                            ro={"t": 0}, c={}, writes=0)
    tb = Toolbox(scope, json.loads((path / "brief.json").read_text()))
    if not tb._quick_task():
        return
    phases, frames, times = {}, [], {}
    for e in events:
        if e["kind"] == "frame":
            frames.append(e)
        if e["kind"] == "agent_tool":
            r = e["result"]
            phases[e["name"]] = frames
            frames = []
            if r.get("left"):
                times[e["name"]] = tb.spec.budget["time"] - r["left"]["seconds"]
            if e["name"] == "inspect" and r.get("ok"):
                target = r["stage"]
    prep, tiles = phases["prepare"], phases["survey"]
    if len(tiles) != 20:                 # already shortened live: the other tiles do not exist
        return
    tb._overview = [frame(e) for e in prep[:2]]
    tb.prepared = True

    def saved_scan(scope, mag, *, priority):
        def pos(e):
            st = e["readouts"]["stage"]
            return st["x"], st["y"]
        for e in sorted(tiles, key=lambda e: priority(pos(e)) if priority else 0):
            yield frame(e)

    with patch.object(survey, "scan", saved_scan):
        result = tb._survey()
    n = result["frames"]
    error, rank = min((math.dist(target, (c["x"], c["y"])) * 1e6, i) for i, c in tb.cands.items())
    # Object identity, not the final answer tolerance: inspect refines the centre. A target that is not candidate 1 (dust
    # ranked above it, refused later by the tools) is fine only when the survey was NOT shortened.
    assert error < 4 and (rank == 1 or n == 20), (path, error, rank, n)
    if rank != 1:
        print(path.name, "target is candidate", rank, "after the full survey, as before")
    saved = 0
    ro = prep[-14]["readouts"]
    if ro["detector"] == "bse" and not ro["charging"]:
        wd = ro["stage"]["wd"]
        by_focus = {round((e["readouts"]["focus"] - wd) * 1e6): e for e in prep[-14:-5]}

        count = 0

        def grab(focus):
            nonlocal count
            count += 1
            img = frame(by_focus[round((focus - wd) * 1e6)]).img
            return SimpleNamespace(view=img[192:576, 256:768])

        scope.grab, scope.ro, scope.set = grab, ro, lambda **kw: None
        with patch.object(tune, "focus_report") as fallback:
            try:
                tune.quick_focus(scope, 6)
                saved = 0 if fallback.called else 14 - count
            except KeyError:             # run made with the quick sweep
                saved = 0
    total = sum(e["kind"] == "frame" for e in events)
    # Leave the model, inspect, measure and a second for submission unchanged.
    # Reserve two seconds per phase for fixed overhead and one for overview analysis.
    t = max(times.values()) + 1
    dt = (times["survey"] - times["prepare"] - 2) * (20 - n) / 20
    dt += (times["prepare"] - times["read_task"] - 2) * saved / len(prep)
    task = tb.spec.challenge_id.removeprefix("try-")
    print(path.name, n, "tiles,", saved, "focus frames saved, aim delta %.2f um" % error, flush=True)
    return task, (total, total - saved - 20 + n, t, t - dt + 1)


if __name__ == "__main__":
    stats = defaultdict(list)
    for p in sorted(Path("runs").rglob("events.jsonl")):
        if not (p.parent / "brief.json").exists():
            continue
        events = list(map(json.loads, p.read_text().splitlines()))
        if any(e["kind"] == "agent_submit" and (e["verdict"] or {}).get("correct") for e in events):
            row = replay(p.parent, events)
            if row:
                stats[row[0]].append(row[1])
    for task, rows in stats.items():
        print(task, len(rows), "mean frames before/after, seconds before/after", np.mean(rows, axis=0).round(1))
