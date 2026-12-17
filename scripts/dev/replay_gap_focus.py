"""Replay recorded focus sweeps, not hypothetical frames at new control settings."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from semhunt import gaps
from semhunt.scope import Frame


def replay(path):
    frames = []

    def load(e):
        return Frame(np.asarray(Image.open(path.parent / e["file"])), e["readouts"])

    def look(f):
        e = min(frames, key=lambda e: abs(e["readouts"]["focus"] - f))
        if abs(e["readouts"]["focus"] - f) > 1e-9:
            raise ValueError("unrecorded focus")
        return load(e)

    result = "no recorded sweep"
    for e in map(json.loads, path.open()):
        if e["kind"] == "frame":
            frames.append(e)
        if e["kind"] == "agent_gap_focus":
            wd = frames[-1]["readouts"]["stage"]["wd"]
            fit, rows = gaps.true_focus(look, e["start"], .001, .1, extra=0)
            result = "rows %d, focus-wd %s um" % (len(rows), round((fit[0]-wd)*1e6, 1) if fit else None)
        if e["kind"] == "agent_gap_stig":
            result += ", recorded residual %.3f" % e.get("residual", 1)
            if e.get("focus_from") == "edges":
                sweep = frames[-7:]
                widths = [gaps.edge_widths(load(x).img)[0] for x in sweep]
                f = [(x["readouts"]["focus"] - wd)*1e6 for x in sweep]
                a, b, _ = np.polyfit(f, widths, 2)
                result += ", edge line %.1f um" % (-b/(2*a))
    print(path.parent.name[:15], result)


if __name__ == "__main__":
    for path in sorted(Path("runs").rglob("*gap-particle/events.jsonl")):
        replay(path)
