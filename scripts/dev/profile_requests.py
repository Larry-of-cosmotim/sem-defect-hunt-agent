"""Offline accounting from traces. Hold the saved frames, waits and model calls fixed.

state and readouts have no events! Model ordinary successful tool boundaries,
survey geometry, one reserve per tile, one per zoom step and scan invalidations.
Extra recovery, alignment, charge and retry guards are not reconstructed. Elapsed
times by event are inclusive (previous event to this one), *not* server timings.
"""
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from semhunt.agent import Toolbox
from semhunt.scope import SCAN_KEYS


class TraceSession:
    def __init__(self):
        self.requests = Counter()
        self.writes = self.sim = self.wall = self.used = 0
        self.ro = {}
        self.reduced = False
        self.dirty = False

    def budget(self):
        self.requests["state"] += 1
        self.dirty = False
        return dict(time_used=self.used, actions_used=self.writes)

    def event(self, e, fast):
        k = e["kind"]
        self.wall = e["wall"]
        if k == "open":
            self.reduced = e["controls"].get("reduced", False)
        if k == "set":
            self.reduced = e["applied"].get("reduced", self.reduced)
            self.writes += 1
            self.dirty |= bool(SCAN_KEYS.intersection(e["requested"]))
        if k == "wait":
            self.sim += e["seconds"]
            if self.dirty and self.imaging:
                self.requests["readouts"] += 1
            if fast or self.imaging:
                self.dirty = False
        if k in ("set", "wait", "frame"):
            self.requests["image" if k == "frame" else k] += 1


def count(events, brief, fast):
    s = TraceSession()
    with patch("semhunt.agent.tools.time.monotonic", lambda: s.wall):
        tb = Toolbox(s, brief)
        phase = ""
        survey_started = merged = False
        for i, e in enumerate(events):
            k = e["kind"]
            if k == "agent_message" and e.get("tool_calls"):
                phase = e["tool_calls"][0]["name"]
                if phase in ("prepare", "survey", "inspect", "measure"):
                    tb._used()
                    if not fast:
                        tb._used()
            if k == "agent_tool":
                left = e["result"].get("left") or {}
                if left.get("seconds") is not None:
                    s.used = brief["budget"]["time"] - left["seconds"]
                    tb._used()
                    if not fast and phase != "read_task":
                        tb._used()
            if k == "set":
                keys = e["requested"].keys()
                if (phase == "prepare" and fast and not merged and "reduced" in keys
                        and "stageX" in events[i-1].get("requested", {})):
                    s.requests["set"] -= 1
                    s.writes -= 1
                    merged = True
                if phase == "inspect" and {"stageX", "stageY"} & keys:
                    if fast:
                        tb._room(0, 3)
                    else:
                        tb._left()
            if phase == "survey" and k == "wait" and not survey_started:
                s.budget()
                survey_started = True
            s.imaging = k == "wait" and events[i+1]["kind"] == "frame"
            s.event(e, fast)
            if phase == "survey" and k == "frame" and not s.reduced:
                # Reduced focus sweeps have no per-frame check. The last
                # tile may stop early without a reserve check.
                if fast:
                    tb._room(350, 65)
                else:
                    tb._left()
    return s


def profile(path):
    brief = json.loads(path.with_name("brief.json").read_text())
    events = list(map(json.loads, path.read_text().splitlines()))
    wall, dt, phases = 0, Counter(), []
    start = events[0]["wall"]
    used = 0
    for e in events:
        k = e["kind"]
        dt[k] += e["wall"] - wall
        wall = e["wall"]
        if k == "agent_tool":
            left = (e["result"].get("left") or {}).get("seconds")
            if left is not None:
                now = brief["budget"]["time"] - left
                phases.append((e["name"], round(now-used, 1)))
                used, end = now, wall
    if not phases:
        return
    print(path.parent.name, phases, "counted/wall to last budget", used, round(end-start, 1))
    print("inclusive wall through end", {k: round(dt[k], 2) for k in ("agent_message", "set", "wait", "frame")})
    old, new = [count(events, brief, fast) for fast in (False, True)]
    assert old.sim == new.sim
    print("sim", round(old.sim, 1), dict(old.requests), "->", dict(new.requests),
          "saved", sum(old.requests.values()) - sum(new.requests.values()))


if __name__ == "__main__":
    for path in sorted(Path("runs").glob("scored-*/*/events.jsonl")):
        profile(path)
        task = path.parent.parent.name.removeprefix("scored-")
        latest = sorted(Path("runs").glob(f"*-agent-try-{task}/events.jsonl"))
        if latest:
            profile(latest[-1])
