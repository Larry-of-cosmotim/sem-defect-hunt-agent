"""Offline wall-clock audit of gap rehearsals; never contacts the instrument."""
import json
from pathlib import Path


def audit(events, cutoff):
    last = survey = inspect = answer = None
    stalls = 0
    for event in events:
        wall = event["wall"]
        if last is not None and wall - last >= 25:
            stalls += 1
        last = wall
        if event["kind"] == "agent_tool" and event["result"].get("ok"):
            if event["name"] == "survey" and event["result"].get("candidates"):
                survey = wall
            elif event["name"] == "inspect":
                inspect = wall
        elif event["kind"] == "agent_submit":
            answer = wall
    return dict(last_event=last, gaps_over_25s=stalls,
                remaining=None if survey is None else cutoff - survey,
                inspection=None if survey is None or inspect is None else inspect - survey,
                to_answer=None if survey is None or answer is None else answer - survey)


if __name__ == "__main__":
    for path in sorted(Path("runs").glob("*-agent-try-hunt-gap-particle/events.jsonl")):
        if (path.parent / "scored_rehearsal.json").exists():
            with path.open() as stream:
                print(path.parent.name[:15], audit(map(json.loads, stream), 570))
