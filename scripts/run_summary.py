"""One short summary of a saved agent run, for the results log. Offline; reads only the run folder.

Usage: uv run python scripts/run_summary.py runs/<agent run folder>
"""
import json, pathlib, sys

run = pathlib.Path(sys.argv[1])
rows = [json.loads(x) for x in (run / "events.jsonl").read_text().splitlines()]
res = json.loads((run / "result.json").read_text()) if (run / "result.json").exists() else {}
frames, last, alarm, lines = 0, {}, False, []
for r in rows:
    if r.get("kind") == "frame":
        frames += 1
        last = r.get("readouts", {})
        alarm = alarm or bool(last.get("touchAlarm"))
    if r.get("kind") in ("touch_alarm", "agent_alarm_stop"):
        alarm = True
    if r.get("kind") == "agent_tool":
        out, name = r.get("result") or {}, r.get("name")
        if name == "prepare":
            lines.append(f"prepare ok={out.get('ok')} focus_contrast={out.get('focus_contrast')} notes={out.get('notes')}")
        elif name == "survey":
            lines.append(f"survey ok={out.get('ok')} frames={out.get('frames')} top3={out.get('candidates', [])[:3]}")
        elif name == "inspect":
            lines.append(f"inspect {r.get('args')} ok={out.get('ok')} error={str(out.get('error'))[:90]} checks={out.get('checks')} "
                         f"size_um={out.get('size_um')} detector={last.get('detector')} charging={last.get('charging')}")
        elif name == "measure":
            lines.append(f"measure ok={out.get('ok')} value_um={out.get('value_um')} problems={out.get('problems')}")
        elif name == "submit":
            lines.append(f"submit {out.get('submitted')} verdict={out.get('verdict')}")
print("run:", run.name)
print("result:", {k: res.get(k) for k in ("submitted", "verdict", "gave_up", "tool_calls", "errors", "stopped", "seconds")})
print("frames:", frames, "| touch alarm:", alarm, "| last detector:", last.get("detector"))
for x in lines:
    print(" -", x[:420])
