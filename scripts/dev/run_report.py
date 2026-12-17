"""Offline: where wall time, frames and points go, from saved agent runs. usage: run_report.py [glob]"""
import glob, json, math, sys
from collections import defaultdict
runs = sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "runs/2026121[67]-*-agent-try-hunt-*") + glob.glob("runs/scored-*/*/"))
T = defaultdict(list)
for d in runs:
    task = d.rstrip("/").split("hunt-")[-1]
    ev = [json.loads(l) for l in open(d + "/events.jsonl")]
    r = dict(run=d.split("agent")[0][-16:-1], phase={}, frames={}, stall=0., move=0)
    prev = t0 = 0; n = 0; model = 0
    for e in ev:
        w = e.get("wall", prev)
        if w - prev > 6: r["stall"] += w - prev - 3
        if e["kind"] == "agent_message" and e.get("role") == "assistant": model += w - prev
        prev = w
        n += e["kind"] == "frame"
        if e["kind"] == "agent_tool":
            p = e["name"]; r["phase"][p] = r["phase"].get(p, 0) + w - t0; r["frames"][p] = r["frames"].get(p, 0) + n; t0, n = w, 0
            if p == "prepare": r["fc"] = e["result"].get("focus_contrast")
            if p == "inspect": r["ins"] = {k: e["result"].get(k) for k in ("ok", "focus_contrast", "centre_error_px", "pixel_nm", "sharp_note", "error")}
        if e["kind"] == "agent_submit": r["verdict"] = (e["verdict"] or {}).get("reason"); r["t"] = w; r["score"] = (e["verdict"] or {}).get("score")
    r["model"] = model; T[task].append(r)
for task, rs in T.items():
    ok = [r for r in rs if r.get("verdict") == "correct"]
    print(f"\n## {task}: {len(rs)} runs, correct {len(ok)}, refused {[r['verdict'] for r in rs if r.get('verdict') not in (None, 'correct')]}, no answer {sum('verdict' not in r for r in rs)}")
    for r in ok[-4:] + [r for r in rs if r.get("verdict") not in (None, "correct")][-3:]:
        print(" ", r["run"], r["verdict"], "t %.0f f_time %.3f" % (r["t"], math.exp(-r["t"] / 900)), {k: round(v) for k, v in r["phase"].items()}, "frames", r["frames"], "stall %.0f model %.0f" % (r["stall"], r["model"]), "fc", r.get("fc"), r.get("ins"))
