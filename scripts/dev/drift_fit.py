"""Offline: target position against the panel's charge drift. Model: seen = true + direction * drift (+ a linear focus term)."""
import glob, json, math, re, sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from semhunt.scope import Frame
UNIT = {"n": 1e-3, "µ": 1.0, "u": 1.0, "p": 1e-6, "m": 1e3}
def drift(ro):
    m = re.search(r"charge drift ([\d.]+) ?(\S)", ro["panel"].get("stageMeta", ""))
    return float(m.group(1)) * UNIT[m.group(2)] if m else 0.0
def centre(a):
    s = ndi.gaussian_filter(a.astype(float), 2); h, w = s.shape; b = np.median(s); c = np.median(s[h//2-12:h//2+12, w//2-12:w//2+12])
    L, _ = ndi.label(s > (b + c) / 2 if c > b else s < (b + c) / 2); k = L[h//2, w//2]
    return None if not k else ndi.center_of_mass(L == k)[::-1]
TOL = {"particle-find": 2.0, "patch-etched": 3.0, "pad-crack": 1.5}
for d in sorted(glob.glob("runs/scored-*/*/")) + sorted(glob.glob("runs/20261217-*agent-try-hunt-p*")):
    task = d.rstrip("/").split("hunt-")[-1]; ev = [json.loads(l) for l in open(d.rstrip("/") + "/events.jsonl")]; R = []; srot = 0; on = False; ans = v = None; t = None
    for e in ev:
        if e["kind"] in ("set", "open"): srot = (e.get("applied") or e.get("controls") or {}).get("srot", srot)
        if e["kind"] == "agent_tool" and e["name"] == "survey": on = True
        if e["kind"] == "agent_submit": ans, v = e["answer"], e["verdict"]
        if e["kind"] == "agent_tool" and (e["result"].get("left") or {}).get("seconds"): t = 601 - e["result"]["left"]["seconds"]
        if on and e["kind"] == "frame" and e["readouts"]["mag"] > 400:
            ro = e["readouts"]; a = np.asarray(Image.open(d.rstrip("/") + "/" + e["file"])); c = centre(a)
            if c: X, Y = Frame(a, ro, srot).to_stage(*c); R.append((drift(ro), (ro["focus"] - ro["stage"]["wd"]) * 1e6, X * 1e6, Y * 1e6))
    if len(R) < 6: continue
    A = np.array(R); f1 = A[-1, 1]; M = np.c_[np.ones(len(A)), A[:, 0], (A[:, 1] - f1) / 100]
    w = np.abs(A[:, 1] - f1) < 130
    co, *_ = np.linalg.lstsq(M[w], A[w, 2:], rcond=None); res = A[w, 2:] - M[w] @ co
    line = f"{d.rstrip('/').split('/')[-1][:15]} {task:13s} n{w.sum():3d} drift {A[w,0].min():.2f}-{A[-1,0]:.2f} um | slope ({co[1,0]:+.2f},{co[1,1]:+.2f}) |{np.hypot(*co[1]):.2f}| angle {math.degrees(math.atan2(co[1,1],co[1,0])):+.0f} | rms {res.std():.2f}"
    if ans and "x" in ans:
        dx = np.array([ans["x"], ans["y"]]) * 1e6 - co[0]; line += f" | sent minus fit at zero drift {np.hypot(*dx):.2f} um"
        if v.get("score"): q = v["score"] / 1000 / math.exp(-t / 900); line += f" | TRUE error from score {2*(1-q)*TOL[task]:.2f} um"
    print(line)
