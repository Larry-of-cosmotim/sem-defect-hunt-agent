"""Practice run only (continues the open run): which settings stop the charging of an insulating sample?

Usage: HF_HUB_OFFLINE=1 uv run --extra vision python scripts/charge_probe.py try-hunt-patch-etched [--restart]
Runs `hunt.prepare` first so that the beam is on the sample (the start position can be off it).
For each setting: one write, one frame, then the read-outs `charging` and the panel's charge drift. No stage move,
no answer. Results are printed and saved as <run>/charge_probe.json.
"""
import json, re, sys
from semhunt import Scope, hunt
from semhunt.client import from_env
from semhunt.runlog import RunLog

cid = sys.argv[1]
assert cid.startswith("try-")
c = from_env()
s = c.restart(cid) if "--restart" in sys.argv else c.start(cid)
scope = Scope(s, RunLog(f"charge-{cid}"))


def state():
    ro = scope.ro
    p = ro.get("panel", {})
    m = re.search(r"charge drift ([0-9.]+)", p.get("stageMeta", ""))
    return {"charging": ro.get("charging"), "drift_um": float(m.group(1)) if m else None, "hv": ro.get("hv"),
            "landing": ro.get("landing"), "detector": ro.get("detector"), "lowVac": ro.get("lowVac"),
            "vacuum": ro.get("vacuum"), "coat": ro.get("coat"), "current_pA": round((ro.get("probeCurrent") or 0) * 1e12, 2),
            "hvMeta": p.get("hvMeta"), "detMeta": p.get("detMeta"), "message": ro.get("message")}


out = []
prep = hunt.prepare(scope)
print("prepare", {k: prep[k] for k in ("ok", "focus", "focus_contrast", "focus_z", "levels_ok", "located", "writes")}, prep["notes"], flush=True)
scope.grab()
out.append(("start", state())); print(out[-1], flush=True)
steps = [("bse", {"detector": "bse"}), ("hv5k", {"hv": 5000}), ("hv2k", {"hv": 2000}), ("hv1k", {"hv": 1000}),
         ("hv15k", {"hv": 15000}), ("lowVac", {"lowVac": True}), ("lowVac+lvd", {"detector": "lvd"}),
         ("hiVac+bse", {"lowVac": False, "detector": "bse"}), ("coat c", {"coat": "c"}), ("coat au", {"coat": "au"})]
for name, st in steps:
    try:
        scope.set(**st)
        scope.grab()
        out.append((name, state()))
    except Exception as e:
        out.append((name, {"refused": str(e)[:200]}))
    print(out[-1], flush=True)
(scope.log.dir / "charge_probe.json").write_text(json.dumps(out, indent=1, default=str))
print("writes", scope.writes, "budget", scope.budget(), "alarm", scope.ro.get("touchAlarm"), "dir", scope.log.dir)
