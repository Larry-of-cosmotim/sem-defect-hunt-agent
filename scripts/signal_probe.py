"""Practice run only (continues the open run): which beam settings give a usable signal? Then focus and survey."""
import json, sys, time
from semhunt import Scope, survey, tune
from semhunt.client import from_env
from semhunt.runlog import RunLog

cid = sys.argv[1]
assert cid.startswith("try-")
c = from_env()
s = c.start(cid)                       # same session while the run is open
scope = Scope(s, RunLog(f"signal-{cid}"))
panel = lambda: {k: v for k, v in scope.wait(0.05)["panel"].items() if k in ("spotMeta", "hvMeta")}
print("budget", scope.budget()); print("now", panel(), flush=True)
out = {}
for name, st in [("hv15k", {"hv": 15000}), ("spot8", {"spot": 8}), ("spot4", {"spot": 4}), ("dwell3u", {"dwell": 3e-6})]:
    try:
        ap = scope.set(**st); out[name] = (ap, panel(), scope.ro["frameTime"]); print(name, out[name], flush=True)
    except Exception as e:
        print(name, "refused", str(e)[:120], flush=True)
f, con = tune.focus(scope, centre=scope.c["wd"], steps=(400e-6, 80e-6, 15e-6))
print("focus", f, "contrast", con, "wd", scope.c["wd"], flush=True)
print("levels", tune.auto_levels(scope), flush=True)
over = scope.grab(mag=100); print("overview frame", scope.log.n - 1, flush=True)
first = scope.log.n
n = sum(1 for _ in survey.scan(scope, 300))
print("survey frames", first, "to", first + n - 1, "writes", scope.writes, "budget", scope.budget(), "alarm", scope.ro.get("touchAlarm"), "dir", scope.log.dir)
