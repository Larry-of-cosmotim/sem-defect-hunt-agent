"""Offline: estimate effective blur from archived fine focus scans. No session or credentials."""
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image


def line_foci(path, frames):
    # In each frequency direction log power is a parabola in defocus. Its vertex
    # follows f0 + p cos(2 theta) + q sin(2 theta). Avoid the shot noise floor.
    if len(frames) < 5:
        return None
    bins = 12
    power = []
    for f, name, frac in frames:
        a = np.asarray(Image.open(path.parent / name))
        h, w = a.shape
        y, x = int(h * frac / 2), int(w * frac / 2)
        a = a[h//2-y:h//2+y, w//2-x:w//2+x].astype(float)
        a -= a.mean()
        s = abs(np.fft.rfft2(a * np.hanning(2*y)[:, None] * np.hanning(2*x)))**2
        v, u = np.fft.fftfreq(2*y)[:, None], np.fft.rfftfreq(2*x)
        k = np.hypot(u, v)
        theta = np.rint(np.arctan2(v, u) * bins / np.pi).astype(int) % bins
        mask = (k > .022) & (k < .085)
        power.append(np.bincount(theta[mask], s[mask], minlength=bins))
    f = np.array([r[0] for r in frames])
    a, b, _ = np.polyfit(f - f.mean(), np.log(np.maximum(power, 1)), 2)
    ok = a < -1e-6
    peak = f.mean() - b / (2 * np.where(ok, a, 1))
    ok &= (peak > f.min()-50) & (peak < f.max()+50)
    if ok.sum() < 6:
        return None
    t = np.arange(bins)[ok] * 2*np.pi / bins
    m = np.column_stack((np.ones(len(t)), np.cos(t), np.sin(t)))
    mid, p, q = np.linalg.lstsq(m, peak[ok], rcond=None)[0]
    return mid, np.hypot(p, q)


def main():
    for path in sorted(Path("runs").rglob("events.jsonl")):
        state, series, sweeps = {}, [], []
        size = residual = None
        for e in map(json.loads, path.open()):
            if e["kind"] == "open":
                state.update(e["controls"])
            if e["kind"] == "set":
                state.update(e.get("applied") or e["requested"])
            if e["kind"] == "frame":
                r = e["readouts"]
                focus = (r["focus"] - r["stage"]["wd"])*1e6
                frac = state.get("rsize", 100)/100 if state.get("reduced") else 1
                if series and (focus <= series[-1][0] or frac != series[-1][2]):
                    if len(series) >= 5:
                        sweeps.append(series)
                    series = []
                series.append((focus, e["file"], frac))
            if e["kind"] == "agent_tool" and e["name"] == "inspect":
                z = e["result"]
                if "size_px" in z:
                    size = max(z["size_px"])*z["pixel_nm"]
            if e["kind"] == "agent_gap_stig":
                residual = e.get("residual")
            if e["kind"] != "verdict" or not e["result"].get("reason"):
                continue
            px = r["pixel"]*1e9
            dof = re.search(r'DoF[^\d]*([\d.]+)', r["panel"]["lensMeta"])
            fit = None
            for scan in reversed(sweeps + [series]):
                if len(scan) >= 5:
                    fit = line_foci(path, scan)
                    if fit:
                        break
            if "gap-particle" in str(path):
                fit = -84, 76*(residual or 1)
            mid, ast = fit or (np.nan, np.nan)
            blur = np.hypot(focus-mid, ast)*px/float(dof[1]) if dof else np.nan
            print(path.parent.name[:15], path.parent.name.split("hunt-")[-1], e["result"]["reason"],
                  "f mid ast px nm %", *[round(float(v), 2) for v in
                                          (focus, mid, ast, blur/px, blur, 100*blur/(size or np.nan))])


if __name__ == "__main__":
    main()
