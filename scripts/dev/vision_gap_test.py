"""Offline: can a local vision model (Gemma) or DINOv2 judge faint gap particles better than the line filter?

Crops come from saved gap tiles. Positives are the likely particles (no server verdict); negatives are the strongest false
peaks of the line filter plus random clean positions in the same narrow gaps. Reports AUC and hits per method."""
import base64, io, json, math, re, sys, time
from pathlib import Path

import httpx
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from semhunt import embed, regions
from semhunt.scope import Frame

RUNS = Path(__file__).resolve().parents[2] / "runs"
SETS = [("20261216-093956-gaps", 40, 70, (-95.3, -14.4)), ("20261216-094219-gaps", 40, 70, (207.3, 84.8)),
        ("20261216-110556-agent", 60, 72, (-206.1, -11.8)), ("20261216-110010-agent", 50, 54, (-151.9, 6.3)),
        ("20261216-114535-agent", 50, 62, (-184.3, -37.0)), ("20261216-113824-agent", 55, 67, None),
        ("20261216-114241-agent", 51, 57, None)]
HW, HH = 64, 24
rng = np.random.default_rng(0)


def samples():
    for name, lo, hi, truth in SETS:
        d = RUNS / f"{name}-try-hunt-gap-particle"
        pos, false, clean = [], [], []
        for e in map(json.loads, open(d / "events.jsonl")):
            if e.get("kind") != "frame" or not lo <= int(e["file"][:4]) < hi or not 1200 < e["readouts"]["mag"] < 1600:
                continue
            a = np.asarray(Image.open(d / e["file"])).astype(np.float32)
            if a.shape != (768, 1024):
                continue
            f = Frame(a, e["readouts"], -e["readouts"]["stage"]["rot"])
            for y, valid, z, _ in regions.gap_lines(a, f.pixel):
                ok = np.flatnonzero(valid)
                ok = ok[(ok > HW) & (ok < 1023 - HW)]
                if not len(ok) or not HH < y < 767 - HH:
                    continue
                at = np.array([np.array(f.to_stage(x, y)) * 1e6 for x in (ok[0], ok[-1])])
                xs = at[0, 0] + (ok - ok[0]) / max(1, ok[-1] - ok[0]) * (at[1, 0] - at[0, 0])
                near = np.zeros(len(ok), bool) if truth is None else np.hypot(xs - truth[0], at[0, 1] - truth[1]) < .6
                if near.any():
                    i = ok[near][np.argmax(z[ok[near]])]
                    pos.append((a, i, y, z[i], 1, name[9:15], e["file"][:4]))
                far = ok if truth is None else ok[np.hypot(xs - truth[0], at[0, 1] - truth[1]) > 3]
                if len(far):
                    i = far[np.argmax(abs(z[far]))]
                    false.append((a, i, y, abs(z[i]), 0, name[9:15], e["file"][:4]))
                    i = rng.choice(far)
                    clean.append((a, i, y, abs(z[i]), 0, name[9:15], e["file"][:4]))
        false.sort(key=lambda t: -t[3])
        yield from pos + false[:5] + [clean[i] for i in rng.permutation(len(clean))[:5]]


def crop(a, x, y, hw=HW):
    return a[y - HH:y + HH, x - hw:x + hw]


def png(c):
    c = ndi.gaussian_filter(ndi.median_filter(c, (3, 1)), .8)
    lo, hi = np.percentile(c, [1, 90])
    b = io.BytesIO()
    Image.fromarray((np.clip((c - lo) / (hi - lo), 0, 1) * 255).astype("uint8")).resize(
        (c.shape[1] * 7, c.shape[0] * 7), Image.BICUBIC).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


PROMPT = ("Scanning electron microscope image. Two bright horizontal bars (metal fingers) are separated by a thin dark gap "
          "through the middle of the image. Look ONLY at the dark gap near the horizontal centre of the image. Is there a small "
          "brighter spot (a particle) inside the dark gap there, or is the gap uniformly dark? Random grain is noise. "
          'Answer with JSON only: {"particle": true or false, "confidence": 0 to 10}')


def gemma(a, x, y):
    r = httpx.post("http://localhost:11434/api/chat", timeout=180, json={
        "model": "gemma4:e4b", "stream": False, "think": False, "options": {"temperature": 0},
        "messages": [{"role": "user", "content": PROMPT, "images": [png(crop(a, x, y))]}]}).json()["message"]["content"]
    m = re.search(r"\{.*\}", r, re.S)
    try:
        j = json.loads(m.group(0))
        return (1 if j["particle"] else -1) * (float(j["confidence"]) + .1)
    except Exception:
        return float("nan")


def dino(a, x, y):
    x0 = int(np.clip(x - 196, 0, 1024 - 392))
    strip = ndi.gaussian_filter(ndi.median_filter(a[y - HH:y + HH, x0:x0 + 392], (3, 1)), .8)
    f = embed.patch_features(strip, scale=3.5)            # 14 px patch = 4 raw px
    row = f[f.shape[0] // 2 - 1:f.shape[0] // 2 + 1].mean(0)
    k = f.shape[1] / 392
    c = int((x - x0) * k)
    s = 1 - row @ np.median(row, 0) / np.linalg.norm(np.median(row, 0))
    s = ndi.uniform_filter1d(s, 2)
    sd = 1.4826 * np.median(abs(s - np.median(s)))
    return float((s[max(0, c - 1):c + 2].max() - np.median(s)) / sd)


def auc(p, n):
    p, n = np.array(p), np.array(n)
    return float(np.mean([(p[:, None] > n).mean() + .5 * (p[:, None] == n).mean()]))


rows = []
for a, x, y, z, lab, run, file in samples():
    t = time.time(); g = gemma(a, x, y); tg = time.time() - t
    t = time.time(); d = dino(a, x, y); td = time.time() - t
    rows.append((lab, run, file, int(x), int(y), round(float(z), 1), round(g, 1), round(d, 1), tg, td))
print("label run tile x y | line z | gemma (+ yes, - no) | dino z")
for r in sorted(rows, key=lambda r: (-r[0], -r[5])):
    if r[0] or r[5] > 4:
        print(*r[:8])
faint = {"110010", "114535"}
for i, n in ((5, "line filter"), (6, "gemma"), (7, "dino")):
    P = [r[i] for r in rows if r[0] and r[i] == r[i]]; N = [r[i] for r in rows if not r[0] and r[i] == r[i]]
    F = [r[i] for r in rows if r[0] and r[1] in faint and r[i] == r[i]]
    cut = {5: 6, 6: 0, 7: max(N)}[i]
    print(f"{n}: AUC all {auc(P, N):.2f}, faint {auc(F, N):.2f}; at cut {cut:.1f}: found {sum(v > cut for v in P)}/{len(P)} "
          f"(faint {sum(v > cut for v in F)}/{len(F)}), false {sum(v > cut for v in N)}/{len(N)}")
print("seconds per image: gemma %.1f, dino %.2f" % (np.median([r[8] for r in rows]), np.median([r[9] for r in rows])))
