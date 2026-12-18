"""Offline ASIC pitch and defect audit. Run from checkout root."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from semhunt.scope import Frame
from semhunt.track_route import crop, detect, Stop


def audit(root):
    pitches = [[] for _ in range(4)]
    count = 0
    for line in (root/"events.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e.get("kind") != "frame":
            continue
        ro = e["readouts"]
        count += 1
        if ro["mag"] < 300:
            continue
        f = Frame(np.array(Image.open(root/e["file"])), ro, -ro["stage"]["rot"])
        for i in range(4):
            try:
                a, _ = crop(f, i, 2)
            except Stop:
                continue
            y = ro["stage"]["y"]*1e6 - (np.arange(len(a))-len(a)/2)*f.pixel*1e6
            b = a[(y > -145) & (y < 246)]
            if len(b) < 80:
                continue
            p = b.mean(1-i%2)
            k = np.fft.rfftfreq(len(p), f.pixel*1e6)
            z = abs(np.fft.rfft((p-p.mean())*np.hanning(len(p))))
            j = np.argmax(z*(k>.18)*(k<3.5))
            if j and z[j] > 6*np.median(z):
                pitches[i].append(round(float(1/k[j]), 3))
            if i < 2 and ro["mag"] >= 1500:
                for h in detect(f, i):
                    print(root/e["file"], i, f.to_stage(h.u, h.v), h)
    print(root.name, count, pitches)


if __name__ == "__main__":
    for root in sorted(Path("runs").glob("*-hunt-track-*")):
        audit(root)
