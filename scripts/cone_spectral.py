"""Offline saved data and folded-profile ambiguity experiment. No client."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from semhunt.cone import pillar_peaks
from semhunt.scope import Frame


def data(run):
    path = next(Path("runs").glob("*-"+run+"-cone-*"))
    for line in (path/"events.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["kind"] != "frame" or int(e["file"][:4]) < 26:
            continue
        r = e["readouts"]
        img = np.asarray(Image.open(path/e["file"]), float)
        if r["mag"] == 1000:
            img = img[210:560, 330:690]
        yield int(e["file"][:4]), Frame(img, r)


def ambiguity(amplitudes, scans=8):
    """A symmetric wall band of unknown yield convolved with Gaussian PSF.
    Match second moments at 6 and 8 degrees; compare remaining shape in
    units of coherent Fourier noise. Use deprojected lattice coordinates.
    """
    thin, thick = 600*np.tan(np.deg2rad([6, 8]))
    delta = (thick**2-thin**2)/12
    f = np.arange(1, len(amplitudes)+1)[:, None]/770
    ratio = np.sinc(thick*f)/np.sinc(thin*f)*np.exp(2*np.pi**2*delta*f**2)
    return np.sqrt(delta), np.linalg.norm(amplitudes*(ratio-1))*np.sqrt(2*scans)


if __name__ == "__main__":
    burst = []
    for run in ("113018", "030512", "085016"):
        for i, frame in data(run):
            r = frame.ro
            print(run, i, r["mag"], r["charging"], round(1e6*(r["focus"]-r["stage"]["wd"]), 1),
                  np.round(pillar_peaks(frame), 1))
            if run == "085016" and i >= 58:
                burst.append([pillar_peaks(Frame(frame.img, dict(r, pixel=m*r["pixel"])))
                              for m in range(1, 5)])
    amps = np.mean(burst, axis=0)
    print("mean amplitudes", amps, "quadrature nm, separation sigma", ambiguity(amps))
