"""Offline DINO second opinion on proposed gap centres, not a survey detector.

Run with .venv/bin/python scripts/dev/dino_gap_review.py. The prior coordinates
from vision_gap_test.py are *not* confirmed truth and favor the line detector.
For each run retain ten hard control crops (largest absolute line peaks on
distinct gap rows) and add a known faint particle to each as a paired test.
Scores on these centered crops do not measure whole-frame localization.
"""
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from semhunt import embed, regions
from semhunt.scope import Frame

ROOT = Path(__file__).resolve().parents[2] / "runs"
# Same runs, ranges and approximate stage positions as vision_gap_test.py.
CASES = [
    ("093956", 40, 70, (-95.3, -14.4)), ("094219", 40, 70, (207.3, 84.8)),
    ("110556", 60, 72, (-206.1, -11.8)), ("110010", 50, 54, (-151.9, 6.3)),
    ("114535", 50, 62, (-184.3, -37.0)), ("113824", 55, 67, None),
    ("114241", 51, 57, None),
]


def review(crop):
    """Return local DINO cosine anomaly z for the central 8 px of a 48x128 crop."""
    if crop.shape != (48, 128):
        raise ValueError("need a 48x128 crop centered on a survey gap candidate")
    smooth = ndi.gaussian_filter(ndi.median_filter(crop.astype(np.float32), (3, 1)), .8)
    # Four input pixels per patch. Compare against the same gap, not metal.
    features = embed.patch_features(smooth, scale=3.5)[5:7].mean(axis=0)
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
    reference = features[np.r_[3:13, 19:29]]
    centre = np.median(reference, axis=0)
    centre /= max(np.linalg.norm(centre), 1e-8)
    distances = 1 - reference @ centre
    baseline = np.median(distances)
    mad = np.median(abs(distances - baseline))
    return float((1 - features[15:17] @ centre - baseline).mean() / max(1.4826 * mad, 1e-6))


def proposals(run, lo, hi, xy):
    directory, = ROOT.glob(f"20261216-{run}-*-try-hunt-gap-particle")
    controls = []
    with (directory / "events.jsonl").open() as events:
        for e in map(json.loads, events):
            if e.get("kind") != "frame" or not lo <= int(e["file"][:4]) < hi:
                continue
            info = e["readouts"]
            if not 1200 < info["mag"] < 1600:
                continue
            a = np.asarray(Image.open(directory / e["file"]), dtype=np.float32)
            if a.shape != (768, 1024):
                continue
            frame = Frame(a, info, -info["stage"]["rot"])
            for y, valid, score, _ in regions.gap_lines(a, frame.pixel):
                xs = np.flatnonzero(valid)
                xs = xs[(xs > 64) & (xs < 960)]
                if not len(xs) or not 24 < y < 744:
                    continue
                if xy is not None:
                    origin = np.asarray(frame.to_stage(0, y))
                    delta = np.asarray(frame.to_stage(1, y)) - origin
                    dist = np.linalg.norm((origin + xs[:, None] * delta) * 1e6 - xy, axis=1)
                    near = xs[dist < .6]
                    if len(near):
                        x = near[np.argmax(score[near])]
                        yield "likely", a[y-24:y+24, x-64:x+64].copy(), float(score[x])
                    xs = xs[dist > 3]
                if len(xs):
                    x = xs[np.argmax(abs(score[xs]))]
                    controls.append((float(score[x]), a, frame.pixel, y, x))
            controls.sort(key=lambda row: -abs(row[0]))
            del controls[10:]
    for z, a, pixel, y, x in controls:
        crop = a[y-24:y+24, x-64:x+64]
        yield "control", crop, z
        injected = a.copy()
        injected[y-24:y+24, x-64:x+64] = planted(crop)
        yield "planted", injected[y-24:y+24, x-64:x+64], line_at(injected, pixel, y, x)


def line_at(img, pixel, y, x):
    """Recompute full-row normalization and validity at the planted centre."""
    for mid, valid, score, _ in regions.gap_lines(img, pixel):
        if mid == y and valid[x]:
            return float(score[x])
    return 0.0


def combined(z, confirmed):
    """Never veto a strong line; only rescue faint bright centres."""
    return abs(z) >= 6 or (z >= 4.5 and confirmed)


def planted(crop):
    """Positive Gaussian ~5 pixels FWHM, peak 20% of local finger contrast."""
    y, x = np.ogrid[-24:24, -64:64]
    contrast = np.ptp(np.percentile(crop, [10, 80]))
    return crop + .20 * contrast * np.exp(-(x*x + y*y) / 8.)


def evaluate(rows):
    """Calibrate against the hardest control from *other* runs only."""
    for run, label, score in rows:
        cut = max(v for r, kind, v in rows if r != run and kind == "control")
        yield run, label, score > cut


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    rows, times, lines = [], [], []
    for case in CASES:
        run = case[0]
        for label, crop, z in proposals(*case):
            start = perf_counter()
            score = review(crop)
            times.append(perf_counter() - start)
            rows.append((run, label, score))
            lines.append(z)
            if label == "likely":
                print(f"{run}: likely line={z:.2f} DINO={score:.2f}", flush=True)
    decisions = list(evaluate(rows))
    for label in ("likely", "control", "planted"):
        hits = [hit for _, kind, hit in decisions if kind == label]
        pairs = [(z, hit) for z, (_, kind, hit) in zip(lines, decisions) if kind == label]
        baseline = sum(abs(z) >= 6 for z, _ in pairs)
        fused = sum(combined(z, hit) for z, hit in pairs)
        print(f"{label}: DINO {sum(hits)}, line {baseline}, combined {fused} of {len(hits)}")
    for label in ("likely", "planted"):
        wins = [score > max(v for r, k, v in rows if r == run and k == "control")
                for run, kind, score in rows if kind == label]
        print(f"{label}: {sum(wins)}/{len(wins)} beat all ten same-run controls")
    print(f"Median warm DINO review: {np.median(times[1:]):.3f} s/crop")


if __name__ == "__main__":
    main()
