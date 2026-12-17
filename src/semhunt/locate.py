"""Fast "locate the sample" step: where on the stage is there something to focus on? No answer is sent.

A run starts off-centre, tilted, defocused and at fairly high magnification, so the first frame can be bare
substrate. ``locate`` goes to the stage centre, zooms out to the minimum magnification, sets the focus to the
stage working distance (a rough focus from the instrument configuration, no sweep), and takes one frame per
band of the reachable area (two bands when one frame is not tall enough). The frames are noisy and blurred, so
the map does not use edges: it averages the pixels in coarse blocks (about 40 um) and marks the blocks whose
mean differs from the median block by more than the block-mean noise allows.

Only stageX, stageY, mag, focus and ``reduced`` are written, in ONE write for the first frame plus one write
per further frame. wd and tilt are never touched (the stage must already be level: ``pilot.level``).
"""
import numpy as np
from scipy import ndimage as ndi

BLOCK_UM = 40.0        # block edge [um]; 30-60 um survive the blur of a rough focus at the lowest magnification
Z_MIN = 5.0            # block-mean noise units from the median block that count as "something"
DARK_FRACTION = 0.10   # a dark patch larger than this fraction of a frame is bare substrate, not a feature
HFW_M_PER_MAG = 0.127  # hfw [m] = 0.127 / mag (only used to plan the first move)


def _mad_sigma(d):
    d = np.asarray(d, float).ravel()
    return 1.4826 * np.median(np.abs(d - np.median(d)))


def pixel_noise(img):
    """Standard deviation of white pixel noise from vertical neighbour differences (structure cancels out).

    Only the vertical differences: scan noise can be correlated along the scan line (a low-passed detector).
    """
    a = np.asarray(img, float)
    return float(_mad_sigma(a[1:, :] - a[:-1, :]) / np.sqrt(2))


def block_noise(means, k, img):
    """Noise of one block mean, estimated from the data and robust to structure and to correlated noise.

    From the differences of neighbouring block means (an edge or a pad affects only a few of them, the median
    ignores those); never below what white pixel noise alone gives (pixel noise / k).
    """
    d = np.concatenate([(means[:, 1:] - means[:, :-1]).ravel(), (means[1:, :] - means[:-1, :]).ravel()])
    return float(max(_mad_sigma(d) / np.sqrt(2), pixel_noise(img) / k))


def block_map(frame, block_um=BLOCK_UM):
    """Block means of one frame: (means (nh, nw), k pixels per block edge, noise of a block mean)."""
    img = np.asarray(frame.img, float)
    h, w = img.shape
    k = max(4, int(round(block_um * 1e-6 / frame.pixel)))
    nh, nw = h // k, w // k
    if nh < 2 or nw < 2:
        raise ValueError("frame too small for blocks")
    means = img[:nh * k, :nw * k].reshape(nh, k, nw, k).mean((1, 3))
    return means, k, block_noise(means, k, img)


def _inside(frame, x, y):
    """Is stage point (x, y) inside the frame (any scan rotation / tilt)?"""
    h, w = frame.img.shape
    st = frame.ro["stage"]
    u, v = frame.matrix() @ [st["x"] - x, st["y"] - y]
    return abs(u) <= w / 2 * frame.pixel and abs(v) <= h / 2 * frame.pixel


def analyse(frames, block_um=BLOCK_UM, z_min=Z_MIN, dark_fraction=DARK_FRACTION):
    """Coarse "where is something" map of one or more overlapping frames (stage-aligned: after pilot.level).

    The median block and the noise of a block mean are taken over all frames together. Returns a dict with
    ``grids`` (per frame: z in block-mean noise units from the median block, mask True where something is,
    score = local contrast), ``blocks`` (every block: stage x, y, z, marked, score, frame, dup), ``best``
    (stage (x, y) or None), counts and notes. Blocks of a later frame that lie inside an earlier frame are
    marked ``dup`` and are not counted twice.
    """
    maps = [block_map(f, block_um) for f in frames]
    med = float(np.median(np.concatenate([m[0].ravel() for m in maps])))
    sigma = float(np.mean([m[2] for m in maps]))
    grids, blocks, notes = [], [], []
    for fi, (f, (means, k, _)) in enumerate(zip(frames, maps)):
        z = (means - med) / sigma
        mask = np.abs(z) > z_min
        # a large dark patch is bare substrate / off the die; small dark patches (trenches) stay. The patch is
        # found at half the threshold, so that noise on a patch near the threshold does not split it up.
        lab, cnt = ndi.label(z < -z_min / 2)
        big_dark = np.zeros_like(mask)
        for i in range(1, cnt + 1):
            if (lab == i).sum() > dark_fraction * z.size:
                big_dark |= lab == i
        big_dark &= z < -z_min / 2
        mask &= ~big_dark
        valid = ~big_dark
        # local contrast: spread of z over the valid blocks of the 3 x 3 window (an edge scores high, the middle
        # of a uniform patch low); clipped so that one very bright pad does not hide everything else
        zc = np.where(valid, np.clip(z, -4 * z_min, 4 * z_min), 0.0)
        n3 = ndi.uniform_filter(valid.astype(float), 3, mode="constant") * 9
        s1 = ndi.uniform_filter(zc, 3, mode="constant") * 9
        s2 = ndi.uniform_filter(zc ** 2, 3, mode="constant") * 9
        with np.errstate(divide="ignore", invalid="ignore"):
            var = s2 / n3 - (s1 / n3) ** 2
        score = np.where((n3 >= 5) & valid, np.sqrt(np.clip(var, 0, None)), 0.0)
        grids.append({"z": z, "mask": mask, "score": score, "big_dark": big_dark, "k": k})
        for r in range(z.shape[0]):
            for c in range(z.shape[1]):
                x, y = f.to_stage((c + 0.5) * k, (r + 0.5) * k)
                blocks.append({"x": x, "y": y, "z": float(z[r, c]), "marked": bool(mask[r, c]),
                               "score": float(score[r, c]), "frame": fi,
                               "dup": any(_inside(g, x, y) for g in frames[:fi])})
        if big_dark.any():
            notes.append(f"frame {fi}: {int(big_dark.sum())} blocks of a large dark patch left out (bare substrate?)")
    uniq = [b for b in blocks if not b["dup"]]
    cand = [b for b in uniq if b["marked"]]
    top = max(cand, key=lambda b: b["score"]) if cand else None
    return {"grids": grids, "blocks": blocks, "best": (top["x"], top["y"]) if top else None,
            "n_blocks": len(uniq), "n_marked": len(cand), "median": med, "sigma_block": sigma, "notes": notes}


def _span(scope, key):
    lim = scope.limits.get(key, {})
    cur = scope.c.get(key) or 0.0
    return float(lim.get("min", cur)), float(lim.get("max", cur))


def _plan_rows(y_lo, y_hi, height):
    """Stage y of the frame centres that cover [y_lo, y_hi]: one frame if it is tall enough, else two."""
    if height >= y_hi - y_lo:
        return [0.5 * (y_lo + y_hi)]
    return [y_lo + height / 2, y_hi - height / 2]


def locate(scope, block_um=BLOCK_UM, z_min=Z_MIN, *, overview=None):
    """Find where on the stage there is something. Returns a dict with at least: ok, best ((x, y) [m] or None),
    map (summary), frames, writes, seconds (simulated), notes. Also ``blocks`` (every block: stage x, y, z,
    marked, score) and ``grids`` (the per-frame arrays).
    """
    w0, t0, notes = scope.writes, float(scope.ro.get("t", 0.0)), []
    c = scope.c
    x_lo, x_hi = _span(scope, "stageX")
    y_lo, y_hi = _span(scope, "stageY")
    mag = float(scope.limits.get("mag", {}).get("min", c.get("mag")))
    wd = c.get("wd")
    first = {"stageX": 0.5 * (x_lo + x_hi), "mag": mag}
    if wd is not None and "focus" in scope.limits:
        lim = scope.limits["focus"]
        first["focus"] = float(min(max(wd, lim.get("min", wd)), lim.get("max", wd)))
    if c.get("reduced") and "reduced" in scope.limits:
        first["reduced"] = False                         # a full frame, same write
    # frame height before the first frame: field width at this magnification and the aspect ratio of the scan
    hfw0 = HFW_M_PER_MAG / mag
    try:
        cols, rows = (int(v) for v in str(c.get("res", "1024x768")).lower().split("x"))
    except ValueError:
        cols, rows = 1024, 768
    first["stageY"] = _plan_rows(y_lo, y_hi, hfw0 * rows / cols)[0]
    frames = [scope.grab(**first)]
    h, w = frames[0].img.shape
    rows_y = _plan_rows(y_lo, y_hi, frames[0].ro["hfw"] * h / w)     # re-plan with the real frame
    if len(rows_y) > 1:
        frames.append(scope.grab(stageY=rows_y[1]))
    if frames[0].ro["hfw"] < x_hi - x_lo - 1e-9:
        notes.append(f"one frame is {frames[0].ro['hfw'] * 1e3:.2f} mm wide, the stage travels "
                     f"{(x_hi - x_lo) * 1e3:.2f} mm in X: the ends are not covered")
    if overview is not None:
        overview.extend(frames)
    r = analyse(frames, block_um, z_min)
    notes += r["notes"]
    best = r["best"]
    if best is None:
        notes.append("nothing found: no block differs from the typical block by more than the noise "
                     "(bare substrate, or too little signal)")
    else:
        best = (float(min(max(best[0], x_lo), x_hi)), float(min(max(best[1], y_lo), y_hi)))
    summary = {"block_um": block_um, "z_min": z_min, "blocks": r["n_blocks"], "non_empty": r["n_marked"],
               "fraction": r["n_marked"] / max(1, r["n_blocks"]), "median": r["median"],
               "sigma_block": r["sigma_block"]}
    return {"ok": best is not None, "best": best, "map": summary, "frames": len(frames),
            "writes": scope.writes - w0, "seconds": float(scope.ro.get("t", 0.0)) - t0, "notes": notes,
            "blocks": r["blocks"], "grids": r["grids"]}
