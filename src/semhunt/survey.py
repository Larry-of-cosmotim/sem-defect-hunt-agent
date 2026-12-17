"""Cover an area of the sample with frames."""
import math

import numpy as np

from .scope import Frame


def grid(xlim, ylim, width, height, overlap=0.1, start=None):
    """Tile centres covering the area, in serpentine order from the corner nearest ``start``."""
    def axis(lo, hi, size):
        n = max(1, math.ceil((hi - lo - size * overlap) / (size * (1 - overlap)) - 1e-9))
        if n == 1:
            return [(lo + hi) / 2]
        return list(np.linspace(lo + size / 2, hi - size / 2, n))
    xs, ys = axis(*xlim, width), axis(*ylim, height)
    if start is not None:
        if abs(start[0] - xs[-1]) < abs(start[0] - xs[0]):
            xs.reverse()
        if abs(start[1] - ys[-1]) < abs(start[1] - ys[0]):
            ys.reverse()
    return [(float(x), float(y)) for i, y in enumerate(ys) for x in (xs if i % 2 == 0 else xs[::-1])]


def scan(scope, mag, xlim=None, ylim=None, overlap=0.1, *, priority=None, **controls):
    """Yield one Frame per tile. Stop iterating to stop the survey.

    Default limits are those of the stage controls. ``controls`` are set with the magnification.
    """
    def span(key, lim):
        return lim or (scope.limits[key]["min"], scope.limits[key]["max"])
    scope.set(mag=mag, **controls)
    hfw = scope.refresh()["readouts"]["hfw"]
    st = scope.ro["stage"]
    tiles = grid(span("stageX", xlim), span("stageY", ylim), hfw, hfw * 0.75, overlap, (st["x"], st["y"]))
    if priority:
        tiles = sorted(tiles, key=priority)
    for x, y in tiles:
        yield scope.grab(stageX=x, stageY=y)


def mosaic(frames: list[Frame], pixel):
    """Stitch by stage position. Returns (image, to_stage(u, v)). Image axes match a single frame."""
    xs = [f.ro["stage"]["x"] for f in frames]
    ys = [f.ro["stage"]["y"] for f in frames]
    hw = max(f.img.shape[1] * f.pixel for f in frames) / 2
    hh = max(f.img.shape[0] * f.pixel for f in frames) / 2
    left, top = max(xs) + hw, max(ys) + hh          # feature coordinate falls as the pixel index rises
    w, h = math.ceil((left - min(xs) + hw) / pixel), math.ceil((top - min(ys) + hh) / pixel)
    if w * h > 2e8:
        raise ValueError("mosaic too large: use a coarser pixel")
    out = np.zeros((h, w), np.uint16)
    for f in frames:
        fh, fw = f.img.shape
        u0 = (left - f.ro["stage"]["x"]) / pixel - fw / 2 * f.pixel / pixel
        v0 = (top - f.ro["stage"]["y"]) / pixel - fh / 2 * f.pixel / pixel
        U = np.arange(max(0, math.ceil(u0)), min(w, math.floor(u0 + fw * f.pixel / pixel)))
        V = np.arange(max(0, math.ceil(v0)), min(h, math.floor(v0 + fh * f.pixel / pixel)))
        iu = np.clip(((U - u0) * pixel / f.pixel).astype(int), 0, fw - 1)
        iv = np.clip(((V - v0) * pixel / f.pixel).astype(int), 0, fh - 1)
        out[np.ix_(V, U)] = f.img[np.ix_(iv, iu)]
    return out, lambda u, v: (left - u * pixel, top - v * pixel)
