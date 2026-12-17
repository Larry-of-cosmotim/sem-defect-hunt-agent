"""Usage: dino_demo.py FRAME.png OUT_DIR  -> anomaly heat map and cluster map next to the frame."""
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from semhunt.embed import anomaly_map, clusters, patch_features, to8

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
img = np.asarray(Image.open(src), dtype=np.uint16)
t = time.time(); f = patch_features(img); t1 = time.time() - t           # includes model load
t = time.time(); f = patch_features(img); t2 = time.time() - t
t = time.time(); a = anomaly_map(f); t3 = time.time() - t
lab = clusters(f)
print(f"grid {f.shape}, first call {t1:.2f}s, warm call {t2:.3f}s, anomaly map {t3:.3f}s")
top = np.dstack(np.unravel_index(np.argsort(a.ravel())[::-1][:8], a.shape))[0]
print("top patches (row, col, score):", [(int(r), int(c), round(float(a[r, c]), 3)) for r, c in top])
print("cluster sizes:", np.bincount(lab.ravel()).tolist())

g = (to8(img) * 255).astype(np.uint8)
H, W = g.shape
up = lambda m, mode: np.asarray(Image.fromarray(m).resize((W, H), mode))
n = (a - a.min()) / (np.ptp(a) + 1e-9)
heat = up((n * 255).astype(np.uint8), Image.BILINEAR).astype(np.float32) / 255
rgb = np.dstack([g * (1 - 0.6 * heat) + 255 * 0.6 * heat, g * (1 - 0.6 * heat), g * (1 - 0.6 * heat)])
Image.fromarray(rgb.astype(np.uint8)).resize((W * 3 // 4, H * 3 // 4)).save(out / f"{src.stem}-anomaly.png")
pal = np.array([[230, 60, 60], [60, 160, 230], [80, 200, 100], [240, 200, 50], [170, 90, 210], [240, 140, 40],
                [120, 120, 120], [40, 200, 200]], np.float32)
cl = pal[up(lab.astype(np.uint8), Image.NEAREST)]
Image.fromarray((0.5 * g[..., None] + 0.5 * cl).astype(np.uint8)).resize((W * 3 // 4, H * 3 // 4)).save(
    out / f"{src.stem}-clusters.png")
