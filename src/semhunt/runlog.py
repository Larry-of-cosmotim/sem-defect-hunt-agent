"""Event log (JSONL) and optional 16-bit frames for one run. Never pass it an API key."""
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image


class RunLog:
    def __init__(self, name, root="runs", save_frames=True):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = Path(root) / f"{stamp}-{name}"
        self.dir, n = base, 1
        while self.dir.exists():
            self.dir, n = base.with_name(f"{base.name}-{n}"), n + 1
        self.dir.mkdir(parents=True)
        self.save_frames, self.n, self.t0 = save_frames, 0, time.monotonic()

    def event(self, kind, **data):
        row = {"wall": round(time.monotonic() - self.t0, 4), "kind": kind, **data}
        with open(self.dir / "events.jsonl", "a") as f:
            f.write(json.dumps(row, default=_plain) + "\n")

    def frame(self, img, readouts):
        name = None
        if self.save_frames:
            name = f"{self.n:04d}.png"
            Image.fromarray(np.asarray(img, np.uint16)).save(self.dir / name, compress_level=1)
        self.n += 1
        self.event("frame", file=name, readouts=readouts)


def _plain(x):
    return x.item() if isinstance(x, np.generic) else str(x)
