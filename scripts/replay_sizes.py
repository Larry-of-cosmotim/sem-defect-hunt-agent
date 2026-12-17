"""Replay accepted size measurements: python scripts/replay_sizes.py runs > sizes.csv."""
import csv
import json
import sys
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

from semhunt import measure
from semhunt.agent.tools import EDGE_DEFINITIONS


def replay(path, root):
    answer = None
    frames = []
    for line in path.read_text().splitlines():
        e = json.loads(line)
        if e['kind'] == 'frame':
            frames.append(e)
        if e['kind'] == 'agent_tool' and e['name'] == 'inspect':
            inspection = e['result']
        if e['kind'] == 'submit':
            answer = e['answer'].get('value')
        if e['kind'] != 'verdict' or not e['result'].get('correct') or not answer:
            continue
        particle = 'particle-size' in path.parent.name
        t = .04 if particle else .03
        sent = answer * 1e6
        scans = []
        for f in frames[-3:]:
            px = f['readouts']['pixel'] * 1e6
            im = np.asarray(Image.open(path.parent / f['file']))
            centre = np.array(im.shape[::-1]) / 2
            size = max(inspection['size_px'])
            if particle:
                d = measure.edge_diameter(im, centre, .75 * size)
                row = {k: getattr(d, v) * px for k, v in EDGE_DEFINITIONS.items()}
                row.update(sigma_px=d.sigma, saturated=d.saturated)
            else:
                row = {}
                for mode in ('brightness', 'texture'):
                    for pitch in (None, .77 / px):
                        key = mode + ('_pitch' if pitch else '')
                        try:
                            row[key] = measure.uniform_square(im, centre, .8 * size,
                                                              mode=mode, pitch=pitch).side * px
                        except ValueError:
                            row[key] = float('nan')
            scans.append(row)
        yield dict(run=str(path.parent.relative_to(root)), frames=' '.join(f['file'] for f in frames[-3:]),
                   sent=sent, low=sent/(1+t), high=sent/(1-t), pixel_nm=px*1000,
                   **{k: median(s[k] for s in scans) for k in scans[0]})


if __name__ == '__main__':
    rows = [row for path in sorted(Path(sys.argv[1]).rglob('events.jsonl'))
            if any(x in path.parent.name for x in ('particle-size', 'patch-unetched'))
            for row in replay(path, Path(sys.argv[1]))]
    writer = csv.DictWriter(sys.stdout, dict.fromkeys(k for row in rows for k in row), lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})
