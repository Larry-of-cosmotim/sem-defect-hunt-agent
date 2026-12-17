from math import hypot
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import pytest
from scipy.ndimage import gaussian_filter

from semhunt import scout

KINDS = ("break", "bridge", "missing", "filled", "blob", "crack")
RUNS = Path(__file__).resolve().parents[1] / "runs"


def scene(kind):
    y, x = np.mgrid[:256, :336]
    u, v = 167, 127
    a = 14000 + 5*x + 6*y + 1200*np.sin(x/85)
    if kind in ("break", "bridge"):
        line = abs((x-u+10)%20-10) <= 3
        if kind == "break":
            line &= ~((abs(x-u)<=4) & (abs(y-v)<=8))
        else:
            line |= ((x>=u) & (x<=u+20) & (abs(y-v)<=3))
            u += 10
        a += 25000*line
    elif kind in ("missing", "filled"):
        pillars = ((x-u+9)%18-9)**2 + ((y-v+9)%18-9)**2 <= 5**2
        square = (abs(x-u)<=26) & (abs(y-v)<=26)
        a += 21000*(pillars & ~square)
        if kind == "filled":
            a += 14000*square
    elif kind == "blob":
        a += 28000*((x-u)**2+(y-v)**2 <= 4**2)
    else:
        a += 22000*((x>17)&(x<320)&(y>24)&(y<240))
        a -= 17000*((abs(x-u)<=1)&(abs(y-v)<=14))
    for sx, sy in ((49,81), (275,194)):
        a += 15000*((x-sx)**2+(y-sy)**2<=1)
    rng = np.random.default_rng(37)
    return np.clip(gaussian_filter(a, 1.3)+rng.normal(0, 530, a.shape), 0, 65535).astype(np.uint16), (u,v)


def rank(candidates, target, tolerance=5):
    return next((i for i,c in enumerate(candidates,1)
                 if hypot(c.u-target[0],c.v-target[1])<=tolerance), None)


def timed(fn, *args, **kwargs):
    start = perf_counter()
    result = fn(*args, **kwargs)
    return result, perf_counter()-start


@pytest.mark.parametrize("kind", KINDS)
def test_classical(kind):
    img, target = scene(kind)
    proposals, elapsed = timed(scout.find, img, pixel=50e-9, use_dino=False)
    found = rank(proposals,target)
    raw = scout._classical(img.astype(np.float32), None)
    parts = {s: rank(scout._merge([c for c in raw if s in c.sources],8),target)
             for s in ("periodic","local")}
    print(f"{kind}: {parts}, classical rank {found}, {elapsed:.3f}s")
    assert found, proposals
    c = proposals[found-1]
    assert c.size_m == tuple(n*50e-9 for n in c.size_px)
    cut = scout.crop(img,c,8)
    assert cut.dtype == np.uint8 and all(n%2 for n in cut.shape)
    assert np.ptp(cut) > 0


def test_missing_torch_and_border(monkeypatch):
    import sys

    img = np.full((90,100),10000,dtype=np.uint16)
    img[:6,40:47] = 36000
    monkeypatch.setitem(sys.modules,"torch",None)
    plain = scout.find(img,use_dino=False)
    assert plain and plain[0].touches_border
    assert scout.find(img) == plain
    c = plain[0]
    cut = scout.crop(img,c,10)
    assert cut[cut.shape[0]//2,cut.shape[1]//2] == 255


def test_real_and_synthetic_dino():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    frame = RUNS / "20261215-141511-sandbox-mems-7" / "0022.png"
    if not frame.is_file():
        pytest.skip("ignored SEM fixture is unavailable")
    img = np.asarray(Image.open(frame), dtype=np.uint16)
    a = img.astype(np.float32)
    # The bright component near the brief's (975, 225) is centred at (999, 231)
    # in the original 1024×768 PNG (unresized pixel coordinates).
    target = (999,231)
    _, cold = timed(scout._dino,a,None)
    dino, warm = timed(scout._dino,a,None)
    classical, classical_time = timed(scout._classical,a,None)
    merged, merged_time = timed(scout.find,img)
    print(f"real ranks DINO/classical/merged: {rank(scout._merge(dino,8),target,12)}/"
          f"{rank(scout._merge(classical,8),target,12)}/{rank(merged,target,12)}; "
          f"cold {cold:.3f}s, warm {warm:.3f}s, classical {classical_time:.3f}s, merged {merged_time:.3f}s")
    print("real:", [(round(c.u),round(c.v),c.sources) for c in merged])
    assert rank(merged,target,12), merged
    for kind in KINDS:
        sample, truth = scene(kind)
        d, elapsed = timed(scout._dino,sample.astype(np.float32),None)
        combined = scout._merge(d+scout._classical(sample.astype(np.float32),None),8)
        print(f"{kind}: DINO rank {rank(scout._merge(d,8),truth)}, "
              f"merged rank {rank(combined,truth)}, DINO {elapsed:.3f}s")
        assert rank(combined,truth), combined

    debug = RUNS / "scout-debug"
    debug.mkdir(exist_ok=True)
    lo, hi = np.percentile(img,[.5,99.5])
    preview = Image.fromarray((255*np.clip((a-lo)/max(hi-lo,1),0,1)).astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(preview)
    for i,c in enumerate(merged,1):
        x,y,X,Y = c.bbox
        draw.rectangle((x,y,X-1,Y-1),outline="orange",width=2)
        draw.text((x,y),str(i),fill="yellow")
    preview.save(debug / "0022-ranked.png")
