"""Offline focus checks. Synthetic blur is a stress test, not a lens calibration."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from semhunt import cone
from semhunt.scope import Frame

spec = importlib.util.spec_from_file_location(
    "cone_collector", Path(__file__).resolve().parents[1] / "scripts/collect_cone.py"
)
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)


def focus_sweep(mag, direction, rotation, seed, *, blank=False):
    # Only focus exists on this in-memory stand-in. No instrument session.
    controls = {"focus": .010}
    scope = SimpleNamespace(c=controls, set=controls.update,
                            limits={"focus": {"min": .009, "max": .011}})
    step = 20e-6 if mag == 2200 else 8e-6
    target = controls["focus"] + direction * step
    rng = np.random.default_rng(seed)
    y, x = np.indices((192, 256))
    pitch = 14
    tilt = np.deg2rad(25)
    # Project circular pillars independently of Frame.matrix.
    a, b = x - 128, (y - 96) / np.cos(tilt)
    u = a * np.cos(rotation) + b * np.sin(rotation)
    v = b * np.cos(rotation) - a * np.sin(rotation)
    r = np.hypot((u + 7) % pitch - 7, (v + 7) % pitch - 7)
    pillars = (r < 4).astype(float)
    frame = Frame(pillars, dict(pixel=.77e-6 / pitch, stage=dict(tilt=tilt, rot=rotation)))
    # Approximate spatially varying defocus with a bank of Gaussian PSFs.
    bank = np.stack([gaussian_filter(pillars, (.6 + i/2, 1.2 + i/2))
                     for i in range(12)])
    height = (y - 96) * frame.pixel * np.tan(tilt)
    rows = []

    def capture(magnification, **kw):
        assert magnification == mag and set(kw) <= {"focus"}
        controls.update(kw)
        offset = controls["focus"] - target + height
        idx = np.clip(np.rint(abs(offset) / step * 5).astype(int), 0, len(bank)-1)
        signal = 0 if blank else bank[idx, y, x]
        frame.img = signal + rng.normal(0, .65, x.shape)
        row = dict(focus=controls["focus"], band=cone.pillar_peaks(frame, True),
                   peaks=cone.pillar_peaks(frame))
        rows.append(row)
        return row

    chosen = collector._optics(scope, capture, mag, capture(mag), False)
    assert len(rows) == 3 and chosen["focus"] == controls["focus"]
    return chosen, rows, target


@pytest.mark.parametrize("mag", [2200, 4500])
@pytest.mark.parametrize("direction", [-1, 0, 1])
@pytest.mark.parametrize("rotation,seed", [(-.489, 23), (.27, 71)])
def test_focus_on_tilted_blurred_pillars(mag, direction, rotation, seed):
    chosen, rows, target = focus_sweep(mag, direction, rotation, seed)
    assert chosen["focus"] == pytest.approx(target, abs=1e-10)
    assert min(chosen["peaks"]) > 4
    if direction:
        assert max(chosen["band"]) > max(rows[0]["band"])


@pytest.mark.parametrize("seed", [15, 31, 70])
def test_no_focus_change_on_noise_only(seed):
    chosen, rows, _ = focus_sweep(4500, 1, -.489, seed, blank=True)
    assert all(max(row["band"]) < 3 for row in rows)
    assert chosen is rows[0]


def test_split_and_cross_axis_loss():
    controls = dict(focus=.010, stigX=0., stigY=0.)
    scope = SimpleNamespace(c=controls, set=controls.update,
                            limits={k: dict(min=-1, max=1) for k in controls})

    def grab(mag, **kw):
        controls.update(kw)
        d = (controls["focus"]-.010)*1e6
        split = 250*(controls["stigX"]-.3)
        loss = 10*(controls["stigY"]+.1)**2
        q = 150*np.exp(-((d+np.array([split, -split]))/55)**2-loss)
        return dict(peaks=q.tolist())

    first = grab(2200)
    collector._optics(scope, grab, 2200, first, True)
    log = first["line_search"]
    assert log["ok"]
    assert log["sweeps"][0]["lines"] == pytest.approx([.010075, .009925])
    assert controls == pytest.approx(dict(focus=.010, stigX=.3, stigY=-.1))


@pytest.mark.parametrize("run,index,dominant", [("113018", 29, 0), ("085016", 58, 1)])
def test_saved_stripe_direction(run, index, dominant):
    import json
    from PIL import Image
    folder = next(Path("runs").glob("*-"+run+"-cone-*"), None)
    if not folder:
        pytest.skip("local practice data")
    name = f"{index:04d}.png"
    with (folder/"events.jsonl").open() as stream:
        ro = next(e["readouts"] for e in map(json.loads, stream) if e.get("file") == name)
    q = cone.pillar_peaks(Frame(np.asarray(Image.open(folder/name)), ro))
    assert q[dominant] > 70 and q[1-dominant] < 10


def test_wide_split():
    controls = dict(focus=.010, stigX=0., stigY=0.)
    scope = SimpleNamespace(c=controls, set=controls.update,
                            limits={k: dict(min=-1, max=1) for k in controls})
    rng = np.random.default_rng(12)

    def grab(mag, **kw):
        controls.update(kw)
        d = (controls["focus"]-.010)*1e6
        x, y = controls["stigX"]-.4, controls["stigY"]-.3
        split = 180*(.8*x+.6*y)
        loss = (180*(.6*x-.8*y)/50)**2
        q = 50*np.exp(-((d+np.array([split, -split]))/48)**2-loss)
        return dict(peaks=abs(q+rng.normal(size=2)).tolist())

    first = grab(2200)
    collector._optics(scope, grab, 2200, first, True)
    assert first["line_search"]["ok"]
    assert controls == pytest.approx(dict(focus=.010, stigX=.4, stigY=.3), abs=.03)
