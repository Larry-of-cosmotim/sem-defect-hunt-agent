"""The etched-square faults of 2026-12-16 (docs/ETCHED_AND_CALIBRATION.md): centring, and the wrong-kind answer.

The saved runs are git-ignored; the tests that need one are skipped when it is absent.
"""
import json
import math
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage as ndi

from semhunt import measure, tune
from semhunt.agent import Toolbox
from semhunt.agent.tools import pick_dark_on_bright
from semhunt.scope import Frame

RUNS = pathlib.Path(__file__).resolve().parents[1] / "runs"
BRIEFS = {"patch-etched": "a square on the metalens where both the film and the pillars are missing",
          "cone-angle": "the pillar sidewall in the test area beside the metalens"}
# run, side of the square in the survey [m], the frames inspect's centring loop grabbed (0040-0053: focus sweep)
ETCHED = [("053600", 40.1e-6, ("0038", "0039", "0054", "0055", "0056")),
          ("062551", 27.3e-6, ("0038", "0039", "0054", "0055")),
          ("065058", 26.0e-6, ("0038", "0039", "0054", "0055", "0056")),     # failed live
          ("065610", 21.1e-6, ("0038", "0039", "0054", "0055", "0056"))]     # failed live


def _saved(run, names):
    path = RUNS / f"20261216-{run}-agent-try-hunt-patch-etched"
    if not (path / "events.jsonl").exists():
        pytest.skip("saved run not available")
    ro = {r["file"]: r["readouts"] for r in map(json.loads, (path / "events.jsonl").read_text().splitlines())
          if r.get("kind") == "frame"}
    frames = [Frame(np.asarray(Image.open(path / f"{n}.png")), ro[f"{n}.png"], -ro[f"{n}.png"]["stage"]["rot"])
              for n in names]
    return json.loads((path / "brief.json").read_text()), frames


@pytest.mark.parametrize("cx, cy", [(512.0, 384.0), (517.3, 381.6), (505.8, 390.2), (530.4, 377.1)])
def test_dark_square_centre_is_finer_than_the_binned_mask(cx, cy):
    side, y, x = 192, *np.mgrid[0:768, 0:1024]
    cover = lambda t, c: np.clip(side / 2 - np.abs(t - c) + 0.5, 0, 1)       # sub-pixel square edges
    img = 0.6 - 0.3 * cover(x, cx) * cover(y, cy)
    img = ndi.gaussian_filter(img, 1.0) + np.random.default_rng(3).normal(0, 0.05, img.shape)
    img[::17] += 0.08                                                        # scan line streaks
    c = pick_dark_on_bright(img.astype(np.float32), 135.7e-9, 26e-6, 26e-6)
    assert math.hypot(c.u - cx, c.v - cy) < 0.7


@pytest.mark.parametrize("run, side, names", ETCHED)
def test_picker_returns_the_centre_of_the_real_square_at_each_magnification(run, side, names):
    _, frames = _saved(run, names)
    mags = set()
    for f in frames:
        c = pick_dark_on_bright(f.img, f.pixel, side, side, loose=True)
        truth = measure.uniform_square(f.img, (c.u, c.v), max(c.size_px), mode="brightness").centre
        assert math.dist((c.u, c.v), truth) < 2.5, (run, f.ro["mag"])
        mags.add(round(f.ro["mag"]))
    assert len(mags) == 2                                                    # intermediate and final


@pytest.mark.parametrize("run, side, names", ETCHED)
def test_inspect_centres_the_real_square(run, side, names, monkeypatch):
    """The centring loop of ``inspect`` fed the saved frames in order; the 065058 and 065610 runs failed here live.
    The frames after a move were taken where the old code moved to, so the last steps are only close to live."""
    brief, frames = _saved(run, names)
    queue = list(frames)

    def grab(**controls):
        f = queue.pop(0)
        if "mag" in controls:
            assert abs(controls["mag"] / f.ro["mag"] - 1) < 0.02       # the replay follows the live zoom steps
        sc.ro, sc.c["mag"] = f.ro, f.ro["mag"]
        return f

    sc = SimpleNamespace(ro=dict(frames[0].ro), c={"mag": 300.0}, writes=0, grab=grab, budget=lambda: None,
                         limits={k: {"min": -6e-4, "max": 6e-4} for k in ("stageX", "stageY")})
    monkeypatch.setattr(tune, "focus", lambda *a, **k: (sc.c.get("focus"), 2.1))
    tb = Toolbox(sc, brief)
    tb._region_pick = side
    info = tb._zoom_and_centre({"x": 0.0, "y": 0.0, "size_m": (side, side), "pixel": 4.1e-7})
    assert info["ok"], info
    assert info["tone"] == "dark" and abs(info["size_um"][0] * 1e-6 / side - 1) < 0.1


def _cand(source, size_um, rank):
    return {"size_m": (size_um * 1e-6, size_um * 1e-6), "aspect": 1.0, "repeats": 1, "rank": rank, "linked": False, "polarity": -1,
            "cand": SimpleNamespace(size_px=(20, 20), sources=(source,))}


def _toolbox(description, cands):
    brief = {"brief": f"Find {description}.", "answer": "locate",
             "answer_format": {"type": "locate", "tolerance": 3e-6, "tolerance_unit": "m"}}
    sc = SimpleNamespace(ro={"t": 0}, c={}, writes=0, limits={}, budget=lambda: None)
    tb = Toolbox(sc, brief)
    tb.spec.target_description, tb.spec.region_hint = description, None
    tb.surveyed, tb.cands = True, cands
    tb.words = {"large": False, "small": False, "elongated": False, "compact": False}
    return tb


def test_a_region_task_refuses_a_candidate_of_another_kind(monkeypatch):
    tb = _toolbox(BRIEFS["patch-etched"], {1: _cand("regions:square", 26, 1e6), 2: _cand("blob", 7, 10.0)})
    monkeypatch.setattr(tb, "_zoom_and_centre", lambda c: {"ok": False, "error": "could not centre the target"})
    assert tb._fit(1)[0]
    ok, why, better = tb._fit(2)
    assert not ok and "structure the task names" in why and better == 1
    r = tb.call("inspect", {"candidate_id": 1})                 # the square fails: nothing else may be offered
    assert r["next"] == ["give_up_reason(text=<the reason>)"]
    r = tb.call("inspect", {"candidate_id": 2})
    assert not r["ok"] and r["rejected"] and tb.inspected["id"] == 1
    r = tb.call("submit", {"candidate_id": 2})
    assert not r["ok"] and tb.submitted is None


def test_without_a_region_candidate_or_a_region_task_nothing_changes():
    assert _toolbox(BRIEFS["patch-etched"], {1: _cand("blob", 7, 10.0)})._fit(1)[0]
    cone = _toolbox(BRIEFS["cone-angle"], {1: _cand("regions:round", 26, 1e6), 2: _cand("blob", 7, 10.0)})
    assert cone._fit(2)[0]
