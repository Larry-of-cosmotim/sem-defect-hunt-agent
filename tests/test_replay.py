"""Replay the survey of the first live practice run (photonic chip, try-hunt-particle-find) offline.

The run folder is git-ignored; the test is skipped when it is absent. The large loose particle is a flat bright
disc about 8 um across at stage (462.5, -366.1) um, seen in two overlapping tiles (0031 and 0038).
"""
import json
import math
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

RUN = pathlib.Path(__file__).resolve().parents[1] / "runs" / "20261215-173838-agent-try-hunt-particle-find"
RUN2 = pathlib.Path(__file__).resolve().parents[1] / "runs" / "20261215-175444-agent-try-hunt-particle-find"
needs_run = pytest.mark.skipif(not (RUN / "events.jsonl").exists(), reason="saved run not available")
needs_run2 = pytest.mark.skipif(not (RUN2 / "events.jsonl").exists(), reason="saved run not available")

PARTICLE = (462.5e-6, -366.1e-6)


def _survey_candidates(run=RUN, *, use_dino=False):
    from PIL import Image

    from semhunt import scout
    from semhunt.agent import Toolbox
    from semhunt.agent.tools import _drop_pattern, _neighbours
    from semhunt.scope import Frame

    rows = [json.loads(x) for x in (run / "events.jsonl").read_text().splitlines()]
    tiles, on = [], False
    for r in rows:                     # the frames between prepare and the survey result are the survey tiles
        if r["kind"] == "agent_tool" and r["name"] == "prepare":
            on = True
        elif r["kind"] == "agent_tool" and r["name"] == "survey":
            break
        elif on and r["kind"] == "frame":
            tiles.append(r)
    assert len(tiles) == 20
    scope = SimpleNamespace(limits={"stageX": {"min": -6e-4, "max": 6e-4}, "stageY": {"min": -6e-4, "max": 6e-4}},
                            ro={"t": 0}, c={}, writes=0)
    tb = Toolbox(scope, json.loads((run / "brief.json").read_text()))
    keep = []
    for t in tiles:
        ro = t["readouts"]
        f = Frame(np.asarray(Image.open(run / t["file"])), ro, -ro["stage"]["rot"])     # squared up: srot = -rot
        span = float(np.ptp(np.percentile(f.img[::3, ::3], [2, 98]))) or 1.0
        found = _drop_pattern(scout.find(f.img, f.pixel, top=150, use_dino=use_dino))
        for c in found:
            x, y = f.to_stage(c.u, c.v)
            linked, clutter = _neighbours(c, found)
            keep.append({"c": c, "x": x, "y": y, "span": span, "pixel": f.pixel, "frame": f.img,
                         "linked": linked, "clutter": clutter, "tile": t["file"]})
    tb._make_candidates(keep)
    tb.keep = keep
    return tb


@needs_run
def test_particle_is_in_the_top_three_of_the_replayed_survey():
    tb = _survey_candidates()
    for row in tb._rows():
        print(row)
    dist = {i: math.dist((c["x"], c["y"]), PARTICLE) for i, c in tb.cands.items()}
    hit = [i for i, d in dist.items() if d < 3e-6]
    assert hit, f"the particle is not a candidate: {dist}"
    assert hit[0] <= 3 and hit[0] == 1, f"particle ranked {hit[0]}"
    c = tb.cands[hit[0]]
    assert 5e-6 < max(c["size_m"]) < 14e-6 and c["aspect"] < 1.4 and c["polarity"] > 0


@needs_run
def test_the_same_particle_in_two_tiles_is_one_candidate():
    tb = _survey_candidates()
    near = [i for i, c in tb.cands.items() if math.dist((c["x"], c["y"]), PARTICLE) < 20e-6]
    assert len(near) == 1


@needs_run
def test_layout_structures_do_not_outrank_it():
    tb = _survey_candidates()
    first = tb.cands[1]
    assert not first["linked"] and first["aspect"] < 1.4
    assert all(c["rank"] < first["rank"] for i, c in tb.cands.items() if i != 1)


# ---------------------------------------------------------------------------------------------------------
# Second live run (pad chip, stage rotation 0.82 rad, image squared up with srot = -rot). Its six inspects all
# failed. The stage positions were right (below); the cause was in the inspect step and the hint.
PARTICLE2 = (391.4e-6, -356.7e-6)        # candidate 1: a bright disc 4.5 um across, seen again in frame 0045


def _frame2(name):
    from PIL import Image

    from semhunt.scope import Frame

    rows = [json.loads(x) for x in (RUN2 / "events.jsonl").read_text().splitlines()]
    t = next(r for r in rows if r["kind"] == "frame" and r["file"] == name)
    ro = t["readouts"]
    return Frame(np.asarray(Image.open(RUN2 / name)), ro, -ro["stage"]["rot"])


@needs_run2
def test_pixel_to_stage_agrees_between_overlapping_tiles_with_srot_minus_rot():
    """The same object, detected in two overlapping tiles, gets the same stage position (to about a pixel)."""
    tb = _survey_candidates(RUN2)
    pairs = []
    for i, a in enumerate(tb.keep):
        for b in tb.keep[i + 1:]:
            if a["tile"] != b["tile"] and max(a["c"].size_px) >= 8 and \
                    abs(max(a["c"].size_m) - max(b["c"].size_m)) < 0.2 * max(a["c"].size_m):
                d = math.dist((a["x"], a["y"]), (b["x"], b["y"]))
                if d < 15e-6:
                    pairs.append(d)
    assert len(pairs) >= 4
    assert float(np.median(pairs)) < 1.0e-6, pairs         # 0.4 um is 1 pixel at survey magnification


@needs_run2
def test_the_survey_position_of_the_particle_is_in_the_centre_of_the_zoomed_frame():
    tb = _survey_candidates(RUN2)
    first = next(c for c in tb.cands.values() if math.dist((c["x"], c["y"]), PARTICLE2) < 3e-6)
    assert math.dist((first["x"], first["y"]), PARTICLE2) < 1.5e-6
    f = _frame2("0045.png")                                  # the zoomed frame the inspect took at that position
    hit = tb._pick(f, 4.5e-6)
    assert hit is not None
    _, (u, v) = hit
    assert math.hypot(u - 512, v - 384) < 6                  # 6 px = 0.4 um at 65 nm/px


@needs_run2
def test_the_particle_is_ranked_first_and_suggested_first():
    tb = _survey_candidates(RUN2)
    ids = [i for i, c in tb.cands.items() if math.dist((c["x"], c["y"]), PARTICLE2) < 3e-6]
    assert ids == [1]
    assert tb._choices()[0] == 1                             # the hint ("inspect(candidate_id=...)") starts here
    assert tb._fit(1)[0]
    c = tb.cands[1]
    assert 3e-6 < max(c["size_m"]) < 6e-6 and c["aspect"] < 1.4 and c["polarity"] > 0
    # the 2.5 um dots are dust: "large" separates them from the particle
    dust = [i for i, c in tb.cands.items() if max(c["size_m"]) <= 3e-6]
    assert dust and all(not tb._fit(i)[0] for i in dust)


@needs_run2
def test_a_large_particle_is_not_rejected_for_a_bigger_low_contrast_blob():
    """Candidates 4 to 8 are bright patches of the bond pads' texture, bigger than the particle: size alone must
    not push the particle behind them."""
    tb = _survey_candidates(RUN2)
    assert tb.words["large"]
    bigger = [i for i, c in tb.cands.items() if max(c["size_m"]) > max(tb.cands[1]["size_m"])]
    assert bigger and tb._fit(1)[0]


@needs_run2
def test_centring_accepts_the_noise_of_the_blob_centre_on_the_real_particle():
    """At 12 nm/px the blob centre of the soft disc wanders by 2 to 7 px between frames: the old 2 px limit was
    never met (frames 0055 to 0057) and the inspect ended with 'could not centre the target'."""
    tb = _survey_candidates(RUN2)
    offs = []
    for name in ("0055.png", "0056.png", "0057.png"):
        f = _frame2(name)
        hit = tb._pick(f, 4.5e-6, loose=True)
        assert hit is not None
        _, (u, v) = hit
        offs.append((math.hypot(u - 512, v - 384), tb._centre_tol_px(f.pixel)))
    assert all(off > 2.0 for off, _ in offs)                 # the old limit failed on every one of them
    assert any(off <= tol for off, tol in offs)
    assert all(tol * 11.8e-9 <= 0.1e-6 for _, tol in offs)   # and the limit is still far inside the 2 um tolerance


@needs_run2
def test_pad_texture_is_still_refused_after_zooming():
    """Candidate 4 (frame 0039) and candidate 8 (frame 0058) lie on bond-pad texture: nothing to centre on."""
    tb = _survey_candidates(RUN2)
    assert tb._pick(_frame2("0039.png"), 9.1e-6) is None
    assert tb._pick(_frame2("0058.png"), 5.0e-6) is None


# ---------------------------------------------------------------------------------------------------------
# Final high-magnification frames of the particle in three live practice runs of the locate task (16 bit, 1024 x 768).
# Run 181724 was judged correct. The real particle is a shaded dome (bright centre, darker towards the rim) with an
# edge blurred over 12 to 20 px and a thin dark halo, so its diameter depends on the edge definition by 3 to 7 %.
REAL = pathlib.Path(__file__).resolve().parents[1] / "runs"
FINAL = {"20261215-181724": ("0055", "0056"), "20261215-181335": ("0055", "0056"), "20261215-180827": ("0058",)}


def _final_frame(run, name):
    from PIL import Image

    d = REAL / f"{run}-agent-try-hunt-particle-find"
    if not (d / "events.jsonl").exists():
        pytest.skip("saved run not available")
    rows = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines()]
    t = next(r for r in rows if r["kind"] == "frame" and r["file"] == name + ".png")
    return np.asarray(Image.open(d / (name + ".png"))), t["readouts"]["pixel"]


def _diameters(run, name):
    from semhunt import measure

    img, pixel = _final_frame(run, name)
    e = measure.edge_diameter(img, (512, 384), 130)
    ring = measure.equivalent_diameter(img, (512, 384), 130)
    return e, ring, pixel


def test_particle_diameter_is_repeatable_on_consecutive_real_frames():
    for run in ("20261215-181724", "20261215-181335"):
        a, _, pa = _diameters(run, "0055")
        b, _, pb = _diameters(run, "0056")
        assert pa == pb
        assert abs(a.diameter - b.diameter) / a.diameter < 0.01, (run, a.diameter, b.diameter)
        assert abs(a.local_half - b.local_half) / a.local_half < 0.01


def test_diameter_methods_agree_within_4_percent_on_the_correct_run():
    e, ring, px = _diameters("20261215-181724", "0056")
    est = e.diameter
    for other in (e.local_half, e.gradient, ring.diameter):           # shading-robust edge definitions
        assert abs(other - est) / est < 0.04, (other, est)
    assert abs(e.local_half - est) / est < 0.02       # the pair the tool's quality flag compares (half the 4 % tolerance)
    assert 9.6e-6 < est * px < 10.1e-6                 # 9.84 um; the inspect's blob size was 10.17 um
    assert e.sigma > 3 and e.misfit < 0.05 and not e.cut and e.roundness > 0.95
    # definitions that depend on the centre level or the outer foot spread the answer by several percent:
    assert e.centre_half < est < e.foot and (e.foot - e.centre_half) / est > 0.05


def test_the_edge_fit_is_consistent_on_all_three_real_runs():
    for run, names in FINAL.items():
        e, ring, px = _diameters(run, names[-1])
        assert 7e-6 < e.diameter * px < 10.5e-6
        assert abs(e.diameter - e.local_half) / e.diameter < 0.02, run
        assert abs(e.diameter - ring.diameter) / e.diameter < 0.04, run
        assert e.misfit < 0.05 and not e.cut, run


# ---------------------------------------------------------------------------------------------------------
# try-hunt-particle-size, 2026-12-16: a sharp particle in mid-frame was refused at 3.3 and 3.1 px (limit 3.0 px).
SIZE_RUNS = [("20261216-112409-agent-try-hunt-particle-size", "0062.png", 10.7e-6),
             ("20261216-091543-agent-try-hunt-particle-size", "0062.png", 9.5e-6)]


def _size_box(folder):
    from semhunt.agent import Toolbox

    if not (folder / "events.jsonl").exists():
        pytest.skip("saved run not available")
    scope = SimpleNamespace(limits={}, ro={"t": 0}, c={}, writes=0)
    return Toolbox(scope, json.loads((folder / "brief.json").read_text()))


def _saved_frame(folder, name):
    from PIL import Image

    from semhunt.scope import Frame

    rows = [json.loads(x) for x in (folder / "events.jsonl").read_text().splitlines()]
    ro = next(r["readouts"] for r in rows if r["kind"] == "frame" and r["file"] == name)
    return Frame(np.asarray(Image.open(folder / name)), ro, -ro["stage"]["rot"])


@pytest.mark.parametrize("run,name,size", SIZE_RUNS)
def test_a_diameter_target_near_the_middle_counts_as_centred(run, name, size):
    folder = RUN.parent / run
    tb, f = _size_box(folder), _saved_frame(folder, name)
    c, (u, v) = tb._pick(f, size, loose=True)
    off = math.hypot(u - 512, v - 384)
    assert 3.0 < off < tb._centre_tol_px(f.pixel)
    assert off + max(c.size_px) / 2 < 384 - 100              # the whole particle and its surround are in view


@pytest.mark.parametrize("drift", [(0, 0), (60, 0), (45, -45)])
def test_diameter_centring_leads_a_steady_drift(drift, monkeypatch):
    """The image moves by ``drift`` px before every grab. Without the lead the 60 px residual never shrinks."""
    folder = RUN.parent / SIZE_RUNS[0][0]
    tb = _size_box(folder)
    pixel, n, at = 89e-9, [0], [0.0, 0.0]

    class F:
        img = np.zeros((768, 1024))

        def __init__(self, x, y):
            self.pixel, self.x, self.y = pixel, x, y

        def to_stage(self, u, v):
            return self.x + (u - 512) * pixel, self.y + (v - 384) * pixel

    def grab(stageX=None, stageY=None, mag=None):
        n[0] += 1
        if stageX is not None:
            at[:] = [stageX, stageY]
            tb.scope.c["mag"] = mag
        return F(*at)

    def pick(f, expected, loose=False):
        u = 512 - f.x / pixel + n[0] * drift[0]
        v = 384 - f.y / pixel + n[0] * drift[1]
        c = SimpleNamespace(size_m=(1e-5, 1e-5), size_px=(112, 112), aspect=1.0, polarity=1)
        return c, (u, v)

    tb.scope.c.update(mag=1391.0, focus=.01)
    tb.scope.ro["stage"] = {"x": 0.0, "y": 0.0}
    tb.scope.grab, tb._grab, tb._pick = grab, grab, pick
    monkeypatch.setattr(tb, "_plan", lambda cand: (1391.0, 1.0, False))
    monkeypatch.setattr(tb, "_left", lambda: (500, 100))
    import semhunt.agent.tools as tools
    monkeypatch.setattr(tools, "_mag_steps", lambda *a: [])
    monkeypatch.setattr(tools.tune, "focus", lambda *a, **k: (.01, 2.0))
    info = tb._zoom_and_centre({"size_m": (1e-5, 1e-5), "x": 0.0, "y": 0.0})
    assert info["ok"], info
    assert info["centre_error_px"] <= 38


@pytest.mark.slow
@pytest.mark.parametrize("use_dino", [False, True])
def test_loose_particle_111103_stays_first(use_dino, monkeypatch):
    run = RUN.parent / "20261216-111103-agent-try-hunt-particle-find"
    if not (run / "events.jsonl").exists():
        pytest.skip("saved survey unavailable")
    if use_dino:
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        torch = pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")
        from semhunt import embed
        try:
            model = transformers.AutoModel.from_pretrained(embed.MODEL, local_files_only=True).eval()
        except OSError:
            pytest.skip("DINO weights not cached")
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        model.to(dev)
        monkeypatch.setattr(embed, "_model", lambda: (model, dev))

    tb = _survey_candidates(run, use_dino=use_dino)
    # Accepted inspection centre and 2 um locate tolerance from the saved brief.
    first = tb.cands[1]
    assert math.dist((first["x"], first["y"]), (445.151e-6, -333.153e-6)) < 2e-6, tb._rows()
    if use_dino:
        assert any("dino" in k["c"].sources for k in tb.keep)


def test_patch_boxes_do_not_count_as_repeats_of_pixel_fits():
    from semhunt.agent.tools import _similar

    def detection(*sources):
        return SimpleNamespace(sources=sources, polarity=1, size_m=(6e-6, 6e-6), aspect=1.)

    patch = detection("dino")
    fit = detection("blob", "dino")
    assert not _similar(patch, fit)
    assert not _similar(fit, patch)
    assert _similar(fit, detection("blob"))
    assert _similar(patch, detection("dino"))
