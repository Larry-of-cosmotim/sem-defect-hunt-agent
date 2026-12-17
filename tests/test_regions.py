"""Region-first finders: synthetic frames, then the saved surveys of two practice tasks (skipped when absent).

runs/...pad-crack: one crack in a gold pad, tile 0038. runs/...patch-etched: a square with film and pillars
missing on a metalens disc, seen whole in tiles 0033 and 0036 and cut by the frame edge in 0032 and 0037; a round
dot (another defect or dust) is on the same disc.
"""
import json
import math
import pathlib

import numpy as np
import pytest
from scipy import ndimage as ndi

from semhunt import regions
from semhunt.scope import Frame

RUNS = pathlib.Path(__file__).resolve().parents[1] / "runs"
CRACK_RUN = RUNS / "20261215-224018-collect-try-hunt-pad-crack"
LENS_RUN = RUNS / "20261215-233946-collect-try-hunt-patch-etched"
H, W = 768, 1024


def _shot(img, seed=0, electrons=40):
    """Shot noise on an image with levels in [0, 1]."""
    rng = np.random.default_rng(seed)
    return np.clip(rng.poisson(np.clip(img, 0, None) * electrons) * (50000 / electrons), 0, 65535).astype(np.uint16)


# ---------------------------------------------------------------------------------------------------------
# synthetic

def _pad_frame(crack):
    a = np.full((H, W), 0.55)
    a[292:448, 392:548] = 0.05                # dark surround
    a[300:440, 400:540] = 1.6                 # saturated pad, 140 px = 58 um
    a[365:380, 548:900] = 1.6                 # a trace leaving the pad
    if crack:
        a[340:391, 468:471] = 0.7             # midpoint (469, 365), 51 x 3 px
    return _shot(a)


def test_crack_in_a_pad_is_found_at_its_midpoint():
    (c,) = regions.find_cracks(_pad_frame(True))
    assert math.hypot(c.u - 469, c.v - 365) < 2
    assert 46 < c.length_px < 56 and 1.5 < c.width_px < 5
    assert c.contrast > 0.15 and c.confidence > 0.5
    assert math.hypot(c.pad.u - 470, c.pad.v - 370) < 4      # the trace is not part of the pad


def test_pad_without_a_crack_gives_nothing():
    assert len(regions.find_pads(_pad_frame(False))) == 1
    assert regions.find_cracks(_pad_frame(False)) == []


def test_blank_noise_gives_no_pad_and_no_disc():
    a = _shot(np.full((H, W), 0.5), seed=3)
    assert regions.find_cracks(a) == []
    assert regions.find_lens_defects(a) == []


def _lens_frame(square_at=(420, 250), dot_at=(600, 430)):
    """A disc with a 56 px square and a round dot of 62 px diameter, blurred, with one brightness band."""
    y, x = np.mgrid[0:H, 0:W]
    a = np.where(np.hypot(x - 500, y - 380) < 330, 0.7, 0.2)
    a[(abs(x - square_at[0]) <= 28) & (abs(y - square_at[1]) <= 28)] = 0.35
    a[np.hypot(x - dot_at[0], y - dot_at[1]) < 31] = 0.35
    a = ndi.gaussian_filter(a, 5)
    a[:180] *= 1.25
    return _shot(a, seed=1)


def test_square_and_round_blob_on_a_disc_are_told_apart():
    img = _lens_frame()
    (d,) = regions.find_discs(img)
    assert math.hypot(d.u - 500, d.v - 380) < 4 and abs(d.radius - 330) < 5
    found = regions.find_lens_defects(img)
    assert [b.shape for b in found] == ["square", "round"]
    square, dot = found
    assert math.hypot(square.u - 420, square.v - 250) < 2 and math.hypot(dot.u - 600, dot.v - 430) < 2
    assert abs(square.size_px - 56) < 6 and abs(dot.size_px - 62) < 6
    assert square.confidence > 0.6 and square.shape_evidence > 0 > dot.shape_evidence


def test_a_square_cut_by_the_frame_edge_is_flagged():
    y, x = np.mgrid[0:H, 0:W]
    a = np.where(np.hypot(x - 80, y - 380) < 330, 0.7, 0.2)
    a[(x < 36) & (abs(y - 400) <= 28)] = 0.35
    img = _shot(ndi.gaussian_filter(a, 4), seed=2)
    (b,) = regions.find_lens_defects(img)
    assert b.shape == "square" and b.touches_border and b.confidence <= 0.5
    assert abs(b.v - 400) < 4


# ---------------------------------------------------------------------------------------------------------
# saved surveys

def _survey(run):
    """(tile name, Frame) for the survey tiles of a `collect` run, squared up: srot = -rot."""
    from PIL import Image

    if not (run / "events.jsonl").exists():
        pytest.skip("saved run not available")
    info = json.loads((run / "collect.json").read_text())["survey"]
    names = {f"{i:04d}.png" for i in range(info["first_frame"], info["first_frame"] + info["tiles"])}
    for line in (run / "events.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("kind") == "frame" and r.get("file") in names:
            ro = r["readouts"]
            yield r["file"][:4], Frame(np.asarray(Image.open(run / r["file"])), ro, -ro["stage"]["rot"])


def test_real_pad_crack_is_the_only_detection_in_the_survey():
    found = [(name, f, c) for name, f in _survey(CRACK_RUN) for c in regions.find_cracks(f.img, f.pixel)]
    assert [name for name, _, _ in found] == ["0038"]
    _, f, c = found[0]
    assert math.hypot(c.u - 194, c.v - 495) < 4
    x, y = f.to_stage(c.u, c.v)
    assert math.dist((x, y), (519.8e-6, -45.9e-6)) < 1.5e-6
    assert 18e-6 < c.length_px * f.pixel < 24e-6 and c.width_px * f.pixel < 2e-6
    assert c.confidence > 0.5


def test_real_missing_pillar_square_is_the_only_square_in_the_survey():
    found = {(name, b.shape): (f, b) for name, f in _survey(LENS_RUN) for b in regions.find_lens_defects(f.img, f.pixel)}
    assert sorted(found) == [("0032", "square"), ("0033", "square"), ("0036", "square"), ("0037", "round"),
                             ("0037", "square")]
    for name, u, v in (("0033", 640, 678), ("0036", 634, 138)):
        f, b = found[name, "square"]
        assert math.hypot(b.u - u, b.v - v) < 4 and not b.touches_border and b.confidence > 0.7
        assert 19e-6 < b.size_px * f.pixel < 25e-6
    # The two whole views of the square differ by about 3.6 um on the stage: the tiles carry charge drift
    # (10 to 15 um on the stage panel), so a survey position must be refined by zooming in.
    positions = [f.to_stage(b.u, b.v) for f, b in (found["0033", "square"], found["0036", "square"])]
    assert math.dist(*positions) < 5e-6


# ---------------------------------------------------------------------------------------------------------
# the two lens squares (docs/LENS_SQUARES.md): film and pillars missing is darker, unetched is brighter

ETCHED = "a square on the metalens where both the film and the pillars are missing"
UNETCHED = "the unetched square on the metalens"


def _two_squares():
    """A disc with a dark square at (420, 250), a bright one at (600, 450) and a dim round zone in its middle."""
    y, x = np.mgrid[0:H, 0:W]
    a = np.where(np.hypot(x - 500, y - 380) < 330, 0.7, 0.2)
    a[(abs(x - 420) <= 28) & (abs(y - 250) <= 28)] = 0.45
    a[(abs(x - 600) <= 26) & (abs(y - 450) <= 26)] = 1.4
    a[np.hypot(x - 500, y - 380) < 26] = 0.55
    return _shot(ndi.gaussian_filter(a, 3), seed=4)


def test_both_polarities_are_found_with_a_signed_level_and_the_central_zone_is_flagged():
    found = regions.find_lens_defects(_two_squares())
    (middle,) = [b for b in found if b.central]
    assert math.hypot(middle.u - 500, middle.v - 380) < 3
    dark, bright = sorted((b for b in found if not b.central), key=lambda b: b.level)
    assert dark.shape == bright.shape == "square"
    assert math.hypot(dark.u - 420, dark.v - 250) < 2 and math.hypot(bright.u - 600, bright.v - 450) < 2
    assert -0.65 < dark.level < -0.35 and 1.1 < bright.level < 1.7


@pytest.mark.parametrize("desc, centre, polarity", [(ETCHED, (420, 250), -1), (UNETCHED, (600, 450), 1)])
def test_the_task_words_pick_the_square(desc, centre, polarity):
    from semhunt.agent.tools import _region_candidates

    (c,) = _region_candidates(_two_squares(), regions.DEFAULT_PIXEL, desc)
    assert math.hypot(c.u - centre[0], c.v - centre[1]) < 2 and c.polarity == polarity


@pytest.mark.parametrize("zoom_side", [52, 192])
def test_bright_square_is_picked_and_its_side_measured(zoom_side):
    from semhunt import measure
    from semhunt.agent.tools import pick_bright_on_dark, pick_dark_on_bright

    y, x = np.mgrid[0:H, 0:W]
    half = zoom_side / 2
    a = np.where((abs(x - 530) <= half - 0.5) & (abs(y - 390) <= half - 0.5), 1.8, 0.7)
    img = _shot(ndi.gaussian_filter(a, 1.0), seed=5)            # the square clips, as on the real sample
    pixel = 21.5e-6 / zoom_side
    assert pick_dark_on_bright(img, pixel, 21.5e-6, 21.5e-6) is None
    c = pick_bright_on_dark(img, pixel, 21.5e-6, 21.5e-6)
    assert c.polarity == 1 and math.hypot(c.u - 530, c.v - 390) < 4
    q = measure.uniform_square(img, (c.u, c.v), 0.8 * max(c.size_px), mode="brightness")
    assert abs(q.side - zoom_side) < 0.02 * zoom_side


ETCHED_RUNS = [("20261216-053600-agent-try-hunt-patch-etched", (103.5e-6, -66.9e-6), 40e-6),
               ("20261216-062551-agent-try-hunt-patch-etched", (-75.4e-6, 24.5e-6), 27.3e-6),
               ("20261216-061849-agent-try-hunt-patch-etched", (-11.4e-6, -34.6e-6), 38.7e-6)]
UNETCHED_RUN = "20261216-062106-agent-try-hunt-patch-unetched"


def _agent_survey(name):
    """(Frame, region candidates) for the 20 survey tiles (frames 0018 to 0037) of a saved agent run."""
    from PIL import Image

    from semhunt.agent.tools import _region_candidates

    run = RUNS / name
    if not (run / "events.jsonl").exists():
        pytest.skip("saved run not available")
    desc = ETCHED if "unetched" not in name else UNETCHED
    for line in (run / "events.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("kind") == "frame" and "0018.png" <= r["file"] <= "0037.png":
            ro = r["readouts"]
            f = Frame(np.asarray(Image.open(run / r["file"])), ro, -ro["stage"]["rot"])
            yield f, _region_candidates(f.img, f.pixel, desc)


@pytest.mark.parametrize("name, position, side", ETCHED_RUNS)
def test_real_etched_square_is_the_only_region_candidate(name, position, side):
    found = [(f, c) for f, cands in _agent_survey(name) for c in cands]
    assert found
    for f, c in found:
        assert c.polarity == -1 and math.dist(f.to_stage(c.u, c.v), position) < 3e-6
        assert abs(c.size_m[0] - side) < 2e-6


def test_real_unetched_square_is_found_and_measured():
    from semhunt import measure
    from semhunt.agent.tools import pick_bright_on_dark

    ((f, c),) = [(f, c) for f, cands in _agent_survey(UNETCHED_RUN) for c in cands]
    assert c.polarity == 1 and math.dist(f.to_stage(c.u, c.v), (-127.5e-6, 5.5e-6)) < 2e-6
    crop = f.img[int(c.v) - 192:int(c.v) + 192, int(c.u) - 256:int(c.u) + 256]
    p = pick_bright_on_dark(crop, f.pixel, c.size_m[0], c.size_m[0])
    q = measure.uniform_square(crop, (p.u, p.v), 0.8 * max(p.size_px), mode="brightness")
    assert 21.0e-6 < q.side * f.pixel < 22.0e-6        # half-level threshold gives 21.5 um; no server verdict yet


# ---------------------------------------------------------------------------------------------------------
# comb fingers

def _comb(a, x0, y0, fingers, length=260, bar=11, gaps=(5, 7)):
    """Interdigitated fingers along the rows in a dark trench; returns the number of gaps."""
    end = y0 + fingers * bar + sum(gaps[i % 2] for i in range(fingers - 1))
    a[y0 - 60:end + 60, x0 - 20:x0 + length + 40] = 0.3      # margins wider than any gap
    y = y0
    for i in range(fingers):
        shift = 0 if i % 2 else 15                       # alternate anchors: the tips leave a void
        a[y:y + bar, x0 + shift:x0 + length + shift] = 0.75
        y += bar + gaps[i % 2]
    return fingers - 1


@pytest.mark.parametrize("turn", [False, True])
@pytest.mark.parametrize("gaps", [(5, 7), (3, 17), (5, 25)])
def test_comb_fingers_are_found_in_both_directions(turn, gaps):
    a = np.full((H, W), 0.5)
    n = _comb(a, 200, 150, 14, gaps=gaps)
    img = _shot(a, seed=1)
    (f,) = regions.find_finger_gaps(img.T if turn else img)
    x0, y0, x1, y1 = f.bbox if not turn else (f.bbox[1], f.bbox[0], f.bbox[3], f.bbox[2])
    assert f.axis == ("v" if turn else "u") and f.n_gaps == n
    assert 196 <= x0 <= 221 and 454 <= x1 <= 479                 # the overlap, with or without the tip voids
    assert abs(y0 - 161) <= 3 and abs(y1 - (150 + 14 * 11 + sum(gaps) * 6 + gaps[0] - 11)) <= 4
    assert abs(f.pitch_px - (11 + sum(gaps) / 2)) < 1.5


def test_springs_holes_pads_and_noise_are_not_combs():
    a = np.full((H, W), 0.3)
    for i in range(6):                                   # a spring: few long bars, flat stack
        a[100 + 22 * i:109 + 22 * i, 100:460] = 0.75
    a[400:700, 100:400] = 0.75                           # proof mass with a grid of square holes
    for y in range(420, 690, 30):
        for x in range(120, 390, 30):
            a[y:y + 10, x:x + 10] = 0.3
    for y in (100, 250, 400):                            # a column of pads
        a[y:y + 100, 700:800] = 1.3
    assert regions.find_finger_gaps(_shot(a)) == []
    assert regions.find_finger_gaps(_shot(np.full((H, W), 0.5), seed=3)) == []


GAP_RUN = RUNS / "20261216-081747-collect-try-hunt-gap-particle"


def _mosaic(run):
    from PIL import Image

    from semhunt import survey

    if not (run / "collect.json").exists():
        pytest.skip("saved run not available")
    info = json.loads((run / "collect.json").read_text())["survey"]
    names = {f"{i:04d}.png" for i in range(info["first_frame"], info["first_frame"] + info["tiles"])}
    rows = [json.loads(x) for x in (run / "events.jsonl").read_text().splitlines()]
    frames = [Frame(np.asarray(Image.open(run / r["file"])), r["readouts"], -r["readouts"]["stage"]["rot"])
              for r in rows if r.get("kind") == "frame" and r["file"] in names]
    image, to_stage = survey.mosaic(frames, frames[0].pixel)
    return image, to_stage, frames[0].pixel


@pytest.mark.parametrize("run, combs, pitch", [
    (GAP_RUN, [(-193.5e-6, -18e-6), (92e-6, -24e-6)], 7.0e-6),
    (CRACK_RUN, [(-209.7e-6, -42e-6), (142.5e-6, -45e-6)], 7.2e-6)])
def test_real_survey_gives_the_two_combs_and_nothing_else(run, combs, pitch):
    image, to_stage, pixel = _mosaic(run)
    found = regions.find_finger_gaps(image, pixel)
    assert len(found) == 2 and {f.axis for f in found} == {"u"}
    centres = sorted(to_stage((f.bbox[0] + f.bbox[2]) / 2, (f.bbox[1] + f.bbox[3]) / 2) for f in found)
    for got, want in zip(centres, sorted(combs)):
        assert math.dist(got, want) < 6e-6
    for f in found:
        assert abs(f.pitch_px * pixel - pitch) < 0.3e-6 and f.n_gaps >= 17


@pytest.mark.parametrize("sign", [-1, 1])
def test_gap_particle_and_streaks(sign):
    y, x = np.indices((360, 512))
    a = np.where(y % 70 < 25, 80., 165.) + np.random.default_rng(5).normal(0, 6, x.shape)
    a[12, 50:70] = 255
    a[152, 200:219] = 0
    a[80:84, :60] = 165
    a[20:30, 225:235] = 165
    assert not regions.find_gap_particles(a, .1e-6)
    a[(x - 255)**2 + (y - 82)**2 <= 16] += sign * 60
    b, = regions.find_gap_particles(a, .1e-6)
    assert math.hypot(b.u - 255, b.v - 82) < 1
    assert 6 <= b.size_px <= 10 and sign * b.contrast > 0 and b.snr >= 9


@pytest.mark.parametrize("stamp, expected", [
    ("093956", {51: (-95.26, -14.37), 54: (-95.32, -14.44)}),
    ("094219", {59: (207.34, 84.73)}),
])
def test_gap_saved_tiles(stamp, expected):
    from PIL import Image

    run = RUNS / f"20261216-{stamp}-gaps-try-hunt-gap-particle"
    if not run.exists():
        pytest.skip("saved gap tiles absent")
    rows = map(json.loads, (run / "events.jsonl").read_text().splitlines())
    meta = {r["file"]: r["readouts"] for r in rows if r.get("kind") == "frame"}
    seen = []
    for t in json.loads((run / "gaps.json").read_text())["tiles_taken"]:
        n = t["frame"]
        name = f"{n:04d}.png"
        ro = meta[name]
        f = Frame(np.asarray(Image.open(run / name)), ro, -ro["stage"]["rot"])
        for b in regions.find_gap_particles(f.img, f.pixel):
            seen.append(n)
            assert math.dist(np.array(f.to_stage(b.u, b.v))*1e6, expected[n]) < .1
            assert .65e-6 < b.size_px * f.pixel < 1e-6 and b.snr > 15
    assert seen == list(expected)


@pytest.mark.parametrize("stamp, first, expected", [
    ("093956", 49, (-95.3, -14.4)), ("094219", 56, (207.3, 84.8)),
    ("110556", 60, (-206.1, -11.8)), ("110010", 50, (-151.9, 6.3)),
    ("114535", 50, (-184.3, -37)), ("113824", 55, None), ("114241", 51, None),
])
def test_gap_line_saved(stamp, first, expected):
    from PIL import Image

    run = next(RUNS.glob(f"20261216-{stamp}-*-try-hunt-gap-particle"), None)
    if run is None:
        pytest.skip("saved gap tiles absent")
    hits = []
    for row in map(json.loads, (run / "events.jsonl").read_text().splitlines()):
        if row["kind"] != "frame" or not first <= int(row["file"][:4]) < 72:
            continue
        ro = row["readouts"]
        f = Frame(np.asarray(Image.open(run / row["file"])), ro, -ro["stage"]["rot"])
        for b in regions.find_gap_particles(f.img, f.pixel):
            hits.append((b.z or b.snr, np.array(f.to_stage(b.u, b.v))*1e6))
    if expected is None:
        assert not hits
    else:
        assert math.dist(max(hits, key=lambda t: t[0])[1], expected) < .45
        if stamp == "114535":
            assert len(hits) == 2 and math.dist(hits[0][1], hits[1][1]) < .45


def test_gap_tip():
    y, x = np.indices((360, 512))
    a = np.where(y % 70 < 12, 80., 165.) + np.random.default_rng(4).normal(0, 6, x.shape)
    a[12:70, :120] = 80
    a[75, 200:215] = 255  # streak
    a[73:79, 115:121] = 160  # at the tip, no continuous upper finger
    assert not regions.find_gap_particles(a, .089e-6)
