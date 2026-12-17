"""A terrace seam can pass the contact/recovery checks on many wires at once."""
import numpy as np
import pytest

from semhunt import tracks


@pytest.mark.parametrize("bridge", [False, True], ids=["break", "bridge"])
@pytest.mark.parametrize("vertical", [False, True], ids=["horizontal", "vertical"])
@pytest.mark.parametrize("isolated", [False, True], ids=["seam", "seam-and-defect"])
def test_reject_common_seam_but_keep_local_defect(bridge, vertical, isolated):
    rows, cols = np.indices((320, 320))
    mask = rows % 20 < 10
    # A transverse dark trench or bright bus, crossing the whole terrace.
    mask[:, 84:92] = bridge
    y = 190 if bridge else 180
    if isolated:
        mask[y:y+10, 212:220] = bridge
    img = 50 + 80*mask + .02*cols + np.random.default_rng(41).normal(0, 10, mask.shape)
    detect = tracks.find_wire_bridges if bridge else tracks.find_wire_breaks
    hits = detect(img.T if vertical else img, 7.75e-8)
    if not isolated:
        assert not hits
    else:
        hit, = hits
        xy = (215.5, y+4.5)
        assert (hit.u, hit.v) == pytest.approx(xy[::-1] if vertical else xy, abs=1)


@pytest.mark.parametrize("vertical", [False, True])
def test_round_bridge_at_pitch_transition(vertical):
    rows, cols = np.indices((320, 320))
    # One wider conductor shifts the next gap by six pixels.
    wires = (rows - 6*(rows >= 190)) % 20 < 10
    img = 50 + 80*wires + np.random.default_rng(81).normal(0, 10, rows.shape)
    # A bright inclusion confined to the middle of a gap is not a short.
    img[(rows-174)**2 + (cols-78)**2 <= 3**2] += 100
    img[(rows-174)**2 + (cols-212)**2 <= 7**2] += 80
    hit, = tracks.find_wire_bridges(img.T if vertical else img, 7.75e-8)
    xy = (212, 174)
    assert (hit.u, hit.v) == pytest.approx(xy[::-1] if vertical else xy, abs=2)
