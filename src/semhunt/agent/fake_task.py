"""An offline task (fake microscope plus a brief in the shape of the real ones) for tests and demos."""
import numpy as np

from ..fake import FakeSession

TOLERANCE = 2e-6

_TEXT = {
    "locate": ("Find the centre of the large loose particle on the sample. Report stage X and Y in metres, within "
               "2 µm of the centre. Keep the target in view, magnified and sharp. Watch for dust and other defects."),
    "measure": ("Measure the diameter of the large loose particle in metres. Maximum relative error is 4%. "
                "Watch for dust and other defects."),
}


def fake_brief(kind="locate", scored=False):
    answer = ({"type": "locate", "fields": [{"name": "x", "unit": "m"}, {"name": "y", "unit": "m"}],
               "tolerance": TOLERANCE, "tolerance_unit": "m",
               "accepted_when": "the position is within the tolerance of the target, and at submission the target "
                                "is in the field of view, at least 15 px across and sharp"}
              if kind == "locate" else
              {"type": "measure", "fields": [{"name": "value", "unit": "SI"}], "tolerance": 0.04,
               "tolerance_unit": "relative", "accepted_when": "the relative error of the value is within the tolerance"})
    return {"id": ("hunt-" if scored else "try-hunt-") + "fake-" + kind, "title": "Fake", "brief": _TEXT[kind],
            "answer": kind, "budget": {"time": 1200.0, "actions": 420, "attempts": 1 if scored else 3},
            "restart": not scored, "answer_format": answer, "scoring": {"formula": "0" if not scored else "1"},
            "start": {"controls": {}}}


def make_fake(seed=0, kind="locate", scored=False, stigmated=True, decoys=0):
    """(FakeSession, brief). The particle is moved onto bare substrate between two pads: the fake's contrast
    model clips a particle sitting on a pad to the same white as the pad, which no real task would do.
    ``stigmated``: start with astigmatism already corrected, because hunt.prepare does not correct it yet and
    at the high magnification of an inspect the fake's astigmatism blur hides every edge."""
    brief = fake_brief(kind, scored)
    s = FakeSession(seed, challenge=brief["id"], budget=brief["budget"])
    x, y = s.truth["particle"]
    s.truth["particle"] = (round(x / 40e-6) * 40e-6 + 28e-6, round(y / 40e-6) * 40e-6 + 28e-6)
    # Dust: small bright specks on bare substrate (1-2 um across) that the task says to ignore.
    r = np.random.default_rng(1000 + seed)
    for _ in range(decoys):
        ex, ey = (r.integers(-14, 14, 2) * 40e-6 + 28e-6)
        if abs(ex - s.truth["particle"][0]) > 40e-6 or abs(ey - s.truth["particle"][1]) > 40e-6:
            s.extras.append((float(ex), float(ey), float(r.uniform(0.8e-6, 1.6e-6)), 0.95))
    if stigmated:
        s.c["stigX"], s.c["stigY"] = s.truth["stig"]
    return s, brief
