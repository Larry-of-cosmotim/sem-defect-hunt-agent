"""No local weights or practice data needed."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

path = Path(__file__).resolve().parents[1] / "scripts/dev/dino_gap_review.py"
spec = importlib.util.spec_from_file_location("dino_gap_review", path)
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def test_other_run_controls_only():
    rows = [("a", "control", 8), ("a", "likely", 6), ("b", "control", 5),
            ("b", "planted", 99), ("b", "likely", 8)]
    assert [hit for _, _, hit in review.evaluate(rows)] == [True, True, False, True, False]


def test_uniform_and_anomalous_patches(monkeypatch):
    f = np.zeros((12, 32, 2))
    f[:, :, 0] = 1
    monkeypatch.setattr(review.embed, "patch_features", lambda img, scale: f)
    crop = np.zeros((48, 128))
    assert review.review(crop) == 0
    f[5:7, 15:17] = [0, 1]
    assert review.review(crop) > 0
    with pytest.raises(ValueError):
        review.review(crop[:, :-1])


def test_planted_particle():
    crop = np.zeros((48, 128))
    crop[:12] = 100
    crop[-12:] = 100
    change = review.planted(crop) - crop
    assert change[24, 64] == change.max() == 20
    assert crop[24, 64] == 0


@pytest.mark.parametrize("z, confirmed, expected", [
    (-6, False, True), (6, False, True), (-5, True, False),
    (4.49, True, False), (4.5, True, True), (5.99, False, False),
])
def test_bright_rescue_only(z, confirmed, expected):
    assert review.combined(z, confirmed) == expected


def test_line_at_requires_valid_centre(monkeypatch):
    rows = [(2, [True, False], [-5, 9], None)]
    monkeypatch.setattr(review.regions, "gap_lines", lambda *_: rows)
    assert review.line_at(None, 1, 2, 0) == -5
    assert review.line_at(None, 1, 2, 1) == 0
    assert review.line_at(None, 1, 3, 0) == 0
