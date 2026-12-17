"""Slow tests are skipped by default so the everyday run stays near 20 s.

Quick run:  HF_HUB_OFFLINE=1 uv run --extra vision pytest -q
Full run:   HF_HUB_OFFLINE=1 uv run --extra vision pytest -q -m "slow or not slow"   (about 2 min; run before a commit
            that touches the agent tools, the scout or the pilot)
"""
import pytest

SLOW_FILES = {"test_agent.py", "test_replay.py"}          # each test runs a full prepare or replays a real survey
SLOW_TESTS = {"test_pure_noise_gives_an_empty_map", "test_real_and_synthetic_dino"}


def pytest_collection_modifyitems(items):
    for item in items:
        if item.path.name in SLOW_FILES or item.originalname in SLOW_TESTS:
            item.add_marker(pytest.mark.slow)


# The published copy has neither the organisers' task descriptions (briefs/, get them with `semhunt briefs`) nor the recorded runs.
def _without_recordings(outcome):
    import pathlib

    exc = outcome.excinfo[1] if outcome.excinfo else None
    root = pathlib.Path(__file__).resolve().parents[1]
    if isinstance(exc, FileNotFoundError) and any(
            f"{d}/" in str(exc.filename) and not (root / d).exists() for d in ("briefs", "runs", "docs/requirements")):
        outcome.force_exception(pytest.skip.Exception(f"needs {exc.filename}"))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_setup(item):
    _without_recordings((yield))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    _without_recordings((yield))
