import json
from pathlib import Path

import pytest

from semhunt.brief import from_llm_json, llm_prompt, load, parse, required_pixel

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/requirements/2026-12-15/challenge-briefs"
CASES = {
    "cone-angle": ("measure", 0.10, "angle", "test area beside the metalens", "pillar sidewall"),
    "gap-particle": ("locate", 0.45e-6, None, "gap between the fingers", "particle smaller than"),
    "pad-crack": ("locate", 1.5e-6, None, "gold contact pad", "narrow crack"),
    "particle-find": ("locate", 2e-6, None, None, "large loose particle"),
    "particle-size": ("measure", 0.04, "diameter", None, "large loose particle"),
    "patch-etched": ("locate", 3e-6, None, "metalens", "film and the pillars are missing"),
    "patch-unetched": ("measure", 0.03, "side length", "metalens", "unetched square"),
    "track-crack": ("locate", 0.6e-6, None, "stepped window", "complete break"),
    "track-short": ("locate", 0.6e-6, None, "stepped window", "connects two neighbouring wires"),
}


@pytest.mark.parametrize("practice", [False, True])
@pytest.mark.parametrize("name", CASES)
def test_archived_brief(name, practice):
    challenge_id = ("try-" if practice else "") + f"hunt-{name}"
    path = ARCHIVE / f"{challenge_id}.json"
    data = json.loads(path.read_text())
    spec = load(path)
    kind, tolerance, quantity, region, target = CASES[name]
    locate = kind == "locate"
    assert spec.challenge_id == challenge_id
    assert spec.title == data["title"]
    assert (spec.answer_type, spec.tolerance, spec.quantity) == (kind, tolerance, quantity)
    assert spec.tolerance_unit == ("m" if locate else "relative")
    assert spec.answer_fields == (("x", "y") if locate else ("value",))
    assert spec.quantity_unit == (None if locate else "rad" if quantity == "angle" else "m")
    assert spec.min_target_px == (15 if locate else None)
    assert spec.requires_sharp == locate
    assert target in spec.target_description
    if region is None:
        assert spec.region_hint is None
    else:
        assert region in spec.region_hint
    assert spec.ignore == (["A surface scratch"] if name == "track-crack" else []) + [
        "dust", "other defects"
    ]
    fact = {
        "cone-angle": "0.6 µm tall",
        "gap-particle": "smaller than 1 µm",
        "patch-unetched": "flat film with no pillars",
    }.get(name)
    if fact:
        assert any(fact in line for line in spec.stated_facts)
    else:
        assert not spec.stated_facts
    assert spec.specimen == data["specimen"]
    assert spec.locked == data["locked"]
    assert spec.start_controls == data["start"]["controls"]
    assert spec.timing == "wall"
    assert spec.restart_allowed is practice
    assert spec.scored is not practice
    assert spec.budget == dict(zip(("time", "actions", "attempts", "dose"),
                                   (1200, 420, 3, None) if practice else (600, 150, 1, None)))
    assert tuple(spec.scoring[k] for k in ("base", "t_ref", "alarm_penalty", "attempt_penalty")) == (
        (1, 900, 0, 0) if practice else (1000, 900, 50, 100)
    )
    assert required_pixel(spec) == (tolerance / 2 if locate else None)


def test_unfamiliar_locate_nm():
    spec = parse({
        "id": "new",
        "brief": "Locate the center of a burr near the trench. The tolerance is 25 nm. Ignore bubbles.",
        "answer_format": {"type": "locate", "accepted_when": "at least 20 pixels and in focus"},
    })
    assert spec.target_description == "a burr near the trench"
    assert spec.region_hint == "the trench"
    assert spec.ignore == ["bubbles"]
    assert spec.tolerance == pytest.approx(25e-9)
    assert spec.tolerance_unit == "m"
    assert required_pixel(spec) == pytest.approx(12.5e-9)
    assert spec.min_target_px == 20 and spec.requires_sharp


def test_unfamiliar_pitch_mm():
    spec = parse({
        "brief": "Determine the pitch of the calibration grid. Search near the fiducial. "
                 "Nominal pitch is 0.25 mm. Relative tolerance: 2.5%.",
        "answer": "measure",
    })
    assert spec.target_description == "the calibration grid"
    assert spec.region_hint == "the fiducial"
    assert spec.quantity == "pitch" and spec.quantity_unit == "m"
    assert spec.tolerance == 0.025 and spec.tolerance_unit == "relative"
    assert spec.feature_size_m == pytest.approx(0.25e-3)
    assert required_pixel(spec) == pytest.approx(3.125e-6)


def test_align_limits():
    spec = parse({
        "brief": "Align the column.",
        "answer_format": {"type": "align", "limits": {"astig": 0.01}},
        "timing": "simulated",
    })
    assert spec.answer_type == "align"
    assert spec.align_limits == {"astig": 0.01}
    assert spec.timing == "simulated"
    assert spec.answer_fields == ()
    assert spec.tolerance is None and required_pixel(spec) is None


def test_llm_overlay_keeps_rules():
    brief = {
        "brief": "Measure the pitch. Maximum relative error is 3%.",
        "answer": "align",
        "answer_format": {"type": "measure", "fields": [{"name": "value", "unit": "m"}],
                          "tolerance": 0.08, "tolerance_unit": "relative"},
        "budget": {"time": 40, "actions": 10, "attempts": 1},
        "locked": ["autoFocus"],
    }
    assert brief["brief"] in llm_prompt(brief)
    hints = json.dumps({
        "answer_type": "locate", "tolerance": 1, "tolerance_unit": "m",
        "budget": {"actions": 99}, "locked": [], "quantity_unit": "rad",
        "target_description": "calibration ridges", "region_hint": "patterned strip",
        "ignore": ["shadows"], "stated_facts": ["The ridges are 10 nm tall."],
    })
    fence = chr(96) * 3
    spec = from_llm_json(brief, f"{fence}json\n{hints}\n{fence}")
    assert spec.answer_type == "measure"
    assert spec.answer_fields == ("value",)
    assert spec.tolerance == 0.08 and spec.tolerance_unit == "relative"
    assert spec.budget == brief["budget"] and spec.locked == brief["locked"]
    assert spec.quantity == "pitch" and spec.quantity_unit == "m"
    assert spec.target_description == "calibration ridges"
    assert spec.region_hint == "patterned strip"
    assert spec.ignore == ["shadows"]
    assert spec.stated_facts == ["The ridges are 10 nm tall."]


@pytest.mark.parametrize("bad", ["{oops", "null", "[]", '{"ignore":[4],"region_hint":true}'])
def test_bad_llm_json(bad):
    brief = {"brief": "Find a burr. Ignore dust.", "answer": "locate"}
    assert from_llm_json(brief, bad) == parse(brief)
