"""Tests for the eligibility estimator (AI-4c.1).

Pure heuristic, no API and no LLM — same rationale as the rewards calculator: the
estimate must be reproducible and its untrusted-input validation must be provable.
Thresholds come from the canonical catalog (src/cards.py), so we assert against that
rather than hardcoding numbers a catalog change would silently drift from.
"""

import json

from src.agent.tools.eligibility import (
    _estimate,
    _parse_profile,
    eligibility_check,
)
from src.cards import CARD_REQS

_SBI = CARD_REQS["sbi_simplyclick"]  # min_score 700, min_income 300000


def _call(profile: dict) -> dict:
    """Invoke the @tool with a dict of args (StructuredTool interface)."""
    return json.loads(eligibility_check.invoke({"profile_json": json.dumps(profile)}))


def _raw(raw_json: str) -> dict:
    """Invoke with a raw (possibly malformed) JSON string."""
    return json.loads(eligibility_check.invoke({"profile_json": raw_json}))


# --- happy path: the three tiers ---------------------------------------------


def test_returns_every_card_plus_disclaimer():
    result = _call({"credit_score": 720, "annual_income": 600000})
    assert set(result["estimates"]) == {req["name"] for req in CARD_REQS.values()}
    assert result["disclaimer"]  # the responsible-AI caveat is always present
    assert "Not an approval" in result["disclaimer"]


def test_comfortable_profile_is_likely():
    # Well above SBI's floor on both axes (score +30, income *1.2) -> likely.
    result = _call({"credit_score": 800, "annual_income": 900000})
    assert result["estimates"][_SBI["name"]] == "likely"


def test_just_meets_floor_is_borderline():
    # Exactly at SBI's floor on both -> meets the hard floor but lacks the cushion.
    result = _call(
        {"credit_score": _SBI["min_score"], "annual_income": _SBI["min_income"]}
    )
    assert result["estimates"][_SBI["name"]] == "borderline"


def test_below_score_floor_is_unlikely():
    result = _call({"credit_score": _SBI["min_score"] - 1, "annual_income": 900000})
    assert result["estimates"][_SBI["name"]] == "unlikely"


def test_income_is_a_hard_floor_even_with_a_great_score():
    # The guide's bug: a top score with sub-floor income must NOT be "borderline".
    result = _call({"credit_score": 850, "annual_income": _SBI["min_income"] - 1})
    assert result["estimates"][_SBI["name"]] == "unlikely"


# --- untrusted-input validation (fail closed) --------------------------------


def test_malformed_json_is_rejected():
    assert "error" in _raw("{not json")


def test_non_object_is_rejected():
    assert "error" in _raw("[720, 600000]")


def test_missing_field_is_rejected():
    assert "error" in _call({"credit_score": 720})  # no annual_income


def test_non_numeric_field_is_rejected():
    assert "error" in _call({"credit_score": "high", "annual_income": 600000})


def test_boolean_field_is_rejected():
    # bool is an int subclass — must not sneak through as a number.
    assert "error" in _call({"credit_score": True, "annual_income": 600000})


def test_non_finite_field_is_rejected():
    # json.loads accepts NaN/Infinity by default; the guard must reject them.
    assert "error" in _raw('{"credit_score": NaN, "annual_income": 600000}')


def test_score_out_of_cibil_range_is_rejected():
    assert "error" in _call({"credit_score": 950, "annual_income": 600000})
    assert "error" in _call({"credit_score": 100, "annual_income": 600000})


def test_negative_income_is_rejected():
    assert "error" in _call({"credit_score": 720, "annual_income": -1})


def test_oversized_input_is_rejected():
    payload = json.dumps({"credit_score": 720, "annual_income": 600000})
    assert "error" in _raw(payload + " " * 5000)


# --- helper unit tests -------------------------------------------------------


def test_parse_profile_coerces_to_float():
    parsed = _parse_profile('{"credit_score": 720, "annual_income": 600000}')
    assert parsed == {"credit_score": 720.0, "annual_income": 600000.0}
    assert isinstance(parsed["credit_score"], float)


def test_estimate_is_pure_and_deterministic():
    profile = {"credit_score": 800.0, "annual_income": 900000.0}
    assert _estimate(profile, _SBI) == _estimate(profile, _SBI) == "likely"
