"""Tests for user profile memory (AI-4c.3). No API, no LLM.

PROFILE_DIR is monkeypatched to a tmp_path so tests never touch the real
data/profiles directory. Covers the store round-trip and merge, the path-traversal
guard, fail-safe reads, field validation, and the deterministic extractor.
"""

import json

import pytest

from src.memory import profile as P


@pytest.fixture(autouse=True)
def _tmp_profile_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(P, "PROFILE_DIR", tmp_path)
    return tmp_path


# --- store round-trip and merge ---------------------------------------------


def test_load_missing_profile_is_empty():
    assert P.load_profile("nobody") == {}


def test_save_then_load_roundtrip():
    P.save_profile("u1", {"credit_score": 720, "annual_income": 600000})
    assert P.load_profile("u1") == {"credit_score": 720, "annual_income": 600000}


def test_spend_merges_per_category_scalars_overwrite():
    P.save_profile("u1", {"spend": {"dining": 8000}, "credit_score": 700})
    merged = P.save_profile("u1", {"spend": {"online": 5000}, "credit_score": 750})
    assert merged["spend"] == {"dining": 8000, "online": 5000}  # merged, not replaced
    assert merged["credit_score"] == 750  # scalar overwritten
    assert P.load_profile("u1")["spend"] == {"dining": 8000, "online": 5000}


# --- security: path traversal ------------------------------------------------


@pytest.mark.parametrize(
    "bad_uid", ["../etc", "a/b", "..", "", "with space", "dot.name", "x" * 65]
)
def test_path_traversal_and_bad_uids_are_rejected(bad_uid):
    with pytest.raises(ValueError):
        P.load_profile(bad_uid)
    with pytest.raises(ValueError):
        P.save_profile(bad_uid, {"credit_score": 700})


# --- fail-safe reads ---------------------------------------------------------


def test_corrupt_file_reads_as_empty(_tmp_profile_dir):
    (_tmp_profile_dir / "u1.json").write_text("{ not json")
    assert P.load_profile("u1") == {}


def test_out_of_spec_stored_value_reads_as_empty(_tmp_profile_dir):
    # A tampered file with an out-of-range score is treated as no profile, not raised.
    (_tmp_profile_dir / "u1.json").write_text(json.dumps({"credit_score": 9999}))
    assert P.load_profile("u1") == {}


# --- field validation --------------------------------------------------------


def test_unknown_category_is_rejected_on_save():
    with pytest.raises(ValueError):
        P.save_profile("u1", {"spend": {"crypto": 5000}})


def test_out_of_range_number_is_rejected_on_save():
    with pytest.raises(ValueError):
        P.save_profile("u1", {"credit_score": 100})  # below CIBIL floor


# --- prompt rendering --------------------------------------------------------


def test_format_profile_is_empty_for_empty_profile():
    assert P.format_profile({}) == ""


def test_format_profile_renders_bounded_fields():
    line = P.format_profile(
        {"spend": {"dining": 8000}, "credit_score": 720, "annual_income": 600000}
    )
    assert "KNOWN USER PROFILE" in line
    assert "dining Rs.8000/mo" in line
    assert "720" in line and "Rs.600000" in line


# --- deterministic extraction ------------------------------------------------


def test_extract_score_income_and_spend():
    text = (
        "My credit score is 720, annual income 6 lakh, and I spend 8000 on dining "
        "and 5000 on Amazon."
    )
    updates = P.extract_profile_updates(text)
    assert updates["credit_score"] == 720
    assert updates["annual_income"] == 600000  # 6 lakh
    assert updates["spend"] == {"dining": 8000.0, "online": 5000.0}  # amazon -> online


def test_extract_income_shorthand_k():
    assert P.extract_profile_updates("income 50k")["annual_income"] == 50000


def test_extract_returns_empty_when_no_facts():
    assert P.extract_profile_updates("which card is best for me?") == {}


def test_extract_ignores_out_of_range_score():
    # A 3-digit "score" outside CIBIL range must not be captured.
    assert "credit_score" not in P.extract_profile_updates("credit score is 999")
