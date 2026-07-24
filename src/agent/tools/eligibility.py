"""Tool #3 — the eligibility estimator (AI-4c.1). A deterministic heuristic, not a
decision: the LLM decides *when* to check eligibility (from the docstring); this
function decides the estimate — reproducibly, and unit-tested with zero API cost.

It is explicitly an *estimator*: real issuers weigh many factors we don't model, so
the output carries a disclaimer. Saying that plainly is the responsible-AI point —
we never imply an approval guarantee.

The single input (`profile_json`) is LLM-produced, hence untrusted: length-capped,
parsed as JSON only (never eval'd), and every field range-checked. Anything
malformed is returned as a model-readable ``{"error": ...}`` rather than raised, so
the agent can re-ask the user instead of crashing. (Same contract as rewards_value.)
"""

from __future__ import annotations

import json

from langchain_core.tools import tool

from src.agent.tools._validation import parse_json_object, validate_number
from src.cards import CARD_REQS  # canonical catalog (see src/cards.py)

# CIBIL scores run 300–900; reject anything outside that as malformed input.
_SCORE_MIN, _SCORE_MAX = 300, 900
_MAX_INPUT_LEN = 2000  # cap the untrusted JSON string (DoS guard)
_MAX_INCOME = 1_000_000_000  # ₹100cr/yr — reject absurd values, keep it finite
_LIKELY_SCORE_MARGIN = 30  # comfortable cushion above the floor -> "likely"
_LIKELY_INCOME_FACTOR = 1.2  # 20% above the income floor -> "likely"


def _parse_profile(profile_json: str) -> dict:
    """Validate the LLM-supplied JSON into a clean {credit_score, annual_income}.
    Raises ValueError with a client-safe message on any problem (no stack trace)."""
    raw = parse_json_object(profile_json, max_len=_MAX_INPUT_LEN)

    def _require(key, lo, hi):
        if key not in raw:
            raise ValueError(f"profile must include {key!r}")
        return validate_number(raw[key], repr(key), lo=lo, hi=hi)

    return {
        "credit_score": _require("credit_score", _SCORE_MIN, _SCORE_MAX),
        "annual_income": _require("annual_income", 0, _MAX_INCOME),
    }


def _estimate(profile: dict, req: dict) -> str:
    """Three-tier honest heuristic. Income is a hard floor (guide's bug: it wasn't)."""
    score, income = profile["credit_score"], profile["annual_income"]
    if score < req["min_score"] or income < req["min_income"]:
        return "unlikely"
    if (
        score >= req["min_score"] + _LIKELY_SCORE_MARGIN
        and income >= req["min_income"] * _LIKELY_INCOME_FACTOR
    ):
        return "likely"
    return "borderline"


@tool
def eligibility_check(profile_json: str) -> str:
    """Estimate approval likelihood for each card given a user's credit profile.

    Use this ONLY when the user asks about approval odds or eligibility ("can I get
    approved?", "will I qualify for HDFC Millennia?", "am I eligible?"). Do NOT use it
    for fee, rate, or rewards questions — use card_search or rewards_value for those.

    Input: a JSON object with the user's credit profile, e.g.
    {"credit_score": 720, "annual_income": 600000}. annual_income is in rupees/year.
    Returns each card rated likely / borderline / unlikely, plus a disclaimer.
    """
    try:
        profile = _parse_profile(profile_json)
    except ValueError as err:
        return json.dumps({"error": str(err)})  # model-readable, agent can re-ask

    out = {req["name"]: _estimate(profile, req) for req in CARD_REQS.values()}
    return json.dumps(
        {
            "estimates": out,
            "disclaimer": (
                "Heuristic estimate only — real issuers weigh income stability, "
                "existing debt, credit history and more. Not an approval."
            ),
        },
        indent=2,
    )
