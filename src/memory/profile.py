"""User profile memory (AI-4c.3): durable per-user facts, distinct from the
conversation memory in ``graph.py``.

Conversation memory (the LangGraph checkpointer) is the message history of ONE
chat. A *profile* is the stable facts about a user — their monthly spend, credit
score, income — that should outlive any single conversation and be injected into
the agent's context each turn.

Two things are deliberately hardened here, because both the filename and the stored
values are ultimately user-influenced:

* **Path traversal** — the ``uid`` selects the on-disk filename, so it is validated
  against a strict allow-list pattern (and the resolved path is re-checked to stay
  inside the profile directory). A ``uid`` like ``"../../etc/foo"`` is rejected.
* **Prompt injection** — profile values are injected into the system prompt, so we
  persist only *validated, structured* fields (spend categories, a credit score, an
  income), never free-form user text. A bounded number can't carry instructions.

Reads fail safe: a missing, corrupt, or tampered profile is treated as empty rather
than raising, so a bad file can never take the agent down.
"""

from __future__ import annotations

import json
import pathlib
import re

from src.agent.tools._validation import validate_number
from src.agent.tools.rewards_calc import SPEND_CATEGORIES

PROFILE_DIR = pathlib.Path("data/profiles")

# A uid maps to exactly one filename; restrict it to characters that cannot form a
# path (no '/', '.', or separators), 1–64 chars. This is the primary traversal guard.
_UID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")

# Bounds mirror the tool validators (rewards_calc / eligibility) so a profile can
# never hold a value the tools would reject.
_MAX_MONTHLY_SPEND = 100_000_000  # ₹10cr/mo
_MAX_INCOME = 1_000_000_000  # ₹100cr/yr
_SCORE_MIN, _SCORE_MAX = 300, 900  # CIBIL range


def _path_for(uid: str) -> pathlib.Path:
    """Resolve the on-disk path for a uid, rejecting anything that isn't a plain
    allow-listed id. Defense in depth: also verify the resolved path's parent is the
    profile directory, so no traversal slips through even if the regex were loosened."""
    if not isinstance(uid, str) or not _UID_RE.match(uid):
        raise ValueError("invalid user id")
    path = PROFILE_DIR / f"{uid}.json"
    if path.resolve().parent != PROFILE_DIR.resolve():
        raise ValueError("invalid user id")
    return path


def _clean(data: dict) -> dict:
    """Validate an arbitrary dict into a clean profile: only the known fields, only
    in-range numbers, only allow-listed spend categories. Raises ``ValueError`` on
    any malformed value (callers that don't want to fail should catch it)."""
    if not isinstance(data, dict):
        raise ValueError("profile must be an object")
    clean: dict = {}

    spend_in = data.get("spend")
    if spend_in is not None:
        if not isinstance(spend_in, dict):
            raise ValueError("spend must be an object")
        spend: dict[str, float] = {}
        for category, amount in spend_in.items():
            if category not in SPEND_CATEGORIES:
                raise ValueError(f"unknown category {category!r}")
            spend[category] = validate_number(
                amount, f"spend[{category!r}]", lo=0, hi=_MAX_MONTHLY_SPEND
            )
        if spend:
            clean["spend"] = spend

    if "credit_score" in data:
        clean["credit_score"] = validate_number(
            data["credit_score"], "credit_score", lo=_SCORE_MIN, hi=_SCORE_MAX
        )
    if "annual_income" in data:
        clean["annual_income"] = validate_number(
            data["annual_income"], "annual_income", lo=0, hi=_MAX_INCOME
        )
    return clean


def load_profile(uid: str) -> dict:
    """Return the validated profile for ``uid``, or ``{}`` if there is none. Fail
    safe: a corrupt, tampered, or unreadable file is treated as an empty profile."""
    path = _path_for(uid)
    if not path.exists():
        return {}
    try:
        return _clean(json.loads(path.read_text()))
    except (ValueError, OSError, json.JSONDecodeError):
        return {}


def save_profile(uid: str, updates: dict) -> dict:
    """Validate ``updates`` and merge them into ``uid``'s stored profile, returning
    the merged result. Spend merges per-category; scalars overwrite. Writes
    atomically (temp file + replace) so a crash can't leave a half-written profile."""
    path = _path_for(uid)
    current = load_profile(uid)
    clean_updates = _clean(updates)

    merged = dict(current)
    if "spend" in clean_updates:
        spend = dict(current.get("spend", {}))
        spend.update(clean_updates["spend"])
        merged["spend"] = spend
    for key in ("credit_score", "annual_income"):
        if key in clean_updates:
            merged[key] = clean_updates[key]

    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(merged, indent=2))
    tmp.replace(path)
    return merged


def _fmt_rupees(amount: float) -> str:
    return f"Rs.{int(amount)}" if amount == int(amount) else f"Rs.{amount}"


def format_profile(profile: dict) -> str:
    """Render a profile as a short, bounded line for the system prompt. Returns ``""``
    for an empty profile. Only structured fields are rendered — no free-form text."""
    if not profile:
        return ""
    parts = []
    spend = profile.get("spend")
    if spend:
        items = ", ".join(f"{cat} {_fmt_rupees(amt)}/mo" for cat, amt in spend.items())
        parts.append(f"monthly spend — {items}")
    if "credit_score" in profile:
        parts.append(f"credit score {int(profile['credit_score'])}")
    if "annual_income" in profile:
        parts.append(f"annual income {_fmt_rupees(profile['annual_income'])}")
    if not parts:
        return ""
    return (
        "KNOWN USER PROFILE (remembered from earlier turns — use it to personalise, "
        "but confirm before relying on a figure the user hasn't just restated): "
        + "; ".join(parts)
        + "."
    )


# --- best-effort extraction (deterministic, API-free) ------------------------
# Merchants/keywords -> the tool's spend categories (mirrors the system prompt's map).
_KEYWORD_TO_CATEGORY = {
    "dining": "dining",
    "food": "dining",
    "swiggy": "dining",
    "zomato": "dining",
    "restaurant": "dining",
    "restaurants": "dining",
    "online": "online",
    "amazon": "online",
    "flipkart": "online",
    "shopping": "online",
    "bills": "bills",
    "bill": "bills",
    "utility": "bills",
    "utilities": "bills",
    "recharge": "bills",
    "recharges": "bills",
    "grocery": "grocery",
    "groceries": "grocery",
    "travel": "travel",
    "flight": "travel",
    "flights": "travel",
    "hotel": "travel",
    "hotels": "travel",
    "other": "other",
}
_MULTIPLIER = {
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "l": 100_000,
    "k": 1_000,
    "thousand": 1_000,
}

_SCORE_RE = re.compile(r"credit\s+score\s*(?:is|of|:|=)?\s*(\d{3})", re.I)
_INCOME_RE = re.compile(
    r"income\s*(?:is|of|:|=)?\s*(?:rs\.?|₹|inr)?\s*([\d,]+)\s*(lakh|lakhs|lac|l|k|thousand)?",
    re.I,
)
# "<amount>[/mo] on|for|in <keyword>"  e.g. "8000/mo on dining", "5000 on Amazon"
_SPEND_RE = re.compile(
    r"(?:rs\.?|₹)?\s*([\d,]+)\s*(?:/mo|/month|per month|a month|monthly|pm)?\s*"
    r"(?:on|for|in|at)\s+([a-z]+)",
    re.I,
)


def _to_int(digits: str) -> int:
    return int(digits.replace(",", ""))


def extract_profile_updates(text: str) -> dict:
    """Pull structured profile facts from a user message with regex. Best-effort by
    design: it only emits in-range values it is confident about, so the result is
    always a clean, directly-savable dict (possibly empty). Not exhaustive NL parsing."""
    if not isinstance(text, str) or not text:
        return {}
    updates: dict = {}

    m = _SCORE_RE.search(text)
    if m and _SCORE_MIN <= int(m.group(1)) <= _SCORE_MAX:
        updates["credit_score"] = int(m.group(1))

    m = _INCOME_RE.search(text)
    if m:
        income = _to_int(m.group(1)) * _MULTIPLIER.get((m.group(2) or "").lower(), 1)
        if 0 < income <= _MAX_INCOME:
            updates["annual_income"] = income

    spend: dict[str, float] = {}
    for amount_str, keyword in _SPEND_RE.findall(text):
        category = _KEYWORD_TO_CATEGORY.get(keyword.lower())
        if not category:
            continue
        amount = _to_int(amount_str)
        if 0 < amount <= _MAX_MONTHLY_SPEND:
            spend[category] = float(amount)
    if spend:
        updates["spend"] = spend

    return updates
