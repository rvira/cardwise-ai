"""Shared, hardened parsing for the calculator tools' untrusted JSON input.

Both ``rewards_value`` and ``eligibility_check`` take a single JSON string produced
by the LLM — hence untrusted. The defensive spine (length cap, parse-only, object
check, and per-number bool/finite/range validation) was copy-pasted in both tools;
in a financial assistant that check is exactly the code that must live in ONE place,
so hardening it later can't miss a copy.

Helpers raise ``ValueError`` with a client-safe message (no stack trace, no provider
internals); callers turn that into a model-readable ``{"error": ...}`` so the agent
can re-ask the user instead of crashing.
"""

from __future__ import annotations

import json


def parse_json_object(raw: str, *, max_len: int) -> dict:
    """Parse an untrusted JSON string into a dict: string-type check, length cap
    (DoS guard), JSON-only parse (never eval'd), and an object-shape check. Emptiness
    and required keys are the caller's concern — they differ per tool."""
    if not isinstance(raw, str):
        raise ValueError("input must be a JSON string")
    if len(raw) > max_len:
        raise ValueError("input is too long")
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        raise ValueError("input must be valid JSON")
    if not isinstance(parsed, dict):
        raise ValueError("input must be a JSON object")
    return parsed


def validate_number(value, name: str, *, lo: float, hi: float) -> float:
    """Validate one untrusted numeric field and coerce to float. Rejects bools (an
    int subclass — True/False must not pose as numbers), non-finite NaN/Infinity
    (``json.loads`` accepts them by default), and out-of-[lo, hi]-range values.
    ``name`` is embedded in the error message, so pass a caller-meaningful label."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if value != value or value in (float("inf"), float("-inf")):  # NaN/Infinity
        raise ValueError(f"{name} must be finite")
    if not (lo <= value <= hi):
        raise ValueError(f"{name} is out of range")
    return float(value)
