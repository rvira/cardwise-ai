"""Single source of truth for the three catalogued cards.

Card facts used to be duplicated across three modules — the ingestion catalog
(``src/ingestion/loader.py``), the rewards calculator (``rewards_calc.py``) and the
eligibility estimator (``eligibility.py``) — each keeping its own copy of the
display name and annual fee. That drift is a real risk in a financial assistant:
the Axis ACE ``monthly_cap`` fix, for instance, had to be kept in sync by hand.

This module holds the canonical ``CARD_CATALOG`` (every field, keyed by ``card_id``)
and derives the exact shapes the existing consumers expect, so each module now
imports its view from here instead of hardcoding its own.

Values are illustrative demo figures that mirror each card's positioning
(entry -> premium); rates/fees are NOT lifted verbatim from issuer T&Cs and the
eligibility thresholds are heuristic, not approval criteria.
"""

from __future__ import annotations

# Canonical registry. Keyed by ``card_id``; every card-related constant lives here.
#   pdf/issuer/card_type  -> ingestion catalog
#   rates/annual_fee/monthly_cap -> rewards calculator
#     * Axis ACE caps its 4%/5% accelerated categories (Swiggy/Zomato/Ola +
#       utility/recharge bills) at Rs.500/month combined; modeled as an overall
#       monthly reward cap so the tool agrees with the source docs.
#     * HDFC Millennia caps cashback at Rs.1000/month.
#   min_score/min_income -> eligibility estimator (min_income is ANNUAL, in rupees)
CARD_CATALOG = {
    "sbi_simplyclick": {
        "card_id": "sbi_simplyclick",
        "name": "SBI SimplyCLICK",
        "issuer": "SBI Card",
        "card_type": "online-shopping",
        "pdf": "data/raw/sbi_simplyclick.pdf",
        "annual_fee": 499,
        "monthly_cap": None,
        "rates": {
            "online": 0.025,
            "dining": 0.025,
            "grocery": 0.01,
            "bills": 0.01,
            "travel": 0.01,
            "other": 0.01,
        },
        "min_score": 700,
        "min_income": 300000,
    },
    "axis_ace": {
        "card_id": "axis_ace",
        "name": "Axis ACE",
        "issuer": "Axis Bank",
        "card_type": "cashback",
        "pdf": "data/raw/axis_ace.pdf",
        "annual_fee": 499,
        "monthly_cap": 500,
        "rates": {
            "bills": 0.05,
            "dining": 0.04,
            "online": 0.015,
            "grocery": 0.015,
            "travel": 0.01,
            "other": 0.015,
        },
        "min_score": 720,
        "min_income": 400000,
    },
    "hdfc_millennia": {
        "card_id": "hdfc_millennia",
        "name": "HDFC Millennia",
        "issuer": "HDFC Bank",
        "card_type": "cashback",
        "pdf": "data/raw/hdfc_millennia.pdf",
        "annual_fee": 1000,
        "monthly_cap": 1000,
        "rates": {
            "online": 0.05,
            "dining": 0.05,
            "grocery": 0.01,
            "bills": 0.01,
            "travel": 0.01,
            "other": 0.01,
        },
        "min_score": 730,
        "min_income": 500000,
    },
}

# --- Derived views (exact shapes the existing consumers expect) ---------------

# Ingestion catalog: a list of PDF-loading entries (note the ``card_name`` key).
CARDS = [
    {
        "pdf": c["pdf"],
        "card_name": c["name"],
        "card_id": c["card_id"],
        "issuer": c["issuer"],
        "card_type": c["card_type"],
        "annual_fee": c["annual_fee"],
    }
    for c in CARD_CATALOG.values()
]

# Rewards calculator: keyed by card_id -> {name, rates, annual_fee, monthly_cap}.
CARD_RATES = {
    cid: {
        "name": c["name"],
        "rates": c["rates"],
        "annual_fee": c["annual_fee"],
        "monthly_cap": c["monthly_cap"],
    }
    for cid, c in CARD_CATALOG.items()
}

# Eligibility estimator: keyed by card_id -> {name, min_score, min_income}.
CARD_REQS = {
    cid: {
        "name": c["name"],
        "min_score": c["min_score"],
        "min_income": c["min_income"],
    }
    for cid, c in CARD_CATALOG.items()
}
