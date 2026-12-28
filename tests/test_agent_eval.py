"""Tests for the agent-eval scoring logic (AI-4c.4). No API — run() is not called;
only the pure score_case / to_markdown are exercised."""

from src.evaluation.agent_eval import CASES, score_case, to_markdown


def test_case_set_shape():
    # 10 cases split 4 / 3 / 3 across the three tools, as the eval design states.
    assert len(CASES) == 10
    by_type = {}
    for c in CASES:
        by_type.setdefault(c["type"], []).append(c)
    assert len(by_type["factual"]) == 4
    assert len(by_type["compute"]) == 3
    assert len(by_type["eligibility"]) == 3


def test_tool_ok_true_only_when_expected_tool_called():
    case = {"type": "compute", "tool": "rewards_value", "expect": None, "q": "x"}
    assert score_case(case, ["rewards_value"], "anything")["tool_ok"] is True
    assert score_case(case, ["card_search"], "anything")["tool_ok"] is False


def test_answer_ok_is_comma_insensitive():
    case = {"type": "factual", "tool": "card_search", "expect": "1000", "q": "x"}
    assert score_case(case, ["card_search"], "the fee is Rs.1,000")["answer_ok"] is True


def test_answer_ok_true_when_expect_is_none():
    case = {"type": "compute", "tool": "rewards_value", "expect": None, "q": "x"}
    assert score_case(case, [], "whatever the model said")["answer_ok"] is True


def test_answer_ok_false_when_expected_token_absent():
    case = {
        "type": "eligibility",
        "tool": "eligibility_check",
        "expect": "borderline",
        "q": "x",
    }
    assert (
        score_case(case, ["eligibility_check"], "you are likely")["answer_ok"] is False
    )


def test_to_markdown_has_table_and_summary():
    rows = [score_case(c, [c["tool"]], c["expect"] or "") for c in CASES]
    md = to_markdown(rows)
    assert "| # | Type | Query |" in md
    assert "Tool-routing accuracy: 100%" in md  # all routed correctly in this stub
