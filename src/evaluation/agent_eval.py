"""Agent-level evaluation (AI-4c.4).

The gold-set eval in ``eval.py`` measures the *retriever*. This measures the
*agent's decision layer*: given a question, did it (a) route to the right tool, and
(b) produce a sane final answer? A perfect retriever behind a wrong tool choice
still fails the user, so the decision layer is worth measuring on its own.

Two columns per case:
  * ``tool_ok``   — the expected tool was actually called (the primary metric; it is
    fully deterministic given the trace).
  * ``answer_ok`` — a lightweight sanity check on the final answer. To avoid fragile
    checks, the expected string is chosen to be robust: for factual cases it is the
    card the answer must be about; for compute/eligibility cases it is a value the
    *deterministic* tool itself produces (the winning card, or the verdict word).

Running this hits the live model, so it spends API quota — run it yourself:

    PYTHONPATH=. .venv/bin/python -m src.evaluation.agent_eval
"""

from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()  # pick up GOOGLE_API_KEY from .env before the model is built

from langchain_core.messages import HumanMessage

# 10 cases: 4 factual (card_search), 3 compute (rewards_value), 3 eligibility
# (eligibility_check). ``expect`` is matched case-insensitively with commas stripped;
# None means "no answer-content assertion, only routing".
CASES = [
    # --- factual: card_search -------------------------------------------------
    {
        "type": "factual",
        "tool": "card_search",
        "expect": "Millennia",
        "q": "What is the annual fee on the HDFC Millennia?",
    },
    {
        "type": "factual",
        "tool": "card_search",
        "expect": "Axis",
        "q": "Does the Axis ACE cap its cashback, and at how much?",
    },
    {
        "type": "factual",
        "tool": "card_search",
        "expect": "SimplyCLICK",
        "q": "What cashback rate does the SBI SimplyCLICK give on online spends?",
    },
    {
        "type": "factual",
        "tool": "card_search",
        "expect": "Millennia",
        "q": "What are the reward-point exclusions on the HDFC Millennia?",
    },
    # --- compute: rewards_value ----------------------------------------------
    {
        "type": "compute",
        "tool": "rewards_value",
        "expect": "Millennia",
        "q": "I spend 10000 a month on dining — which card is best for me?",
    },
    {
        "type": "compute",
        "tool": "rewards_value",
        "expect": "Axis",
        "q": "I spend 8000 on bills and 2000 on dining monthly — which card nets more?",
    },
    {
        "type": "compute",
        "tool": "rewards_value",
        "expect": None,
        "q": "I spend 3000 a month on travel — which card nets me the most?",
    },
    # --- eligibility: eligibility_check --------------------------------------
    {
        "type": "eligibility",
        "tool": "eligibility_check",
        "expect": "likely",
        "q": "My credit score is 780 and income is 8 lakh — can I get the SBI SimplyCLICK?",
    },
    {
        "type": "eligibility",
        "tool": "eligibility_check",
        "expect": "borderline",
        "q": "Credit score 705, income 5.5 lakh — am I eligible for the SBI SimplyCLICK?",
    },
    {
        "type": "eligibility",
        "tool": "eligibility_check",
        "expect": "unlikely",
        "q": "Credit score 690, income 6 lakh — will I qualify for the HDFC Millennia?",
    },
]


def _norm(text: str) -> str:
    """Lowercase and strip commas so '1,000' and '1000' compare equal."""
    return (text or "").lower().replace(",", "")


def score_case(case: dict, called_tools: list, answer: str) -> dict:
    """Score one case from its trace — pure, no API, so it is unit-testable.
    ``called_tools`` is the list of tool names invoked; ``answer`` the final text."""
    expect = case.get("expect")
    tool_ok = case["tool"] in called_tools
    answer_ok = expect is None or _norm(expect) in _norm(answer)
    return {
        "type": case["type"],
        "query": case["q"],
        "expected_tool": case["tool"],
        "called": called_tools,
        "tool_ok": tool_ok,
        "answer_ok": answer_ok,
    }


def _tools_called(messages) -> list:
    return [
        tc["name"] for m in messages for tc in (getattr(m, "tool_calls", None) or [])
    ]


def run() -> list:
    """Invoke the agent on every case and score it. Spends API quota."""
    from src.agent.graph import app, message_text

    rows = []
    for i, case in enumerate(CASES):
        config = {"configurable": {"thread_id": f"agent-eval-{i}"}}
        result = app.invoke(
            {"messages": [HumanMessage(content=case["q"])], "steps": 0}, config
        )
        called = _tools_called(result["messages"])
        answer = message_text(result["messages"][-1])
        rows.append(score_case(case, called, answer))
    return rows


def to_markdown(rows: list) -> str:
    """Render the scored rows as a README-ready markdown table + accuracy summary."""
    tool_acc = sum(r["tool_ok"] for r in rows) / len(rows)
    ans_acc = sum(r["answer_ok"] for r in rows) / len(rows)
    lines = [
        "| # | Type | Query | Expected tool | Routed? | Answer OK? |",
        "|---|---|---|---|:--:|:--:|",
    ]
    for i, r in enumerate(rows, 1):
        q = r["query"] if len(r["query"]) <= 60 else r["query"][:57] + "…"
        lines.append(
            f"| {i} | {r['type']} | {q} | `{r['expected_tool']}` | "
            f"{'Correct' if r['tool_ok'] else 'InCorrect'} | {'Correct' if r['answer_ok'] else 'InCorrect'} |"
        )
    lines.append("")
    lines.append(
        f"**Tool-routing accuracy: {tool_acc:.0%} ({sum(r['tool_ok'] for r in rows)}"
        f"/{len(rows)})  ·  Answer check: {ans_acc:.0%} "
        f"({sum(r['answer_ok'] for r in rows)}/{len(rows)})**"
    )
    return "\n".join(lines)


def main():
    rows = run()
    print(to_markdown(rows))
    # A per-row detail line for any miss, to make debugging a failure easy.
    for i, r in enumerate(rows, 1):
        if not (r["tool_ok"] and r["answer_ok"]):
            print(
                f"\n[miss #{i}] {r['query']}\n  expected_tool={r['expected_tool']} "
                f"called={r['called']} tool_ok={r['tool_ok']} answer_ok={r['answer_ok']}"
            )


if __name__ == "__main__":
    main()
