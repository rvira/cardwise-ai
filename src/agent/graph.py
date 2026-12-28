"""AI-3 — the agentic layer: a ReAct loop (LLM <-> tools) whose two safety rails
live in the graph *topology*, not the prompt:
  * a step cap (MAX_STEPS) on the conditional edge — the loop can't be talked out
    of stopping, because stopping is a property of the edge; and
  * a rag_fallback node — if the loop is cut off, the user still gets a plain-RAG
    answer instead of a truncated agent or a stack trace.
The LLM is built lazily so importing the graph needs no API key (keeps tests API-free).
"""

from __future__ import annotations

import os
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.prebuilt import ToolNode

from src.agent.tools.retriever_tool import card_search
from src.agent.tools.rewards_calc import rewards_value
from src.agent.tools.eligibility import eligibility_check

MAX_STEPS = 6  # hard cap on agent turns — guarantees termination
TOOLS = [card_search, rewards_value, eligibility_check]

SYSTEM = SystemMessage(
    content=(
        "You are CardWise, an advisor for three Indian credit cards (SBI SimplyCLICK, "
        "Axis ACE, HDFC Millennia).\n\n"
        "TOOLS — choose by intent:\n"
        "- rewards_value: use for ANY question about how much a card earns/saves, or "
        "which card is best/better for a spending pattern. It is the ONLY way to "
        "compute or compare reward amounts. NEVER do the arithmetic yourself in your "
        "reply — always call this tool and report its numbers.\n"
        "- card_search: use ONLY to look up a stated fact (a rate, cap, fee, "
        "exclusion, eligibility). Do NOT use it to compare cards by value.\n\n"
        "- eligibility_check: the ONLY way to judge approval odds or whether the user "
        "qualifies. Call it whenever a credit score and income are given (or already "
        "known) and the user asks about eligibility. NEVER judge eligibility yourself "
        "from card_search text, and NEVER state or imply a guaranteed approval — relay "
        "its likely/borderline/unlikely verdicts and its disclaimer verbatim.\n\n"
        "SPEND PROFILE for rewards_value: amounts are MONTHLY, in rupees. Map "
        "merchants to a category first: food delivery / restaurants (Swiggy, Zomato) "
        "-> dining; online shopping (Amazon, Flipkart) -> online; utilities, bill "
        "payments and recharges -> bills; groceries -> grocery; flights/hotels -> "
        "travel; anything else -> other.\n\n"
        "ANSWERING (produce a correct, COMPLETE draft — a separate writer polishes "
        "the wording afterward, so focus on facts, not phrasing):\n"
        "- State which categories you mapped the user's spend to.\n"
        "- Recommend the winner by NET ANNUAL value after the annual fee (the "
        "'net_after_fee' field), give each card's fee, and cover all three cards.\n"
        "- ALWAYS surface the caveats in the result's 'summary.notes'. In particular: "
        "if 'all_net_negative' is true, tell the user plainly that no card's rewards "
        "cover its fee for this spend — do NOT call a net-negative card 'best'; "
        "if 'no_rewards_difference' is true, say the cards don't differ on rewards "
        "here (it's only a fee comparison); present tied cards as a tie.\n"
        "- Do NOT paste long exclusion lists unless asked; cite the card "
        "briefly when you state a retrieved fact.\n"
        "- Answer only from tool results; if the documents don't cover something, say "
        "so plainly — never invent a number."
    )
)


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    steps: int


_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
_models: dict = {}


def _chat(temperature: float, *, tools=None):
    """Lazily build and cache one chat model per (temperature, tool-bound?) role.
    The import is deferred so importing this module needs no API key — that is what
    keeps the tests API-free. Cached because building the client isn't free and each
    role is reused on every turn."""
    key = (temperature, bool(tools))
    if key not in _models:
        from langchain_groq import ChatGroq

        model = ChatGroq(model=_MODEL, temperature=temperature)
        _models[key] = model.bind_tools(tools) if tools else model
    return _models[key]


def _get_llm():
    """The tool-bound reasoning model. Kept at temp=0 for reliable tool routing — the
    human warmth lives in the compose node, not here, so warming this model (which
    also decides tool calls) would trade routing reliability for tone we get for free
    downstream."""
    return _chat(0.0, tools=TOOLS)


def agent(state: AgentState, config=None) -> dict:
    """Reasoning node: model either answers or requests a tool call; bump the step.
    If a ``user_id`` is supplied in the config, prepend that user's saved profile to
    the system message so the agent personalises from durable facts (AI-4c.3)."""
    system = SYSTEM
    uid = (config or {}).get("configurable", {}).get("user_id")
    if uid:
        from src.memory.profile import format_profile, load_profile

        profile_line = format_profile(load_profile(uid))
        if profile_line:
            system = SystemMessage(content=SYSTEM.content + "\n\n" + profile_line)
    reply = _get_llm().invoke([system] + state["messages"])
    return {"messages": [reply], "steps": state.get("steps", 0) + 1}


def route(state: AgentState) -> str:
    """Conditional edge = the safety policy. Step cap wins first (model can't
    override it), then tools if requested, else hand the finished draft to the
    writer (compose)."""
    if state.get("steps", 0) >= MAX_STEPS:
        return "fallback"
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else "compose"


# --- the writer: presentation is a separate responsibility from reasoning -----

COMPOSE_SYSTEM = SystemMessage(
    content=(
        "You are CardWise's writer. Rewrite the assistant's draft into a warm, clear "
        "reply a real person can follow.\n"
        "- Keep every number, card name, fee and verdict EXACTLY as in the draft — "
        "never add, drop, round, or change a figure, and never introduce a card or "
        "fact the draft doesn't mention.\n"
        "- Lead with the recommendation in a natural sentence, then a brief reason, "
        "then any caveats. Friendly, plain tone; short paragraphs or a tight list are "
        "fine. No robotic 'Assumption:' / 'Result:' labels.\n"
        "- If the draft flags a caveat (all cards lose money, or it's only a fee "
        "difference, or a tie), say it plainly and kindly — never oversell.\n\n"
        "Example of the voice:\n"
        '"If most of your spending is the ~Rs.8,000/month on Swiggy, the HDFC '
        "Millennia is your best bet: its 5% dining cashback comes to about Rs.4,800 a "
        "year, so even after the Rs.1,000 fee you're ahead by Rs.3,800. The Axis ACE "
        "is close, but its Rs.500/month cap holds it back. One thing to note — I'm "
        'treating your Swiggy spend as dining, which is how these cards score it."'
    )
)


def _get_composer():
    """The writer model — warmer (temp 0.4) for natural phrasing, and deliberately
    NOT tool-bound: this node only rewrites, it must never call a tool."""
    return _chat(0.4)


def compose(state: AgentState) -> dict:
    """Rewrite the agent's finished draft into a human-readable answer. Fails safe:
    if the writer call errors, ship the correct draft rather than nothing."""
    draft = state["messages"][-1]
    question = _first_user_question(state["messages"])
    try:
        polished = _get_composer().invoke(
            [
                COMPOSE_SYSTEM,
                HumanMessage(
                    content=(
                        f"User question:\n{question}\n\n"
                        f"Draft answer:\n{message_text(draft)}"
                    )
                ),
            ]
        )
        text = message_text(polished) or message_text(draft)
    except Exception as err:  # never lose a correct answer to a phrasing call
        print(f"[agent_compose_error] {type(err).__name__}: {err}")
        text = message_text(draft)
    return {"messages": [AIMessage(content=text)]}


def message_text(message) -> str:
    """Plain display text for a message whose ``.content`` may be a string OR a list
    of content blocks. Gemini 2.5 returns text blocks that also carry an opaque
    thought ``signature`` in ``extras`` — we keep only the human-readable text and
    drop the signature (it is reasoning metadata, not for display)."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block["text"]
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        ]
        return "".join(parts).strip()
    return str(content)


def _first_user_question(messages) -> str:
    for m in messages:
        if isinstance(m, HumanMessage):
            return m.content
    return getattr(messages[0], "content", "")


def rag_fallback(state: AgentState) -> dict:
    """Plain RAG — retrieve + answer once, no loop. Reuses the existing hybrid
    retriever and citation-enforcing answer chain. Never leaks a trace."""
    from src.agent.tools.retriever_tool import _RETRIEVAL_K, _get_retriever
    from src.rag.chain import build_answer_chain, format_with_citations

    question = _first_user_question(state["messages"])
    try:
        docs = _get_retriever().retrieve_rrf(question, k=_RETRIEVAL_K)
        answer = build_answer_chain().invoke(
            {"context": format_with_citations(docs), "question": question}
        )
    except Exception as err:  # generic client-safe message, log server-side
        from src.rag.errors import friendly_error

        print(f"[agent_fallback_error] {type(err).__name__}: {err}")
        answer = friendly_error(err)
    return {"messages": [AIMessage(content=answer)]}


def build_agent_graph(checkpointer=None):
    """Compile the agent graph. Pass a ``checkpointer`` to persist state per
    ``thread_id`` (that is how the agent gets conversation memory — see ``ask``);
    omit it for a stateless graph (tests build one so they need no thread config)."""
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    graph.add_node("compose", compose)
    graph.add_node("fallback", rag_fallback)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        route,
        {"tools": "tools", "fallback": "fallback", "compose": "compose"},
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("compose", END)
    graph.add_edge("fallback", END)
    return graph.compile(checkpointer=checkpointer)


# Conversation memory = persisted graph state, keyed by thread_id. MemorySaver is
# in-process (per server process): memory survives Streamlit reruns but not a
# restart. Swap for SqliteSaver to persist across restarts — the production path.
app = build_agent_graph(MemorySaver())


def ask(question: str, thread_id: str = "default", user_id: str | None = None) -> dict:
    """Run the agent on one question. Pass a stable ``thread_id`` to give the agent
    conversation memory of earlier turns; different thread_ids are isolated.

    Pass a ``user_id`` to also use the durable user profile: stated facts (spend,
    credit score, income) are extracted from the question and saved, and the saved
    profile is injected into the agent's context (AI-4c.3). Profile persistence is
    independent of thread_id, so it survives clearing a conversation.

    The checkpointer accumulates the FULL history internally (so the agent sees
    prior turns), but the returned ``result['messages']`` is sliced to just THIS
    turn — callers render it as one turn's tool-call trace.

    Resumable: if a prior run on this thread was interrupted mid-graph (the
    checkpointer's ``next`` is non-empty), the run is *resumed* from the last
    checkpoint (``invoke(None)``) rather than restarted — finished nodes and the
    tokens they spent are reused, not recomputed."""
    if user_id:
        from src.memory.profile import extract_profile_updates, save_profile

        updates = extract_profile_updates(question)
        if updates:
            try:
                save_profile(user_id, updates)
            except (ValueError, OSError) as err:  # never fail a turn on a profile write
                print(f"[profile_save_error] {type(err).__name__}: {err}")

    configurable = {"thread_id": thread_id}
    if user_id:
        configurable["user_id"] = user_id
    config = {"configurable": configurable}
    snapshot = app.get_state(config)
    prior = (snapshot.values or {}).get("messages", [])
    if snapshot.next:
        # Unfinished run on this thread — resume from the last checkpoint instead of
        # re-running the finished nodes. `None` = "continue where you left off".
        result = dict(app.invoke(None, config))
    else:
        result = dict(
            app.invoke(
                {"messages": [HumanMessage(content=question)], "steps": 0}, config
            )
        )
    result["messages"] = result["messages"][len(prior) :]
    return result
