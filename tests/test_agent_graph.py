"""Tests for the agent graph: routing, the step cap, and error recovery (AI-3.4,
AI-3.5). No API — the chat model is replaced with a scripted fake, and the
retriever/answer-chain are monkeypatched, so the *topology* (loop, cap, fallback)
is what's under test.
"""

import pytest

pytest.importorskip("langgraph")

from langchain_core.documents import Document  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from src.agent import graph as G  # noqa: E402
from src.agent.tools import retriever_tool  # noqa: E402


# --- scripted fake chat model ------------------------------------------------


class _FakeLLM:
    """Returns queued AIMessages in order; repeats the last one thereafter."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = 0

    def invoke(self, _messages):
        reply = self._replies[min(self.calls, len(self._replies) - 1)]
        self.calls += 1
        return reply


def _tool_call_msg(call_id, name="card_search", args=None):
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args or {"query": "fee"}, "id": call_id}],
    )


class _FakeComposer:
    """Stands in for the writer model so the full-loop tests stay API-free. Echoes
    the draft with a prefix so we can assert the composed message reached the user
    AND that the draft's facts survived the rewrite (number-preservation contract)."""

    def invoke(self, messages):
        draft = messages[-1].content.split("Draft answer:\n", 1)[-1]
        return AIMessage(content=f"Polished: {draft}")


class _FakeRetriever:
    def __init__(self, docs=None, raises=False):
        self._docs = docs or [
            Document(
                page_content="Annual fee is Rs. 499. [PAGE 1]",
                metadata={"card_name": "Axis ACE"},
            )
        ]
        self._raises = raises

    def retrieve_rrf(self, query, k=6):
        if self._raises:
            raise RuntimeError("boom: retriever exploded")
        return self._docs


# --- route(): the safety policy lives here -----------------------------------


def test_route_step_cap_forces_fallback():
    state = {"messages": [AIMessage(content="anything")], "steps": G.MAX_STEPS}
    assert G.route(state) == "fallback"


def test_route_to_tools_when_model_requests_a_tool():
    state = {"messages": [_tool_call_msg("c1")], "steps": 1}
    assert G.route(state) == "tools"


def test_route_sends_plain_answer_to_composer():
    # A finished answer (no tool calls, under the cap) goes to the writer node,
    # not straight to END — the writer polishes it before the user sees it.
    state = {"messages": [AIMessage(content="here is the answer")], "steps": 1}
    assert G.route(state) == "compose"


def test_step_cap_wins_even_with_a_pending_tool_call():
    # A tool call at the cap must still divert to fallback, not loop again.
    state = {"messages": [_tool_call_msg("c1")], "steps": G.MAX_STEPS}
    assert G.route(state) == "fallback"


# --- full loop: factual query -> tool -> answer ------------------------------


def test_factual_query_calls_tool_then_answers(monkeypatch):
    # One fake instance so the scripted sequence advances (a fresh instance per
    # call would replay reply #1 forever and loop to the cap).
    fake = _FakeLLM(
        [
            _tool_call_msg("c1"),
            AIMessage(content="The annual fee for Axis ACE is Rs. 499."),
        ]
    )
    monkeypatch.setattr(G, "_get_llm", lambda: fake)
    monkeypatch.setattr(G, "_get_composer", lambda: _FakeComposer())
    monkeypatch.setattr(retriever_tool, "_get_retriever", lambda: _FakeRetriever())

    result = G.build_agent_graph().invoke(
        {
            "messages": [HumanMessage(content="What is the Axis ACE annual fee?")],
            "steps": 0,
        }
    )
    kinds = [type(m).__name__ for m in result["messages"]]
    assert "ToolMessage" in kinds  # the tool actually executed
    # Final message is the writer's output, and the draft's fact survived the rewrite.
    assert result["messages"][-1].content.startswith("Polished:")
    assert "Rs. 499" in result["messages"][-1].content


# --- error recovery: tool raises -> still get an answer (AI-3.5) -------------


def test_tool_failure_recovers_via_tool_message(monkeypatch):
    # card_search raises; ToolNode(handle_tool_errors=True) turns it into a
    # ToolMessage, and the model then produces a final answer instead of crashing.
    fake = _FakeLLM(
        [
            _tool_call_msg("c1"),
            AIMessage(
                content="Sorry, I couldn't look that up, but the fee is on page 1."
            ),
        ]
    )
    monkeypatch.setattr(G, "_get_llm", lambda: fake)
    monkeypatch.setattr(G, "_get_composer", lambda: _FakeComposer())
    monkeypatch.setattr(
        retriever_tool, "_get_retriever", lambda: _FakeRetriever(raises=True)
    )

    result = G.build_agent_graph().invoke(
        {"messages": [HumanMessage(content="fee?")], "steps": 0}
    )
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert tool_msgs  # the failure surfaced as a ToolMessage
    assert isinstance(result["messages"][-1], AIMessage)
    assert result["messages"][-1].content  # non-empty answer returned


# --- step cap integration: runaway loop -> fallback answer -------------------


def test_compose_fails_safe_to_draft(monkeypatch):
    # If the writer model errors, the user must still get the correct draft, not an
    # empty message or a crash — correctness outranks phrasing.
    fake = _FakeLLM([AIMessage(content="The annual fee for Axis ACE is Rs. 499.")])

    class _BoomComposer:
        def invoke(self, _messages):
            raise RuntimeError("boom: writer model down")

    monkeypatch.setattr(G, "_get_llm", lambda: fake)
    monkeypatch.setattr(G, "_get_composer", lambda: _BoomComposer())

    result = G.build_agent_graph().invoke(
        {"messages": [HumanMessage(content="fee?")], "steps": 0}
    )
    assert result["messages"][-1].content == "The annual fee for Axis ACE is Rs. 499."


def test_runaway_loop_hits_fallback_and_still_answers(monkeypatch):
    # A model that ALWAYS asks for a tool would loop forever without the cap.
    class _AlwaysToolLLM:
        def __init__(self):
            self.calls = 0

        def invoke(self, _messages):
            self.calls += 1
            return _tool_call_msg(f"c{self.calls}")

    monkeypatch.setattr(G, "_get_llm", _AlwaysToolLLM)
    monkeypatch.setattr(retriever_tool, "_get_retriever", lambda: _FakeRetriever())

    # Fallback uses the plain-RAG answer chain — stub it so no API is hit.
    import src.rag.chain as chain_mod

    class _FakeChain:
        def invoke(self, _inputs):
            return "Fallback answer: the annual fee is Rs. 499."

    monkeypatch.setattr(chain_mod, "build_answer_chain", lambda: _FakeChain())

    result = G.build_agent_graph().invoke(
        {"messages": [HumanMessage(content="fee?")], "steps": 0}
    )
    # The graph terminated (cap enforced) and produced the fallback answer.
    assert result["steps"] >= G.MAX_STEPS
    assert result["messages"][-1].content.startswith("Fallback answer")


# --- conversation memory: persisted state per thread_id (AI-4c.2) ------------


def test_checkpointer_remembers_prior_turn_and_isolates_threads(monkeypatch):
    # Memory = persisted graph state keyed by thread_id. Two turns on the same
    # thread: the 2nd invoke's state must still contain the 1st turn's message
    # (that IS the memory) — and a different thread must NOT see it (isolation).
    # No API: one scripted answer per turn, no tool calls.
    fake = _FakeLLM(
        [
            AIMessage(content="Noted: Rs.8000/month on dining."),
            AIMessage(content="Given your dining spend, I'd suggest HDFC Millennia."),
        ]
    )
    monkeypatch.setattr(G, "_get_llm", lambda: fake)
    monkeypatch.setattr(G, "_get_composer", lambda: _FakeComposer())

    cfg = {"configurable": {"thread_id": "mem-remembers"}}
    G.app.invoke(
        {
            "messages": [HumanMessage(content="I spend Rs.8000/mo on dining.")],
            "steps": 0,
        },
        cfg,
    )
    # Turn 2 on the SAME thread: the accumulated state carries turn 1's question.
    r2 = G.app.invoke(
        {"messages": [HumanMessage(content="So which card should I get?")], "steps": 0},
        cfg,
    )
    all_text = " ".join(G.message_text(m) for m in r2["messages"])
    assert "8000" in all_text and "dining" in all_text  # turn 1 survived into turn 2

    # A different thread starts empty — no cross-conversation bleed.
    other = G.app.invoke(
        {"messages": [HumanMessage(content="hello")], "steps": 0},
        {"configurable": {"thread_id": "mem-isolated"}},
    )
    assert "8000" not in " ".join(G.message_text(m) for m in other["messages"])


# --- profile memory: saved facts injected into the system prompt (AI-4c.3) ---


def test_saved_profile_is_injected_into_system_prompt(monkeypatch, tmp_path):
    # A user_id in the config makes the agent node prepend that user's saved profile
    # to the system message. Capture what the model actually receives.
    from src.memory import profile as P

    monkeypatch.setattr(P, "PROFILE_DIR", tmp_path)
    P.save_profile("u1", {"credit_score": 720, "spend": {"dining": 8000}})

    captured = {}

    class _CapturingLLM:
        def invoke(self, messages):
            captured["system"] = messages[0].content
            return AIMessage(content="ok")

    monkeypatch.setattr(G, "_get_llm", lambda: _CapturingLLM())
    monkeypatch.setattr(G, "_get_composer", lambda: _FakeComposer())

    G.app.invoke(
        {"messages": [HumanMessage(content="which card suits me?")], "steps": 0},
        {"configurable": {"thread_id": "pt", "user_id": "u1"}},
    )
    assert "KNOWN USER PROFILE" in captured["system"]
    assert "720" in captured["system"] and "dining" in captured["system"]


# --- resume: an interrupted run continues, not recomputes (AI-4c memory mgmt) ---


def test_ask_resumes_interrupted_run_instead_of_restarting(monkeypatch):
    # If the checkpointer reports pending work (snapshot.next non-empty), ask() must
    # resume with invoke(None) — reusing the finished nodes and their tokens — not
    # start a fresh run with the question again.
    seen = {}

    class _Snap:
        next = ("compose",)
        values = {"messages": [HumanMessage(content="q")]}

    class _FakeApp:
        def get_state(self, config):
            return _Snap()

        def invoke(self, inp, config):
            seen["input"] = inp
            return {
                "messages": [HumanMessage("q"), AIMessage("resumed answer")],
                "steps": 3,
            }

    monkeypatch.setattr(G, "app", _FakeApp())
    result = G.ask("q", thread_id="t1")
    assert seen["input"] is None  # resumed, not re-invoked with a new question
    # sliced past the 1 prior message -> only the newly produced message
    assert [type(m).__name__ for m in result["messages"]] == ["AIMessage"]


def test_ask_starts_fresh_when_no_pending_run(monkeypatch):
    # No pending work (snapshot.next empty) -> a normal fresh invoke with the question.
    seen = {}

    class _Snap:
        next = ()
        values = {}

    class _FakeApp:
        def get_state(self, config):
            return _Snap()

        def invoke(self, inp, config):
            seen["input"] = inp
            return {
                "messages": [HumanMessage("q"), AIMessage("fresh answer")],
                "steps": 1,
            }

    monkeypatch.setattr(G, "app", _FakeApp())
    G.ask("q", thread_id="t1")
    assert seen["input"] is not None  # a real input dict, not None
    assert seen["input"]["messages"][0].content == "q"
