"""CardWise — Hybrid RRF + Agent FastAPI backend for Render free tier.

Uses FastEmbed (quantized ONNX BAAI/bge-small-en-v1.5, zero PyTorch) +
stopword-free BM25 fused with Reciprocal Rank Fusion (RRF), plus Groq LLM
generation and deterministic rewards calculation in Agent mode.

Run locally from the project root:
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from typing import Literal

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastembed import TextEmbedding
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from src.agent.tools.rewards_calc import rewards_value
from src.ingestion.loader import CARDS, load_card
from src.rag.prompts import CARD_ADVISOR_PROMPT

load_dotenv()

MAX_QUESTION_LEN = 500
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
_PAGE_RE = re.compile(r"\[PAGE (\d+)\]")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_GREETING_RE = re.compile(
    r"^(hi+|hello+|hey+|yo|good\s+(morning|afternoon|evening)|thanks?|thank\s+you)[!.\s?]*$",
    re.IGNORECASE,
)
_META_RE = re.compile(
    r"^(are\s+you\s+(an?\s+)?(ai\s+agent|ai\s+assistant|ai|agent|bot|llm|assistant|chatbot)|"
    r"who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|"
    r"(which|what)\s+cards\s+(do\s+you\s+(support|have|cover)|are\s+available))[!.\s?]*$",
    re.IGNORECASE,
)
_DECLINE_RE = re.compile(
    r"do\s+not\s+contain\s+enough\s+information|not\s+mentioned\s+in\s+the\s+provided",
    re.IGNORECASE,
)
_STOPWORDS = frozenset(
    {
        "i",
        "me",
        "my",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "will",
        "would",
        "can",
        "could",
        "what",
        "which",
        "how",
        "when",
        "where",
        "do",
        "does",
        "did",
        "if",
        "and",
        "or",
        "get",
        "use",
        "using",
        "with",
        "this",
        "that",
        "it",
        "be",
        "have",
        "has",
    }
)

app = FastAPI(
    title="CardWise API",
    description="Hybrid RRF (FastEmbed + BM25) + Groq API for Indian credit card recommendations.",
    version="1.2.0",
)

_raw_origins = os.environ.get("ALLOWED_ORIGINS", "*").strip()
_allowed_origins = (
    ["*"]
    if _raw_origins == "*"
    else [o.strip() for o in _raw_origins.split(",") if o.strip()]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=_allowed_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _tokenize(text: str) -> list[str]:
    return [w for w in _TOKEN_RE.findall(text.lower()) if w not in _STOPWORDS]


def _expand_query_tokens(question: str) -> list[str]:
    tokens = _tokenize(question)
    expanded = list(tokens)
    if any(w in tokens for w in ("reward", "rewards")):
        expanded.extend(["cashback", "points", "rate"])
    if "cashback" in tokens:
        expanded.extend(["reward", "points", "rate"])
    if "spend" in tokens or "spends" in tokens:
        expanded.extend(["spend", "spends", "other", "merchants"])
    if "fee" in tokens or "fees" in tokens:
        expanded.extend(["annual", "charges", "waiver"])
    return expanded


@lru_cache(maxsize=1)
def _get_embedder() -> TextEmbedding:
    return TextEmbedding(EMBED_MODEL)


@lru_cache(maxsize=1)
def _load_corpus() -> tuple[list[dict], BM25Okapi, np.ndarray]:
    """Load, normalize, chunk, and embed all card PDFs once into memory."""
    chunks: list[dict] = []
    tokenized: list[list[str]] = []
    texts: list[str] = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    for card in CARDS:
        doc = load_card(card)
        clean_raw = re.sub(r"[ \t]{2,}", " ", doc.raw_text)
        current_page = "1"
        for text in splitter.split_text(clean_raw):
            pages = _PAGE_RE.findall(text)
            if pages:
                current_page = pages[0]
            chunks.append(
                {
                    "content": text,
                    "card_id": card["card_id"],
                    "card_name": card["card_name"],
                    "issuer": card["issuer"],
                    "card_type": card["card_type"],
                    "annual_fee": card["annual_fee"],
                    "page": current_page,
                }
            )
            if pages:
                current_page = pages[-1]
            tokenized.append(_tokenize(text))
            texts.append(text)

    embedder = _get_embedder()
    vecs = np.array(list(embedder.embed(texts)), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    vecs = vecs / norms

    return chunks, BM25Okapi(tokenized), vecs


def _retrieve(
    question: str,
    mode: str = "hybrid",
    card_id: str | None = None,
    k: int = 10,
    rrf_k: int = 60,
) -> list[dict]:
    chunks, bm25, vecs = _load_corpus()
    embedder = _get_embedder()

    q_vec = next(embedder.embed([question])).astype(np.float32)
    q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-12)
    dense_sims = vecs @ q_vec

    candidate_indices = [
        i for i, c in enumerate(chunks) if not card_id or c["card_id"] == card_id
    ]
    if not candidate_indices:
        return []

    dense_ranked = sorted(
        candidate_indices, key=lambda idx: float(dense_sims[idx]), reverse=True
    )

    if mode == "mmr":
        # Lightweight MMR over dense candidates (lambda = 0.7)
        selected: list[int] = []
        pool = list(dense_ranked[: max(k * 2, 20)])
        while pool and len(selected) < k:
            if not selected:
                best = pool.pop(0)
            else:
                sel_vecs = vecs[selected]
                best = max(
                    pool,
                    key=lambda idx: 0.7 * float(dense_sims[idx])
                    - 0.3 * float(np.max(sel_vecs @ vecs[idx])),
                )
                pool.remove(best)
            selected.append(best)
        return [{**chunks[idx], "score": float(dense_sims[idx])} for idx in selected]

    # Hybrid RRF (Dense + BM25)
    bm25_scores = bm25.get_scores(_expand_query_tokens(question))
    bm25_ranked = sorted(
        [idx for idx in candidate_indices if bm25_scores[idx] > 0],
        key=lambda idx: float(bm25_scores[idx]),
        reverse=True,
    )

    rrf_scores: dict[int, float] = {}
    for rank, idx in enumerate(dense_ranked):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
    for rank, idx in enumerate(bm25_ranked):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)

    if card_id:
        top_indices = sorted(rrf_scores, key=lambda idx: rrf_scores[idx], reverse=True)[
            :k
        ]
        return [{**chunks[idx], "score": float(rrf_scores[idx])} for idx in top_indices]

    # Across all cards, stratify and interleave so every card appears in context & sources
    per_card = max(2, k // max(len(CARDS), 1))
    by_card: dict[str, list[int]] = {c["card_id"]: [] for c in CARDS}
    for idx in sorted(rrf_scores, key=lambda i: rrf_scores[i], reverse=True):
        cid = chunks[idx]["card_id"]
        if len(by_card[cid]) < per_card:
            by_card[cid].append(idx)
        if all(len(v) >= per_card for v in by_card.values()):
            break

    results: list[dict] = []
    for i in range(per_card):
        for card in CARDS:
            hits = by_card[card["card_id"]]
            if i < len(hits):
                idx = hits[i]
                results.append({**chunks[idx], "score": float(rrf_scores[idx])})
    return results[:k]


def _format_context(docs: list[dict]) -> str:
    blocks = []
    for i, d in enumerate(docs):
        page_str = f" | p.{d['page']}" if d["page"] else ""
        blocks.append(f"[Source {i + 1} | {d['card_name']}{page_str}]\n{d['content']}")
    return "\n\n".join(blocks)


def _require_api_key() -> None:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key or key == "your-groq-api-key-here":
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY is not configured on the server.",
        )


def _get_llm() -> ChatGroq:
    return ChatGroq(
        model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=0.0,
    )


@lru_cache(maxsize=1)
def _build_chain():
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=CARD_ADVISOR_PROMPT,
    )
    return prompt | _get_llm() | StrOutputParser()


def _run_agent(
    question: str, card_id: str | None = None
) -> tuple[str, list[dict], list[dict]]:
    """Lightweight tool-calling agent using Hybrid RRF search + deterministic rewards_value."""
    captured_docs: list[dict] = []

    @tool
    def card_search(query: str) -> str:
        """Search Indian credit card terms, reward rates, cashback caps, fees, and exclusions."""
        docs = _retrieve(query, mode="hybrid", card_id=card_id, k=10)
        captured_docs.clear()
        captured_docs.extend(docs)
        return _format_context(docs)

    tools = [card_search, rewards_value]
    tool_map = {t.name: t for t in tools}
    llm = _get_llm().bind_tools(tools)

    system = SystemMessage(
        content=(
            "You are CardWise, a credit card advisor ONLY for three Indian credit cards "
            "(SBI SimplyCLICK, Axis ACE, HDFC Millennia). Stay strictly on credit card "
            "topics: if the user asks an unrelated question (such as general math, coding, "
            "or trivia), politely decline and ask them to ask about card fees, rewards, "
            "exclusions, or spend comparisons instead. Use `card_search` for policy rules, "
            "rates, caps, fees, and exclusions. Use `rewards_value` for monthly spend "
            "calculations or 'which card earns more' math—never do reward math in prose. "
            "Cite the card name and say when the documents do not cover something."
        )
    )
    messages = [system, HumanMessage(content=question)]
    trace: list[dict] = []

    for _ in range(4):
        ai_msg = llm.invoke(messages)
        messages.append(ai_msg)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            answer = (
                ai_msg.content
                if isinstance(ai_msg.content, str)
                else str(ai_msg.content)
            )
            return answer, captured_docs, trace

        for tc in tool_calls:
            name = tc["name"]
            args = tc.get("args", {})
            fn = tool_map.get(name)
            try:
                out = (
                    fn.invoke(args)
                    if fn
                    else json.dumps({"error": f"Unknown tool: {name}"})
                )
            except Exception as exc:
                out = json.dumps({"error": str(exc)})
            trace.append({"tool": name, "input": args, "output": out})
            messages.append(ToolMessage(content=str(out), tool_call_id=tc["id"]))

    # Fallback to plain Hybrid RAG if step cap reached
    docs = captured_docs or _retrieve(question, mode="hybrid", card_id=card_id, k=10)
    answer = _build_chain().invoke(
        {"context": _format_context(docs), "question": question}
    )
    return answer, docs, trace


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_LEN)
    mode: Literal["hybrid", "mmr", "agent"] = "hybrid"
    card_id: str | None = None
    thread_id: str | None = None
    user_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    tool_trace: list[dict] | None = None
    mode: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/cards")
def list_cards() -> dict:
    return {
        "cards": [
            {
                "card_id": c["card_id"],
                "card_name": c["card_name"],
                "issuer": c["issuer"],
                "card_type": c["card_type"],
                "annual_fee": c["annual_fee"],
            }
            for c in CARDS
        ]
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    _require_api_key()
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    if _GREETING_RE.match(question):
        return ChatResponse(
            answer="Hi! Ask me about reward rates, cashback caps, fees, or exclusions for SBI SimplyCLICK, Axis ACE, or HDFC Millennia.",
            sources=[],
            tool_trace=None,
            mode=req.mode,
        )

    if _META_RE.match(question):
        return ChatResponse(
            answer=(
                "I'm CardWise, an AI credit card assistant for **SBI SimplyCLICK**, **Axis ACE**, and **HDFC Millennia**. "
                "In **Hybrid** and **MMR** modes I answer directly from the card policy PDFs with citations; "
                "in **Agent** mode I can also run deterministic monthly reward comparisons."
            ),
            sources=[],
            tool_trace=None,
            mode=req.mode,
        )

    tool_trace: list[dict] | None = None
    try:
        if req.mode == "agent":
            answer, docs, trace = _run_agent(question, card_id=req.card_id)
            tool_trace = trace or None
        else:
            docs = _retrieve(question, mode=req.mode, card_id=req.card_id, k=10)
            context = _format_context(docs)
            answer = _build_chain().invoke({"context": context, "question": question})
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Backend error while answering question: {exc}",
        ) from exc

    if _DECLINE_RE.search(answer):
        sources = []
    else:
        sources = [
            {
                "title": d["card_name"],
                "card_id": d["card_id"],
                "page": d["page"] or None,
                "score": round(d["score"], 4),
                "excerpt": d["content"][:280],
            }
            for d in docs[:6]
        ]

    return ChatResponse(
        answer=answer,
        sources=sources,
        tool_trace=tool_trace,
        mode=req.mode,
    )
