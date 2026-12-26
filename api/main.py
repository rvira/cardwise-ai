"""CardWise — FastAPI backend for the Next.js frontend.

Run locally from the project root:
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import os
import re
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
MAX_QUESTION_LEN = 500
_PAGE_RE = re.compile(r"\[PAGE (\d+)\]")

app = FastAPI(
    title="CardWise API",
    description="RAG + LangGraph agent API for Indian credit card recommendations.",
    version="1.0.0",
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


def _require_api_key() -> None:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key or key == "your-groq-api-key-here":
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY is not configured on the server.",
        )


def _require_chroma_db() -> str:
    if not CHROMA_DIR.exists() or not any(CHROMA_DIR.iterdir()):
        raise HTTPException(
            status_code=503,
            detail=(
                "Knowledge base (chroma_db) is missing. "
                "Run `python -m src.scripts.ingest_all` to build it."
            ),
        )
    return str(CHROMA_DIR)


@lru_cache(maxsize=1)
def _get_vectorstore():
    from src.vectorstore.embedder import load_vectorstore

    persist_dir = _require_chroma_db()
    return load_vectorstore(persist_dir=persist_dir)


@lru_cache(maxsize=1)
def _get_hybrid_retriever():
    from src.retrieval.retriever import build_hybrid_retriever

    return build_hybrid_retriever(_get_vectorstore())


@lru_cache(maxsize=1)
def _get_answer_chain():
    from src.rag.chain import build_answer_chain

    return build_answer_chain()


def _extract_page(text: str) -> int | None:
    match = _PAGE_RE.search(text)
    return int(match.group(1)) if match else None


def _doc_to_source(doc, idx: int) -> dict:
    meta = doc.metadata or {}
    return {
        "source_number": idx + 1,
        "card_id": meta.get("card_id"),
        "card_name": meta.get("card_name", "Unknown"),
        "issuer": meta.get("issuer"),
        "page": _extract_page(doc.page_content),
        "snippet": doc.page_content[:400],
    }


def _build_trace(messages, text_of) -> list[dict]:
    steps = []
    for m in messages:
        tool_calls = getattr(m, "tool_calls", None) or []
        steps.append(
            {
                "kind": type(m).__name__,
                "content": text_of(m),
                "tool_calls": [
                    {"name": c["name"], "args": c["args"]} for c in tool_calls
                ],
            }
        )
    return steps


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
    mode: Literal["hybrid", "mmr", "agent"]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/cards")
def list_cards() -> dict[str, list[dict]]:
    _require_api_key()
    _require_chroma_db()

    try:
        from src.retrieval.retriever import load_all_chunks

        chunks = load_all_chunks(_get_vectorstore())
        by_id: dict[str, dict] = {}
        for chunk in chunks:
            meta = chunk.metadata or {}
            cid = meta.get("card_id") or meta.get("card_name")
            if not cid or cid in by_id:
                continue
            by_id[cid] = {
                "card_id": meta.get("card_id", cid),
                "card_name": meta.get("card_name", cid),
                "issuer": meta.get("issuer"),
                "card_type": meta.get("card_type"),
                "annual_fee": meta.get("annual_fee"),
            }
        cards = sorted(by_id.values(), key=lambda c: c["card_name"])
        return {"cards": cards}
    except HTTPException:
        raise
    except Exception as ex:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load cards: {type(ex).__name__}: {ex}",
        ) from ex


def _resolve_card_name(card_id: str) -> str | None:
    from src.retrieval.retriever import load_all_chunks

    for chunk in load_all_chunks(_get_vectorstore()):
        meta = chunk.metadata or {}
        if meta.get("card_id") == card_id or meta.get("card_name") == card_id:
            return meta.get("card_name")
    return None


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    _require_api_key()
    _require_chroma_db()

    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    if request.mode == "agent":
        try:
            from src.agent.graph import ask, message_text
        except ImportError as ex:
            raise HTTPException(
                status_code=503,
                detail="Agent dependencies are not installed (langgraph).",
            ) from ex

        try:
            thread_id = request.thread_id or uuid.uuid4().hex
            result = ask(question, thread_id=thread_id, user_id=request.user_id)
            messages = result["messages"]
            answer = message_text(messages[-1])
            trace = _build_trace(messages, message_text)
            return ChatResponse(
                answer=answer,
                sources=[],
                tool_trace=trace,
                mode="agent",
            )
        except Exception as ex:
            raise HTTPException(
                status_code=500,
                detail=f"Agent execution failed: {type(ex).__name__}: {ex}",
            ) from ex

    try:
        from src.rag.chain import format_with_citations
        from src.retrieval.retriever import (
            build_default_retriever,
            stratified_retrieve,
        )

        card_name: str | None = None
        if request.card_id:
            card_name = _resolve_card_name(request.card_id)

        if request.mode == "hybrid":
            hybrid = _get_hybrid_retriever()
            if card_name:
                docs = stratified_retrieve(hybrid, question, [card_name])
            else:
                docs = hybrid.retrieve_rrf(question, k=10)
        else:
            overrides = (
                {"filter": {"card_name": {"$in": [card_name]}}} if card_name else {}
            )
            docs = build_default_retriever(_get_vectorstore(), **overrides).invoke(
                question
            )

        context = format_with_citations(docs)
        answer = _get_answer_chain().invoke(
            {"context": context, "question": question}
        )
        sources = [_doc_to_source(doc, i) for i, doc in enumerate(docs)]
        return ChatResponse(
            answer=answer,
            sources=sources,
            tool_trace=None,
            mode=request.mode,
        )
    except HTTPException:
        raise
    except Exception as ex:
        raise HTTPException(
            status_code=500,
            detail=f"Chat request failed: {type(ex).__name__}: {ex}",
        ) from ex
