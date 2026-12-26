"""CardWise — lightweight FastAPI backend for Render free tier (BM25 + Groq).

Uses in-memory BM25 retrieval directly over the card PDFs so it runs well
under 512 MB RAM with no PyTorch, sentence-transformers, or ChromaDB needed.

Run locally from the project root:
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from src.ingestion.loader import CARDS, load_card
from src.rag.prompts import CARD_ADVISOR_PROMPT

load_dotenv()

MAX_QUESTION_LEN = 500
_PAGE_RE = re.compile(r"\[PAGE (\d+)\]")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_GREETING_RE = re.compile(
    r"^(hi+|hello+|hey+|yo|good\s+(morning|afternoon|evening)|thanks?|thank\s+you)[!.\s?]*$",
    re.IGNORECASE,
)

app = FastAPI(
    title="CardWise API",
    description="Lightweight BM25 + Groq API for Indian credit card recommendations.",
    version="1.1.0",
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
    tokens = _TOKEN_RE.findall(text.lower())
    return tokens


def _expand_query_tokens(question: str) -> list[str]:
    tokens = _tokenize(question)
    expanded = list(tokens)
    if "reward" in tokens or "rewards" in tokens:
        expanded.append("cashback")
    if "cashback" in tokens:
        expanded.extend(["reward", "points"])
    return expanded


def _page_label(content: str) -> str:
    m = _PAGE_RE.search(content)
    return m.group(1) if m else ""


@lru_cache(maxsize=1)
def _load_corpus() -> tuple[list[dict], BM25Okapi]:
    """Load and chunk all card PDFs once into memory with a BM25 index."""
    chunks: list[dict] = []
    tokenized: list[list[str]] = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    for card in CARDS:
        doc = load_card(card)
        current_page = "1"
        for text in splitter.split_text(doc.raw_text):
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

    return chunks, BM25Okapi(tokenized)


def _retrieve(question: str, card_id: str | None = None, k: int = 9) -> list[dict]:
    chunks, bm25 = _load_corpus()
    scores = bm25.get_scores(_expand_query_tokens(question))

    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    if card_id:
        results: list[dict] = []
        for idx, score in ranked:
            item = chunks[idx]
            if item["card_id"] != card_id or score <= 0:
                continue
            results.append({**item, "score": float(score)})
            if len(results) >= k:
                break
        return results

    # When querying all cards, gather top hits per card then interleave so all cards appear in context & sources
    per_card = max(2, k // max(len(CARDS), 1))
    by_card: dict[str, list[dict]] = {c["card_id"]: [] for c in CARDS}
    for idx, score in ranked:
        if score <= 0:
            break
        item = chunks[idx]
        cid = item["card_id"]
        if len(by_card[cid]) < per_card:
            by_card[cid].append({**item, "score": float(score)})
        if all(len(v) >= per_card for v in by_card.values()):
            break

    results = []
    for i in range(per_card):
        for card in CARDS:
            hits = by_card[card["card_id"]]
            if i < len(hits):
                results.append(hits[i])
    return results[:k]


def _format_context(docs: list[dict]) -> str:
    blocks = []
    for i, d in enumerate(docs):
        page_str = f" | p.{d['page']}" if d["page"] else ""
        blocks.append(
            f"[Source {i + 1} | {d['card_name']}{page_str}]\n{d['content']}"
        )
    return "\n\n".join(blocks)


def _require_api_key() -> None:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key or key == "your-groq-api-key-here":
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY is not configured on the server.",
        )


@lru_cache(maxsize=1)
def _build_chain():
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=CARD_ADVISOR_PROMPT,
    )
    llm = ChatGroq(
        model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=0.0,
    )
    return prompt | llm | StrOutputParser()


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

    try:
        docs = _retrieve(question, card_id=req.card_id, k=9)
        if not docs:
            return ChatResponse(
                answer="The provided documents do not contain matching terms for that question. Try mentioning a card name or asking about cashback, reward points, fees, or exclusions.",
                sources=[],
                tool_trace=None,
                mode=req.mode,
            )
        context = _format_context(docs)
        answer = _build_chain().invoke({"context": context, "question": question})
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Backend error while answering question: {exc}",
        ) from exc

    sources = [
        {
            "title": d["card_name"],
            "card_id": d["card_id"],
            "page": d["page"] or None,
            "score": round(d["score"], 3),
            "excerpt": d["content"][:280],
        }
        for d in docs[:6]
    ]

    return ChatResponse(
        answer=answer,
        sources=sources,
        tool_trace=None,
        mode=req.mode,
    )
