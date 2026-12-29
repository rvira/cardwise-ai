# CardWise

I built CardWise because trying to compare credit cards by reading 40 page PDF terms and conditions is painful. Even worse, if you ask a normal chatbot about a card fee or a cashback cap, it will happily make up a number that sounds right.

CardWise only answers from the actual card PDFs you feed it. It cites the card it pulled the info from, and if the document does not mention something, it just says so instead of guessing.

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white">
  <a href="https://github.com/rvira/cardwise-ai/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/rvira/cardwise-ai/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Groq" src="https://img.shields.io/badge/Groq-openai%2Fgpt--oss--120b-F55036">
  <img alt="FastEmbed" src="https://img.shields.io/badge/FastEmbed-ONNX-2563EB">
  <img alt="LangChain" src="https://img.shields.io/badge/LangChain-1.x-1C3C3C">
  <img alt="Chroma" src="https://img.shields.io/badge/Chroma-vector%20store-FF6F61">
  <img alt="RAGAS" src="https://img.shields.io/badge/RAGAS-evaluation-6E56CF">
  <img alt="Next.js" src="https://img.shields.io/badge/Next.js-Vercel-000000?logo=nextdotjs&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-yellow.svg"></a>
  <a href="https://cardwise-ai-beryl.vercel.app/"><img alt="Live demo" src="https://img.shields.io/badge/Live%20demo-cardwise--ai--beryl.vercel.app-000000?logo=vercel&logoColor=white"></a>
</p>

You can ask something like *"What is the cashback rate for Axis ACE, and any exclusions?"* and get a grounded answer straight from the PDFs.

Live demo: [cardwise-ai-beryl.vercel.app](https://cardwise-ai-beryl.vercel.app/)

<p align="center">
  <img src="docs/demo.gif" alt="CardWise answering a credit card question with cited sources" width="100%">
</p>

## What it does

* **Hybrid search:** It combines dense semantic search with BM25 keyword search using Reciprocal Rank Fusion. That way both normal questions and exact lookups like fee caps actually work.
* **Grounded answers with citations:** Every reply comes from the ingested PDFs and names the card it used. When the docs are quiet, it declines to answer.
* **Three layers of guardrails:** There is an input check before embedding, a prompt that forces citations, and a deterministic numeric validator for checking figures.
* **Actually measured:** I tested it against a 20 query gold set using RAGAS plus a deterministic numeric exact check. On hybrid at k=10, context recall hit **0.883** and numeric exact retrieval hit **1.000**.
* **Agent mode:** A LangGraph ReAct agent decides when to search the docs and when to call a plain Python rewards calculator. It has a hard step cap and falls back to normal RAG if it gets stuck.
* **Next.js chat UI with FastAPI backend:** The frontend deploys on Vercel so it loads immediately without going to sleep, and talks to a FastAPI server wrapping the RAG and agent code.
* **API free unit tests:** 44 retrieval and eval tests plus 29 agent tests that run fast in CI without burning quota.

## How it works

<p align="center">
  <img src="docs/architecture.svg" alt="CardWise RAG architecture" width="100%">
</p>

1. **Ingest:** Pull text out of the card PDFs, split it into overlapping chunks, and embed them either with FastEmbed (`BAAI/bge-small-en-v1.5` ONNX in the live API) or `sentence-transformers/all-MiniLM-L6-v2` into local Chroma.
2. **Retrieve:** Grab relevant chunks using either MMR or hybrid search (BM25 plus semantic fused with RRF). You can switch between them in the sidebar.
3. **Generate:** Hand those chunks to Groq (`openai/gpt-oss-120b`) with a prompt that requires citations, then return the answer.
4. **Evaluate:** Score the pipeline with RAGAS and a deterministic numeric exact check.

## Agent mode

Sometimes you do not want a lookup, you want math. If you ask *"I spend ₹10,000 a month on Swiggy, which card nets me more?"*, switch the sidebar to **Agent**. It runs a LangGraph ReAct loop with two tools:

<p align="center">
  <img src="docs/agent-trace.png" alt="CardWise agent answering a spend question, with a collapsible tool call trace" width="100%">
</p>

```mermaid
graph TD;
    __start__([start]) --> agent(agent);
    agent -. end .-> __end__([end]);
    agent -.-> fallback(rag_fallback);
    agent -.-> tools(tools);
    tools --> agent;
    fallback --> __end__;
```

| Tool | What it handles | Why it exists |
|---|---|---|
| `card_search` | Rates, caps, fees, exclusions | Wraps the hybrid retriever at k=10 and returns cited chunks |
| `rewards_value` | "Which card earns or saves more" for a spend profile | Pure Python math. LLMs are bad at arithmetic, so fees and rewards should live in tested code |

Safety is built into the graph itself instead of just hoping the prompt behaves. There is a `MAX_STEPS` cap on the loop, a `rag_fallback` node so the user still gets a plain retrieval answer if the loop runs out of steps, and tool errors get turned into messages the model can react to (`handle_tool_errors=True`).

The `rewards_value` tool also flags cases where a raw ranking could mislead you, like when every card is net negative after the fee, when every card earns the same rate, or when there is a tie.

To print a full agent trace from the terminal (this uses API quota):

```bash
PYTHONPATH=. .venv/bin/python -m src.scripts.agent_trace
```

## Stack

* LangChain for pipeline wiring
* LangGraph for the agent state graph
* Groq (`openai/gpt-oss-120b`) for generation and agent tool calling
* FastEmbed (`BAAI/bge-small-en-v1.5` ONNX) for lightweight production embeddings
* Chroma and HuggingFace `all-MiniLM-L6-v2` for local vector storage and evals
* PyMuPDF for PDF text extraction
* RAGAS for evaluation
* `rank-bm25` for keyword scoring
* FastAPI for the backend API
* Next.js on Vercel for the frontend

## Cards currently loaded

| Card | Issuer | Type | Annual fee |
|---|---|---|---|
| SBI SimplyCLICK | SBI Card | online shopping | ₹499 |
| Axis ACE | Axis Bank | cashback | ₹499 |
| HDFC Millennia | HDFC Bank | cashback | ₹1000 |

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
echo "GROQ_API_KEY=your_key_here" > .env
```

`.env` is gitignored so your key stays out of the repo.

## Usage

```bash
# Build the vector store (run once, or whenever you change the PDFs)
PYTHONPATH=. .venv/bin/python -m src.scripts.ingest_all

# Start the FastAPI backend at http://localhost:8000
PYTHONPATH=. .venv/bin/uvicorn api.main:app --reload --port 8000

# Start the Next.js frontend at http://localhost:3000
cd web && npm install && npm run dev

# Run sample queries in the terminal
PYTHONPATH=. .venv/bin/python -m src.scripts.run_queries

# Try the hybrid and stratified retrieval script
PYTHONPATH=. .venv/bin/python -m src.scripts.run_hybrid
```

## Config

Most defaults live right in the source files:

| Setting | Default | Where |
|---|---|---|
| `GROQ_API_KEY` | required | `.env` or environment |
| API embedding model | `BAAI/bge-small-en-v1.5` | `EMBED_MODEL` in [api/main.py](api/main.py) |
| Local Chroma embedding model | `sentence-transformers/all-MiniLM-L6-v2` | `EMBEDDING_MODEL` in [embedder.py](src/vectorstore/embedder.py) |
| Generation model | `openai/gpt-oss-120b` | [api/main.py](api/main.py), [chain.py](src/rag/chain.py), [graph.py](src/agent/graph.py) |
| Retrieval budget `k` | `10` | `as_runnable` in [retriever.py](src/retrieval/retriever.py) |
| RRF constant `rrf_k` | `60` | `reciprocal_rank_fusion` in [retriever.py](src/retrieval/retriever.py) |
| Chroma persist dir | `chroma_db/` | `persist_dir` in [embedder.py](src/vectorstore/embedder.py) |

Make sure you ingest and query with the same embedding model. If you change `EMBEDDING_MODEL`, rebuild the vector store.

## Project layout

```
cardwise-ai/
├── api/
│   └── main.py                  # FastAPI backend (RAG and agent endpoints)
├── web/                         # Next.js frontend for Vercel
├── Dockerfile                   # container build for FastAPI backend
├── render.yaml                  # Render blueprint for the API service
├── .github/workflows/
│   └── keep-alive.yml           # pings /health every 10 minutes so Render stays awake
├── data/raw/                    # source card PDFs
├── src/
│   ├── ingestion/
│   │   ├── loader.py            # PDF text extraction and quality_check
│   │   └── chunker.py           # chunking and benchmark helper
│   ├── vectorstore/
│   │   └── embedder.py          # build and load Chroma vector store
│   ├── rag/
│   │   ├── chain.py             # RAG chains
│   │   └── prompts.py           # prompt that enforces citations
│   ├── retrieval/
│   │   └── retriever.py         # hybrid BM25 + semantic retriever with RRF
│   ├── agent/
│   │   ├── graph.py             # ReAct loop, step cap, RAG fallback
│   │   └── tools/
│   │       ├── retriever_tool.py  # card_search tool
│   │       └── rewards_calc.py    # rewards_value calculator
│   ├── evaluation/
│   │   ├── eval.py              # RAGAS eval harness
│   │   ├── gold_set.json        # 20 query gold set
│   │   └── numeric_validator.py # numeric claim extraction and check
│   └── scripts/
│       ├── ingest_all.py        # build the vector store from all cards
│       ├── run_queries.py       # run sample queries
│       ├── run_hybrid.py        # test hybrid and stratified retrieval
│       └── agent_trace.py       # print an agent tool call trace
└── requirements.txt
```

## Evaluation

I scored the RAG pipeline with RAGAS using `gemini-2.5-flash` as the judge and `gemini-embedding-001` for embeddings. All four metrics run from 0 to 1, where higher is better: faithfulness, answer relevancy, context precision, and context recall.

```bash
PYTHONPATH=. .venv/bin/python -m src.evaluation.eval             # MMR, week 1 (5 Q)
PYTHONPATH=. .venv/bin/python -m src.evaluation.eval hybrid      # hybrid, week 1 (5 Q)
PYTHONPATH=. .venv/bin/python -m src.evaluation.eval hybrid gold # hybrid, 20 query gold set
```

### Gold set (20 queries)

The gold set in [gold_set.json](src/evaluation/gold_set.json) covers three cards across three query types: 7 numeric (exact values like `4%` or `Rs. 500`), 7 comparison ("which card for X"), and 6 conceptual (eligibility, redemption, how things work). Every answer is actually inside the PDF text so the score measures retrieval rather than missing data.

Same 20 queries, same budget (`k=10`), only changing the retriever:

| Retriever | Ctx Precision | Ctx Recall | Numeric exact |
|---|---|---|---|
| Dense only | 0.630 | 0.829 | 1.000 |
| **Hybrid (RRF)** | 0.619 | **0.883** | 1.000 |

Hybrid bumped context recall from 0.829 to 0.883 while keeping precision basically flat. Numeric exact hits 1.000 on both at `k=10` because pulling 10 chunks across only three cards almost always grabs the right number. I tried stratified retrieval too, but it starved single card queries so I dropped it.

### Early week 1 smoke check (5 questions)

| Metric | MMR | Hybrid |
|---|---|---|
| Faithfulness | 0.903 | 0.897 |
| Answer relevancy | 0.940 | 0.958 |
| Context recall | 1.000 | 1.000 |
| Context precision | 0.618 | 0.783 |

### Agent evaluation

For the agent layer, 10 test cases (4 factual, 3 compute, 3 eligibility) check whether the agent picks the right tool and whether the final answer includes the expected fact ([agent_eval.py](src/evaluation/agent_eval.py)):

* **Tool routing accuracy:** 100% (10/10)
* **Answer check:** 90% (9/10). The one miss was just a substring check where the writer paraphrased the word `likely`.

```bash
PYTHONPATH=. .venv/bin/python -m src.evaluation.agent_eval
```

## Guardrails

Money stuff leaves very little room for made up numbers, so there are three checks:

1. **Input gate:** `quality_check()` in [loader.py](src/ingestion/loader.py) makes sure a PDF actually has earning rates (like `5%`, `10X`, or `₹500`) before embedding it. In strict mode it fails closed. You can run it with zero API cost:
   ```bash
   PYTHONPATH=. .venv/bin/python -m src.scripts.ingest_all --check-only
   ```
2. **Generation:** The prompt in [prompts.py](src/rag/prompts.py) tells the model to stick to the context, cite the card, and refuse when the docs do not have the answer.
3. **Output:** `numeric_validator.py` extracts numeric claims and checks whether the needed number showed up in the retrieved context. Right now this runs during eval, and wiring it into live responses is next.

## Why I made certain choices

* **Hybrid over pure semantic:** Embedding search treats `$395` and `$350` as almost the same thing, which is terrible for exact card fees. Adding BM25 fixed that and lifted recall from 0.829 to 0.883.
* **RRF over weighted sum:** BM25 and cosine scores live on totally different scales. RRF only looks at rank (`score = Σ 1/(rrf_k + rank)`), so there is no fragile normalization to tune.
* **Indian card PDFs:** US card PDFs often leave out reward rates, while Indian T&Cs actually include them, giving the quality gate real numbers to verify.
* **Chroma for now:** At under 100k chunks, local Chroma is simple and zero ops. Moving to something like Pinecone or Weaviate only starts making sense around 500k+ chunks or when you need managed hosting.

## Limits and what is next

A few honest caveats:

* Only three cards are ingested right now, so the numbers reflect a small corpus.
* The sidebar still defaults to MMR even though hybrid tested better. Flipping the default is on the list.
* `numeric_hit()` only runs during evaluation right now, not yet on every live answer.
* `rewards_value` uses hardcoded demo rates and simplified monthly caps. Pulling those straight from card metadata is next.
* `rrf_k` is stuck at 60 without a proper sweep.
* RAGAS occasionally hits `IncompleteOutputException` when the judge truncates output, so some runs score fewer than 20 queries.

## Tests

The unit tests run completely API free with no key or quota needed. They cover the quality gate, numeric extraction, RRF ranking, the rewards calculator, `card_search` wiring, and the agent loop.

```bash
.venv/bin/pip install -r requirements-dev.txt
PYTHONPATH=. .venv/bin/pytest -q
```

CI runs pytest plus `ruff` on every push and pull request to `main`. A scheduled workflow in [keep-alive.yml](.github/workflows/keep-alive.yml) also hits the Render `/health` endpoint every 10 minutes so the free backend stays warm.

## Contributing

1. Fork the repo and make a branch off `main`.
2. Install dev deps with `.venv/bin/pip install -r requirements-dev.txt`.
3. Run the same checks CI runs before opening a PR:
   ```bash
   PYTHONPATH=. .venv/bin/pytest -q
   ruff check . && ruff format --check .
   ```
4. Add an API free unit test for new logic where it makes sense.

## License

Released under the [MIT License](LICENSE).
