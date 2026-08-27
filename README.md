# Enterprise AI Knowledge Copilot

A portfolio-grade **AI Product Management + Technical Product Management** project that turns an internal knowledge-search problem into a grounded enterprise AI product.

## Why this project

Employees often spend time searching policies, process documentation, and internal knowledge bases. A generic LLM can answer fluently but may hallucinate when it lacks the right context.

This copilot combines **retrieval, lightweight reranking, grounded generation, source citations, and feedback telemetry** so the product is designed around trust and measurable task completion rather than chatbot novelty.

## Product thesis

> **Make internal knowledge retrieval fast enough for daily work and trustworthy enough for business decisions.**

### Target users

- Employees looking for policy and process information
- HR / Operations teams handling recurring questions
- Managers who need fast answers without searching multiple systems

## MVP scope

1. Ingest PDF / Markdown / TXT files
2. Split content into retrieval-friendly chunks
3. Generate embeddings and persist them in Chroma
4. Retrieve semantic candidates
5. Apply a transparent lightweight reranking layer combining semantic rank and lexical overlap
6. Generate a grounded answer with an LLM
7. Show source snippets
8. Capture thumbs-up / thumbs-down feedback
9. Record response latency for product analytics

## Product metrics

### North Star Metric

**Question Resolution Rate** = % of questions resolved without a follow-up search or human escalation.

### Supporting metrics

| Metric | Why it matters |
|---|---|
| Grounded answer rate | Trustworthiness |
| Retrieval Precision@K | Retrieval quality |
| Answer relevance | Response usefulness |
| Positive feedback rate | User satisfaction signal |
| Task completion rate | Product value |
| Median response latency | UX performance |
| Cost per resolved question | Unit economics |
| Escalation rate | Workflow effectiveness |

## Architecture

```text
                         ┌───────────────────────────┐
                         │       Streamlit UI        │
                         │ Question + Feedback       │
                         └─────────────┬─────────────┘
                                       │
                                       ▼
                         ┌───────────────────────────┐
                         │ Query normalization       │
                         └─────────────┬─────────────┘
                                       │
                                       ▼
                         ┌───────────────────────────┐
                         │ Semantic retrieval        │
                         │ Chroma + embeddings      │
                         └─────────────┬─────────────┘
                                       │ top-K
                                       ▼
                         ┌───────────────────────────┐
                         │ Lightweight reranker      │
                         │ semantic + lexical score │
                         └─────────────┬─────────────┘
                                       │ top-R
                                       ▼
                         ┌───────────────────────────┐
                         │ Grounded prompt + LLM     │
                         └─────────────┬─────────────┘
                                       │
                                       ▼
                         ┌───────────────────────────┐
                         │ Answer + source snippets  │
                         └─────────────┬─────────────┘
                                       │
                        ┌──────────────┴──────────────┐
                        ▼                             ▼
               Feedback telemetry              Evaluation set
```

## Key product decisions

### Why RAG?

A general-purpose LLM should not be treated as the source of truth for internal policy questions. Retrieval makes the answer depend on an explicit knowledge corpus.

### Why show citations?

Trust is a product requirement. Users need to understand **where an answer came from** before acting on it.

### Why add reranking?

Pure vector similarity is useful but not always sufficient. A second relevance signal can improve the quality of the final context while keeping the mechanism understandable.

### Why capture feedback?

The first launch is not the end of the product loop. Feedback creates a path from real user behavior to a prioritized evaluation and roadmap backlog.

## Evaluation strategy

The repository includes a small **golden test set** in `data/eval_questions.json`.

The current baseline measures:

- Whether the answer contains expected answer signals
- Whether at least one expected source is retrieved
- Response latency

### Next evaluation layer

Add a larger golden set and track:

- Retrieval Precision@K / Recall@K
- Answer correctness
- Groundedness / faithfulness
- Hallucination rate
- Cost/query
- Latency p50 / p95
- Human preference / CSAT

## Roadmap

### V1 — Grounded RAG
Semantic retrieval + citations + safe fallback.

### V2 — Retrieval quality
Metadata filters, query expansion, learned reranking, chunking experiments.

### V3 — AI evaluation
Golden dataset, offline evaluation, regression testing, quality/cost dashboards.

### V4 — Agentic workflows
LangGraph orchestration for multi-step questions, tool use, approval flows, and human-in-the-loop escalation.

### V5 — Enterprise readiness
Authentication, access-controlled retrieval, audit logs, PII controls, observability, and model/version governance.

## Repository structure

```text
.
├── app.py
├── app/
│   ├── analytics.py
│   └── rag.py
├── data/
│   ├── company_handbook.md
│   └── eval_questions.json
├── tests/
│   └── test_rag.py
├── evaluate.py
├── ingest.py
├── requirements.txt
├── .env.example
└── README.md
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your OpenAI API key to `.env`.

Index the sample knowledge base:

```bash
python ingest.py
```

Launch:

```bash
streamlit run app.py
```

Run tests:

```bash
pytest -q
```

Run the evaluation harness:

```bash
python evaluate.py
```

## Portfolio positioning

This project demonstrates more than implementation. It shows how to think about an AI product across:

**Problem framing → user needs → MVP scope → retrieval architecture → trust → metrics → evaluation → feedback → roadmap**

### Relevant skills

**Product:** Product Discovery · PRD · MVP · Product Strategy · Roadmapping · Prioritization · Product Analytics · Experimentation · GTM

**AI:** GenAI · LLMs · RAG · Retrieval · AI Evaluation · Prompt Engineering · Agentic AI roadmap

**Technical:** Python · LangChain · OpenAI · Chroma · Vector Search · Streamlit

## Disclaimer

The included handbook contains synthetic demo data. Never upload confidential employer data to this repository.
