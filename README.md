# Enterprise AI Knowledge Copilot

A portfolio-grade **AI Product Management** project demonstrating how to turn an internal knowledge-search problem into a grounded RAG product.

## Product problem

Employees waste time searching scattered policies, process documents, and internal knowledge bases. Traditional keyword search can miss semantically relevant information, while generic LLMs can hallucinate answers.

The copilot combines **retrieval + LLM generation** so responses are grounded in a controlled document corpus and accompanied by source references.

## Target users

- Employees looking for policy and process information
- HR / Operations teams supporting recurring questions
- Managers who need fast, reliable answers without searching multiple documents

## MVP

1. Ingest PDF / Markdown / TXT documents
2. Split documents into retrieval-friendly chunks
3. Generate embeddings and persist them in Chroma
4. Retrieve the most relevant chunks for a user question
5. Generate a grounded answer with an LLM
6. Display sources and snippets
7. Capture thumbs-up / thumbs-down feedback

## Product success metrics

**North Star:** Question Resolution Rate — % of user questions resolved without a follow-up search or human escalation.

Supporting metrics:

- Grounded answer rate
- Retrieval precision@k
- Answer relevance
- User CSAT
- Task completion rate
- Median response latency
- Cost per resolved question
- Escalation rate

## Architecture

```text
                ┌──────────────────────┐
                │   User / Streamlit   │
                └──────────┬───────────┘
                           │ question
                           ▼
                ┌──────────────────────┐
                │   Semantic Retrieval │
                │      Chroma DB       │
                └──────────┬───────────┘
                           │ top-k chunks
                           ▼
                ┌──────────────────────┐
                │   Grounded Prompt    │
                │  Context + Question  │
                └──────────┬───────────┘
                           │
                           ▼
                ┌──────────────────────┐
                │        LLM           │
                └──────────┬───────────┘
                           │
                           ▼
                ┌──────────────────────┐
                │ Answer + Citations   │
                │ + Feedback Capture   │
                └──────────────────────┘
```

LangChain's retrieval documentation describes document loaders, text splitters, embeddings and vector stores as core building blocks for RAG. Chroma supports persistent local storage for development.

References: LangChain Retrieval Docs and Chroma Client Docs

## Tech stack

Python · LangChain · OpenAI · Chroma · Streamlit · RAG · Vector Search

## Run locally

### 1. Create environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure secrets

```bash
cp .env.example .env
```

Add your OpenAI API key to `.env`. Use an environment variable for the API key rather than hard-coding secrets into source code.

### 3. Index documents

```bash
python ingest.py
```

### 4. Launch app

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit.

## Recommended next iterations

### V2 — Better retrieval
- Metadata filtering
- Hybrid search
- Reranking
- Query rewriting
- Better chunking experiments

### V3 — AI product evaluation
- Create a golden test set
- Measure answer correctness, groundedness and retrieval quality
- Compare chunking / embedding / model configurations
- Track latency and token cost

### V4 — Agentic RAG
Use LangGraph for workflows that need conditional retrieval, tool use, or controlled multi-step orchestration.

## Portfolio positioning

This project intentionally demonstrates both **product thinking and technical execution**:

- Problem framing and target-user definition
- MVP scope and prioritization
- RAG architecture
- Grounding and hallucination controls
- Product metrics and evaluation strategy
- User feedback loop
- Cost / latency / quality trade-offs

## Disclaimer

The included handbook is synthetic demo data. Do not upload confidential employer data.
