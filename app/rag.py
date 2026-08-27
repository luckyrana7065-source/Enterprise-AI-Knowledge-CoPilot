import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader

load_dotenv()

CHROMA_DIR = os.getenv("CHROMA_DIR", ".chroma")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "enterprise_knowledge")
TOP_K = int(os.getenv("TOP_K", "8"))
RERANK_K = int(os.getenv("RERANK_K", "5"))
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-5")

SYSTEM_PROMPT = """
You are an enterprise knowledge copilot.

You MUST answer only from the supplied context.
If the context does not support the answer, say:
"I don't have enough information in the knowledge base to answer that confidently."
Never invent policies, numbers, dates, people, or procedures.
Prefer concise, actionable answers.
When you use a source, preserve its citation label in the answer, e.g. [Source: handbook.md].
"""


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=EMBEDDING_MODEL)


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
    )


def load_documents(data_dir: str = "data") -> List[Document]:
    docs: List[Document] = []
    for path in sorted(Path(data_dir).glob("**/*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                loaded = PyPDFLoader(str(path)).load()
            elif suffix in {".txt", ".md"}:
                loaded = TextLoader(str(path), encoding="utf-8").load()
            else:
                continue
            for doc in loaded:
                doc.metadata["source"] = path.name
                doc.metadata["file_type"] = suffix.lstrip(".")
            docs.extend(loaded)
        except Exception as exc:
            raise RuntimeError(f"Could not load {path}: {exc}") from exc
    return docs


def chunk_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for idx, doc in enumerate(chunks):
        doc.metadata["chunk_id"] = idx
    return chunks


def index_documents(data_dir: str = "data", reset: bool = False) -> int:
    documents = load_documents(data_dir)
    if not documents:
        raise ValueError(f"No supported documents found in {data_dir}/")
    chunks = chunk_documents(documents)
    vectorstore = get_vectorstore()
    if reset:
        try:
            vectorstore.delete_collection()
        except Exception:
            pass
        vectorstore = get_vectorstore()
    vectorstore.add_documents(chunks)
    return len(chunks)


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def lexical_score(query: str, text: str) -> float:
    q = set(tokenize(query))
    t = tokenize(text)
    if not q or not t:
        return 0.0
    matches = sum(1 for token in t if token in q)
    return matches / max(len(q), 1)


def hybrid_rerank(question: str, docs: List[Document], top_k: int = RERANK_K) -> List[Document]:
    """Lightweight reranker combining semantic rank and lexical overlap.

    This is intentionally dependency-light for a portfolio project. The interface can
    later be swapped for a learned cross-encoder/reranker without changing callers.
    """
    scored: List[Tuple[float, Document]] = []
    for rank, doc in enumerate(docs):
        semantic_component = 1.0 / (rank + 1)
        lexical_component = lexical_score(question, doc.page_content)
        score = 0.75 * semantic_component + 0.25 * lexical_component
        doc.metadata["rerank_score"] = round(score, 4)
        scored.append((score, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[:top_k]]


def rewrite_query(question: str) -> str:
    """Minimal deterministic query cleanup for an MVP.

    Keeps the baseline transparent; an LLM query-rewriter can be plugged in later.
    """
    normalized = re.sub(r"\s+", " ", question.strip())
    return normalized


def format_context(docs: List[Document]) -> str:
    blocks = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        page_text = f", page {page + 1}" if isinstance(page, int) else ""
        blocks.append(f"[Source: {source}{page_text}]\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def answer_question(question: str) -> Dict[str, Any]:
    started = time.perf_counter()
    rewritten = rewrite_query(question)
    vectorstore = get_vectorstore()
    initial_docs = vectorstore.similarity_search(rewritten, k=TOP_K)
    docs = hybrid_rerank(rewritten, initial_docs, top_k=RERANK_K)

    if not docs:
        return {
            "answer": "I don't have enough information in the knowledge base to answer that confidently.",
            "sources": [],
            "retrieved_count": 0,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }

    context = format_context(docs)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
    ])
    model = ChatOpenAI(model=CHAT_MODEL, temperature=0)
    response = (prompt | model).invoke({"context": context, "question": rewritten})
    content = response.content if isinstance(response.content, str) else str(response.content)

    return {
        "answer": content,
        "rewritten_query": rewritten,
        "sources": [
            {
                "source": d.metadata.get("source", "unknown"),
                "page": (d.metadata.get("page") + 1) if isinstance(d.metadata.get("page"), int) else None,
                "snippet": d.page_content[:320].replace("\n", " "),
                "rerank_score": d.metadata.get("rerank_score"),
            }
            for d in docs
        ],
        "retrieved_count": len(initial_docs),
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
    }
