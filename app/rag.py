import os
from pathlib import Path
from typing import List, Dict, Any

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
TOP_K = int(os.getenv("TOP_K", "5"))
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-5")

SYSTEM_PROMPT = """
You are an enterprise knowledge assistant.

Rules:
1. Answer only from the supplied context.
2. If the context does not support the answer, say: "I don't have enough information in the knowledge base to answer that confidently."
3. Never invent policies, numbers, dates, or procedures.
4. Cite supporting sources using [Source: filename, page N] when page metadata is available.
5. Prefer concise, actionable answers.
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
    return splitter.split_documents(documents)


def index_documents(data_dir: str = "data") -> int:
    documents = load_documents(data_dir)
    if not documents:
        raise ValueError(f"No supported documents found in {data_dir}/")
    chunks = chunk_documents(documents)
    vectorstore = get_vectorstore()
    vectorstore.add_documents(chunks)
    return len(chunks)


def format_context(docs: List[Document]) -> str:
    blocks = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        page_text = f", page {page + 1}" if isinstance(page, int) else ""
        blocks.append(f"[Source: {source}{page_text}]\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def answer_question(question: str) -> Dict[str, Any]:
    vectorstore = get_vectorstore()
    docs = vectorstore.similarity_search(question, k=TOP_K)
    context = format_context(docs)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
    ])
    model = ChatOpenAI(model=CHAT_MODEL, temperature=0)
    chain = prompt | model
    response = chain.invoke({"context": context, "question": question})

    return {
        "answer": response.content,
        "sources": [
            {
                "source": d.metadata.get("source", "unknown"),
                "page": (d.metadata.get("page") + 1) if isinstance(d.metadata.get("page"), int) else None,
                "snippet": d.page_content[:240].replace("\n", " "),
            }
            for d in docs
        ],
    }
