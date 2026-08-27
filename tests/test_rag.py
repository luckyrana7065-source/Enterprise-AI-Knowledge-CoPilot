from app.rag import chunk_documents, format_context
from langchain_core.documents import Document


def test_chunking_creates_multiple_chunks():
    docs = [Document(page_content="A " * 1500, metadata={"source": "demo.md"})]
    chunks = chunk_documents(docs)
    assert len(chunks) > 1


def test_context_has_source_metadata():
    docs = [Document(page_content="hello", metadata={"source": "demo.md"})]
    context = format_context(docs)
    assert "[Source: demo.md]" in context
    assert "hello" in context
