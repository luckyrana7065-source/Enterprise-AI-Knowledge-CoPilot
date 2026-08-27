from langchain_core.documents import Document
from app.rag import hybrid_rerank, lexical_score, rewrite_query


def test_rewrite_query_normalizes_whitespace():
    assert rewrite_query("  parental   leave  ") == "parental leave"


def test_lexical_score_rewards_shared_terms():
    assert lexical_score("parental leave", "Parental leave is sixteen weeks") > 0


def test_reranker_prioritizes_lexically_relevant_doc():
    docs = [
        Document(page_content="The office cafeteria serves lunch at noon."),
        Document(page_content="Parental leave is available for eligible employees."),
    ]
    ranked = hybrid_rerank("parental leave", docs, top_k=1)
    assert "Parental leave" in ranked[0].page_content
