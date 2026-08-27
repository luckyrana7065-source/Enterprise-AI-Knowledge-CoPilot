import streamlit as st
from app.analytics import log_feedback, summarize_feedback
from app.rag import answer_question

st.set_page_config(page_title="Enterprise AI Knowledge Copilot", page_icon="📚", layout="wide")

st.title("📚 Enterprise AI Knowledge Copilot")
st.caption("Grounded answers over your internal knowledge base — with sources, feedback, and product-quality telemetry.")

with st.sidebar:
    st.subheader("Product health")
    summary = summarize_feedback()
    st.metric("Questions rated", summary["count"])
    if summary["positive_rate"] is not None:
        st.metric("Positive feedback", f"{summary['positive_rate']*100:.0f}%")
    if summary["avg_latency_ms"] is not None:
        st.metric("Avg. response latency", f"{summary['avg_latency_ms']:.0f} ms")
    st.divider()
    st.write("**Design principles**")
    st.write("• Ground every answer in retrieved context")
    st.write("• Show sources for trust")
    st.write("• Capture user feedback")
    st.write("• Optimize quality, latency, and cost together")

question = st.text_input("Ask a question", placeholder="What is the parental leave policy?")

if question:
    with st.spinner("Searching the knowledge base…"):
        result = answer_question(question)

    st.subheader("Answer")
    st.write(result["answer"])
    st.caption(f"Retrieved {result['retrieved_count']} candidates → reranked to {len(result['sources'])} sources | {result['latency_ms']} ms")

    if result["sources"]:
        with st.expander("Sources"):
            for idx, source in enumerate(result["sources"], start=1):
                page = f" · p. {source['page']}" if source["page"] else ""
                st.markdown(f"**{idx}. {source['source']}{page}**")
                st.write(source["snippet"] + "…")
    else:
        st.warning("No supporting sources were retrieved.")

    cols = st.columns(2)
    if cols[0].button("👍 Helpful", use_container_width=True):
        log_feedback(question, result["answer"], "up", result["latency_ms"])
        st.success("Feedback captured.")
    if cols[1].button("👎 Not helpful", use_container_width=True):
        log_feedback(question, result["answer"], "down", result["latency_ms"])
        st.info("Feedback captured — this is a signal for future evaluation and iteration.")
