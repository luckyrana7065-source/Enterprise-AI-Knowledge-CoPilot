import os
import csv
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from app.rag import answer_question

load_dotenv()

st.set_page_config(page_title="Enterprise AI Knowledge Copilot", page_icon="🧠", layout="wide")

FEEDBACK_FILE = Path("feedback.csv")

st.title("🧠 Enterprise AI Knowledge Copilot")
st.caption("Ask questions over your internal knowledge base with grounded answers and source citations.")

with st.sidebar:
    st.subheader("Product Controls")
    st.write("**Retrieval:** semantic top-k search")
    st.write("**Grounding:** answer only from retrieved context")
    st.write("**Embeddings:** OpenAI")
    st.write("**Vector store:** Chroma")
    st.divider()
    st.info("For demo use only. Do not upload confidential company data.")

if "history" not in st.session_state:
    st.session_state.history = []

question = st.chat_input("Ask a question about the knowledge base...")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the knowledge base..."):
            try:
                result = answer_question(question)
                answer = result["answer"]
                st.write(answer)

                st.markdown("#### Sources")
                for i, src in enumerate(result["sources"], start=1):
                    page = f" — p. {src['page']}" if src["page"] else ""
                    with st.expander(f"{i}. {src['source']}{page}"):
                        st.caption(src["snippet"] + "…")

                c1, c2, _ = st.columns([1, 1, 6])
                with c1:
                    if st.button("👍", key=f"up_{len(st.session_state.history)}"):
                        _write_feedback(question, answer, 1)
                        st.toast("Feedback captured")
                with c2:
                    if st.button("👎", key=f"down_{len(st.session_state.history)}"):
                        _write_feedback(question, answer, 0)
                        st.toast("Feedback captured")

                st.session_state.history.append({"question": question, "answer": answer})
            except Exception as exc:
                st.error(f"The copilot could not answer this request: {exc}")


def _write_feedback(question: str, answer: str, rating: int) -> None:
    exists = FEEDBACK_FILE.exists()
    with FEEDBACK_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(["timestamp", "question", "answer", "rating"])
        writer.writerow([datetime.now(timezone.utc).isoformat(), question, answer, rating])
