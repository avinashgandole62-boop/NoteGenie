"""
Streamlit UI - Question Generator + Agentic Q&A
"""
import os
import streamlit as st

st.set_page_config(page_title="Notes AI", page_icon="📚", layout="wide")

from config.settings import UPLOAD_DIR, check_keys
from core.ingest import ingest_pdf, get_vectorstore
from core.generator import generate_all
from core.graph import ask

st.title("📚 Notes AI - Question Generator & Q&A")
st.caption("PDF upload kara → Questions tayar kara → Document varun prashn vichara")

# Sidebar
with st.sidebar:
    st.header("⚙️ Status")
    missing = check_keys()
    if missing:
        st.error(f"Missing keys: {missing}")
    else:
        st.success("✅ All keys set")

# ============ TAB 1: Upload & Generate ============
tab1, tab2 = st.tabs(["📄 Upload & Generate Questions", "💬 Ask Questions"])

with tab1:
    st.header("Step 1: PDF Upload")
    uploaded = st.file_uploader("College notes / Textbook PDF", type=["pdf"])

    if uploaded:
        save_path = os.path.join(UPLOAD_DIR, uploaded.name)
        with open(save_path, "wb") as f:
            f.write(uploaded.getbuffer())
        st.success(f"Saved: {uploaded.name}")

        if st.button("📥 Ingest PDF (process)"):
            with st.spinner("Processing PDF... (first time 1-2 min)"):
                n = ingest_pdf(save_path, collection_name="notes")
            st.success(f"✅ {n} chunks stored in vector DB")

    st.markdown("---")
    st.header("Step 2: Generate Questions")

    col1, col2, col3 = st.columns(3)
    n_mcq = col1.number_input("MCQs", 1, 15, 5)
    n_short = col2.number_input("Short Answers", 1, 10, 3)
    n_long = col3.number_input("Long Answers", 1, 5, 2)

    topic = st.text_input("Topic filter (optional)", placeholder="e.g., photosynthesis")

    if st.button("🚀 Generate Questions"):
        with st.spinner("Generating... (LLM processing)"):
            try:
                vs = get_vectorstore("notes")
                result = generate_all(vs, n_mcq, n_short, n_long, query=topic)

                st.subheader("📝 MCQs")
                for i, q in enumerate(result["mcqs"], 1):
                    st.markdown(f"**Q{i}.** {q.get('question','')}")
                    for opt, txt in q.get("options", {}).items():
                        st.markdown(f"  - **{opt}.** {txt}")
                    st.caption(
                        f"✅ Answer: {q.get('correct_answer','?')} | "
                        f"Difficulty: {q.get('difficulty','?')} | "
                        f"_{q.get('explanation','')}_"
                    )
                    st.markdown("---")

                st.subheader("✏️ Short Answers")
                for i, q in enumerate(result["short_answers"], 1):
                    st.markdown(f"**Q{i}.** {q.get('question','')}")
                    st.info(q.get("answer", ""))
                    st.caption(f"Difficulty: {q.get('difficulty','?')}")

                st.subheader("📖 Long Answers")
                for i, q in enumerate(result["long_answers"], 1):
                    st.markdown(f"**Q{i}.** {q.get('question','')}")
                    st.info(q.get("answer", ""))
                    st.caption(f"Difficulty: {q.get('difficulty','?')}")
            except Exception as e:
                st.error(f"Error: {e}")

# ============ TAB 2: Q&A with Agentic fallback ============
with tab2:
    st.header("💬 Ask Questions")
    st.caption("Document madhe nasel tar internet varun search hoil (citations sobat)")

    if "history" not in st.session_state:
        st.session_state.history = []

    user_q = st.text_input("Tumcha prashn:", placeholder="e.g., What is photosynthesis?")

    if st.button("🔍 Ask") and user_q.strip():
        with st.spinner("Searching document + grading + answering..."):
            try:
                result = ask(user_q.strip())
                st.session_state.history.append({
                    "q": user_q,
                    "a": result["answer"],
                    "cites": result["citations"],
                    "web": result["used_web"],
                })
            except Exception as e:
                st.error(f"Error: {e}")

    for item in reversed(st.session_state.history):
        st.markdown(f"### ❓ {item['q']}")
        if item["web"]:
            st.warning("🌐 Answer from WEB (document madhe nahi sapadla)")
        else:
            st.success("📄 Answer from DOCUMENT")
        st.markdown(item["a"])

        if item["cites"]:
            with st.expander("📌 Citations"):
                for c in item["cites"]:
                    if c["type"] == "document":
                        st.markdown(f"- 📄 **{c['source']}** — Page {c['page']}")
                        st.caption(f"  _{c['snippet']}..._")
                    else:
                        st.markdown(f"- 🌐 [{c['title']}]({c['url']})")
        st.markdown("---")