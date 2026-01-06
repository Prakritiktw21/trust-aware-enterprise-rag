import os
import streamlit as st
from rag_pipeline import load_pdfs, chunk_docs, build_vector_store, run_rag

st.set_page_config(page_title="Trust-Aware Enterprise RAG", layout="wide")

st.title("Trust-Aware Enterprise Document Assistant")
st.caption("Faithfulness measures semantic grounding of the answer in retrieved documents.")



@st.cache_resource
def load_system():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # Change this to your actual folder name if different
    DOC_FOLDER = os.path.join(BASE_DIR, "Docs")

    if not os.path.exists(DOC_FOLDER):
        st.error(f"Document folder not found: {DOC_FOLDER}")
        st.stop()

    st.write(f"Loading documents from: `{DOC_FOLDER}`")

    docs = load_pdfs(DOC_FOLDER)
    chunks = chunk_docs(docs)
    db = build_vector_store(chunks)
    return db


db = load_system()

query = st.text_input("Ask a question about internal documents:")

if query:
    with st.spinner("Thinking..."):
        result = run_rag(query, db)

    st.subheader("Answer")
    st.write(result["answer"])

    st.subheader("Sources")
    for s in result["sources"].split(";"):
        st.write("•", s.strip())

    st.subheader("Metadata")
    st.json({
        "domain": result["domain"],
        "risk_confidence": result["risk_confidence"],
        "faithfulness": result["faithfulness"],
        "flags": result["flags"]
    })
