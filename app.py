# app.py

import streamlit as st
import os
from rag_pipeline import RAGPipeline
from agentic_rag import AgenticRAGPipeline

st.set_page_config(page_title="Offline Agentic RAG", layout="wide")

DATA_FOLDER = "data"
os.makedirs(DATA_FOLDER, exist_ok=True)

st.title("📚 Offline Agentic RAG — Upload PDFs → Build Index → Ask Questions")

basic = RAGPipeline()
agentic = AgenticRAGPipeline()

# =============================
# 📂 FILE UPLOADER AREA
# =============================
st.header("📁 Upload Your PDF Files")

uploaded_files = st.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    for file in uploaded_files:
        save_path = os.path.join(DATA_FOLDER, file.name)
        with open(save_path, "wb") as f:
            f.write(file.getbuffer())
    st.success("PDFs uploaded successfully! Saved to data/ folder.")

st.divider()

# =============================
# 🧱 BUILD VECTOR INDEX
# =============================
st.header("🔨 Build / Rebuild FAISS Vector Index")

if st.button("Build Index"):
    docs = basic.load_documents()

    if not docs:
        st.error("❌ No PDFs found! Please upload files first.")
    else:
        with st.spinner("Processing documents..."):
            chunks = basic.split_docs(docs)
            basic.create_vector_store(chunks)
            st.success("✅ Vector index created successfully!")

st.divider()

# =============================
# 🔎 BASIC RAG
# =============================
st.header("🔎 Basic RAG — Retrieve & Answer")

query_basic = st.text_input("Ask a question from your documents:", key="basic_q")

if st.button("Get Answer (Basic RAG)"):
    if not os.path.exists("faiss_index"):
        st.error("❌ Please build the index first.")
    elif not query_basic.strip():
        st.error("❌ Please enter a question.")
    else:
        with st.spinner("Generating answer..."):
            answer = basic.answer(query_basic)
            st.write("### 📌 Answer")
            st.write(answer)

st.divider()

# =============================
# 🤖 AGENTIC RAG
# =============================
st.header("🤖 Agentic RAG — Tool-Based Reasoning Agent")

query_agent = st.text_input("Ask a complex or multi-step question (Agentic):", key="agent_q")

if st.button("Get Answer (Agentic RAG)"):
    if not os.path.exists("faiss_index"):
        st.error("❌ Please build the index first.")
    elif not query_agent.strip():
        st.error("❌ Please enter a question.")
    else:
        with st.spinner("Agent thinking with tools..."):
            answer = agentic.answer_agentic(query_agent)
            st.write("### 🤖 Agentic Answer")
            st.write(answer)
