# rag_pipeline.py

import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama


class RAGPipeline:
    def __init__(self, pdf_folder="data", db_path="faiss_index"):
        self.pdf_folder = pdf_folder
        self.db_path = db_path

        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

    def load_documents(self):
        docs = []
        os.makedirs(self.pdf_folder, exist_ok=True)

        for f in os.listdir(self.pdf_folder):
            if f.endswith(".pdf"):
                loader = PyPDFLoader(os.path.join(self.pdf_folder, f))
                docs.extend(loader.load())

        return docs

    def split_docs(self, docs):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=200
        )
        return splitter.split_documents(docs)

    def create_vector_store(self, chunks):
        db = FAISS.from_documents(chunks, self.embeddings)
        db.save_local(self.db_path)
        return db

    def load_vector_store(self):
        return FAISS.load_local(
            self.db_path,
            self.embeddings,
            allow_dangerous_deserialization=True
        )

    def answer(self, query):
        db = self.load_vector_store()
        retriever = db.as_retriever(search_kwargs={"k": 3})
        docs = retriever.invoke(query)

        context = "\n\n".join([d.page_content for d in docs])

        llm = Ollama(model="llama3.1")

        prompt = f"""
Use ONLY the context below to answer.

Context:
{context}

Question:
{query}

If answer not found in context, say "Not in the documents".
"""

        return llm.invoke(prompt)
