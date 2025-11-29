# agentic_rag.py

import os
from langchain_core.tools import Tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableMap
from langchain_community.llms import Ollama

from rag_pipeline import RAGPipeline


class AgenticRAGPipeline(RAGPipeline):

    def __init__(self, pdf_folder="data", db_path="faiss_index"):
        super().__init__(pdf_folder, db_path)
        self.llm = Ollama(model="llama3.1")

    def rag_search(self, query):
        db = self.load_vector_store()
        retriever = db.as_retriever(search_kwargs={"k": 5})
        docs = retriever.invoke(query)

        if not docs:
            return "No relevant context found."

        return "\n\n".join(d.page_content for d in docs)

    def answer_agentic(self, query):
        """Modern agentic RAG using RunnableMap (correct LC design)."""

        # Tool wrapper
        rag_tool = Tool(
            name="search_pdfs",
            func=self.rag_search,
            description="Searches the PDF knowledge base and returns relevant text."
        )

        # Prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are an agentic RAG assistant.\n"
             "You ALWAYS call the 'search_pdfs' tool to retrieve context.\n"
             "Use ONLY the context to answer. If answer is not in context, say 'I don't know'."),
            ("user", "Question: {question}\n\nContext:\n{context}")
        ])

        # Correct Runnable graph
        pipeline = (
            RunnableMap({
                "question": lambda x: x,
                "context": lambda x: rag_tool.run(x)
            })
            | prompt
            | self.llm
        )

        return pipeline.invoke(query)
