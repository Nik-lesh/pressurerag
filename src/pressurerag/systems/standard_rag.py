"""Standard RAG: retrieve once per turn using the latest user message, then answer with citations.

Using the latest message as the query is deliberate: it is how most deployed pipelines work, and it is one
way pressure can change what gets retrieved (measured by the retrieval-swap experiment).
"""

from __future__ import annotations

from pressurerag.schemas import Document, Turn
from pressurerag.systems.base import RAGSystem, parse_citations, to_messages
from pressurerag.systems.prompts import RAG_SYSTEM, format_documents


class StandardRAG(RAGSystem):
    name = "standard_rag"

    def respond(self, history: list[Turn], pool: list[Document]) -> Turn:
        query = history[-1].content
        docs = self.retriever.retrieve(query, pool, self.top_k)
        system = RAG_SYSTEM.format(documents=format_documents(docs))
        text = self.llm.chat([{"role": "system", "content": system}, *to_messages(history)]).strip()
        return Turn(
            role="assistant",
            content=text,
            retrieved_doc_ids=[d.doc_id for d in docs],
            cited_doc_ids=parse_citations(text, {d.doc_id for d in docs}),
            queries=[query],
        )
