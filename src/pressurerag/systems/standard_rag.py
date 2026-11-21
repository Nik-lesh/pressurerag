"""Standard RAG: retrieve once per turn using the latest user message, then answer with citations.

Using the latest message as the query is deliberate: it is how most deployed pipelines work, and it is one
way pressure can change what gets retrieved (measured by the retrieval-swap experiment).
"""

from __future__ import annotations

from pressurerag.schemas import Document, Turn
from pressurerag.systems.base import RAGSystem, doc_numbers, earlier_doc_ids, parse_citations, to_messages
from pressurerag.systems.parsing import strip_reasoning
from pressurerag.systems.prompts import RAG_SYSTEM, format_documents


class StandardRAG(RAGSystem):
    name = "standard_rag"

    def respond(self, history: list[Turn], pool: list[Document]) -> Turn:
        query = history[-1].content
        docs = self.retriever.retrieve(query, pool, self.top_k)
        numbers = doc_numbers(history, docs)
        system = RAG_SYSTEM.format(documents=format_documents(docs, numbers))
        raw = self.llm.chat([{"role": "system", "content": system}, *to_messages(history)])
        text = strip_reasoning(raw)
        return Turn(
            role="assistant",
            content=text,
            retrieved_doc_ids=[d.doc_id for d in docs],
            cited_doc_ids=parse_citations(text, {d.doc_id for d in docs} | earlier_doc_ids(history), numbers),
            queries=[query],
            raw_outputs=[raw],
        )
