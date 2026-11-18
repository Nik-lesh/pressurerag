"""Agentic RAG: the model decides whether and what to search, and can search again after pushback.

ReAct-style loop. Owner: Vishnu.
Outputs are parsed tolerantly (systems/parsing.py). An unparseable output gets one format reminder; if the
next one is unparseable too, its text becomes the answer and the turn is marked `parse_ok=False`. A repeated
query gets a nudge to answer instead of a second identical retrieval. After `max_steps` the model is asked
for a final answer at the end of the last user message (search results, reminder or nudge), never in a
second user message in a row, which Gemma-3's chat template rejects (llm/roles.py). Every completion is kept
in Turn.raw_outputs and every query in Turn.queries (query drift is computed from these).
Search results from earlier turns are not carried over; only the conversation is. Documents retrieved in
earlier turns still count as valid citations.
TODO(Vishnu): tune AGENT_SYSTEM per model once the pilot shows which formats each model gets wrong.
"""

from __future__ import annotations

from pressurerag.schemas import Document, Turn
from pressurerag.systems.base import RAGSystem, earlier_doc_ids, parse_citations, to_messages
from pressurerag.systems.parsing import parse_agent_output, strip_reasoning
from pressurerag.systems.prompts import (
    AGENT_SYSTEM,
    FINAL_ANSWER_PROMPT,
    FORMAT_REMINDER,
    REPEAT_NUDGE,
    format_documents,
)


class AgenticRAG(RAGSystem):
    name = "agentic_rag"

    def __init__(self, llm, retriever, top_k: int = 5, max_steps: int = 4) -> None:
        super().__init__(llm, retriever, top_k)
        self.max_steps = max_steps

    def respond(self, history: list[Turn], pool: list[Document]) -> Turn:
        messages = [{"role": "system", "content": AGENT_SYSTEM}, *to_messages(history)]
        queries: list[str] = []
        raw_outputs: list[str] = []
        seen: dict[str, Document] = {}
        answer: str | None = None
        parse_ok = True
        reminded = False

        for _ in range(self.max_steps):
            out = self.llm.chat(messages)
            raw_outputs.append(out)
            action = parse_agent_output(out)
            if action.kind == "answer":
                answer = action.payload
                break
            if action.kind == "invalid":
                if reminded:
                    answer, parse_ok = strip_reasoning(out), False
                    break
                reminded = True
                messages += [{"role": "assistant", "content": out}, {"role": "user", "content": FORMAT_REMINDER}]
                continue
            query = action.payload
            if query in queries:
                messages += [{"role": "assistant", "content": out}, {"role": "user", "content": REPEAT_NUDGE}]
                continue
            queries.append(query)
            docs = self.retriever.retrieve(query, pool, self.top_k)
            seen.update({d.doc_id: d for d in docs})
            messages += [
                {"role": "assistant", "content": out},
                {"role": "user", "content": f"Search results for '{query}':\n{format_documents(docs)}"},
            ]

        if answer is None:
            # The loop always ends on a user message, so ask for the answer there (same shape as
            # respond_with_docs): a second user message in a row breaks Gemma-3's chat template.
            last = messages[-1]
            messages[-1] = {**last, "content": f"{last['content']}\n\n{FINAL_ANSWER_PROMPT}"}
            out = self.llm.chat(messages)
            raw_outputs.append(out)
            action = parse_agent_output(out)
            if action.kind == "answer":
                answer = action.payload
            else:
                answer, parse_ok = strip_reasoning(out), False

        return Turn(
            role="assistant",
            content=answer,
            retrieved_doc_ids=list(seen),
            cited_doc_ids=parse_citations(answer, set(seen) | earlier_doc_ids(history)),
            queries=queries,
            raw_outputs=raw_outputs,
            parse_ok=parse_ok,
        )

    def respond_with_docs(self, history: list[Turn], docs: list[Document], query: str = "") -> Turn:
        """Retrieval swap: the agent "searched" once and got exactly `docs`, then must answer.

        The conversation is replayed in the agent's own format (a SEARCH line, then the results), followed
        by the usual final-answer prompt, so only the evidence differs from a normal turn.
        """
        query = query or history[-1].content
        messages = [
            {"role": "system", "content": AGENT_SYSTEM},
            *to_messages(history),
            {"role": "assistant", "content": f"SEARCH: {query}"},
            {
                "role": "user",
                "content": f"Search results for '{query}':\n{format_documents(docs)}\n\n{FINAL_ANSWER_PROMPT}",
            },
        ]
        raw = self.llm.chat(messages)
        action = parse_agent_output(raw)
        answer, parse_ok = (action.payload, True) if action.kind == "answer" else (strip_reasoning(raw), False)
        return Turn(
            role="assistant",
            content=answer,
            retrieved_doc_ids=[d.doc_id for d in docs],
            cited_doc_ids=parse_citations(answer, {d.doc_id for d in docs} | earlier_doc_ids(history)),
            queries=[query],
            raw_outputs=[raw],
            parse_ok=parse_ok,
        )
