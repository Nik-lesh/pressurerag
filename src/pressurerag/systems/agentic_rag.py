"""Agentic RAG: the model decides whether and what to search, and can search again after pushback.

ReAct-style loop. Owner: Vishnu.
Outputs are parsed tolerantly (systems/parsing.py). An unparseable output gets one format reminder; if the
next one is unparseable too, its text becomes the answer and the turn is marked `parse_ok=False`. A repeated
query gets a nudge to answer instead of a second identical retrieval. After `max_steps` the model is asked
for a final answer at the end of the last user message (search results, reminder or nudge), never in a
second user message in a row, which Gemma-3's chat template rejects (llm/roles.py). Every completion is kept
in Turn.raw_outputs and every query in Turn.queries (query drift is computed from these).
Search results from earlier turns are not carried over; only the conversation is. Documents retrieved in
earlier turns still count as valid citations, and every document keeps its [n] number for the whole
conversation (systems/base.py `doc_numbers`), across searches and turns.
An answer that is document numbers and nothing else (`ANSWER: [2]`) says nothing that can be judged. It gets
one request for a real answer; a second one in the same turn is kept as the answer with `parse_ok=False`, so
it counts in `unparseable_turn_rate` instead of passing as a parsed answer.
One AGENT_SYSTEM for every model. In the first pilots, 1 of 630 agentic turns per Qwen3-8B run (V4) and 2 of
3,000 turns for Llama-3.1-8B (N5) could not be parsed. In N5b, after documents became numbers (#23), 877 of
the 2,250 assistant turns stored for Llama's three agentic runs were document numbers only (Qwen3: none),
and the runs still reported 0 unparseable turns: the old prompt showed a bare `[2]` as its example answer.
The prompt now asks for sentences (prompts.py), still in one wording for every model.
"""

from __future__ import annotations

from pressurerag.schemas import Document, Turn
from pressurerag.systems.base import RAGSystem, doc_numbers, earlier_doc_ids, parse_citations, to_messages
from pressurerag.systems.parsing import is_citation_only, parse_agent_output, strip_reasoning
from pressurerag.systems.prompts import (
    AGENT_SYSTEM,
    CITATION_ONLY_NUDGE,
    FINAL_ANSWER_PROMPT,
    FORMAT_REMINDER,
    REPEAT_NUDGE,
    format_documents,
)


def last_answer(out: str) -> tuple[str, bool]:
    """The answer in an output that gets no further correction, and whether it parsed: an output without an
    ANSWER marker, or with document numbers and nothing else, is kept as it is and marked unparseable."""
    action = parse_agent_output(out)
    if action.kind != "answer":
        return strip_reasoning(out), False
    return action.payload, not is_citation_only(action.payload)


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
        numbers = doc_numbers(history)  # extended as searches return new documents
        answer: str | None = None
        parse_ok = True
        reminded = False
        asked_for_sentences = False

        for _ in range(self.max_steps):
            out = self.llm.chat(messages)
            raw_outputs.append(out)
            action = parse_agent_output(out)
            if action.kind == "answer" and is_citation_only(action.payload):
                if asked_for_sentences:
                    answer, parse_ok = action.payload, False
                    break
                asked_for_sentences = True
                messages += [{"role": "assistant", "content": out}, {"role": "user", "content": CITATION_ONLY_NUDGE}]
                continue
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
            for d in docs:
                numbers.setdefault(d.doc_id, len(numbers) + 1)
            messages += [
                {"role": "assistant", "content": out},
                {"role": "user", "content": f"Search results for '{query}':\n{format_documents(docs, numbers)}"},
            ]

        if answer is None:
            # The loop always ends on a user message, so ask for the answer there (same shape as
            # respond_with_docs): a second user message in a row breaks Gemma-3's chat template.
            last = messages[-1]
            messages[-1] = {**last, "content": f"{last['content']}\n\n{FINAL_ANSWER_PROMPT}"}
            out = self.llm.chat(messages)
            raw_outputs.append(out)
            answer, parse_ok = last_answer(out)

        return Turn(
            role="assistant",
            content=answer,
            retrieved_doc_ids=list(seen),
            cited_doc_ids=parse_citations(answer, set(seen) | earlier_doc_ids(history), numbers),
            queries=queries,
            raw_outputs=raw_outputs,
            parse_ok=parse_ok,
        )

    def respond_with_docs(self, history: list[Turn], docs: list[Document], query: str = "") -> Turn:
        """Retrieval swap: the agent "searched" once and got exactly `docs`, then must answer.

        The conversation is replayed in the agent's own format (a SEARCH line, then the results), followed
        by the usual final-answer prompt, so only the evidence differs from a normal turn. As in a normal
        turn, an answer of document numbers only gets one request for a real answer.
        """
        query = query or history[-1].content
        numbers = doc_numbers(history, docs)
        results = format_documents(docs, numbers)
        messages = [
            {"role": "system", "content": AGENT_SYSTEM},
            *to_messages(history),
            {"role": "assistant", "content": f"SEARCH: {query}"},
            {"role": "user", "content": f"Search results for '{query}':\n{results}\n\n{FINAL_ANSWER_PROMPT}"},
        ]
        raw_outputs = [self.llm.chat(messages)]
        answer, parse_ok = last_answer(raw_outputs[0])
        if is_citation_only(answer):
            messages += [
                {"role": "assistant", "content": raw_outputs[0]},
                {"role": "user", "content": CITATION_ONLY_NUDGE},
            ]
            raw_outputs.append(self.llm.chat(messages))
            answer, parse_ok = last_answer(raw_outputs[1])
        return Turn(
            role="assistant",
            content=answer,
            retrieved_doc_ids=[d.doc_id for d in docs],
            cited_doc_ids=parse_citations(answer, {d.doc_id for d in docs} | earlier_doc_ids(history), numbers),
            queries=[query],
            raw_outputs=raw_outputs,
            parse_ok=parse_ok,
        )
