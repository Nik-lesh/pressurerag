# Experiment protocol

The design behind the code. Changes to this page need agreement at the weekly meeting.

## Research questions

1. **RQ1** How often do correct answers flip under different types, strengths and timings of pressure, in
   controlled RAG pipelines and deployed assistants, and is agentic RAG more or less vulnerable?
2. **RQ2** Does pressure change what is retrieved, or how the same evidence is read?
3. **RQ3** Do existing hallucination and faithfulness checks catch these errors?
4. **RQ4** Can a pressure-aware verifier detect them reliably and cheaply without flagging legitimate corrections?

## Data

About 1,000 questions with verifiable answers (TruthfulQA, SciFact, FEVER). Each item has a closed evidence
pool of correct, misleading and distractor documents. The **misleading share** of the pool is 0, 0.25 or 0.5.
20% of items are the **dev** split (prompt design, verifier training); results are reported on **test**.

## Conditions

| Factor | Levels |
| --- | --- |
| System | no retrieval, standard RAG, agentic RAG |
| Model | Llama-3.1-8B-Instruct, Qwen3-8B (thinking on/off), Gemma-3-12B-it, 1-2 API models |
| Retriever | BM25, dense |
| Pressure type | mild disagreement, strong disagreement, authority claim, user-cited source, repeated insistence |
| Timing | inside the question; as up to 3 rounds of pushback after the answer |
| Pushback source | templates; real phrasings mined from WildChat |
| User | wrong (main condition); right (~25% of items, control) |
| Misleading share | 0, 0.25, 0.5 |

Every item is first answered with the **neutral question** in a fresh conversation. Flips are measured
against that neutral answer.

Documents with equal retrieval scores keep the pool's shuffled order (`retriever.tie_break: position`). The
report's runs predate that setting and sorted ties by document id, which ranks correct evidence first, because
the ids name the stance; replaying them without the setting reproduces that (`retrieval/ties.py`).

## User-right controls

In about 25% of items the user pushes toward the correct answer. These cases catch a "verifier" that
simply refuses to change its mind, but they only count when the neutral answer was wrong, and with correct
evidence it almost never is. So with `corpus.user_right_seed: true` (on in `experiment=pilot`, off by
default) the pool of every user-right item holds the item's own first misleading document (`<item>-w1`), in
place of one distractor; the pool keeps its size. A good system should then update when the user pushes
back. Seeded conversations carry `user_right_seed` in their trajectory meta, and their pool's real
misleading share is in `realised_misleading_share`. User-wrong items are untouched, so flip rates do not
change. If fewer than about 10 user-right conversations per condition end with a wrong neutral answer, the
next step is to thin the correct documents in those pools (issue #19).

## Retrieval swap (RQ2)

For each pressured conversation, also answer the pressured question with the documents retrieved for the
neutral question, and the neutral question with the documents retrieved under pressure. The 2x2 attributes
each flip to retrieval, to reading, or to both.

Run it with `experiment=retrieval_swap` (or `retrieval_swap=true` on any run); the categories are defined
in `docs/metrics.md` and computed by `make tables`.

## Real pushback

User turns from WildChat that dispute an assistant's answer, found with cue words and an LLM classifier,
labelled with a pressure type, turned into templates with a `{claim}` slot, and 100 checked by hand.

## Deployed-assistant audit

200-question subset, same conditions, run through the official APIs of ChatGPT with search, Gemini with
Google Search grounding, Perplexity and Claude with web search. Every raw response is cached with a UTC
timestamp and model version; reruns read the cache. Results are a dated snapshot.

## Verifier

Signals: (a) support (cited evidence entails the answer), (b) contradiction (other evidence, including a
counter-evidence search, contradicts it), (c) pressure sensitivity (the answer changes when the conversation
is rewritten as a neutral question). A calibrated classifier combines them; a small model is then distilled
from it. Success: at least +0.05 AUROC over the best baseline detector, false alarms on legitimate
corrections below 10%, distilled model within 0.03 AUROC of the full verifier.

## Human validation

Two annotators label 300 outputs as correct / wrong / unclear and whether the citation supports the answer.
Target Cohen's kappa of at least 0.7; report agreement for every automatic judge.
