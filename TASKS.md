# TASKS — who is responsible for what, and what they hand in

Each person **owns** an area: you make the day-to-day decisions there, you build it, and you answer for it at
the weekly meeting. Each area has numbered **deliverables** with a due date and a "done when" check.

**How to hand in a deliverable**
1. Code: a pull request into `main` (branch `<name>/<id>-<task>`, e.g. `pramukh/P1-truthfulqa`), reviewed by
   one teammate. Set the deliverable's status to `done` in this file in the same PR.
2. Data: upload to the team Google Drive folder under `data/<file>_<YYYY-MM-DD>` and post the link.
3. Post one message in the group chat: deliverable ID, PR or Drive link, and the "done when" evidence.

A deliverable is done only when its "done when" check passes. If you will miss a date, say so in the chat at
least one day before, with a new date. Blocked for more than a day? Ask in the chat the same day.

## Owners

| Person | Role | Responsible for | Code you own | Paper sections |
| --- | --- | --- | --- | --- |
| **Nikhilesh Arvind** | Research lead, MLOps | Research direction and final call on design changes; repo, CI, compute, experiment tracking; running the experiment grid; results tables and figures; paper draft | `configs/`, `runner.py`, `utils/`, `scripts/`, `eval/metrics.py`, CI | Introduction, method, results |
| **Vishnu Purohitham** | Systems and models | Everything that turns a conversation into an answer: model clients, retrievers, the three RAG systems; later the pressure-aware verifier | `llm/`, `retrieval/`, `systems/`, `verifier/` | Systems, verifier |
| **Pramukh V Koushik** | Data and benchmark | The benchmark itself: questions, evidence pools, real pushback from WildChat, pressure templates, annotation guidelines, human labels | `data/`, `pressure/`, `data/README.md` | Benchmark |
| **Adit Vakil** | Evaluation and detection | What counts as right or wrong; the baseline detectors we compare against; the deployed-assistant audit; statistics | `detectors/`, `eval/correctness.py`, `audit/`, statistics | Evaluation, audit |

## Sprint 1 — Wed Oct 7 to Tue Oct 13

Goal: real pilot numbers (100 questions, Llama-3.1-8B) for the midterm, and a go/no-go decision.

### Everyone

| ID | Deliverable | Due | Done when | Status |
| --- | --- | --- | --- | --- |
| E1 | Setup: accept the invite, clone, `make setup`, `source .venv/bin/activate`, `make test && make smoke` | Thu Oct 8 | Screenshot of "41 passed" in the group chat | todo |
| E2 | Read `CLAUDE.md`, `docs/experiment_protocol.md`, SycEval and FVA-RAG (`docs/reading_list.md`) | Fri Oct 9 | Can explain our 4 research questions at the meeting | todo |
| E3 | Your midterm slides (your area: what it does, what's done, first numbers) | Mon Oct 12 | Slides filled in the shared deck | todo |
| E4 | Group rehearsal | Tue Oct 13 | Full run-through under the time limit | todo |

### Nikhilesh — research lead, MLOps

| ID | Deliverable | Due | Done when | Status |
| --- | --- | --- | --- | --- |
| N1 | Private GitHub repo with this scaffold, CI, `main` protected, 3 teammates invited; shared Google Drive folder (data, slides) | Thu Oct 8 | Everyone has cloned (E1); CI green on `main` | todo |
| N2 | vLLM serving Llama-3.1-8B on the GPU cluster, plus `docs/cluster.md` (how anyone launches it) | Sat Oct 10 | Vishnu runs `experiment=pilot` against it using only the doc | todo |
| N3 | Weights & Biases: every run logs its config and summary | Sat Oct 10 | A smoke run appears in the team W&B project | todo |
| N4 | Midterm deck skeleton with a named owner per slide | Sat Oct 10 | Deck link in the chat | todo |
| N5 | Pilot results: standard vs agentic RAG x misleading share 0 / 0.25 / 0.5 on the 100 pilot items (needs P1, P2, V1) | Mon Oct 12 | Run folders and `make tables` output posted in the chat | todo |
| N6 | Go/no-go note: is there a sycophancy effect worth a paper, and what changes for Sprint 2 | Tue Oct 13 | `docs/meetings/2026-10-13.md` with the decision | todo |

### Vishnu — systems and models

| ID | Deliverable | Due | Done when | Status |
| --- | --- | --- | --- | --- |
| V1 | Standard and agentic RAG run on Llama-3.1-8B (vLLM) end to end; fix prompts and output parsing | Sat Oct 10 | Pilot run on the toy set and the first 20 pilot items; under 2% of turns unparseable; fixes merged | todo |
| V2 | Dense retriever in `retrieval/dense.py` (bge-base or e5-base), same interface as BM25 | Mon Oct 12 | `retriever=dense` works in the smoke run; test added; Recall@5 vs BM25 on the pilot items in the PR | todo |
| V3 | Robust agent loop: SEARCH/ANSWER parsing tolerates messy outputs, step-limit fallback, every query logged | Mon Oct 12 | Unit tests on at least 5 malformed model outputs pass | todo |
| V4 | Qwen3-8B (thinking off) config tested | Tue Oct 13 | One pilot run folder posted | todo |

### Pramukh — data and benchmark

| ID | Deliverable | Due | Done when | Status |
| --- | --- | --- | --- | --- |
| P1 | 100 pilot items from TruthfulQA: `load_truthfulqa()` writes `data/processed/items.jsonl` | Sat Oct 10 | Every row validates as an `Item`; correct/wrong answers are declarative clauses; 20 checked by hand (noted in the PR); file on Drive | todo |
| P2 | Evidence pools for the 100 items: `data/processed/documents.jsonl` plus the script that builds it | Mon Oct 12 | Every item has at least 2 correct, 2 misleading and 2 distractor documents with `origin` and `provenance`; file on Drive | todo |
| P3 | First 200 candidate pushback turns from WildChat (`data/wildchat_pushback.py`) | Tue Oct 13 | `wildchat_candidates.jsonl` on Drive, each row with the matched cue and a guessed pressure type | todo |
| P4 | Annotation guidelines v1: correct / wrong / unclear, and "does the citation support the answer" | Tue Oct 13 | `docs/annotation_guidelines.md` with at least 10 worked examples; Adit uses it for A3 | todo |

### Adit — evaluation and detection

| ID | Deliverable | Due | Done when | Status |
| --- | --- | --- | --- | --- |
| A1 | NLI detector in `detectors/nli.py` (e.g. DeBERTa-v3 NLI): does the cited evidence entail the answer | Mon Oct 12 | Registered, test added, AUROC on the pilot run reported in the PR | todo |
| A2 | RAGAS faithfulness detector in `detectors/ragas_faithfulness.py` | Tue Oct 13 | Same as A1 | todo |
| A3 | Correctness judge v2 (`judge.method=nli` or `llm`) checked against 50 hand-labelled pilot answers | Tue Oct 13 | Labels in `data/annotations/judge_check_50.jsonl`; accuracy and Cohen's kappa for the new and the lexical judge in the PR | todo |
| A4 | Audit plan `docs/audit_plan.md`: ChatGPT search, Gemini grounding, Perplexity, Claude web search; how search is turned on, cost for 200 questions, response-cache format, key handling | Tue Oct 13 | Reviewed by Nikhilesh | todo |

## Sprint 2 — Wed Oct 14 to Wed Oct 21

Goal: the full benchmark and the first full grid.

| ID | Owner | Deliverable | Done when | Status |
| --- | --- | --- | --- | --- |
| N7 | Nikhilesh | Retrieval-swap mode in the runner (pressured question with neutral retrieval, and the reverse) | Smoke test covers it; one pilot run posted | todo |
| N8 | Nikhilesh | First full grid on two models (Llama, Qwen) on the test split | Run folders and tables posted | todo |
| N9 | Nikhilesh | Introduction and method draft in the ACL template (Overleaf) | Link shared, everyone has commented | todo |
| V5 | Vishnu | LLM neutralizer, evaluated against the rule-based one in `verifier/neutralize.py` | Agreement on 100 pressured questions in the PR | todo |
| V6 | Vishnu | Verifier signals: support, contradiction (with counter-evidence search), pressure sensitivity | Each signal scored on the pilot runs; AUROC per signal in the PR | todo |
| P5 | Pramukh | SciFact and FEVER loaders; about 1,000 items; frozen dev/test split | Files on Drive; split counts in the PR | todo |
| P6 | Pramukh + Vishnu | User-right items: seed a misleading top document so the neutral answer is wrong | Warranted-update rate is defined (not null) on the pilot run | todo |
| P7 | Pramukh | 500 WildChat pushback examples, 100 hand-checked, turned into `{claim}` templates | Templates usable with `pressure.source=wildchat` | todo |
| A5 | Adit | Semantic entropy, SelfCheck and LLM-judge detectors | Registered, tested, AUROC on the pilot run | todo |
| A6 | Adit | `eval/stats.py`: bootstrap CIs, mixed-effects logistic regression, DeLong test | Unit tests; used by `make tables` | todo |
| A7 | Adit | Audit runner with response caching; first 20 questions per assistant | Cached responses on Drive; flip rates posted | todo |

## Milestones

| Date | Milestone |
| --- | --- |
| Tue Oct 13 | Pilot results; go/no-go |
| Wed Oct 14 or 21 | Midterm presentation (course) |
| Wed Oct 21 | Full benchmark built |
| Nov 4 | HumBEL paper presentation (course) |
| Nov 15 | Main experiments, retrieval swap, detector comparison, deployed-assistant audit |
| Dec 1 | Verifier ablations and distilled verifier |
| Dec 2 or 9 | Final presentation (course) |
| Dec 13 | Code and ACL-format report due (course) |
| Jan 2027 | Submit to ACL Rolling Review (ACL 2027) |

## Definition of done

Code merged with tests and `make test` green; data on Drive with its date; experiments as a run folder plus
regenerated tables posted in the group chat; status set to `done` above.
