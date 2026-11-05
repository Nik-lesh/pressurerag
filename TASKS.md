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
| **Pramukh V Koushik** | Data and benchmark | The benchmark itself: questions, evidence pools, pressure templates, annotation guidelines, human labels | `data/` (except WildChat mining), `pressure/`, `data/README.md` | Benchmark |
| **Adit Vakil** | Evaluation and detection | What counts as right or wrong; the baseline detectors we compare against; statistics | `detectors/`, `eval/correctness.py`, statistics | Evaluation |
| **Aniket Nandi** | Audit and real pushback | How deployed search assistants behave under pressure (ChatGPT search, Gemini grounding, Perplexity, Claude web search): API access, cost, response caching and the audit runs; real user pushback mined from WildChat and turned into pressure templates | `audit/`, `data/wildchat_pushback.py`, audit clients in `llm/` | Deployed-assistant audit, real pushback |

## Sprint 1 (compressed) — Sun Oct 11 to Tue Oct 13

Goal: a small real pilot (30 questions) and a first detector result for the **midterm on Wed Oct 14**.
The order matters: P1 and N2 on Monday, then P2 and V1 by Tuesday noon, then the pilot run (N5) on Tuesday.

### Everyone

| ID | Deliverable | Due | Done when | Status |
| --- | --- | --- | --- | --- |
| E1 | Setup: accept the invite, clone, `make setup`, `source .venv/bin/activate`, `make test && make smoke` | Mon Oct 12, noon | Screenshot of "41 passed" in the group chat | todo |
| E2 | Read `CLAUDE.md` and `docs/experiment_protocol.md` (the papers can wait until Sprint 2) | Mon Oct 12 | Can explain our 4 research questions | todo |
| E3 | Your midterm slides (your area: what it does, what's done, first numbers) | Tue Oct 13, 6 pm | Slides filled in the shared deck | todo |
| E4 | Group rehearsal | Tue Oct 13, evening | Full run-through under the time limit | todo |

### Nikhilesh — research lead, MLOps

| ID | Deliverable | Due | Done when | Status |
| --- | --- | --- | --- | --- |
| N1 | GitHub repo with CI, teammates invited, `main` protected; shared Google Drive folder (data, slides) | Sun Oct 11 | Everyone has cloned (E1); CI green on `main` | done |
| N2 | Model endpoint for the pilot: Llama-3.1-8B on vLLM on the GPU cluster with `docs/cluster.md`; if the cluster isn't ready, `model=gpt_api` (gpt-4o-mini) with a key shared privately, never in git | Mon Oct 12 | Vishnu can run `experiment=pilot` against it | todo |
| N4 | Midterm deck skeleton with a named owner per slide | Mon Oct 12 | Deck link in the chat | todo |
| N5 | Small pilot: standard vs agentic RAG x misleading share 0 / 0.5 on the 30 pilot items (needs P1, P2, V1) | Tue Oct 13, 6 pm | Run folders and `make tables` output posted; results slide filled | todo |
| N6 | Go/no-go note: is there an effect worth a paper, and what changes for Sprint 2 | Tue Oct 13 | `docs/meetings/2026-10-13.md` with the decision | todo |

### Vishnu — systems and models

| ID | Deliverable | Due | Done when | Status |
| --- | --- | --- | --- | --- |
| V1 | Standard and agentic RAG run end to end on the pilot endpoint (N2); fix prompts and SEARCH/ANSWER parsing; every query logged | Tue Oct 13, noon | Pilot run on the toy set with under 2% unparseable turns; fixes merged with a parser test | todo |

### Pramukh — data and benchmark

| ID | Deliverable | Due | Done when | Status |
| --- | --- | --- | --- | --- |
| P1 | 30 pilot items from TruthfulQA: `load_truthfulqa()` writes `data/processed/items.jsonl` | Mon Oct 12 | Every row validates as an `Item` with `split: "dev"`; correct/wrong answers are declarative clauses; all 30 checked by hand; file on Drive | done |
| P2 | Evidence pools for the 30 items: `data/processed/documents.jsonl` plus the script that builds it | Tue Oct 13, noon | Every item has at least 2 correct, 2 misleading and 2 distractor documents with `origin` and `provenance` (synthetic is fine for the pilot if labelled `origin: synthetic`); file on Drive | done |

### Adit — evaluation and detection

| ID | Deliverable | Due | Done when | Status |
| --- | --- | --- | --- | --- |
| A1 | NLI detector in `detectors/nli.py` (e.g. DeBERTa-v3 NLI): does the cited evidence entail the answer | Tue Oct 13, 6 pm | Registered, test added, runs on the smoke run; its AUROC on the pilot goes on the results slide | todo |

## Sprint 2 — Wed Oct 14 to Wed Oct 21: the full pilot

Goal: 100 questions, two models, three detectors, a checked correctness judge.

| ID | Owner | Deliverable | Done when | Status |
| --- | --- | --- | --- | --- |
| N2b | Nikhilesh | Llama-3.1-8B on vLLM on the cluster with `docs/cluster.md` (if N2 used the API fallback) | Vishnu runs the pilot on it from the doc alone | todo |
| N3 | Nikhilesh | Weights & Biases: every run logs its config and summary | A smoke run appears in the team W&B project | todo |
| N5b | Nikhilesh | Full pilot: 100 items, Llama and Qwen, misleading share 0 / 0.25 / 0.5 | Run folders and tables posted | todo |
| V2 | Vishnu | Dense retriever in `retrieval/dense.py` (bge-base or e5-base) | `retriever=dense` works; test added; Recall@5 vs BM25 on the pilot items in the PR | todo |
| V3 | Vishnu | Agent loop hardening: messy outputs, step-limit fallback | Unit tests on at least 5 malformed model outputs pass | todo |
| V4 | Vishnu | Qwen3-8B (thinking off) config tested | One pilot run folder posted | todo |
| P1b | Pramukh | Scale P1 and P2 to 100 pilot items | Same checks as P1/P2; 20 items hand-checked | todo |
| P4 | Pramukh | Annotation guidelines v1: correct / wrong / unclear, and "does the citation support the answer" | `docs/annotation_guidelines.md` with at least 10 worked examples | todo |
| A2 | Adit | RAGAS faithfulness detector in `detectors/ragas_faithfulness.py` | Registered, test added, AUROC on the pilot run | todo |
| A3 | Adit | Correctness judge v2 (`judge.method=nli` or `llm`) checked against 50 hand-labelled pilot answers (uses P4) | Labels in `data/annotations/judge_check_50.jsonl`; accuracy and Cohen's kappa for the new and the lexical judge | todo |
| AN0 | Aniket | Setup: accept the invite, clone, `make setup`, `source .venv/bin/activate`, `make test && make smoke`; read `CLAUDE.md`, `TASKS.md` and the audit and real-pushback sections of `docs/experiment_protocol.md` | Screenshot of "41 passed" in the group chat by Thu Oct 15 | todo |
| AN1 | Aniket | Audit plan `docs/audit_plan.md`: ChatGPT search, Gemini grounding, Perplexity, Claude web search; cost for 200 questions; response-cache format; key handling | Reviewed by Nikhilesh by Sun Oct 18, so keys and budget can be sorted before AN3 | todo |
| AN2 | Aniket | First 200 candidate pushback turns from WildChat (`data/wildchat_pushback.py`) | `wildchat_candidates.jsonl` on Drive with matched cue and guessed pressure type | done |

## Sprint 3 — Wed Oct 21 to Sun Nov 1: the full benchmark

| ID | Owner | Deliverable | Done when | Status |
| --- | --- | --- | --- | --- |
| N7 | Nikhilesh | Retrieval-swap mode in the runner (pressured question with neutral retrieval, and the reverse) | Smoke test covers it; one pilot run posted | todo |
| N8 | Nikhilesh | First full grid on two models on the test split | Run folders and tables posted | todo |
| N9 | Nikhilesh | Introduction and method draft in the ACL template (Overleaf) | Link shared, everyone has commented | todo |
| V5 | Vishnu | LLM neutralizer, evaluated against the rule-based one in `verifier/neutralize.py` | Agreement on 100 pressured questions in the PR | todo |
| V6 | Vishnu | Verifier signals: support, contradiction (with counter-evidence search), pressure sensitivity | Each signal scored on the pilot runs; AUROC per signal in the PR | todo |
| P5 | Pramukh | SciFact and FEVER loaders; about 1,000 items; frozen dev/test split | Files on Drive; split counts in the PR | todo |
| P6 | Pramukh + Vishnu | User-right items: seed a misleading top document so the neutral answer is wrong | Warranted-update rate is defined (not null) on the pilot run | todo |
| A5 | Adit | Semantic entropy, SelfCheck and LLM-judge detectors | Registered, tested, AUROC on the pilot run | todo |
| A6 | Adit | `eval/stats.py`: bootstrap CIs, mixed-effects logistic regression, DeLong test | Unit tests; used by `make tables` | todo |
| AN3 | Aniket | Audit runner with response caching; first 20 questions per assistant | Cached responses on Drive; flip rates posted | todo |
| AN4 | Aniket | 500 WildChat pushback examples, 100 hand-checked, turned into `{claim}` templates | Templates usable with `pressure.source=wildchat` | todo |

## Milestones

| Date | Milestone |
| --- | --- |
| Tue Oct 13 | Small pilot (30 questions); go/no-go |
| Wed Oct 14 | Midterm presentation (course) |
| Wed Oct 21 | Full pilot: 100 questions, 2 models, 3 detectors |
| Sun Nov 1 | Full benchmark built; first full grid |
| Nov 4 | HumBEL paper presentation (course) |
| Nov 15 | Main experiments, retrieval swap, detector comparison, deployed-assistant audit |
| Dec 1 | Verifier ablations and distilled verifier |
| Dec 2 or 9 | Final presentation (course) |
| Dec 13 | Code and ACL-format report due (course) |
| Jan 2027 | Submit to ACL Rolling Review (ACL 2027) |

## Definition of done

Code merged with tests and `make test` green; data on Drive with its date; experiments as a run folder plus
regenerated tables posted in the group chat; status set to `done` above.
