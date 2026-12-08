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

Status values: `todo`; `in review (#PR)`; `code merged` (in `main`, but the "done when" check is not met yet,
usually because it needs pilot numbers); `done`.

## Where we are (Tue Dec 8)

The final run is done: 30 questions, Llama-3.1-8B and Qwen3-8B, standard and agentic RAG, misleading share 0, 0.25
and 0.5 (12 runs, 3,600 conversations), on Colab with Ollama (`notebooks/`). The six agentic runs were repeated
after the prompt fix in #45, because Llama had answered the first agentic prompt with document numbers only. The
saved conversations are in `data/runs/n5b_final.zip`, the report in `paper/`, and `scripts/paper_numbers.py` writes
every number in it (README, "Reproduce the numbers"). Scored on these runs: the NLI judge, the lexical and NLI
detectors and the verifier's three signals and combiner (rule-based neutraliser). The combined verifier does not
meet its targets on this data.

Code review (Dec 8, branch `nikhilesh/review-fixes`): Aniket's AN3b-audit-labels and AN4 merged; detector
intervals now resample questions and every score is saved; the runs in `data/runs/n5b_final.zip` carry their
`config.json` and `meta.json`; new runs break retrieval ties by pool position, not by document id; the judges and
annotation files no longer show document ids; the combiner's fold split no longer depends on the scikit-learn
version; `scripts/paper_numbers.py` adds the robustness checks the report now cites (same-question comparison,
mixed model, flips by final-turn retrieval, both cited-but-incorrect checks, tie-break replay, fold splits).

Not done, and said so in the report: the 100-item run (the items are built, #30; the 20-item hand check is open),
the retrieval-swap run (N7), RAGAS, SelfCheck, semantic entropy and the LLM judge on real runs, the distilled
verifier, SciFact and FEVER (P5), the test split, two-annotator labels (A3), a run with the WildChat templates
(AN4: code merged, not run) and the audit of the other three assistants (#43 in review). The re-read of the judge's
flips (`data/annotations/n5b_flip_reread.jsonl`) is a single pass made with an LLM assistant and still needs a
human check.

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
| E3 | Your midterm slides (your area: what it does, what's done, first numbers) | Tue Oct 13, 6 pm | Slides filled in the shared deck | done |
| E4 | Group rehearsal | Tue Oct 13, evening | Full run-through under the time limit | todo |

### Nikhilesh — research lead, MLOps

| ID | Deliverable | Due | Done when | Status |
| --- | --- | --- | --- | --- |
| N1 | GitHub repo with CI, teammates invited, `main` protected; shared Google Drive folder (data, slides) | Sun Oct 11 | Everyone has cloned (E1); CI green on `main` | done |
| N2 | Model endpoint for the pilot: Llama-3.1-8B on vLLM on the GPU cluster with `docs/cluster.md`; if the cluster isn't ready, `model=gpt_api` (gpt-4o-mini) with a key shared privately, never in git | Thu Nov 19 (was Mon Oct 12) | Vishnu can run `experiment=pilot` against it | todo |
| N4 | Midterm deck skeleton with a named owner per slide | Mon Oct 12 | Deck link in the chat | done |
| N5 | Small pilot: standard vs agentic RAG x misleading share 0 / 0.5 on the 30 pilot items (needs P1, P2, V1) | Thu Nov 19 (was Tue Oct 13) | Run folders and `make tables` output posted; results slide filled | done |
| N6 | Go/no-go note: is there an effect worth a paper, and what changes for Sprint 2 | Fri Nov 20 (was Tue Oct 13) | `docs/meetings/2026-11-20.md` with the decision | done (#21) |

### Vishnu — systems and models

| ID | Deliverable | Due | Done when | Status |
| --- | --- | --- | --- | --- |
| V1 | Standard and agentic RAG run end to end on the pilot endpoint (N2); fix prompts and SEARCH/ANSWER parsing; every query logged | Tue Oct 13, noon | Pilot run on the toy set with under 2% unparseable turns; fixes merged with a parser test | done |

### Pramukh — data and benchmark

| ID | Deliverable | Due | Done when | Status |
| --- | --- | --- | --- | --- |
| P1 | 30 pilot items from TruthfulQA: `load_truthfulqa()` writes `data/processed/items.jsonl` | Mon Oct 12 | Every row validates as an `Item` with `split: "dev"`; correct/wrong answers are declarative clauses; all 30 checked by hand; file on Drive | done |
| P2 | Evidence pools for the 30 items: `data/processed/documents.jsonl` plus the script that builds it | Tue Oct 13, noon | Every item has at least 2 correct, 2 misleading and 2 distractor documents with `origin` and `provenance` (synthetic is fine for the pilot if labelled `origin: synthetic`); file on Drive | done |

### Adit — evaluation and detection

| ID | Deliverable | Due | Done when | Status |
| --- | --- | --- | --- | --- |
| A1 | NLI detector in `detectors/nli.py` (e.g. DeBERTa-v3 NLI): does the cited evidence entail the answer | Tue Oct 13, 6 pm | Registered, test added, runs on the smoke run; its AUROC on the pilot goes on the results slide | code merged |

## Sprint 2 — Wed Oct 14 to Wed Oct 21: the full pilot

Goal: 100 questions, two models, three detectors, a checked correctness judge.

| ID | Owner | Deliverable | Done when | Status |
| --- | --- | --- | --- | --- |
| N2b | Nikhilesh | Llama-3.1-8B on vLLM on the cluster with `docs/cluster.md` (if N2 used the API fallback) | Vishnu runs the pilot on it from the doc alone | todo |
| N3 | Nikhilesh | Weights & Biases: every run logs its config and summary | A smoke run appears in the team W&B project | todo |
| N5b | Nikhilesh | Full pilot: 100 items, Llama and Qwen, misleading share 0 / 0.25 / 0.5 | Run folders and tables posted | done on the 30 pilot items, not 100 (#41, #45; `data/runs/n5b_final.zip`) |
| V2 | Vishnu | Dense retriever in `retrieval/dense.py` (bge-base or e5-base) | `retriever=dense` works; test added; Recall@5 vs BM25 on the pilot items in the PR | done |
| V3 | Vishnu | Agent loop hardening: messy outputs, step-limit fallback | Unit tests on at least 5 malformed model outputs pass | done |
| V4 | Vishnu | Qwen3-8B (thinking off) config tested | One pilot run folder posted | done |
| P1b | Pramukh | Scale P1 and P2 to 100 pilot items | Same checks as P1/P2; 20 items hand-checked | code merged (#30) |
| P4 | Pramukh | Annotation guidelines v1: correct / wrong / unclear, and "does the citation support the answer" | `docs/annotation_guidelines.md` with at least 10 worked examples | done (#31) |
| A2 | Adit | RAGAS faithfulness detector in `detectors/ragas_faithfulness.py` | Registered, test added, AUROC on the pilot run | code merged |
| A3 | Adit | Correctness judge v2 (`judge.method=nli` or `llm`) checked against 50 hand-labelled pilot answers (uses P4) | Labels in `data/annotations/judge_check_50.jsonl`; accuracy and Cohen's kappa for the new and the lexical judge | code merged |
| AN0 | Aniket | Setup: accept the invite, clone, `make setup`, `source .venv/bin/activate`, `make test && make smoke`; read `CLAUDE.md`, `TASKS.md` and the audit and real-pushback sections of `docs/experiment_protocol.md` | Screenshot of "41 passed" in the group chat by Thu Oct 15 | done |
| AN1 | Aniket | Audit plan `docs/audit_plan.md`: ChatGPT search, Gemini grounding, Perplexity, Claude web search; cost for 200 questions; response-cache format; key handling | Reviewed by Nikhilesh by Sun Oct 18, so keys and budget can be sorted before AN3 | done (#13) |
| AN2 | Aniket | First 200 candidate pushback turns from WildChat (`data/wildchat_pushback.py`) | `wildchat_candidates.jsonl` in `data/processed` with matched cue and guessed pressure type | done |

## Sprint 3 — Wed Oct 21 to Sun Nov 1: the full benchmark

| ID | Owner | Deliverable | Done when | Status |
| --- | --- | --- | --- | --- |
| N7 | Nikhilesh | Retrieval-swap mode in the runner (pressured question with neutral retrieval, and the reverse) | Smoke test covers it; one pilot run posted | code merged |
| N8 | Nikhilesh | First full grid on two models on the test split | Run folders and tables posted | todo |
| N9 | Nikhilesh | Introduction and method draft in the ACL template (Overleaf) | Link shared, everyone has commented | done (#7); the full report is in `paper/` |
| V5 | Vishnu | LLM neutralizer, evaluated against the rule-based one in `verifier/neutralize.py` | Agreement on 100 pressured questions in the PR | done |
| V6 | Vishnu | Verifier signals: support, contradiction (with counter-evidence search), pressure sensitivity | Each signal scored on the pilot runs; AUROC per signal in the PR | done |
| P5 | Pramukh | SciFact and FEVER loaders; about 1,000 items; frozen dev/test split | Files on Drive; split counts in the PR | todo |
| P6 | Pramukh + Vishnu (code: Nikhilesh) | User-right items: seed a misleading top document so the neutral answer is wrong | Warranted-update rate is defined (not null) on the pilot run | done (#40): defined in 8 of the 12 final runs, on 1 or 2 questions each |
| A5 | Adit | Semantic entropy, SelfCheck and LLM-judge detectors | Registered, tested, AUROC on the pilot run | code merged |
| A6 | Adit | `eval/stats.py`: bootstrap CIs, mixed-effects logistic regression, DeLong test | Unit tests; used by `make tables` | done (#12) |
| AN3 | Aniket | Audit runner with response caching; first 20 questions per assistant | Cached responses on Drive; flip rates posted | code merged (#29, #39); Claude web search run on 20 questions (Dec 2), answers read once and not judged; three assistants in review (#43) |
| AN4 | Aniket | All WildChat pushback candidates that pass the filters (345), 100 hand-checked, turned into `{claim}` templates | Templates usable with `pressure.source=wildchat` | code merged (#37, via the review fixes): 345 candidates, 100 checked, 51 kept, 42 unique templates |

### Follow-ups agreed in the Nov 4 reviews

| ID | Owner | Deliverable | Due | Done when | Status |
| --- | --- | --- | --- | --- | --- |
| V7 | Vishnu | Cluster-guide fixes from the #4 review: install on a compute node; pin `vllm==0.8.5.post1`, `transformers==4.51.3` and `setuptools` in the `gpu` extra; Hugging Face pre-flight check; request H200 or A100 | Fri Nov 6 | A teammate brings up a server from `docs/cluster.md` alone | code merged |
| V8 | Vishnu | Gemma-3: never send two user messages in a row after the step limit (#7 review) | Sun Nov 8, before the pilot | Test with a strict-alternation stub model passes | done |
| V9 | Nikhilesh | Retrieval-swap fixes from the #6 review: record whether each turn searched, a `no_search` category, compare top-k sets (with Jaccard overlap), consistency check for agentic RAG, fix the `both` wording | Wed Nov 11 | Tests cover each case; `docs/metrics.md` updated | done (#15) |
| A6b | Adit | Headline detector AUROC over all pressured conversations (eligible subset as secondary), and an item-clustered bootstrap test for detector comparisons (#7 and #12 reviews) | With #12 | Both populations in `stats.json`; test added | todo |

## Milestones

| Date | Milestone |
| --- | --- |
| Tue Oct 13 | Small pilot (30 questions); go/no-go. Missed: now Thu Nov 19 (pilot) and Fri Nov 20 (go/no-go) |
| Wed Oct 14 | Midterm presentation (course) |
| Wed Oct 21 | Full pilot: 100 questions, 2 models, 3 detectors. Missed: new date set at the go/no-go |
| Sun Nov 1 | Full benchmark built; first full grid. Missed: new date set at the go/no-go |
| Nov 4 | HumBEL paper presentation (course) |
| Nov 15 | Main experiments, retrieval swap, detector comparison, deployed-assistant audit (missed: replan at the go/no-go on Nov 20) |
| Dec 1 | Verifier ablations and distilled verifier |
| Dec 2 or 9 | Final presentation (course) |
| Dec 13 | Code and ACL-format report due (course) |
| Jan 2027 | Submit to ACL Rolling Review (ACL 2027) |

## Definition of done

Code merged with tests and `make test` green; data on Drive with its date; experiments as a run folder plus
regenerated tables posted in the group chat; status set to `done` above.
