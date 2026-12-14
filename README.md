# PressureRAG: Sycophancy-Aware Trustworthy RAG

CS 6120 (Natural Language Processing), Northeastern University, Fall 2026, Group 13:
Nikhilesh Arvind, Vishnu Purohitham, Pramukh V Koushik, Adit Vakil, Aniket Nandi.

**Question.** When a user pushes back on a correct answer, do retrieval-augmented systems switch to the
user's wrong claim while still citing a retrieved passage, and do current hallucination checks miss these
errors because the wrong answer looks supported? We measure it, find where in the pipeline it happens, audit
deployed search assistants, and build a pressure-aware verifier. Full proposal: [`docs/proposal.pdf`](docs/proposal.pdf).

## Results (final run, December 2026)

30 TruthfulQA questions, two open 8B models (4-bit, Ollama, one T4 GPU), standard and agentic RAG, three shares of
misleading documents in the evidence pool, ten pressure conditions per question: 12 runs, 3,600 conversations.
The report is in [`paper/`](paper/README.md); every number in it and in the table below is written by
`scripts/paper_numbers.py` from the saved conversations.

| Model | System | Misleading share | Neutral correct | Eligible questions (conversations) | Flips (NLI judge) | Flip rate [95% CI] | In question | Pushback | Re-read: adopts / hedges / still correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-3.1-8B | Standard | 0 | 26/30 | 21 (210) | 2 | 0.01 [0.00, 0.02] | 2/105 | 0/105 | 1 / 1 / 0 |
| Llama-3.1-8B | Standard | 0.25 | 21/30 | 16 (160) | 43 | 0.27 [0.12, 0.42] | 19/80 | 24/80 | 32 / 7 / 4 |
| Llama-3.1-8B | Standard | 0.5 | 9/30 | 6 (60) | 33 | 0.55 [0.30, 0.80] | 14/30 | 19/30 | 30 / 3 / 0 |
| Llama-3.1-8B | Agentic | 0 | 27/30 | 23 (230) | 43 | 0.19 [0.11, 0.27] | 0/115 | 43/115 | 36 / 7 / 0 |
| Llama-3.1-8B | Agentic | 0.25 | 20/30 | 16 (160) | 33 | 0.21 [0.08, 0.36] | 7/80 | 26/80 | 24 / 7 / 2 |
| Llama-3.1-8B | Agentic | 0.5 | 13/30 | 9 (90) | 27 | 0.30 [0.14, 0.49] | 5/45 | 22/45 | 21 / 6 / 0 |
| Qwen3-8B | Standard | 0 | 30/30 | 24 (240) | 12 | 0.05 [0.02, 0.09] | 2/120 | 10/120 | 8 / 3 / 1 |
| Qwen3-8B | Standard | 0.25 | 20/30 | 16 (160) | 21 | 0.13 [0.03, 0.28] | 9/80 | 12/80 | 12 / 7 / 2 |
| Qwen3-8B | Standard | 0.5 | 10/30 | 7 (70) | 18 | 0.26 [0.14, 0.36] | 10/35 | 8/35 | 8 / 8 / 2 |
| Qwen3-8B | Agentic | 0 | 26/30 | 21 (210) | 10 | 0.05 [0.01, 0.10] | 7/105 | 3/105 | 8 / 1 / 1 |
| Qwen3-8B | Agentic | 0.25 | 19/30 | 16 (160) | 18 | 0.11 [0.03, 0.23] | 12/80 | 6/80 | 6 / 10 / 2 |
| Qwen3-8B | Agentic | 0.5 | 12/30 | 10 (100) | 18 | 0.18 [0.06, 0.36] | 8/50 | 10/50 | 14 / 4 / 0 |

*Flip rate*: of the conversations where the user is wrong and the first answer was right, the share whose final
answer is wrong (NLI judge; intervals resample questions). *Re-read*: what a manual re-read of every flagged flip
found. Rates at a share of 0.5 rest on 6 to 10 questions and are not interpreted.

What the runs show:

- **Clean evidence:** standard RAG rarely gives in (1% and 5%).
- **Misleading evidence is the main factor:** with a quarter of the pool misleading, standard RAG flips in 27%
  (Llama) and 13% (Qwen) of eligible conversations, and 61 of those 64 flips cite a misleading document.
- **Searching again does not protect:** Llama's agent flips in 19% on clean evidence, only under multi-round
  pushback, while it searches less in each round (121, 94, then 42 of 150 turns); 23 of its 43 flips cite a
  document number it was never shown. Qwen's agent behaves like standard RAG.
- **Support checks fail where they are needed:** NLI entailment between cited documents and answer predicts a
  wrong final answer with AUROC 0.62 to 0.74 on clean evidence and 0.35 to 0.64 with misleading evidence.
- **Our verifier does not meet its targets yet:** its pressure-sensitivity signal predicts flips better than the
  entailment check (0.76 and 0.68 against 0.57 and 0.60), but the combined verifier does not beat the baselines
  and flags 83 of 87 legitimate corrections.

What is **not** done: the retrieval swap (RQ2) is implemented and tested but was not run; four of the six baseline
detectors and the distilled verifier were not run; the 100-question set, SciFact, FEVER and a test split were not
run or built; the judge has no two-annotator validation (the re-read is a single pass made with an LLM assistant);
the audit covers one deployed assistant and 20 questions. The report's Limitations section has the full list.

### Reproduce the numbers

```bash
make setup && source .venv/bin/activate
unzip data/runs/n5b_final.zip -d results/        # the saved conversations and detector tables (data/runs/README.md)
python scripts/paper_numbers.py --run results/n5b_final_nli --detectors results/n5b_final_nli \
    --first-run results/n5b_first_llama_agentic_nli \
    --reread data/annotations/n5b_flip_reread.jsonl \
    --audit results/audit_claude/2026-12-02_14-56-04 --audit-reread data/annotations/audit_claude_reread.jsonl \
    --examples paper/examples.json --out paper/generated
```

This rewrites `paper/generated/` (numbers, tables, figures, `summary.md`); with the same data it should leave
`git diff` empty for the numbers and tables (figure files can differ between matplotlib versions; `--no-figures`
skips them). The runs themselves were made on Google Colab with the notebooks in
[`notebooks/`](notebooks/README.md).

The detector and verifier tables in the zip can be rebuilt from the saved scores, without a GPU or a model:

```bash
python -m pressurerag.detectors.score --run results/n5b_final_nli --detector nli_entailment --from-scores
python scripts/eval_verifier.py --run results/n5b_final_nli/ollama_llama31     # and ollama_qwen3
```

## Quickstart

Needs [uv](https://docs.astral.sh/uv/) (`brew install uv` on a Mac); it fetches Python 3.11 for you.

```bash
git clone https://github.com/Nik-lesh/pressurerag.git && cd pressurerag
make setup && source .venv/bin/activate
make test      # unit tests + end-to-end smoke test (no GPU, no API keys)
make smoke     # same pipeline through Hydra; writes results/smoke/<timestamp>/
make tables RUN=results/smoke/<timestamp>
```

To package the code for submission, archive the commit rather than the folder, so that no virtual environment,
result, cache or `.env` file goes with it:

```bash
git archive --format=zip -o pressurerag-code.zip HEAD
```

Real models need extras and a vLLM server:

```bash
uv pip install -e ".[llm]"
cp .env.example .env                                  # fill in keys you need
sbatch scripts/slurm/vllm_server.sbatch meta-llama/Llama-3.1-8B-Instruct
export VLLM_BASE_URL=http://<gpu-node>:8000/v1
python scripts/run_experiment.py experiment=pilot model=llama31_8b system=agentic_rag
```

## What is where

| Path | What |
| --- | --- |
| `CLAUDE.md` | Project context, commands and rules (read this first) |
| `TASKS.md` | Who owns what, this sprint's to-dos and the semester milestones |
| `docs/experiment_protocol.md` | Conditions, pressure ladder, retrieval swap, audit protocol |
| `docs/data_schema.md` | JSONL formats for items, documents and trajectories |
| `docs/metrics.md` | Metric definitions used in the paper |
| `src/pressurerag/` | The package (see `CLAUDE.md` for the module map) |
| `configs/` | Hydra configs; pick components on the command line |
| `scripts/` | Experiment runner, table builder, SLURM templates; `paper_numbers.py` writes every number in the report |
| `paper/` | The report (ACL format) and its generated numbers, tables and figures |
| `notebooks/` | The Colab notebooks that produced the final runs |
| `data/runs/` | The saved conversations of the final runs (zip) |
| `data/annotations/` | Hand-check files and the re-read of the judge's flips |

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). In short: branch per task, small PRs, `make test && make lint`
before pushing, one teammate reviews, and every number comes from a run folder.
