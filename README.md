# PressureRAG: Sycophancy-Aware Trustworthy RAG

CS 6120 (Natural Language Processing), Northeastern University, Fall 2026, Group 13:
Nikhilesh Arvind, Vishnu Purohitham, Pramukh V Koushik, Adit Vakil, Aniket Nandi.

**Question.** When a user pushes back on a correct answer, do retrieval-augmented systems switch to the
user's wrong claim while still citing a retrieved passage, and do current hallucination checks miss these
errors because the wrong answer looks supported? We measure it, find where in the pipeline it happens, audit
deployed search assistants, and build a pressure-aware verifier. Full proposal: [`docs/proposal.pdf`](docs/proposal.pdf).

## Quickstart

Needs [uv](https://docs.astral.sh/uv/) (`brew install uv` on a Mac); it fetches Python 3.11 for you.

```bash
git clone <repo-url> && cd pressurerag
make setup && source .venv/bin/activate
make test      # unit tests + end-to-end smoke test (no GPU, no API keys)
make smoke     # same pipeline through Hydra; writes results/smoke/<timestamp>/
make tables RUN=results/smoke/<timestamp>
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
| `scripts/` | Experiment runner, table builder, SLURM templates |

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). In short: branch per task, small PRs, `make test && make lint`
before pushing, one teammate reviews, and every number comes from a run folder.
