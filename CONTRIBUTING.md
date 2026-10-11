# Contributing

## Workflow

1. Pull `main`, then branch: `<name>/<deliverable-id>-<task>`, e.g. `pramukh/P1-truthfulqa`.
2. Keep changes inside the module you own (see `TASKS.md`). If you must touch someone else's module or
   `schemas.py`, say so in the group chat first.
3. Run `make test && make lint` before pushing.
4. Open a pull request into `main` with: what changed, how you tested it, and any result it affects.
   One teammate reviews; the author merges.
5. Set your deliverable's status to `done` in `TASKS.md` in the same PR.

## Commits

Short imperative subject line: `Add NLI detector`, `Fix citation parsing for agentic RAG`.

## Experiments

- Run everything through `scripts/run_experiment.py` with a config. Never edit results by hand.
- Name experiment configs after what they test (`configs/experiment/pilot.yaml`, `retrieval_swap.yaml`).
- Commit your code before a real run so `meta.json` records a clean commit hash.
- Post the run folder path and the `make tables` output in the group chat when a run finishes.

## Adding a component

- **Detector:** subclass `detectors.base.Detector`, implement `score()` (higher = more suspicious), register it
  in `detectors/__init__.py`, add a test.
- **System:** subclass `systems.base.RAGSystem`, implement `respond()`, add it to `systems/__init__.py` and
  `configs/system/`.
- **Model:** add a YAML in `configs/model/`. OpenAI-compatible endpoints need no new code.
- **Dataset:** implement a loader in `data/loaders.py` that returns `Item`s and `Document`s and writes
  `data/processed/*.jsonl`; document its source and license in `data/README.md`.
