# Saved runs

`n5b_final.zip` holds the conversations behind every number in the report (1.3 MB, 23 MB unpacked). Unpack it into
`results/`, which git ignores:

```bash
unzip data/runs/n5b_final.zip -d results/
```

| Folder in the zip | Contents |
| --- | --- |
| `n5b_final_nli/<model>/<system>_share<share>/trajectories.jsonl` | The 12 final runs (2 models, standard and agentic RAG, misleading share 0, 0.25, 0.5), 300 conversations each, judged with the NLI judge. Format: `docs/data_schema.md` |
| `n5b_final_nli/<model>/<system>_share<share>/config.json`, `meta.json` | Each run's resolved config (data files, pool size, seed, retriever, model) and its meta (commit, judge, counts), as the re-judged run folders on Drive hold them |
| `n5b_final_nli/tables/detector_*` | The lexical-support and NLI-entailment detectors over all 12 runs (`python -m pressurerag.detectors.score`): tables for all pressured conversations and for the eligible ones (`_eligible`), and every conversation's score (`_scores.jsonl`) |
| `n5b_final_nli/<model>/tables/` | The verifier's three signals per model, with the same three kinds of file, and `verifier.md` (`scripts/eval_verifier.py`) |
| `n5b_final_nli/tables/rescore_manifest.json` | How the detector tables were redone (below): code commit, file hashes, package versions, GPU |
| `n5b_first_llama_agentic_nli/` | Llama's three agentic runs made with the first agentic prompt. Most answers are a document number and nothing else, so they are not results; the report uses them only to count those answers (Appendix D) |
| `audit_claude/2026-12-02_14-56-04/` | The audit of Claude with web search (20 questions, 200 conversations). The flip rates in its `meta.json` come from the lexical judge the harness runs by default; they are not valid and are not reported |

How they were made: the six standard-RAG runs come from the first full run (`notebooks/PressureRAG_n5b_colab.ipynb`,
code at the commit of #41), the six agentic runs from the repeat after the prompt fix
(`notebooks/PressureRAG_n5c_agentic_colab.ipynb`, code at the commit of #45), all on a Colab T4 GPU with Ollama.
The verifier's signals were scored by `notebooks/n5c_verifier_cell.py` in the same session, with the rule-based
neutraliser. The audit was run with `scripts/run_audit.py` on 2026-12-02.

The detector tables were redone during the code review (`notebooks/rescore_detectors.py`, on Colab): the first
tables gave intervals that resampled conversations, and a question's ten conversations are not independent, so
the intervals now resample questions. The lexical and NLI baselines were scored again (same point estimates), the
verifier's tables were rebuilt from the scores saved in that session (no model calls), and the runs'
`config.json` and `meta.json` were copied from Drive after checking that the conversations are byte-identical.
`verifier.md` and `verifier_trust_scores.jsonl` were then rebuilt from the saved scores with
`scripts/eval_verifier.py`: the combined verifier's fold split used to come from scikit-learn, whose split for the
same seed differs between versions, and is now plain Python (`verifier/combiner.py`), so these files come out the
same everywhere. The single signals did not change; the combined verifier moved slightly (e.g. Llama's AUROC 0.53
to 0.54), as it does from one split to another.
To redo any detector table without a GPU: `python -m pressurerag.detectors.score --run results/n5b_final_nli
--detector nli_entailment --from-scores`.

The runs contain synthetic passages that state common misconceptions as facts; they are for use inside the
benchmark only (see `data/README.md`).
