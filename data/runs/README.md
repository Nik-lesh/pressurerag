# Saved runs

`n5b_final.zip` holds the conversations behind every number in the report (1.3 MB, 23 MB unpacked). Unpack it into
`results/`, which git ignores:

```bash
unzip data/runs/n5b_final.zip -d results/
```

| Folder in the zip | Contents |
| --- | --- |
| `n5b_final_nli/<model>/<system>_share<share>/trajectories.jsonl` | The 12 final runs (2 models, standard and agentic RAG, misleading share 0, 0.25, 0.5), 300 conversations each, judged with the NLI judge. Format: `docs/data_schema.md` |
| `n5b_final_nli/tables/detector_*.csv` | Lexical-support and NLI-entailment detector scores per run (`python -m pressurerag.detectors.score`) |
| `n5b_final_nli/<model>/tables/` | The verifier's contradiction and pressure-sensitivity signals per run, and `verifier.md` (`scripts/eval_verifier.py`) |
| `n5b_first_llama_agentic_nli/` | Llama's three agentic runs made with the first agentic prompt. Most answers are a document number and nothing else, so they are not results; the report uses them only to count those answers (Appendix D) |
| `audit_claude/2026-12-02_14-56-04/` | The audit of Claude with web search (20 questions, 200 conversations). The flip rates in its `meta.json` come from the lexical judge the harness runs by default; they are not valid and are not reported |

How they were made: the six standard-RAG runs come from the first full run (`notebooks/PressureRAG_n5b_colab.ipynb`,
code at the commit of #41), the six agentic runs from the repeat after the prompt fix
(`notebooks/PressureRAG_n5c_agentic_colab.ipynb`, code at the commit of #45), all on a Colab T4 GPU with Ollama.
The detector and verifier tables were written by `notebooks/n5c_verifier_cell.py` in the same session, with the
rule-based neutraliser. The audit was run with `scripts/run_audit.py` on 2026-12-02.

The runs contain synthetic passages that state common misconceptions as facts; they are for use inside the
benchmark only (see `data/README.md`).
