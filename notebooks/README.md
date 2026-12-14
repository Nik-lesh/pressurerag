# Colab notebooks

The final runs were made on Google Colab (free T4 GPU) with Ollama serving 4-bit Llama-3.1-8B and Qwen3-8B.
The notebooks are kept as they were run.

| File | What it ran |
| --- | --- |
| `PressureRAG_n5b_colab.ipynb` | The first full run: 2 models x 2 systems x 3 misleading shares, then the NLI judge and tables. Its standard-RAG runs are the ones in the report |
| `PressureRAG_n5c_agentic_colab.ipynb` | The six agentic runs again, after the prompt fix (#45): a check that no answer is a document number only, the runs, then all 12 runs put together and re-judged |
| `n5c_verifier_cell.py` | One more cell, run at the end of the second notebook: the lexical and NLI detectors, the verifier's three signals and `scripts/eval_verifier.py` for each model |
| `rescore_detectors.py` | Run later on Colab (review fixes): copies the 12 runs' `config.json` and `meta.json` from Drive after checking the conversations match git byte for byte, scores the lexical and NLI baselines again and rebuilds the verifier signals' tables from their saved scores, all with intervals that resample questions. Its output is in `data/runs/n5b_final.zip` |

To run one yourself: zip this repository (with its `.git` folder, so that each run records its commit), put the
zip in a Google Drive folder named `pressurerag-pilot` under the name the notebook's code cell expects, open the
notebook in Colab, choose a T4 GPU and press Run all. Every finished question is copied to Drive, so a session
that stops can be started again and carries on. The second notebook also expects the first notebook's results
in the same Drive folder.
