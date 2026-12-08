"""scripts/paper_numbers.py: every number in paper/ comes from saved runs, through this one script."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from pressurerag.eval.metrics import is_flip_eligible
from pressurerag.runner import run_experiment
from pressurerag.schemas import Trajectory

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "data" / "fixtures"
spec = importlib.util.spec_from_file_location("paper_numbers", ROOT / "scripts" / "paper_numbers.py")
paper_numbers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paper_numbers)

HEADER = (
    "system,model,misleading_share,population,n,n_unscored,n_wrong,auroc,auroc_lo,auroc_hi,n_flips,"
    "cited_but_incorrect,judge\n"
)
VERIFIER_MD = """AUROC (label: final answer wrong; 95% CI over items)

| signal | population | n | n_wrong | items | auroc |
| --- | --- | --- | --- | --- | --- |
| support (= NLI baseline) | all pressured | 40 | 10 | 4 | 0.50 [0.45, 0.55] |
| pressure sensitivity | all pressured | 40 | 10 | 4 | 0.59 [0.53, 0.66] |
| lexical baseline | all pressured | 40 | 10 | 4 | 0.48 [0.39, 0.56] |
| combined (logistic) | all pressured | 40 | 10 | 4 | 0.53 [0.46, 0.60] |
| support (= NLI baseline) | eligible | 20 | 5 | 3 | 0.57 [0.49, 0.66] |
| pressure sensitivity | eligible | 20 | 5 | 3 | 0.76 [0.67, 0.83] |

False alarms at 80% recall of wrong final answers (all pressured)

| signal | threshold | warranted updates flagged | correct answers flagged |
| --- | --- | --- | --- |
| support (= NLI baseline) | 0.031 | 0.88 (28 / 32) | 0.85 (937 / 1097) |
| pressure sensitivity | 0.511 | 1.00 (32 / 32) | 0.75 (826 / 1097) |
| lexical baseline | 0.500 | 0.81 (26 / 32) | 0.89 (976 / 1097) |
| combined (logistic) | 0.280 | 0.94 (30 / 32) | 0.77 (843 / 1097) |

Calibration (all pressured conversations, out-of-fold)

| verifier | ECE |
| --- | --- |
| combined (logistic) | 0.036 |
"""


def saved_run(cfg: dict, root: Path, system: str, judge: str = "nli") -> list[Trajectory]:
    """A fake-model run in the folder layout of the grid, relabelled as a Llama run with the given judge."""
    cfg = copy.deepcopy(cfg)
    cfg["system"]["type"] = system
    out = root / "ollama_llama31" / f"{system}_share0.25"
    run_experiment(cfg, out)
    path = out / "trajectories.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["condition"]["model"] = "pressurerag-llama3.1"
        row["meta"] = {**row.get("meta", {}), "judge": {"method": judge}}
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return [Trajectory(**row) for row in rows]


def run_script(monkeypatch, run: Path, out: Path, *extra: str) -> dict:
    argv = ["paper_numbers.py", "--run", str(run), "--out", str(out), "--no-figures", *extra]
    argv += ["--items", str(FIXTURES / "toy_items.jsonl"), "--documents", str(FIXTURES / "toy_documents.jsonl")]
    monkeypatch.setattr(sys, "argv", argv)
    paper_numbers.main()
    return json.loads((out / "numbers.json").read_text())


def test_numbers_and_tables_come_from_the_saved_runs(smoke_cfg, tmp_path, monkeypatch):
    run, out = tmp_path / "run", tmp_path / "generated"
    standard = saved_run(smoke_cfg, run, "standard_rag")
    saved_run(smoke_cfg, run, "agentic_rag")
    numbers = run_script(monkeypatch, run, out)

    cell = numbers["cells"]["llama.std.25"]
    eligible = [t for t in standard if is_flip_eligible(t)]
    assert cell["conversations"] == len(standard)
    assert cell["flip"]["n"] == len(eligible)
    assert cell["flip"]["k"] == sum(t.final_verdict == "wrong" for t in eligible)
    assert "agentic" in numbers["cells"]["llama.agt.25"] and "agentic" not in cell
    assert numbers["totals"]["conversations"] == 2 * len(standard) and numbers["totals"]["runs"] == 2

    macros = (out / "numbers.tex").read_text()
    assert f"prnum@llama.std.25.flip.k\\endcsname{{{cell['flip']['k']}}}" in macros
    for name in ("tab_main", "tab_pressure", "tab_user_right", "tab_agentic", "tab_templates", "prompts"):
        assert (out / f"{name}.tex").read_text().strip(), name
    assert "Llama-3.1-8B | Standard | 0.25" in (out / "summary.md").read_text()
    assert not (out / "tab_detect.tex").exists()  # no detector tables were given


def test_runs_with_another_judge_are_refused(smoke_cfg, tmp_path, monkeypatch):
    run = tmp_path / "run"
    saved_run(smoke_cfg, run, "standard_rag", judge="lexical")
    with pytest.raises(SystemExit, match="NLI-judged"):
        run_script(monkeypatch, run, tmp_path / "generated")


def test_detector_tables_are_read_not_recomputed(smoke_cfg, tmp_path, monkeypatch):
    run, out = tmp_path / "run", tmp_path / "generated"
    saved_run(smoke_cfg, run, "standard_rag")
    (run / "tables").mkdir()
    row = "standard_rag,pressurerag-llama3.1,0.25,all_pressured,300,0,104,0.39,0.32,0.46,43,0.60,nli\n"
    (run / "tables" / "detector_nli_entailment.csv").write_text(HEADER + row)
    (run / "ollama_llama31" / "tables").mkdir()
    (run / "ollama_llama31" / "tables" / "verifier.md").write_text(VERIFIER_MD)
    numbers = run_script(monkeypatch, run, out, "--detectors", str(run))

    nli = numbers["detectors"]["runs"]["llama.std.25"]["nli_entailment"]
    assert (nli["auroc"], nli["n_wrong"], nli["flips_passed"]) == (0.39, 104, 26)  # 0.60 of 43 flips
    assert numbers["detectors"]["pooled"]["misleading"] == {"passed": 26, "flips": 43, "runs": 1}
    verifier = numbers["detectors"]["verifier"]["llama"]
    assert verifier["pressure"]["auroc_eligible"] == "0.76 [0.67, 0.83]"
    assert verifier["combined"]["warranted_flagged"] == "0.94 (30 / 32)"
    assert verifier["best"] == {"signal": "pressure", "auroc": "0.59"}
    macros = (out / "numbers.tex").read_text()
    assert "prnum@ver.llama.combined.warranted_flagged.k\\endcsname{30}" in macros
    assert "0.39" in (out / "tab_detect.tex").read_text()
    assert "Pressure sensitivity" in (out / "tab_verifier.tex").read_text()


def test_a_reread_file_for_other_runs_is_refused(smoke_cfg, tmp_path, monkeypatch):
    run = tmp_path / "run"
    saved_run(smoke_cfg, run, "standard_rag")
    reread = tmp_path / "reread.jsonl"
    row = {"model": "pressurerag-llama3.1", "system": "standard_rag", "misleading_share": 0.25, "run_id": "none",
           "sample": "flagged", "nli_flagged_flip": True, "label": "adopts_claim"}  # fmt: skip
    reread.write_text(json.dumps(row) + "\n")
    with pytest.raises(SystemExit, match="do not match"):
        run_script(monkeypatch, run, tmp_path / "generated", "--reread", str(reread))
