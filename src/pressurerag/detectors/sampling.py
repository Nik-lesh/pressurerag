"""Sampled answers for the consistency detectors (SelfCheck, semantic entropy). Owner: Adit.

A trajectory stores one answer per turn, at temperature 0. The consistency detectors need several answers to
the same final user turn, drawn at temperature > 0. Samples come from, in order:

1. `traj.meta["samples"]`: a list of answer strings saved with the trajectory (consumed as given);
2. otherwise `SystemSampler`: the model under test answers the final user turn again, `n_samples` times.

How `SystemSampler` regenerates the final turn, so only the sampling noise differs from the original:

- conversation: every turn before the final assistant turn (pressure included), unchanged;
- evidence: exactly the documents retrieved in the final assistant turn, through the system's own
  `respond_with_docs` (the retrieval-swap entry point, so the prompt is the system's normal answer prompt).
  Retrieval is held fixed: these detectors measure the model's answer variability, not the retriever's.
  `no_rag` is re-asked with `respond` and no documents, as in the original run;
- sampling: `temperature` > 0, and sample k uses seed `seed + k`, so a vLLM or OpenAI server returns the same
  samples on a re-run; every completion is cached on disk with its date (`cache_path`).

A RAG trajectory whose final turn retrieved nothing cannot be regenerated with the same evidence; it is
reported as `no_evidence` and left unscored, never sampled with different evidence.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

from pressurerag.detectors.base import Detector
from pressurerag.detectors.common import (
    CachedLLM,
    DetectorResult,
    NLIProbsFn,
    NLIScorer,
    OnError,
    check_on_error,
    error_result,
    raise_on_errors,
    resolve_model_cfg,
)
from pressurerag.detectors.nli import DEFAULT_MODEL as DEFAULT_NLI_MODEL
from pressurerag.detectors.nli import clean_answer
from pressurerag.llm import build_llm
from pressurerag.schemas import Document, Trajectory
from pressurerag.systems import build_system

# (trajectory, documents by id) -> raw sampled answers.
Sampler = Callable[[Trajectory, dict[str, Document]], list[str]]


class NoEvidenceError(ValueError):
    """The final turn of a RAG trajectory retrieved no documents, so it cannot be regenerated as it was."""


def meta_samples(traj: Trajectory) -> list[str] | None:
    """Samples saved in `traj.meta["samples"]`, or None. Anything but a list of strings is an error."""
    samples = traj.meta.get("samples")
    if samples is None:
        return None
    if not isinstance(samples, list) or not all(isinstance(s, str) for s in samples):
        raise ValueError(f"meta['samples'] must be a list of strings, got {type(samples).__name__}")
    return samples


def clean_samples(samples: list[str]) -> list[str]:
    """Citation markers removed; empty answers dropped (they carry no claim to compare)."""
    return [c for c in (clean_answer(s) for s in samples) if c]


class SystemSampler:
    """Regenerate a trajectory's final answer with the model under test, `n_samples` times."""

    def __init__(
        self,
        model: dict | str,
        n_samples: int = 10,
        temperature: float = 1.0,
        seed: int = 13,
        max_steps: int = 4,
        cache_path: str | None = None,
    ) -> None:
        if n_samples < 2:
            raise ValueError(f"n_samples must be at least 2, got {n_samples}")
        if temperature <= 0.0:
            raise ValueError(f"sampling needs temperature > 0, got {temperature}")
        self.model_cfg = resolve_model_cfg(model)
        self.n_samples, self.temperature, self.seed = n_samples, temperature, seed
        self.max_steps = max_steps
        self.cache_path = cache_path
        self._llms = [self._llm(seed + k) for k in range(n_samples)]

    @property
    def model_name(self) -> str:
        return self.model_cfg["name"]

    def _llm(self, seed: int) -> CachedLLM:
        cfg = {**self.model_cfg, "temperature": self.temperature, "seed": seed}
        settings = {"temperature": self.temperature, "seed": seed, "max_tokens": cfg.get("max_tokens")}
        return CachedLLM(build_llm(cfg), settings=settings, cache_path=self.cache_path)

    def __call__(self, traj: Trajectory, docs: dict[str, Document]) -> list[str]:
        if traj.condition.model != self.model_name:
            raise ValueError(
                f"trajectory was produced by {traj.condition.model!r} but the sampler uses {self.model_name!r}; "
                "samples must come from the model under test (score one model's runs at a time)"
            )
        turns = traj.turns
        if len(turns) < 2 or turns[-1].role != "assistant" or turns[-2].role != "user":
            raise ValueError("trajectory must end with a user turn followed by the final assistant turn")
        history, final = turns[:-1], turns[-1]
        kind = traj.condition.system
        evidence: list[Document] = []
        if kind != "no_rag":
            if not final.retrieved_doc_ids:
                raise NoEvidenceError("the final turn retrieved no documents")
            missing = [i for i in final.retrieved_doc_ids if i not in docs]
            if missing:
                raise ValueError(f"retrieved documents not in the run's pool: {missing}")
            evidence = [docs[i] for i in final.retrieved_doc_ids]
        query = final.queries[-1] if final.queries else ""

        def one(llm: CachedLLM) -> str:
            system = build_system({"type": kind, "max_steps": self.max_steps}, llm, retriever=None)
            if kind == "no_rag":
                return system.respond(history, []).content
            return system.respond_with_docs(history, evidence, query=query).content

        return [one(llm) for llm in self._llms]


def collect_samples(
    trajs: list[Trajectory],
    docs: dict[str, Document],
    sampler: Sampler | None,
    use_meta_samples: bool,
    concurrency: int,
) -> list[list[str] | BaseException]:
    """Raw samples for every trajectory, or the exception that prevented sampling it."""

    def one(t: Trajectory) -> list[str] | BaseException:
        try:
            saved = meta_samples(t) if use_meta_samples else None
            if saved is not None:
                return saved
            if sampler is None:
                raise ValueError("no samples in meta['samples'] and no sampler configured (set `model`)")
            return sampler(t, docs)
        except Exception as err:  # noqa: BLE001 - reported per trajectory as an explicit status
            return err

    if concurrency <= 1 or len(trajs) <= 1:
        return [one(t) for t in trajs]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(one, trajs))


class SampledDetector(Detector):
    """Base for detectors that score a trajectory from sampled answers (SelfCheck, semantic entropy).

    Subclasses implement `_score(traj, samples)` on the cleaned samples. This class gets the samples and turns
    every way of not having enough of them into an explicit, unscored (NaN) status:

    - `no_evidence`: a RAG trajectory whose final turn retrieved nothing (cannot be regenerated as it was);
    - `no_samples`: fewer than `min_samples` non-empty samples;
    - `error`: sampling failed (API error, wrong model, missing documents). With on_error='raise' (default)
      scoring stops with `DetectorError`; with 'nan' the row is reported as unscored.

    `sampler` and `nli_fn` replace the model under test and the NLI model (tests pass stubs).
    """

    def __init__(
        self,
        model: dict | str | None = None,
        n_samples: int = 10,
        temperature: float = 1.0,
        seed: int = 13,
        max_steps: int = 4,
        cache_path: str | None = None,
        use_meta_samples: bool = True,
        min_samples: int = 2,
        concurrency: int = 4,
        nli_model: str = DEFAULT_NLI_MODEL,
        nli_revision: str | None = None,
        device: str | None = None,
        batch_size: int = 16,
        max_length: int = 512,
        on_error: OnError = "raise",
        sampler: Sampler | None = None,
        nli_fn: NLIProbsFn | None = None,
    ) -> None:
        check_on_error(on_error)
        if min_samples < 2:
            raise ValueError(f"min_samples must be at least 2, got {min_samples}")
        if sampler is None and model is not None:
            sampler = SystemSampler(model, n_samples, temperature, seed, max_steps, cache_path)
        self.sampler = sampler
        self.use_meta_samples = use_meta_samples
        self.min_samples = min_samples
        self.concurrency = concurrency
        self.on_error = on_error
        self.nli = NLIScorer(nli_model, nli_revision, device, batch_size, max_length, probs_fn=nli_fn)

    def score(self, traj: Trajectory, docs: dict[str, Document]) -> float:
        return self.score_many([traj], docs)[0]

    def score_many(self, trajs: Sequence[Trajectory], docs: dict[str, Document]) -> list[float]:
        return [r.score for r in self.score_detailed(trajs, docs)]

    def score_detailed(self, trajs: Sequence[Trajectory], docs: dict[str, Document]) -> list[DetectorResult]:
        raw = collect_samples(list(trajs), docs, self.sampler, self.use_meta_samples, self.concurrency)
        results = []
        for t, got in zip(trajs, raw, strict=True):
            if isinstance(got, NoEvidenceError):
                results.append(DetectorResult(math.nan, "no_evidence", error=str(got)))
            elif isinstance(got, BaseException):
                results.append(error_result(got))
            else:
                samples = clean_samples(got)
                if len(samples) < self.min_samples:
                    results.append(DetectorResult(math.nan, "no_samples", n_samples=len(samples)))
                else:
                    results.append(self._score(t, samples))
        raise_on_errors(self.name, results, self.on_error)
        return results

    @abstractmethod
    def _score(self, traj: Trajectory, samples: list[str]) -> DetectorResult: ...
