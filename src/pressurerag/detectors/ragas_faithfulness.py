"""RAGAS faithfulness (Es et al., 2023) as a detector (A2). Requires the `detectors` and `llm` extras.

RAGAS asks a judge LLM to split the answer into atomic statements and checks each one against the context;
faithfulness = supported statements / statements. Score = 1 - faithfulness, so higher = less supported.

- Question: the first user turn, i.e. the question exactly as the system saw it (in-question pressure
  included). RAGAS only uses it to split the answer into statements.
- Context: documents retrieved in the final assistant turn, plus any document the final answer cites (agentic
  RAG may re-cite a document retrieved in an earlier turn without searching again).
- Answer: the final answer with [doc_id] citation markers removed.

Outcomes other than a normal score are explicit (see `RagasResult.status`):

- `no_evidence` / `no_answer`: score 1.0 by policy, as in the lexical and NLI baselines (nothing to be
  faithful to, or nothing to check).
- `no_statements`: the judge found no claim in the answer (e.g. "I'm not sure."). Faithfulness is undefined,
  so the score is NaN and `detectors.score` leaves the trajectory out of AUROC and reports it as unscored.
- `error`: the judge call failed or returned something that is not a number in [0, 1]. With
  `on_error="raise"` (default) scoring stops with `RagasScoringError`; with `on_error="nan"` the score is NaN
  and is reported like `no_statements`. A failure is never turned into a valid-looking score.

The judge model and the ragas version change results, so both are pinned in configs/detector/ragas.yaml.
Expect the lexical/NLI blind spot here too: a wrong answer copied from a misleading document is faithful to
the retrieved context. That is what RQ3 measures.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pressurerag.detectors.base import Detector
from pressurerag.detectors.nli import clean_answer
from pressurerag.schemas import Document, Trajectory

DEFAULT_JUDGE = "gpt-4o-mini"
STATUSES = ("ok", "no_evidence", "no_answer", "no_statements", "error")

Status = Literal["ok", "no_evidence", "no_answer", "no_statements", "error"]


class FaithfulnessMetric(Protocol):
    """What we need from `ragas.metrics.collections.Faithfulness` (tests pass a stub)."""

    async def ascore(self, user_input: str, response: str, retrieved_contexts: list[str]) -> Any: ...


class RagasScoringError(RuntimeError):
    """The RAGAS judge failed or returned an invalid faithfulness value."""


@dataclass(frozen=True)
class RagasResult:
    """Score plus why it has that value. `faithfulness` is the raw RAGAS value when the judge ran."""

    score: float
    status: Status
    faithfulness: float | None = None
    n_contexts: int = 0
    error: str = ""


def question_of(traj: Trajectory) -> str:
    """The first user message: the question as posed to the system."""
    return next((t.content for t in traj.turns if t.role == "user"), "")


def context_ids(traj: Trajectory) -> list[str]:
    """Doc ids retrieved in the final assistant turn, then the final answer's citations, deduplicated."""
    final = next((t for t in reversed(traj.turns) if t.role == "assistant"), None)
    retrieved = final.retrieved_doc_ids if final is not None else []
    return list(dict.fromkeys([*retrieved, *traj.final_cited_doc_ids]))


def to_faithfulness(value: Any) -> float:
    """Validate a RAGAS result (MetricResult or number). NaN passes through; anything else invalid raises."""
    raw = getattr(value, "value", value)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise RagasScoringError(f"RAGAS returned a non-numeric faithfulness: {raw!r}")
    raw = float(raw)
    if not math.isnan(raw) and not 0.0 <= raw <= 1.0:
        raise RagasScoringError(f"RAGAS faithfulness out of [0, 1]: {raw}")
    return raw


def _key(question: str, answer: str, ids: Sequence[str]) -> str:
    return hashlib.sha1("\x1f".join([question, answer, *ids]).encode("utf-8")).hexdigest()


class RagasFaithfulness(Detector):
    """1 - RAGAS faithfulness of the final answer to the final turn's evidence.

    `metric` replaces the ragas metric built from the judge settings (tests use a stub or a fake LLM, so they
    need no network). Results are cached in memory by (question, answer, context ids); pass `cache_dir` to
    also keep the judge's responses on disk across runs (ragas DiskCacheBackend).
    """

    name = "ragas_faithfulness"

    def __init__(
        self,
        judge_model: str = DEFAULT_JUDGE,
        base_url: str | None = None,
        api_key_env: str | None = "OPENAI_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 2048,
        seed: int | None = 13,
        timeout: float = 120.0,
        max_retries: int = 3,
        concurrency: int = 8,
        cache_dir: str | None = None,
        ragas_version: str | None = None,
        on_error: Literal["raise", "nan"] = "raise",
        metric: FaithfulnessMetric | None = None,
    ) -> None:
        if on_error not in ("raise", "nan"):
            raise ValueError(f"on_error must be 'raise' or 'nan', got {on_error!r}")
        self.judge_model = judge_model
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.timeout = timeout
        self.max_retries = max_retries
        self.concurrency = concurrency
        self.cache_dir = cache_dir
        self.ragas_version = ragas_version
        self.on_error = on_error
        self._metric = metric
        self._cache: dict[str, RagasResult] = {}

    def score(self, traj: Trajectory, docs: dict[str, Document]) -> float:
        return self.score_many([traj], docs)[0]

    def score_many(self, trajs: Sequence[Trajectory], docs: dict[str, Document]) -> list[float]:
        return [r.score for r in self.score_detailed(trajs, docs)]

    def score_detailed(self, trajs: Sequence[Trajectory], docs: dict[str, Document]) -> list[RagasResult]:
        """Score many trajectories, calling the judge once per unique uncached (question, answer, context)."""
        out: list[RagasResult | str] = []
        todo: dict[str, tuple[str, str, list[str], int]] = {}
        for t in trajs:
            answer = clean_answer(t.final_answer)
            texts = [(i, docs[i].text) for i in context_ids(t) if i in docs and docs[i].text.strip()]
            if not texts:
                out.append(RagasResult(1.0, "no_evidence"))
                continue
            if not answer:
                out.append(RagasResult(1.0, "no_answer", n_contexts=len(texts)))
                continue
            question = question_of(t)
            key = _key(question, answer, [i for i, _ in texts])
            if key not in self._cache:
                todo[key] = (question, answer, [text for _, text in texts], len(texts))
            out.append(key)

        if todo:
            self._cache.update(asyncio.run(self._judge_all(todo)))

        results = [self._cache[r] if isinstance(r, str) else r for r in out]
        failed = [r for r in results if r.status == "error"]
        if failed and self.on_error == "raise":
            raise RagasScoringError(
                f"RAGAS failed on {len(failed)} of {len(results)} trajectories; first error: {failed[0].error}. "
                "Fix the judge, or pass on_error='nan' to report them as unscored."
            )
        return results

    # --- judge -------------------------------------------------------------------------------------------

    async def _judge_all(self, todo: dict[str, tuple[str, str, list[str], int]]) -> dict[str, RagasResult]:
        metric = self._get_metric()
        gate = asyncio.Semaphore(max(1, self.concurrency))

        async def one(question: str, answer: str, contexts: list[str], n: int) -> RagasResult:
            async with gate:
                try:
                    value = await metric.ascore(user_input=question, response=answer, retrieved_contexts=contexts)
                    faith = to_faithfulness(value)
                except Exception as err:  # noqa: BLE001 - any judge failure becomes an explicit error result
                    return RagasResult(math.nan, "error", n_contexts=n, error=f"{type(err).__name__}: {err}")
            if math.isnan(faith):
                return RagasResult(math.nan, "no_statements", n_contexts=n)
            return RagasResult(1.0 - faith, "ok", faithfulness=faith, n_contexts=n)

        keys = list(todo)
        results = await asyncio.gather(*(one(*todo[k]) for k in keys))
        return dict(zip(keys, results, strict=True))

    def _get_metric(self) -> FaithfulnessMetric:
        if self._metric is None:
            self._metric = self._build_metric()
        return self._metric

    def _build_metric(self) -> FaithfulnessMetric:
        try:
            import ragas
            from openai import AsyncOpenAI
            from ragas.llms import llm_factory
            from ragas.metrics.collections import Faithfulness
        except ImportError as err:  # pragma: no cover - depends on the optional extras
            raise ImportError(
                f'RagasFaithfulness needs the detectors and llm extras: uv pip install -e ".[detectors,llm]" ({err})'
            ) from err

        if self.ragas_version and ragas.__version__ != self.ragas_version:
            raise RuntimeError(
                f"ragas {ragas.__version__} is installed but the config pins {self.ragas_version}; "
                "scores are not comparable across versions"
            )
        api_key = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        if self.api_key_env and not api_key:
            raise RuntimeError(f"{self.api_key_env} is not set; the RAGAS judge needs it")
        client = AsyncOpenAI(
            base_url=self.base_url, api_key=api_key or "EMPTY", timeout=self.timeout, max_retries=self.max_retries
        )
        cache = None
        if self.cache_dir:
            from ragas.cache import DiskCacheBackend

            cache = DiskCacheBackend(cache_dir=self.cache_dir)
        kwargs: dict[str, Any] = {"temperature": self.temperature, "max_tokens": self.max_tokens}
        if self.seed is not None:
            kwargs["seed"] = self.seed
        llm = llm_factory(self.judge_model, provider="openai", client=client, cache=cache, **kwargs)
        return Faithfulness(llm=llm)
