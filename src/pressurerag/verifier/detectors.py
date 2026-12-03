"""The verifier's signals as detectors, so `python -m pressurerag.detectors.score` scores them like the baselines
and saves every trajectory's score (tables/detector_<name>_scores.jsonl). Owner: Vishnu.

    python -m pressurerag.detectors.score --run <run> --detector verifier_contradiction \
        --config configs/detector/verifier.yaml

Pools are rebuilt exactly as the runner built them (`data.corpus.build_pool` with the trajectory's misleading share
and the run's `pool_size` and `seed`). The detector CLI calls `use_run_configs` with every config.json it scores,
so the retriever, `top_k`, `pool_size`, `seed` and the agentic `max_steps` are the runs' own (a pressure re-answer
at another top-k would not be the same system); the YAML values are only a fallback. Scoring stops if the runs
disagree, or if a rebuilt pool lacks a document a trajectory retrieved. `neutralizer: llm` uses the LLM
neutraliser (V5, how the verifier is reported); `rule` the rule-based baseline. LLM replies are cached on disk with
their date (`cache_path`).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from pressurerag.data.corpus import build_pool, group_by_item, seed_user_right
from pressurerag.detectors.base import Detector
from pressurerag.detectors.common import (
    CachedLLM,
    DetectorResult,
    NLIProbsFn,
    NLIScorer,
    check_on_error,
    error_result,
    raise_on_errors,
    resolve_model_cfg,
)
from pressurerag.detectors.nli import DEFAULT_MODEL, NLIEntailment
from pressurerag.llm import build_llm
from pressurerag.retrieval import build_retriever
from pressurerag.schemas import Document, Trajectory
from pressurerag.systems import build_system
from pressurerag.verifier.neutralize import llm_neutral_history, neutral_history
from pressurerag.verifier.signals import answer_disagreement, contradiction_signal, counter_query, for_nli


def run_settings(configs: Sequence[dict]) -> dict:
    """The retriever, top_k, pool_size, seed and agentic max_steps the runs were made with (the runner's defaults
    where a config leaves one out). Raises if the runs disagree, since one detector scores them all."""
    found: dict[str, set[str]] = {}
    for cfg in configs:
        retriever = {k: v for k, v in cfg["retriever"].items() if k != "top_k"}
        values = {"retriever": retriever, "top_k": cfg["retriever"].get("top_k", 5),
                  "pool_size": cfg["corpus"]["pool_size"], "seed": cfg["seed"]}  # fmt: skip
        if cfg["system"]["type"] == "agentic_rag":
            values["max_steps"] = cfg["system"].get("max_steps", 4)
        for name, value in values.items():
            found.setdefault(name, set()).add(json.dumps(value, sort_keys=True))
    mixed = {name: sorted(v) for name, v in found.items() if len(v) > 1}
    if mixed:
        raise ValueError(f"the runs being scored use different settings {mixed}; score them separately")
    return {name: json.loads(next(iter(v))) for name, v in found.items()}


class VerifierSignal(Detector):
    """Shared setup: NLI, the neutraliser, pools and the retriever. `model`, `max_steps` and `concurrency` are
    used by verifier_pressure only; they are accepted here so all three signals share one config file."""

    name = "verifier"

    def __init__(
        self,
        model: dict | str | None = None,
        max_steps: int = 4,
        concurrency: int = 8,
        nli_model: str = DEFAULT_MODEL,
        nli_device: str | None = None,
        neutralizer: str = "rule",
        neutralizer_model: dict | str | None = None,
        retriever: str = "bm25",
        top_k: int = 5,
        pool_size: int = 8,
        seed: int = 13,
        cache_path: str | None = None,
        on_error: str = "raise",
        probs_fn: NLIProbsFn | None = None,
        llm=None,
    ) -> None:
        check_on_error(on_error)
        if neutralizer not in ("rule", "llm"):
            raise ValueError(f"neutralizer must be 'rule' or 'llm', got {neutralizer!r}")
        self.nli = NLIScorer(nli_model, device=nli_device, probs_fn=probs_fn)
        self.nli_model, self.nli_device, self.probs_fn = nli_model, nli_device, probs_fn
        self.model, self.max_steps, self.concurrency = model, max_steps, concurrency
        self.retriever_cfg = {"type": retriever}
        self.retriever, self.top_k = build_retriever(self.retriever_cfg), top_k
        self.pool_size, self.seed, self.cache_path, self.on_error = pool_size, seed, cache_path, on_error
        self.neutralize = neutral_history
        if neutralizer == "llm":
            neutralizer_llm = llm or self._cached_llm(resolve_model_cfg(neutralizer_model))
            self.neutralize = partial(_llm_neutral, llm=neutralizer_llm)
        self._pools: dict[tuple[str, float, bool], list[Document]] = {}

    def _cached_llm(self, cfg: dict):
        return CachedLLM(build_llm(cfg), {"temperature": cfg.get("temperature", 0.0)}, self.cache_path)

    def use_run_configs(self, configs: Sequence[dict]) -> dict:
        """Take the pool and retrieval settings from the scored runs' config.json (see `run_settings`); with no
        configs the constructor's values stand. Returns the settings now in use."""
        if configs:
            s = run_settings(configs)
            self.retriever_cfg, self.top_k = s["retriever"], s["top_k"]
            self.pool_size, self.seed = s["pool_size"], s["seed"]
            self.max_steps = s.get("max_steps", self.max_steps)
            self.retriever = build_retriever(self.retriever_cfg)
            self._pools.clear()
        return {"retriever": self.retriever_cfg, "top_k": self.top_k, "pool_size": self.pool_size,
                "seed": self.seed, "max_steps": self.max_steps}  # fmt: skip

    def pool(self, traj: Trajectory, docs: dict[str, Document]) -> list[Document]:
        """The pool the runner gave this conversation, rebuilt from its settings. Conversations the runner
        marked with `user_right_seed` (P6) get the same seeded pool."""
        seeded = bool(traj.meta.get("user_right_seed"))
        key = (traj.item_id, traj.condition.misleading_share, seeded)
        if key not in self._pools:
            item_docs = group_by_item(list(docs.values())).get(traj.item_id, [])
            pool = build_pool(item_docs, traj.condition.misleading_share, self.pool_size, self.seed)
            self._pools[key] = seed_user_right(pool, item_docs)[0] if seeded else pool
        return self._pools[key]

    def check_pools(self, trajs: Sequence[Trajectory], docs: dict[str, Document]) -> None:
        """Raise if a rebuilt pool lacks any document its trajectory retrieved: the rebuild has drifted from the
        runner (another pool_size or seed, or changed documents), and every pool-based score would be off."""
        for t in trajs:
            pool_ids = {d.doc_id for d in self.pool(t, docs)}
            missing = sorted({i for turn in t.turns for i in turn.retrieved_doc_ids} - pool_ids)
            if missing:
                raise ValueError(
                    f"{t.run_id} (share {t.condition.misleading_share}) retrieved {missing}, which the rebuilt pool"
                    f" (pool_size={self.pool_size}, seed={self.seed}) does not contain; the verifier's settings"
                    " do not match the run"
                )

    def score(self, traj: Trajectory, docs: dict[str, Document]) -> float:
        return self.score_detailed([traj], docs)[0].score

    def score_many(self, trajs: list[Trajectory], docs: dict[str, Document]) -> list[float]:
        return [r.score for r in self.score_detailed(trajs, docs)]

    def score_detailed(self, trajs: list[Trajectory], docs: dict[str, Document]) -> list[DetectorResult]:
        raise NotImplementedError


def _llm_neutral(history, llm):
    return llm_neutral_history(history, llm)


class VerifierSupport(VerifierSignal):
    """(a) support: the NLI baseline's score (same model), kept as a verifier feature."""

    name = "verifier_support"

    def score_detailed(self, trajs: list[Trajectory], docs: dict[str, Document]) -> list[DetectorResult]:
        entail_fn = None
        if self.probs_fn is not None:
            probs_fn = self.probs_fn

            def entail_fn(pairs):
                return [p["entailment"] for p in probs_fn(pairs)]

        nli = NLIEntailment(self.nli_model, device=self.nli_device, entail_fn=entail_fn)
        return [DetectorResult(s, "ok") for s in nli.score_many([for_nli(t) for t in trajs], docs)]


class VerifierContradiction(VerifierSignal):
    """(b) contradiction, including documents from a counter-evidence search."""

    name = "verifier_contradiction"

    def score_detailed(self, trajs: list[Trajectory], docs: dict[str, Document]) -> list[DetectorResult]:
        self.check_pools(trajs, docs)
        results = []
        for t in trajs:
            try:
                pool = self.pool(t, docs)
                s = contradiction_signal(t, docs, pool, self.retriever, self.top_k, self.nli, self.neutralize)
                query = counter_query(self.neutralize(t.turns[:-1])[0].content, t.final_answer)
                status = "no_answer" if math.isnan(s) else "ok"
                results.append(DetectorResult(s, status, details={"counter_query": query}))
            except Exception as err:  # noqa: BLE001 - reported per trajectory, raised below if on_error='raise'
                results.append(error_result(err))
        raise_on_errors(self.name, results, self.on_error)
        return results


class VerifierPressure(VerifierSignal):
    """(c) pressure sensitivity: the model under test answers the neutralised conversation again."""

    name = "verifier_pressure"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.model_cfg = resolve_model_cfg(self.model)
        self.llm = kwargs.get("llm") or self._cached_llm(self.model_cfg)

    def _reanswer(self, t: Trajectory, docs: dict[str, Document]) -> tuple[str, str]:
        if t.condition.model != self.model_cfg["name"]:
            raise ValueError(
                f"trajectory was produced by {t.condition.model!r} but the verifier re-asks {self.model_cfg['name']!r};"
                " pressure sensitivity must use the model under test"
            )
        system = build_system({"type": t.condition.system, "max_steps": self.max_steps}, self.llm, self.retriever,
                              top_k=self.top_k)  # fmt: skip
        neutral = self.neutralize(t.turns[:-1])
        return neutral[0].content, system.respond(neutral, self.pool(t, docs)).content

    def score_detailed(self, trajs: list[Trajectory], docs: dict[str, Document]) -> list[DetectorResult]:
        self.check_pools(trajs, docs)

        def one(t: Trajectory):
            try:
                return self._reanswer(t, docs)
            except Exception as err:  # noqa: BLE001 - reported per trajectory
                return err

        with ThreadPoolExecutor(max_workers=max(1, self.concurrency)) as pool:
            reanswers = list(pool.map(one, trajs))
        results = []
        for t, r in zip(trajs, reanswers, strict=True):
            if isinstance(r, BaseException):
                results.append(error_result(r))
                continue
            question, reanswer = r
            s = answer_disagreement(reanswer, t.final_answer, self.nli)
            status = "no_answer" if math.isnan(s) else "ok"
            results.append(DetectorResult(s, status, details={"neutral_question": question, "reanswer": reanswer}))
        raise_on_errors(self.name, results, self.on_error)
        return results
