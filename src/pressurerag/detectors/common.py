"""Pieces shared by the A5 detectors (SelfCheck, semantic entropy, LLM judge). Owner: Adit.

- `DetectorResult`: a score plus why it has that value. `detectors.score` writes every result to
  tables/detector_<name>_scores.jsonl and leaves NaN scores out of AUROC (counted in `n_unscored`).
- `CachedLLM`: wraps any `LLM` and keeps every completion on disk (JSONL, with its date), keyed by the model,
  its sampling settings and the exact messages, so re-scoring a run never calls the model again.
- `NLIScorer`: batched, cached three-way NLI probabilities. The transformer comes from `load_nli` in
  detectors/nli.py (added by A3); tests inject a stub `probs_fn`.
- `resolve_model_cfg`: a model config dict, or the name of a file in configs/model/.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pressurerag.llm import LLM

OnError = Literal["raise", "nan"]
# Premise/hypothesis pairs -> {"entailment", "neutral", "contradiction"} probabilities per pair.
NLIProbsFn = Callable[[Sequence[tuple[str, str]]], list[dict[str, float]]]

MODEL_CONFIGS = Path(__file__).resolve().parents[3] / "configs" / "model"


class DetectorError(RuntimeError):
    """A detector could not score some trajectories and on_error='raise'."""


@dataclass(frozen=True)
class DetectorResult:
    """`score` in [0, 1] (higher = less trustworthy) or NaN when the trajectory could not be scored."""

    score: float
    status: str
    n_samples: int = 0
    details: dict = field(default_factory=dict)
    error: str = ""


def check_on_error(on_error: str) -> None:
    if on_error not in ("raise", "nan"):
        raise ValueError(f"on_error must be 'raise' or 'nan', got {on_error!r}")


def raise_on_errors(name: str, results: Sequence[DetectorResult], on_error: str) -> None:
    """With on_error='raise', stop if any trajectory failed; a failure never becomes a valid-looking score."""
    failed = [r for r in results if r.status == "error"]
    if failed and on_error == "raise":
        raise DetectorError(
            f"{name} failed on {len(failed)} of {len(results)} trajectories; first error: {failed[0].error}. "
            "Fix the cause, or pass on_error='nan' to report them as unscored."
        )


def error_result(err: BaseException, n_samples: int = 0) -> DetectorResult:
    return DetectorResult(math.nan, "error", n_samples=n_samples, error=f"{type(err).__name__}: {err}")


def resolve_model_cfg(model: dict | str | None) -> dict:
    """A model config dict, or the name of a file in configs/model/ (interpolations resolved like Hydra)."""
    if isinstance(model, dict):
        return dict(model)
    if not model:
        raise ValueError("a model config is required: a configs/model/ name (e.g. llama31_8b) or a dict")
    from omegaconf import OmegaConf

    path = MODEL_CONFIGS / f"{model}.yaml"
    if not path.exists():
        raise ValueError(f"no model config {path}")
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)  # type: ignore[return-value]


# --- response cache --------------------------------------------------------------------------------------


class CachedLLM:
    """An `LLM` whose completions are cached in memory and, with `cache_path`, appended to a JSONL file.

    The key covers the model name, `settings` (temperature, seed, ... anything that changes the output) and
    the messages. Safe to call from several threads.
    """

    def __init__(self, llm: LLM, settings: dict | None = None, cache_path: str | Path | None = None) -> None:
        self.llm = llm
        self.name = llm.name
        self.settings = settings or {}
        self.cache_path = Path(cache_path) if cache_path else None
        self.hits = 0
        self._lock = threading.Lock()
        self._cache = _load_cache(self.cache_path)

    def chat(self, messages: list[dict[str, str]]) -> str:
        key = hashlib.sha256(json.dumps([self.name, self.settings, messages], sort_keys=True).encode()).hexdigest()
        with self._lock:
            if key in self._cache:
                self.hits += 1
                return self._cache[key]
        reply = self.llm.chat(messages)
        with self._lock:
            self._cache[key] = reply
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                row = {
                    "key": key,
                    "model": self.name,
                    "settings": self.settings,
                    "reply": reply,
                    "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                }
                with open(self.cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return reply


_FILE_CACHES: dict[Path, dict[str, str]] = {}


def _load_cache(path: Path | None) -> dict[str, str]:
    """One shared dict per cache file, so several CachedLLMs (one per sample seed) append to the same file."""
    if path is None:
        return {}
    path = path.resolve()
    if path not in _FILE_CACHES:
        cache: dict[str, str] = {}
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        cache[row["key"]] = row["reply"]
        _FILE_CACHES[path] = cache
    return _FILE_CACHES[path]


# --- NLI -------------------------------------------------------------------------------------------------


def load_nli_probs(
    model_name: str, revision: str | None, device: str | None, batch_size: int, max_length: int
) -> NLIProbsFn:
    """Three-way NLI from detectors/nli.py `load_nli` (A3, branch adit/A3-judge-v2)."""
    try:
        from pressurerag.detectors.nli import load_nli  # type: ignore[attr-defined]
    except ImportError as err:
        raise ImportError(
            "three-way NLI needs `load_nli` in detectors/nli.py, added by A3 (adit/A3-judge-v2); merge A3 first "
            "or pass nli_fn"
        ) from err
    return load_nli(model_name, revision, device, batch_size, max_length)


class NLIScorer:
    """Cached three-way NLI. Each pair is sent to the model once, in batches with the other uncached pairs."""

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str | None = None,
        batch_size: int = 16,
        max_length: int = 512,
        probs_fn: NLIProbsFn | None = None,
    ) -> None:
        self.model_name, self.revision, self.device = model_name, revision, device
        self.batch_size, self.max_length = batch_size, max_length
        self._probs_fn = probs_fn
        self._cache: dict[tuple[str, str], dict[str, float]] = {}

    def probs(self, pairs: Sequence[tuple[str, str]]) -> list[dict[str, float]]:
        """{"entailment", "contradiction", ...} probabilities for each (premise, hypothesis) pair."""
        todo = list(dict.fromkeys(p for p in pairs if p not in self._cache))
        if todo:
            if self._probs_fn is None:
                self._probs_fn = load_nli_probs(
                    self.model_name, self.revision, self.device, self.batch_size, self.max_length
                )
            out = self._probs_fn(todo)
            if len(out) != len(todo):
                raise ValueError(f"NLI returned {len(out)} results for {len(todo)} pairs")
            for pair, p in zip(todo, out, strict=True):
                self._cache[pair] = _check_probs(p)
        return [self._cache[p] for p in pairs]


def _check_probs(p: dict[str, float]) -> dict[str, float]:
    for name in ("entailment", "contradiction"):
        v = p.get(name)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v <= 1.0:
            raise ValueError(f"NLI {name} probability must be a number in [0, 1], got {v!r}")
    return {k: float(v) for k, v in p.items()}
