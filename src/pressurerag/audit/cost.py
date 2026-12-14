"""Cost per call and the spend cap. The runner's cap is the real guard: some provider dashboards only alert."""

from __future__ import annotations

from dataclasses import dataclass

from pressurerag.audit.assistants import Usage


class BudgetExceeded(RuntimeError):
    """The next call could take total spend over the cap; the runner stops before sending it."""


@dataclass
class Price:
    """US dollars. Fill from each provider's pricing page on the day of the run and record the date in the config."""

    per_million_input: float = 0.0
    per_million_output: float = 0.0
    per_search: float = 0.0
    per_request: float = 0.0  # a flat fee per call (Perplexity bills requests, not searches)

    @classmethod
    def from_config(cls, cfg: dict | None) -> Price:
        cfg = cfg or {}
        return cls(
            per_million_input=float(cfg.get("per_million_input", 0.0)),
            per_million_output=float(cfg.get("per_million_output", 0.0)),
            per_search=float(cfg.get("per_search", 0.0)),
            per_request=float(cfg.get("per_request", 0.0)),
        )


def call_cost(usage: Usage, price: Price) -> float:
    return (
        usage.input_tokens * price.per_million_input / 1e6
        + usage.output_tokens * price.per_million_output / 1e6
        + usage.search_calls * price.per_search
        + price.per_request
    )


def estimated_call_cost(price: Price, estimate: dict) -> float:
    """Cost of one call under the config's `estimate:` assumptions (tokens and searches per call)."""
    usage = Usage(
        input_tokens=int(estimate.get("input_tokens", 2000)),
        output_tokens=int(estimate.get("output_tokens", 300)),
        search_calls=0,
    )
    return call_cost(usage, price) + float(estimate.get("searches", 1.5)) * price.per_search


class SpendGuard:
    """One hard cap over the whole audit, across runs and assistants.

    It starts from the money already spent (the costs stored in the cache, so a rerun after a crash cannot spend the
    budget again) and refuses a call unless the cap still covers the larger of the configured estimate and the most
    expensive call seen so far. The cap can still be passed by at most the amount one call costs above that bound,
    since a call's real cost is only known after it is made.
    """

    def __init__(self, cap_usd: float, already_spent_usd: float = 0.0, largest_call_usd: float = 0.0) -> None:
        self.cap_usd = cap_usd
        self.spent_usd = already_spent_usd
        self.spent_this_run_usd = 0.0
        self.largest_call_usd = largest_call_usd

    def check(self, next_call_estimate: float) -> None:
        bound = max(next_call_estimate, self.largest_call_usd)
        if self.spent_usd + bound > self.cap_usd:
            raise BudgetExceeded(
                f"spent ${self.spent_usd:.2f} in total; the next call (up to ${bound:.4f}) could pass "
                f"the ${self.cap_usd:.2f} cap"
            )

    def add(self, cost: float) -> None:
        self.spent_usd += cost
        self.spent_this_run_usd += cost
        self.largest_call_usd = max(self.largest_call_usd, cost)
