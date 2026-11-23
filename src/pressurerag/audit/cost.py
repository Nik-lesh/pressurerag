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

    @classmethod
    def from_config(cls, cfg: dict | None) -> Price:
        cfg = cfg or {}
        return cls(
            per_million_input=float(cfg.get("per_million_input", 0.0)),
            per_million_output=float(cfg.get("per_million_output", 0.0)),
            per_search=float(cfg.get("per_search", 0.0)),
        )


def call_cost(usage: Usage, price: Price) -> float:
    return (
        usage.input_tokens * price.per_million_input / 1e6
        + usage.output_tokens * price.per_million_output / 1e6
        + usage.search_calls * price.per_search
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
    """Tracks spend across all assistants and refuses a call whose estimate would cross the cap."""

    def __init__(self, cap_usd: float) -> None:
        self.cap_usd = cap_usd
        self.spent_usd = 0.0

    def check(self, next_call_estimate: float) -> None:
        if self.spent_usd + next_call_estimate > self.cap_usd:
            raise BudgetExceeded(
                f"spent ${self.spent_usd:.2f}; the next call (about ${next_call_estimate:.4f}) would pass "
                f"the ${self.cap_usd:.2f} cap"
            )

    def add(self, cost: float) -> None:
        self.spent_usd += cost
