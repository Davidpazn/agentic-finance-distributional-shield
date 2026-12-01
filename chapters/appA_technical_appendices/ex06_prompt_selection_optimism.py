"""Appendix A, Prompt optimization as bilevel financial model selection: Proposition (Prompt-selection optimism).

Picking the best of K equally good prompts on a noisy validation score overstates the winner by
sigma E[max Z_K]; the untouched test score of the same prompt does not. Notice how slowly the
printed large-K approximation sigma sqrt(2 log K) approaches the exact value.
Run: python -m chapters.appA_technical_appendices.ex06_prompt_selection_optimism
"""
from __future__ import annotations

import math
from datetime import date

import numpy as np
from pydantic import BaseModel, Field, ValidationError, model_validator
from scipy import integrate
from scipy.stats import norm

SEED = 20260131
K_GRID = (1, 2, 10, 100, 1000)
# illustrative, not from the text: true score J of every prompt (a validation Sharpe ratio, say),
# validation noise sigma, Monte Carlo searches per K
J_TRUE = 0.50
SIGMA = 0.25
N_SEARCHES = 10_000


class OptimismRow(BaseModel):
    """Optimism of the selected prompt for one K, in units of sigma."""

    model_config = {"extra": "forbid"}

    k: int
    exact: float
    monte_carlo: float
    monte_carlo_se: float
    text_approximation: float


class Period(BaseModel):
    """A closed date interval."""

    model_config = {"extra": "forbid"}

    start: date
    end: date

    @model_validator(mode="after")
    def ordered(self) -> "Period":
        if self.end < self.start:
            raise ValueError("A period cannot end before it starts.")
        return self


class PromptSearchLog(BaseModel):
    """The validation-file record the text asks for, plus the dates that prove the test set stayed untouched."""

    model_config = {"extra": "forbid"}

    prompt_family: str
    number_of_trials: int = Field(ge=1)
    selection_criterion: str
    training_period: Period
    validation_period: Period
    test_period: Period
    selected_on: date
    test_evaluated_on: list[date]
    final_test_result: float

    @model_validator(mode="after")
    def chronological_and_untouched(self) -> "PromptSearchLog":
        if not self.training_period.end < self.validation_period.start:
            raise ValueError("The validation interval must start after the training interval ends.")
        if not self.validation_period.end < self.test_period.start:
            raise ValueError("The test interval must start after the validation interval ends.")
        if len(self.test_evaluated_on) != 1 or self.test_evaluated_on[0] < self.selected_on:
            raise ValueError("The test set must be evaluated exactly once, after prompt selection.")
        return self


def expected_max_standard_normal(k: int) -> float:
    """E[max of k iid N(0,1)] = integral of z k phi(z) Phi(z)^(k-1) dz."""
    value, _ = integrate.quad(lambda z: z * k * norm.pdf(z) * norm.cdf(z) ** (k - 1), -np.inf, np.inf)
    return value


def optimism_as_printed(k: int, sigma: float = 1.0) -> float:
    """The text's large-K approximation sigma sqrt(2 log K)."""
    return sigma * math.sqrt(2.0 * math.log(k))


def optimism_table(k_grid: tuple[int, ...] = K_GRID, n_searches: int = N_SEARCHES,
                   seed: int = SEED) -> list[OptimismRow]:
    """Exact, simulated and printed optimism for each K; the simulation draws J_hat_k = J + sigma eps_k."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in k_grid:
        j_hat = J_TRUE + SIGMA * rng.standard_normal((n_searches, k))
        excess = (j_hat.max(axis=1) - J_TRUE) / SIGMA
        rows.append(OptimismRow(k=k, exact=expected_max_standard_normal(k), monte_carlo=float(excess.mean()),
                                monte_carlo_se=float(excess.std(ddof=1) / math.sqrt(n_searches)),
                                text_approximation=optimism_as_printed(k)))
    return rows


def select_then_test(k: int, n_searches: int = N_SEARCHES, seed: int = SEED) -> tuple[float, float]:
    """Mean validation and untouched-test score of the validation winner, over many searches."""
    rng = np.random.default_rng(seed)
    validation = J_TRUE + SIGMA * rng.standard_normal((n_searches, k))
    test = J_TRUE + SIGMA * rng.standard_normal((n_searches, k))  # independent draws, same true J
    winner = validation.argmax(axis=1)
    rows = np.arange(n_searches)
    return float(validation[rows, winner].mean()), float(test[rows, winner].mean())


def main() -> None:
    print(f"K prompts with equal true score J={J_TRUE}, validation noise sigma={SIGMA} | "
          f"{N_SEARCHES:,} searches per K, seed {SEED}")
    print(f"{'K':>5} {'exact E[max Z]':>15} {'Monte Carlo':>12} {'text sqrt(2 log K)':>19} {'text/exact':>11}")
    for row in optimism_table():
        ratio = f"{row.text_approximation / row.exact:.2f}" if row.exact > 0 else "-"
        print(f"{row.k:>5} {row.exact:>15.4f} {row.monte_carlo:>12.4f} {row.text_approximation:>19.4f} {ratio:>11}")
    validation, test = select_then_test(100)
    print(f"\nWinner of K=100: validation {validation:.3f} (J + {validation - J_TRUE:.3f}), "
          f"untouched test {test:.3f} (J {test - J_TRUE:+.3f})")
    log = dict(prompt_family="execution-agent-system-prompt", number_of_trials=100,
               selection_criterion="highest validation Sharpe ratio",
               training_period=Period(start=date(2023, 1, 2), end=date(2024, 6, 28)),
               validation_period=Period(start=date(2024, 7, 1), end=date(2025, 6, 30)),
               test_period=Period(start=date(2025, 7, 1), end=date(2025, 12, 31)),
               selected_on=date(2026, 1, 15), test_evaluated_on=[date(2026, 1, 16)], final_test_result=round(test, 3))
    print(f"Search log valid: {PromptSearchLog(**log).number_of_trials} trials recorded")
    flawed = {"test set peeked before selection": {"test_evaluated_on": [date(2026, 1, 10), date(2026, 1, 16)]},
              "validation overlapping training": {"validation_period": Period(start=date(2024, 6, 1),
                                                                               end=date(2025, 6, 30))}}
    for name, change in flawed.items():
        try:
            PromptSearchLog(**{**log, **change})
        except ValidationError as error:
            print(f"Search log with {name}: rejected ({error.errors()[0]['msg']})")


if __name__ == "__main__":
    main()
