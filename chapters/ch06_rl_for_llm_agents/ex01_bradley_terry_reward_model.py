"""Chapter 6, Preference Modeling: The Bradley-Terry Model (subsec:preference_modeling).

Fits the Bradley-Terry reward model r(x, y) to pairwise preferences over trade rationales.
Notice that only score differences are learned, that a mock LLM judge's taste for confident
tone becomes part of the reward, that a preference cycle cannot be represented at all, and that
the reward model is used only after a fail-closed check on a held-out golden set (an extension).
Run: python -m chapters.ch06_rl_for_llm_agents.ex01_bradley_terry_reward_model
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Protocol

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize
from scipy.special import expit, log_expit

FEATURES = ("cites_limit", "cites_evidence", "escalates", "confident_tone")

# Illustrative, not from the text: the institution's true reward, data sizes, judge bias, gate.
TRUE_WEIGHTS = np.array([1.0, 0.8, 1.2, -0.5])
JUDGE_CONFIDENCE_BIAS = 3.0
N_TRAIN_PAIRS = 4_000
N_GOLDEN_PAIRS = 500
MIN_GOLDEN_AGREEMENT = 0.95
CYCLE_WIN_RATE = 0.8
SEED = 20260131


class PreferenceLabeler(Protocol):
    """Anything that assigns a latent score to response feature vectors."""

    def score(self, phi: np.ndarray) -> np.ndarray:
        """Latent score s(y) for each row of phi."""


@dataclass(frozen=True)
class MockLLMJudge:
    """Mock LLM judge (RLAIF): the true reward plus a bias toward confident tone."""

    confidence_bias: float

    def score(self, phi: np.ndarray) -> np.ndarray:
        """s(y) = r*(y) + bias * confident_tone(y)."""
        return phi @ TRUE_WEIGHTS + self.confidence_bias * phi[:, FEATURES.index("confident_tone")]


class RewardModelVerdict(BaseModel):
    """Fail-closed decision on whether a fitted reward model may drive policy optimization."""

    model_config = {"extra": "forbid"}

    status: Literal["allow", "reject"]
    reason: str
    golden_agreement: Optional[float] = None
    n_golden: int = 0


def sample_responses(n: int, rng: np.random.Generator) -> np.ndarray:
    """Binary rationale features phi(y), one row per response."""
    return rng.integers(0, 2, size=(n, len(FEATURES))).astype(float)


def label_pairs(labeler: PreferenceLabeler, n: int,
                rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw pairs and Bradley-Terry labels P(y1 > y2) = sigma(s(y1) - s(y2)); return (y_w, y_l)."""
    phi_1, phi_2 = sample_responses(n, rng), sample_responses(n, rng)
    first_wins = rng.random(n) < expit(labeler.score(phi_1) - labeler.score(phi_2))
    return np.where(first_wins[:, None], phi_1, phi_2), np.where(first_wins[:, None], phi_2, phi_1)


def bt_loss(scores_w: np.ndarray, scores_l: np.ndarray) -> float:
    """Mean L_BT = -log sigma(r(x, y_w) - r(x, y_l))."""
    return float(-np.mean(log_expit(scores_w - scores_l)))


def fit_bradley_terry(phi_w: np.ndarray, phi_l: np.ndarray,
                      theta0: Optional[np.ndarray] = None) -> np.ndarray:
    """Linear reward r(y) = theta . phi(y) by maximum likelihood on the observed winners."""
    diff = phi_w - phi_l
    start = np.zeros(diff.shape[1]) if theta0 is None else theta0

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        z = diff @ theta
        return float(-np.mean(log_expit(z))), -(expit(-z) @ diff) / len(z)

    return minimize(objective, start, jac=True, method="L-BFGS-B", options={"gtol": 1e-10}).x


def golden_pairs(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Held-out pairs ordered by the true reward (an expert panel); exact ties are dropped."""
    phi_1, phi_2 = sample_responses(n, rng), sample_responses(n, rng)
    gap = (phi_1 - phi_2) @ TRUE_WEIGHTS
    keep = np.abs(gap) > 1e-12
    first_better = (gap > 0)[keep][:, None]
    return (np.where(first_better, phi_1[keep], phi_2[keep]),
            np.where(first_better, phi_2[keep], phi_1[keep]))


def validate_reward_model(theta: np.ndarray, golden: tuple[np.ndarray, np.ndarray],
                          min_agreement: float = MIN_GOLDEN_AGREEMENT) -> RewardModelVerdict:
    """Allow the reward model only if it orders the golden pairs like the panel; else reject."""
    try:
        better, worse = golden
        if len(better) == 0:
            return RewardModelVerdict(status="reject", reason="No golden pairs; cannot validate.")
        if not np.all(np.isfinite(theta)):
            return RewardModelVerdict(status="reject", reason="Reward weights are not finite.")
        agreement = float(np.mean((better - worse) @ theta > 0))
        status: Literal["allow", "reject"] = "allow" if agreement >= min_agreement else "reject"
        return RewardModelVerdict(status=status, golden_agreement=agreement, n_golden=len(better),
                                  reason=f"golden agreement {agreement:.3f} vs minimum {min_agreement:.3f}")
    except Exception as error:
        return RewardModelVerdict(status="reject",
                                  reason=f"Validation failed closed on {type(error).__name__}: {error}")


def fit_preference_cycle(rng: np.random.Generator, win_rate: float = CYCLE_WIN_RATE,
                         n_per_pair: int = 100) -> tuple[np.ndarray, float]:
    """Fit Bradley-Terry scores to A > B, B > C, C > A, each observed at `win_rate`, from a random start."""
    wins = round(win_rate * n_per_pair)
    winners: list[int] = []
    losers: list[int] = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        winners += [a] * wins + [b] * (n_per_pair - wins)
        losers += [b] * wins + [a] * (n_per_pair - wins)
    eye = np.eye(3)
    theta = fit_bradley_terry(eye[winners], eye[losers], theta0=rng.normal(size=3))
    return theta, bt_loss(theta[winners], theta[losers])


@dataclass(frozen=True)
class Ex01Result:
    """Fitted weights and gate verdicts per labeler, the shift check, and the cycle fit."""

    fits: dict[str, tuple[np.ndarray, RewardModelVerdict]]
    loss_before_shift: float
    loss_after_shift: float
    cycle_scores: np.ndarray
    cycle_loss: float


def run(seed: int = SEED, n_train: int = N_TRAIN_PAIRS) -> Ex01Result:
    """Fit reward models from an unbiased labeler and a biased mock LLM judge, then validate both."""
    rng = np.random.default_rng(seed)
    golden = golden_pairs(N_GOLDEN_PAIRS, rng)
    fits: dict[str, tuple[np.ndarray, RewardModelVerdict]] = {}
    for name, bias in (("unbiased labeler", 0.0), ("mock LLM judge", JUDGE_CONFIDENCE_BIAS)):
        phi_w, phi_l = label_pairs(MockLLMJudge(bias), n_train, rng)
        theta = fit_bradley_terry(phi_w, phi_l)
        fits[name] = (theta, validate_reward_model(theta, golden))
    shift = 5.0  # any constant added to every score
    before = bt_loss(phi_w @ theta, phi_l @ theta)
    after = bt_loss(phi_w @ theta + shift, phi_l @ theta + shift)
    cycle_scores, cycle_loss = fit_preference_cycle(rng)
    return Ex01Result(fits, before, after, cycle_scores, cycle_loss)


def main() -> None:
    result = run()
    print("Chapter 6 ex01: Bradley-Terry reward model on trade-rationale preferences")
    print(f"{'labels':<18}" + "".join(f"{f:>16}" for f in FEATURES) + f"{'golden':>8}  gate")
    print(f"{'true reward':<18}" + "".join(f"{w:>16.2f}" for w in TRUE_WEIGHTS))
    for name, (theta, verdict) in result.fits.items():
        print(f"{name:<18}" + "".join(f"{w:>16.2f}" for w in theta)
              + f"{verdict.golden_agreement:>8.3f}  {verdict.status}")
    print(f"shift invariance: L_BT(r) = {result.loss_before_shift:.6f}, "
          f"L_BT(r + 5) = {result.loss_after_shift:.6f}")
    win = CYCLE_WIN_RATE
    entropy = -(win * np.log(win) + (1 - win) * np.log(1 - win))
    print(f"cycle A>B>C>A at {win:.2f}: score spread {np.ptp(result.cycle_scores):.1e}, "
          f"loss {result.cycle_loss:.4f} (log 2 = {np.log(2):.4f}, data entropy {entropy:.4f})")


if __name__ == "__main__":
    main()
