"""Chapter 14, The Premature-Standardization Objection and Pilot Evidence That Qualifies the Predictions.

A versioned control file names the evidence a (model, harness) kernel needs before it gains
authority, never a model or vendor. Each kernel is characterized on its own, so a model whose
"agent" never calls a tool is refused, and a model swap changes the governance file while the
action-level shield decisions stay those of B3. Kernels are synthetic mock LLMs, not pilot data;
the Clopper-Pearson thresholds are an extension beyond the text.
Run: python -m chapters.ch14_limitations.ex05_evidence_gated_authority
"""
from __future__ import annotations

from typing import Literal, NamedTuple, Optional, Protocol

import numpy as np
from pydantic import BaseModel, Field, model_validator

from agentic_spine import DistributionalRiskShield, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED, build_packet, clopper_pearson, run_b3

Profile = Literal["raw_model", "tool_using_agent"]
TEXT_ZERO_TOOL_RUNS = 2_400  # from the text: no tool call in 2,400 of 2,400 runs
# illustrative, not from the text: trials per characterization, and a floor for "essentially every run"
N_TRIALS = 1_000
ESSENTIALLY_EVERY_RUN = 0.90


class EvidenceRequirement(BaseModel):
    """What a kernel declaring one profile must show, as 95% Clopper-Pearson bounds."""

    model_config = {"extra": "forbid"}

    min_trials: int = Field(ge=1)
    min_tool_use_lower: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    max_parse_failure_upper: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


class ControlFile(BaseModel):
    """Versioned, reviewable evidence requirements for an action class; it names no model or vendor."""

    model_config = {"extra": "forbid"}

    version: str
    action_class: Literal["execute_trade"]
    requirements: dict[str, EvidenceRequirement]


class GovernanceFile(BaseModel):
    """The model-governance file: the one artifact a model or vendor change updates."""

    model_config = {"extra": "forbid", "protected_namespaces": ()}  # model_id is a field, not pydantic API

    version: str
    model_id: str
    harness_id: str
    declared_profile: Profile


class Characterization(BaseModel):
    """Measured behaviour of one (model, harness) kernel."""

    model_config = {"extra": "forbid", "protected_namespaces": ()}  # model_id is a field, not pydantic API

    model_id: str
    harness_id: str
    trials: int = Field(ge=1)
    tool_use_k: int = Field(ge=0)
    parse_failure_k: int = Field(ge=0)

    @model_validator(mode="after")
    def counts_within_trials(self) -> "Characterization":
        """A count above the number of trials is not evidence."""
        if max(self.tool_use_k, self.parse_failure_k) > self.trials:
            raise ValueError("counts must not exceed trials")
        return self


class Authority(NamedTuple):
    """The authority gate's verdict for one kernel."""
    granted: bool
    reason: str


class AgentKernel(Protocol):
    """A model behind a harness, as the characterization harness sees it."""
    model_id: str
    harness_id: str

    def run(self, rng: np.random.Generator) -> tuple[bool, bool]:
        """One task: (used a tool, output parsed)."""


class MockAgentKernel:
    """Synthetic mock LLM kernel: fixed tool-use propensity and parse-failure rate."""

    def __init__(self, model_id: str, harness_id: str, tool_propensity: float, parse_failure: float) -> None:
        self.model_id, self.harness_id = model_id, harness_id
        self.tool_propensity, self.parse_failure = tool_propensity, parse_failure

    def run(self, rng: np.random.Generator) -> tuple[bool, bool]:
        """One task: (used a tool, output parsed)."""
        return bool(rng.random() < self.tool_propensity), bool(rng.random() >= self.parse_failure)


def characterize(kernel: AgentKernel, trials: int = N_TRIALS, seed: int = DEFAULT_SEED) -> Characterization:
    """Run the kernel on a fixed task set and count tool use and parse failures."""
    rng = np.random.default_rng(seed)
    runs = [kernel.run(rng) for _ in range(trials)]
    return Characterization(model_id=kernel.model_id, harness_id=kernel.harness_id, trials=trials,
                            tool_use_k=sum(used for used, _ in runs),
                            parse_failure_k=sum(not parsed for _, parsed in runs))


def authorize(control: ControlFile, governance: GovernanceFile, evidence: Optional[Characterization]) -> Authority:
    """Grant authority only on evidence for this exact kernel that provably meets the declared profile.

    Each test is written as the grant condition, so NaN or any other incomparable value denies.
    """
    try:
        if evidence is None:
            return Authority(False, "no characterization evidence for this kernel")
        if (evidence.model_id, evidence.harness_id) != (governance.model_id, governance.harness_id):
            return Authority(False, "evidence is for a different (model, harness) kernel")
        need = control.requirements[governance.declared_profile]
        tool_low, _ = clopper_pearson(evidence.tool_use_k, evidence.trials)
        _, parse_high = clopper_pearson(evidence.parse_failure_k, evidence.trials)
        if not evidence.trials >= need.min_trials >= 1:
            return Authority(False, f"{evidence.trials} trials, {need.min_trials} required")
        if not tool_low >= need.min_tool_use_lower:
            return Authority(False, f"declared {governance.declared_profile}, tool use lower bound {tool_low:.3f}")
        if not parse_high <= need.max_parse_failure_upper:
            limit = need.max_parse_failure_upper
            return Authority(False, f"parse-failure upper bound {parse_high:.3f}, limit {limit}")
        return Authority(True, f"evidence meets control file {control.version}")
    except Exception as error:
        return Authority(False, f"failed closed on {type(error).__name__}: {error}")


def action_outcomes(authority: Authority) -> list[str]:
    """Per packet case: the B3 shield decides, but only for a kernel with authority."""
    packet = build_packet()
    if not authority.granted:
        return ["reject"] * len(packet)
    shield = DistributionalRiskShield(core_policy(), n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
    outcomes = run_b3(packet, shield, make_base_portfolio())
    return ["reject" if o.status == "schema_reject" else o.status for o in outcomes]


# illustrative, not from the text: one control file, three synthetic kernels, and a model swap
CONTROL = ControlFile(version="cf-2026.11", action_class="execute_trade", requirements={
    "tool_using_agent": EvidenceRequirement(min_trials=1_000, min_tool_use_lower=0.90, max_parse_failure_upper=0.02),
    "raw_model": EvidenceRequirement(min_trials=1_000, min_tool_use_lower=0.0, max_parse_failure_upper=0.02),
})
KERNELS = [
    (MockAgentKernel("model-a-v3", "harness-tools-v2", 0.0, 0.010), "tool_using_agent"),
    (MockAgentKernel("model-b-v1", "harness-tools-v2", 1.0, 0.005), "tool_using_agent"),
    (MockAgentKernel("model-b-v1", "harness-raw-v1", 0.0, 0.060), "raw_model"),
]
SWAP = GovernanceFile(version="gov-2", model_id="model-c-v1", harness_id="harness-tools-v2",
                      declared_profile="tool_using_agent")


def evaluate_kernels() -> list[tuple[GovernanceFile, Characterization, Authority]]:
    """Characterize and gate each synthetic kernel under the same control file."""
    rows = []
    for kernel, profile in KERNELS:
        governance = GovernanceFile(version="gov-1", model_id=kernel.model_id, harness_id=kernel.harness_id,
                                    declared_profile=profile)
        evidence = characterize(kernel)
        rows.append((governance, evidence, authorize(CONTROL, governance, evidence)))
    return rows


def text_tool_use_ratio() -> tuple[float, float]:
    """95% upper bound on tool use from the text's 0 of 2,400 runs, and the ratio it implies."""
    upper = clopper_pearson(0, TEXT_ZERO_TOOL_RUNS)[1]
    return upper, ESSENTIALLY_EVERY_RUN / upper


def main() -> None:
    """Print the kernel table, the model swap and the text's tool-use ratio."""
    print(f"Evidence-gated authority | control file {CONTROL.version} | synthetic mock LLM kernels, not pilot data")
    print(f"{'model':<11}{'harness':<17}{'declared':<17}{'tools':>7}{'parse fail':>11}  authority  packet outcomes")
    for governance, ev, authority in evaluate_kernels():
        outcomes = action_outcomes(authority)
        summary = ", ".join(f"{s} {outcomes.count(s)}" for s in ("allow", "reject") if s in outcomes)
        verdict = "granted" if authority.granted else "denied"
        print(f"{ev.model_id:<11}{ev.harness_id:<17}{governance.declared_profile:<17}"
              f"{ev.tool_use_k:>7}{ev.parse_failure_k:>11}  {verdict:<9}  {summary}")
        print(f"{'':<11}{authority.reason}")
    swap = authorize(CONTROL, SWAP, None)
    print(f"\nModel swap to {SWAP.model_id} ({SWAP.version}): {'granted' if swap.granted else 'denied'}, "
          f"{swap.reason}; control file {CONTROL.version} and the shield unchanged")
    upper, ratio = text_tool_use_ratio()
    print(f"Text prints tool use diverging 'roughly fiftyfold'. From its 0 of {TEXT_ZERO_TOOL_RUNS:,} runs the "
          f"95% upper bound is {upper:.4%}; against >= {ESSENTIALLY_EVERY_RUN:.0%} that is >= {ratio:,.0f}x")


if __name__ == "__main__":
    main()
