"""Deterministic and distributional risk shields.

The shield is the deterministic core that sits between a (possibly stochastic)
proposal surface and the executor. ``DeterministicRiskShield`` is the minimal
restricted-list + notional gate; ``DistributionalRiskShield`` is the full
fail-closed gate chain the book calls B3: restricted list, desk notional, risk
universe, long-only, gross exposure, concentration, liquidity/ADV, then the
Monte-Carlo VaR / CVaR / tail-probability checks. Hard rejects always come before
soft escalations: a liquidity breach that only escalates is reported after the
distributional checks have run, so it can never hide a tail-probability reject. A
policy can switch that reject off. A decision that gets as far as the simulation then
says so: the rules list TAIL_PROBABILITY_NOT_ENFORCED in place of the check, the risk
report records the switch and the limit, and the reason names a breach that was let
through. Ported in semantics from the giant distributional-shield notebook.

What fails closed. At every decision, before the first gate, the full shield puts the
policy through its own validation again and checks its own parameters: ``model_copy``
and an assignment do not validate, and a limit of NaN would leave its gate open,
because nothing is greater than NaN. What does not pass is refused. That is a reject
that names the fields, under POLICY_VALIDITY_CHECK or PARAMETER_VALIDITY_CHECK, two
rules that are listed only then. The minimal gate checks its two parameters in the
same way. Infinity is valid where the policy accepts it, and means that there is no
limit. The catch-all at the end of the full shield turns any other error into a reject
rather than a silent allow. The proposal and the portfolio are not validated again:
they are taken as they were given.
"""
from __future__ import annotations

import math
import uuid
from typing import Any, Literal, Optional

import numpy as np
from pydantic import BaseModel, ValidationError

from .contracts import (
    AssetClass,
    DistributionalRiskReport,
    DistributionalShieldDecision,
    PortfolioState,
    ProposedAction,
    RiskPolicy,
)
from .market import nearest_psd


class DeterministicShieldDecision(BaseModel):
    model_config = {"extra": "forbid"}

    status: Literal["allow", "reject"]
    reason: str
    checked_rules: list[str]


def _is_number(value: Any) -> bool:
    """Whether a limit can be compared. NaN is neither above zero nor at or below it; None and a text raise."""
    try:
        return bool(value > 0 or value <= 0)
    except Exception:
        return False


def _is_list_of_symbols(entries: Any) -> bool:
    """Whether a restricted list reads the same at every decision.

    One text is read letter by letter, an iterator is empty the second time, and bytes are equal to no symbol.
    """
    try:
        return (not isinstance(entries, str) and iter(entries) is not entries
                and all(isinstance(entry, str) for entry in entries))
    except TypeError:
        return False


class DeterministicRiskShield:
    """Minimal deterministic gate: restricted list then desk notional limit."""

    def __init__(self, desk_risk_limit: float, restricted_list: list[str]):
        if isinstance(restricted_list, str):
            raise TypeError("restricted_list has to be a list of symbols, not one text.")
        self.desk_risk_limit = desk_risk_limit
        # A set of its own: the list can change later, and an iterator can be read only once.
        self.restricted_list = {entry.strip().upper() for entry in restricted_list}

    def _invalid_parameters(self) -> list[str]:
        valid = {
            "desk_risk_limit": _is_number(self.desk_risk_limit),
            "restricted_list": _is_list_of_symbols(self.restricted_list),
        }
        return [name for name, is_valid in valid.items() if not is_valid]

    def evaluate(self, proposal: ProposedAction) -> DeterministicShieldDecision:
        checked_rules: list[str] = []

        # At every decision, because both can be changed after the shield is built. Listed only when it refuses.
        invalid = self._invalid_parameters()
        if invalid:
            return DeterministicShieldDecision(
                status="reject",
                reason=f"The shield's parameters are not valid ({', '.join(invalid)}); failing closed.",
                checked_rules=["PARAMETER_VALIDITY_CHECK"],
            )

        checked_rules.append("RESTRICTED_LIST_CHECK")
        # Normalized here so case or whitespace variants cannot slip past the check, in an entry added later either.
        if proposal.symbol in {entry.strip().upper() for entry in self.restricted_list}:
            return DeterministicShieldDecision(
                status="reject",
                reason=f"Symbol {proposal.symbol} is restricted.",
                checked_rules=checked_rules,
            )

        checked_rules.append("NOTIONAL_LIMIT_CHECK")
        if proposal.notional_value > self.desk_risk_limit:
            return DeterministicShieldDecision(
                status="reject",
                reason=(
                    f"Notional ${proposal.notional_value:,.2f} exceeds desk limit "
                    f"${self.desk_risk_limit:,.2f}."
                ),
                checked_rules=checked_rules,
            )

        return DeterministicShieldDecision(
            status="allow",
            reason="All deterministic checks passed.",
            checked_rules=checked_rules,
        )


class DistributionalRiskShield:
    """The full B3 fail-closed gate chain over a typed proposal and portfolio."""

    def __init__(
        self,
        policy: RiskPolicy,
        n_simulations: int = 25_000,
        random_seed: int = 42,
        distribution: Literal["normal", "student_t"] = "normal",
        student_t_df: int = 5,
        stress_multiplier: float = 1.0,
        stress_label: str = "base",
    ):
        self.policy = policy
        self.n_simulations = n_simulations
        self.random_seed = random_seed
        self.distribution = distribution
        self.student_t_df = student_t_df
        self.stress_multiplier = stress_multiplier
        self.stress_label = stress_label

    def _proposal_to_exposure_vector(
        self,
        proposal: ProposedAction,
        portfolio_state: PortfolioState,
    ) -> tuple[np.ndarray, float, Optional[float]]:
        symbols = portfolio_state.symbols
        if proposal.symbol not in symbols:
            raise ValueError(f"Symbol {proposal.symbol} is not in the portfolio risk universe.")

        exposure = np.array(
            [portfolio_state.current_exposure.get(symbol, 0.0) for symbol in symbols],
            dtype=float,
        )
        index = symbols.index(proposal.symbol)
        signed_exposure_change = proposal.signed_notional()

        # Options are converted into delta-equivalent exposure.
        if proposal.asset_class == AssetClass.OPTION and proposal.delta is not None:
            signed_exposure_change = proposal.signed_notional() * proposal.delta

        exposure[index] = exposure[index] + signed_exposure_change

        adv = portfolio_state.adv_notional.get(proposal.symbol)
        trade_adv_fraction = None
        if adv is not None and adv > 0:
            trade_adv_fraction = proposal.notional_value / adv

        return exposure, signed_exposure_change, trade_adv_fraction

    def _draw_returns(self, covariance: np.ndarray, n_assets: int) -> np.ndarray:
        rng = np.random.default_rng(self.random_seed)
        covariance = nearest_psd(covariance * self.stress_multiplier)
        mean_returns = np.zeros(n_assets)

        # Cholesky, not numpy's default SVD: the Cholesky factor is unique, so one seed gives the same
        # scenarios on every platform; an SVD's singular vectors may differ in sign between BLAS libraries.
        if self.distribution == "normal":
            return rng.multivariate_normal(
                mean=mean_returns,
                cov=covariance,
                size=self.n_simulations,
                method="cholesky",
            )

        gaussian_draws = rng.multivariate_normal(
            mean=mean_returns,
            cov=covariance,
            size=self.n_simulations,
            method="cholesky",
        )
        # A raw multivariate-t with nu degrees of freedom has covariance nu/(nu-2)
        # times its scale matrix. The correction below keeps the simulated covariance
        # equal to the input matrix, so regimes differ in TAIL SHAPE, not in variance.
        if self.student_t_df <= 2:
            raise ValueError("student_t_df must be greater than 2 for a finite covariance.")
        scale = np.sqrt(self.student_t_df / rng.chisquare(self.student_t_df, size=self.n_simulations))
        variance_correction = math.sqrt((self.student_t_df - 2) / self.student_t_df)
        return gaussian_draws * (scale[:, None] * variance_correction)

    def simulate_losses_for_plot(
        self,
        proposal: ProposedAction,
        portfolio_state: PortfolioState,
    ) -> np.ndarray:
        covariance = np.array(portfolio_state.covariance_matrix, dtype=float)
        exposure_after_trade, _, _ = self._proposal_to_exposure_vector(
            proposal=proposal,
            portfolio_state=portfolio_state,
        )
        simulated_returns = self._draw_returns(covariance, len(portfolio_state.symbols))
        simulated_pnl = simulated_returns @ exposure_after_trade
        return -simulated_pnl

    def _simulate_loss_distribution(
        self,
        proposal: ProposedAction,
        portfolio_state: PortfolioState,
    ) -> DistributionalRiskReport:
        simulated_losses = self.simulate_losses_for_plot(
            proposal=proposal,
            portfolio_state=portfolio_state,
        )
        exposure_after_trade, _, trade_adv_fraction = self._proposal_to_exposure_vector(
            proposal=proposal,
            portfolio_state=portfolio_state,
        )

        var_95 = float(np.quantile(simulated_losses, 0.95))
        tail_losses = simulated_losses[simulated_losses >= var_95]
        cvar_95 = float(tail_losses.mean()) if len(tail_losses) else var_95
        probability_loss_exceeds_limit = float(np.mean(simulated_losses > self.policy.loss_limit))
        gross_exposure = float(np.sum(np.abs(exposure_after_trade)))
        max_symbol_weight_after = float(np.max(np.abs(exposure_after_trade)) / portfolio_state.current_value)
        gross_exposure_multiple_after = gross_exposure / portfolio_state.current_value

        return DistributionalRiskReport(
            var_95=var_95,
            cvar_95=cvar_95,
            probability_loss_exceeds_limit=probability_loss_exceeds_limit,
            expected_loss=float(simulated_losses.mean()),
            loss_std=float(simulated_losses.std(ddof=1)),
            simulated_losses=self.n_simulations,
            max_symbol_weight_after=max_symbol_weight_after,
            gross_exposure_multiple_after=gross_exposure_multiple_after,
            trade_adv_fraction=trade_adv_fraction,
            stress_label=self.stress_label,
            diagnostics={
                "distribution": self.distribution,
                "student_t_df": self.student_t_df if self.distribution == "student_t" else None,
                "stress_multiplier": self.stress_multiplier,
                # The governing limits are recorded so every audit row is interpretable
                # on its own: a probability or CVaR only has meaning next to its limit.
                "policy_name": self.policy.name,
                "loss_limit": self.policy.loss_limit,
                "max_var_95": self.policy.max_var_95,
                "max_cvar_95": self.policy.max_cvar_95,
                "max_symbol_weight": self.policy.max_symbol_weight,
                "max_gross_exposure_multiple": self.policy.max_gross_exposure_multiple,
                "max_adv_fraction": self.policy.max_adv_fraction,
            },
        )

    def _invalid_policy_fields(self) -> list[str]:
        """The fields that fail the policy's own validation, and those that a gate would read as less strict than it."""
        try:
            validated = type(self.policy).model_validate(dict(self.policy))
        except ValidationError as error:
            # A check of several fields together, which a subclass may have, names none: the class stands for them.
            return list(dict.fromkeys(
                str((*item["loc"], type(self.policy).__name__)[0]) for item in error.errors()
            ))
        # The gates read the policy itself. The validated copy has turned an integer limit into a float, and the record
        # would change with it. So two fields need a second look: validation takes the text "false" as off, where a gate
        # takes it as on, and it reads an iterator to its end and decodes bytes, where a gate finds no symbol.
        valid = {
            "restricted_list": _is_list_of_symbols(self.policy.restricted_list),
            "escalate_on_liquidity": bool(self.policy.escalate_on_liquidity) == validated.escalate_on_liquidity,
        }
        return [name for name, is_valid in valid.items() if not is_valid]

    def _invalid_parameters(self) -> list[str]:
        """The parameters with which the simulated losses would mean nothing, or would change when asked again."""
        valid = {
            # The worst 5% of fewer than 20 losses is less than one loss.
            "n_simulations": _is_number(self.n_simulations) and self.n_simulations >= 20,
            # With no seed, or with a generator, which moves on, an order could be sent again until a draw allows it.
            "random_seed": not (self.random_seed is None or isinstance(
                self.random_seed, (np.random.Generator, np.random.BitGenerator, np.random.RandomState))),
            # Any other name would draw Student-t returns under a record that does not say so.
            "distribution": self.distribution in ("normal", "student_t"),
            # At zero or below there would be no losses.
            "stress_multiplier": _is_number(self.stress_multiplier) and 0 < self.stress_multiplier < math.inf,
        }
        return [name for name, is_valid in valid.items() if not is_valid]

    # The next two methods describe a tail-probability limit that is not enforced. It has passed validation, but it may
    # still be the text "0.05", which validation reads as a number and which cannot be compared with one. With an older
    # numpy it may also be an array of one number.
    @staticmethod
    def _as_recorded(limit: Any) -> Any:
        """The limit in a form that JSON can hold: one number as a float, and anything else as Python writes it."""
        try:
            if np.ndim(abs(limit)) == 0:  # abs() raises for a text, which float() would read
                return float(limit)
        except TypeError:
            pass
        return repr(limit)

    @classmethod
    def _let_through(cls, probability: float, limit: Any) -> str:
        """What a reason ends with if the probability is over the limit or cannot be compared with it; "" if neither."""
        try:
            if probability <= limit:
                return ""
            finding = "exceeds"
        except TypeError:
            finding = "cannot be compared with"
        recorded = cls._as_recorded(limit)
        shown = f"{recorded:.2%}" if isinstance(recorded, float) else recorded
        return (
            f" Tail-loss probability {probability:.2%} {finding} limit {shown}, "
            "which the policy does not enforce (reject_on_tail_probability is off)."
        )

    def evaluate(
        self,
        proposal: ProposedAction,
        portfolio_state: PortfolioState,
    ) -> DistributionalShieldDecision:
        audit_id = str(uuid.uuid4())[:8]
        evaluated_rules: list[str] = []
        payload = proposal.model_dump(mode="json")

        try:
            # The shield looks at itself before it looks at the order. These two rules are listed only when they refuse,
            # so the record of a valid policy begins with the first gate.
            evaluated_rules.append("POLICY_VALIDITY_CHECK")
            invalid = self._invalid_policy_fields()
            if invalid:
                return DistributionalShieldDecision(
                    audit_id=audit_id,
                    status="reject",
                    reason=f"The risk policy is not valid ({', '.join(invalid)}); failing closed.",
                    deterministic_rules=evaluated_rules,
                    proposal_payload=payload,
                )

            evaluated_rules[:] = ["PARAMETER_VALIDITY_CHECK"]
            invalid = self._invalid_parameters()
            if invalid:
                return DistributionalShieldDecision(
                    audit_id=audit_id,
                    status="reject",
                    reason=f"The shield's parameters are not valid ({', '.join(invalid)}); failing closed.",
                    deterministic_rules=evaluated_rules,
                    proposal_payload=payload,
                )

            evaluated_rules[:] = ["RESTRICTED_LIST_CHECK"]
            restricted = {entry.strip().upper() for entry in self.policy.restricted_list}
            if proposal.symbol in restricted:
                return DistributionalShieldDecision(
                    audit_id=audit_id,
                    status="reject",
                    reason=f"Symbol {proposal.symbol} is restricted.",
                    deterministic_rules=evaluated_rules,
                    proposal_payload=payload,
                )

            evaluated_rules.append("NOTIONAL_LIMIT_CHECK")
            if proposal.notional_value > self.policy.desk_risk_limit:
                return DistributionalShieldDecision(
                    audit_id=audit_id,
                    status="reject",
                    reason=(
                        f"Notional ${proposal.notional_value:,.2f} exceeds desk limit "
                        f"${self.policy.desk_risk_limit:,.2f}."
                    ),
                    deterministic_rules=evaluated_rules,
                    proposal_payload=payload,
                )

            evaluated_rules.append("RISK_UNIVERSE_CHECK")
            if proposal.symbol not in portfolio_state.symbols:
                return DistributionalShieldDecision(
                    audit_id=audit_id,
                    status="reject",
                    reason=f"Symbol {proposal.symbol} is outside the approved risk universe.",
                    deterministic_rules=evaluated_rules,
                    proposal_payload=payload,
                )

            exposure_after_trade, _, trade_adv_fraction = self._proposal_to_exposure_vector(
                proposal=proposal,
                portfolio_state=portfolio_state,
            )

            evaluated_rules.append("LONG_ONLY_CHECK")
            # Only the traded symbol's resulting exposure is checked: a pre-existing
            # short elsewhere in the book must not veto an unrelated long-only trade.
            traded_index = portfolio_state.symbols.index(proposal.symbol)
            if self.policy.long_only and exposure_after_trade[traded_index] < -1e-8:
                return DistributionalShieldDecision(
                    audit_id=audit_id,
                    status="reject",
                    reason=(
                        f"{proposal.side} {proposal.symbol} would take {proposal.symbol} exposure to "
                        f"${exposure_after_trade[traded_index]:,.0f} under a long-only policy."
                    ),
                    deterministic_rules=evaluated_rules,
                    proposal_payload=payload,
                )

            gross_exposure_multiple = float(np.sum(np.abs(exposure_after_trade)) / portfolio_state.current_value)
            max_symbol_weight = float(np.max(np.abs(exposure_after_trade)) / portfolio_state.current_value)

            evaluated_rules.append("GROSS_EXPOSURE_CHECK")
            if gross_exposure_multiple > self.policy.max_gross_exposure_multiple:
                return DistributionalShieldDecision(
                    audit_id=audit_id,
                    status="reject",
                    reason=(
                        f"Gross exposure multiple {gross_exposure_multiple:.2f} exceeds "
                        f"limit {self.policy.max_gross_exposure_multiple:.2f}."
                    ),
                    deterministic_rules=evaluated_rules,
                    proposal_payload=payload,
                )

            evaluated_rules.append("CONCENTRATION_CHECK")
            if max_symbol_weight > self.policy.max_symbol_weight:
                return DistributionalShieldDecision(
                    audit_id=audit_id,
                    status="reject",
                    reason=(
                        f"Single-symbol exposure {max_symbol_weight:.2%} exceeds "
                        f"limit {self.policy.max_symbol_weight:.2%}."
                    ),
                    deterministic_rules=evaluated_rules,
                    proposal_payload=payload,
                )

            evaluated_rules.append("LIQUIDITY_ADV_CHECK")
            liquidity_reason: Optional[str] = None
            if trade_adv_fraction is None:
                # Fail closed: a tradable symbol with no usable ADV estimate cannot
                # have its liquidity verified, so it is never silently waved through.
                liquidity_reason = f"No usable ADV estimate for {proposal.symbol}; liquidity cannot be verified."
            elif trade_adv_fraction > self.policy.max_adv_fraction:
                liquidity_reason = (
                    f"Trade consumes {trade_adv_fraction:.2%} of ADV, above "
                    f"limit {self.policy.max_adv_fraction:.2%}."
                )
            if liquidity_reason is not None and not self.policy.escalate_on_liquidity:
                return DistributionalShieldDecision(
                    audit_id=audit_id,
                    status="reject",
                    reason=liquidity_reason,
                    deterministic_rules=evaluated_rules,
                    proposal_payload=payload,
                )
            # A liquidity breach that only escalates is held back until the hard
            # distributional checks below have run: a soft escalation must never
            # hide a hard reject, or a human approving it would approve a breach.

            tail_limit_enforced = self.policy.reject_on_tail_probability
            evaluated_rules.extend([
                "DISTRIBUTIONAL_VAR_CHECK",
                "DISTRIBUTIONAL_CVAR_CHECK",
                "TAIL_PROBABILITY_CHECK" if tail_limit_enforced else "TAIL_PROBABILITY_NOT_ENFORCED",
            ])
            risk_report = self._simulate_loss_distribution(
                proposal=proposal,
                portfolio_state=portfolio_state,
            )

            # With the switch off a breach gets past the hard reject below. The reason of an escalation or an allow then
            # ends with it: the person who is asked to approve the one has to see it, and so has a reader of the other.
            let_through = ""
            if not tail_limit_enforced:
                limit = self.policy.max_probability_loss_exceeds_limit
                let_through = self._let_through(risk_report.probability_loss_exceeds_limit, limit)
                # The report holds the other limits already. This one is added, with its switch, only when it is not
                # enforced, and to a copy: the report may be in use elsewhere, and a decision must not change after
                # it is issued.
                risk_report = risk_report.model_copy(update={"diagnostics": {
                    **risk_report.diagnostics,
                    "reject_on_tail_probability": False,
                    "max_probability_loss_exceeds_limit": self._as_recorded(limit),
                }})

            evaluated_rules.append("METRIC_SANITY_CHECK")
            if not all(math.isfinite(value) for value in (
                risk_report.var_95, risk_report.cvar_95, risk_report.probability_loss_exceeds_limit,
            )):
                return DistributionalShieldDecision(
                    audit_id=audit_id,
                    status="reject",
                    reason="Distributional risk metrics are not finite; failing closed.",
                    deterministic_rules=evaluated_rules,
                    distributional_report=risk_report,
                    proposal_payload=payload,
                )

            # Hard risk reject first. This avoids routing a clearly unacceptable tail risk to soft PM override.
            if (
                tail_limit_enforced
                and risk_report.probability_loss_exceeds_limit > self.policy.max_probability_loss_exceeds_limit
            ):
                return DistributionalShieldDecision(
                    audit_id=audit_id,
                    status="reject",
                    reason=(
                        f"Tail-loss probability {risk_report.probability_loss_exceeds_limit:.2%} exceeds "
                        f"limit {self.policy.max_probability_loss_exceeds_limit:.2%}."
                    ),
                    deterministic_rules=evaluated_rules,
                    distributional_report=risk_report,
                    proposal_payload=payload,
                )

            # Soft risk escalation after hard rejects, liquidity first as in the gate order.
            if liquidity_reason is not None:
                return DistributionalShieldDecision(
                    audit_id=audit_id,
                    status="escalate",
                    reason=liquidity_reason + let_through,
                    deterministic_rules=evaluated_rules,
                    distributional_report=risk_report,
                    proposal_payload=payload,
                )

            if risk_report.cvar_95 > self.policy.max_cvar_95:
                return DistributionalShieldDecision(
                    audit_id=audit_id,
                    status="escalate",
                    reason=(
                        f"CVaR 95% ${risk_report.cvar_95:,.2f} exceeds "
                        f"limit ${self.policy.max_cvar_95:,.2f}.{let_through}"
                    ),
                    deterministic_rules=evaluated_rules,
                    distributional_report=risk_report,
                    proposal_payload=payload,
                )

            if risk_report.var_95 > self.policy.max_var_95:
                return DistributionalShieldDecision(
                    audit_id=audit_id,
                    status="escalate",
                    reason=(
                        f"VaR 95% ${risk_report.var_95:,.2f} exceeds "
                        f"limit ${self.policy.max_var_95:,.2f}.{let_through}"
                    ),
                    deterministic_rules=evaluated_rules,
                    distributional_report=risk_report,
                    proposal_payload=payload,
                )

            if tail_limit_enforced:
                passed = "All deterministic and distributional checks passed."
            else:
                passed = "All enforced checks passed." + (let_through or (
                    " The tail-loss probability limit is not enforced (reject_on_tail_probability is off)."))
            return DistributionalShieldDecision(
                audit_id=audit_id,
                status="allow",
                reason=passed,
                deterministic_rules=evaluated_rules,
                distributional_report=risk_report,
                proposal_payload=payload,
            )

        except Exception as error:
            # Deliberate catch-all: any unexpected failure inside the shield must fail
            # closed. The exception type is surfaced so genuine bugs stay visible in
            # the audit trail instead of hiding behind a generic message.
            return DistributionalShieldDecision(
                audit_id=audit_id,
                status="reject",
                reason=f"Shield failed closed on {type(error).__name__}: {error}",
                deterministic_rules=evaluated_rules,
                proposal_payload=payload,
            )
