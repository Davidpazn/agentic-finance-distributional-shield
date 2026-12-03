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

What fails closed. ``evaluate`` returns a decision whatever it is given. At every
decision, before the first gate, the full shield puts the proposal, the portfolio
state and the policy through their own validation again and checks its own
parameters: ``model_copy`` and an assignment do not validate, and a limit or a
portfolio value of NaN would leave gates open, because nothing is above or below NaN.
What does not pass is refused, and so are a field that is NaN, even if its class accepts
it, and one that a gate would read as something else than the validation does. That is
a reject that names the input and its fields, under PROPOSAL_VALIDITY_CHECK,
PORTFOLIO_VALIDITY_CHECK, POLICY_VALIDITY_CHECK or PARAMETER_VALIDITY_CHECK, four rules
that are listed only then. The minimal gate does the same with its proposal and its two
parameters. The catch-all at the end of both shields turns any other error into a
reject rather than a silent allow.

What is taken as given. The rest of what the contracts accept can still open a gate: an
infinite limit, which means that there is none; a portfolio of infinite value, in which
no position has a weight; an infinite daily volume, for which no trade is too large;
and a covariance that is symmetric but not a covariance, such as zeros or a negative
variance, with which the simulated losses are too small.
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


def _is_nan(value: Any) -> bool:
    """Whether a value is NaN, of whatever type: nothing else differs from itself."""
    try:
        return bool(value != value)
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


def _held_to_contract(given: Any) -> tuple[list[str], Any]:
    """What is wrong with a proposal, a portfolio state or a policy by its own validation, and the validated copy.

    A field stands for itself. A check of several fields has none, so its message stands for it, and what is not a model
    at all is named by its class.
    """
    if not isinstance(given, BaseModel):
        return [type(given).__name__], None
    try:
        validated = type(given).model_validate(dict(given))
        # A subclass that gives a limit another default drops its bound, and its own validation then accepts NaN. The
        # gates read what was given, so a NaN that a validator repairs counts too.
        return list(dict.fromkeys(name for name, value in (*given, *validated) if _is_nan(value))), validated
    except ValidationError as error:
        return list(dict.fromkeys(
            str(item["loc"][0]) if item["loc"] else item["msg"].removeprefix("Value error, ").rstrip(".")
            for item in error.errors()
        )), None


# The gates read what they are given and not the validated copy, which has turned an integer into a float: the record
# would change with it. So the next two functions, and the one for the policy in the full shield, look a second time at
# the fields that can pass validation and still say something else to a gate.
def _invalid_proposal_fields(proposal: Any) -> list[str]:
    if not isinstance(getattr(proposal, "symbol", ""), str):
        return ["symbol"]  # validation strips the symbol first, which raises for anything but a text
    invalid, validated = _held_to_contract(proposal)
    # Validation reads " gme" as GME, where a gate finds it on no restricted list, and b"option" as an option, where a
    # gate counts it without its delta.
    return invalid or [name for name in ("symbol", "asset_class")
                       if getattr(proposal, name) != getattr(validated, name)]


def _invalid_portfolio_fields(portfolio_state: Any) -> list[str]:
    invalid, validated = _held_to_contract(portfolio_state)
    # Validation decodes b"AAPL", where a gate finds no position, and reads an iterator to its end, where a gate finds
    # no symbol.
    return invalid or [name for name in ("symbols", "current_exposure")
                       if list(getattr(portfolio_state, name)) != list(getattr(validated, name))]


def _in_record(value: Any) -> Any:
    """None, a number and a text as they are, if JSON can hold them, and anything else as Python writes it."""
    try:
        if value is None or isinstance(value, (int, float)) and -1e300 < value < 1e300:
            return value
        text = value if isinstance(value, str) else repr(value)
        return str.encode(text, "utf-8", "backslashreplace").decode()
    except Exception:
        return "unprintable"


def _refused_payload(proposal: Any) -> dict[str, Any]:
    """What a record can hold of a proposal that is refused."""
    try:
        held = dict(proposal) if isinstance(proposal, (BaseModel, dict)) else {"proposal": proposal}
        return {str(_in_record(name)): _in_record(value) for name, value in held.items()}
    except Exception:
        return {}


def _failed_closed(error: Exception) -> str:
    """The reason of a reject that an unexpected error ended in.

    The error's type is surfaced so genuine bugs stay visible in the audit trail instead of hiding behind a generic
    message.
    """
    try:
        return _in_record(f"Shield failed closed on {type(error).__name__}: {error}")
    except Exception:
        return "Shield failed closed on an error that cannot be printed"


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

        try:
            # At every decision, because all of them can be changed after they are built. Listed only when they refuse.
            for rule, what, find_invalid in (
                ("PROPOSAL_VALIDITY_CHECK", "proposal is", lambda: _invalid_proposal_fields(proposal)),
                ("PARAMETER_VALIDITY_CHECK", "shield's parameters are", self._invalid_parameters),
            ):
                checked_rules[:] = [rule]
                invalid = find_invalid()
                if invalid:
                    return DeterministicShieldDecision(
                        status="reject",
                        reason=f"The {what} not valid ({', '.join(invalid)}); failing closed.",
                        checked_rules=checked_rules,
                    )

            checked_rules[:] = ["RESTRICTED_LIST_CHECK"]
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

        except Exception as error:
            return DeterministicShieldDecision(
                status="reject",
                reason=_failed_closed(error),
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
        invalid, validated = _held_to_contract(self.policy)
        if invalid:
            return invalid
        # Validation takes the text "false" as off, where a gate takes it as on, and it reads an iterator to its end and
        # decodes bytes, where a gate finds no symbol.
        valid = {
            "restricted_list": _is_list_of_symbols(self.policy.restricted_list),
            "escalate_on_liquidity": bool(self.policy.escalate_on_liquidity) == validated.escalate_on_liquidity,
        }
        return [name for name, is_valid in valid.items() if not is_valid]

    def _invalid_parameters(self) -> list[str]:
        """The parameters with which the simulated losses would mean nothing, or would change when asked again."""
        valid = {
            # The worst 5% of fewer than 20 losses is less than one loss. A float is no number of draws, not even 1e5.
            "n_simulations": isinstance(self.n_simulations, (int, np.integer)) and self.n_simulations >= 20,
            # With no seed, or with a generator, which moves on, an order could be sent again until a draw allows it.
            "random_seed": not (self.random_seed is None or isinstance(
                self.random_seed, (np.random.Generator, np.random.BitGenerator, np.random.RandomState))),
            # Any other name would draw Student-t returns under a record that does not say so.
            "distribution": self.distribution in ("normal", "student_t"),
            # Normal returns have no use for it. A number of two or less is named by the simulation.
            "student_t_df": self.distribution != "student_t" or (
                _is_number(self.student_t_df) and self.student_t_df < math.inf),
            # At zero or below there would be no losses.
            "stress_multiplier": _is_number(self.stress_multiplier) and 0 < self.stress_multiplier < math.inf,
            "stress_label": isinstance(self.stress_label, str),  # the risk report holds it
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
        payload: dict[str, Any] = {}

        try:
            # What the shield is given and what it stands on come before the first gate. These rules are listed only
            # when they refuse, so the record of a decision begins with the first gate if everything is valid.
            for rule, what, find_invalid in (
                ("PROPOSAL_VALIDITY_CHECK", "proposal is", lambda: _invalid_proposal_fields(proposal)),
                ("PORTFOLIO_VALIDITY_CHECK", "portfolio state is", lambda: _invalid_portfolio_fields(portfolio_state)),
                ("POLICY_VALIDITY_CHECK", "risk policy is", self._invalid_policy_fields),
                ("PARAMETER_VALIDITY_CHECK", "shield's parameters are", self._invalid_parameters),
            ):
                evaluated_rules[:] = [rule]
                invalid = find_invalid()
                if invalid:
                    return DistributionalShieldDecision(
                        audit_id=audit_id,
                        status="reject",
                        reason=f"The {what} not valid ({', '.join(invalid)}); failing closed.",
                        deterministic_rules=evaluated_rules,
                        proposal_payload=payload or _refused_payload(proposal),
                    )
                payload = payload or proposal.model_dump(mode="json")  # once the proposal has passed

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
            # Deliberate catch-all: any unexpected failure inside the shield must fail closed.
            return DistributionalShieldDecision(
                audit_id=audit_id,
                status="reject",
                reason=_failed_closed(error),
                deterministic_rules=evaluated_rules,
                proposal_payload=payload or _refused_payload(proposal),
            )
