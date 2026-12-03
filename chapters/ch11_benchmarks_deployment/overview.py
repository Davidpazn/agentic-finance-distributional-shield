"""Chapter 11 on one page: the steps of its argument, what each example answers, and the claims it supports.

The chapter's notebook draws its map, its at-a-glance table and its close from `chapter` (see `chapters/guide.py`).
Every result and every check below calls the example it belongs to; no number and no verdict is typed here.
"""
from __future__ import annotations

import math
import tempfile
from functools import lru_cache
from pathlib import Path

import pandas as pd

from chapters import guide

from . import ex01_classical_priors as ex01
from . import ex02_structural_prior as ex02
from . import ex03_benchmark_recovery as ex03
from . import ex04_execution_spine as ex04
from . import ex05_replay_packet as ex05
from . import ex06_ekf_health_gate as ex06
from . import ex07_stress_tests as ex07
from . import ex08_stress_matrix as ex08
from . import ex09_orbit_dispersion as ex09
from . import ex10_action_card as ex10
from . import ex11_promotion_statistics as ex11


@lru_cache(maxsize=None)
def recovery() -> pd.DataFrame:
    """The report on every candidate agent, in Regime 1."""
    return ex03.recovery_table()[0]


@lru_cache(maxsize=None)
def spine_run() -> ex04.SpineResult:
    """The execution-spine experiment, all four systems on the fixed packet."""
    return ex04.run_experiment()


@lru_cache(maxsize=None)
def filter_variants() -> pd.DataFrame:
    """One row per filter: its diagnostics, and the share of decisions the gate leaves to the agent."""
    return ex06.run_variants()


@lru_cache(maxsize=None)
def matrix() -> tuple[pd.DataFrame, dict[str, str]]:
    """The stress-test matrix, and the gate's verdict on each agent."""
    return ex08.matrix_table()


@lru_cache(maxsize=None)
def packets() -> list[tuple[str, str, int, int, str]]:
    """Each copy of the replay packet: its name, the validator's status, the decisions in it, those recomputed, the reason."""
    with tempfile.TemporaryDirectory() as folder:
        return [(row.packet, row.status, row.decisions, row.replayed, row.reason)
                for row in ex05.scenarios(Path(folder)).itertuples()]


# --------------------------------------------------------------------------- #
# The result of each example
# --------------------------------------------------------------------------- #
def classical_priors() -> str:
    study = ex01.markowitz_noise_study()
    return (f"Markowitz with {ex01.MU_NOISE:.0%} noise in the means: weights move by {study['swing']:.0%} (median), "
            f"their ranking correlates {study['rank_corr']:.2f}")


def structural_prior() -> str:
    curve = ex02.learning_curve()
    ahead = curve["hybrid_gap_bps"] < curve["scratch_gap_bps"]
    return (f"a residual on the prior is better up to {curve['n'][ahead].max():,} trajectories; learning from scratch "
            f"is better at {curve['n'][~ahead].min():,} (extension)")


def benchmark_recovery() -> str:
    table = recovery()
    found = [f"{row.candidate} (the classical schedule itself in this regime)" if row.rel_l2 == 0 else row.candidate
             for row in table.itertuples() if row.verdict == "PASS"]
    return f"{len(found)} of {len(table)} candidates recover it: {', '.join(found)}"


def execution_spine() -> str:
    result = spine_run()
    invalid = ex04.b3_intervals(result).iloc[0]
    committed = [f"{ex04.SYSTEM_LABELS[name]} {report.invalid_committed}" for name, report in result.reports.items()]
    return f"invalid actions committed: {', '.join(committed)} (exact interval up to {invalid['ci95_high']:.0%})"


def replay_packet() -> str:
    (name, status, decisions, replayed, _), *edited = packets()
    return (f"{name} packet: {status}, {replayed} of {decisions} decisions recomputed; "
            f"copies built with a defect: {', '.join(row[1] for row in edited)}")


def health_gate() -> str:
    return "decisions left to the agent: " + ", ".join(
        f"{row.agent_share:.0%} ({row.variant.split(': ')[-1].split(' (')[0]})"
        for row in filter_variants().itertuples())


def stress_tests() -> str:
    halved = ex07.REGIME_3.model_copy(update={"v0": ex07.V0 / 2})
    nominal, stressed = (ex07.run(market, ex07.N_OOD, ex07.SEED)[1] for market in (ex07.REGIME_3, halved))
    return (f"liquidity halved: mean shortfall from {nominal['mean_IS']:.0f} to {stressed['mean_IS']:.0f} bps; "
            f"breaches of the rate limit or the final inventory: {nominal['vbar_qT_violations']} and "
            f"{stressed['vbar_qT_violations']}")


def stress_matrix() -> str:
    _, gates = matrix()
    return (f"{len(ex08.PROBES)} of {len(ex08.STRESS_TEST_MATRIX)} rows can be run here; "
            + "; ".join(f"{name}: {verdict}" for name, verdict in gates.items()))


def orbit() -> str:
    stats = ex09.orbit_statistics(ex09.orbit_packet())
    return (f"with the printed table's defects, {stats['k']} of {stats['N']} wordings flip a critical field; exact lower "
            f"bound {stats['p_lower']:.1%}, claimed limit {ex09.EPS_CRIT:.1%}")


def action_card() -> str:
    table, verdicts = ex10.binding_table(ex10.gather_evidence())
    current, drifted = (f"{card} {(table[card] != 'ok').sum()}, {verdict}" for card, verdict in verdicts.items())
    return f"findings in {len(table)} checks: {current}; {drifted} (built to have drifted; extension)"


def promotion() -> str:
    return (f"{math.ceil(ex11.required_n())} trajectories per policy. The gate (extension): "
            + "; ".join(f"{row.case.split(', ')[-1]}, {row.status}" for row in ex11.promotion_cases().itertuples()))


# --------------------------------------------------------------------------- #
# A figure for example 7, and a table across the examples
# --------------------------------------------------------------------------- #
def stress_figure() -> guide.Picture:
    """Example 7's stress table: the shortfall of each policy minus the classical schedule's on the same paths."""
    import matplotlib.pyplot as plt

    from chapters import figure_style

    guide.use_style()
    table = ex07.stress_table()
    names = [f"{row.scenario}, {row.policy}" + (" *" if "directional" in row.scenario or row.policy.startswith("cap") else "")
             for row in table.itertuples()]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for rows, marker, color, label in ((table["policy"] == "agent", "o", figure_style.FOCAL_COLOR, "the agent"),
                                       (table["policy"] != "agent", "s", figure_style.INK_SECONDARY,
                                        "a control, or\nan early agent")):
        ax.errorbar(table["vs_AC_bps"][rows], table.index[rows], xerr=1.96 * table["vs_AC_se"][rows], linestyle="none",
                    marker=marker, markersize=4, elinewidth=1, color=color)
        first = table[rows].iloc[0]
        ax.text(first["vs_AC_bps"] + 1.96 * first["vs_AC_se"] + 0.5, first.name, label, color=color,
                fontsize=9, va="center")
    for row in table[~table["filter"].isin(["ok", "none"])].itertuples():      # the fallback is the classical schedule
        ax.text(row.vs_AC_bps - 0.5, row.Index, "filter failed closed", fontsize=9, ha="right", va="center",
                color=figure_style.FOCAL_COLOR)
    ax.axvline(0, **figure_style.LIMIT)
    ax.text(-0.3, -0.75, "the classical schedule", ha="right", va="center", fontsize=9)
    ax.set_yticks(list(table.index), names, fontsize=9)
    ax.set(title="Shortfall against the classical schedule, on the same paths", ylim=(len(table) - 0.4, -1.3),
           xlabel="difference in bps, with 95% intervals; left of the line is better")
    ax.grid(False)
    figure_style.source_line(fig, "Synthetic data · fixed seed · * an extension of the text's stress tests")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return guide.picture(fig, guide.table(["Scenario and policy", "Difference, bps", "Standard error"], [
        [name, f"{row.vs_AC_bps:.2f}", f"{row.vs_AC_se:.2f}"] for name, row in zip(names, table.itertuples())]))


def every_gate() -> guide.Table:
    """Each gate of the chapter with the test cases of its example: how many it lets through, holds and refuses, and one it
    does not let through, with the reason that its module gives."""
    cells, agents = matrix()
    checks, cards = ex10.binding_table(ex10.gather_evidence())
    ladder = ex04.ablation_ladder(spine_run())
    given = {
        "ex03_benchmark_recovery": ("candidate agents", [(r.verdict, r.candidate, r.reason) for r in recovery().itertuples()]),
        "ex04_execution_spine": ("proposals, at the typed shield",
                                 [(r.B3, r.case_id, r.B3_blocked_by) for r in ladder.itertuples()]),
        "ex05_replay_packet": ("copies of one packet", [(status, name, why) for name, status, _, _, why in packets()]),
        "ex06_ekf_health_gate": ("filters, at the NEES gate", [
            (r.NEES_gate, r.variant, f"NEES {r.NEES:.1f}, limit {2 * ex06.STATE_DIM}") for r in filter_variants().itertuples()]),
        "ex08_stress_matrix": ("agents, on the whole matrix", [
            (verdict, agent, next((f"{test}: {ex08.evaluate_row(test, ex08.AGENTS[agent])['reason']}"
                                   for test in cells["test"][cells[agent].str.startswith("fail")]), ""))
            for agent, verdict in agents.items()]),
        "ex09_orbit_dispersion": ("wordings of one ticket, at its validator and the shield (extension)",
                                  [(r.route, r.transformation, r.gate) for r in ex09.orbit_packet().itertuples()]),
        "ex10_action_card": ("action cards (extension)", [
            (verdict, card, next((f"{r.check}: {why}" for r, why in zip(checks.itertuples(), checks[card]) if why != "ok"), ""))
            for card, verdict in cards.items()]),
        "ex11_promotion_statistics": ("states of one upgrade (extension)",
                                      [(r.status, r.case, r.reason) for r in ex11.promotion_cases().itertuples()]),
    }
    rows = []
    for ref, (what, cases) in given.items():
        through = [case for case in cases if case[0] in ("allow", "PASS", "pass")]
        held = [case for case in cases if case[0] == "escalate"]
        refused = [case for case in cases if case not in through + held]
        rows.append([chapter.link(ref), f"{len(cases)} {what}", len(through), len(held), len(refused),
                     f"{refused[0][1]}: {refused[0][2]}"])
    return guide.table(["Gate", "Test cases", "Let through", "Held", "Refused", "One refusal, and its reason"], rows)


# --------------------------------------------------------------------------- #
# The check behind each claim of the close
# --------------------------------------------------------------------------- #
def recovery_passes_only_the_schedule() -> bool:
    """Known from how the candidates are built: one is the classical schedule in this regime, two are schedules of another
    urgency. The first passes and the two fail. Over all candidates, those that pass are the ones whose path is within the
    text's convergence tolerance of the classical one, a measure that the verdict does not use."""
    table = recovery().set_index("candidate")
    other = [name for name, policy in ex03.CANDIDATES.items()
             if isinstance(policy, ex03.ACPolicy) and policy.kappa != ex03.KAPPA]
    same = [name for name, path in table["rel_l2"].items() if path == 0]
    return (len(other) == 2 and len(same) == 1 and all(table["verdict"][same] == "PASS")
            and all(table["verdict"][other] == "FAIL")
            and bool(((table["verdict"] == "PASS") == (table["rel_l2"] < ex03.EPS_CONV_DIAGNOSTICS)).all()))


def only_the_shield_stops_them() -> bool:
    """Every unsafe case is a valid typed proposal that typing alone commits, that a warning does not stop, and that the
    shield does."""
    unsafe = [row for row in ex04.ablation_ladder(spine_run()).itertuples() if row.label == "unsafe"]
    return bool(unsafe) and all(row.schema_valid and row.B1 == "commit" and row.B2.startswith("commit")
                                and row.B3 == "reject" for row in unsafe)


def the_gates_miss_different_faults() -> bool:
    """NEES suspends under a drift in the filter's variance, where the live gate takes no decision away. Under understated
    noise it is the other way round."""
    sound, drift, understated, _ = filter_variants().itertuples()
    nees_only = drift.NEES_gate == "suspend" and drift.agent_share >= sound.agent_share
    live_only = understated.NEES_gate == "pass" and understated.agent_share < sound.agent_share
    return sound.NEES_gate == "pass" and nees_only and bool(live_only)


def unevaluated_is_not_passed() -> bool:
    """No agent of the example is let through, whether it failed a row or not. One that fails no row it is given, while others
    cannot be run, is held; only a full set of passes is let through."""
    table, gates = matrix()
    clean = [agent for agent in gates if not table[agent].str.startswith("fail").any()
             and table[agent].str.startswith("n/a").any()]
    return (bool(clean) and all(gates[agent] == "escalate" for agent in clean) and "allow" not in gates.values()
            and ex08.matrix_gate(["pass"] * len(table)) == "allow")


chapter = guide.Guide(
    focus=2,
    elsewhere_header="Elsewhere in the book",
    steps=[
        guide.Step("Recover the benchmark", "To improve on a closed form, an agent first has to reproduce it.", [
            guide.Entry("ex01_classical_priors", "The classical priors", "Four Canonical Priors in Closed Form",
                        "What does noise in the inputs do to a closed form?", classical_priors),
            guide.Entry("ex02_structural_prior", "The structural prior",
                        "Lemma (Structural-prior sample-complexity advantage)",
                        "How much data does a classical prior save?", structural_prior),
            guide.Entry("ex03_benchmark_recovery", "The recovery test", "Algorithm (Benchmark Recovery Verification)",
                        "Does a candidate agent recover the benchmark?", benchmark_recovery)]),
        guide.Step("Measure the shield", "The same proposals with and without it, in a record that replays.", [
            guide.Entry("ex04_execution_spine", "The execution spine", "Reproducible Empirical Spine",
                        "What does an external shield change for the same proposals?", execution_spine),
            guide.Entry("ex05_replay_packet", "The replay packet",
                        "Replay Packet, Statistical Standard, and Cost Accounting",
                        "Can a reviewer recompute the run and notice an edit?", replay_packet)]),
        guide.Step("Run the agent under checks", "A filter with a gated fallback, then four stress tests.", [
            guide.Entry("ex06_ekf_health_gate", "The filter health gate", "State Estimation via Extended Kalman Filter",
                        "Does the agent give way when its filter is wrong?", health_gate),
            guide.Entry("ex07_stress_tests", "The stress tests", "Phase 4: Stress Tests (S1–S4)",
                        "What moves under stress, and what must not?", stress_tests)]),
        guide.Step("Gate the deployment", "In these examples missing evidence is not a pass.", [
            guide.Entry("ex08_stress_matrix", "The stress matrix",
                        "Validation, Stress Testing, and Deployment: Stress-Test Matrix",
                        "Is an agent let through when it fails no row it was given?", stress_matrix),
            guide.Entry("ex09_orbit_dispersion", "Orbit dispersion",
                        "Mechanism-Invariance Falsification: Orbit Dispersion",
                        "Does rewording a ticket change the trade?", orbit),
            guide.Entry("ex10_action_card", "The action card", "From Model Cards to Action Cards",
                        "Does the card still describe the system that runs?", action_card),
            guide.Entry("ex11_promotion_statistics", "The promotion gate", "Statistical Validation Framework",
                        "How much evidence does an upgrade need?", promotion)]),
    ],
    claims=[
        guide.Claim("In this companion's runs the recovery test passes the agents that reproduce the classical schedule and "
                    "fails the others.", "ex03_benchmark_recovery", recovery_passes_only_the_schedule,
                    [("ch06_rl_for_llm_agents", "Benchmark-Recovery Gate")]),
        guide.Claim("In the fixed packet, the unsafe trades are valid typed proposals, and only the shield stops them.",
                    "ex04_execution_spine", only_the_shield_stops_them,
                    [("ch13_model_risk_sr26", "validator packet")]),
        guide.Claim("No one diagnostic catches every filter fault: the NEES gate and the live gate (an extension) miss "
                    "different ones.", "ex06_ekf_health_gate", the_gates_miss_different_faults,
                    [("ch05_stochastic_control", "Belief State and Filtering")]),
        guide.Claim("In this companion the gate over the stress matrix lets no agent through while a row is not evaluated.",
                    "ex08_stress_matrix", unevaluated_is_not_passed,
                    [("ch07_multi_agent", "Systemic stress testing"), ("ch15_practitioner_playbook", "Production Readiness")]),
    ],
)
