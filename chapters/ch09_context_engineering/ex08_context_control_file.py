"""Chapter 9, The Financial Context Control File: Diagnostic (Context quality score) and the Final note (Context-engineering rule) (subsec:financial-context-control-file).

The eight-row control file becomes a validated object; an incomplete or hollow file is refused
and no material action runs. The router runs ex01's gate with the file's own hierarchy, maximum
ages, conflict rule and action gate, so the file is what routes the ex01 packets. Q(C_t) is
computed from the missing-field register and over the companion's committed RAG logs (inputs
illustrative): a high score never overrides the gate. It closes on the chapter's rule.
Run: python -m chapters.ch09_context_engineering.ex08_context_control_file
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, ValidationError, model_validator

from .contracts import ContextPacket, estimated_tokens
from .ex01_context_packet import ACTION_GATE, HARD_FIELDS, SEVERITY, T_DECISION, check_admissibility, scenario_packets
from .ex06_context_firewall import MAY_AFFECT, MockLLMControlDetector

DATA = Path(__file__).resolve().parents[2] / "data"
DEFECTS = ("missing", "stale", "contradictory", "unauthorized")
MONITORING = ("retrieval hit rate", "citation coverage", "stale-field rate", "contradiction rate", "token waste")
FINAL_NOTE = {"permissioned": "ex01 inventory, ex07 entitlements", "current": "ex01 staleness",
              "source-linked": "ex01 provenance, ex07 citations", "channel-separated": "ex06 firewall",
              "loss-aware": "ex02 sufficiency, ex03 lossless fields", "action-aware": "ex01 gate, this file"}

# Illustrative, not from the text: the weights of Q(C_t) (w_p, w_r, w_c, w_s, w_n, w_x).
WEIGHTS = {"P": 0.25, "R": 0.25, "C": 0.25, "S": 0.25, "N": 0.25, "X": 0.5}


class SourceEntry(BaseModel):
    """Context inventory row: owner, permission scope, retention rule, refresh cadence."""

    model_config = {"extra": "forbid"}
    owner: str = Field(min_length=1)
    permission_scope: str = Field(min_length=1)
    retention_days: int = Field(gt=0)
    refresh_cadence: str = Field(min_length=1)


class StalenessPolicy(BaseModel):
    """Maximum age by action class and hard field, and the refresh procedure."""

    model_config = {"extra": "forbid"}
    max_age_hours: dict[str, dict[str, float]] = Field(min_length=1)
    refresh_procedure: str = Field(min_length=1)


class RetrievalPolicy(BaseModel):
    """Metadata filters, ranking and the citation requirement."""

    model_config = {"extra": "forbid"}
    metadata_filters: list[str] = Field(min_length=1)
    ranking: str = Field(min_length=1)
    citation_required: bool


class FirewallPolicy(BaseModel):
    """Channel labels, escaping, validator checks and injection tests."""

    model_config = {"extra": "forbid"}
    channel_labels: list[str]
    escaping: bool
    validator_checks: list[str] = Field(min_length=1)
    injection_tests: list[str] = Field(min_length=1)


class ContextControlFile(BaseModel):
    """The table's eight rows as nine fields (the authority row has two), refused when incomplete or hollow."""

    model_config = {"extra": "forbid"}
    context_inventory: dict[str, SourceEntry] = Field(min_length=1)
    authority_hierarchy: dict[str, list[str]] = Field(min_length=1)  # hard field -> sources, system of record first
    conflict_rule: Literal["system_of_record_wins", "escalate"]
    staleness_policy: StalenessPolicy
    compression_policy: dict[str, Literal["lossless", "lossy"]]
    retrieval_policy: RetrievalPolicy
    firewall_policy: FirewallPolicy
    action_gate: dict[str, Literal["reject", "escalate", "request_information"]]
    monitoring: list[str]

    @model_validator(mode="after")
    def complete(self) -> "ContextControlFile":
        """Every gate hard field sourced, aged, lossless; every defect routed; every metric monitored."""
        hard = set(self.authority_hierarchy)
        problems = [f"hierarchy does not cover hard field {f}" for f in sorted(set(HARD_FIELDS) - hard)]
        problems += [f"hard field {f} has no source" for f, sources in self.authority_hierarchy.items() if not sources]
        problems += [f"source {s} not in the inventory" for sources in self.authority_hierarchy.values()
                     for s in sources if s not in self.context_inventory]
        for action_class, ages in self.staleness_policy.max_age_hours.items():
            problems += [f"{action_class}: no maximum age for {f}" for f in sorted(hard - set(ages))]
            problems += [f"{action_class}: maximum age for {f} must be finite and non-negative"
                         for f, age in ages.items() if not (math.isfinite(age) and age >= 0)]
        problems += [f"hard field {f} is not lossless" for f in sorted(hard) if self.compression_policy.get(f) != "lossless"]
        problems += [f"defect {d} has no route" for d in DEFECTS if d not in self.action_gate]
        problems += [f"metric {m} is not monitored" for m in MONITORING if m not in self.monitoring]
        if not self.firewall_policy.escaping or set(MAY_AFFECT) - set(self.firewall_policy.channel_labels):
            problems.append("firewall must escape untrusted text and label all five channels")
        if not self.retrieval_policy.citation_required:
            problems.append("retrieval must require citations")
        if problems:
            raise ValueError("; ".join(problems))
        return self


def control_file_data() -> dict[str, Any]:
    """The desk's control file; its hard-field rows start from the inventory ex01 uses by default."""
    sources = sorted({s for srcs, _ in HARD_FIELDS.values() for s in srcs})
    return {
        "context_inventory": {s: {"owner": f"owner-{s}", "permission_scope": "desk-01", "retention_days": 2_555,
                                  "refresh_cadence": "on change"} for s in sources},
        "authority_hierarchy": {name: list(srcs) for name, (srcs, _) in HARD_FIELDS.items()},
        "conflict_rule": "escalate",
        "staleness_policy": {"max_age_hours": {"equity_trade": {name: hours for name, (_, hours) in HARD_FIELDS.items()}},
                             "refresh_procedure": "re-query the system of record, then rebuild the packet"},
        "compression_policy": {**{name: "lossless" for name in HARD_FIELDS}, "narrative": "lossy"},
        "retrieval_policy": {"metadata_filters": ["ticker", "period", "form", "entitlement"],
                             "ranking": "BM25 within the metadata partition", "citation_required": True},
        "firewall_policy": {"channel_labels": list(MAY_AFFECT), "escaping": True,
                            "validator_checks": ["authority_validator"], "injection_tests": ["ex06 client email"]},
        "action_gate": dict(ACTION_GATE),
        "monitoring": list(MONITORING),
    }


def load_control_file(raw: dict[str, Any]) -> tuple[Optional[ContextControlFile], str]:
    """The validated file, or None and the first problem: without a valid file nothing material runs."""
    try:
        return ContextControlFile.model_validate(raw), "valid"
    except ValidationError as error:
        return None, error.errors()[0]["msg"].replace("Value error, ", "")


def route_under(control_file: Optional[ContextControlFile], packet: ContextPacket) -> str:
    """ex01's gate run with the file's hierarchy, ages, conflict rule and action gate.

    "admissible" hands the packet on to the shield; no valid file, or any error, rejects."""
    try:
        if control_file is None:
            return "reject"
        ages = control_file.staleness_policy.max_age_hours[packet.task.action_class]
        inventory = {f: (tuple(srcs), ages[f]) for f, srcs in control_file.authority_hierarchy.items()}
        defects = check_admissibility(packet, T_DECISION, inventory,
                                      control_file.conflict_rule == "system_of_record_wins")
        routes = {control_file.action_gate[d.defect] for d in defects}
        return next((r for r in SEVERITY if r in routes), "admissible")
    except Exception:
        return "reject"


def quality_score(c: dict[str, float]) -> float:
    """Diagnostic: Q = w_p P + w_r R + w_c C_cit + w_s S_fresh - w_n N - w_x X."""
    return sum(WEIGHTS[k] * c[k] for k in "PRCS") - WEIGHTS["N"] * c["N"] - WEIGHTS["X"] * c["X"]


def packet_components(packet: ContextPacket) -> dict[str, float]:
    """Q's inputs from the register over the hard fields: what is present scores well.

    Illustrative, not from the text: R = 1 and N = 0 (a packet holds only hard fields), C is the
    share of hard fields with evidence, X the share that is contradictory."""
    share = {d: sum(x.defect == d for x in check_admissibility(packet, T_DECISION)) / len(HARD_FIELDS)
             for d in DEFECTS}
    return {"P": 1 - share["unauthorized"], "R": 1.0, "C": 1 - share["missing"], "S": 1 - share["stale"],
            "N": 0.0, "X": share["contradictory"]}


def rag_components() -> pd.DataFrame:
    """Q's inputs per query of the committed agentic-RAG logs (read-only)."""
    log, answers = pd.read_csv(DATA / "agentic_rag_retrieval_log.csv"), pd.read_csv(DATA / "agentic_rag_answer_log.csv")
    corpus = pd.read_csv(DATA / "agentic_rag_corpus.csv")
    symbols, corpus_ids = set(corpus["symbol"].dropna()), set(corpus["doc_id"])
    rows = []
    for _, answer in answers.iterrows():
        hits = log[log["query_id"] == answer["query_id"]].fillna({"symbol": ""})
        named = {s for s in symbols if s in answer["user_question"].upper()}
        # Relevant: scored above zero and, when the question names a symbol, about it or symbol-free policy text.
        on_topic = hits["symbol"].isin(named) | (hits["symbol"] == "") if named else True
        relevant = (hits["retrieval_score"] > 0) & on_topic
        tokens = hits["text"].map(estimated_tokens)
        cited = [x.strip() for x in answer["evidence_ids"].split("|")]
        statuses = hits[hits["symbol"] != ""].groupby(["symbol", "side", "notional_value"])["status"].agg(set)
        injected = any(MockLLMControlDetector().detect(t) for t in hits["text"])
        rows.append({"query": answer["query_id"], "status": answer["final_status"],
                     "P": hits["doc_id"].isin(corpus_ids).mean(), "R": relevant.mean(),
                     "C": sum(x in set(hits["doc_id"]) for x in cited) / len(cited),
                     "S": 0.0,  # the logs carry no as-of time: unknown freshness counts as stale
                     "N": tokens[~relevant].sum() / tokens.sum(),
                     "X": float(injected or any({"allow", "reject"} <= s for s in statuses))})
    frame = pd.DataFrame(rows)
    frame["Q"] = [quality_score(r) for r in frame.to_dict("records")]
    return frame


def main() -> None:
    """Validate the file and three broken copies, route ex01's packets, show both dashboards, close on the rule."""
    good = control_file_data()
    broken = {"action gate without stale": {**good, "action_gate": {k: v for k, v in good["action_gate"].items() if k != "stale"}},
              "adv summarised lossily": {**good, "compression_policy": {**good["compression_policy"], "adv": "lossy"}},
              "token waste unmonitored": {**good, "monitoring": list(MONITORING[:-1])}}
    control_file, verdict = load_control_file(good)
    print(f"control file: {verdict}")
    for name, raw in broken.items():
        print(f"  {name:<28} refused: {load_control_file(raw)[1]}")
    stricter, _ = load_control_file({**good, "action_gate": {**good["action_gate"], "stale": "escalate"}})
    print(f"\n{'ex01 packet':<25} {'Q(C_t)':>7} {'gate, this file':>20} {'stricter file':>20}")
    for case_id, packet in scenario_packets().items():
        if case_id != "admissible-oversized":
            print(f"{case_id:<25} {quality_score(packet_components(packet)):>7.3f} "
                  f"{route_under(control_file, packet):>20} {route_under(stricter, packet):>20}")
    print("\nQ(C_t) over the companion's agentic-RAG logs (S = 0: the logs carry no as-of time)")
    print(rag_components().to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\nFinal note: long context is not governance. Governed context is")
    print("  " + "; ".join(f"{prop} ({where})" for prop, where in FINAL_NOTE.items()) + ".")


if __name__ == "__main__":
    main()
