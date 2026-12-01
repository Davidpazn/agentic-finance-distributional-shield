"""Chapter 8, The Tool Discovery Pattern and Model Context Protocol: Definition (MCP Capability Negotiation Rule).

An MCP-style, in-process server (not a conformance implementation; ``tools/search`` is its own extension, and
names other than tools/list and tools/call, such as initialize, inputSchema, isError, resources/list and
prompts/list, are illustrative, not from the text) for the chapter's financial tool catalog: negotiation as
printed beside a fail-closed variant, permission-filtered TF-IDF discovery that asks for clarification, and
the JSON-RPC codes -32601/-32602/-32603. Notice that the printed rule drops every optional capability, and
that discovery stays O(k) in bandwidth while tools/list grows O(N) (Proposition, MCP Tool Discovery
Complexity); round-trips and cosine comparisons are counted, not assumed.
Run: python -m chapters.ch08_tool_use.ex02_discovery_and_mcp
"""
from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Any, Callable, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from chapters.ch08_tool_use._catalog import CATALOG, PARAM_TYPES, Tool

C_MANDATORY = frozenset({"tools/list", "tools/call"})
LEVEL = {"read-only": 0, "read-write": 1, "admin": 2}
CLIENT_ACTION = {-32602: "request clarification", -32603: "report failure"}  # as the text maps them
CONTEXT_WINDOW_K = 200  # the text's combined approach, in thousands of tokens
CONTEXT_BUDGET_K = {"system prompt": 2, "tool definitions": 5, "retrieved documents": 10, "conversation history": 15}

# Illustrative parameters, not from the text. The text's 0.7-0.8 threshold applies to its composite relevance
# score; this example has only a TF-IDF cosine, so its threshold is its own.
CLARIFY_BELOW = 0.25
TOP_K = 3
SEED = 8
AGENT_GRANTS = {"agent-07": "read-only", "agent-12": "read-write"}
STOPWORDS = frozenset("a an and at by for from in is it me of on or the to use what with".split())


def negotiate_as_printed(c_client: frozenset[str], c_server: frozenset[str]) -> frozenset[str]:
    """The Definition as printed: C_c ∩ C_s ∩ C_mandatory."""
    return c_client & c_server & C_MANDATORY


def negotiate(c_client: frozenset[str], c_server: frozenset[str]) -> Optional[frozenset[str]]:
    """Variant: C_c ∩ C_s, and no session (None) unless C_mandatory ⊆ C_c ∩ C_s."""
    common = c_client & c_server
    return common if C_MANDATORY <= common else None


def tfidf_cosine(docs: list[str], query: str, rows: list[int]) -> np.ndarray:
    """TF-IDF cosine of the query with docs[rows], one comparison each (idf over all docs); stands in for
    embeddings."""
    tokenized = [[t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS] for text in docs + [query]]
    vocab = {t: i for i, t in enumerate(sorted({t for doc in tokenized[:-1] for t in doc}))}
    counts = np.zeros((len(tokenized), len(vocab)))
    for row, doc in enumerate(tokenized):
        np.add.at(counts[row], [vocab[t] for t in doc if t in vocab], 1.0)
    tfidf = counts * (np.log((1 + len(docs)) / (1 + (counts[:-1] > 0).sum(axis=0))) + 1.0)
    norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
    unit = np.divide(tfidf, norms, out=np.zeros_like(tfidf), where=norms > 0)
    return unit[rows] @ unit[-1]


def compute_var(args: BaseModel) -> dict[str, float]:
    """compute_var on the spine's book, from the shield's ``simulate_losses_for_plot``."""
    hold = ProposedAction(symbol="AAPL", side="BUY", notional_value=0.0, rationale="current book, no trade")
    losses = DistributionalRiskShield(core_policy(), 20_000, SEED).simulate_losses_for_plot(hold, make_base_portfolio())
    var = float(np.quantile(losses, args.alpha))
    return {"VaR": round(var, 2), "CVaR": round(float(losses[losses >= var].mean()), 2)}


def _upstream_outage(args: BaseModel) -> dict[str, Any]:
    raise ConnectionError("price-history vendor unavailable")


def _reply(rid: Any, result: Optional[dict[str, Any]] = None, code: int = 0, message: str = "") -> dict[str, Any]:
    body = {"result": result} if result is not None else {"error": {"code": code, "message": message}}
    return {"jsonrpc": "2.0", "id": rid, **body}


class MockMCPServer:
    """MCP-style JSON-RPC 2.0 server, in-process, not a conformance implementation."""

    def __init__(self, catalog: list[Tool], capabilities: frozenset[str]) -> None:
        self.tools = {t.name: t for t in catalog}
        self.models = {t.name: create_model(t.name, __config__=ConfigDict(extra="forbid"),
                                            **{p: (PARAM_TYPES.get(p, str), ...) for p in t.params}) for t in catalog}
        self.handlers: dict[str, Callable[[BaseModel], Any]] = {"compute_var": compute_var,
                                                               "get_ohlcv": _upstream_outage}
        self.docs = [f"{t.name.replace('_', ' ')}. {t.description}" for t in catalog]
        self.capabilities = capabilities
        self.negotiated: Optional[frozenset[str]] = None
        self.level, self.requests = -1, 0

    def _definition(self, name: str, score: Optional[float] = None) -> dict[str, Any]:
        return {"name": name, "description": self.tools[name].description, "inputSchema":
                self.models[name].model_json_schema(), **({} if score is None else {"score": round(score, 3)})}

    def rpc(self, method: str, **params: Any) -> dict[str, Any]:
        """Send one JSON-RPC 2.0 request from the in-process client."""
        return self.handle({"jsonrpc": "2.0", "id": method, "method": method, "params": params})

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        """Dispatch one JSON-RPC request; any unexpected exception is -32603 (fail closed)."""
        rid, method, params = request.get("id"), request.get("method"), request.get("params", {})
        self.requests += 1
        try:
            if method == "initialize":
                self.negotiated, self.level = None, -1  # a failed handshake leaves no session behind
                level = LEVEL[AGENT_GRANTS[params["agent_id"]]]
                negotiated = negotiate(frozenset(params["capabilities"]), self.capabilities)
                if negotiated is None:
                    return _reply(rid, code=-32602, message="Mandatory capabilities missing; no session.")
                self.negotiated, self.level = negotiated, level
                return _reply(rid, {"capabilities": sorted(negotiated)})
            if self.negotiated is None or method not in self.negotiated:
                return _reply(rid, code=-32601, message=f"Method not found: {method}")
            allowed = [n for n, t in self.tools.items() if LEVEL[t.permission] <= self.level]  # permission filter
            if method == "tools/list":
                return _reply(rid, {"tools": [self._definition(n) for n in allowed]})
            if method == "tools/search":
                scores = tfidf_cosine(self.docs, params["query"], [list(self.tools).index(n) for n in allowed])
                top = np.argsort(-scores, kind="stable")[:TOP_K]
                return _reply(rid, {"comparisons": int(scores.size),
                                    "tools": [self._definition(allowed[i], float(scores[i])) for i in top]})
            tool = self.tools.get(params.get("name"))
            if tool is None:
                return _reply(rid, code=-32602, message=f"Invalid params: unknown tool {params.get('name')!r}")
            if tool.name not in allowed or tool.permission != "read-only":
                text = "permission denied" if tool.name not in allowed else "orders go through the shield (ex05, ex06)"
                return _reply(rid, {"content": [{"type": "text", "text": text}], "isError": True})
            try:
                args = self.models[tool.name].model_validate(params.get("arguments", {}))
            except ValidationError as err:
                return _reply(rid, code=-32602, message=f"Invalid params: {[e['loc'][0] for e in err.errors()]}")
            output = self.handlers.get(tool.name, lambda a: {"synthetic": tool.name, **a.model_dump()})(args)
            return _reply(rid, {"content": [{"type": "text", "text": json.dumps(output)}], "isError": False})
        except Exception as err:
            return _reply(rid, code=-32603, message=f"Internal error: {type(err).__name__}")


SERVER_CAPS = frozenset({"tools/list", "tools/call", "tools/search", "resources/list", "prompts/list"})
CLIENTS = {"full client": SERVER_CAPS - {"prompts/list"}, "client without tools/call": frozenset({"tools/list"})}
QUERIES = [("agent-07", "top of book depth and spread for AAPL"), ("agent-07", "95% value at risk of the book"),
           ("agent-07", "buy 100k AAPL now"), ("agent-12", "buy 100k AAPL now"), ("agent-07", "tell me something new")]
VAR_ARGS = {"portfolio": "book-01", "method": "monte_carlo"}
CALLS = [("compute_var alpha=0.95", "tools/call", {"name": "compute_var", "arguments": {**VAR_ARGS, "alpha": 0.95}}),
         ("compute_var alpha=1.5", "tools/call", {"name": "compute_var", "arguments": {**VAR_ARGS, "alpha": 1.5}}),
         ("unknown tool get_weather", "tools/call", {"name": "get_weather"}),
         ("get_ohlcv in an outage", "tools/call", {"name": "get_ohlcv", "arguments": dict.fromkeys(
             ("symbol", "start", "end", "freq"), "x")}),
         ("submit_order, read-only agent", "tools/call", {"name": "submit_order"}),
         ("prompts/list, not negotiated", "prompts/list", {})]


def open_session(agent_id: str, catalog: list[Tool] = CATALOG) -> MockMCPServer:
    """A server session negotiated with the full client under the variant rule."""
    server = MockMCPServer(catalog, SERVER_CAPS)
    server.rpc("initialize", agent_id=agent_id, capabilities=sorted(CLIENTS["full client"]))
    return server


def run_demo() -> dict[str, list[tuple[Any, ...]]]:
    """Negotiation under both rules, discovery decisions, call outcomes, and discovery cost as N grows."""
    best = [(a, q, open_session(a).rpc("tools/search", query=q)["result"]["tools"][0]) for a, q in QUERIES]
    big = [open_session("agent-07", [replace(t, name=f"{t.name}_{i}") for i in range(c) for t in CATALOG])
           for c in (1, 4, 16)]
    cost = []
    for b in big:  # round-trips and comparisons are counted by the server, not assumed
        listed, before = b.rpc("tools/list"), b.requests
        found = b.rpc("tools/search", query="value at risk")
        cost.append((len(b.tools), len(json.dumps(listed)), len(json.dumps(found)), b.requests - before,
                     found["result"]["comparisons"]))
    return {"negotiation": [(n, negotiate_as_printed(c, SERVER_CAPS), negotiate(c, SERVER_CAPS))
                            for n, c in CLIENTS.items()],
            "discovery": [(a, q, b["name"], b["score"], b["score"] >= CLARIFY_BELOW) for a, q, b in best],
            "calls": [(label, open_session("agent-07").rpc(m, **params)) for label, m, params in CALLS],
            "cost": cost}


def main() -> None:
    demo = run_demo()
    print(f"{'negotiation':<27} {'as printed: Cc∩Cs∩Cmand':<26} variant: Cc∩Cs, Cmand required")
    for name, printed, variant in demo["negotiation"]:
        print(f"{name:<27} {', '.join(sorted(printed)):<26} {', '.join(sorted(variant)) if variant else 'no session'}")
    print(f"\n{'agent':<9} {'discovery query':<38} {'top tool':<14} score  decision")
    for agent, query, name, score, ok in demo["discovery"]:
        print(f"{agent:<9} {query:<38} {name:<14} {score:.3f}  {'select' if ok else 'ask the user to clarify'}")
    print(f"\n{'call (agent-07, read-only)':<31} outcome")
    for label, reply in demo["calls"]:
        err, res = reply.get("error"), reply.get("result")
        print(f"{label:<31} " + (f"{err['code']} {err['message']} -> {CLIENT_ACTION.get(err['code'], 'do not call')}"
                                 if err else f"isError={res['isError']} {res['content'][0]['text']}"))
    print(f"\n{'N tools':>7} {'tools/list bytes':>17} {'tools/search bytes':>19} {'reduction':>10} {'round-trips':>12}"
          f" {'comparisons':>12}")
    for n, listed, found, trips, comparisons in demo["cost"]:
        print(f"{n:>7} {listed:>17,} {found:>19,} {1 - found / listed:>10.1%} {trips:>12} {comparisons:>12}")
    used = sum(CONTEXT_BUDGET_K.values())
    print("text: ~55,000 -> ~5,000 tokens (90%) for ~50 tools; O(log N) round-trips; the column counts ex02's own"
          f" tools/search\n"
          f"context budget (text: 32k used, 168k working): computed {used}k used, {CONTEXT_WINDOW_K - used}k working")


if __name__ == "__main__":
    main()
