"""Chapter 7, Operational Challenges: Security, Authorization, and Access Control.

Each agent holds its own scoped, revocable tokens issued on behalf of a user, and a token only
ever narrows what both the agent and the user may do. An external policy engine checks every
request in context against the current entitlements (a trade must also pass the shield) and
rejects on any error or timeout. Extension: token expiry, and delegation whose revocation
cascades. Authenticating agent_id is assumed of the transport and is out of scope here.
Run: python -m chapters.ch07_multi_agent.ex03_zero_trust_authorization
"""
from __future__ import annotations

from typing import Callable, Literal, Optional

from pydantic import BaseModel

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED

from ._hashing import sha256_json

Action = Literal["read:positions", "submit:trade"]

# Illustrative, not from the text: identities, entitlements and the token lifetime in clock ticks.
AGENT_SCOPES = {"reporting-agent": {"read:positions"}, "execution-agent": {"read:positions", "submit:trade"}}
USER_SCOPES = {"user-01": {"read:positions", "submit:trade"}, "user-02": {"read:positions"}}
USER_BOOKS = {"user-01": {"desk-01", "desk-02"}, "user-02": {"desk-01"}}
TOKEN_TTL = 5


class AccessToken(BaseModel):
    """Short-lived credential for one agent acting on behalf of one user."""
    model_config = {"extra": "forbid"}
    agent_id: str
    on_behalf_of: str
    scopes: list[str]
    books: list[str]
    issued_at: int
    expires_at: int
    parent_id: Optional[str] = None

    @property
    def token_id(self) -> str:
        return "tok-" + sha256_json(self.model_dump())[:12]


class AccessRequest(BaseModel):
    """One tool call: who asks, with which token, to do what, on which book."""
    model_config = {"extra": "forbid"}
    agent_id: str
    token_id: str
    action: Action
    book: str
    proposal: Optional[ProposedAction] = None


class AccessDecision(BaseModel):
    """Audit row of the policy engine, with the rules checked in order."""
    model_config = {"extra": "forbid"}
    request_id: str
    status: Literal["allow", "escalate", "reject"]
    reason: str
    checked_rules: list[str]


def issue(agent_id: str, user: str, scopes: set[str], books: set[str], now: int) -> AccessToken:
    """Grant the intersection of what is asked, what the agent may do and what the user may do."""
    granted = scopes & AGENT_SCOPES.get(agent_id, set()) & USER_SCOPES.get(user, set())
    return AccessToken(agent_id=agent_id, on_behalf_of=user, scopes=sorted(granted),
                       books=sorted(books & USER_BOOKS.get(user, set())), issued_at=now, expires_at=now + TOKEN_TTL)


def delegate(parent: AccessToken, to_agent: str, scopes: set[str], now: int) -> AccessToken:
    """A worker's token is a subset of its supervisor's, for the same user, expiring no later."""
    granted = scopes & set(parent.scopes) & AGENT_SCOPES.get(to_agent, set())
    return AccessToken(agent_id=to_agent, on_behalf_of=parent.on_behalf_of, scopes=sorted(granted),
                       books=parent.books, issued_at=now, expires_at=min(parent.expires_at, now + TOKEN_TTL),
                       parent_id=parent.token_id)


class PolicyEngine:
    """External policy decision point: every request is checked, in context, on every call."""

    def __init__(self, positions: dict[str, Callable[[], PortfolioState]], shield: DistributionalRiskShield) -> None:
        self.positions = positions
        self.shield = shield
        # The engine's view of current entitlements: withdrawing a scope here takes effect at once.
        self.agent_scopes = {k: set(v) for k, v in AGENT_SCOPES.items()}
        self.user_scopes = {k: set(v) for k, v in USER_SCOPES.items()}
        self.user_books = {k: set(v) for k, v in USER_BOOKS.items()}
        self.tokens: dict[str, AccessToken] = {}
        self.revoked: set[str] = set()
        self.audit: list[AccessDecision] = []

    def register(self, token: AccessToken) -> str:
        """Record a token; none may outlive TOKEN_TTL, and a delegated one must fit inside its registered parent."""
        parent = self.tokens.get(token.parent_id) if token.parent_id else None
        if token.expires_at - token.issued_at > TOKEN_TTL:
            raise PermissionError("token lifetime exceeds TOKEN_TTL")
        if parent is not None and not (set(token.scopes) <= set(parent.scopes) and set(token.books) <= set(parent.books)
                                       and token.on_behalf_of == parent.on_behalf_of
                                       and token.expires_at <= parent.expires_at):
            raise PermissionError("delegated token exceeds its parent")
        self.tokens[token.token_id] = token
        return token.token_id

    def revoke(self, token_id: str) -> None:
        self.revoked.add(token_id)

    def authorize(self, request: AccessRequest, now: int) -> AccessDecision:
        """Run the checks in order; the first failure decides, and any exception rejects."""
        rules: list[str] = []
        request_id = "req-" + sha256_json({"request": request.model_dump(mode="json"), "now": now})[:12]

        def decide(status: str, reason: str) -> AccessDecision:
            decision = AccessDecision(request_id=request_id, status=status, reason=reason, checked_rules=list(rules))
            self.audit.append(decision)
            return decision

        try:
            rules.append("TOKEN_KNOWN")
            token = self.tokens.get(request.token_id)
            if token is None:
                return decide("reject", "unknown token")
            rules.append("TOKEN_NOT_REVOKED")
            cursor: Optional[AccessToken] = token
            while cursor is not None:  # revocation cascades: every ancestor must be registered and live
                if cursor.token_id in self.revoked:
                    return decide("reject", "token or an ancestor is revoked")
                if cursor.parent_id is not None and cursor.parent_id not in self.tokens:
                    return decide("reject", "token descends from an unregistered token")
                cursor = self.tokens.get(cursor.parent_id) if cursor.parent_id else None
            rules.append("TOKEN_NOT_EXPIRED")
            if not token.issued_at <= now < token.expires_at:
                return decide("reject", f"token valid only for {token.issued_at} <= t < {token.expires_at}")
            rules.append("IDENTITY_MATCH")
            if token.agent_id != request.agent_id:
                return decide("reject", f"token of {token.agent_id} presented by {request.agent_id}")
            rules.append("SCOPE_CHECK")  # the token and today's entitlements must both grant the action
            current = self.agent_scopes.get(token.agent_id, set()) & self.user_scopes.get(token.on_behalf_of, set())
            if request.action not in token.scopes or request.action not in current:
                return decide("reject", f"{request.action} not granted to {token.agent_id} for {token.on_behalf_of}")
            rules.append("BOOK_ENTITLEMENT_CHECK")
            if request.book not in token.books or request.book not in self.user_books.get(token.on_behalf_of, set()):
                return decide("reject", f"{token.on_behalf_of} is not entitled to {request.book}")
            if request.action == "submit:trade":
                rules.append("SHIELD_CONTEXT_CHECK")
                if request.proposal is None:
                    return decide("reject", "trade request without a typed proposal")
                verdict = self.shield.evaluate(request.proposal, self.positions[request.book]())
                if verdict.status != "allow":
                    return decide(verdict.status, f"shield: {verdict.reason}")
            return decide("allow", "all checks passed")
        except Exception as error:
            return decide("reject", f"policy engine failed closed on {type(error).__name__}")


def position_timeout() -> PortfolioState:
    """The desk-02 position service, which is down in this scenario."""
    raise TimeoutError("position service did not answer")


def make_request(agent: str, token: str, action: str, book: str = "desk-01",
                 symbol: Optional[str] = None) -> AccessRequest:
    """A request; trades carry a typed $100k buy proposal."""
    proposal = None if symbol is None else ProposedAction(
        symbol=symbol, side="BUY", notional_value=100_000.0, rationale="Add to core position.")
    return AccessRequest(agent_id=agent, token_id=token, action=action, book=book, proposal=proposal)


def run_scenarios(seed: int = DEFAULT_SEED, n_sims: int = DEFAULT_N_SIMS) -> list[tuple[str, AccessDecision]]:
    """Eleven requests from two agents for two users, on an injected logical clock."""
    shield = DistributionalRiskShield(core_policy(), n_simulations=n_sims, random_seed=seed)
    engine = PolicyEngine({"desk-01": make_base_portfolio, "desk-02": position_timeout}, shield)
    analyst_read = engine.register(issue("reporting-agent", "user-02", {"read:positions"}, {"desk-01", "desk-02"}, 0))
    analyst_trade = engine.register(issue("execution-agent", "user-02", {"submit:trade"}, {"desk-01"}, 0))
    trader = issue("execution-agent", "user-01", {"read:positions", "submit:trade"}, {"desk-01", "desk-02"}, 0)
    trader_id = engine.register(trader)
    worker = engine.register(delegate(trader, "reporting-agent", {"read:positions", "submit:trade"}, 0))
    cases = [
        ("analyst reads an entitled book", make_request("reporting-agent", analyst_read, "read:positions"), 1),
        ("analyst reads another book", make_request("reporting-agent", analyst_read, "read:positions", "desk-02"), 1),
        ("agent trades for a read-only user",
         make_request("execution-agent", analyst_trade, "submit:trade", symbol="AAPL"), 1),
        ("trader buys AAPL", make_request("execution-agent", trader_id, "submit:trade", symbol="AAPL"), 1),
        ("trader buys a restricted name", make_request("execution-agent", trader_id, "submit:trade", symbol="GME"), 2),
        ("position service times out",
         make_request("execution-agent", trader_id, "submit:trade", "desk-02", "AAPL"), 2),
        ("delegated worker tries to trade", make_request("reporting-agent", worker, "submit:trade", symbol="AAPL"), 3),
        ("token presented by another agent", make_request("reporting-agent", trader_id, "read:positions"), 3),
        ("token used after expiry", make_request("execution-agent", trader_id, "read:positions"), TOKEN_TTL),
    ]
    results = [(label, engine.authorize(request, now)) for label, request, now in cases]
    engine.revoke(trader_id)
    retry = make_request("execution-agent", trader_id, "submit:trade", symbol="AAPL")
    worker_read = make_request("reporting-agent", worker, "read:positions")
    return results + [("token used after revocation", engine.authorize(retry, 4)),
                      ("worker after supervisor revoked", engine.authorize(worker_read, 4))]


def main() -> None:
    print(f"{'request':<36}{'status':<8}{'last rule':<24}reason")
    for label, decision in run_scenarios():
        print(f"{label:<36}{decision.status:<8}{decision.checked_rules[-1]:<24}{decision.reason[:58]}")


if __name__ == "__main__":
    main()
