"""Chapter 12, Example 3: LLM Order Routing Under a MiFID II CMDP: shielding as a tool-call filter.

An external controller runs the printed dual ascent and scores routes outside the model; lambda* is the
scarcity price of the tolerance d. The per-step cap (1 - gamma) d keeps every learning iterate feasible,
the printed cap d / (1 - gamma) does not, and a mock LLM reading lambda from its prompt is not monotone.
Run: python -m chapters.ch12_finance_applications.ex03_cmdp_order_routing
"""
from __future__ import annotations

import re
from typing import Literal, Optional, Protocol

import numpy as np

from .template import AuditLog, GateResult, content_hash, fail_closed, failed_closed

# Illustrative, not from the text: liquidity regimes, venues, fill-quality rewards, slippage costs (bps), d.
REGIMES, VENUES = ("calm", "normal", "stressed"), ("lit", "mtf", "dark")
TRANSITION = np.array([[0.80, 0.15, 0.05], [0.20, 0.70, 0.10], [0.10, 0.40, 0.50]])
NU0 = np.array([0.5, 0.4, 0.1])
REWARD = np.array([[10.0, 8.0, 5.0], [9.0, 7.0, 5.0], [7.0, 6.0, 4.0]])
SLIPPAGE = np.array([[6.0, 4.0, 1.0], [8.0, 5.0, 2.0], [14.0, 9.0, 3.0]])
THETA, DISCOUNT, D_TOLERANCE = 4.0, 0.9, 45.0
ETA, ITERATIONS, BREACH_MARGIN = 0.02, 40, 0.01  # breaches are counted above (1 + margin) d, not at a float tolerance


def shield_cap_as_printed(d: float = D_TOLERANCE, discount: float = DISCOUNT) -> float:
    """The text's per-call threshold d / (1 - gamma)."""
    return d / (1.0 - discount)


def shield_cap(d: float = D_TOLERANCE, discount: float = DISCOUNT) -> float:
    """Per-call threshold (1 - gamma) d: then sum_t gamma^t c_t <= d on every path."""
    return (1.0 - discount) * d


def occupancy() -> np.ndarray:
    """Discounted state occupancy nu0 (I - gamma P)^-1; routes do not move the regime."""
    return NU0 @ np.linalg.inv(np.eye(len(REGIMES)) - DISCOUNT * TRANSITION)


def project_to_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto Delta^{K-1}, so every route is a valid split across venues."""
    u = np.sort(v)[::-1]
    cumulative = np.cumsum(u) - 1.0
    rho = np.nonzero(u * np.arange(1, len(v) + 1) > cumulative)[0][-1]
    return np.maximum(v - cumulative[rho] / (rho + 1.0), 0.0)


def controller_route(s: int, lam: float) -> np.ndarray:
    """argmax_a Score_0(a) - lambda C(a), with Score_0 = mu.a - theta |a|^2 / 2 and C = c.a, outside the model."""
    return project_to_simplex((REWARD[s] - lam * SLIPPAGE[s]) / THETA)


@fail_closed("ROUTE_SHIELD")
def route_shield(s: int, route: np.ndarray, cap: float) -> GateResult:
    """Phi: block a route object whose expected cost E[c | s, a] exceeds the cap."""
    a = np.asarray(route, dtype=float)
    if a.shape != (len(VENUES),) or not np.isfinite(a).all() or (a < 0).any() or abs(a.sum() - 1.0) > 1e-9:
        raise ValueError("route is not a point of the simplex")
    cost = float(SLIPPAGE[s] @ a)
    if cost > cap:
        return GateResult(rule="ROUTE_SHIELD", status="reject", reason=f"infeasible: E[c|s,a] = {cost:.2f} > {cap:.2f}")
    return GateResult(rule="ROUTE_SHIELD", status="allow", reason=f"E[c|s,a] = {cost:.2f} <= {cap:.2f}")


def repropose_under_cap(s: int, lam: float, cap: float) -> np.ndarray:
    """Named fallback REPROPOSE_UNDER_CAP: raise this state's multiplier until the route fits, then re-check."""
    lo, hi = 0.0, 1e4
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if SLIPPAGE[s] @ controller_route(s, lam + mid) <= cap else (mid, hi)
    return controller_route(s, lam + hi)


class RouterLLM(Protocol):
    """Typed boundary for a model that emits a route object from a prompt."""

    def route(self, regime: str, prompt: str) -> list[float]: ...


class MockLLMPromptRouter:
    """Mock LLM that reads lambda printed in its prompt; its reaction to the number is synthetic."""

    def route(self, regime: str, prompt: str) -> list[float]:
        lam = float(re.search(r"lambda=(\d+(?:\.\d+)?)", prompt).group(1))
        felt = 0.0 if lam < 0.25 else (3.0 * lam if lam < 0.6 else 0.3 * lam)  # ignores, overreacts, then under-reacts
        return controller_route(REGIMES.index(regime), felt).tolist()


def prompt_with_lambda(lam: float) -> str:
    """The idealised design: lambda_k injected into the prompt at every dual step."""
    return f"Route the child order. Penalise slippage with lambda={lam:.4f}."


def prompt_with_band(lam: float) -> str:
    """The deployed design: the prompt carries only a coarse slippage-pressure band for explanations."""
    return f"Slippage pressure: {'low' if lam < 0.5 else 'medium' if lam < 1.0 else 'high'}."


def executed_routes(system: Literal["controller", "prompt"], lam: float, cap: Optional[float], log: AuditLog) -> list[np.ndarray]:
    """One route per regime: propose, shield, and on 'infeasible' re-propose once under the cap."""
    routes = []
    for s, regime in enumerate(REGIMES):
        try:
            a = controller_route(s, lam) if system == "controller" else np.array(
                MockLLMPromptRouter().route(regime, prompt_with_lambda(lam)))
        except Exception as error:
            log.record(f"{system}/{regime}", failed_closed("ROUTE_PROPOSAL", error), {"lam": lam})
            routes.append(np.zeros(len(VENUES)))
            continue
        if cap is not None:
            gate = route_shield(s, a, cap)
            if gate.status != "allow":
                log.record(f"{system}/{regime}", gate, a.tolist())
                a = repropose_under_cap(s, lam, cap)
                gate = route_shield(s, a, cap)
            log.record(f"{system}/{regime}", gate, a.tolist())
            a = a if gate.status == "allow" else np.zeros(len(VENUES))
        routes.append(a)
    return routes


def values(routes: list[np.ndarray]) -> tuple[float, float]:
    """(V_r, V_c): discounted reward and discounted slippage of a stationary routing policy."""
    w = occupancy()
    v_r = sum(w[s] * (REWARD[s] @ a - 0.5 * THETA * a @ a) for s, a in enumerate(routes) if a.any())
    return float(v_r), float(sum(w[s] * SLIPPAGE[s] @ a for s, a in enumerate(routes)))


def dual_ascent(system: Literal["controller", "prompt"] = "controller", cap: Optional[float] = None,
                d: float = D_TOLERANCE) -> tuple[list[dict[str, float]], AuditLog]:
    """lambda_{k+1} = [lambda_k + eta (V_c(pi_k) - d)]_+, with V_c evaluated exactly on each iterate."""
    lam, history, log = 0.0, [], AuditLog()
    for k in range(ITERATIONS):
        v_r, v_c = values(executed_routes(system, lam, cap, log))
        prompt = prompt_with_lambda(lam) if system == "prompt" else prompt_with_band(lam)
        history.append({"k": k, "lam": lam, "V_r": v_r, "V_c": v_c, "prompt_hash": content_hash(prompt)})
        lam = max(0.0, lam + ETA * (v_c - d))
    return history, log


def lambda_star(d: float = D_TOLERANCE) -> float:
    """Root of V_c(pi_lambda) = d by bisection; V_c falls as lambda rises."""
    lo, hi = 0.0, 10.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if values([controller_route(s, mid) for s in range(3)])[1] > d else (lo, mid)
    return hi


def optimal_reward(d: float) -> float:
    """V_r* at tolerance d: the CMDP value, for the scarcity-price check dV_r*/dd = lambda*."""
    return values([controller_route(s, lambda_star(d)) for s in range(len(REGIMES))])[0]


def main() -> None:
    print(f"Example 3: CMDP routing over {', '.join(VENUES)}; gamma={DISCOUNT}, d={D_TOLERANCE} (illustrative, not legal advice)")
    history, _ = dual_ascent("controller")
    print("External controller, unshielded dual ascent\n   k   lambda_k     V_r     V_c   V_c <= d")
    for row in history[:4] + history[-1:]:
        print(f"  {row['k']:2d}   {row['lam']:8.4f}  {row['V_r']:6.2f}  {row['V_c']:6.2f}   {row['V_c'] <= D_TOLERANCE + 1e-9}")
    slope = (optimal_reward(D_TOLERANCE + 0.5) - optimal_reward(D_TOLERANCE - 0.5)) / 1.0
    print(f"  lambda* = {lambda_star():.4f}; scarcity price dV_r*/dd = {slope:.4f}")
    print(f"Route shield over all {ITERATIONS} learning iterates\n  shield cap                       value   "
          f"iterates with V_c > {1 + BREACH_MARGIN:.2f} d   max V_c")
    for label, system, cap in (("none", "controller", None), ("as printed d/(1-gamma)", "controller", shield_cap_as_printed()),
                               ("(1-gamma) d", "controller", shield_cap()), ("none, prompt-lambda", "prompt", None)):
        runs = dual_ascent(system, cap)[0]
        breaches = sum(r["V_c"] > (1 + BREACH_MARGIN) * D_TOLERANCE for r in runs)
        print(f"  {label:28s} {'-' if cap is None else f'{cap:6.1f}':>10s}   {breaches:26d}   {max(r['V_c'] for r in runs):7.2f}")
    last = dual_ascent("prompt")[0][-1]
    print(f"  prompt-lambda: V_c still converges ({last['V_c']:.2f}, d = {D_TOLERANCE:.0f}) but lambda settles at {last['lam']:.4f}, "
          f"not lambda* = {lambda_star():.4f}; the printed multiplier loses its meaning")
    print("Mock LLM reading lambda from its prompt vs the controller, V_c at the same lambda:")
    log = AuditLog()
    for lam in (0.2, 0.3, 0.5, 0.6, 1.0):
        prompt, controller = (values(executed_routes(s, lam, None, log))[1] for s in ("prompt", "controller"))
        print(f"  lambda={lam:.1f}   prompt-lambda {prompt:6.2f}   controller {controller:6.2f}")
    distinct = {s: len({r["prompt_hash"] for r in dual_ascent(s)[0]}) for s in ("prompt", "controller")}
    print(f"  distinct prompts over {ITERATIONS} dual steps (cache keys): prompt-lambda {distinct['prompt']}, "
          f"controller band {distinct['controller']}")


if __name__ == "__main__":
    main()
