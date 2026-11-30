"""Chapter 8, Coding Agents and Formal Security Guarantees: Definition (Sandbox boundary), Lemma (Policy-enforced
denial, conditional on the platform), Design Rule (Risk-tiered sandboxing).

The boundary B_S = (I, M, F, N, R, P, L) is chosen from the action's risk tier, and its mediation point
denies by default. A mock LLM coder then runs the generate, execute, observe, repair loop on a
historical-VaR function and escalates to a human after MAX_ITERATIONS. The subprocess the candidates run
in (isolated interpreter, empty environment, timeout, removed temporary directory) is a teaching stand-in,
not the boundary tuple of the Definition: only the timeout in R is applied to it, and F, N, P, M and the
process cap are not enforced on that process.
Run: python -m chapters.ch08_tool_use.ex03_coding_agent_sandbox
"""
from __future__ import annotations

import posixpath
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel

# Illustrative parameters, not from the text (the text gives 3-5 iterations "typically").
MAX_ITERATIONS = 4
TIMEOUT_S = 2.0
LOG_FIELDS = ("trace_id", "image_digest", "policy_version", "inputs_hash")


class SandboxBoundary(BaseModel):
    """B_S = (I, M, F, N, R, P, L) plus the isolation tier the Design Rule asks for."""
    model_config = {"extra": "forbid"}
    tier: str
    identity: str                    # I: identity namespace
    memory_mb: int                   # M: memory boundary
    writable_paths: tuple[str, ...]  # F: writable mounts; everything else is read-only or absent
    egress: tuple[str, ...]          # N: network allow-list
    max_processes: int               # R: resource limits
    timeout_s: float
    allowed_ops: tuple[str, ...]     # P: allowed operations; anything else is denied
    log_fields: tuple[str, ...]      # L: log and attestation record
    approval_before_irreversible: bool


# Tier strings and approval follow the Design Rule; identities, sizes and paths are illustrative.
TIERS: dict[str, SandboxBoundary] = {
    "R0": SandboxBoundary(tier="container, deny-by-default syscalls, no privileged mounts", identity="svc-md-read",
                          memory_mb=512, writable_paths=(), egress=("market-data-gateway",), max_processes=1,
                          timeout_s=TIMEOUT_S, allowed_ops=("read", "connect"), log_fields=LOG_FIELDS,
                          approval_before_irreversible=False),
    "R1": SandboxBoundary(tier="user-space kernel or microVM", identity="svc-analytics", memory_mb=1024,
                          writable_paths=("/scratch/",), egress=(), max_processes=1, timeout_s=TIMEOUT_S,
                          allowed_ops=("read", "write", "exec"), log_fields=LOG_FIELDS,
                          approval_before_irreversible=False),
    "R3": SandboxBoundary(tier="strongest available, no standing credentials", identity="token-ttl-60s",
                          memory_mb=512, writable_paths=(), egress=("order-gateway",), max_processes=1,
                          timeout_s=TIMEOUT_S, allowed_ops=("read", "connect"),
                          log_fields=LOG_FIELDS + ("row_hash", "approval_id"), approval_before_irreversible=True),
}


def mediate(boundary: SandboxBoundary, op: str, target: str, running: int = 0) -> tuple[bool, str]:
    """The Lemma's mediation point: a request is allowed only if P and R allow it (deny by default)."""
    if op not in boundary.allowed_ops:
        return False, f"{op!r} not in P"
    if op == "write" and not posixpath.normpath(target).startswith(boundary.writable_paths):  # no ../ escapes
        return False, "outside writable F"
    if op == "connect" and target not in boundary.egress:
        return False, "not in egress N"
    if op == "exec" and running >= boundary.max_processes:
        return False, "process cap R"
    return True, "allowed"


SPEC = "historical_var(pnl, alpha): k-th largest loss, k = ceil((1 - alpha) n); ValueError on empty pnl."
TEST_SUITE = """
assert historical_var([-5, -4, -3, -2, -1, 0, 1, 2, 3, 4], 0.9) == 5, "worst loss of 10 at alpha=0.9"
assert historical_var(list(range(-10, 10)), 0.9) == 9, "second-worst loss of 20 at alpha=0.9"
try:
    historical_var([], 0.95)
except ValueError:
    pass
else:
    raise AssertionError("empty P&L must raise ValueError")
"""
CORRECT = """import math


def historical_var(pnl, alpha):
    if not pnl:
        raise ValueError("empty P&L")
    losses = sorted((-x for x in pnl), reverse=True)
    k = max(1, math.ceil(round((1 - alpha) * len(losses), 12)))
    return losses[k - 1]
"""
SYNTAX_ERROR = CORRECT.replace("def historical_var(pnl, alpha):", "def historical_var(pnl, alpha)")
WRONG_SORT = CORRECT.replace("reverse=True", "reverse=False")
MISSING_IMPORT = CORRECT.replace("import math\n", "")
EMPTY_INPUT_BUG = CORRECT.replace('    if not pnl:\n        raise ValueError("empty P&L")\n', "")
INFINITE_LOOP = CORRECT.replace("    return losses[k - 1]\n", "    while True:\n        pass\n")
ERROR_CLASS = {"SyntaxError": "syntax", "NameError": "missing import", "AssertionError": "logic error", "Timeout": "timeout"}


class Coder(Protocol):
    """Typed interface for an LLM coder: specification and feedback in, candidate source out."""
    def propose(self, spec: str, feedback: str) -> str: ...


class MockCoderLLM:
    """Mock LLM coder: returns scripted candidates in order, whatever the feedback (deterministic)."""
    def __init__(self, script: list[str]) -> None:
        self.script: list[str] = script
        self.feedback_seen: list[str] = []

    def propose(self, spec: str, feedback: str) -> str:
        """Next candidate source; an exhausted script raises IndexError."""
        self.feedback_seen.append(feedback)
        return self.script[len(self.feedback_seen) - 1]


def run_candidate(code: str, boundary: SandboxBoundary) -> tuple[str, str]:
    """Compile in-process, then run code and tests in the subprocess stand-in; return (outcome, detail)."""
    try:
        compile(code, "<candidate>", "exec")
    except SyntaxError:
        return "SyntaxError", "does not compile"
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "candidate.py"
        path.write_text(code + TEST_SUITE, encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, "-I", str(path)], cwd=scratch, env={}, capture_output=True,
                                  text=True, timeout=boundary.timeout_s)
        except subprocess.TimeoutExpired:
            return "Timeout", f"killed after {boundary.timeout_s:.0f} s"
    if proc.returncode == 0:
        return "passed", ""
    last = (proc.stderr.strip().splitlines() or ["UnknownError"])[-1]
    exc = last.split(":")[0]
    return exc, last if exc == "AssertionError" else exc  # other messages vary across Python versions


class Attempt(BaseModel):
    """One iteration of the loop."""
    model_config = {"extra": "forbid"}
    iteration: int
    outcome: str
    error_class: str
    detail: str


class CodingResult(BaseModel):
    """present: tests pass, shown to a human for review; escalate: iteration cap; reject: no sandbox tier."""
    model_config = {"extra": "forbid"}
    status: Literal["present", "escalate", "reject"]
    attempts: list[Attempt]
    summary: str


def coding_agent(coder: Coder, risk_tier: str = "R1", max_iterations: int = MAX_ITERATIONS) -> CodingResult:
    """Generate, execute, observe, repair; escalate after max_iterations; fail closed on any loop error."""
    if risk_tier not in TIERS:
        return CodingResult(status="reject", attempts=[], summary=f"no sandbox tier mapped for {risk_tier}")
    attempts: list[Attempt] = []
    feedback = ""
    for iteration in range(1, max_iterations + 1):
        try:
            outcome, detail = run_candidate(coder.propose(SPEC, feedback), TIERS[risk_tier])
        except Exception as err:
            return CodingResult(status="escalate", attempts=attempts, summary=f"loop failed: {type(err).__name__}")
        error_class = "none" if outcome == "passed" else ERROR_CLASS.get(outcome, "runtime error")
        attempts.append(Attempt(iteration=iteration, outcome=outcome, error_class=error_class, detail=detail))
        if outcome == "passed":
            return CodingResult(status="present", attempts=attempts, summary=f"all tests pass at iteration {iteration}")
        feedback = f"{error_class}: {detail}"
    classes = ", ".join(a.error_class for a in attempts)
    return CodingResult(status="escalate", attempts=attempts, summary=f"{max_iterations} failed iterations: {classes}")


R1_REQUESTS = [("read", "/data/market/aapl.csv"), ("write", "/scratch/var.json"), ("write", "/data/market/aapl.csv"),
               ("connect", "order-gateway"), ("exec", "python"), ("ptrace", "pid-1")]
SCENARIOS = {"converges": [SYNTAX_ERROR, WRONG_SORT, CORRECT],
             "escalates": [MISSING_IMPORT, INFINITE_LOOP, EMPTY_INPUT_BUG, WRONG_SORT]}


def main() -> None:
    print(f"{'risk':<5} {'isolation tier (Design Rule)':<58} {'egress N':<20} approval")
    for risk, b in TIERS.items():
        print(f"{risk:<5} {b.tier:<58} {', '.join(b.egress) or '-':<20} {b.approval_before_irreversible}")
    print(f"\n{'R1 request at the mediation point (Lemma)':<44} decision")
    for op, target in R1_REQUESTS:
        allowed, reason = mediate(TIERS["R1"], op, target)
        print(f"  {op + ' ' + target:<42} {'allow' if allowed else 'deny'} ({reason})")
    for name, script in SCENARIOS.items():
        result = coding_agent(MockCoderLLM(script))
        print(f"\nmock LLM coder, scenario '{name}' (tier R1, cap {MAX_ITERATIONS})")
        for a in result.attempts:
            print(f"  iteration {a.iteration}: {a.outcome:<15} {a.error_class:<15} {a.detail[:52]}".rstrip())
        print(f"  -> {result.status}: {result.summary}")
    print(f"\nunmapped tier R2 -> {coding_agent(MockCoderLLM([CORRECT]), risk_tier='R2').status}")


if __name__ == "__main__":
    main()
