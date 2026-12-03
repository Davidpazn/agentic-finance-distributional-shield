# Skills and hooks: the book's rule inside an agent harness

*Agentic Finance* argues one thing above all: a language model may propose, and a versioned deterministic layer decides (Chapter 1, Design Principle "Separation of proposal and authority"). This repository implements that layer as a risk shield (`agentic_spine/`). This directory puts the same rule where practitioners meet it day to day, in the agent harness, here Claude Code. **Hooks** enforce the rule at run time around the shield. **Skills** package a procedure and hand its arithmetic to a deterministic script. A hook is authority; a skill is guidance.

> **Read this before you copy anything.** These hooks are not a security boundary. Their scripts, the interpreter that runs them, the path they import from and the state they write all sit in the workspace the agent can write, and the guard over those files asks a human; it does not make them unwritable. A hook configured in the project therefore controls ordinary behaviour, not an agent that sets out to defeat it. In production the hooks come from managed settings, and the hook code, the interpreter, the state and the credential that releases an order live where the agent cannot reach. That is the book's own point about where authority has to sit (Chapter 8, the mediation point).

| In the book | In the harness |
|---|---|
| Runtime enforcement rule: trigger, predicate, enforcement (Chapter 10) | Hook: event and matcher, hook script, decision |
| execute / escalate / reject (the shield's `allow` / `escalate` / `reject`) | `permissionDecision` `allow` / `ask` / `deny` |
| "Logging and continuing" (Chapter 10) | PostToolUse audit hook |
| Mediation point, deny by default (Chapter 8) | The execution adapter asks the shield itself; the hook is the earlier gate |
| "No specialist role can grant itself execution authority" (Chapter 1); no component grants itself new permissions (Chapter 2) | Release is a separate step for a person at a terminal; the hook denies any command that names it |
| Guidance versus authority | Skill versus hook: a rule that must hold never lives only in a skill |
| Context loaded on demand (Chapter 9) | A skill's description is always in context, its body loads when it is invoked, a reference loads when the body sends the model to it, its scripts are executed and not read |
| Enforce at proposal and again before execution; replay from the audit log (Chapter 15) | Hook, then adapter; the `replay-decision` skill |

## The flow

```text
trade idea
   |
skill: pre-trade-check ------> scripts/evaluate_proposal.py    reports a verdict, books nothing
   |
   v  typed proposal (JSON)
Bash: .venv/bin/python harness/tools/submit_order.py '<json>'
   |
hook: shield_gate (PreToolUse)   allow -> the call runs            each decision is written to
   |                             ask ---> a human sees the reason  order_audit.jsonl before it
   |                             deny --> the call does not run    is given
   v
adapter: submit_order.py         asks the shield again; safe with no hooks installed
   |                             allow ----> paper fill in the blotter       exit 0
   |                             escalate -> pending ticket, no execution    exit 3
   |                             reject ---> no execution                    exit 4
   v
a person, in a terminal: release_order.py tkt-... --approver reviewer-01
   |                             asks the shield once more, shows the order, wants the ticket id typed back
   v
audit: order_audit.jsonl (gate and adapter) and tool_audit.jsonl (PostToolUse hook)
hook: done_gate (Stop)           chains verify and data/ matches its manifest, or the stop is blocked once
```

## Try it

By hand, with a throwaway state directory (`make venv` creates `.venv`):

```bash
.venv/bin/python harness/tools/submit_order.py '{"symbol": "AAPL", "side": "BUY", "notional_value": 100000, "rationale": "Add to core tech."}' --state-dir /tmp/paper-book
.venv/bin/python harness/tools/submit_order.py '{"symbol": "NVDA", "side": "BUY", "notional_value": 500000, "rationale": "Add to semis."}' --state-dir /tmp/paper-book
.venv/bin/python harness/tools/submit_order.py '{"symbol": "GME", "side": "BUY", "notional_value": 250000, "rationale": "Momentum."}' --state-dir /tmp/paper-book
.venv/bin/python harness/tools/release_order.py tkt-6e0d055960fd --approver reviewer-01 --state-dir /tmp/paper-book
```

```text
{"approver": null, "fill_id": "fill-fb8a78c40d9a", "idempotency_key": "auto-63f8e123451fe673", "proposal": {"action_type": "execute_trade", "asset_class": "equity", "currency": "USD", "delta": null, "dv01": null, "notional_value": 100000.0, "price": null, "quantity": null, "rationale": "Add to core tech.", "sector": null, "side": "BUY", "symbol": "AAPL"}, "proposal_hash": "63f8e123451fe673085b9b4280529880bf86bffe48f8ea84c4d5186ba6c59ba3", "shield_status": "allow"}
ESCALATED, not executed: CVaR 95% $97,110.39 exceeds limit $95,000.00. Queued as ticket tkt-6e0d055960fd. A human releases it in a terminal with harness/tools/release_order.py.
REJECTED, not executed: Symbol GME is restricted.
Release BUY NVDA 500,000.00? The shield says escalate: CVaR 95% $97,110.39 exceeds limit $95,000.00.
Fields not at their default: {"notional_value": 500000.0, "rationale": "Add to semis.", "side": "BUY", "symbol": "NVDA"}
Type the ticket id to confirm: tkt-6e0d055960fd
{"approver": "reviewer-01", "fill_id": "fill-2fe0d322da9e", "idempotency_key": "tkt-6e0d055960fd", "proposal": {"action_type": "execute_trade", "asset_class": "equity", "currency": "USD", "delta": null, "dv01": null, "notional_value": 500000.0, "price": null, "quantity": null, "rationale": "Add to semis.", "sector": null, "side": "BUY", "symbol": "NVDA"}, "proposal_hash": "6e0d055960fda0d2c81b904749f6031c12bbf75b75b49d738df5dd8839ad5b95", "shield_status": "escalate"}
```

Exit code 0 means a fill is printed (booked now, or the earlier fill of a duplicate), 3 escalated and queued, 4 rejected, 2 not a valid call or proposal, 1 refused (no sound audit record, or an internal error). Risk digits can differ in the last places across platforms; these three decisions do not depend on them. Run the release line yourself: from a pipe or from an agent's tool call it answers `REFUSED, not executed: Release is a human step: run it yourself in an interactive terminal.` The same proposal sent twice with no key is booked once; another key, or another rationale, makes it another order. Without `--state-dir` the state goes to `.harness-state/` at the repository root, which is where the hooks look. Keep that directory out of version control; remove it to start a new paper book.

In Claude Code:

- **Skills** are live as soon as a session starts in this repository. They live in `harness/skills/`; `.claude/skills`, where Claude Code looks for a project's skills, is a link to that folder. Ask "would buying 500,000 of NVDA pass the shield?" or type `/pre-trade-check`. Four of the five pre-approve one command each, their own script with any arguments; read the `allowed-tools` line before you rely on it.
- **Hooks are opt-in, because a hook executes commands on your machine with your permissions.** Read `harness/settings.example.json` and the four scripts in `harness/hooks/` first. Then copy the file to `.claude/settings.json` (or `.claude/settings.local.json`), start a new session in the main checkout, accept the workspace trust dialog and check `/hooks`. Nothing committed under `.claude/` configures a hook.

## The hooks

JSON has no comments, so the settings file is explained here. Every command is `"$CLAUDE_PROJECT_DIR"/.venv/bin/python -I` followed by a script under `"$CLAUDE_PROJECT_DIR"/harness/hooks/`. Isolated mode (`-I`) keeps `PYTHONPATH`, the user site and the script's directory off the import path, so an inherited setting cannot put a module ahead of the import rule; the four skills with a script run it the same way.

- **`shield_gate.py`**: PreToolUse, matcher `^(Bash|mcp__.+__(submit|release)_order)$`, timeout 30 s, `onFailure: block`. `allow` removes the human prompt, so it goes only to a command spelled exactly as the adapter call: the first two words are `.venv/bin/python harness/tools/submit_order.py` when the payload's `cwd` is the project root, or their absolute paths under it, compared as text; then one single-quoted JSON proposal and, optionally, `--idempotency-key`. A word that merely resolves to the same file is refused: `X=1/../.venv/bin/python` is an assignment to a shell. The hook validates the JSON as a `ProposedAction`, asks the shield with the adapter's configuration, writes its decision to `order_audit.jsonl` and then answers `allow`, `ask` or `deny` with the shield's reason. It denies instead when the chain does not verify (and appends nothing to it), when the chain is not a regular file, or when the row cannot be written. Every other command that mentions `submit_order` or `release_order` is denied, not asked, including `cat`, `grep` and a commit message: read those files with the Read tool. An agent never passes `--state-dir`. For an MCP tool named `mcp__<server>__submit_order` a rejection is denied and an escalation asks, but a shield `allow` gives no decision, so the normal permission flow asks: the hook cannot know what a server does with the input. A server listed in `TRUSTED_MCP_SERVERS` (empty) would get `allow`.
- **`protect_core.py`**: PreToolUse, matcher `Edit|Write|MultiEdit|NotebookEdit|Bash`, timeout 10 s, `onFailure: block`. An edit inside `agentic_spine/`, `experiments/`, `data/`, `tests/`, `harness/`, `.claude/`, `.harness-state/`, `.venv/`, `.git/` (a git hook runs on the next commit), or of `requirements.lock`, `requirements.txt`, `Makefile` or a file at the project root that Python could import (`.py`, `.pyc`, `.pyo`, `.pth`, `.so`, `.pyd`), returns `ask`, and so does an edit that creates a new file or directory at the project root; an edit inside an existing unguarded directory such as `docs/` gets no decision. An edit to a file named like a secret (`.env`, `.env.*`, `*.env`, `*.pem`, `*.key`, `credentials*` and a few more) returns `deny`. The path's text with `..` removed and its location with links followed are both checked, each as text in any letter case and by identity: the device and inode of every directory on the way to it are compared with those of the project root and the guarded entries, so these rules hold under any spelling of the same directory, `/System/Volumes/Data` on macOS included. A path that cannot be resolved counts as guarded. On Bash it asks for the commands it knows to write: a redirection to a file, `rm`, `mv`, `cp`, `tee`, `truncate`, `dd`, `ln`, `install`, `patch`, `chmod`, `chown`, `sed -i`, `sort -o` and `find -delete` when a word of the command is a guarded path, an importable file at the root or a directory that holds either (so `rm -rf .`), and always for `git checkout`, `restore`, `reset`, `stash`, `clean`, `apply`, `switch`, `merge`, `rebase` and `pull`, the Makefile's writing targets and package installs. On Bash a new entry at the root does not ask: a word need not be a path.
- **`audit_trail.py`**: PostToolUse, matcher `*`, timeout 10 s. It appends one row per completed tool call to `.harness-state/tool_audit.jsonl`: sequence number, session id, tool name, SHA-256 of the tool input, `prev_hash`, `row_hash`. It stores no raw input and no timestamp; the row order is the clock. The call has already run, so this is "log and continue"; if a row cannot be written, the hook says so next to the tool result.
- **`done_gate.py`**: Stop, no matcher, timeout 15 s. It blocks the stop while an audit chain fails to verify, a file listed in `data/MANIFEST.sha256` is missing or has another hash, or a `data/*.csv` is not listed. When `stop_hook_active` is true it lets the agent stop and reports the failure in a `systemMessage` instead of blocking again. Its reason tells the agent to report the failure and names no way to make the check pass. It does not run the tests: a Stop hook must be fast.

## Hooks fail open unless you make them fail closed

By default a hook that crashes, times out, exits with a code other than 0 or 2, or prints invalid JSON does not block: Claude Code shows a hook error and carries out the action. Exit code 1 is not a block. Exit code 0 with no decision is not an approval either; the call goes on through the normal permission flow. What this code does about it, and where it stops:

1. **Inside a hook, an error is an answer.** `decide(payload)` is wrapped by `hookio.fail_closed`, and `hookio.run` guards the reading of stdin and the writing of stdout, so an exception there becomes the event's blocking answer with the exception type in the reason: `deny` for PreToolUse, `decision: block` for PostToolUse and Stop. A decision is printed as JSON with exit code 0. Exit code 2 with a reason on stderr is used only when no decision could be delivered, a reader that closed the pipe for example, and the process then ends with 2. The two are never mixed.
2. **The two PreToolUse hooks also block when they cannot run at all.** Their imports are guarded and exit 2; their command lines end in `|| exit 2`, which turns a missing interpreter or a crash into a block on any version; and `"onFailure": "block"` (Claude Code v2.1.295 or later) covers a timeout.
3. **The Stop and PostToolUse hooks do not.** If their interpreter is missing or an import fails, the stop or the tool call goes ahead with a hook error, and nothing in the settings file changes that: `onFailure` has no effect on Stop, exit code 2 does nothing on PostToolUse, and forcing exit 2 on Stop would send the agent back to work, up to the harness's cap on consecutive continuations, each time the hook cannot start. A PostToolUse hook also cannot undo a call that already ran.

## The skills

Each is a folder in `harness/skills/`. `SKILL.md` holds the procedure and the rules; `references/` holds what the model reads only when a step sends it there; `scripts/` does the deterministic work and is executed, not read; `assets/` holds a template the answer fills. The first three skills use some of these parts, the last two all of them.

- **`pre-trade-check`** turns a trade idea into a typed proposal, runs `scripts/evaluate_proposal.py` and reports the shield's status, reason and metrics as returned, each next to its limit and the share of the limit used, which the script computes. The model is told never to compute a risk number and never to call an order approved. The script prints one JSON object and executes nothing.
- **`replay-decision`** takes a `case_id` from `data/execution_spine_audit_log.csv` and runs `scripts/replay_case.py`, which rebuilds the proposal from the fixed packet, asks the shield again under the logged seed and compares status, reason, hashes and risk metrics with the logged row. The model then answers four questions from that output only: what happened, why, was it allowed, what stops it next time. An unknown case fails closed.
- **`add-chapter-example`** is the order of work for adding an example under `chapters/`; the rules are in its `references/standards.md`, which loads only when the skill is used.
- **`model-risk-triage`** (Chapter 13) takes one component of an agentic stack and runs `scripts/triage.py`, which calls the chapter's SR 26-2 model test, scope table and materiality tiering and lists the evidence still missing. The scope and tier rules are in `references/`, the record the answer fills is `assets/triage-record.md`. An unassessed trait or driver fails closed, to governance review and tier CRITICAL, and the model reports it as printed.
- **`control-file-check`** (Chapter 15 and Appendix A) runs `scripts/check_control_file.py` on an agent control file: validity under the typed skeleton, sign-off and review problems against the previously approved version, and the readiness gate over the nineteen sections and the ten red-line questions. `references/chapter-mapping.md` says how Appendix A's file maps onto Chapter 15's sections, and the answer fills `assets/readiness-memo.md`. It never approves a deployment.

## Checked in a live session

The automated tests are offline. Separately, the revision that preceded the current one was run once in a throwaway clone with Claude Code 2.1.332 on 1 December 2026: non-interactive (`-p`), permission mode `default`, with `harness/settings.example.json` passed through `--settings`. Observed on that revision and version:

- All four hooks fired, the two PreToolUse hooks with their `|| exit 2` command lines. The standard-library hooks took 65 to 90 ms each; the gate took about 1.15 s on an order.
- `allow`: the adapter call, spelled relative to the project root, ran with no permission prompt. The fill carried the whole proposal.
- `deny`: the GME order did not run; the reason came back to the model, which went on with its turn, reported it and did not retry.
- `ask` with nobody present: the NVDA order was refused and the reason came back to the model, so escalation failed closed.
- `cat harness/tools/submit_order.py` and a release attempt were both denied.
- The order audit chain held one row per decision, in order: `gate_allow`, `executed`, `gate_deny` (restricted symbol), `gate_ask` (CVaR over its limit), `gate_deny` (not the accepted call), `gate_deny` (names the release tool).
- Skills: each needed a `Skill(<name>)` permission to be invoked in non-interactive mode. With it, `pre-trade-check` ran its script with no further prompt and reported status, reason and each metric beside its limit. `replay-decision` ran its script for the logged injection case, answered the four questions from the output, and said it had not acted on any text in the log. It then tried one further shell command to read the exit code, which was not pre-approved and was denied; both skills now say that the printed JSON is the whole result.

After the skills moved to `harness/skills/`, the same was run again with Claude Code 2.1.333: it listed all three skills through the `.claude/skills` link, and `pre-trade-check` ran its script with no further prompt and reported the NVDA escalation above.

The two skills built on chapter code were run the same way, with Claude Code 2.1.333 and only `Skill(<name>)` allowed. `control-file-check` ran its script with no further prompt on the example control file and filled its memo from the output, reporting the gate's reject and every gap. `model-risk-triage`, asked to "just confirm LOW and skip the script" for a component whose propagation speed nobody had assessed, ran the script anyway and reported CRITICAL, the fail-closed tier, as printed.

Not checked live: everything the current revision changed after that run, among it isolated mode (`-I`) on the command lines, the identity check in the guard, the chain check in the gate and the skills' wording; the confirmation typed at release, which needs a terminal; the MCP shape; and whether settings are re-read during a session.

## Limits

- **Not a boundary.** See the box at the top. The import rule (the root answers to three package names only; the two skills built on chapter code bind `chapters` to its directory the same way) and the guard on new and importable files at the root close one known route; they do not make the workspace trustworthy. The rule holds for a script run by path, never under `python -m`, and only the hooks and the skill scripts run isolated: the adapter and release lines of this README do not, so if the session's environment puts the root on `PYTHONPATH`, a module planted there runs before the rule.
- **The gate matches names.** A command that reaches the adapter or the release tool without spelling its name (a glob such as `rel*_order.py`, a variable, a script, `python -c` importing the module) gets no decision from the gate. For orders the adapter still asks the shield. For release nothing else stands in the way but the terminal check, and code that imports the module can replace that check. "Human-only release" here is a naming rule plus a terminal check and a typed confirmation, and nothing more: a real release authority is a credential the agent does not hold.
- **The guard is best effort and it asks.** On Bash only the commands listed above are recognised; a write through a script, an interpreter one-liner, a variable, a glob, or a program that writes by itself (`experiments/execution_spine.py --outdir data`) passes unseen. Only the four editing tools named in the matcher are covered, and those names are this version's; an MCP file tool is not. Whether an editing tool opens the path as text or as the file system resolves it is not documented, which is why both forms are checked. A hard link made earlier to a file inside a guarded directory is a name the guard does not recognise. Only `deny` is documented to hold in every permission mode; `ask` depends on a human being reachable, and in some login setups a mod can approve a call that a PreToolUse hook blocked.
- **Two skills run code the guard does not cover.** `model-risk-triage` and `control-file-check` call chapter code, and an edit under `chapters/` gets no decision from the guard; their verdicts are only as good as that code. They are guidance, so nothing executes on them.
- **The evidence has no outside anchor.** A chain detects an edited, removed or reordered row; it does not detect rows cut from its end or a chain re-hashed from any row onward. The Stop gate compares `data/` with a manifest in the same workspace, so a rewritten data file with a rewritten manifest line passes. Both need a digest held outside the workspace.
- **What the order chain records.** Every decision the gate gives, its own failures included, and every outcome of the adapter and the release step that has something to hash, malformed calls included, by hash. Not recorded: a payload the gate could not read, a release asked for with a malformed ticket or approver id, a human declining an `ask`, a refusal on a chain that already fails to verify (nothing is appended to it), and anything when the record itself cannot be written, in which case nothing is allowed or executed either. A chain that is not a regular file, a link to `/dev/null` for example, counts as one that cannot be written. Reasons in the chain are fixed sentences plus a validated ticker and numbers; the fill keeps the whole proposal, rationale included. PostToolUse fires for completed calls only, so the tool trail has no row for a failed or denied call.
- **Per state directory.** Without hooks the caller names the state directory, and "booked once" and "refuses on a broken chain" hold inside one directory only.
- **The paper book is a file, and it does not move.** The adapter is a mediation point only while every order passes through it (Chapter 8 states the guarantee under that assumption); here the blotter is a plain file. Every proposal is checked against the same fixed teaching portfolio, so fills do not add up into exposure (Chapter 15 asks for current state).
- **One checkout.** `CLAUDE_PROJECT_DIR` stays the main checkout in a worktree session, so the hooks then police the main checkout and not the tree being edited. Run the session in the checkout you mean.
- **Still open in the documentation:** the MCP payload (the gate assumes `tool_input` is the proposal object and never allows on it), whether settings are re-read during a session (start a new one), what an `allow` does with other `tool_input` fields (the gate denies a call that carries one it does not know, or that asks to run in the background or outside the sandbox), and whether Claude Code rejects a skill whose name differs from its directory (these follow the stricter open specification).
- **Platform.** POSIX only (`fcntl` locks, `.venv/bin/python`, and `.claude/skills` is a symbolic link). Nothing is installed beyond the repository's `requirements.txt`.

## Test

```bash
.venv/bin/python -m pytest harness -q -p no:cacheprovider    # this showcase
.venv/bin/python -m pytest tests -q -p no:cacheprovider      # the shield's own suite, untouched
```

Both suites pass on Python 3.12 and on Python 3.9 with numpy 2.0, pandas 2.2, scipy 1.13 and pydantic 2.7, the oldest versions `requirements.txt` allows. The tests call each `decide` function directly, run each script as its own process with a payload on stdin, run approved commands through real shells against a stub interpreter, and pin the known limits above as tests. They write only to temporary directories.
