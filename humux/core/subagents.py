"""Subagents — scoped sub-loops the main agent can delegate to (issue #15).

A *subagent* is one execution primitive (``AgentCore.run_subagent``) reached by
two trigger paths: on demand via the ``spawn_subagent`` tool, or on a schedule
via a ``subagent`` job. Either way it runs the existing agent loop with **system
semantics** (no goal decomposition / memory / approval prompts) and
an agent whose tool/skill/secret scope is a *subset* of the caller's — never
wider (``narrow_scope``).

This module holds only the lifecycle bookkeeping: a small in-memory registry of
runs so list / status / cancel work from Telegram and the admin UI. Runs are
ephemeral (an ``asyncio`` task each) — a restart kills them, so an in-memory
registry is the right scope; nothing here needs to survive a reboot.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

from core.reasoning import normalize_setting

# Keep at most this many finished runs for after-the-fact inspection.
_MAX_FINISHED = 50

# Appended to a subagent's system prompt so files it writes reach the spawning
# agent. Subagents and the main agent share one process cwd / filesystem (see
# core/executor.py — subprocesses inherit the cwd), so a file a subagent creates
# is already on disk where the parent can read it; the only gap is the parent
# knowing the path. This closes that gap by making the subagent report paths in
# its result, which is folded into the parent's history.
FILE_HANDOFF_INSTRUCTION = (
    "You share a filesystem with the agent that spawned you: it can read any "
    "file you leave behind, but only if it knows the path. So if you create or "
    "modify any files, end your final reply with a line 'Files:' followed by "
    "their absolute paths, one per line. If you made no files, omit it."
)

# Appended to a subagent's system prompt. A subagent reports to the agent that
# spawned it, never to a human — the agent synthesises the user-facing answer
# from this result, so prose, greetings, and big formatted tables here are just
# noise the agent has to wade through. Keep the result a dense fact dump.
RESULT_FOR_AGENT_INSTRUCTION = (
    "Your final reply is read by the agent that spawned you, NOT by a human. "
    "It synthesises the user's answer from it. So return only the findings — "
    "dense and factual, no greeting, no preamble, no offers to help further, no "
    "elaborate tables. Just the facts the agent asked for, as briefly as possible."
)

def normalize_effort(value: str | None) -> str | None:
    """Blank or invalid values inherit. Off omits the reasoning override."""
    level = normalize_setting(value)
    return "" if level == "off" else level or None


def _parse_allowed(allowed: list[str] | None) -> list[tuple[str, str]]:
    """Split configured ``provider:model`` entries into pairs, dropping junk."""
    out: list[tuple[str, str]] = []
    for entry in allowed or []:
        provider, _, model = str(entry).strip().partition(":")
        if provider.strip() and model.strip():
            out.append((provider.strip(), model.strip()))
    return out


def allowed_models_hint(allowed: list[str] | None) -> str:
    """One line naming the models a spawn may pick, or "" when none are configured."""
    pairs = _parse_allowed(allowed)
    if not pairs:
        return ""
    return "Available: " + ", ".join(f"{p}:{m}" for p, m in pairs)


def budget_hint(max_steps: int, token_budget: int) -> str:
    """One line naming the caps an unsized spawn inherits, or "" when neither is set.

    A model told to "size the run" with no ceiling in view has to invent a
    number, and the only calibration it has is the sizing table in the
    orchestration skill — which stops at review-shaped work (~30 steps).
    End-to-end delivery then gets capped at roughly twice that and stops
    mid-branch. Naming the ceiling turns "omit it" from a guess into a
    measurable decision, and it keeps working when the model is swapped for one
    that never read the skill at all.
    """
    steps = max(0, int(max_steps or 0))
    tokens = max(0, int(token_budget or 0))
    if not steps or not tokens:
        return ""
    return (
        f"Leaving max_steps and token_budget out runs at the configured default "
        f"({steps} steps, ~{tokens:,} tokens). An explicit cap only ever shortens "
        f"a run, so omit both for open-ended work."
    )


def resolve_model_override(
    provider: str, model: str, allowed: list[str] | None
) -> tuple[str, str, str]:
    """Resolve a spawn's requested model/provider against ``subagents.allowed_models``.

    Returns ``(provider, model, error)``. ``("", "", "")`` means *inherit the
    caller's LLM* — the default and the only outcome when the caller asked for
    nothing, so existing spawns are unchanged (#299).

    Entries are ``provider:model``; a request matches an entry when every field
    it *did* name matches, so ``model`` alone resolves its provider from the list
    (and ``provider`` alone picks that provider's first listed model). An empty
    list means overrides are off entirely. A miss returns a message for the
    calling model, never an exception.
    """
    provider, model = (provider or "").strip(), (model or "").strip()
    if not provider and not model:
        return "", "", ""
    pairs = _parse_allowed(allowed)
    if not pairs:
        return (
            "",
            "",
            (
                "Subagent model/provider overrides are not enabled "
                "(no allowed models configured). Omit 'model' and 'provider' to "
                "inherit the current model."
            ),
        )
    for p, m in pairs:
        if (not provider or p == provider) and (not model or m == model):
            return p, m, ""
    asked = ":".join(x for x in (provider, model) if x)
    return (
        "",
        "",
        (
            f"Model '{asked}' is not allowed for subagents. "
            f"{allowed_models_hint(allowed)}. Omit 'model' and 'provider' to inherit "
            "the current model."
        ),
    )


def derive_label(label: str, task: str, index: int = 0) -> str:
    """A short run label for logs/UI: the model's own when supplied, else the
    first few words of the task (so five siblings of one agent stay tellable
    apart in the Logs and Inspect tabs)."""
    lbl = " ".join(str(label or "").split())
    if not lbl:
        lbl = " ".join(str(task or "").split()[:4]) or f"task{index}"
    return lbl[:32]


@dataclass(slots=True)
class FanoutBudget:
    """Whole-tree subagent spend pool for one turn, shared by reference
    parent → child so a depth-2 grandchild draws from the same pool.

    Spend is charged as it happens (once per LLM round), not reserved up
    front: a spawn is never refused for tokens — runs stop gracefully between
    rounds once the pool drains. Concurrent runs can overshoot by at most one
    round each, which is bounded and far simpler than reserve-then-refund
    (whose upfront refusals also confused the model whenever the per-run
    ceiling approached the pool size).
    """

    tokens_left: int
    spawns_left: int

    def take_spawn(self) -> str | None:
        """Claim one spawn from the pool; an error message when none is left."""
        if self.spawns_left <= 0:
            return (
                "Spawn budget for this turn is exhausted — finish with what "
                "you have instead of delegating more."
            )
        if self.exhausted:
            return (
                "The turn's subagent token budget is exhausted — finish with "
                "what you have instead of delegating more."
            )
        self.spawns_left -= 1
        return None

    def charge(self, tokens: int) -> None:
        self.tokens_left -= max(0, int(tokens))

    @property
    def exhausted(self) -> bool:
        return self.tokens_left <= 0


def resolve_cap(value: object, ceiling: int, floor: int = 1) -> int:
    """Clamp a caller-requested run cap (steps / token budget) into bounds.

    ``None`` (the caller didn't choose) → the configured ``ceiling``, preserving
    prior behaviour. A chosen value is honoured up to the ceiling: the config is
    a safety guardrail the agent may dial *down* but never exceed. A non-numeric
    value coerces to the ceiling rather than raising.
    """
    if value is None:
        return ceiling
    try:
        return max(floor, min(int(value), ceiling))  # type: ignore[arg-type]
    except TypeError, ValueError, OverflowError:
        # OverflowError: json.loads accepts the literal `Infinity`, and int(inf)
        # overflows — degrade it to the ceiling like any other bad value.
        return ceiling


def narrow_scope(parent: list[str] | None, child: list[str] | None) -> list[str]:
    """Intersect a child scope with the parent's — inherit, never widen.

    The allowlist convention (see :class:`core.agents.Agent`) is ``[]``/``None``
    = *all*. So an empty parent means "no restriction → the child's own scope
    applies", an empty child means "unspecified → inherit the parent's", and when
    both list names the result is their intersection (the child can never gain a
    name the parent lacked).
    """
    p = parent or []
    c = child or []
    if not p:
        return list(c)
    if not c:
        return list(p)
    # An empty intersection must stay restrictive: [] means *all*, so collapsing
    # two disjoint non-empty scopes to it would WIDEN the child to everything —
    # the exact inversion of inherit-never-widen. The sentinel matches no real
    # tool/skill/secret, so it grants nothing (mirrors Agent.__post_init__'s
    # legacy-migration rule of keeping a scope non-empty).
    return [x for x in c if x in p] or ["__nothing__"]


def narrow_accounts(parent: list[dict] | None, child: list[dict] | None) -> list[dict]:
    """Intersect a child's email/calendar account bindings with the parent's (#110).

    Unlike :func:`narrow_scope`, account bindings are a *grant* list, not an
    allowlist: an empty list means *no access*, not *all*. So the semantics are:

    * ``parent is None`` — no parent agent (the spawning turn ran unscoped, i.e.
      the owner's own full access) → the child keeps its own bindings.
    * ``parent == []`` — an agent with no account access → the child gets none.
    * otherwise — keep only accounts the parent also has, at the *lower* of the two
      access levels, and drop a send identity the parent can't itself write to
      (inherit-never-widen).
    """
    if parent is None:
        return [dict(e) for e in (child or [])]
    pmap = {e["account"]: e for e in parent if e.get("account")}
    out: list[dict] = []
    for e in child or []:
        pe = pmap.get(e.get("account"))
        if not pe:
            continue  # parent lacks this account → child cannot have it
        # read_write only if BOTH grant it; otherwise the safer read.
        level = (
            "read_write"
            if pe.get("access_level") == "read_write" and e.get("access_level") == "read_write"
            else "read"
        )
        entry = {**e, "access_level": level}
        if entry.get("is_sender_identity") and level != "read_write":
            entry["is_sender_identity"] = False
        out.append(entry)
    return out


@dataclass(slots=True)
class SubagentRun:
    """One subagent execution and its live status."""

    run_id: str
    agent: str
    task: str
    depth: int = 1
    background: bool = False
    # Short display name for logs/UI (model-picked or derived from the task).
    label: str = ""
    # Fan-out bookkeeping: siblings of one spawn_subagents call share a
    # group_id; parent_run_id/children link the run tree so the admin UI can
    # render it and cancel can cascade.
    group_id: str = ""
    parent_run_id: str = ""
    children: list[str] = field(default_factory=list)
    # Live spend/outcome telemetry, updated by the run loop as it goes.
    tokens_used: int = 0
    steps: int = 0
    # "" while running; complete | max_steps | token_budget | truncated | aborted.
    stopped_reason: str = ""
    # Per-run sizing the spawning agent chose, resolved/clamped via resolve_cap
    # before the run starts (so always concrete on a live run; the 0 defaults are
    # only placeholders for direct construction). effort None = inherit caller level.
    max_steps: int = 0
    token_budget: int = 0
    effort: str | None = None
    # LLM override resolved from subagents.allowed_models (#299); "" = inherit.
    provider: str = ""
    model: str = ""
    continuations: int = 0
    messages: list[dict] = field(default_factory=list, repr=False)
    child_state: dict = field(default_factory=dict, repr=False)
    child_agent: object = field(default=None, repr=False)
    owner_state: dict = field(default_factory=dict, repr=False)
    status: str = "running"  # running | partial | done | cancelled | error
    progress: str = ""
    result: str = ""
    error: str = ""
    # Delivery state is independent of the worker's execution status.
    synthesized: bool = False
    delivery_status: str = "pending"  # pending | delivering | delivered | failed | skipped
    delivery_mode: str = ""  # own turn | steered, once the agent has received the results
    last_progress_at: float = field(default_factory=time.monotonic)
    started_at: float = field(default_factory=time.time)
    resumed_at: float = 0.0
    finished_at: float = 0.0
    origin_channel: str = ""
    origin_user_id: str = ""
    origin_chat_id: str = ""
    _task: asyncio.Task | None = field(default=None, repr=False, compare=False)

    @property
    def elapsed(self) -> float:
        return (self.finished_at or time.time()) - self.started_at

    @property
    def elapsed_str(self) -> str:
        secs = int(self.elapsed)
        if secs < 60:
            return f"{secs}s"
        return f"{secs // 60}m {secs % 60}s"


class SubagentRegistry:
    """In-memory registry of subagent runs for list / status / cancel."""

    def __init__(self) -> None:
        self._runs: OrderedDict[str, SubagentRun] = OrderedDict()
        # Per-chat concurrency gate (see slot()): chat key → depth-1 runs
        # currently holding a slot. One Condition for all chats — wakeups are
        # rare and cheap at this scale.
        self._slots: dict[str, int] = {}
        self._slots_cond = asyncio.Condition()

    def register(self, run: SubagentRun) -> None:
        self._runs[run.run_id] = run
        self.trim_finished()

    @contextlib.asynccontextmanager
    async def slot(self, chat_key: str, limit: Callable[[], int]):
        """Acquire a per-chat concurrency slot; queues (never refuses) when the
        chat is at its cap. ``limit`` is read at every acquire so a live config
        change to ``max_concurrent`` applies without a restart. Per-chat, so one
        chat's fan-out never starves another chat's spawn.
        """
        async with self._slots_cond:
            while self._slots.get(chat_key, 0) >= max(1, limit()):
                await self._slots_cond.wait()
            self._slots[chat_key] = self._slots.get(chat_key, 0) + 1
        try:
            yield
        finally:
            async with self._slots_cond:
                n = self._slots.get(chat_key, 1) - 1
                if n <= 0:
                    self._slots.pop(chat_key, None)
                else:
                    self._slots[chat_key] = n
                self._slots_cond.notify_all()

    def slots_in_use(self, chat_key: str) -> int:
        return self._slots.get(chat_key, 0)

    def attach_task(self, run_id: str, task: asyncio.Task) -> None:
        run = self._runs.get(run_id)
        if run:
            run._task = task

    def get(self, run_id: str) -> SubagentRun | None:
        return self._runs.get(run_id)

    def active_count(self) -> int:
        return sum(1 for r in self._runs.values() if r.status == "running")

    def list_runs(self, active_only: bool = False) -> list[SubagentRun]:
        runs = [r for r in self._runs.values() if not active_only or r.status == "running"]
        return sorted(runs, key=lambda r: r.started_at, reverse=True)

    def running_for(self, channel: str, chat_id: str) -> list[SubagentRun]:
        """Still-running background runs spawned from one chat, oldest first.

        Surfaced in the spawning agent's turn preamble so it always knows what is
        pending. (Finished runs are folded into the chat history instead, so the
        agent remembers their results natively rather than as ephemeral status.)
        """
        out = [
            r
            for r in self._runs.values()
            if r.status == "running" and r.origin_channel == channel and r.origin_chat_id == chat_id
        ]
        return sorted(out, key=lambda r: r.started_at)

    def finish(self, run_id: str, status: str, *, result: str = "", error: str = "") -> bool:
        """Move a *running* run to a terminal state. Returns False (a no-op) when
        the run is unknown or already finished, so a terminal state is sticky —
        e.g. a late normal completion cannot overwrite a cancellation."""
        run = self._runs.get(run_id)
        if not run or run.status != "running":
            return False
        if status == "done" and run.progress == "partial":
            status = "partial"
        run.status = status
        run.result = result
        run.error = error
        run.finished_at = time.time()
        self.trim_finished()
        return True

    def list_group(self, group_id: str) -> list[SubagentRun]:
        """All runs of one fan-out group, oldest first."""
        out = [r for r in self._runs.values() if group_id and r.group_id == group_id]
        return sorted(out, key=lambda r: r.started_at)

    def cancel(self, run_id: str) -> bool:
        """Request cancellation of a running subagent, cascading to any children
        it spawned (a ``create_task`` child survives its parent's cancellation,
        so without the walk a cancelled orchestrator would orphan its fan-out).
        Returns False if it is not running (unknown id or already finished)."""
        run = self._runs.get(run_id)
        if not run or run.status != "running":
            return False
        for child_id in list(run.children):
            self.cancel(child_id)
        if run._task and not run._task.done():
            run._task.cancel()
        # The task's CancelledError handler flips status to "cancelled"; set it
        # eagerly too so a sync caller / the next poll sees it immediately.
        run.status = "cancelled"
        run.finished_at = time.time()
        return True

    def trim_finished(self) -> None:
        """Cap finished history while keeping runs that still owe a delivery."""
        finished = [
            rid
            for rid, r in self._runs.items()
            if r.status != "running"
            and not (
                r.background
                and r.status != "cancelled"
                and not r.synthesized
                and r.delivery_status in ("pending", "delivering")
            )
        ]
        excess = len(finished) - _MAX_FINISHED
        for rid in finished[:excess] if excess > 0 else []:
            self._runs.pop(rid, None)


def short_summary(text: str, limit: int = 280) -> str:
    """A one-glance summary of a subagent's result — first non-empty line, capped.

    The preview field of a synchronous spawn; the full result is returned
    alongside it, so nothing is lost.
    """
    for line in (text or "").splitlines():
        line = line.strip()
        if line:
            return line[:limit] + ("…" if len(line) > limit else "")
    return (text or "").strip()[:limit]


def _selfcheck() -> None:
    # ponytail: one runnable check for the scope/account narrowing (#15, #110).
    assert narrow_scope([], ["a"]) == ["a"]  # empty parent = no restriction
    assert narrow_scope(["a", "b"], []) == ["a", "b"]  # empty child inherits
    assert narrow_scope(["a", "b"], ["b", "c"]) == ["b"]  # intersection, never widen
    # Disjoint non-empty scopes must NOT collapse to [] ("all") — that would widen.
    assert narrow_scope(["a"], ["b"]) == ["__nothing__"]

    rw = {"account": "x", "access_level": "read_write", "is_sender_identity": True}
    ro = {"account": "x", "access_level": "read", "is_sender_identity": False}
    # No parent agent (unscoped owner) → child keeps its own bindings.
    assert narrow_accounts(None, [rw]) == [rw]
    # Parent with no access → child gets nothing.
    assert narrow_accounts([], [rw]) == []
    # Parent read-only downgrades the child and strips its send identity.
    got = narrow_accounts([ro], [rw])
    assert got == [{"account": "x", "access_level": "read", "is_sender_identity": False}], got
    # Parent lacks the account entirely → dropped.
    assert narrow_accounts([{"account": "y", "access_level": "read_write"}], [rw]) == []
    # Both read_write → preserved.
    assert narrow_accounts([rw], [rw]) == [rw]

    # Model overrides (#299): nothing asked → inherit, whatever the config says.
    assert resolve_model_override("", "", []) == ("", "", "")
    assert resolve_model_override("", "", ["a:b"]) == ("", "", "")
    # Asked with no allowlist → refused, not raised.
    assert resolve_model_override("", "b", [])[2]
    # Model alone resolves its provider from the list.
    assert resolve_model_override("", "b", ["a:b"]) == ("a", "b", "")
    assert resolve_model_override("a", "b", ["a:b", "c:d"]) == ("a", "b", "")
    assert resolve_model_override("a", "d", ["a:b", "c:d"])[2]  # wrong pairing → refused

    # FanoutBudget: charge-as-you-go, spawns refused only on exhausted pools.
    b = FanoutBudget(tokens_left=100, spawns_left=2)
    assert b.take_spawn() is None and b.spawns_left == 1
    b.charge(60)
    assert b.tokens_left == 40 and not b.exhausted
    assert b.take_spawn() is None and b.spawns_left == 0
    assert b.take_spawn()  # spawn pool exhausted → message, not exception
    b.charge(-5)  # a bogus negative charge never grows the pool back
    b.charge(50)
    assert b.tokens_left == -10 and b.exhausted  # bounded overshoot is fine
    assert FanoutBudget(tokens_left=0, spawns_left=5).take_spawn()  # token pool dry

    # Labels: model-picked wins, else derived from the task, always bounded.
    assert derive_label("pricing", "whatever task") == "pricing"
    assert derive_label("", "Read the six PRs and summarise") == "Read the six PRs"
    assert derive_label("", "", 3) == "task3"
    assert len(derive_label("x" * 99, "")) == 32
    print("subagents.py self-check OK")


if __name__ == "__main__":
    _selfcheck()
