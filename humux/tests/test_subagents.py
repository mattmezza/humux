"""Tests for subagents — scope narrowing, registry, the run primitive, and
scheduled-job wiring (issue #15)."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from anthropic.types import TextBlock, ThinkingBlock, ToolUseBlock

from core.agents import Agent
from core.config import Config
from core.job_store import VALID_TYPES, JobStore
from core.llm import LLMClient, LLMResponse, LLMToolCall, clear_captured
from core.subagents import (
    FILE_HANDOFF_INSTRUCTION,
    SubagentRegistry,
    SubagentRun,
    budget_hint,
    derive_label,
    narrow_scope,
    normalize_effort,
    resolve_cap,
    short_summary,
)
from core.transcript import to_entries

# ---------------------------------------------------------------------------
# narrow_scope — inherit, never widen ([] / None == "all")
# ---------------------------------------------------------------------------


def test_narrow_scope_parent_unrestricted_takes_child() -> None:
    assert narrow_scope([], ["a"]) == ["a"]
    assert narrow_scope(None, ["a", "b"]) == ["a", "b"]


def test_narrow_scope_child_unspecified_inherits_parent() -> None:
    assert narrow_scope(["a", "b"], []) == ["a", "b"]
    assert narrow_scope(["a"], None) == ["a"]


def test_narrow_scope_both_restricted_is_intersection() -> None:
    # The child can never gain a name the parent lacks.
    assert narrow_scope(["a", "b"], ["b", "c"]) == ["b"]
    # Disjoint non-empty scopes stay restrictive: [] would mean "all", so the
    # empty intersection becomes a sentinel that matches nothing.
    assert narrow_scope(["a"], ["b"]) == ["__nothing__"]


def test_narrow_scope_both_empty_stays_all() -> None:
    assert narrow_scope([], []) == []


# ---------------------------------------------------------------------------
# SubagentRegistry
# ---------------------------------------------------------------------------


def _run(run_id: str, status: str = "running") -> SubagentRun:
    return SubagentRun(run_id=run_id, agent="", task="t", status=status)


def test_registry_register_list_and_active_count() -> None:
    reg = SubagentRegistry()
    reg.register(_run("a"))
    reg.register(_run("b"))
    assert reg.active_count() == 2
    assert {r.run_id for r in reg.list_runs()} == {"a", "b"}
    reg.finish("a", "done", result="ok")
    assert reg.active_count() == 1
    assert {r.run_id for r in reg.list_runs(active_only=True)} == {"b"}
    assert reg.get("a").result == "ok"


def test_registry_cancel_only_running() -> None:
    reg = SubagentRegistry()
    reg.register(_run("a"))
    assert reg.cancel("a") is True
    assert reg.get("a").status == "cancelled"
    # already finished / unknown → False
    assert reg.cancel("a") is False
    assert reg.cancel("missing") is False


def test_registry_trims_finished_runs() -> None:
    reg = SubagentRegistry()
    for i in range(60):
        reg.register(_run(f"r{i}"))
        reg.finish(f"r{i}", "done")
    # Only the most recent finished runs are kept (cap 50).
    assert len(reg.list_runs()) == 50


def test_registry_keeps_finished_runs_while_delivery_is_pending() -> None:
    reg = SubagentRegistry()
    pending = SubagentRun(run_id="pending", agent="", task="t", background=True, status="done")
    reg.register(pending)
    for i in range(50):
        reg.register(_run(str(i), "done"))
    assert reg.get(pending.run_id) is pending

    pending.delivery_status = "failed"
    reg.trim_finished()
    assert reg.get(pending.run_id) is None


def test_short_summary_first_nonempty_line_capped() -> None:
    assert short_summary("\n\nhello world\nmore") == "hello world"
    assert short_summary("x" * 400).endswith("…")
    assert len(short_summary("x" * 400)) == 281  # 280 + ellipsis


def test_running_for_filters_by_chat_and_drops_finished() -> None:
    reg = SubagentRegistry()
    here = SubagentRun(run_id="a", agent="", task="t", origin_channel="tg", origin_chat_id="1")
    other = SubagentRun(run_id="b", agent="", task="t", origin_channel="tg", origin_chat_id="2")
    reg.register(here)
    reg.register(other)

    # Running runs appear every turn; the other chat's run is never included.
    assert [r.run_id for r in reg.running_for("tg", "1")] == ["a"]
    assert [r.run_id for r in reg.running_for("tg", "1")] == ["a"]

    # Once finished it drops out of the running list (its result goes to history).
    reg.finish("a", "done", result="answer")
    assert reg.running_for("tg", "1") == []


# ---------------------------------------------------------------------------
# AgentCore.run_subagent — built with a scripted fake LLM (no network)
# ---------------------------------------------------------------------------


class _ScriptedLLM:
    """Returns a fixed sequence of LLMResponses; trivial message builders."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.provider = "deepseek"
        self.thinking_level = ""

    async def generate(self, **_kw) -> LLMResponse:
        if self._responses:
            return self._responses.pop(0)
        return LLMResponse(text="(done)", tool_calls=[])

    def assistant_message(self, response: LLMResponse) -> dict:
        return {"role": "assistant", "content": response.text}

    def tool_result_messages(self, results: list[dict]) -> list[dict]:
        return [{"role": "user", "content": results}]


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from core.agent import AgentCore

    cfg = Config()
    cfg.agent.llm_provider = "deepseek"
    cfg.agent.model = "deepseek-v4-flash"
    cfg.memory.embedding.enabled = False  # keep retrieval lexical (no model load)
    cfg.history.mode = "injection"  # exercises the windowed add_turn/get_messages store
    return AgentCore(cfg)


@pytest.mark.asyncio
async def test_running_subagent_records_messages_and_latest_context_in_sqlite(agent, monkeypatch):
    from core.agent import AgentCore

    origin = ("telegram", "reader", "topic")
    client = agent.llm = LLMClient("anthropic", "test-key")
    monkeypatch.setattr(client, "_record_usage", AsyncMock())
    monkeypatch.setattr(agent, "_execute_tool", AsyncMock(return_value={"finding": "evidence"}))
    entered = asyncio.Event()
    release = asyncio.Event()

    async def generate(**request):
        if len(request["messages"]) == 1:
            return SimpleNamespace(
                content=[
                    ThinkingBlock(type="thinking", thinking="check sources", signature="test"),
                    ToolUseBlock(type="tool_use", id="call1", name="search", input={"q": "source"}),
                ],
                usage=SimpleNamespace(input_tokens=10, output_tokens=5),
                stop_reason="tool_use",
            )
        entered.set()
        await release.wait()
        return SimpleNamespace(
            content=[TextBlock(type="text", text="final answer")],
            usage=SimpleNamespace(input_tokens=25, output_tokens=3),
            stop_reason="end_turn",
        )

    client._client = SimpleNamespace(messages=SimpleNamespace(create=generate))
    task = asyncio.create_task(
        agent.run_subagent(
            task="research sources",
            origin_channel=origin[0],
            origin_user_id=origin[1],
            origin_chat_id=origin[2],
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        restarted = AgentCore(agent.config)
        [stored] = await restarted.history.list_subagent_chats(origin)
        run_id = stored["run_id"]
        assert restarted.subagents.get(run_id) is None
        rows = await restarted.history.subagent_transcript_rows(run_id)
        entries = to_entries(rows)
        assert [entry["kind"] for entry in entries] == [
            "text",
            "reasoning",
            "tool_call",
            "tool_result",
        ]
        assert entries[0]["text"] == "research sources"
        assert entries[2]["name"] == entries[3]["name"] == "search"
        context = await restarted.history.get_subagent_payload(*origin, run_id)
        assert context["messages"][-1]["content"][0]["type"] == "tool_result"
    finally:
        release.set()
        result = await task
        clear_captured()

    assert result["result"] == "final answer"
    after = await restarted.history.subagent_transcript_rows(run_id, after=rows[-1]["id"])
    assert [entry["text"] for entry in to_entries(after)] == ["final answer"]
    context = await restarted.history.get_subagent_payload(*origin, run_id)
    assert context["usage"]["input_tokens"] == 25


@pytest.mark.asyncio
@pytest.mark.parametrize("history_mode", ["injection", "session"])
async def test_new_fences_nested_transcript_from_a_running_background_parent(
    agent, monkeypatch, history_mode
):
    agent.history_mode = history_mode
    origin = ("telegram", "u1", "555")
    entered = asyncio.Event()
    release = asyncio.Event()
    nested = LLMToolCall(id="1", name="spawn_subagent", arguments={"task": "check stock"})
    agent.llm = _ScriptedLLM(
        [
            LLMResponse(text="in stock", tool_calls=[]),
            LLMResponse(text="all good", tool_calls=[]),
        ]
    )
    generate = agent.llm.generate

    async def pause_parent(**request):
        if not entered.is_set():
            entered.set()
            await release.wait()
            return LLMResponse(text="", tool_calls=[nested])
        return await generate(**request)

    monkeypatch.setattr(agent.llm, "generate", pause_parent)
    monkeypatch.setattr(agent, "_maybe_deliver_subagent_batch", AsyncMock())
    result = await agent.run_subagent(
        task="price check",
        origin_channel=origin[0],
        origin_user_id=origin[1],
        origin_chat_id=origin[2],
        background=True,
    )
    parent = agent.subagents.get(result["run_id"])
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert [row["run_id"] for row in await agent.history.list_subagent_chats(origin)] == [
            parent.run_id
        ]
        response = await agent.process("/new", *origin[:2], chat_id=origin[2])
        assert response.text == "Conversation cleared."
    finally:
        release.set()
        await asyncio.wait_for(parent._task, timeout=5)

    [child_id] = parent.children
    assert agent.subagents.get(child_id).result == "in stock"
    assert parent.result == "all good"
    assert await agent.history.list_subagent_chats(origin) == []
    assert await agent.history.subagent_transcript_rows(child_id) == []


@pytest.mark.asyncio
async def test_transcript_write_failures_do_not_strand_fanout_or_lose_provider_results(
    agent, monkeypatch, caplog
):
    client = agent.llm = LLMClient("anthropic", "test-key")
    create = AsyncMock(
        return_value=SimpleNamespace(
            content=[TextBlock(type="text", text="valid provider response")],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
            stop_reason="end_turn",
        )
    )
    client._client = SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setattr(client, "_record_usage", AsyncMock())
    start = agent.history.start_subagent_chat
    error = sqlite3.OperationalError("transcript store unavailable")

    async def start_first_only(run):
        if run.task == "second":
            raise error
        await start(run)

    monkeypatch.setattr(agent.history, "start_subagent_chat", start_first_only)
    append = AsyncMock(side_effect=error)
    persist = AsyncMock(side_effect=error)
    monkeypatch.setattr(agent.history, "append_subagent_messages", append)
    monkeypatch.setattr(agent.history, "save_subagent_payload", persist)
    try:
        result = await agent._tool_spawn_subagents(
            {"tasks": [{"task": "first"}, {"task": "second"}]}, "cli", "u", _fanout_state(agent)
        )
    finally:
        clear_captured()

    assert result["succeeded"] == 2
    assert [run.result for run in agent.subagents.list_runs()] == ["valid provider response"] * 2
    assert agent.subagents.active_count() == 0
    assert create.await_count == append.await_count == 2
    assert persist.await_count == 4  # capture at send time, then backfill usage per response
    assert "Failed to start transcript" in caplog.text
    assert "Failed to record messages" in caplog.text
    assert "Failed to persist inference payload" in caplog.text


@pytest.mark.asyncio
async def test_run_subagent_sync_returns_result(agent) -> None:
    agent.llm = _ScriptedLLM([LLMResponse(text="the answer", tool_calls=[])])
    result = await agent.run_subagent(task="do a thing")
    assert result["ok"] is True
    assert result["result"] == "the answer"
    assert result["summary"] == "the answer"
    run = agent.subagents.get(result["run_id"])
    assert run.status == "done"


@pytest.mark.asyncio
async def test_run_subagent_disabled(agent) -> None:
    agent.config.subagents.enabled = False
    result = await agent.run_subagent(task="x")
    assert "disabled" in result["error"].lower()


@pytest.mark.asyncio
async def test_run_subagent_depth_cap(agent) -> None:
    agent.config.subagents.recursion_depth = 2
    # A caller already at the ceiling cannot spawn.
    result = await agent.run_subagent(task="x", parent_state={"depth": 2})
    assert "recursion depth" in result["error"].lower()


@pytest.mark.asyncio
async def test_run_subagent_unknown_agent(agent) -> None:
    result = await agent.run_subagent(task="x", agent_name="does-not-exist")
    assert "not found" in result["error"].lower()


@pytest.mark.asyncio
async def test_run_subagent_step_budget_stops_loop(agent) -> None:
    agent.config.subagents.max_steps = 1
    # Always asks for a tool → would loop forever without the cap.
    call = LLMToolCall(id="1", name="web_search", arguments={"query": "q"})
    agent.llm = _ScriptedLLM([LLMResponse(text="", tool_calls=[call]) for _ in range(5)])
    result = await agent.run_subagent(task="loop")
    assert result["ok"] is True
    assert "budget" in result["result"].lower()


@pytest.mark.asyncio
async def test_run_subagent_token_budget_stops_loop(agent) -> None:
    agent.config.subagents.token_budget = 100
    agent.config.subagents.max_steps = 100  # ensure the token budget is the limiter
    call = LLMToolCall(id="1", name="web_search", arguments={"query": "q"})
    # Each round reports 80 tokens; cumulative exceeds 100 after the second call.
    agent.llm = _ScriptedLLM(
        [
            LLMResponse(text="", tool_calls=[call], usage={"input_tokens": 80, "output_tokens": 0})
            for _ in range(10)
        ]
    )
    result = await agent.run_subagent(task="loop")
    assert result["ok"] is True
    assert "budget" in result["result"].lower()


@pytest.mark.asyncio
async def test_budget_stop_returns_the_work_done_so_far(agent) -> None:
    """A budget stop lands on a tool_calls response whose text is empty, so the
    findings live only in the run's local messages. The wrap-up round is what
    gets them back to the caller — without it the parent pays for the run and
    receives nothing but the stop marker."""
    agent.config.subagents.max_steps = 1
    call = LLMToolCall(id="1", name="web_search", arguments={"query": "q"})
    agent.llm = _ScriptedLLM(
        [
            LLMResponse(text="", tool_calls=[call]),
            LLMResponse(text="", tool_calls=[call]),
            # The wrap-up round: no tools offered, so the model writes it up.
            LLMResponse(text="found: CHF 599", tool_calls=[]),
        ]
    )
    result = await agent.run_subagent(task="loop")
    assert result["ok"] is True
    assert "found: CHF 599" in result["result"]
    assert "budget" in result["result"].lower()
    assert agent.subagents.get(result["run_id"]).stopped_reason == "max_steps"


# ---------------------------------------------------------------------------
# A finished background batch wakes the AGENT (#315) — no summariser, no
# fabricated assistant turn. It is routed back into the originating
# conversation: a steer if a turn is running there, its own turn if not.
# ---------------------------------------------------------------------------


class _LoopingLLM:
    """Tool-calls ``rounds`` times, then answers. Records every ``messages`` array
    it was asked to generate on, so a test can assert what the model saw."""

    provider = "deepseek"

    def __init__(self, rounds: int = 3, final: str = "done") -> None:
        self.rounds = rounds
        self.final = final
        self.calls = 0
        self.seen: list[list[dict]] = []

    async def generate(self, *, messages, **_kw) -> LLMResponse:
        self.seen.append(list(messages))
        self.calls += 1
        if self.calls <= self.rounds:
            return LLMResponse(
                text="",
                tool_calls=[
                    LLMToolCall(id=f"c{self.calls}", name="web_search", arguments={"q": "x"})
                ],
            )
        return LLMResponse(text=self.final, tool_calls=[])

    def assistant_message(self, response: LLMResponse) -> dict:
        return {"role": "assistant", "content": response.text}

    def tool_result_messages(self, results: list[dict]) -> list[dict]:
        return [{"role": "user", "content": results}]


async def _wait_active(agent, key, task) -> None:
    for _ in range(400):
        await asyncio.sleep(0.001)
        if key in agent._active_turns_map():
            return
    task.cancel()
    pytest.fail("turn never registered an abort Event")


def _finished_run(**kw) -> SubagentRun:
    base = dict(
        run_id="s1",
        agent="",
        task="price check",
        label="pricing",
        background=True,
        origin_channel="telegram",
        origin_user_id="u1",
        origin_chat_id="555",
        status="done",
        stopped_reason="complete",
        result="iPhone 17e 256GB at CHF 599",
    )
    return SubagentRun(**{**base, **kw})


@pytest.mark.asyncio
async def test_landing_batch_runs_its_own_turn_when_idle(agent) -> None:
    """Nothing running for the chat → a fresh turn under the ORIGIN triple. The
    agent sees the raw result, and its own reply is what the user gets — split
    into bubbles like any other turn (#202)."""
    channel = AsyncMock()
    agent.channels["telegram"] = channel
    agent.llm = _ScriptedLLM(
        [
            LLMResponse(text="raw verbose findings: CHF 599 ...", tool_calls=[]),  # the subagent
            LLMResponse(text="Found it.[[split]]Cheapest is CHF 599.", tool_calls=[]),  # the wake
        ]
    )

    result = await agent.run_subagent(
        task="price check",
        origin_channel="telegram",
        origin_user_id="u1",
        origin_chat_id="555",
        background=True,
    )
    run = agent.subagents.get(result["run_id"])
    await run._task

    assert run.status == "done"
    # Chat: the spawn note, then the agent's own reply as two bubbles — never the
    # raw subagent output, and no per-run completion note (only finisher).
    assert _sent(channel) == [
        "🧬 Spawned subagent price check",
        "Found it.",
        "Cheapest is CHF 599.",
    ]
    # History: the batch is a user-role message and the agent's reply is the
    # assistant turn — written by the normal turn path, not fabricated.
    turns = await agent.history.get_messages("telegram", "u1", "555")
    roles = [t["role"] for t in turns]
    assert roles[0] == "user" and set(roles[1:]) == {"assistant"}
    assert "<subagent_results>" in str(turns[0]["content"])
    assert "raw verbose findings" in str(turns[0]["content"])
    assert "Cheapest is CHF 599." in str(turns[-1]["content"])


@pytest.mark.asyncio
async def test_landing_batch_steers_a_running_turn(agent) -> None:
    """A turn is already running for the chat → the batch is injected into THAT
    turn, framed as returning delegation and never as a user follow-up."""
    channel = AsyncMock()
    agent.channels["telegram"] = channel
    agent.llm = _LoopingLLM(rounds=3)

    async def fake_tool(call, channel_, user_id, request_state):
        await asyncio.sleep(0.002)  # pace the rounds so the batch lands mid-loop
        return {"ok": True}

    agent._execute_tool = fake_tool
    key = ("telegram", "u1", "555")
    turn = asyncio.create_task(agent.process("look into pricing", "telegram", "u1", chat_id="555"))
    await _wait_active(agent, key, turn)

    # Runs as a task: process() deposits the steer, then queues on the chat lock
    # the running turn holds — exactly like a user's mid-turn follow-up.
    wake = asyncio.create_task(
        agent._wake_on_subagent_batch("telegram", "u1", "555", [_finished_run()])
    )
    assert (await asyncio.wait_for(turn, timeout=2)).text == "done"
    await asyncio.wait_for(wake, timeout=2)

    flat = "".join(str(m.get("content")) for seen in agent.llm.seen for m in seen)
    assert "<subagent_results>" in flat
    assert "iPhone 17e 256GB at CHF 599" in flat
    # The agent's own delegation returning is NOT an instruction from the owner.
    assert "<steering_message>" not in flat
    assert "A follow-up arrived" not in flat
    # Consumed by the running turn → the wake sends nothing of its own.
    assert _sent(channel) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("history_mode", ["injection", "session"])
async def test_batch_retries_a_provider_failure_once(agent, monkeypatch, history_mode) -> None:
    from openai import APIConnectionError

    monkeypatch.setattr("core.agent._SUBAGENT_BATCH_RETRY_SECONDS", 0)
    agent.history_mode = history_mode
    channel = agent.channels["telegram"] = AsyncMock()
    agent.llm = _ScriptedLLM([])
    agent.llm.generate = AsyncMock(
        side_effect=[APIConnectionError(request=None), LLMResponse(text="Recovered", tool_calls=[])]
    )
    run = _finished_run()
    agent.subagents.register(run)

    await agent._maybe_deliver_subagent_batch(run)

    assert agent.llm.generate.await_count == 2
    assert _sent(channel) == ["Recovered"]
    assert run.synthesized and run.delivery_status == "delivered"
    assert run.delivery_mode == "own turn"
    rows = await agent.history.transcript_rows("telegram", "u1", "555")
    assert sum("<subagent_results>" in str(row["payload"]) for row in rows) == 1


@pytest.mark.asyncio
async def test_failed_wake_notifies_chat_and_records_terminal_failure(agent, monkeypatch, caplog):
    monkeypatch.setattr("core.agent._SUBAGENT_BATCH_RETRY_SECONDS", 0)
    channel = agent.channels["telegram"] = AsyncMock()
    process = AsyncMock(side_effect=RuntimeError("history unavailable"))
    monkeypatch.setattr(agent, "process", process)
    run = _finished_run()
    agent.subagents.register(run)

    await agent._maybe_deliver_subagent_batch(run)
    await agent._maybe_deliver_subagent_batch(run)

    assert process.await_count == 2
    assert run.delivery_status == "failed" and not run.synthesized
    assert len(_sent(channel)) == 1 and "delivery failed" in _sent(channel)[0]
    records = [m for m in caplog.messages if m.startswith("Subagent batch delivery")]
    assert len(records) == 1
    assert "runs=['s1'] channel='telegram' chat='555'" in records[0]
    assert "status=failed mode=none messages_sent=1" in records[0]


@pytest.mark.asyncio
async def test_batch_retries_only_unsent_bubbles_and_claims_before_sending(agent, monkeypatch):
    monkeypatch.setattr("core.agent._SUBAGENT_BATCH_RETRY_SECONDS", 0)
    run = _finished_run()
    agent.subagents.register(run)
    agent.llm = _ScriptedLLM([LLMResponse(text="first[[split]]second", tool_calls=[])])
    channel = agent.channels["telegram"] = AsyncMock()
    first_send = asyncio.Event()
    release = asyncio.Event()

    async def send(chat_id, text):
        if text == "first":
            first_send.set()
            await release.wait()
        elif channel.send.await_count == 2:
            raise RuntimeError("send timed out")

    channel.send.side_effect = send
    delivery = asyncio.create_task(agent._maybe_deliver_subagent_batch(run))
    await asyncio.wait_for(first_send.wait(), 2)
    assert run.delivery_status == "delivering" and not run.synthesized
    await agent._maybe_deliver_subagent_batch(run)
    release.set()
    await asyncio.wait_for(delivery, 2)

    assert _sent(channel) == ["first", "second", "second"]
    assert run.synthesized and run.delivery_status == "delivered"


@pytest.mark.asyncio
@pytest.mark.parametrize("channel,chat_id", [("system", "job"), ("telegram", "")])
async def test_batch_records_missing_origin(agent, caplog, channel, chat_id):
    caplog.set_level("INFO", logger="core.agent")
    run = _finished_run(origin_channel=channel, origin_chat_id=chat_id)
    agent.subagents.register(run)

    await agent._maybe_deliver_subagent_batch(run)

    assert run.delivery_status == "skipped" and not run.synthesized
    assert "status=skipped reason=no_originating_chat" in caplog.text


@pytest.mark.asyncio
async def test_batch_records_unavailable_channel_after_turn(agent, monkeypatch, caplog):
    monkeypatch.setattr("core.agent._SUBAGENT_BATCH_RETRY_SECONDS", 0)
    agent.llm = _ScriptedLLM([LLMResponse(text="generated reply", tool_calls=[])])
    run = _finished_run()
    agent.subagents.register(run)

    await agent._maybe_deliver_subagent_batch(run)

    assert run.delivery_status == "failed" and not run.synthesized
    assert run.delivery_mode == "own turn"
    assert "messages_sent=0" in caplog.text and "Originating channel is unavailable" in caplog.text
    assert len(await agent.history.transcript_rows("telegram", "u1", "555")) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("history_mode", ["injection", "session"])
@pytest.mark.parametrize("reply", ["Unrelated reply", ""])
async def test_steered_batch_is_visible_even_if_model_ignores_it(agent, history_mode, reply):
    agent.history_mode = history_mode
    agent.llm = _LoopingLLM(rounds=1, final=reply)
    channel = agent.channels["telegram"] = AsyncMock()
    tool_started = asyncio.Event()
    tool_release = asyncio.Event()

    async def fake_tool(*args):
        tool_started.set()
        await tool_release.wait()
        return {"ok": True}

    agent._execute_tool = fake_tool
    key = ("telegram", "u1", "555")
    turn = asyncio.create_task(agent.process("look into pricing", *key[:2], chat_id=key[2]))
    await asyncio.wait_for(tool_started.wait(), 2)
    run = _finished_run()
    agent.subagents.register(run)
    wake = asyncio.create_task(agent._maybe_deliver_subagent_batch(run))
    await asyncio.sleep(0)  # enqueue the steer before the tool returns
    tool_release.set()
    response = await asyncio.wait_for(turn, 2)
    await asyncio.wait_for(wake, 2)

    rows = await agent.history.transcript_rows(*key)
    assert sum(run.result in str(row["payload"]) for row in rows) == 1
    assert agent.llm.calls == 2
    assert run.synthesized and run.delivery_mode == "steered"
    receipt = "Delegated work finished (pricing). Results are in this chat’s context."
    if reply:
        assert response.text == reply
        assert [m.text for m in response.delivery_messages] == [reply, receipt]
        assert _sent(channel) == []
    else:
        assert not response.text and _sent(channel) == [receipt]


@pytest.mark.asyncio
async def test_batch_timer_releases_finished_results_without_a_sibling_finisher(agent, monkeypatch):
    monkeypatch.setattr("core.agent._SUBAGENT_BATCH_STALL_SECONDS", 0.25)
    channel = agent.channels["telegram"] = AsyncMock()
    agent.llm = _ScriptedLLM([LLMResponse(text="first reply", tool_calls=[])])
    finished = _finished_run()
    sibling = _finished_run(run_id="s2", status="running")
    agent.subagents.register(finished)
    agent.subagents.register(sibling)

    await agent._maybe_deliver_subagent_batch(finished)
    assert not finished.synthesized and _sent(channel) == []
    async with asyncio.timeout(2):
        while not finished.synthesized:
            await asyncio.sleep(0.01)

    assert sibling.status == "running"
    assert _sent(channel) == ["first reply"]
    agent.subagents.finish(sibling.run_id, "done", result="late findings")
    await agent._maybe_deliver_subagent_batch(sibling)
    assert sibling.synthesized
    rows = await agent.history.transcript_rows("telegram", "u1", "555")
    assert sum(finished.result in str(row["payload"]) for row in rows) == 1
    assert sum("late findings" in str(row["payload"]) for row in rows) == 1


@pytest.mark.asyncio
async def test_fanout_produces_exactly_one_wake(agent, monkeypatch) -> None:
    calls: list[list[str]] = []

    async def fake_wake(channel, user_id, chat_id, batch):
        calls.append([r.run_id for r in batch])

    monkeypatch.setattr(agent, "_wake_on_subagent_batch", fake_wake)

    common = dict(background=True, origin_channel="telegram", origin_chat_id="c")
    r1 = SubagentRun(run_id="s1", agent="", task="a", origin_user_id="u", **common)
    r2 = SubagentRun(run_id="s2", agent="", task="b", origin_user_id="u", **common)
    agent.subagents.register(r1)
    agent.subagents.register(r2)

    # First finishes → the other is still running → barrier holds, no wake-up.
    agent.subagents.finish("s1", "done", result="x")
    await agent._maybe_deliver_subagent_batch(r1)
    assert calls == []

    # Last finishes → barrier releases → ONE wake-up over the whole batch.
    agent.subagents.finish("s2", "done", result="y")
    await agent._maybe_deliver_subagent_batch(r2)
    assert len(calls) == 1
    assert sorted(calls[0]) == ["s1", "s2"]
    assert r1.synthesized and r2.synthesized


@pytest.mark.asyncio
async def test_midbatch_background_finisher_posts_a_note(agent, monkeypatch) -> None:
    """While siblings are still running, a background finisher notes its
    completion; the LAST finisher stays silent — the agent's reply follows."""
    channel = AsyncMock()
    agent.channels["telegram"] = channel

    async def fake_wake(channel_, user_id, chat_id, batch):
        raise AssertionError("the barrier must hold while a sibling is running")

    monkeypatch.setattr(agent, "_wake_on_subagent_batch", fake_wake)
    # A second background run for the same chat is still "running", so the
    # first finisher is mid-batch.
    agent.subagents.register(
        SubagentRun(
            run_id="sub_pending",
            agent="",
            task="slow sibling",
            background=True,
            origin_channel="telegram",
            origin_chat_id="555",
        )
    )
    agent.llm = _ScriptedLLM([LLMResponse(text="findings", tool_calls=[])])
    result = await agent.run_subagent(
        task="quick check",
        origin_channel="telegram",
        origin_user_id="u1",
        origin_chat_id="555",
        background=True,
    )
    run = agent.subagents.get(result["run_id"])
    await run._task

    notes = [t for t in _sent(channel) if t.startswith("✅ Subagent")]
    assert len(notes) == 1 and run.label in notes[0]


@pytest.mark.asyncio
async def test_cancelling_a_sibling_releases_a_deferred_reply(agent, monkeypatch) -> None:
    """Regression: a done run that deferred to a still-running sibling must not be
    orphaned when the user cancels that sibling (the lost-reply blocker)."""
    import asyncio

    calls: list[list[str]] = []

    async def fake_wake(channel, user_id, chat_id, batch):
        calls.append(sorted(r.run_id for r in batch))

    monkeypatch.setattr(agent, "_wake_on_subagent_batch", fake_wake)

    gate = asyncio.Event()

    async def fake_loop(task, agent, state, run):
        if task == "B-task":
            await gate.wait()  # block so this run is "still running" when A finishes
            return "B done"
        return "A done"

    monkeypatch.setattr(agent, "_run_subagent_loop", fake_loop)

    origin = dict(origin_channel="telegram", origin_user_id="u", origin_chat_id="c")
    b_res = await agent.run_subagent(task="B-task", background=True, **origin)
    a_res = await agent.run_subagent(task="A-task", background=True, **origin)

    # A completes but B is still running → A defers (not delivered, not lost).
    await agent.subagents.get(a_res["run_id"])._task
    assert calls == []
    assert agent.subagents.get(a_res["run_id"]).synthesized is False

    # User cancels B → its cancel path must release A's deferred reply.
    agent.subagents.cancel(b_res["run_id"])
    with pytest.raises(asyncio.CancelledError):
        await agent.subagents.get(b_res["run_id"])._task

    # A's reply was delivered (not lost), and only A — B was cancelled.
    assert calls == [[a_res["run_id"]]]
    assert agent.subagents.get(a_res["run_id"]).synthesized is True


def test_batch_message_states_failures_and_thin_results(agent) -> None:
    text = agent._subagent_batch_message(
        [
            _finished_run(),
            _finished_run(run_id="s2", label="deep-dive", stopped_reason="max_steps"),
            _finished_run(
                run_id="s3",
                label="legal-check",
                status="error",
                result="",
                error="max_steps exhausted",
            ),
        ]
    )
    assert text.startswith("<subagent_results>") and text.endswith("</subagent_results>")
    assert "- [pricing] status=done" in text
    # A complete run says nothing about why it stopped; a thin one does.
    assert "stopped: complete" not in text
    assert "- [deep-dive] status=done, stopped: max_steps" in text
    assert "- [legal-check] status=error: max_steps exhausted" in text


def test_oversized_result_is_clipped_with_the_run_id(agent) -> None:
    from core.agent import _SUBAGENT_RESULT_MAX_CHARS

    # Sized off the constant, so raising the ceiling can't quietly stop this
    # from testing the clip at all.
    oversized = "x" * (_SUBAGENT_RESULT_MAX_CHARS * 2)
    text = agent._subagent_batch_message([_finished_run(result=oversized)])
    assert len(text) < _SUBAGENT_RESULT_MAX_CHARS + 500
    assert "full result of run s1 is on /subagents" in text


def test_mixed_drain_frames_each_kind_under_its_own_wrapper(agent) -> None:
    msg = agent._steer_message(
        [
            {"text": "actually use the calendar API", "kind": "user"},
            {"text": "<subagent_results>\nCHF 599\n</subagent_results>", "kind": "subagent"},
        ]
    )
    body = msg["content"]
    assert "<steering_message>\nactually use the calendar API\n</steering_message>" in body
    assert "<subagent_results>\nCHF 599\n</subagent_results>" in body
    # The batch sits outside the follow-up wrapper — it is not what the owner said.
    assert body.index("</steering_message>") < body.index("<subagent_results>")


@pytest.mark.asyncio
async def test_woken_turn_may_not_spawn_more_background_work(agent) -> None:
    """The wake-loop guard: a turn that exists because a batch landed cannot start
    another batch. Structural, not a threshold — synchronous spawns still run."""
    woken = agent._new_request_state(None, woken_by_subagent=True)
    for params in ({"task": "t", "background": True},):
        out = await agent._tool_spawn_subagent(params, "telegram", "u1", woken)
        assert "background=false" in out["error"]
    out = await agent._tool_spawn_subagents(
        {"tasks": [{"task": "a"}, {"task": "b"}], "background": True}, "telegram", "u1", woken
    )
    assert "background=false" in out["error"]

    # Synchronous delegation is untouched — it returns inside the turn and cannot
    # chain into another wake-up.
    agent.llm = _ScriptedLLM([LLMResponse(text="sync answer", tool_calls=[])])
    ok = await agent._tool_spawn_subagent({"task": "t"}, "telegram", "u1", woken)
    assert ok["ok"] is True and ok["result"] == "sync answer"

    # And an ordinary turn may still spawn background work.
    normal = agent._new_request_state(None)
    assert normal["woken_by_subagent"] is False


def test_summariser_is_gone() -> None:
    """#315 deleted the cheap-model batch summariser and its config knob."""
    import core.subagents as sub
    from core.config import Config

    assert not hasattr(Config(), "subagent_summary")
    for name in ("summarize_batch", "fallback_summary", "_parse_summary", "_SUMMARY_PROMPT"):
        assert not hasattr(sub, name), name


@pytest.mark.asyncio
async def test_run_subagent_background_respects_concurrency(agent) -> None:
    """Background refuses (never queues) when the *chat* is at its slot cap —
    the gate counts runs actually executing, not merely registered."""
    agent.config.subagents.max_concurrent = 1
    chat_key = agent._subagent_chat_key("telegram", "c1")
    async with agent.subagents.slot(chat_key, lambda: 1):
        assert agent.subagents.slots_in_use(chat_key) == 1
        result = await agent.run_subagent(
            task="x",
            background=True,
            origin_channel="telegram",
            origin_chat_id="c1",
        )
    assert "error" in result
    assert "max 1" in result["error"].lower()
    # Another chat is unaffected by this chat's cap.
    assert agent.subagents.slots_in_use(agent._subagent_chat_key("telegram", "other")) == 0


@pytest.mark.asyncio
async def test_spawn_subagent_not_deduplicated_in_turn(agent) -> None:
    """Two identical spawns in one turn must both run (each is a distinct run)."""
    from core.llm import LLMToolCall

    agent.llm = _ScriptedLLM(
        [LLMResponse(text="a", tool_calls=[]), LLMResponse(text="b", tool_calls=[])]
    )
    state = agent._new_request_state(
        None, origin={"channel": "system", "user_id": "u", "chat_id": ""}
    )
    call = LLMToolCall(id="x", name="spawn_subagent", arguments={"task": "same task"})
    r1 = await agent._execute_tool(call, "system", "u", state)
    r2 = await agent._execute_tool(call, "system", "u", state)
    assert r1.get("ok") is True
    assert r2.get("ok") is True
    assert r1["run_id"] != r2["run_id"]


def test_finish_does_not_overwrite_terminal_state() -> None:
    """A late normal completion cannot un-cancel a run."""
    reg = SubagentRegistry()
    reg.register(_run("a"))
    assert reg.cancel("a") is True
    assert reg.finish("a", "done", result="late") is False  # no-op
    assert reg.get("a").status == "cancelled"
    assert reg.get("a").result == ""


def test_narrow_agent_keeps_the_trust_list(agent) -> None:
    # The delegation trust list is a per-identity grant: an anonymous child runs
    # AS the caller and must keep the caller's team — dropping it would let the
    # child escape into the legacy any-agent regime.
    parent = Agent(name="boss", tools=["a"], spawnable_agents=["qa"])
    child = agent._narrow_agent(parent, {"agent_obj": parent})
    assert child.spawnable_agents == ["qa"]


def test_narrow_agent_intersects_scopes(agent) -> None:
    parent = Agent(name="p", skills=["s1", "s2"], tools=["a", "b"], secrets=["x"])
    requested = Agent(name="child", skills=[], tools=["b", "c"], secrets=["y"])
    child = agent._narrow_agent(requested, {"agent_obj": parent})
    assert child.name == "child"
    assert child.skills == ["s1", "s2"]  # child unspecified → inherits parent
    assert child.tools == ["b"]  # intersection, never 'c'
    # 'y' not in parent's ['x'] → restrictive sentinel, never [] (= all)
    assert child.secrets == ["__nothing__"]


def test_subagent_status_note_lists_only_running_runs(agent) -> None:
    agent.subagents.register(
        SubagentRun(
            run_id="r1",
            agent="coding-helper",
            task="t",
            origin_channel="cli",
            origin_chat_id="cli:s1",
            progress="step 2",
        )
    )
    note = agent._subagent_status_note("cli", "cli:s1")
    assert "r1" in note and "running" in note and "step 2" in note
    # Scoped to the chat: a different chat sees nothing.
    assert agent._subagent_status_note("cli", "other-chat") == ""

    # Once finished it leaves the preamble (the agent synthesises a reply instead).
    agent.subagents.finish("r1", "done", result="the iPhone 17e is CHF 599")
    assert agent._subagent_status_note("cli", "cli:s1") == ""


# ---------------------------------------------------------------------------
# Scheduled subagent jobs
# ---------------------------------------------------------------------------


def test_disabled_drops_spawn_subagent_from_llm_tools() -> None:
    from core.agent import TOOLS, apply_feature_gates

    def names(ts):
        return {t["name"] for t in ts}

    base = dict(secrets_available=True)
    assert "spawn_subagent" in names(apply_feature_gates(TOOLS, **base, subagents_enabled=True))
    assert "spawn_subagent" not in names(
        apply_feature_gates(TOOLS, **base, subagents_enabled=False)
    )


def test_disabled_hides_spawn_subagent_from_agent_scope() -> None:
    from api.admin import GATEABLE_TOOLS, gateable_tools_for

    assert "spawn_subagent" in gateable_tools_for()
    assert set(gateable_tools_for()) == set(GATEABLE_TOOLS)
    assert "spawn_subagent" not in gateable_tools_for(subagents_enabled=False)


def test_subagent_is_valid_job_type() -> None:
    assert "subagent" in VALID_TYPES


@pytest.mark.asyncio
async def test_job_store_persists_agent(tmp_path) -> None:
    store = JobStore(db_path=str(tmp_path / "jobs.db"))
    job = await store.upsert_job(
        "j1", type="subagent", schedule="cron", cron="0 9 * * *", task="brief", agent="analyst"
    )
    assert job["type"] == "subagent"
    assert job["agent"] == "analyst"
    fetched = await store.get_job("j1")
    assert fetched["agent"] == "analyst"


@pytest.mark.asyncio
async def test_job_store_migrates_agent_column(tmp_path) -> None:
    """A DB created before the agent column gains it on next open."""
    import sqlite3

    db_path = str(tmp_path / "old.db")
    with sqlite3.connect(db_path) as db:
        db.execute(
            "CREATE TABLE jobs (id TEXT PRIMARY KEY, type TEXT, schedule TEXT, cron TEXT, "
            "run_at TEXT, task TEXT, channel TEXT, status TEXT, created_by TEXT, "
            "description TEXT, created_at TEXT, updated_at TEXT)"
        )
        db.execute("INSERT INTO jobs (id, type) VALUES ('legacy', 'agent')")
        db.commit()

    store = JobStore(db_path=db_path)
    job = await store.upsert_job("new", type="subagent", agent="coach")
    assert job["agent"] == "coach"
    legacy = await store.get_job("legacy")
    assert legacy["agent"] == ""  # backfilled default


@pytest.mark.asyncio
async def test_run_subagent_task_delivers_to_owner() -> None:
    from core.scheduler import run_subagent_task, set_agent_context

    channel = AsyncMock()
    channel.config = SimpleNamespace(allowed_user_ids=[7])
    agent = SimpleNamespace(
        channels={"telegram": channel},
        run_subagent=AsyncMock(return_value={"ok": True, "result": "scheduled out"}),
        config=SimpleNamespace(),
        job_store=None,
    )
    set_agent_context(agent)

    await run_subagent_task(agent_name="analyst", task="weekly review", channel="telegram")

    agent.run_subagent.assert_awaited_once()
    channel.send.assert_awaited_once_with(7, "scheduled out")


# ---------------------------------------------------------------------------
# Caller-sized runs: max_steps / token_budget / thinking_effort + file handoff
# ---------------------------------------------------------------------------


def test_resolve_cap_defaults_clamps_and_coerces() -> None:
    assert resolve_cap(None, 12) == 12  # caller didn't choose → configured ceiling
    assert resolve_cap(3, 12) == 3  # honoured below the ceiling
    assert resolve_cap(999, 12) == 12  # config is a ceiling, never exceeded
    assert resolve_cap(0, 12, floor=1) == 1  # floored
    assert resolve_cap("nope", 12) == 12  # garbage degrades to the ceiling
    assert resolve_cap("4", 12) == 4  # numeric string coerces
    assert resolve_cap(float("inf"), 12) == 12  # int(inf) overflows → ceiling, no crash


def test_normalize_effort_maps_and_inherits() -> None:
    assert normalize_effort(None) is None  # inherit the caller's level
    assert normalize_effort("") is None
    assert normalize_effort("off") == ""  # reasoning off
    assert normalize_effort("HIGH") == "high"  # case-insensitive
    assert normalize_effort("medium") == "medium"
    assert normalize_effort("bogus") is None  # unknown → safe inherit default


class _RecordingLLM(_ScriptedLLM):
    """A scripted LLM that also records the system prompt of each call."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        super().__init__(responses)
        self.systems: list[str] = []

    async def generate(self, *, system: str = "", **_kw) -> LLMResponse:
        self.systems.append(system)
        return await super().generate()


@pytest.mark.asyncio
async def test_subagent_system_prompt_carries_file_handoff(agent) -> None:
    rec = _RecordingLLM([LLMResponse(text="done", tool_calls=[])])
    agent.llm = rec
    await agent.run_subagent(task="x")
    assert any(FILE_HANDOFF_INSTRUCTION in s for s in rec.systems)


@pytest.mark.asyncio
async def test_run_subagent_caller_max_steps_is_the_limiter(agent) -> None:
    agent.config.subagents.max_steps = 100  # high config ceiling …
    call = LLMToolCall(id="1", name="web_search", arguments={"query": "q"})
    agent.llm = _ScriptedLLM([LLMResponse(text="", tool_calls=[call]) for _ in range(10)])
    result = await agent.run_subagent(task="loop", max_steps=1)  # … caller wants just 1
    assert result["ok"] is True
    assert "budget" in result["result"].lower()
    assert agent.subagents.get(result["run_id"]).max_steps == 1


@pytest.mark.asyncio
async def test_run_subagent_clamps_caps_to_config_ceiling(agent) -> None:
    agent.config.subagents.max_steps = 5
    agent.config.subagents.token_budget = 9000
    agent.llm = _ScriptedLLM([LLMResponse(text="done", tool_calls=[])])
    result = await agent.run_subagent(task="x", max_steps=999, token_budget=10**9)
    run = agent.subagents.get(result["run_id"])
    assert run.max_steps == 5
    assert run.token_budget == 9000


@pytest.mark.asyncio
async def test_run_subagent_effort_inherits_by_default(agent, monkeypatch) -> None:
    agent.llm = _ScriptedLLM([LLMResponse(text="ok", tool_calls=[])])
    monkeypatch.setattr(
        agent, "_background_llm", lambda *a, **k: pytest.fail("should not clone when inheriting")
    )
    result = await agent.run_subagent(task="x")  # no thinking_effort
    assert result["ok"] is True
    assert agent.subagents.get(result["run_id"]).effort is None


@pytest.mark.asyncio
async def test_run_subagent_effort_uses_scoped_client(agent, monkeypatch) -> None:
    # The effort-scoped client is a clone: the run generates with the overridden
    # thinking level while the main client stays untouched.
    captured: dict = {}

    class _Recording(_ScriptedLLM):
        thinking_level = ""

        async def generate(self, **kw) -> LLMResponse:
            captured["level"] = self.thinking_level
            return await super().generate(**kw)

    agent.llm = _Recording([LLMResponse(text="ok", tool_calls=[])])
    result = await agent.run_subagent(task="x", thinking_effort="high")
    assert result["ok"] is True
    assert captured["level"] == "high"
    assert agent.llm.thinking_level == ""  # main client untouched
    assert agent.subagents.get(result["run_id"]).effort == "high"


# ---------------------------------------------------------------------------
# Per-spawn model/provider override, gated by subagents.allowed_models (#299)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_subagent_model_override(agent, monkeypatch) -> None:
    agent.config.subagents.allowed_models = ["anthropic:claude-sonnet-4-5"]
    agent.llm = _ScriptedLLM([LLMResponse(text="ok", tool_calls=[])])
    built: dict = {}

    def _fake_background_llm(provider, thinking_level=""):
        built["provider"] = provider
        return agent.llm

    monkeypatch.setattr(agent, "_background_llm", _fake_background_llm)

    # Allowed: the model alone resolves its provider off the allowlist.
    result = await agent.run_subagent(task="x", model="claude-sonnet-4-5")
    assert result["ok"] is True
    assert built["provider"] == "anthropic"
    run = agent.subagents.get(result["run_id"])
    assert (run.provider, run.model) == ("anthropic", "claude-sonnet-4-5")

    # Not on the list: refused with a readable error, no run started.
    built.clear()
    refused = await agent.run_subagent(task="x", model="gpt-9")
    assert "not allowed" in refused["error"]
    assert "anthropic:claude-sonnet-4-5" in refused["error"]
    assert built == {}

    # Omitted: inherits the caller's client exactly as before (#299 back-compat).
    result = await agent.run_subagent(task="x")
    assert result["ok"] is True
    assert built == {}
    run = agent.subagents.get(result["run_id"])
    assert (run.provider, run.model) == ("", "")


@pytest.mark.asyncio
async def test_run_subagent_model_override_needs_an_allowlist(agent) -> None:
    agent.llm = _ScriptedLLM([LLMResponse(text="ok", tool_calls=[])])
    refused = await agent.run_subagent(task="x", model="anything")  # allowed_models empty
    assert "not enabled" in refused["error"]


def test_budget_hint_names_the_ceilings_or_says_nothing() -> None:
    hint = budget_hint(500, 300_000)
    assert "500 steps" in hint and "300,000 tokens" in hint
    # No caps configured — nothing honest to advertise, so say nothing.
    assert budget_hint(0, 300_000) == ""
    assert budget_hint(500, 0) == ""


def test_spawn_subagent_description_states_the_config_ceilings(agent) -> None:
    """A model told to 'size the run' with no ceiling in view has to invent a
    number, and the only calibration it has is the skill's table — which stops
    at review-shaped work. An end-to-end delivery then gets capped at roughly
    twice that and stops mid-branch. The ceiling is one config read away."""
    agent.config.subagents.max_steps = 500
    agent.config.subagents.token_budget = 300_000
    spawn = next(t for t in agent._tools_for_turn(None) if t["name"] == "spawn_subagent")
    assert "500 steps" in spawn["description"]
    assert "300,000 tokens" in spawn["description"]

    # Another deployment advertises its own numbers, not the defaults.
    agent.config.subagents.max_steps = 40
    spawn = next(t for t in agent._tools_for_turn(None) if t["name"] == "spawn_subagent")
    assert "40 steps" in spawn["description"]
    assert "500 steps" not in spawn["description"]

    # The shared module-level schema is untouched by the per-turn copy.
    from core.agent import TOOLS

    shared = next(t for t in TOOLS if t["name"] == "spawn_subagent")
    assert "40 steps" not in shared["description"]


def test_spawn_subagent_description_names_allowed_models(agent) -> None:
    agent.config.subagents.allowed_models = ["deepseek:deepseek-v4-flash"]
    spawn = next(t for t in agent._tools_for_turn(None) if t["name"] == "spawn_subagent")
    assert "deepseek:deepseek-v4-flash" in spawn["description"]
    # The shared module-level schema is untouched by the per-turn copy.
    agent.config.subagents.allowed_models = []
    spawn = next(t for t in agent._tools_for_turn(None) if t["name"] == "spawn_subagent")
    assert "deepseek:deepseek-v4-flash" not in spawn["description"]


# ---------------------------------------------------------------------------
# Agent roster — let the agent pick a specialist, selection stays user-led
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agents_roster_lists_name_and_role(agent, monkeypatch) -> None:
    agents = [
        Agent(name="coding-helper", role="Writes and reviews code"),
        Agent(name="writing-editor", role="Edits prose\nsecond line ignored"),
    ]
    monkeypatch.setattr(agent.agents, "list_agents", AsyncMock(return_value=agents))
    block = await agent._agents_roster_block(None)
    assert "<agents>" in block
    assert "- coding-helper — Writes and reviews code" in block
    assert "- writing-editor — Edits prose" in block  # only the first role line
    assert "second line ignored" not in block


@pytest.mark.asyncio
async def test_agents_roster_marks_current_and_gates(agent, monkeypatch) -> None:
    agents = [Agent(name="me", role="r1"), Agent(name="other", role="r2")]
    monkeypatch.setattr(agent.agents, "list_agents", AsyncMock(return_value=agents))
    block = await agent._agents_roster_block(Agent(name="me", role="r1"))
    assert "- me (you) — r1" in block
    # an agent whose tool scope excludes spawn_subagent gets no roster
    scoped = Agent(name="me", tools=["web_search"])
    assert await agent._agents_roster_block(scoped) == ""
    # nor when subagents are disabled
    agent.config.subagents.enabled = False
    assert await agent._agents_roster_block(None) == ""


@pytest.mark.asyncio
async def test_agents_roster_only_offered_on_main_turn(agent, monkeypatch) -> None:
    monkeypatch.setattr(
        agent.agents,
        "list_agents",
        AsyncMock(return_value=[Agent(name="coding-helper", role="code")]),
    )
    # subagent preamble (offer_agents defaults False) → no roster leaks in
    assert "<agents>" not in await agent._turn_preamble(None, query="x")
    # main turn opts in
    assert "<agents>" in await agent._turn_preamble(None, query="x", offer_agents=True)


@pytest.mark.asyncio
async def test_run_subagent_unknown_agent_lists_available(agent, monkeypatch) -> None:
    monkeypatch.setattr(
        agent.agents,
        "list_agents",
        AsyncMock(return_value=[Agent(name="coding-helper"), Agent(name="analyst")]),
    )
    result = await agent.run_subagent(task="x", agent_name="nope")
    assert "not found" in result["error"].lower()
    assert "coding-helper" in result["error"] and "analyst" in result["error"]


# ---------------------------------------------------------------------------
# Fan-out — spawn_subagents: concurrency, per-chat cap, budgets, abort
# ---------------------------------------------------------------------------


def _fanout_state(agent, channel: str = "cli", user: str = "u", chat: str = "c1", depth: int = 0):
    """A request_state shaped like a live turn's, so the fan-out finds its origin."""
    return agent._new_request_state(
        None,
        depth=depth,
        origin={"channel": channel, "user_id": user, "chat_id": chat},
    )


def _install_overlap_loop(agent, monkeypatch, delay: float = 0.02, per_task: dict | None = None):
    """Replace the subagent's inner loop with a sleeper that records peak overlap.

    Patched *inside* the per-chat slot gate (``_run_subagent_loop`` still runs),
    so the peak concurrent count is exactly what the gate allowed.
    """
    tracker = {"active": 0, "peak": 0, "finished": []}

    async def fake_inner(task, child_agent, child_state, run):
        tracker["active"] += 1
        tracker["peak"] = max(tracker["peak"], tracker["active"])
        await asyncio.sleep((per_task or {}).get(task, delay))
        tracker["active"] -= 1
        tracker["finished"].append(run.label)
        run.stopped_reason = "complete"
        return f"result:{task}"

    monkeypatch.setattr(agent, "_run_subagent_loop_inner", fake_inner)
    return tracker


@pytest.mark.asyncio
async def test_fanout_runs_children_concurrently(agent, monkeypatch) -> None:
    """Wall clock ≈ one child, not the sum — and all four overlap."""
    agent.config.subagents.max_concurrent = 4
    tracker = _install_overlap_loop(agent, monkeypatch, delay=0.05)
    tasks = [{"task": f"t{i}", "label": f"l{i}"} for i in range(4)]

    started = time.monotonic()
    out = await agent._tool_spawn_subagents({"tasks": tasks}, "cli", "u", _fanout_state(agent))
    elapsed = time.monotonic() - started

    assert out["ok"] is True
    assert out["succeeded"] == 4 and out["failed"] == 0
    assert tracker["peak"] == 4  # genuinely parallel, not a serial loop
    assert elapsed < 0.05 * 3  # ≈ one child; the serial cost would be 4×


@pytest.mark.asyncio
async def test_fanout_queues_at_the_per_chat_cap(agent, monkeypatch) -> None:
    """Over the cap the excess queues (never refuses): peak == max_concurrent,
    every subtask still completes."""
    agent.config.subagents.max_concurrent = 2
    tracker = _install_overlap_loop(agent, monkeypatch, delay=0.02)
    tasks = [{"task": f"t{i}", "label": f"l{i}"} for i in range(4)]

    out = await agent._tool_spawn_subagents({"tasks": tasks}, "cli", "u", _fanout_state(agent))

    assert tracker["peak"] == 2
    assert out["succeeded"] == 4
    assert {r["status"] for r in out["results"]} == {"done"}


@pytest.mark.asyncio
async def test_slots_are_per_chat_not_global(agent, monkeypatch) -> None:
    """A chat sitting at its cap blocks only itself — another chat runs at once."""
    agent.config.subagents.max_concurrent = 1
    _install_overlap_loop(agent, monkeypatch, delay=0.0)
    key_a = agent._subagent_chat_key("cli", "A")

    async with agent.subagents.slot(key_a, lambda: 1):
        # Chat B is unaffected by chat A's full pool.
        res = await asyncio.wait_for(
            agent.run_subagent(task="x", origin_channel="cli", origin_chat_id="B"), timeout=2
        )
        assert res["ok"] is True
        # Chat A itself queues behind the held slot instead of running.
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                agent.run_subagent(task="y", origin_channel="cli", origin_chat_id="A"),
                timeout=0.05,
            )


@pytest.mark.asyncio
async def test_fanout_results_are_ordered_by_index(agent, monkeypatch) -> None:
    """Children finishing out of order still come back in request order."""
    agent.config.subagents.max_concurrent = 4
    per_task = {"t0": 0.04, "t1": 0.02, "t2": 0.0}
    tracker = _install_overlap_loop(agent, monkeypatch, per_task=per_task)
    tasks = [{"task": f"t{i}", "label": f"l{i}"} for i in range(3)]

    out = await agent._tool_spawn_subagents({"tasks": tasks}, "cli", "u", _fanout_state(agent))

    assert tracker["finished"] == ["l2", "l1", "l0"]  # completion order is reversed
    assert [r["index"] for r in out["results"]] == [0, 1, 2]
    assert [r["label"] for r in out["results"]] == ["l0", "l1", "l2"]
    assert [r["result"] for r in out["results"]] == ["result:t0", "result:t1", "result:t2"]


@pytest.mark.asyncio
async def test_fanout_labels_derive_from_the_task_when_unset(agent, monkeypatch) -> None:
    _install_overlap_loop(agent, monkeypatch, delay=0.0)
    tasks = [
        {"task": "check the swiss iPhone price today"},
        {"task": "summarise the release notes", "label": "notes"},
    ]

    out = await agent._tool_spawn_subagents({"tasks": tasks}, "cli", "u", _fanout_state(agent))

    assert [r["label"] for r in out["results"]] == ["check the swiss iPhone", "notes"]


@pytest.mark.asyncio
async def test_fanout_reports_partial_failure_per_index(agent, monkeypatch) -> None:
    """A bad subtask fails its own index; the siblings still run and the
    aggregate carries a note so the model can't silently drop it."""
    _install_overlap_loop(agent, monkeypatch, delay=0.0)
    tasks = [
        {"task": "good one", "label": "a"},
        {"task": "bad one", "label": "b", "agent": "does-not-exist"},
        {"task": "good two", "label": "c"},
    ]

    out = await agent._tool_spawn_subagents({"tasks": tasks}, "cli", "u", _fanout_state(agent))

    assert out["ok"] is False
    assert out["succeeded"] == 2 and out["failed"] == 1
    statuses = [r["status"] for r in out["results"]]
    assert statuses == ["done", "error", "done"]
    assert "Agent not found" in out["results"][1]["error"]
    assert "note" in out and "did not complete" in out["note"]


def _sent(channel) -> list[str]:
    """Texts the fake channel was asked to send."""
    return [c.args[1] for c in channel.send.await_args_list]


@pytest.mark.asyncio
async def test_fanout_child_completion_notes(agent, monkeypatch) -> None:
    """Each child posts exactly one completion note to the originating chat."""
    channel = AsyncMock()
    agent.channels["cli"] = channel
    _install_overlap_loop(agent, monkeypatch, delay=0.0)
    tasks = [{"task": f"t{i}", "label": f"l{i}"} for i in range(3)]

    await agent._tool_spawn_subagents({"tasks": tasks}, "cli", "u", _fanout_state(agent))

    for label in ("l0", "l1", "l2"):
        notes = [t for t in _sent(channel) if t.startswith(f"✅ Subagent {label} ")]
        assert len(notes) == 1, notes
        assert "done" in notes[0]
    # No per-child spawn notes: the group 🧩 note already named every label.
    assert not [t for t in _sent(channel) if t.startswith("🧬")]
    assert len([t for t in _sent(channel) if t.startswith("🧩")]) == 1
    # Notification only: nothing reached the conversation history.
    msgs = await agent.history.get_messages("cli", "u", "c1")
    assert not any("Subagent" in str(m.get("content", "")) for m in msgs)


@pytest.mark.asyncio
async def test_fanout_failed_child_notes_the_failure(agent, monkeypatch) -> None:
    channel = AsyncMock()
    agent.channels["cli"] = channel

    async def fake_inner(task, child_agent, child_state, run):
        if task == "boom":
            raise RuntimeError("nope")
        run.stopped_reason = "complete"
        return "fine"

    monkeypatch.setattr(agent, "_run_subagent_loop_inner", fake_inner)
    tasks = [{"task": "boom", "label": "bad"}, {"task": "ok", "label": "good"}]

    await agent._tool_spawn_subagents({"tasks": tasks}, "cli", "u", _fanout_state(agent))

    sent = _sent(channel)
    assert [t for t in sent if "bad" in t and "failed" in t]
    assert [t for t in sent if "good" in t and "done" in t]
    assert not [t for t in sent if t.startswith("🧬")]  # group note only


@pytest.mark.asyncio
async def test_fast_sync_spawn_posts_no_completion_note(agent) -> None:
    """A sync result lands in the very next reply — a 0s run needs no note.
    The spawn note still goes out, so the user knows what started."""
    channel = AsyncMock()
    agent.channels["cli"] = channel
    agent.llm = _ScriptedLLM([LLMResponse(text="quick", tool_calls=[])])

    res = await agent.run_subagent(task="x", origin_channel="cli", origin_chat_id="c1")

    assert res["ok"] is True
    assert _sent(channel) == ["🧬 Spawned subagent x"]


@pytest.mark.asyncio
async def test_spawn_note_names_the_target_agent(agent) -> None:
    """When the run targets a named agent, the note says which."""
    channel = AsyncMock()
    agent.channels["cli"] = channel
    await agent.agents.upsert(Agent(name="qa", role="Reviews changes"))
    agent.llm = _ScriptedLLM([LLMResponse(text="ok", tool_calls=[])])

    await agent.run_subagent(
        task="pricing", agent_name="qa", origin_channel="cli", origin_chat_id="c1"
    )

    assert _sent(channel) == ["🧬 Spawned subagent pricing (as qa)"]


@pytest.mark.asyncio
async def test_nested_spawn_note_names_parent_and_child(agent) -> None:
    """A subagent spawning a subagent announces itself in the origin chat too —
    the run tree stays visible (and cancellable) as it grows."""
    channel = AsyncMock()
    agent.channels["cli"] = channel
    nested = LLMToolCall(id="1", name="spawn_subagent", arguments={"task": "check stock"})
    agent.llm = _ScriptedLLM(
        [
            LLMResponse(text="", tool_calls=[nested]),  # the parent run delegates
            LLMResponse(text="in stock", tool_calls=[]),  # the nested child answers
            LLMResponse(text="all good", tool_calls=[]),  # the parent wraps up
        ]
    )

    res = await agent.run_subagent(task="price check", origin_channel="cli", origin_chat_id="c1")

    assert res["ok"] is True
    assert _sent(channel) == [
        "🧬 Spawned subagent price check",
        "🧬 price check spawned subagent check stock",
    ]


@pytest.mark.asyncio
async def test_sync_spawn_without_chat_posts_nothing(agent) -> None:
    """A system/scheduler run has no chat to announce into."""
    channel = AsyncMock()
    agent.channels["system"] = channel
    agent.llm = _ScriptedLLM([LLMResponse(text="ok", tool_calls=[])])

    await agent.run_subagent(task="x", origin_channel="system", origin_chat_id="")

    channel.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_system_origin_run_posts_no_note(agent, monkeypatch) -> None:
    """Scheduler/system runs have no chat to notify."""
    channel = AsyncMock()
    agent.channels["system"] = channel  # present, but the run has no chat_id
    _install_overlap_loop(agent, monkeypatch, delay=0.0)

    await agent._tool_spawn_subagents(
        {"tasks": [{"task": "t", "label": "l"}]},
        "system",
        "u",
        _fanout_state(agent, channel="system", chat=""),
    )

    channel.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_fanout_refuses_beyond_max_fanout(agent) -> None:
    agent.config.subagents.max_fanout = 2
    out = await agent._tool_spawn_subagents(
        {"tasks": [{"task": f"t{i}"} for i in range(3)]}, "cli", "u", _fanout_state(agent)
    )
    assert "max_fanout" in out["error"]
    assert "2" in out["error"]


@pytest.mark.asyncio
async def test_nested_fanout_is_refused(agent) -> None:
    """A subagent (depth ≥ 1) may delegate singly but never fan out again."""
    out = await agent._tool_spawn_subagents(
        {"tasks": [{"task": "a"}, {"task": "b"}]},
        "system",
        "u",
        _fanout_state(agent, depth=1),
    )
    assert "Nested fan-out" in out["error"]


@pytest.mark.asyncio
async def test_subagent_loop_is_not_offered_the_fanout_tool(agent) -> None:
    """Belt to the handler's braces: the plural tool is stripped from the schemas
    a subagent's loop sends, while the singular stays below the depth ceiling."""

    class _ToolCapturingLLM(_ScriptedLLM):
        def __init__(self, responses):
            super().__init__(responses)
            self.offered: list[set[str]] = []

        async def generate(self, *, tools=(), **kw) -> LLMResponse:
            self.offered.append({t["name"] for t in tools})
            return await super().generate()

    agent.config.tools.imagegen.enabled = True
    agent.llm = _ToolCapturingLLM([LLMResponse(text="ok", tool_calls=[])])
    await agent.run_subagent(task="x")

    offered = agent.llm.offered[0]
    assert "spawn_subagents" not in offered
    assert "spawn_subagent" in offered  # depth 1 < recursion_depth, so still allowed
    # #55 follow-up: the generate_image strip is gone — a subagent may draw and
    # hands the file back by path (see the Files: note below).
    assert "generate_image" in offered


# ---------------------------------------------------------------------------
# FanoutBudget — one charge-as-you-go pool per turn, shared by the whole tree
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fanout_never_refused_for_tokens_upfront(agent, monkeypatch) -> None:
    """Nothing is reserved, so a small pool never refuses a spawn up front — the
    whole group starts and runs stop between rounds once the pool drains."""
    agent.config.subagents.turn_token_budget = 2500
    agent.config.subagents.token_budget = 1000
    _install_overlap_loop(agent, monkeypatch, delay=0.0)
    tasks = [{"task": f"t{i}", "label": f"l{i}", "token_budget": 1000} for i in range(3)]

    out = await agent._tool_spawn_subagents({"tasks": tasks}, "cli", "u", _fanout_state(agent))

    assert out["succeeded"] == 3 and out["failed"] == 0
    assert {r["status"] for r in out["results"]} == {"done"}


@pytest.mark.asyncio
async def test_fanout_spawn_pool_is_shared_across_spawns_in_one_turn(agent, monkeypatch) -> None:
    """One pool per turn, carried on request_state — a later spawn draws from
    what the earlier one already took."""
    agent.config.subagents.max_spawns_per_turn = 2
    _install_overlap_loop(agent, monkeypatch, delay=0.0)
    state = _fanout_state(agent)

    first = await agent._tool_spawn_subagents(
        {"tasks": [{"task": "a"}, {"task": "b"}]}, "cli", "u", state
    )
    assert first["succeeded"] == 2
    assert state["fanout_budget"].spawns_left == 0

    second = await agent._tool_spawn_subagents(
        {"tasks": [{"task": "c"}, {"task": "d"}]}, "cli", "u", state
    )
    assert second["ok"] is False
    assert second["failed"] == 2
    assert all("Spawn budget" in r["error"] for r in second["results"])
    assert "No subtask could be started" in second["note"]


@pytest.mark.asyncio
async def test_pool_is_charged_actual_spend(agent) -> None:
    """Spend is charged as it happens: the pool drops by what the run really
    used, never by its (much larger) per-run ceiling."""
    agent.config.subagents.turn_token_budget = 50_000
    agent.config.subagents.token_budget = 5000
    agent.llm = _ScriptedLLM(
        [LLMResponse(text="done", tool_calls=[], usage={"input_tokens": 30, "output_tokens": 20})]
    )
    state = _fanout_state(agent)

    res = await agent.run_subagent(task="x", token_budget=5000, parent_state=state)

    assert res["ok"] is True
    budget = state["fanout_budget"]
    assert budget.tokens_left == 50_000 - 50  # the 5000 ceiling is never taken
    assert budget.spawns_left == agent.config.subagents.max_spawns_per_turn - 1


@pytest.mark.asyncio
async def test_run_bigger_than_the_pool_still_starts(agent) -> None:
    """An owner who raised token_budget past turn_token_budget (the per-run knob
    predates the pool) still gets their unsized spawn — nothing is reserved, so
    there is no upfront refusal to trip over."""
    agent.config.subagents.token_budget = 500_000
    agent.config.subagents.turn_token_budget = 400_000
    agent.llm = _ScriptedLLM(
        [LLMResponse(text="done", tool_calls=[], usage={"input_tokens": 10, "output_tokens": 5})]
    )
    state = _fanout_state(agent)

    res = await agent.run_subagent(task="x", parent_state=state)

    assert res["ok"] is True and res["stopped_reason"] == "complete"
    assert state["fanout_budget"].tokens_left == 400_000 - 15


@pytest.mark.asyncio
async def test_drained_pool_stops_the_run_between_rounds(agent) -> None:
    """The shared pool, not the run's own ceiling, ends the loop — and says so."""
    agent.config.subagents.turn_token_budget = 100
    agent.config.subagents.max_steps = 10
    call = LLMToolCall(id="1", name="web_search", arguments={"query": "q"})
    agent.llm = _ScriptedLLM(
        [
            LLMResponse(text="", tool_calls=[call], usage={"input_tokens": 80, "output_tokens": 0})
            for _ in range(10)
        ]
    )
    state = _fanout_state(agent)

    res = await agent.run_subagent(task="loop", token_budget=100_000, parent_state=state)

    assert res["ok"] is True
    assert res["stopped_reason"] == "turn_budget"
    assert "turn's subagent token budget" in res["result"]
    assert res["steps"] == 1  # round one always runs, then the drained pool stops it
    assert state["fanout_budget"].exhausted


@pytest.mark.asyncio
async def test_spawn_on_an_exhausted_pool_is_refused(agent) -> None:
    """Once the pool IS dry, no further spawn starts (the only token refusal)."""
    state = _fanout_state(agent)
    agent._turn_budget(state).charge(agent.config.subagents.turn_token_budget)

    res = await agent.run_subagent(task="x", parent_state=state)

    assert "token budget is exhausted" in res["error"]
    assert agent.subagents.list_runs() == []  # refused before anything ran


@pytest.mark.asyncio
async def test_tiny_budget_still_gets_its_first_tool_round(agent) -> None:
    """The opening generate alone can exceed a small budget; the run must still
    execute round one rather than billing that call and doing nothing."""
    agent.config.subagents.max_steps = 10
    call = LLMToolCall(id="1", name="web_search", arguments={"query": "q"})
    agent.llm = _ScriptedLLM(
        [
            LLMResponse(
                text="", tool_calls=[call], usage={"input_tokens": 5000, "output_tokens": 0}
            ),
            LLMResponse(text="answer", tool_calls=[]),
        ]
    )

    res = await agent.run_subagent(task="x", token_budget=1000)

    assert res["ok"] is True
    assert res["steps"] == 1  # round one ran despite tokens > budget after gen 1


# ---------------------------------------------------------------------------
# Run telemetry: steps / tokens_used / stopped_reason
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_reports_steps_tokens_and_stopped_reason(agent) -> None:
    agent.config.subagents.max_steps = 2
    call = LLMToolCall(id="1", name="web_search", arguments={"query": "q"})
    agent.llm = _ScriptedLLM(
        [
            LLMResponse(text="", tool_calls=[call], usage={"input_tokens": 40, "output_tokens": 10})
            for _ in range(6)
        ]
    )

    res = await agent.run_subagent(task="loop")

    run = agent.subagents.get(res["run_id"])
    assert run.stopped_reason == "max_steps" == res["stopped_reason"]
    assert res["steps"] == run.steps == 2
    # 3 loop rounds + the wrap-up round that writes up the work done so far.
    assert res["tokens_used"] == run.tokens_used == 200  # 4 rounds × 50


def test_usage_total_charges_only_new_tokens(agent) -> None:
    # DeepSeek/OpenAI shape: input_tokens is the whole re-sent prompt, so only
    # the cache miss is new (#199).
    assert (
        agent._usage_total(
            {
                "input_tokens": 10_000,
                "output_tokens": 200,
                "cache_read_input_tokens": 9_600,
                "cache_creation_input_tokens": 400,
                "context_tokens": 10_000,
            }
        )
        == 600
    )
    # Anthropic shape: input_tokens is ALREADY the uncached input, cache reads
    # sit beside it — charging input + creation, never collapsing to output.
    assert (
        agent._usage_total(
            {
                "input_tokens": 300,
                "output_tokens": 200,
                "cache_read_input_tokens": 9_600,
                "cache_creation_input_tokens": 100,
                "context_tokens": 10_000,
            }
        )
        == 600
    )
    # No cache info at all: unchanged, input + output.
    assert agent._usage_total({"input_tokens": 50, "output_tokens": 0}) == 50
    assert agent._usage_total(None) == 0
    assert agent._usage_total({}) == 0


@pytest.mark.asyncio
async def test_sync_result_carries_telemetry_on_a_clean_run(agent) -> None:
    agent.llm = _ScriptedLLM(
        [
            LLMResponse(
                text="the answer", tool_calls=[], usage={"input_tokens": 7, "output_tokens": 3}
            )
        ]
    )
    res = await agent.run_subagent(task="x")
    assert res["stopped_reason"] == "complete"
    assert res["steps"] == 0
    assert res["tokens_used"] == 10


# ---------------------------------------------------------------------------
# Cancellation — /stop mid-fan-out, and cascade to a run's children
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_abort_mid_fanout_cancels_every_child(agent, monkeypatch) -> None:
    abort = asyncio.Event()
    agent._active_turns_map()[("cli", "u", "c1")] = abort

    async def fake_inner(task, child_agent, child_state, run):
        abort.set()  # the user hits /stop once the fan-out is under way
        await asyncio.sleep(5)
        raise AssertionError("child should have been cancelled")

    monkeypatch.setattr(agent, "_run_subagent_loop_inner", fake_inner)

    out = await agent._tool_spawn_subagents(
        {"tasks": [{"task": "a", "label": "a"}, {"task": "b", "label": "b"}]},
        "cli",
        "u",
        _fanout_state(agent),
    )

    assert [r["status"] for r in out["results"]] == ["cancelled", "cancelled"]
    assert out["ok"] is False and out["succeeded"] == 0


def test_cancel_cascades_to_child_runs() -> None:
    """A create_task child outlives its parent's cancellation, so cancel walks
    the tree instead of orphaning the fan-out."""
    reg = SubagentRegistry()
    reg.register(SubagentRun(run_id="p", agent="", task="t", children=["c1", "c2"]))
    reg.register(_run("c1"))
    reg.register(_run("c2"))

    assert reg.cancel("p") is True
    assert [reg.get(rid).status for rid in ("p", "c1", "c2")] == ["cancelled"] * 3


# ---------------------------------------------------------------------------
# Tool exposure + labels
# ---------------------------------------------------------------------------


def test_legacy_spawn_subagent_allowlist_also_gets_the_plural(agent) -> None:
    """Agents scoped before the plural tool existed may still fan out."""
    scoped = Agent(name="legacy", tools=["spawn_subagent"])
    names = {t["name"] for t in agent._tools_for_turn(scoped)}
    assert {"spawn_subagent", "spawn_subagents"} <= names
    # An agent scoped away from spawning gets neither.
    assert "spawn_subagents" not in {
        t["name"] for t in agent._tools_for_turn(Agent(name="x", tools=["web_search"]))
    }


# ---------------------------------------------------------------------------
# Delegation trust list (spawnable_agents): a curated team is a capability
# handoff — listed agents run verbatim, unlisted ones are refused.
# ---------------------------------------------------------------------------

QA_ACCOUNTS = [{"account": "qa-inbox", "access_level": "read_write"}]


async def _seed_qa(agent) -> Agent:
    """A specialist with tools and an account the parent below does NOT have."""
    qa = Agent(
        name="qa", role="Reviews changes", tools=["read", "edit"], email_accounts=QA_ACCOUNTS
    )
    await agent.agents.upsert(qa)
    return qa


@pytest.mark.asyncio
async def test_spawn_off_the_trust_list_is_refused(agent) -> None:
    parent = Agent(name="boss", tools=["web_search", "spawn_subagent"], spawnable_agents=["qa"])
    await _seed_qa(agent)

    out = await agent._prepare_subagent_run(
        task="t", agent_name="legal", parent_state=agent._new_request_state(parent)
    )

    assert "may only delegate to" in out["error"]
    assert "qa" in out["error"]
    assert agent.subagents.list_runs() == []  # refused before anything was registered


@pytest.mark.asyncio
async def test_listed_teammate_runs_with_its_own_capabilities(agent) -> None:
    """The list IS the trust grant: a named teammate is NOT intersected down to
    the parent's scope, it runs as itself (tools, skills, accounts)."""
    parent = Agent(name="boss", tools=["web_search", "spawn_subagent"], spawnable_agents=["qa"])
    await _seed_qa(agent)

    run, child, state = await agent._prepare_subagent_run(
        task="t", agent_name="qa", parent_state=agent._new_request_state(parent)
    )

    assert run.agent == "qa"
    assert child.tools == ["read", "edit"]  # verbatim — the intersection would be empty
    # Its own account grant is kept; narrowing against a parent with none ([])
    # would have stripped it.
    assert [e["account"] for e in child.email_accounts] == ["qa-inbox"]
    assert state["depth"] == 1


@pytest.mark.asyncio
async def test_no_trust_list_still_narrows_to_the_intersection(agent) -> None:
    """Legacy behaviour is intact: with no curated team any agent may be named,
    scoped down to what the caller itself has (inherit-never-widen)."""
    parent = Agent(name="boss", tools=["read", "web_search"])  # spawnable_agents empty
    await _seed_qa(agent)

    run, child, _ = await agent._prepare_subagent_run(
        task="t", agent_name="qa", parent_state=agent._new_request_state(parent)
    )

    assert run.agent == "qa"
    assert child.tools == ["read"]  # intersection, never 'edit'
    assert child.email_accounts == []  # parent has none → the child gets none


@pytest.mark.asyncio
async def test_anonymous_spawn_still_runs_as_the_parent(agent) -> None:
    """A trust list changes only *named* spawns — omitting 'agent' is unchanged."""
    parent = Agent(name="boss", tools=["web_search", "spawn_subagent"], spawnable_agents=["qa"])
    await _seed_qa(agent)

    run, child, _ = await agent._prepare_subagent_run(
        task="t", parent_state=agent._new_request_state(parent)
    )

    assert run.agent == "boss"
    assert child.tools == ["web_search", "spawn_subagent"]
    assert child.email_accounts == []


@pytest.mark.asyncio
async def test_fanout_refuses_only_the_off_team_subtask(agent, monkeypatch) -> None:
    """The trust list is enforced per index in the plural tool: the unlisted
    agent's subtask errors, the listed sibling still runs."""
    _install_overlap_loop(agent, monkeypatch, delay=0.0)
    await _seed_qa(agent)
    parent = Agent(name="boss", tools=["web_search", "spawn_subagent"], spawnable_agents=["qa"])
    state = agent._new_request_state(
        parent, origin={"channel": "cli", "user_id": "u", "chat_id": "c1"}
    )

    out = await agent._tool_spawn_subagents(
        {"tasks": [{"task": "a", "agent": "qa"}, {"task": "b", "agent": "legal"}]},
        "cli",
        "u",
        state,
    )

    assert [r["status"] for r in out["results"]] == ["done", "error"]
    assert "may only delegate to" in out["results"][1]["error"]
    assert out["succeeded"] == 1 and out["failed"] == 1


@pytest.mark.asyncio
async def test_roster_with_a_team_lists_only_teammates(agent, monkeypatch) -> None:
    roster = [Agent(name="me", role="r0"), Agent(name="qa", role="r1"), Agent(name="legal")]
    monkeypatch.setattr(agent.agents, "list_agents", AsyncMock(return_value=roster))

    block = await agent._agents_roster_block(Agent(name="me", role="r0", spawnable_agents=["qa"]))
    assert "- me (you) — r0" in block  # self stays, so anonymous spawns still make sense
    assert "- qa — r1" in block
    assert "legal" not in block
    assert "may not name agents outside this list" in block

    # No team → spawning stays the agent's own call, but NAMING one of these
    # agents stays user-led (the distinction <delegation> makes in the prompt).
    plain = await agent._agents_roster_block(Agent(name="me", role="r0"))
    assert "NO 'agent'" in plain
    assert "asked for that specialist" in plain
    assert "legal" in plain  # the whole roster is visible again


# ---------------------------------------------------------------------------
# Media from a subagent: a sync child rides the parent turn's attachments; an
# orphaned (background/nested) one hands the file back by path instead.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sync_child_shares_the_parent_turns_attachments(agent) -> None:
    state = _fanout_state(agent)

    _, _, child_state = await agent._prepare_subagent_run(task="t", parent_state=state)

    # The SAME list object, so anything the child queues rides out on the reply.
    assert child_state["pending_attachments"] is state["pending_attachments"]
    assert child_state["attachments_reach_user"] is True


@pytest.mark.asyncio
async def test_background_child_never_shares_attachments(agent) -> None:
    state = _fanout_state(agent)

    _, _, child_state = await agent._prepare_subagent_run(
        task="t", parent_state=state, background=True
    )

    assert child_state["pending_attachments"] is not state["pending_attachments"]
    assert child_state["pending_attachments"] == []
    assert child_state.get("attachments_reach_user") is None


@pytest.mark.asyncio
async def test_child_of_an_orphaned_run_stays_orphaned(agent) -> None:
    """A parent whose own media can't reach the user can't hand a path down."""
    orphan = agent._new_request_state(None, depth=1)  # no attachments_reach_user

    _, _, child_state = await agent._prepare_subagent_run(task="t", parent_state=orphan)

    assert child_state["pending_attachments"] is not orphan["pending_attachments"]
    assert child_state.get("attachments_reach_user") is None


@pytest.mark.asyncio
async def test_generate_image_note_branches_on_delivery_reach(agent, monkeypatch) -> None:
    agent.config.tools.imagegen.enabled = True

    async def fake_generate(_config, _prompt, _size):
        return b"PNG", "image/png"

    monkeypatch.setattr("core.agent.imagegen.generate", fake_generate)

    top = await agent._tool_generate_image({"prompt": "a cat"}, agent._new_request_state(None))
    assert top["ok"] is True
    assert "queued for delivery" in top["note"]
    assert os.path.isabs(top["path"])  # a relative path is unfindable from a subagent

    # A sync child sharing the turn's attachments delivers natively, like the top.
    shared = agent._new_request_state(None, depth=1)
    shared["attachments_reach_user"] = True
    child = await agent._tool_generate_image({"prompt": "a cat"}, shared)
    assert "queued for delivery" in child["note"]
    assert len(shared["pending_attachments"]) == 1

    # Orphaned (background / nested): the absolute path IS the handoff.
    orphan = await agent._tool_generate_image(
        {"prompt": "a cat"}, agent._new_request_state(None, depth=1)
    )
    assert "Files:" in orphan["note"]
    assert "queued for delivery" not in orphan["note"]
    assert os.path.isabs(orphan["path"])


def test_derive_label_prefers_the_model_label_then_the_task() -> None:
    assert derive_label("pricing", "look up the price") == "pricing"
    assert derive_label("  spaced  out ", "task") == "spaced out"
    assert derive_label("", "look up the swiss price of an iPhone") == "look up the swiss"
    assert derive_label("", "", 2) == "task2"
    assert len(derive_label("z" * 99, "")) == 32


@pytest.mark.asyncio
async def test_partial_continuation_preserves_history_without_replaying_tools(agent, monkeypatch):
    agent.config.subagents.max_steps = 1
    calls = []

    async def execute(call, *args):
        calls.append(call.id)
        return {"file": "/tmp/prior-work"}

    monkeypatch.setattr(agent, "_execute_tool", execute)
    first = LLMToolCall(id="executed", name="web_search", arguments={})
    pending = LLMToolCall(id="pending", name="web_search", arguments={})
    agent.llm = _ScriptedLLM(
        [
            LLMResponse(text="", tool_calls=[first]),
            LLMResponse(text="", tool_calls=[pending]),
            LLMResponse(text="Found evidence; finish report.", tool_calls=[]),
            LLMResponse(text="finished", tool_calls=[]),
        ]
    )
    result = await agent.run_subagent(task="research")
    assert result["status"] == "partial"
    assert result["steps_completed"] == 1 and result["budget_exhausted"] == "steps"
    run = agent.subagents.get(result["run_id"])
    prior = list(run.messages)
    resumed = await agent.continue_subagent(run.run_id, {}, "", "", {})
    assert resumed["status"] == "done" and resumed["result"] == "finished"
    assert run.messages[: len(prior)] == prior
    assert "rather than starting over" in run.messages[-1]["content"]
    assert calls == ["executed"]
    assert run.continuations == 1 and run.steps == 0


@pytest.mark.asyncio
async def test_continuation_owner_limit_and_cancellation(agent, monkeypatch):
    run = SubagentRun(
        run_id="partial",
        agent="",
        task="t",
        status="partial",
        origin_channel="cli",
        origin_user_id="u",
        origin_chat_id="c",
        messages=[{"role": "user", "content": "prior work"}],
    )
    agent.subagents.register(run)
    state = {"origin": {"channel": "cli", "user_id": "u", "chat_id": "c"}}
    denied = await agent.continue_subagent(run.run_id, {}, "cli", "intruder", {})
    assert "unauthorized" in denied["error"] and run.status == "partial"
    wrong_identity = {**state, "agent_obj": Agent(name="other")}
    denied = await agent.continue_subagent(run.run_id, {}, "cli", "u", wrong_identity)
    assert "unauthorized" in denied["error"]
    wrong_parent = {**state, "run_id": "sibling"}
    denied = await agent.continue_subagent(run.run_id, {}, "cli", "u", wrong_parent)
    assert "unauthorized" in denied["error"]
    agent.config.subagents.max_continuations = 0
    assert "limit" in (await agent.continue_subagent(run.run_id, {}, "cli", "u", state))["error"]
    agent.config.subagents.max_continuations = 1
    entered = asyncio.Event()

    async def blocked(*args):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(agent, "_run_subagent_loop", blocked)
    await agent.continue_subagent(run.run_id, {"background": True}, "cli", "u", state)
    await entered.wait()
    assert agent.subagents.cancel(run.run_id)
    with pytest.raises(asyncio.CancelledError):
        await run._task
    assert run.status == "cancelled"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", ["disabled", "deleted", "tools", "accounts", "repos", "model", "depth"]
)
async def test_continuation_revalidates_live_permissions(agent, monkeypatch, change):
    import copy

    child = Agent(
        name="worker",
        tools=["bash", "web_search"],
        email_accounts=[{"account": "mail", "access_level": "read_write"}],
        tool_config={"gh": {"repos": ["org/repo", "org/other"]}},
    )
    live = child

    async def load(name):
        return live

    monkeypatch.setattr(agent, "_load_agent", load)
    agent.config.subagents.allowed_models = ["deepseek:chosen"]
    prepared = await agent._prepare_subagent_run(
        task="work", agent_name="worker", parent_state={}, model="chosen"
    )
    run, _, _ = prepared
    run.status = "partial"
    run.messages = [{"role": "user", "content": "sensitive prior work"}]
    agent.subagents.register(run)
    live = copy.deepcopy(child)
    if change == "disabled":
        live.enabled = False
    elif change == "deleted":
        live = None
    elif change == "tools":
        live.tools = ["web_search"]
    elif change == "accounts":
        live.email_accounts = []
    elif change == "repos":
        live.tool_config = {"gh": {"repos": ["org/repo"]}}
    elif change == "model":
        agent.config.subagents.allowed_models = []
    else:
        agent.config.subagents.recursion_depth = 0
    result = await agent.continue_subagent(run.run_id, {}, "", "", {}, admin=True)
    assert "error" in result
    assert run.status == "partial" and run.continuations == 0


@pytest.mark.asyncio
async def test_nested_admin_continuation_acquires_chat_slot(agent, monkeypatch):
    agent.config.subagents.max_concurrent = 1
    run = SubagentRun(
        run_id="nested",
        agent="",
        task="t",
        status="partial",
        depth=2,
        origin_channel="cli",
        origin_chat_id="c",
        messages=[{"role": "user", "content": "prior"}],
    )
    agent.subagents.register(run)
    entered = asyncio.Event()

    async def inner(task, child, state, resumed):
        assert resumed.depth == state["depth"] == 2
        entered.set()
        return "finished"

    monkeypatch.setattr(agent, "_run_subagent_loop_inner", inner)
    key = agent._subagent_chat_key("cli", "c")
    async with agent.subagents.slot(key, lambda: 1):
        result = await agent.continue_subagent(
            run.run_id, {"background": True}, "", "", {}, admin=True
        )
        assert result["status"] == "running"
        await asyncio.sleep(0.01)
        assert not entered.is_set()
    await run._task
    assert entered.is_set() and run.status == "done"


@pytest.mark.asyncio
async def test_continuation_resets_breakers_but_preserves_completed_writes(agent, monkeypatch):
    run = SubagentRun(
        run_id="retry",
        agent="",
        task="t",
        status="partial",
        messages=[{"role": "user", "content": "prior"}],
    )
    run.child_state = agent._new_request_state()
    call = LLMToolCall(id="retry-call", name="web_search", arguments={"query": "same"})
    backend = AsyncMock(return_value={"error": "temporary outage"})
    monkeypatch.setattr(agent, "_execute_tool_inner", backend)
    for _ in range(3):
        await agent._execute_tool(call, "system", "u", run.child_state)
    assert run.child_state["failure_counts"] and run.child_state["error_streaks"]
    run.child_state["executed_writes"].add("completed-write")
    run.child_state["approvals"]["old"] = True
    agent.subagents.register(run)
    backend.return_value = {"result": "recovered"}

    async def resumed_loop(task, child, state, resumed):
        assert state["executed_writes"] == {"completed-write"}
        assert state["approvals"] == {}
        assert await agent._execute_tool(call, "system", "u", state) == {"result": "recovered"}
        return "finished"

    monkeypatch.setattr(agent, "_run_subagent_loop", resumed_loop)
    result = await agent.continue_subagent(run.run_id, {}, "", "", {})
    assert result["status"] == "done" and backend.await_count == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("revoke", ["trust", "spawn_tool", "parent_disabled", "parent_deleted"])
async def test_continuation_revalidates_parent_delegation(agent, monkeypatch, revoke):
    import copy

    parent = Agent(name="parent", spawnable_agents=["worker"])
    child = Agent(name="worker")
    live_parent = parent

    async def load(name):
        return live_parent if name == "parent" else child

    monkeypatch.setattr(agent, "_load_agent", load)
    run, _, _ = await agent._prepare_subagent_run(
        task="work", agent_name="worker", parent_state={"agent_obj": parent}
    )
    run.status = "partial"
    run.messages = [{"role": "user", "content": "prior"}]
    agent.subagents.register(run)
    live_parent = copy.deepcopy(parent)
    if revoke == "trust":
        live_parent.spawnable_agents = []
    elif revoke == "spawn_tool":
        live_parent.tools = ["web_search"]
    elif revoke == "parent_disabled":
        live_parent.enabled = False
    else:
        live_parent = None
    result = await agent.continue_subagent(run.run_id, {}, "", "", {}, admin=True)
    assert "error" in result and run.status == "partial"


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 3])
async def test_concurrent_continuations_recheck_limit_after_validation(agent, monkeypatch, limit):
    agent.config.subagents.max_continuations = limit
    run = SubagentRun(
        run_id="race",
        agent="",
        task="t",
        status="partial",
        messages=[{"role": "user", "content": "prior"}],
    )
    agent.subagents.register(run)
    entered = [asyncio.Event(), asyncio.Event()]
    release = [asyncio.Event(), asyncio.Event()]
    count = 0

    async def prepare(**kwargs):
        nonlocal count
        index = count
        count += 1
        entered[index].set()
        await release[index].wait()
        return run, None, {}

    async def partial(*args):
        run.progress = "partial"
        return "more remains"

    monkeypatch.setattr(agent, "_prepare_subagent_run", prepare)
    monkeypatch.setattr(agent, "_run_subagent_loop", partial)
    first = asyncio.create_task(agent.continue_subagent(run.run_id, {}, "", "", {}))
    await entered[0].wait()
    second = asyncio.create_task(agent.continue_subagent(run.run_id, {}, "", "", {}))
    await entered[1].wait()
    release[0].set()
    assert (await first)["status"] == "partial"
    release[1].set()
    error = (await second)["error"]
    assert "limit" in error if limit == 1 else "already continued" in error
    assert run.continuations == 1 and run.status == "partial"
