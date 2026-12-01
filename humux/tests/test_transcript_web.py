"""Read-only live web transcript: share tokens, the public routes, and the
entry classification behind the page's progressive disclosures (/weburl)."""

from __future__ import annotations

import asyncio
import html
import re
from pathlib import Path
from time import time
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from playwright.async_api import async_playwright, expect

from api.admin import AgentState, create_admin_app
from channels.telegram import _MENU_COMMANDS, TelegramChannel
from core.agent import AgentCore
from core.config_store import ConfigStore
from core.history import ConversationHistory, WebShare
from core.subagents import SubagentRegistry, SubagentRun
from core.transcript import strip_preamble, to_entries


class _Store:
    """Config-store stub; history lives under tmp_path."""

    def __init__(self, tmp_path, *, setup_complete=True, has_password=True):
        self._setup_complete = setup_complete
        self._data = {
            "history.db_path": str(tmp_path / "history.db"),
            "agent.name": "Ada",
        }
        if has_password:
            self._data.update({"admin.password_hash": "hash", "admin.password_salt": "salt"})

    async def is_setup_complete(self) -> bool:
        return self._setup_complete

    async def get(self, key: str):
        return self._data.get(key)

    async def set_many(self, values: dict) -> None:
        self._data.update(values)

    async def verify_admin_password(self, password: str) -> bool:
        return password == "secret"

    async def get_all_redacted(self) -> dict:
        return {}


def _history(tmp_path) -> ConversationHistory:
    return ConversationHistory(db_path=str(tmp_path / "history.db"))


def _client(tmp_path, *, state=None, **store_options) -> TestClient:
    app, _ = create_admin_app(
        state if state is not None else AgentState(),
        cast(ConfigStore, _Store(tmp_path, **store_options)),
    )
    return TestClient(app)


# ── Token store ─────────────────────────────────────────────────────────────


def test_token_is_stable_per_context_and_unique_across_contexts(tmp_path) -> None:
    async def go():
        h = _history(tmp_path)
        first = await h.web_token("telegram", "u1", "c1")
        second = await h.web_token("telegram", "u1", "c1")  # a second /weburl
        other = await h.web_token("telegram", "u2", "c2")
        assert first == second  # the link stays shareable
        assert len(first) > 32 and other != first
        assert await h.resolve_web_token(first) == WebShare(("telegram", "u1", "c1"), False)
        assert await h.resolve_web_token("nope") is None

    asyncio.run(go())


# ── Routes ──────────────────────────────────────────────────────────────────


def test_bad_token_is_404_on_both_routes(tmp_path) -> None:
    client = _client(tmp_path)
    assert client.get("/t/whatever").status_code == 404
    assert client.get("/t/whatever/messages").status_code == 404


def test_page_renders_with_agent_name(tmp_path) -> None:
    async def seed():
        return await _history(tmp_path).web_token("telegram", "u1", "c1")

    token = asyncio.run(seed())
    resp = _client(tmp_path).get(f"/t/{token}")
    assert resp.status_code == 200
    assert '<h1 class="chat-name" id="chat-name">Ada</h1>' in resp.text
    assert 'class="brand" target="_blank" rel="noopener"' in resp.text
    assert 'fill="#6c9"' in resp.text
    assert "<span>humux</span>" in resp.text
    assert "Loading transcript" in resp.text
    assert 'href="/static/transcript.css"' in resp.text
    assert "style-src 'self'" in resp.headers["content-security-policy"]
    assert resp.headers["cache-control"] == "no-store"
    assert "noindex" in resp.headers["x-robots-tag"]


def test_page_offers_the_always_expand_thinking_toggle(tmp_path) -> None:
    """Thinking is collapsed behind a chip per turn; the toggle is what lets a
    reader who wants all of it stop clicking every one."""

    async def seed():
        return await _history(tmp_path).web_token("telegram", "u1", "c1")

    token = asyncio.run(seed())
    body = _client(tmp_path).get(f"/t/{token}").text
    assert 'id="think-toggle"' in body
    assert "expand-thinking" in body  # remembered per browser
    assert "think-sec" in body  # the class the toggle opens in bulk


def test_messages_are_scoped_to_the_context_and_respect_after(tmp_path) -> None:
    async def seed():
        h = _history(tmp_path)
        await h.add_turn("telegram", "u1", "user", "mine", "c1")
        await h.add_turn("telegram", "u1", "assistant", "yours", "c1")
        await h.add_turn("telegram", "u2", "user", "SECRET", "c2")  # another chat
        return await h.web_token("telegram", "u1", "c1")

    token = asyncio.run(seed())
    client = _client(tmp_path)
    resp = client.get(f"/t/{token}/messages")
    assert resp.status_code == 200
    data = resp.json()
    assert [e["text"] for e in data["entries"]] == ["mine", "yours"]
    assert [e["role"] for e in data["entries"]] == ["user", "assistant"]
    assert "SECRET" not in resp.text
    assert data["cursor"] > 0

    # The cursor pages forward: nothing new yet, then only the new turn.
    again = client.get(f"/t/{token}/messages", params={"after": data["cursor"]}).json()
    assert again["entries"] == [] and again["cursor"] == data["cursor"]

    async def more():
        await _history(tmp_path).add_turn("telegram", "u1", "user", "later", "c1")

    asyncio.run(more())
    tail = client.get(f"/t/{token}/messages", params={"after": data["cursor"]}).json()
    assert [e["text"] for e in tail["entries"]] == ["later"]


def test_session_mode_yields_typed_disclosure_entries(tmp_path) -> None:
    """A session-mode tool round classifies into reasoning / tool_call /
    tool_result / text; injection mode has none of them (plain text only)."""

    async def seed():
        h = _history(tmp_path)
        await h.append_session_message("telegram", "u1", {"role": "user", "content": "hi"}, "c1")
        await h.append_session_message(
            "telegram",
            "u1",
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "let me look"},
                    {"type": "text", "text": "one sec"},
                    {"type": "tool_use", "id": "t1", "name": "web_search", "input": {"q": "cats"}},
                ],
            },
            "c1",
        )
        await h.append_session_message(
            "telegram",
            "u1",
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "found"}],
            },
            "c1",
        )
        await h.append_session_message(
            "telegram", "u1", {"role": "assistant", "content": "done"}, "c1"
        )
        return await h.web_token("telegram", "u1", "c1")

    token = asyncio.run(seed())
    entries = _client(tmp_path).get(f"/t/{token}/messages").json()["entries"]
    kinds = [e["kind"] for e in entries]
    assert kinds == ["text", "reasoning", "tool_call", "text", "tool_result", "text"]
    call = entries[2]
    assert call["name"] == "web_search" and call["args"] == {"q": "cats"}
    result = entries[4]
    assert result["name"] == "web_search" and result["text"] == "found"
    assert call["call_id"] == result["call_id"] == "t1"
    assert all(e["id"] and "at" in e for e in entries)


@pytest.fixture
def transcript_state():
    return AgentState()


@pytest.fixture
async def transcript_page(tmp_path, transcript_state):
    async with async_playwright() as playwright:
        if not Path(playwright.chromium.executable_path).is_file():
            pytest.skip("Install Chromium with `uv run playwright install chromium`")
        browser = await playwright.chromium.launch(channel="chromium")
        try:
            page = await browser.new_page(viewport={"width": 360, "height": 720})
            transport = ASGITransport(app=_client(tmp_path, state=transcript_state).app)
            async with AsyncClient(transport=transport) as client:

                async def handle(route):
                    response = await client.get(route.request.url)
                    await route.fulfill(
                        status=response.status_code,
                        headers=dict(response.headers),
                        body=response.content,
                    )

                await page.route("http://transcript.test/**", handle)
                yield page
        finally:
            await browser.close()


async def test_tool_activity_uses_purpose_and_matches_later_output_by_id(tmp_path, transcript_page):
    async def seed():
        history = _history(tmp_path)
        await history.append_session_message(
            "telegram",
            "u1",
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "bash",
                        "input": {
                            "purpose": "Inspect <em>workspace</em>",
                            "command": "git status",
                            "workdir": "repo",
                            "show_details": False,
                        },
                    },
                    {
                        "type": "tool_use",
                        "id": "t2",
                        "name": "bash",
                        "input": {
                            "command": "git log",
                            "options": {"limit": 2},
                        },
                    },
                ],
            },
            "c1",
        )
        await history.append_session_message(
            "telegram", "u1", {"role": "assistant", "content": "Checking the workspace."}, "c1"
        )
        return await history.web_token("telegram", "u1", "c1")

    token = await seed()
    page = transcript_page
    await page.goto(f"http://transcript.test/t/{token}")
    tool_activity = page.get_by_role("button", name="Inspect <em>workspace</em> (+1 more)")
    await tool_activity.click(timeout=3000)
    flow = page.get_by_role("list", name="Tool steps").first
    first, second = flow.locator(":scope > li").nth(0), flow.locator(":scope > li").nth(1)
    await expect(first.get_by_text("Inspect <em>workspace</em>", exact=True)).to_be_visible()
    await expect(first.locator("em")).to_have_count(0)
    await expect(first.get_by_text("Working directory", exact=True)).to_be_visible()
    await expect(first.get_by_text("git status", exact=True)).to_be_visible()
    await expect(first.get_by_text("No", exact=True)).to_be_visible()
    await expect(first.get_by_text("No output recorded")).to_be_visible()
    await expect(second.get_by_text("Run command", exact=True)).to_be_visible()
    await expect(second.get_by_text("Limit", exact=True)).to_be_visible()

    async def finish():
        await _history(tmp_path).append_session_message(
            "telegram",
            "u1",
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t2",
                        "content": "Log unavailable",
                        "is_error": True,
                    },
                    {"type": "tool_result", "tool_use_id": "t1", "content": '{"branch":"main"}'},
                    {
                        "type": "tool_result",
                        "tool_use_id": "unknown",
                        "content": "Unmatched output",
                    },
                ],
            },
            "c1",
        )

    await finish()
    await first.get_by_text("View output", exact=True).click()
    await expect(first.get_by_text("Branch", exact=True)).to_be_visible()
    await expect(first.get_by_text("main", exact=True)).to_be_visible()
    await expect(second.get_by_text("Log unavailable")).to_be_hidden()
    await second.get_by_text("View error", exact=True).press("Enter")
    await expect(second.get_by_text("Log unavailable")).to_be_visible()
    await expect(first.get_by_text("Log unavailable")).to_have_count(0)
    await page.get_by_role("button", name="Tool result", exact=True).click()
    await page.get_by_text("View output", exact=True).last.click()
    await expect(page.get_by_text("Unmatched output")).to_be_visible()
    assert await page.evaluate("document.documentElement.scrollWidth === window.innerWidth")


async def test_transcript_footer_updates_from_working_to_worked_without_new_messages(
    tmp_path, transcript_page, transcript_state
):
    history = _history(tmp_path)
    origin = ("telegram", "u1", "c1")
    run = SubagentRun(
        run_id="sub_running",
        agent="Ada",
        task="Review the changes",
        origin_channel=origin[0],
        origin_user_id=origin[1],
        origin_chat_id=origin[2],
    )
    await history.start_subagent_chat(run)
    token = await history.web_token(*origin, include_subagents=True)
    agent = object.__new__(AgentCore)
    agent.subagents = SubagentRegistry()
    agent.subagents.register(run)
    transcript_state.agent = agent

    page = transcript_page
    await page.goto(f"http://transcript.test/t/{token}/subagents/{run.run_id}")
    footer = page.locator("footer")
    await expect(footer.get_by_text("Working", exact=True)).to_be_visible()
    run.status, run.finished_at = "done", time()
    run.started_at = run.finished_at - 125
    await expect(footer.get_by_text("Worked for 2 min 5 s", exact=True)).to_be_visible()
    assert await footer.evaluate(
        "footer => document.querySelector('#feed').compareDocumentPosition(footer) & 4"
    )

    await page.goto(f"http://transcript.test/t/{token}")
    await expect(page.get_by_text("Live transcript")).to_be_visible()
    await expect(footer).to_be_hidden()


def test_injection_mode_has_text_entries_only(tmp_path) -> None:
    async def seed():
        h = _history(tmp_path)
        await h.add_turn("telegram", "u1", "user", "hello", "c1")
        await h.add_turn("telegram", "u1", "assistant", "hi there", "c1")
        return await h.web_token("telegram", "u1", "c1")

    token = asyncio.run(seed())
    entries = _client(tmp_path).get(f"/t/{token}/messages").json()["entries"]
    assert {e["kind"] for e in entries} == {"text"}


def test_public_subagent_transcripts_are_separate_and_scoped_to_the_share(tmp_path) -> None:
    async def seed():
        history = _history(tmp_path)
        main_token = await history.web_token("telegram", "u1", "c1")
        await history.add_turn("telegram", "u1", "user", "main request", "c1")
        for run_id, user, task, parent in (
            ("sub_a", "u1", "first task", ""),
            ("sub_b", "u1", "nested task", "sub_a"),
            ("sub_private", "u2", "other user's task", ""),
        ):
            await history.start_subagent_chat(
                SubagentRun(
                    run_id=run_id,
                    agent="Ada",
                    task=task,
                    label=run_id,
                    origin_channel="telegram",
                    origin_user_id=user,
                    origin_chat_id="c1",
                    parent_run_id=parent,
                )
            )
            await history.append_subagent_messages(
                run_id, [{"role": "assistant", "content": f"result of {task}"}]
            )
        tree_token = await history.web_token("telegram", "u1", "c1", include_subagents=True)
        assert await history.web_token("telegram", "u1", "c1") == main_token
        return main_token, tree_token

    main_token, token = asyncio.run(seed())
    client = _client(tmp_path)
    assert main_token != token
    main_url = f"/t/{main_token}"
    main_page = client.get(main_url)
    assert main_page.status_code == 200 and "sub_a" not in main_page.text
    main_only_feed = client.get(f"{main_url}/messages").json()
    assert main_only_feed["links"] == []
    assert [entry["text"] for entry in main_only_feed["entries"]] == ["main request"]
    assert client.get(f"{main_url}/subagents/sub_a").status_code == 404
    assert client.get(f"{main_url}/subagents/sub_a/messages").status_code == 404
    assert client.get(f"{main_url}/messages", params={"run_id": "sub_a"}).status_code == 404

    root = f"/t/{token}"
    parent = f"{root}/subagents/sub_a"
    nested = f"{root}/subagents/sub_b"
    root_page = client.get(root)
    assert f'href="{parent}"' in root_page.text and f'href="{nested}"' in root_page.text
    assert "sub_private" not in root_page.text
    main_feed = client.get(f"{root}/messages").json()
    assert [entry["text"] for entry in main_feed["entries"]] == ["main request"]
    child_page = client.get(parent)
    assert child_page.status_code == 200
    assert f'href="{root}"' in child_page.text and f'href="{nested}"' in child_page.text
    assert f'href="{parent}" aria-current="page"' in child_page.text
    child_feed = client.get(f"{parent}/messages").json()
    assert [entry["text"] for entry in child_feed["entries"]] == [
        "first task",
        "result of first task",
    ]
    assert (
        client.get(f"{parent}/messages", params={"after": child_feed["cursor"]}).json()["entries"]
        == []
    )
    assert client.get(f"{nested}/messages").json()["entries"][0]["text"] == "nested task"
    assert client.get(f"{root}/subagents/sub_private").status_code == 404
    assert client.get(f"{root}/subagents/sub_private/messages").status_code == 404

    async def clear():
        history = _history(tmp_path)
        await history.clear_session("telegram", "u1", "c1")
        await history.append_subagent_messages(
            "sub_a", [{"role": "assistant", "content": "late result after clear"}]
        )
        assert await history.subagent_transcript_rows("sub_a") == []
        assert len(await history.list_subagent_chats(("telegram", "u2", "c1"))) == 1

    asyncio.run(clear())
    assert client.get(f"{parent}/messages").status_code == 404
    assert client.get(f"{root}/messages").json()["links"] == []


def test_inspect_chats_opens_the_admin_transcript_without_a_share_token(tmp_path) -> None:
    async def seed():
        history = _history(tmp_path)
        await history.append_session_message(
            "telegram:ada", "u&1", {"role": "user", "content": "private chat"}, "topic/1"
        )
        await history.start_subagent_chat(
            SubagentRun(
                run_id="sub_admin",
                agent="Ada",
                task="private task",
                origin_channel="telegram:ada",
                origin_user_id="u&1",
                origin_chat_id="topic/1",
            )
        )

    asyncio.run(seed())
    client = _client(tmp_path)
    headers = {"Authorization": "Bearer secret"}
    tabs = client.get("/partials/inspect-tabs", headers=headers).text
    assert tabs.index(">Context<") < tabs.index(">Chats<") < tabs.index(">Logs<")
    assert client.get("/partials/chats").status_code == 401
    page = client.get("/partials/chats", headers=headers)
    url = html.unescape(re.search(r'href="([^"]+)"', page.text)[1])
    path, query = url.split("?", 1)
    assert path == "/admin/chat"
    shell = client.get(url).text
    assert 'id="feed"' in shell and 'id="think-toggle"' in shell
    assert "private chat" not in shell and "private task" not in shell
    assert client.get(f"{path}/messages?{query}").status_code == 401
    assert (
        client.get(
            f"{path}/messages?{query}", headers={"Authorization": "Bearer invalid"}
        ).status_code
        == 401
    )
    feed = client.get(f"{path}/messages?{query}", headers=headers).json()
    assert [entry["text"] for entry in feed["entries"]] == ["private chat"]
    child = feed["links"][1]["url"]
    assert child in html.unescape(page.text)
    child_path, child_query = child.split("?", 1)
    assert [
        entry["text"]
        for entry in client.get(f"{child_path}/messages?{child_query}", headers=headers).json()[
            "entries"
        ]
    ] == ["private task"]
    assert client.get("/t/sub_admin/messages").status_code == 404


def test_inspect_chats_pages_parents_in_stable_recent_first_order(tmp_path) -> None:
    async def seed():
        history = _history(tmp_path)
        for i in reversed(range(25)):
            # Binding-only parents tie on activity and sort by their chat ID.
            await history.set_chat_agent("telegram", "u1", "ada", f"bound-{i:02d}")
        for i in ("00", "24"):
            await history.start_subagent_chat(
                SubagentRun(
                    run_id=f"sub_{i}",
                    agent="Ada",
                    task=f"run {i}",
                    origin_channel="telegram",
                    origin_user_id="u1",
                    origin_chat_id="run-only" if i == "00" else "bound-24",
                )
            )
        await history.set_chat_agent("telegram", "u1", "ada", "oldest")

    asyncio.run(seed())
    headers = {"Authorization": "Bearer secret"}
    client = _client(tmp_path)
    first = client.get("/partials/chats", headers=headers)
    assert first.status_code == 200
    assert first.headers["cache-control"] == "no-store"
    assert first.text.count('href="/admin/chat?') == 27  # 25 parents + 2 subagents
    assert "oldest" not in first.text
    assert "run_id=sub_00" in first.text and "run_id=sub_24" in first.text
    assert first.text.index("chat_id=run-only") < first.text.index("chat_id=bound-00")
    assert 'hx-get="/partials/chats?page=1"' not in first.text

    next_url = re.search(r'hx-get="(/partials/chats\?page=2)"', first.text)[1]
    assert client.get(next_url).status_code == 401
    second = client.get(next_url, headers=headers)
    assert second.status_code == 200
    assert second.text.count('href="/admin/chat?') == 2
    assert "chat_id=bound-23" in second.text and "chat_id=oldest" in second.text
    assert "run_id=" not in second.text
    assert 'hx-get="/partials/chats?page=3"' not in second.text
    prev_url = re.search(r'hx-get="(/partials/chats\?page=1)"', second.text)[1]
    previous = client.get(prev_url, headers=headers)
    assert re.findall(r'href="[^"]+"', previous.text) == re.findall(r'href="[^"]+"', first.text)


def test_inspect_chats_searches_all_pages_before_paginating(tmp_path) -> None:
    async def seed():
        history = _history(tmp_path)
        for i in range(26):
            await history.set_chat_agent("telegram", "u1", "ada", f"match-&-{i:02d}")
        await history.set_chat_agent("telegram", "u1", "ada", "aaa-other")
        await history.start_subagent_chat(
            SubagentRun(
                run_id="sub_search",
                agent="Ada",
                task="task",
                label="Quarterly review",
                origin_channel="telegram",
                origin_user_id="u1",
                origin_chat_id="runs",
            )
        )

    asyncio.run(seed())
    headers = {"Authorization": "Bearer secret"}
    client = _client(tmp_path)
    matches = client.get("/partials/chats", params={"q": "MATCH-&-"}, headers=headers)
    assert matches.text.count('href="/admin/chat?') == 25
    assert "aaa-other" not in matches.text and "sub_search" not in matches.text
    assert "match-%26-24" in matches.text and "match-%26-25" not in matches.text
    next_url = html.unescape(re.search(r'hx-get="(/partials/chats\?page=2[^"]+)"', matches.text)[1])
    last = client.get(next_url, headers=headers)
    assert last.text.count('href="/admin/chat?') == 1
    assert "match-%26-25" in last.text
    prev_url = html.unescape(re.search(r'hx-get="(/partials/chats\?page=1[^"]+)"', last.text)[1])
    assert client.get(prev_url, headers=headers).text == matches.text

    run_match = client.get("/partials/chats", params={"q": "quarterly review"}, headers=headers)
    assert "chat_id=runs" in run_match.text and "run_id=sub_search" in run_match.text
    no_match = client.get("/partials/chats", params={"q": "nothing here"}, headers=headers)
    assert "No chats match" in no_match.text and 'href="/admin/chat?' not in no_match.text


def test_inspect_chats_empty_and_out_of_range_pages(tmp_path) -> None:
    headers = {"Authorization": "Bearer secret"}
    client = _client(tmp_path)
    empty = client.get("/partials/chats", headers=headers)
    assert "No chats yet." in empty.text
    assert 'aria-label="Chat pagination"' not in empty.text

    asyncio.run(_history(tmp_path).set_chat_agent("telegram", "u1", "ada", "only-chat"))
    first = client.get("/partials/chats", headers=headers)
    stale = client.get("/partials/chats?page=99", headers=headers)
    assert "only-chat" in first.text
    assert 'aria-label="Chat pagination"' not in first.text
    assert stale.text == first.text
    assert client.get("/partials/chats?page=0", headers=headers).status_code == 422


@pytest.mark.parametrize(("setup_complete", "has_password"), [(False, True), (True, False)])
def test_private_inspection_requires_a_configured_admin_login(
    tmp_path, setup_complete, has_password
) -> None:
    async def seed():
        history = _history(tmp_path)
        await history.add_turn("telegram", "u1", "user", "restored message", "c1")
        run = SubagentRun(
            run_id="sub_restored",
            agent="Ada",
            task="restored task",
            origin_channel="telegram",
            origin_user_id="u1",
            origin_chat_id="c1",
        )
        await history.start_subagent_chat(run)
        await history.save_subagent_payload(run.run_id, {"system": "restored prompt"})

    asyncio.run(seed())
    with _client(tmp_path, setup_complete=setup_complete, has_password=has_password) as client:
        query = "channel=telegram&user_id=u1&chat_id=c1&run_id=sub_restored"
        shell = client.get(f"/admin/chat?{query}")
        assert shell.status_code == 200
        assert "restored task" not in shell.text
        for path in (
            "/partials/chats",
            "/partials/inspect",
            "/partials/subagent-runs",
            f"/admin/chat/messages?{query}",
            f"/inspect/payload?{query}",
        ):
            assert client.get(path).status_code == 401
            assert client.get(path, headers={"Authorization": "Bearer secret"}).status_code == 401


# ── Classification details ──────────────────────────────────────────────────


def test_openai_shapes_and_preamble_stripping() -> None:
    rows = [
        {
            "id": 1,
            "source": "session",
            "role": "",
            "created_at": "2026-08-20 10:00:00",
            "payload": {
                "role": "user",
                "content": (
                    "[Current date & time: Thursday, August 20, 2026 10:00 UTC]\n\n"
                    "<memories>\nlikes tea\n\nand cats\n</memories>\n\nwhat's up?"
                ),
            },
        },
        {
            "id": 2,
            "source": "session",
            "role": "",
            "created_at": "2026-08-20 10:00:01",
            "payload": {
                "role": "assistant",
                "content": None,
                "reasoning_content": "thinking hard",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "bash", "arguments": '{"cmd": "ls"}'}}
                ],
            },
        },
        {
            "id": 3,
            "source": "session",
            "role": "",
            "created_at": "2026-08-20 10:00:02",
            "payload": {"role": "tool", "tool_call_id": "c1", "content": "file.txt"},
        },
        {
            "id": 4,
            "source": "session",
            "role": "",
            "created_at": "2026-08-20 10:00:03",
            "payload": {"role": "system", "content": "NEVER SHOW THIS"},
        },
    ]
    entries = to_entries(rows)
    assert [e["kind"] for e in entries] == ["text", "reasoning", "tool_call", "tool_result"]
    assert entries[0]["text"] == "what's up?"  # preamble + memories dropped
    assert entries[2]["args"] == {"cmd": "ls"}
    assert entries[3]["name"] == "bash"  # result labelled from its call
    assert entries[2]["call_id"] == entries[3]["call_id"] == "c1"
    assert not any("NEVER SHOW THIS" in str(e) for e in entries)


def test_strip_preamble_leaves_ordinary_messages_alone() -> None:
    assert strip_preamble("[note] to self") == "[note] to self"
    assert strip_preamble("plain text") == "plain text"


# ── Telegram command ────────────────────────────────────────────────────────


def test_weburl_command_replies_with_stable_links_for_each_scope(tmp_path) -> None:
    async def go():
        history = _history(tmp_path)
        ch = object.__new__(TelegramChannel)
        ch.channel_name = "telegram"
        ch._fold = lambda chat, message=None: chat.id
        ch._convo_user_id = lambda chat, sender_id: str(sender_id)
        ch._may_act = AsyncMock(return_value=True)
        ch.agent = SimpleNamespace(history=history, _base_url=lambda: "https://agent.example")

        msg = SimpleNamespace(reply_text=AsyncMock(), message_id=1)
        update = SimpleNamespace(
            effective_user=SimpleNamespace(id=7),
            message=msg,
            effective_chat=SimpleNamespace(id=100, type="private"),
        )
        for args in ([], [], ["subagents"], ["subagents"], ["unknown"]):
            await ch._on_weburl_command(update, SimpleNamespace(args=args))

        main, main_repeat, tree, tree_repeat, invalid = [
            call.args[0] for call in msg.reply_text.await_args_list
        ]
        assert main == main_repeat and tree == tree_repeat
        assert "localhost" not in main
        assert "delegated tasks and tool results" in tree
        assert invalid == "Use /weburl or /weburl subagents."
        assert await history.resolve_web_token(main.splitlines()[1].split("/t/")[1]) == WebShare(
            ("telegram", "7", "100"), False
        )
        assert await history.resolve_web_token(tree.splitlines()[1].split("/t/")[1]) == WebShare(
            ("telegram", "7", "100"), True
        )

    asyncio.run(go())


def test_weburl_command_respects_the_permission_gate(tmp_path) -> None:
    async def go():
        ch = object.__new__(TelegramChannel)
        ch.channel_name = "telegram"
        ch._fold = lambda chat, message=None: chat.id
        ch._convo_user_id = lambda chat, sender_id: str(sender_id)
        ch._may_act = AsyncMock(return_value=False)
        msg = SimpleNamespace(reply_text=AsyncMock(), message_id=1)
        update = SimpleNamespace(
            effective_user=SimpleNamespace(id=7),
            message=msg,
            effective_chat=SimpleNamespace(id=100, type="private"),
        )
        await ch._on_weburl_command(update, SimpleNamespace(args=[]))
        await ch._on_weburl_command(update, SimpleNamespace(args=["subagents"]))
        msg.reply_text.assert_not_awaited()

    asyncio.run(go())


def test_weburl_is_in_the_telegram_menu() -> None:
    assert any(cmd.command == "weburl" for cmd in _MENU_COMMANDS)
