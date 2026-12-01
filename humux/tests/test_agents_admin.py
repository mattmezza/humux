"""Admin route tests for agents: CRUD, default/enable toggles, and the tab partial."""

from __future__ import annotations

from typing import Any, cast

import pytest
from fastapi.testclient import TestClient

from api.admin import AgentState, create_admin_app
from core.config import Config
from core.config_store import ConfigStore

AUTH = {"Authorization": "Bearer secret"}


class _Store:
    """Config-store stub backing get/set with a dict; agents live in tmp."""

    def __init__(self, tmp_path):
        self._data = {
            "agent.agents_db_path": str(tmp_path / "agents.db"),
            "agent.agents_dir": str(tmp_path / "seed"),  # missing = no gallery
            "history.db_path": str(tmp_path / "history.db"),
            "memory.db_path": str(tmp_path / "memory.db"),
        }

    async def is_setup_complete(self) -> bool:
        return True

    async def get(self, key: str):
        if key == "admin.password_hash":
            return "hash"
        if key == "admin.password_salt":
            return "salt"
        return self._data.get(key)

    async def set(self, key: str, value: str) -> None:
        self._data[key] = value

    async def set_many(self, values: dict) -> None:
        self._data.update({k: str(v) for k, v in values.items()})

    async def verify_admin_password(self, password: str) -> bool:
        return password == "secret"

    async def get_all_redacted(self) -> dict:
        return {}


class _SchedulerSpy:
    def __init__(self):
        self.reloads = 0

    async def load_jobs(self):
        self.reloads += 1


class _AgentStub:
    def __init__(self):
        self.config = Config()
        self.channels = {}
        self.job_store = None  # rename route reaches _get_job_store(); set per-test
        self.scheduler = _SchedulerSpy()
        self._default_accounts = None  # rebuilt when the default agent is edited

    def _build_default_accounts(self, config):
        return None

    def transcript_activity(self, origin, run_id=""):
        return None


def _client(tmp_path):
    agent = _AgentStub()
    app, _ = create_admin_app(
        AgentState(agent=cast(Any, agent)), cast(ConfigStore, _Store(tmp_path))
    )
    return TestClient(app), agent


def test_agent_crud_and_activation(tmp_path) -> None:
    client, agent = _client(tmp_path)

    # Create via the guided fields.
    r = client.post(
        "/agents",
        json={
            "name": "coach",
            "role": "Fitness coach",
            "voice": "en-US-GuyNeural",
            "character": "You are Forge. Direct.",
            "skills": ["memory"],
            "tools": ["bash"],
            "secrets": ["agent:coach:*"],
        },
        headers=AUTH,
    )
    assert r.status_code == 200
    assert "Fitness coach" in r.text  # partial lists the new card

    # Read back via JSON API.
    got = client.get("/agents/coach", headers=AUTH).json()
    assert got["voice"] == "en-US-GuyNeural"
    assert got["skills"] == ["memory"] and got["tools"] == ["bash"]

    # Make it the default → the flag moves off "assistant" onto coach.
    r = client.post("/agents/default", json={"name": "coach"}, headers=AUTH)
    assert r.status_code == 200
    assert client.get("/agents/coach", headers=AUTH).json()["is_default"] is True

    # Delete works like any agent.
    r = client.post("/agents/delete", json={"name": "coach"}, headers=AUTH)
    assert r.status_code == 200
    assert client.get("/agents/coach", headers=AUTH).status_code == 404


def test_agent_account_bindings_roundtrip(tmp_path) -> None:
    client, _ = _client(tmp_path)
    r = client.post(
        "/agents",
        json={
            "name": "coach",
            "email_accounts": [
                {"account": "coach-agent", "access_level": "read", "is_sender_identity": True},
                {"account": "personal", "access_level": "read"},
            ],
            "calendar_accounts": [{"account": "google", "access_level": "read_write"}],
            "contacts_accounts": [{"account": "agent-book", "access_level": "read_write"}],
        },
        headers=AUTH,
    )
    assert r.status_code == 200
    got = client.get("/agents/coach", headers=AUTH).json()
    # Sender identity forces read_write (you cannot send from a read-only account).
    assert got["email_accounts"][0] == {
        "account": "coach-agent",
        "access_level": "read_write",
        "is_sender_identity": True,
    }
    assert got["email_accounts"][1]["access_level"] == "read"
    assert got["calendar_accounts"] == [{"account": "google", "access_level": "read_write"}]
    assert got["contacts_accounts"] == [{"account": "agent-book", "access_level": "read_write"}]


def test_agent_editor_lists_available_accounts(tmp_path) -> None:
    client, _ = _client(tmp_path)
    client.post("/agents", json={"name": "coach"}, headers=AUTH)
    # Seed the account registry the editor reads, via the real save routes.
    client.post(
        "/email/providers",
        json={
            "providers": [
                {"name": "coach-agent", "email": "c@x.io", "imap_host": "i", "smtp_host": "s"}
            ]
        },
        headers=AUTH,
    )
    client.post(
        "/calendar/providers",
        json={"providers": [{"name": "google", "url": "u", "username": "c", "password": "p"}]},
        headers=AUTH,
    )
    page = client.get("/admin/agents/coach", headers=AUTH).text
    assert "Email, calendar &amp; contacts accounts" in page  # the binding card renders
    assert "coach-agent" in page and "google" in page  # available accounts injected


def test_agent_editor_has_telegram_section(tmp_path) -> None:
    # #133: all Telegram config lives on the agent editor now (no Channels tab),
    # and the forum-topics concept is gone.
    client, _ = _client(tmp_path)
    client.post("/agents", json={"name": "coach"}, headers=AUTH)
    page = client.get("/admin/agents/coach", headers=AUTH).text
    assert "Telegram bot" in page
    assert "Bot token" in page
    assert "Group multi-agent rooms" in page  # per-agent group-room toggles
    assert "groupChat" in page  # wired into the save/raw payload
    assert "Telegram chat settings" in page  # #129 per-chat permissions
    # No trace of the removed forum-topics feature.
    assert "forum" not in page.lower() and "topics_enabled" not in page


def test_agent_raw_markdown_upsert(tmp_path) -> None:
    client, _ = _client(tmp_path)
    # A legacy `personalia:` key still parses — folded into character (#98).
    raw = "---\nrole: Writer\nskills: [memory]\ntools: []\npersonalia: |\n  Editor.\n---\n"
    r = client.post("/agents", json={"name": "writer", "raw": raw}, headers=AUTH)
    assert r.status_code == 200
    got = client.get("/agents/writer", headers=AUTH).json()
    assert got["role"] == "Writer" and got["skills"] == ["memory"]
    assert "Editor." in got["character"]


def test_agent_bot_fields_persist(tmp_path) -> None:
    # Per-agent Telegram bot (#29): token + ACL survive the round-trip; the ACL
    # is parsed from a comma-separated string into ints; the token is REDACTED on
    # read (a secret, like the global Telegram token) but stored in full.
    client, _ = _client(tmp_path)
    r = client.post(
        "/agents",
        json={
            "name": "coach",
            "role": "Coach",
            "bot_token": "123456:ABC-DEF",
            "allowed_user_ids": "111, 222",
        },
        headers=AUTH,
    )
    assert r.status_code == 200
    got = client.get("/agents/coach", headers=AUTH).json()
    # Redacted on read, but head/tail prove the full value reached storage.
    assert "***" in got["bot_token"]
    assert got["bot_token"].startswith("1234") and got["bot_token"].endswith("-DEF")
    assert got["bot_token"] != "123456:ABC-DEF"
    assert "123456:ABC-DEF" not in got["markdown"]  # not leaked via the raw view either
    assert got["allowed_user_ids"] == [111, 222]


def test_agent_group_chat_persists(tmp_path) -> None:
    # #133: per-agent group-room settings round-trip; missing sub-flags default on,
    # and a disabled config is normalised back to {} (the off default).
    client, _ = _client(tmp_path)
    r = client.post(
        "/agents",
        json={
            "name": "coach",
            "role": "Coach",
            "group_chat": {"enabled": True, "reply_when_addressed_only": False},
        },
        headers=AUTH,
    )
    assert r.status_code == 200
    got = client.get("/agents/coach", headers=AUTH).json()
    assert got["group_chat"] == {
        "enabled": True,
        "reply_when_addressed_only": False,
        "ignore_bots": True,
        "transcribe_unaddressed_voice": True,
    }

    client.post(
        "/agents",
        json={"name": "coach", "role": "Coach", "group_chat": {"enabled": False}},
        headers=AUTH,
    )
    assert client.get("/agents/coach", headers=AUTH).json()["group_chat"] == {}


def test_agent_tool_config_persists(tmp_path) -> None:
    # Per-agent tool identity config (#93) survives the round-trip.
    client, _ = _client(tmp_path)
    tc = {"gh": {"enabled": True}, "browser": {"enabled": True, "profile": "hop"}}
    r = client.post(
        "/agents", json={"name": "hopper", "role": "Coder", "tool_config": tc}, headers=AUTH
    )
    assert r.status_code == 200
    got = client.get("/agents/hopper", headers=AUTH).json()
    assert got["tool_config"] == tc


def test_agent_gh_token_without_vault_errors(tmp_path) -> None:
    # No infra vault configured → setting a per-agent token is refused, not
    # silently dropped (so the user knows to configure a master key first).
    client, _ = _client(tmp_path)
    r = client.post("/agents", json={"name": "x", "gh_token": "ghp_abc"}, headers=AUTH)
    assert r.status_code == 400
    assert "master key" in r.text.lower()


def test_agent_gh_token_written_to_infra_vault(tmp_path) -> None:
    # With an infra vault wired, a per-agent token lands in it under the
    # namespaced name and never appears in the agent record (#93).
    import asyncio

    from core.secret_store import SecretStore
    from core.tools import gh_token_secret_name
    from core.vault import InfraVault

    store = SecretStore(db_path=str(tmp_path / "config.db"), infra_vault=InfraVault("machine-key"))
    agent = _AgentStub()
    app, _ = create_admin_app(
        AgentState(agent=cast(Any, agent)),
        cast(ConfigStore, _Store(tmp_path)),
        secret_store=store,
    )
    client = TestClient(app)
    r = client.post(
        "/agents",
        json={"name": "hopper", "tool_config": {"gh": {"enabled": True}}, "gh_token": "ghp_xyz"},
        headers=AUTH,
    )
    assert r.status_code == 200
    stored = asyncio.run(store.get_infra_secret(gh_token_secret_name("hopper")))
    assert stored == "ghp_xyz"
    got = client.get("/agents/hopper", headers=AUTH).json()
    assert "ghp_xyz" not in got["markdown"]  # token never in the agent doc


def test_agent_editor_renders_tool_identities(tmp_path) -> None:
    # The editor page renders the Tool identities card when a tool is enabled.
    client, _ = _client(tmp_path)
    client.post("/agents", json={"name": "hopper"}, headers=AUTH)
    r = client.get("/admin/agents/hopper", headers=AUTH)
    assert r.status_code == 200
    assert "Tool identities" in r.text


def test_agent_editor_offers_vault_token_source(tmp_path) -> None:
    # With gh enabled + an infra vault, the gh card offers reusing a vault secret
    # as the agent's token (#93), seeded with existing infra secret names.
    from core.secret_store import SecretStore
    from core.vault import InfraVault

    store = SecretStore(db_path=str(tmp_path / "config.db"), infra_vault=InfraVault("machine-key"))
    asyncio_run = __import__("asyncio").run
    asyncio_run(store.set_infra_secret("SHARED_PAT", "ghp_shared"))
    backing = _Store(tmp_path)
    backing._data["tools.gh.enabled"] = "true"
    agent = _AgentStub()
    app, _ = create_admin_app(
        AgentState(agent=cast(Any, agent)), cast(ConfigStore, backing), secret_store=store
    )
    client = TestClient(app)
    client.post("/agents", json={"name": "hopper"}, headers=AUTH)
    r = client.get("/admin/agents/hopper", headers=AUTH)
    assert r.status_code == 200
    assert "Token source" in r.text
    assert "SHARED_PAT" in r.text  # existing infra secret offered in the dropdown
    # Explicit PAT/App identity selector + per-agent App fields (#111).
    assert "GitHub identity" in r.text
    assert "Installation ID" in r.text


def test_partial_agents_renders(tmp_path) -> None:
    client, _ = _client(tmp_path)
    r = client.get("/partials/agents", headers=AUTH)
    assert r.status_code == 200
    # The seeded default renders with its badge in the agent list (#115 flw).
    assert "Default" in r.text and "assistant" in r.text


def test_agent_rename_cascades(tmp_path) -> None:
    """Renaming a slug repoints the agent row, per-chat bindings, the per-agent
    bot channel and its shares, private memory scope and jobs (#69)."""
    import asyncio

    import aiosqlite

    from core.history import ConversationHistory, WebShare
    from core.job_store import JobStore
    from core.memory import MemoryStore
    from core.subagents import SubagentRun

    client, agent = _client(tmp_path)
    history_db = str(tmp_path / "history.db")
    memory_db = str(tmp_path / "memory.db")
    agent.job_store = JobStore(db_path=str(tmp_path / "jobs.db"))

    assert (
        client.post("/agents", json={"name": "coach", "role": "Coach"}, headers=AUTH).status_code
        == 200
    )

    async def seed() -> tuple[str, str]:
        h = ConversationHistory(db_path=history_db)
        await h.set_chat_agent("telegram", "u1", "coach", "")  # default-bot binding
        await h.add_turn("telegram:coach", "u1", "user", "hi")  # the bot's own channel
        await h.start_subagent_chat(
            SubagentRun(
                run_id="sub_coach",
                agent="coach",
                task="exercise plan",
                origin_channel="telegram:coach",
                origin_user_id="u1",
            )
        )
        await h.save_subagent_payload("sub_coach", {"system": "coach prompt"})
        m = MemoryStore(db_path=memory_db)
        await m._ensure_schema()
        async with aiosqlite.connect(memory_db) as db:
            await db.execute(
                "INSERT INTO long_term (category, subject, content, scope) "
                "VALUES ('pref','s','c','coach')"
            )
            await db.commit()
        await agent.job_store.upsert_job("j1", task="t", channel="telegram:coach", agent="coach")
        return (
            await h.web_token("telegram:coach", "u1"),
            await h.web_token("telegram:coach", "u1", include_subagents=True),
        )

    main_token, tree_token = asyncio.run(seed())
    main_url, tree_url = f"/t/{main_token}", f"/t/{tree_token}"
    assert main_token != tree_token

    r = client.post("/agents/rename", json={"old": "coach", "new": "trainer"}, headers=AUTH)
    assert r.status_code == 200
    assert client.get("/agents/coach", headers=AUTH).status_code == 404
    assert client.get("/agents/trainer", headers=AUTH).status_code == 200
    assert agent.scheduler.reloads == 1  # live scheduler re-registered the renamed job

    main_feed = client.get(f"{main_url}/messages").json()
    tree_feed = client.get(f"{tree_url}/messages").json()
    assert [entry["text"] for entry in main_feed["entries"]] == ["hi"]
    assert [entry["text"] for entry in tree_feed["entries"]] == ["hi"]
    assert main_feed["links"] == []
    assert client.get(f"{main_url}/subagents/sub_coach/messages").status_code == 404
    child_url = f"{tree_url}/subagents/sub_coach"
    assert f'href="{child_url}"' in client.get(tree_url).text
    assert client.get(child_url).status_code == 200
    child_entries = client.get(f"{child_url}/messages").json()["entries"]
    assert [entry["text"] for entry in child_entries] == ["exercise plan"]

    async def check() -> None:
        h = ConversationHistory(db_path=history_db)
        assert await h.get_chat_agent("telegram", "u1", "") == "trainer"
        async with aiosqlite.connect(history_db) as db:
            cur = await db.execute("SELECT channel FROM conversation_turns WHERE user_id='u1'")
            assert [row[0] for row in await cur.fetchall()] == ["telegram:trainer"]
        async with aiosqlite.connect(memory_db) as db:
            cur = await db.execute("SELECT scope FROM long_term")
            assert [row[0] for row in await cur.fetchall()] == ["trainer"]
        job = await agent.job_store.get_job("j1")
        assert job["agent"] == "trainer" and job["channel"] == "telegram:trainer"
        origin = ("telegram:trainer", "u1", "")
        assert await h.resolve_web_token(main_token) == WebShare(origin, False)
        assert await h.resolve_web_token(tree_token) == WebShare(origin, True)
        assert await h.web_token(*origin) == main_token
        assert await h.web_token(*origin, include_subagents=True) == tree_token
        assert await h.list_subagent_chats(("telegram:coach", "u1", "")) == []
        [run] = await h.list_subagent_chats(origin)
        assert run["run_id"] == "sub_coach"
        assert (await h.subagent_transcript_rows("sub_coach"))[0]["payload"]["content"] == (
            "exercise plan"
        )
        assert await h.get_subagent_payload(*origin, "sub_coach") == {"system": "coach prompt"}
        await h.clear(*origin)
        assert await h.list_subagent_chats(origin) == []
        assert await h.subagent_transcript_rows("sub_coach") == []

    asyncio.run(check())


@pytest.mark.parametrize("shared_slugs", [("coach",), ("trainer",), ("coach", "trainer")])
def test_agent_rename_rejects_merging_shared_chats(tmp_path, shared_slugs) -> None:
    import asyncio

    from core.history import ConversationHistory
    from core.job_store import JobStore

    client, agent = _client(tmp_path)
    agent.job_store = JobStore(db_path=str(tmp_path / "jobs.db"))
    for slug in ("coach", "trainer"):
        assert client.post("/agents", json={"name": slug}, headers=AUTH).status_code == 200

    async def seed() -> dict[str, str]:
        history = ConversationHistory(db_path=str(tmp_path / "history.db"))
        for slug in ("coach", "trainer"):
            await history.add_turn(f"telegram:{slug}", "u1", "user", slug, "c1")
        return {
            slug: await history.web_token(f"telegram:{slug}", "u1", "c1", include_subagents=True)
            for slug in shared_slugs
        }

    shares = asyncio.run(seed())
    assert client.post("/agents/delete", json={"name": "trainer"}, headers=AUTH).status_code == 200
    response = client.post("/agents/rename", json={"old": "coach", "new": "trainer"}, headers=AUTH)
    assert response.status_code == 409
    assert "transcript share" in response.json()["detail"]
    assert client.get("/agents/coach", headers=AUTH).status_code == 200
    assert client.get("/agents/trainer", headers=AUTH).status_code == 404
    for slug, token in shares.items():
        entries = client.get(f"/t/{token}/messages").json()["entries"]
        assert [entry["text"] for entry in entries] == [slug]


def test_agent_create_rejects_bad_slug(tmp_path) -> None:
    # The slug guard applies to the create path too, so a malformed slug can't be
    # introduced and then break channel/URL routing (#69).
    client, _ = _client(tmp_path)
    for bad in ("te:am", "my agent", "has/slash", ""):
        r = client.post("/agents", json={"name": bad, "role": "X"}, headers=AUTH)
        assert r.status_code == 400, bad


def test_agent_rename_validation(tmp_path) -> None:
    client, _ = _client(tmp_path)
    client.post("/agents", json={"name": "coach", "role": "C"}, headers=AUTH)
    client.post("/agents", json={"name": "writer", "role": "W"}, headers=AUTH)

    # Collision with an existing slug → 409.
    assert (
        client.post(
            "/agents/rename", json={"old": "coach", "new": "writer"}, headers=AUTH
        ).status_code
        == 409
    )
    # Illegal characters (the ':' would break channel routing) → 400.
    assert (
        client.post(
            "/agents/rename", json={"old": "coach", "new": "te:am"}, headers=AUTH
        ).status_code
        == 400
    )
    # Unknown source slug → 404.
    assert (
        client.post("/agents/rename", json={"old": "ghost", "new": "x"}, headers=AUTH).status_code
        == 404
    )
    # Renaming to the same slug is a harmless no-op.
    assert (
        client.post(
            "/agents/rename", json={"old": "coach", "new": "coach"}, headers=AUTH
        ).status_code
        == 200
    )


# --- #115 follow-up: the fallback default is a normal agent flagged is_default ---


def test_default_seeded_and_flagged(tmp_path) -> None:
    client, _ = _client(tmp_path)
    agents = {a["name"]: a for a in client.get("/agents", headers=AUTH).json()["agents"]}
    assert "assistant" in agents and agents["assistant"]["is_default"] is True
    # The tab badges the default and offers "Make default" on others.
    tab = client.get("/partials/agents", headers=AUTH).text
    assert "Default" in tab and "Make default" not in tab  # only agent so far is the default


def test_make_default_moves_the_flag(tmp_path) -> None:
    client, _ = _client(tmp_path)
    client.post("/agents", json={"name": "coach"}, headers=AUTH)
    assert client.post("/agents/default", json={"name": "coach"}, headers=AUTH).status_code == 200
    flagged = [
        a["name"] for a in client.get("/agents", headers=AUTH).json()["agents"] if a["is_default"]
    ]
    assert flagged == ["coach"]  # exactly one, reassigned off "assistant"


def test_make_default_rejects_empty_and_unknown(tmp_path) -> None:
    client, _ = _client(tmp_path)
    assert client.post("/agents/default", json={"name": ""}, headers=AUTH).status_code == 400
    assert client.post("/agents/default", json={"name": "ghost"}, headers=AUTH).status_code == 404


def test_default_is_deletable_and_renamable(tmp_path) -> None:
    # No magic slug: the default renames and deletes like any agent, flag included.
    client, _ = _client(tmp_path)
    assert (
        client.post(
            "/agents/rename", json={"old": "assistant", "new": "aria"}, headers=AUTH
        ).status_code
        == 200
    )
    assert client.get("/agents/aria", headers=AUTH).json()["is_default"] is True  # flag traveled
    assert client.post("/agents/delete", json={"name": "aria"}, headers=AUTH).status_code == 200


def test_kill_switch_enable_disable(tmp_path) -> None:
    client, _ = _client(tmp_path)
    client.post("/agents", json={"name": "coach"}, headers=AUTH)
    # Disable via hx-vals (form-encoded): the string "false" must DISABLE, not
    # re-enable (bool("false") is truthy — the route parses the string).
    r = client.post("/agents/enabled", data={"name": "coach", "enabled": "false"}, headers=AUTH)
    assert r.status_code == 200
    assert client.get("/agents/coach", headers=AUTH).json()["enabled"] is False
    assert "Off" in r.text and "Enable" in r.text  # badge + re-enable action shown
    # Re-enable.
    client.post("/agents/enabled", data={"name": "coach", "enabled": "true"}, headers=AUTH)
    assert client.get("/agents/coach", headers=AUTH).json()["enabled"] is True

    # Unknown agent → 404; empty name → 400.
    def _toggle(nm):
        return client.post("/agents/enabled", json={"name": nm, "enabled": False}, headers=AUTH)

    assert _toggle("ghost").status_code == 404
    assert _toggle("").status_code == 400


def test_agent_llm_override_roundtrip_and_editor(tmp_path) -> None:
    # Per-agent LLM override: saved via the API, normalised, echoed back, and
    # surfaced in the editor (LLM tab) + the list badge.
    client, _ = _client(tmp_path)
    r = client.post(
        "/agents",
        json={
            "name": "senior",
            "llm": {
                "provider": "Anthropic",
                "model": "claude-4-6-opus",
                "thinking_level": "high",
                "max_tokens": "32000",
                "temperature": 0.2,
            },
        },
        headers=AUTH,
    )
    assert r.status_code == 200
    got = client.get("/agents/senior", headers=AUTH).json()["llm"]
    assert got == {
        "provider": "anthropic",
        "model": "claude-4-6-opus",
        "thinking_level": "high",
        "max_tokens": 32000,
        "temperature": 0.2,
    }
    # No override = {} (inherit) — and junk never persists.
    client.post("/agents", json={"name": "junior", "llm": {"temperature": 99}}, headers=AUTH)
    assert client.get("/agents/junior", headers=AUTH).json()["llm"] == {}

    page = client.get("/admin/agents/senior", headers=AUTH).text
    assert "Custom LLM settings for this agent" in page  # LLM tab renders
    assert "claude-4-6-opus" in page  # stored override seeds the controls
    # The provider <select> re-asserts the saved value per option (#317): an
    # x-for select drops it at init, and a dropped provider means the next save
    # silently strips the override.
    assert ':selected="p.value === llmProvider"' in page
    listing = client.get("/partials/agents", headers=AUTH).text
    assert "🧠 claude-4-6-opus" in listing  # list badge shows the model
