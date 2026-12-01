"""Conversation history — persists user/assistant turns in SQLite.

Supports two modes:
- **injection**: windowed history replayed as native alternating messages.
- **session**: sticky session per (channel, user_id, chat_id) — full message array
  persisted and kept in memory for cache-friendly LLM calls.

Sessions are keyed by (channel, user_id, chat_id) so that the same user
talking in different chats (e.g. private vs. group) gets separate histories.
"""

from __future__ import annotations

import json
import logging
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import aiosqlite
from pydantic_core import to_json

if TYPE_CHECKING:
    from core.subagents import SubagentRun

log = logging.getLogger(__name__)

_SCHEMA = """\
CREATE TABLE IF NOT EXISTS conversation_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    channel TEXT NOT NULL,
    user_id TEXT NOT NULL,
    chat_id TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at DATETIME DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_turns_lookup
    ON conversation_turns(channel, user_id, chat_id, created_at);
CREATE TABLE IF NOT EXISTS session_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    channel TEXT NOT NULL,
    user_id TEXT NOT NULL,
    chat_id TEXT NOT NULL DEFAULT '',
    message TEXT NOT NULL,
    created_at DATETIME DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_session_lookup
    ON session_messages(channel, user_id, chat_id, id);
CREATE TABLE IF NOT EXISTS session_system (
    channel TEXT NOT NULL,
    user_id TEXT NOT NULL,
    chat_id TEXT NOT NULL DEFAULT '',
    system TEXT NOT NULL,
    created_at DATETIME DEFAULT (datetime('now')),
    PRIMARY KEY (channel, user_id, chat_id)
);
CREATE TABLE IF NOT EXISTS chat_agent (
    channel TEXT NOT NULL,
    user_id TEXT NOT NULL,
    chat_id TEXT NOT NULL DEFAULT '',
    agent TEXT NOT NULL,
    created_at DATETIME DEFAULT (datetime('now')),
    updated_at DATETIME DEFAULT (datetime('now')),
    PRIMARY KEY (channel, user_id, chat_id)
);
CREATE TABLE IF NOT EXISTS web_tokens (
    token TEXT PRIMARY KEY,
    channel TEXT NOT NULL,
    user_id TEXT NOT NULL,
    chat_id TEXT NOT NULL DEFAULT '',
    created_at DATETIME DEFAULT (datetime('now')),
    UNIQUE (channel, user_id, chat_id)
);
CREATE TABLE IF NOT EXISTS web_subagent_tokens (
    token TEXT PRIMARY KEY,
    channel TEXT NOT NULL,
    user_id TEXT NOT NULL,
    chat_id TEXT NOT NULL,
    UNIQUE (channel, user_id, chat_id)
);
CREATE TABLE IF NOT EXISTS subagent_chats (
    run_id TEXT PRIMARY KEY,
    channel TEXT NOT NULL,
    user_id TEXT NOT NULL,
    chat_id TEXT NOT NULL,
    label TEXT NOT NULL,
    task TEXT NOT NULL,
    started_at TEXT NOT NULL DEFAULT (datetime('now')),
    payload TEXT
);
CREATE INDEX IF NOT EXISTS idx_subagent_chats_origin
    ON subagent_chats(channel, user_id, chat_id, started_at);
CREATE TABLE IF NOT EXISTS subagent_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES subagent_chats(run_id) ON DELETE CASCADE,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_subagent_messages_run ON subagent_messages(run_id, id);
"""

# Migrations applied after initial schema creation.
# Each entry is (description, SQL) — only runs if the column/index is missing.
_MIGRATIONS = [
    (
        "add chat_id to conversation_turns",
        "ALTER TABLE conversation_turns ADD COLUMN chat_id TEXT NOT NULL DEFAULT ''",
    ),
    (
        "add chat_id to session_messages",
        "ALTER TABLE session_messages ADD COLUMN chat_id TEXT NOT NULL DEFAULT ''",
    ),
    (
        "create idx_turns_lookup_v2",
        "CREATE INDEX IF NOT EXISTS idx_turns_lookup_v2 "
        "ON conversation_turns(channel, user_id, chat_id, created_at)",
    ),
    (
        "create idx_session_lookup_v2",
        "CREATE INDEX IF NOT EXISTS idx_session_lookup_v2 "
        "ON session_messages(channel, user_id, chat_id, id)",
    ),
]


def _loads(raw: str) -> Any:
    """Parse a stored JSON payload, falling back to the raw string if it isn't JSON."""
    try:
        return json.loads(raw)
    except TypeError, ValueError:
        return raw


def _session_transcript_rows(rows: list) -> list[dict[str, Any]]:
    return [
        {"id": rid, "source": "session", "role": "", "payload": _loads(payload), "created_at": at}
        for rid, payload, at in rows
    ]


@dataclass(frozen=True)
class WebShare:
    origin: tuple[str, str, str]
    include_subagents: bool


class WebShareRenameConflict(ValueError):
    """Renaming the bot channel would merge conversations covered by a share."""


class ConversationHistory:
    """Stores and retrieves conversation turns per user+channel+chat."""

    def __init__(self, db_path: str = "data/history.db", max_turns: int = 20):
        self.db_path = db_path
        self.max_turns = max_turns
        self._ready = False
        # In-memory cache for sticky sessions: {(channel, user_id, chat_id): [message_dicts]}
        self._sessions: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        # In-memory cache for the static system prompt snapshot per session.
        self._session_system: dict[tuple[str, str, str], str] = {}

    async def _ensure_schema(self) -> None:
        if self._ready:
            return
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            # #115: rename the legacy per-chat binding table + column (persona →
            # agent) in place BEFORE the CREATE IF NOT EXISTS, so an upgraded DB
            # keeps its bindings instead of orphaning them under a fresh table.
            for sql in (
                "ALTER TABLE chat_persona RENAME TO chat_agent",
                "ALTER TABLE chat_agent RENAME COLUMN persona TO agent",
            ):
                try:
                    await db.execute(sql)
                    await db.commit()
                except Exception:
                    pass  # fresh DB or already renamed
            await db.executescript(_SCHEMA)
            # Run migrations for existing databases that lack the chat_id column.
            for desc, sql in _MIGRATIONS:
                try:
                    await db.execute(sql)
                    await db.commit()
                except Exception:
                    pass  # Column/index already exists
        self._ready = True

    # -------------------------------------------------------------------
    # Injection mode — windowed history as native messages
    # -------------------------------------------------------------------

    async def get_messages(self, channel: str, user_id: str, chat_id: str = "") -> list[dict]:
        """Return the last *max_turns* user-assistant **pairs** with timestamps.

        Each returned dict has ``role``, ``content`` and ``created_at`` keys.
        The limit is applied to *pairs* (not individual rows) so the history
        never starts with an orphaned assistant reply.
        """
        await self._ensure_schema()
        # We select the N most-recent *user* rows by id and then grab every
        # row whose id >= the smallest of those.  Because the assistant reply
        # is always inserted right after the user message, this guarantees we
        # never slice in the middle of a pair.
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                SELECT role, content, created_at FROM conversation_turns
                WHERE channel = ? AND user_id = ? AND chat_id = ?
                  AND id >= (
                      SELECT MIN(id) FROM (
                          SELECT id
                          FROM conversation_turns
                          WHERE channel = ? AND user_id = ? AND chat_id = ? AND role = 'user'
                          ORDER BY id DESC
                          LIMIT ?
                      )
                  )
                ORDER BY id ASC
                """,
                (channel, user_id, chat_id, channel, user_id, chat_id, self.max_turns),
            )
            rows = await cursor.fetchall()

        return [
            {"role": role, "content": json.loads(content), "created_at": created_at}
            for role, content, created_at in rows
        ]

    async def add_turn(
        self, channel: str, user_id: str, role: str, content: str, chat_id: str = ""
    ) -> None:
        """Store a single message (user or assistant text)."""
        await self._ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO conversation_turns (channel, user_id, chat_id, role, content) "
                "VALUES (?, ?, ?, ?, ?)",
                (channel, user_id, chat_id, role, json.dumps(content)),
            )
            await db.commit()

    async def clear(self, channel: str, user_id: str, chat_id: str = "") -> None:
        """Clear the chat's injection, session and subagent history."""
        await self._ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA foreign_keys = ON")
            await db.execute(
                "DELETE FROM conversation_turns WHERE channel = ? AND user_id = ? AND chat_id = ?",
                (channel, user_id, chat_id),
            )
            await db.execute(
                "DELETE FROM session_messages WHERE channel = ? AND user_id = ? AND chat_id = ?",
                (channel, user_id, chat_id),
            )
            await db.execute(
                "DELETE FROM session_system WHERE channel = ? AND user_id = ? AND chat_id = ?",
                (channel, user_id, chat_id),
            )
            await db.execute(
                "DELETE FROM subagent_chats WHERE channel = ? AND user_id = ? AND chat_id = ?",
                (channel, user_id, chat_id),
            )
            await db.commit()
        # Clear in-memory session cache
        self._sessions.pop((channel, user_id, chat_id), None)
        self._session_system.pop((channel, user_id, chat_id), None)

    # -------------------------------------------------------------------
    # Session mode — sticky session per (channel, user_id, chat_id)
    # -------------------------------------------------------------------

    async def get_session(
        self, channel: str, user_id: str, chat_id: str = ""
    ) -> list[dict[str, Any]]:
        """Return the full session message array for a (channel, user_id, chat_id) triple.

        Loads from SQLite on first access, then serves from in-memory cache.
        """
        await self._ensure_schema()
        key = (channel, user_id, chat_id)
        if key not in self._sessions:
            # Load from DB
            async with aiosqlite.connect(self.db_path) as db:
                cursor = await db.execute(
                    "SELECT message FROM session_messages "
                    "WHERE channel = ? AND user_id = ? AND chat_id = ? ORDER BY id ASC",
                    (channel, user_id, chat_id),
                )
                rows = await cursor.fetchall()
            self._sessions[key] = [json.loads(row[0]) for row in rows]
        return self._sessions[key]

    async def append_session_message(
        self, channel: str, user_id: str, message: dict[str, Any], chat_id: str = ""
    ) -> None:
        """Append a message to the sticky session and persist it."""
        await self._ensure_schema()
        key = (channel, user_id, chat_id)
        # Ensure the in-memory cache is loaded
        if key not in self._sessions:
            await self.get_session(channel, user_id, chat_id)
        self._sessions[key].append(message)
        # Persist
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO session_messages (channel, user_id, chat_id, message) "
                "VALUES (?, ?, ?, ?)",
                (channel, user_id, chat_id, json.dumps(message)),
            )
            await db.commit()

    async def append_session_messages(
        self,
        channel: str,
        user_id: str,
        messages: list[dict[str, Any]],
        chat_id: str = "",
    ) -> None:
        """Append multiple messages to the sticky session and persist them."""
        if not messages:
            return
        await self._ensure_schema()
        key = (channel, user_id, chat_id)
        if key not in self._sessions:
            await self.get_session(channel, user_id, chat_id)
        self._sessions[key].extend(messages)
        async with aiosqlite.connect(self.db_path) as db:
            await db.executemany(
                "INSERT INTO session_messages (channel, user_id, chat_id, message) "
                "VALUES (?, ?, ?, ?)",
                [(channel, user_id, chat_id, json.dumps(m)) for m in messages],
            )
            await db.commit()

    async def replace_session(
        self,
        channel: str,
        user_id: str,
        messages: list[dict[str, Any]],
        chat_id: str = "",
    ) -> None:
        """Atomically replace a session's messages (used by compaction).

        Rewrites both the in-memory cache and the persisted ``session_messages``
        rows. The system-prompt snapshot is left untouched.
        """
        await self._ensure_schema()
        key = (channel, user_id, chat_id)
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "DELETE FROM session_messages WHERE channel = ? AND user_id = ? AND chat_id = ?",
                (channel, user_id, chat_id),
            )
            await db.executemany(
                "INSERT INTO session_messages (channel, user_id, chat_id, message) "
                "VALUES (?, ?, ?, ?)",
                [(channel, user_id, chat_id, json.dumps(m)) for m in messages],
            )
            await db.commit()
            self._sessions[key] = list(messages)

    async def append_to_last_turn(
        self,
        channel: str,
        user_id: str,
        role: str,
        suffix: str,
        chat_id: str = "",
        max_len: int | None = None,
    ) -> bool:
        """Append ``suffix`` to the most recent turn iff it has ``role`` and text
        content. Returns False when there is no such turn (caller adds a fresh one).

        Used to fold an out-of-band assistant message (a background subagent's
        result) into the trailing assistant turn so the replayed history keeps
        strict user/assistant alternation. (injection mode)

        ``max_len`` refuses the fold (returns False) once the turn would exceed
        that many characters, so a long run of folded turns can't grow one row
        without bound — the caller then starts a fresh turn (#30).
        """
        await self._ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT id, role, content FROM conversation_turns "
                "WHERE channel = ? AND user_id = ? AND chat_id = ? ORDER BY id DESC LIMIT 1",
                (channel, user_id, chat_id),
            )
            row = await cursor.fetchone()
            if not row or row["role"] != role:
                return False
            content = json.loads(row["content"])
            if not isinstance(content, str):
                return False
            if max_len is not None and len(content) + len(suffix) > max_len:
                return False
            await db.execute(
                "UPDATE conversation_turns SET content = ? WHERE id = ?",
                (json.dumps(content + suffix), row["id"]),
            )
            await db.commit()
        return True

    async def append_to_last_session_message(
        self,
        channel: str,
        user_id: str,
        suffix: str,
        chat_id: str = "",
        role: str = "assistant",
        text_only: bool = False,
        max_len: int | None = None,
    ) -> bool:
        """Session-mode counterpart of :meth:`append_to_last_turn`: fold ``suffix``
        into the last session message iff it has ``role``. Returns False otherwise.

        ``text_only`` refuses to fold into a non-string (list) content — used by
        the silent group-record path so it never mutates a structured message such
        as an in-flight Anthropic ``tool_result`` turn (#30). ``max_len`` bounds
        the folded turn's growth like :meth:`append_to_last_turn`.
        """
        await self._ensure_schema()
        key = (channel, user_id, chat_id)
        if key not in self._sessions:
            await self.get_session(channel, user_id, chat_id)
        session = self._sessions[key]
        if not session or session[-1].get("role") != role:
            return False
        msg = session[-1]
        content = msg.get("content")
        if isinstance(content, str):
            if max_len is not None and len(content) + len(suffix) > max_len:
                return False
            msg["content"] = content + suffix
        elif isinstance(content, list):
            if text_only:
                return False
            content.append({"type": "text", "text": suffix})
        else:
            return False
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT id FROM session_messages "
                "WHERE channel = ? AND user_id = ? AND chat_id = ? ORDER BY id DESC LIMIT 1",
                (channel, user_id, chat_id),
            )
            row = await cursor.fetchone()
            if row:
                await db.execute(
                    "UPDATE session_messages SET message = ? WHERE id = ?",
                    (json.dumps(msg), row[0]),
                )
                await db.commit()
        return True

    async def clear_session(self, channel: str, user_id: str, chat_id: str = "") -> None:
        """Clear the chat's sticky session and subagent history."""
        await self._ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA foreign_keys = ON")
            await db.execute(
                "DELETE FROM session_messages WHERE channel = ? AND user_id = ? AND chat_id = ?",
                (channel, user_id, chat_id),
            )
            await db.execute(
                "DELETE FROM session_system WHERE channel = ? AND user_id = ? AND chat_id = ?",
                (channel, user_id, chat_id),
            )
            await db.execute(
                "DELETE FROM subagent_chats WHERE channel = ? AND user_id = ? AND chat_id = ?",
                (channel, user_id, chat_id),
            )
            await db.commit()
        self._sessions.pop((channel, user_id, chat_id), None)
        self._session_system.pop((channel, user_id, chat_id), None)

    # -------------------------------------------------------------------
    # Session mode — static system prompt snapshot
    # -------------------------------------------------------------------

    async def get_session_system(self, channel: str, user_id: str, chat_id: str = "") -> str | None:
        """Return the cached static system prompt for a session, or None if unset.

        The system prompt is snapshotted once at the start of a session (after a
        ``/new``) and reused for every subsequent turn, so the static content is
        only built/sent once instead of being rebuilt each turn.
        """
        await self._ensure_schema()
        key = (channel, user_id, chat_id)
        if key in self._session_system:
            return self._session_system[key]
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT system FROM session_system "
                "WHERE channel = ? AND user_id = ? AND chat_id = ?",
                (channel, user_id, chat_id),
            )
            row = await cursor.fetchone()
        if row is None:
            return None
        self._session_system[key] = row[0]
        return row[0]

    async def set_session_system(
        self, channel: str, user_id: str, system: str, chat_id: str = ""
    ) -> None:
        """Persist the static system prompt snapshot for a session."""
        await self._ensure_schema()
        self._session_system[(channel, user_id, chat_id)] = system
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO session_system (channel, user_id, chat_id, system) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(channel, user_id, chat_id) DO UPDATE SET system = excluded.system",
                (channel, user_id, chat_id, system),
            )
            await db.commit()

    async def clear_session_system(self, channel: str, user_id: str, chat_id: str = "") -> None:
        """Drop just the snapshotted system prompt for a session (keep messages).

        Used when the bound agent changes mid-session so the next turn rebuilds
        the static prompt with the new identity without wiping the conversation.
        """
        await self._ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "DELETE FROM session_system WHERE channel = ? AND user_id = ? AND chat_id = ?",
                (channel, user_id, chat_id),
            )
            await db.commit()
        self._session_system.pop((channel, user_id, chat_id), None)

    # -------------------------------------------------------------------
    # Per-chat agent binding — (channel, user_id, chat_id) -> agent name
    # -------------------------------------------------------------------

    async def get_chat_agent(self, channel: str, user_id: str, chat_id: str = "") -> str | None:
        """Return the agent name bound to this triple, or None if unbound.

        Not cached: a primary-key lookup per turn is cheap, and skipping the
        cache avoids staleness when the binding is changed from the admin UI on
        a different store instance.
        """
        await self._ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT agent FROM chat_agent WHERE channel = ? AND user_id = ? AND chat_id = ?",
                (channel, user_id, chat_id),
            )
            row = await cursor.fetchone()
        return row[0] if row else None

    async def set_chat_agent(
        self, channel: str, user_id: str, agent: str, chat_id: str = ""
    ) -> None:
        """Bind a (channel, user_id, chat_id) triple to an agent name (upsert)."""
        await self._ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO chat_agent (channel, user_id, chat_id, agent) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(channel, user_id, chat_id) DO UPDATE SET "
                "agent = excluded.agent, updated_at = datetime('now')",
                (channel, user_id, chat_id, agent),
            )
            await db.commit()

    async def clear_chat_agent(self, channel: str, user_id: str, chat_id: str = "") -> None:
        """Remove a per-chat agent binding (revert to global/default identity)."""
        await self._ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "DELETE FROM chat_agent WHERE channel = ? AND user_id = ? AND chat_id = ?",
                (channel, user_id, chat_id),
            )
            await db.commit()

    async def bind_chat_agent(self, channel: str, user_id: str, chat_id: str, agent: str) -> None:
        """Bind (or, with an empty name, unbind) a chat to an agent.

        Drops the snapshotted session system prompt so a new identity takes effect
        on the next turn without wiping the conversation (in injection mode there
        is no snapshot, so the clear is a harmless no-op). Call this on the running
        agent's history instance so its ``_session_system`` cache is the one that
        gets cleared.
        """
        name = (agent or "").strip()
        if name:
            await self.set_chat_agent(channel, user_id, name, chat_id)
        else:
            await self.clear_chat_agent(channel, user_id, chat_id)
        await self.clear_session_system(channel, user_id, chat_id)

    async def rename_agent(self, old: str, new: str) -> None:
        """Repoint everything keyed by an agent slug after it is renamed (#69).

        Two kinds of reference move: the ``chat_agent.agent`` binding value,
        and the ``telegram:<slug>`` channel that a per-agent bot's turns,
        session, subagent history, bindings, and transcript shares use (#29).
        """
        await self._ensure_schema()
        old_ch, new_ch = f"telegram:{old}", f"telegram:{new}"
        async with aiosqlite.connect(self.db_path) as db:
            # A deleted bot can leave history at the destination slug. Reject
            # a merge that would give an existing share access to both histories.
            await db.execute("BEGIN IMMEDIATE")
            async with db.execute(
                """
                WITH origins AS (
                    SELECT channel, user_id, chat_id, 0 AS shared FROM conversation_turns
                    WHERE channel IN (:old, :new)
                    UNION ALL
                    SELECT channel, user_id, chat_id, 0 FROM session_messages
                    WHERE channel IN (:old, :new)
                    UNION ALL
                    SELECT channel, user_id, chat_id, 0 FROM subagent_chats
                    WHERE channel IN (:old, :new)
                    UNION ALL
                    SELECT channel, user_id, chat_id, 1 FROM web_tokens
                    WHERE channel IN (:old, :new)
                    UNION ALL
                    SELECT channel, user_id, chat_id, 1 FROM web_subagent_tokens
                    WHERE channel IN (:old, :new)
                )
                SELECT 1 FROM origins GROUP BY user_id, chat_id
                HAVING MIN(channel) <> MAX(channel) AND MAX(shared) = 1
                LIMIT 1
                """,
                {"old": old_ch, "new": new_ch},
            ) as cursor:
                if await cursor.fetchone():
                    raise WebShareRenameConflict(
                        "The requested slug has an overlapping conversation with a transcript "
                        "share. Choose a different slug."
                    )
            await db.execute("UPDATE chat_agent SET agent = ? WHERE agent = ?", (new, old))
            tables = (
                "conversation_turns",
                "session_messages",
                "session_system",
                "chat_agent",
                "subagent_chats",
                "web_tokens",
                "web_subagent_tokens",
            )
            for table in tables:
                await db.execute(
                    f"UPDATE {table} SET channel = ? WHERE channel = ?",  # noqa: S608
                    (new_ch, old_ch),
                )
            await db.commit()
        # The per-agent bot channel only carries traffic after a restart, so the
        # in-memory _session_system cache (keyed by the old channel) is moot here.

    # -------------------------------------------------------------------
    # Read-only web transcript — share tokens + raw rows (/weburl)
    # -------------------------------------------------------------------

    async def web_token(
        self, channel: str, user_id: str, chat_id: str = "", *, include_subagents: bool = False
    ) -> str:
        """Return a stable bearer token for this conversation and sharing scope."""
        await self._ensure_schema()
        table = "web_subagent_tokens" if include_subagents else "web_tokens"
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                f"SELECT token FROM {table} WHERE channel = ? AND user_id = ? AND chat_id = ?",  # noqa: S608
                (channel, user_id, chat_id),
            )
            row = await cursor.fetchone()
            if row:
                return row[0]
            # Concurrent first shares for the same scope must return the same token.
            async with db.execute(
                f"INSERT INTO {table} (token, channel, user_id, chat_id) VALUES (?, ?, ?, ?) "  # noqa: S608
                "ON CONFLICT (channel, user_id, chat_id) DO UPDATE SET "
                f"token = {table}.token RETURNING token",
                (secrets.token_urlsafe(32), channel, user_id, chat_id),
            ) as cursor:
                (token,) = await cursor.fetchone()
            await db.commit()
        return token

    async def resolve_web_token(self, token: str) -> WebShare | None:
        """Resolve a bearer token to its conversation and sharing scope."""
        if not token:
            return None
        await self._ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT channel, user_id, chat_id, 0 FROM web_tokens WHERE token = ? "
                "UNION ALL "
                "SELECT channel, user_id, chat_id, 1 FROM web_subagent_tokens WHERE token = ?",
                (token, token),
            )
            row = await cursor.fetchone()
        return WebShare((row[0], row[1], row[2]), bool(row[3])) if row else None

    # -------------------------------------------------------------------
    # Subagent chats — independent message streams under the originating chat
    # -------------------------------------------------------------------

    async def start_subagent_chat(self, run: SubagentRun) -> None:
        await self._ensure_schema()
        origin = (run.origin_channel, run.origin_user_id, run.origin_chat_id)
        async with aiosqlite.connect(self.db_path) as db:
            # Check in the INSERT itself so /new and nested spawns cannot race.
            async with db.execute(
                "INSERT INTO subagent_chats (run_id, channel, user_id, chat_id, label, task) "
                "SELECT ?, ?, ?, ?, ?, ? WHERE ? = '' OR EXISTS ("
                "SELECT 1 FROM subagent_chats "
                "WHERE run_id = ? AND channel = ? AND user_id = ? AND chat_id = ?)",
                (
                    run.run_id,
                    *origin,
                    run.label or run.agent or run.run_id,
                    run.task,
                    run.parent_run_id,
                    run.parent_run_id,
                    *origin,
                ),
            ) as cursor:
                if cursor.rowcount == 0:
                    return
            await db.execute(
                "INSERT INTO subagent_messages (run_id, message) VALUES (?, ?)",
                (run.run_id, json.dumps({"role": "user", "content": run.task})),
            )
            await db.commit()

    async def append_subagent_messages(self, run_id: str, messages: list[dict]) -> None:
        if not messages:
            return
        await self._ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            # An in-flight run can still finish after /new. Only append if its
            # owning chat record still exists, so clearing a chat removes its history.
            await db.executemany(
                "INSERT INTO subagent_messages (run_id, message) "
                "SELECT run_id, ? FROM subagent_chats WHERE run_id = ?",
                [(to_json(message, fallback=str).decode(), run_id) for message in messages],
            )
            await db.commit()

    async def save_subagent_payload(self, run_id: str, payload: dict[str, Any]) -> None:
        await self._ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE subagent_chats SET payload = ? WHERE run_id = ?",
                (to_json(payload, fallback=str).decode(), run_id),
            )
            await db.commit()

    async def get_subagent_payload(
        self, channel: str, user_id: str, chat_id: str, run_id: str
    ) -> dict[str, Any] | None:
        await self._ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT payload FROM subagent_chats "
                "WHERE channel = ? AND user_id = ? AND chat_id = ? AND run_id = ?",
                (channel, user_id, chat_id, run_id),
            )
            row = await cursor.fetchone()
        return json.loads(row[0]) if row and row[0] else None

    async def list_subagent_chats(
        self,
        origin: tuple[str, str, str] | None = None,
        *,
        origins: list[tuple[str, str, str]] | None = None,
    ) -> list[dict[str, str]]:
        """List runs for one origin, a batch of visible origins, or all origins."""
        if origin is not None:
            where = "WHERE channel = ? AND user_id = ? AND chat_id = ?"
            params = origin
        elif origins is not None:
            if not origins:
                return []
            values = ", ".join("(?, ?, ?)" for _ in origins)
            where = f"WHERE (channel, user_id, chat_id) IN (VALUES {values})"
            params = tuple(value for key in origins for value in key)
        else:
            where, params = "", ()
        await self._ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT run_id, channel, user_id, chat_id, label, task, started_at "
                f"FROM subagent_chats {where} ORDER BY started_at DESC, rowid DESC",
                params,
            )
            return [dict(row) for row in await cursor.fetchall()]

    async def subagent_transcript_rows(
        self, run_id: str, after: int = 0, limit: int = 500
    ) -> list[dict[str, Any]]:
        await self._ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT id, message, created_at FROM subagent_messages "
                "WHERE run_id = ? AND id > ? ORDER BY id ASC LIMIT ?",
                (run_id, max(0, after), limit),
            )
            return _session_transcript_rows(await cursor.fetchall())

    async def transcript_rows(
        self, channel: str, user_id: str, chat_id: str = "", after: int = 0, limit: int = 500
    ) -> list[dict[str, Any]]:
        """Stored messages for one context with an id past ``after``, oldest first.

        Reads whichever mode this context actually recorded in — the sticky
        session when it has rows, else the windowed turns — so one integer cursor
        works for both. The system prompt lives in its own table and is never
        returned here. ponytail: a context that switches history mode mid-life
        restarts its cursor space; the page just re-renders from 0 on the next
        load, which is not worth a compound cursor.
        """
        await self._ensure_schema()
        after = max(0, after)
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT 1 FROM session_messages "
                "WHERE channel = ? AND user_id = ? AND chat_id = ? LIMIT 1",
                (channel, user_id, chat_id),
            )
            session_mode = await cursor.fetchone() is not None
            if session_mode:
                cursor = await db.execute(
                    "SELECT id, message, created_at FROM session_messages "
                    "WHERE channel = ? AND user_id = ? AND chat_id = ? AND id > ? "
                    "ORDER BY id ASC LIMIT ?",
                    (channel, user_id, chat_id, after, limit),
                )
                return _session_transcript_rows(await cursor.fetchall())
            cursor = await db.execute(
                "SELECT id, role, content, created_at FROM conversation_turns "
                "WHERE channel = ? AND user_id = ? AND chat_id = ? AND id > ? "
                "ORDER BY id ASC LIMIT ?",
                (channel, user_id, chat_id, after, limit),
            )
            return [
                {
                    "id": rid,
                    "source": "turn",
                    "role": role,
                    "payload": _loads(payload),
                    "created_at": created_at,
                }
                for rid, role, payload, created_at in await cursor.fetchall()
            ]

    async def list_chats(
        self, *, include_subagents: bool = False, limit: int | None = None, offset: int = 0
    ) -> list[dict[str, str]]:
        """List known (channel, user_id, chat_id) keys, most-recently-active first.

        Includes chats with turns, session messages or bindings. Inspect also
        includes chats with subagent runs. ``last_active`` is the most recent
        activity as a UTC timestamp, or "" for a chat that is only bound.
        """
        await self._ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                SELECT c.channel, c.user_id, c.chat_id, p.agent, a.last_active
                FROM (
                    SELECT DISTINCT channel, user_id, chat_id FROM conversation_turns
                    UNION
                    SELECT DISTINCT channel, user_id, chat_id FROM session_messages
                    UNION
                    SELECT DISTINCT channel, user_id, chat_id FROM chat_agent
                    UNION
                    SELECT DISTINCT channel, user_id, chat_id FROM subagent_chats WHERE ?
                ) AS c
                LEFT JOIN chat_agent AS p
                  ON p.channel = c.channel AND p.user_id = c.user_id
                  AND p.chat_id = c.chat_id
                LEFT JOIN (
                    SELECT channel, user_id, chat_id, MAX(created_at) AS last_active
                    FROM (
                        SELECT channel, user_id, chat_id, created_at FROM conversation_turns
                        UNION ALL
                        SELECT channel, user_id, chat_id, created_at FROM session_messages
                        UNION ALL
                        SELECT channel, user_id, chat_id, started_at FROM subagent_chats WHERE ?
                    )
                    GROUP BY channel, user_id, chat_id
                ) AS a
                  ON a.channel = c.channel AND a.user_id = c.user_id
                  AND a.chat_id = c.chat_id
                ORDER BY a.last_active IS NULL, a.last_active DESC,
                         c.channel, c.user_id, c.chat_id
                LIMIT ? OFFSET ?
                """,
                (include_subagents, include_subagents, -1 if limit is None else limit, offset),
            )
            rows = await cursor.fetchall()
        return [
            {
                "channel": ch,
                "user_id": uid,
                "chat_id": cid,
                "agent": agent or "",
                "last_active": last_active or "",
            }
            for ch, uid, cid, agent, last_active in rows
        ]
