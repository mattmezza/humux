"""Telegram channel — wires python-telegram-bot to the AgentCore."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from telegram import (
    BotCommand,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    ReactionTypeEmoji,
    Update,
)
from telegram.constants import ChatAction
from telegram.error import BadRequest
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    MessageHandler,
    filters,
)

from channels.markdown_tg import to_telegram_html

if TYPE_CHECKING:
    from core.agent import AgentCore
    from core.config import TelegramConfig
    from core.models import Attachment
    from voice.pipeline import VoicePipeline

log = logging.getLogger(__name__)

# Plain-text commands the agent handles in process() (not Telegram CommandHandlers).
# _on_text sends these bare (no speaker tag / reply-quote) and honours an explicit
# "@bot" target so a command never acts on the wrong bot in a multi-agent room.
_AGENT_COMMANDS = frozenset(
    {"/new", "/clear", "/compact", "/yolo-on", "/yolo-off", "/yolo_on", "/yolo_off", "/stop"}
)

# The command menu surfaced in Telegram's ☰ button / "/" autocomplete
# (setMyCommands). This is the single source of truth: set_my_commands is a full
# REPLACE, so future versions add/remove/edit commands just by editing this list —
# removed entries drop out of the menu on the next startup, no delta logic needed.
# Command names may only be [a-z0-9_], so the hyphenated /yolo-on is registered
# under its /yolo_on alias (the runtime accepts both — see _COMMAND_ALIASES).
_MENU_COMMANDS = [
    BotCommand("new", "Clear the conversation"),
    BotCommand("compact", "Summarize the conversation to free up context"),
    BotCommand("subagents", "List active subagent runs"),
    BotCommand("weburl", "Share this chat live (add subagents to include runs)"),
    BotCommand("yolo_on", "Run actions without asking for approval"),
    BotCommand("yolo_off", "Restore approval prompts"),
    BotCommand("stop", "Stop the current turn"),
]

# Collapse identical back-to-back inbound text from the same sender within this
# window (#154): Telegram/network redelivery or a client burst can deliver the
# same message several times, and a duplicated control command ("/yolo-on") would
# otherwise fold into one merged turn and be processed as text. A short window so
# a deliberate repeat seconds later still counts as a new turn.
_DEDUP_WINDOW_S = 3.0

# Recorded in place of an unaddressed voice note whose audio could not be
# transcribed (#328). Deliberately distinct from the plain "(voice message)"
# placeholder: one means "we chose not to load it", this one means "we tried and
# failed" — the difference is what makes a broken STT pipeline visible (#325).
_VOICE_CONTEXT_FAILED = "(voice message — could not transcribe)"

# Callback data prefix for approval buttons
_APPROVE_PREFIX = "perm_approve:"
_DENY_PREFIX = "perm_deny:"
_ALWAYS_PREFIX = "perm_always:"
_STOP_PREFIX = "perm_stop:"
# Callback data prefix for subagent-run cancel buttons (issue #15)
_SUB_CANCEL_PREFIX = "sub_cancel:"
# Placeholder labels for the "working" bubble (#57, #147). The label tracks the
# agent's real state so a permission wait never reads as "still thinking".
_THINKING = "🤔 Thinking…"
_WAITING_APPROVAL = "✋ Waiting for your approval…"
_HTML_TAG_RE = re.compile(
    r"</?(b|strong|i|em|u|ins|s|strike|del|code|pre|a|tg-spoiler)(\s+[^>]*)?>",
    re.IGNORECASE,
)

# Telegram rejects messages over 4096 chars with "Message is too long" (#80).
TELEGRAM_LIMIT = 4096

# Descriptive reaction name → Telegram emoji (#70). The model picks a name from
# the set_reaction tool's enum; only the emojis in Telegram's *default* reaction
# set are accepted by setMessageReaction, so the proposed check/cross/star/rocket/
# muscle/target (which have no native reaction) map to the closest valid emoji
# rather than silently failing.
REACTION_EMOJI: dict[str, str] = {
    "thumbsup": "👍",
    "thumbsdown": "👎",
    "heart": "❤",
    "fire": "🔥",
    "party": "🎉",
    "laugh": "😁",
    "cry": "😢",
    "surprise": "😱",
    "pray": "🙏",
    "100": "💯",
    "thinking": "🤔",
    "eyes": "👀",
    "check": "👌",  # no native ✅ reaction — 👌 reads as "acknowledged/approved"
    "checkmark": "✅",
    "cross": "👎",  # no native ❌ reaction — 👎 reads as "denied"
    "star": "🤩",  # no native ⭐ reaction — 🤩 "star-struck"
    "rocket": "⚡",  # no native 🚀 reaction — ⚡ "fast/launch"
    "clap": "👏",
    "muscle": "🆒",  # no native 💪 reaction
    "handshake": "🤝",
    "target": "🏆",  # no native 🎯 reaction — 🏆 "on target / achieved"
}

# The same set keyed by the character, so a caller may pass the emoji itself
# ("👀") instead of its name ("eyes") — models off providers that don't enforce
# the tool enum do, and so does the steering ack (#145). Rejecting those raised
# a tool error that invited the model to improvise a raw Bot API call (#300).
REACTION_CHARS: frozenset[str] = frozenset(REACTION_EMOJI.values())


def _chunk(text: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    """Split ``text`` into pieces no longer than ``limit``, breaking on newlines.

    Splitting the Markdown *source* (before HTML conversion) is safe: the
    fence/bold/italic regexes in markdown_tg require matching delimiters, so a
    chunk boundary inside one leaves the markers as literal text rather than an
    unbalanced tag. A single line longer than ``limit`` is hard-split.
    """
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    current = ""
    for line in text.split("\n"):
        while len(line) > limit:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:limit])
            line = line[limit:]
        if not current:
            current = line
        elif len(current) + 1 + len(line) <= limit:
            current += "\n" + line
        else:
            chunks.append(current)
            current = line
    if current:
        chunks.append(current)
    return chunks


class TelegramChannel:
    def __init__(
        self,
        config: TelegramConfig,
        agent: AgentCore,
        voice: VoicePipeline | None = None,
        channel_name: str = "telegram",
    ):
        self.config = config
        self.agent = agent
        self.voice = voice
        # The channel string this bot reports to the agent. The default bot is
        # bare "telegram"; a per-agent bot is "telegram:<agent>" (#29), which
        # silos history and resolves straight to that agent.
        self.channel_name = channel_name
        # Last chat a user wrote from, used to route approval prompts. Holds a
        # folded "<chat>:<thread>" string when the message came from a topic.
        self._last_chat_for_user: dict[int, int | str] = {}
        # Last inbound text per (sender, chat) + when, to drop duplicate deliveries
        # (#154). Keyed by sender so two people saying the same thing don't collide.
        self._last_inbound: dict[tuple[int, str], tuple[str, float]] = {}
        # This bot's own identity, cached lazily from the first update (the Bot
        # API has it only once polling is initialised). Used to detect @mentions
        # and replies aimed at this bot in group rooms (#30).
        self._voice_context_tasks: dict[str, asyncio.Task] = {}
        self._bot_id: int | None = None
        self._bot_username: str | None = None
        self.app = Application.builder().token(config.bot_token).concurrent_updates(8).build()
        # Commands are checked before the text handler so "/subagents" doesn't reach the
        # agent as an ordinary message. (Plain text — incl. /new, /clear — still
        # falls through to _on_text, which handles those.)
        self.app.add_handler(CommandHandler("subagents", self._on_subagents_command))
        self.app.add_handler(CommandHandler("jobs", self._on_subagents_command))  # compat alias
        self.app.add_handler(CommandHandler("weburl", self._on_weburl_command))
        self.app.add_handler(MessageHandler(filters.TEXT, self._on_text))
        self.app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, self._on_voice))
        self.app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, self._on_photo))
        self.app.add_handler(CallbackQueryHandler(self._on_approval_callback))

    # -- Context id helpers --------------------------------------------------

    def _fold(self, chat, message=None) -> int | str | None:
        """The context id for a chat — its id, or ``None`` when there is no chat
        (the caller falls back to the sender's user id).

        A message in a forum topic folds to ``"<chat>:<thread>"`` (#183) so each
        topic is its own conversation and the reply routes back to that topic
        (``_route`` splits the id into chat + ``message_thread_id``). The General
        topic has ``is_topic_message`` unset, so it keeps the bare chat id —
        same as before forums, and same as every non-forum chat.
        """
        if not chat:
            return None
        thread = getattr(message, "message_thread_id", None)
        if thread and getattr(message, "is_topic_message", False):
            return f"{chat.id}:{thread}"
        return chat.id

    @staticmethod
    def _route(chat_id: int | str) -> tuple[int | str, dict]:
        """Split a folded ``"<chat>:<thread>"`` id for the Bot API.

        ``_fold`` encodes a forum-topic message as ``"<chat>:<thread>"`` (#183);
        this splits it back so the reply lands in that topic. Returns
        ``(chat_id, kwargs)`` where kwargs carries ``message_thread_id`` when a
        thread is encoded, else empty (unchanged).
        """
        base, sep, thread = str(chat_id).partition(":")
        if sep and thread.isdigit() and base.lstrip("-").isdigit():
            return int(base), {"message_thread_id": int(thread)}
        return chat_id, {}

    # -- Incoming handlers ---------------------------------------------------

    def _reply_context(self, message) -> str:
        reply = getattr(message, "reply_to_message", None)
        # In a forum topic, the first message's reply_to_message is the topic's
        # creation service message (non-text) — not a real reply. Rendering it
        # poisons the reply-decision gate into SKIP (#forum). Ignore it.
        if reply and (
            getattr(reply, "forum_topic_created", None)
            or getattr(reply, "message_id", None) == getattr(message, "message_thread_id", None)
        ):
            reply = None
        if not reply:
            return ""
        author = ""
        from_user = getattr(reply, "from_user", None)
        if from_user:
            author = from_user.full_name or from_user.username or str(from_user.id)
        sender_chat = getattr(reply, "sender_chat", None)
        if not author and sender_chat:
            author = sender_chat.title or sender_chat.username or str(sender_chat.id)
        if not author:
            author = "Unknown"

        text = getattr(reply, "text", None) or getattr(reply, "caption", None) or ""
        if not text:
            if getattr(reply, "photo", None):
                text = "(photo)"
            elif getattr(reply, "document", None):
                filename = getattr(reply.document, "file_name", None)
                text = f"(document: {filename})" if filename else "(document)"
            elif getattr(reply, "voice", None):
                text = "(voice message)"
            elif getattr(reply, "audio", None):
                text = "(audio message)"
            else:
                text = "(non-text message)"

        return f"[reply_to]\n{author}: {text}\n[/reply_to]\n"

    # -- Group multi-agent rooms (#30) ---------------------------------------

    def _is_group(self, chat) -> bool:
        """True for a Telegram group/supergroup with group-room behaviour on."""
        return bool(
            chat
            and getattr(chat, "type", "") in ("group", "supergroup")
            and self.config.group_chat.enabled
        )

    def _convo_user_id(self, chat, sender_id: int) -> str:
        """The ``user_id`` key the agent stores history/bindings under.

        In a group room every participant shares one conversation per bot, so the
        group itself is the key — that is what lets a bot see other people's (and
        other bots') messages as inbound turns. In a 1:1 DM it stays the sender
        (where ``chat_id == user_id`` anyway), so the plain flow is unchanged.
        """
        if self._is_group(chat):
            return str(chat.id)
        return str(sender_id)

    def _ensure_bot_identity(self, context) -> None:
        """Cache this bot's id + username from the first update that needs them."""
        if self._bot_id is not None:
            return
        bot = getattr(context, "bot", None) or self.app.bot
        try:
            self._bot_id = bot.id
            uname = bot.username
            self._bot_username = uname.lower() if uname else None
        except RuntimeError, AttributeError:
            # Bot info not populated yet — leave unset; addressing checks return
            # False this once and the next update retries once it is available.
            self._bot_id = None
            self._bot_username = None

    async def register_commands(self) -> None:
        """Publish the ``_MENU_COMMANDS`` list to Telegram's ☰ menu / autocomplete.

        A full replace (setMyCommands), so editing the list is enough to add,
        remove, or rename commands across versions. Per-bot: in a group each bot
        shows its own commands, ``@bot``-suffixed, which is exactly the addressed
        form the runtime routes on. Best-effort — a failure here must never stop
        the bot from polling. Skills are no longer advertised as ``/zz_skill_*``
        commands: the agent loads any skill on demand from the prompt-index block
        (``skills.py show <name>`` via bash), so the explicit commands were dead
        weight that only cluttered the menu."""
        try:
            await self.app.bot.set_my_commands(list(_MENU_COMMANDS))
        except Exception:
            log.warning(
                "Could not set Telegram command menu (%s)", self.channel_name, exc_info=True
            )

    @staticmethod
    def _entity_text(message, text: str, ent) -> str:
        """The substring an entity spans, UTF-16-safe.

        Telegram entity offsets/lengths are UTF-16 code units, so slicing the
        Python str by code point misaligns once a non-BMP char (emoji) precedes
        the entity. Prefer python-telegram-bot's own parser and fall back to a
        code-point slice only for plain test doubles. A photo/document caption
        has no ``.text``, and ``parse_entity`` raises there — use
        ``parse_caption_entity`` for the entity that lives in the caption.
        """
        parse = (
            getattr(message, "parse_caption_entity", None)
            if not getattr(message, "text", None)
            else getattr(message, "parse_entity", None)
        )
        if callable(parse):
            try:
                return parse(ent)
            except Exception:
                pass
        return text[ent.offset : ent.offset + ent.length]

    @staticmethod
    def _speaker_name(user) -> str:
        if user is None:
            return "Unknown"
        name = (
            getattr(user, "full_name", None)
            or getattr(user, "username", None)
            or str(getattr(user, "id", ""))
        )
        return name or "Unknown"

    def _addressing_target(self, message, text: str, handle: str, ent):
        """Classify one entity for addressing: ``True``/``False`` when it names a
        specific recipient (this bot, or someone else); ``None`` when it addresses
        nobody in particular (a bare ``/cmd`` with no ``@bot`` suffix, an email, …)
        and so should be ignored when picking the addressee.
        """
        etype = getattr(ent, "type", "")
        if etype == "mention" and handle:
            seg = self._entity_text(message, text, ent).lower()
            return seg == handle  # "@coachbot" is an exact match
        if etype == "bot_command":
            seg = self._entity_text(message, text, ent).lower()
            if "@" not in seg:
                return None  # bare "/jobs" targets no specific bot — not addressing
            return handle != "" and seg.endswith(handle)  # "/jobs@coachbot"
        if etype == "text_mention":
            u = getattr(ent, "user", None)
            return u is not None and self._bot_id is not None and u.id == self._bot_id
        return None

    def _addressed_to_me(self, message) -> bool:
        """True when this message is addressed to THIS bot: a reply to one of the
        bot's own messages, an @mention, a text-mention, or a ``/cmd@bot`` command.

        Addressing is decided by Telegram's own entities (exact handle match, not
        a substring) so a sibling bot whose @username merely contains or extends
        this one's — ``@coach`` vs ``@coachbot``, an email ``x@coachbot.com`` —
        never makes the wrong bot reply, which would re-open the N×-reply storm
        the respond-gate exists to close. A loose substring match is used only as
        a last resort when Telegram supplied no entities at all.

        Only the FIRST addressing entity (by position) counts: it names the
        addressee. A later mention of this bot means it is referenced as a third
        party ("@AgentA, review the PR @AgentB just made") — not addressed — so
        one instruction naming several bots is acted on by the first alone (#185).
        """
        reply = getattr(message, "reply_to_message", None)
        if reply is not None:
            rf = getattr(reply, "from_user", None)
            if rf is not None and self._bot_id is not None and rf.id == self._bot_id:
                return True
        text = getattr(message, "text", None) or getattr(message, "caption", None) or ""
        entities = list(getattr(message, "entities", None) or []) + list(
            getattr(message, "caption_entities", None) or []
        )
        handle = f"@{self._bot_username}" if self._bot_username else ""
        # Walk entities in document order; the first one that addresses a specific
        # recipient names the addressee and alone decides. Entities that address
        # nobody (bare "/cmd", email, url, …) are skipped, not counted.
        for ent in sorted(entities, key=lambda e: getattr(e, "offset", 0)):
            target = self._addressing_target(message, text, handle, ent)
            if target is not None:
                return target
        # Entity-less last resort (forwards / odd clients): when Telegram gave us
        # entities we trust them — an absent match means not addressed. Require a
        # boundary so "@coach" can't match inside "@coachbot".
        if entities or not handle:
            return False
        return re.search(rf"(?<![\w@]){re.escape(handle)}(?![\w])", text.lower()) is not None

    def _turn_routing(self, update: Update, message, context) -> dict:
        """Decide how to handle an inbound message in a group room (#30).

        Returns ``user_id`` (the shared conversation key — the group, or the
        sender for a DM), the ``speaker_tag`` to prepend so the agent knows who
        spoke, ``respond`` (reply now, or just record for context), and
        ``addressed`` (was the message explicitly directed at THIS bot). Outside a
        group room every message gets ``respond=True``/``addressed=True`` and no
        tag, so 1:1 DMs are untouched.
        """
        user = update.effective_user
        chat = update.effective_chat
        sender_id = user.id if user else 0
        if not self._is_group(chat):
            return {
                "user_id": str(sender_id),
                "speaker_tag": "",
                "respond": True,
                "addressed": True,
            }

        self._ensure_bot_identity(context)
        gc = self.config.group_chat
        is_bot = bool(getattr(user, "is_bot", False))
        marker = " (bot)" if is_bot else ""
        speaker_tag = f"[from {self._speaker_name(user)}{marker}]\n"
        addressed = self._addressed_to_me(message)
        if is_bot and gc.ignore_bots:
            respond = False  # loop guard — record only, never reply to another bot
        elif gc.reply_when_addressed_only and not addressed:
            respond = False  # respond-gate — not addressed, stay silent but record
        else:
            respond = True
        return {
            "user_id": str(chat.id),
            "speaker_tag": speaker_tag,
            "respond": respond,
            "addressed": addressed,
        }

    def _remember_chat(self, convo_user: str, folded) -> None:
        """Note the chat to route an approval prompt back to (keyed by the
        conversational id, so a group's approval lands in the group)."""
        if folded is None:
            return
        try:
            self._last_chat_for_user[int(convo_user)] = folded
        except TypeError, ValueError:
            pass

    async def _on_text(self, update: Update, context) -> None:
        user = update.effective_user
        message = update.message
        chat = update.effective_chat
        if not user or not message:
            return
        sender_id = user.id
        folded = self._fold(chat, message)
        routing = self._turn_routing(update, message, context)
        convo_user = routing["user_id"]
        self._remember_chat(convo_user, folded)
        chat_id = folded if folded is not None else sender_id
        # The whitelist gates who can make the bot *reply/act*; a record-only turn
        # (respond=False) writes to history but runs no inference and takes no
        # action, so it bypasses the gate — that is what lets the loop guard
        # record other bots and the shared history tag every speaker (#30). The
        # per-chat gate (#129) can further restrict who triggers in this chat.
        if routing["respond"] and not await self._may_act(sender_id, convo_user, str(chat_id)):
            return

        text = (message.text or "").strip()

        # Drop an identical back-to-back message from the same sender (#154):
        # redelivery or a client burst would otherwise become several turns (or a
        # folded, unmatchable "/yolo-on\n\n/yolo-on"). Empty text is left alone.
        dedup_key = (sender_id, str(chat_id))
        now = time.monotonic()
        prev = self._last_inbound.get(dedup_key)
        if text and prev and prev[0] == text and now - prev[1] < _DEDUP_WINDOW_S:
            # Anchor the window to the last *processed* message (don't refresh on a
            # drop) so a deliberate repeat after the window still counts as a turn.
            log.debug("Dropping duplicate inbound (chat=%s): %r", chat_id, text[:40])
            return
        if text:
            self._last_inbound[dedup_key] = (text, now)

        respond = routing["respond"]
        first = text.split(maxsplit=1)[0] if text else ""
        base, _, target = first.partition("@") if first.startswith("/") else ("", "", "")
        if base.lower() in _AGENT_COMMANDS:
            # A recognised command is explicit and self-contained: send it bare, with
            # no speaker tag or reply-quote (either would stop the agent-side match).
            # But "/cmd@otherbot" is aimed at a DIFFERENT bot — even when this message
            # is a reply to us — so this bot must not act on it (which would toggle or
            # clear the wrong agent); record it for context instead.
            payload = text
            if target and self._bot_username and target.lower() != self._bot_username:
                respond = False
        else:
            payload = f"{routing['speaker_tag']}{self._reply_context(message)}{text}"
        asyncio.create_task(
            self._run_message_handler(
                self._handle_text(
                    payload,
                    convo_user,
                    str(chat_id),
                    respond,
                    routing["addressed"],
                    getattr(message, "message_id", None),
                ),
                chat_id,
                "text",
                notify=respond,
            ),
            name=f"tg-text-{convo_user}",
        )

    async def _on_voice(self, update: Update, context) -> None:
        """Handle incoming voice messages: download, transcribe, process, reply."""
        user = update.effective_user
        message = update.message
        chat = update.effective_chat
        if not user or not message:
            return
        sender_id = user.id
        folded = self._fold(chat, message)
        routing = self._turn_routing(update, message, context)
        convo_user = routing["user_id"]
        self._remember_chat(convo_user, folded)
        chat_id = folded if folded is not None else sender_id
        # The whitelist gates who can make the bot *reply/act*; a record-only turn
        # (respond=False) writes to history but runs no inference and takes no
        # action, so it bypasses the gate — that is what lets the loop guard
        # record other bots and the shared history tag every speaker (#30). The
        # per-chat gate (#129) can further restrict who triggers in this chat.
        if routing["respond"] and not await self._may_act(sender_id, convo_user, str(chat_id)):
            return

        reply_context = self._reply_context(message)
        prefix = f"{routing['speaker_tag']}{reply_context}"
        # Respond-gate: stay silent on a voice note that is not addressed to us (#30).
        # Silence is not the same as blindness: the audio still holds conversation the
        # agent needs later, so unless transcription for context is switched off it is
        # downloaded and transcribed and recorded as text (#328). The placeholder is
        # kept only for the genuinely cheap path (no STT backend, or opted out).
        if not routing["respond"]:
            voice_msg = message.voice or message.audio
            if (
                voice_msg is not None
                and self.voice is not None
                and self.config.group_chat.transcribe_unaddressed_voice
            ):
                log.info(
                    "Voice note not addressed — transcribing for context only (chat=%s)",
                    chat_id,
                )
                previous = self._voice_context_tasks.get(str(chat_id))
                task = asyncio.create_task(
                    self._record_voice_for_context(
                        voice_msg.file_id,
                        convo_user,
                        str(chat_id),
                        prefix,
                        previous,
                    ),
                    name=f"tg-voice-context-{convo_user}",
                )
                self._voice_context_tasks[str(chat_id)] = task

                def forget(done):
                    if self._voice_context_tasks.get(str(chat_id)) is done:
                        del self._voice_context_tasks[str(chat_id)]

                task.add_done_callback(forget)
                return
            await self._wait_for_voice_context(chat_id)
            await self.agent.process(
                message=f"{prefix}(voice message)",
                channel=self.channel_name,
                user_id=str(convo_user),
                chat_id=str(chat_id),
                respond=False,
            )
            return

        if not self.voice:
            await self.send(
                chat_id, "Voice messages are not supported (voice pipeline not configured)."
            )
            return

        # Download the voice/audio file
        voice_msg = message.voice or message.audio
        if not voice_msg:
            return
        asyncio.create_task(
            self._run_message_handler(
                self._handle_voice(
                    voice_msg.file_id,
                    convo_user,
                    str(chat_id),
                    prefix,
                    getattr(message, "message_id", None),
                ),
                chat_id,
                "voice",
            ),
            name=f"tg-voice-{convo_user}",
        )

    async def _on_photo(self, update: Update, context) -> None:
        """Handle incoming photos and image documents."""
        user = update.effective_user
        message = update.message
        chat = update.effective_chat
        if not user or not message:
            return
        sender_id = user.id
        folded = self._fold(chat, message)
        routing = self._turn_routing(update, message, context)
        convo_user = routing["user_id"]
        self._remember_chat(convo_user, folded)
        chat_id = folded if folded is not None else sender_id
        # The whitelist gates who can make the bot *reply/act*; a record-only turn
        # (respond=False) writes to history but runs no inference and takes no
        # action, so it bypasses the gate — that is what lets the loop guard
        # record other bots and the shared history tag every speaker (#30). The
        # per-chat gate (#129) can further restrict who triggers in this chat.
        if routing["respond"] and not await self._may_act(sender_id, convo_user, str(chat_id)):
            return

        caption = message.caption or ""
        reply_context = self._reply_context(message)
        prefix = f"{routing['speaker_tag']}{reply_context}"
        # Respond-gate: record a placeholder for an image we're staying silent
        # on instead of downloading it (#30).
        if not routing["respond"]:
            await self._wait_for_voice_context(chat_id)
            label = f"{caption} (image)" if caption else "(image)"
            await self.agent.process(
                message=f"{prefix}{label}",
                channel=self.channel_name,
                user_id=str(convo_user),
                chat_id=str(chat_id),
                respond=False,
            )
            return

        # Collect file IDs to download.
        # Photos: Telegram sends multiple sizes; pick the largest (last).
        # Document: a single file with a known mime type.
        file_ids: list[tuple[str, str | None]] = []  # (file_id, mime_type | None)
        if message.photo:
            largest = message.photo[-1]
            file_ids.append((largest.file_id, None))  # Telegram photos are always JPEG
        if message.document and message.document.mime_type:
            file_ids.append((message.document.file_id, message.document.mime_type))

        if not file_ids:
            return

        asyncio.create_task(
            self._run_message_handler(
                self._handle_photo(
                    file_ids,
                    caption,
                    prefix,
                    convo_user,
                    str(chat_id),
                    getattr(message, "message_id", None),
                ),
                chat_id,
                "photo",
            ),
            name=f"tg-photo-{convo_user}",
        )

    async def _on_subagents_command(self, update: Update, context) -> None:
        """/subagents — list active subagent runs with inline cancel buttons (issue #15)."""
        user = update.effective_user
        message = update.message
        chat = update.effective_chat
        if not user or not message:
            return
        cid = str(chat.id) if chat else str(user.id)
        if not await self._may_act(user.id, cid, cid):
            return
        runs = self.agent.subagents.list_runs(active_only=True)
        if not runs:
            await message.reply_text("No active subagent runs.")
            return
        # Oldest first so a parent reads above the children it spawned; the
        # registry lists every run at any depth, so nested spawns are all here.
        for r in sorted(runs, key=lambda x: x.started_at):
            name = r.label or r.agent or "default"
            lineage = ""
            if r.parent_run_id:
                parent = self.agent.subagents.get(r.parent_run_id)
                pname = (parent.label or parent.agent or parent.run_id) if parent else "?"
                lineage = f"\n└ spawned by <b>{pname}</b>"
            text = (
                f"🤖 <b>{name}</b> · {r.status} · {r.elapsed_str}{lineage}\n"
                f"{(r.progress or '—')}\n"
                f"<i>{r.task[:160]}</i>"
            )
            keyboard = InlineKeyboardMarkup(
                [[InlineKeyboardButton("Cancel", callback_data=f"{_SUB_CANCEL_PREFIX}{r.run_id}")]]
            )
            await message.reply_text(text, parse_mode="HTML", reply_markup=keyboard)

    async def _on_weburl_command(self, update: Update, context) -> None:
        """/weburl shares the main chat. /weburl subagents shares its run tree too."""
        user = update.effective_user
        message = update.message
        chat = update.effective_chat
        if not user or not message:
            return
        # Same keys the turn itself is stored under, so the page shows this exact
        # conversation (a forum topic gets its own link, like its own history).
        folded = self._fold(chat, message)
        chat_id = str(folded if folded is not None else user.id)
        convo_user = self._convo_user_id(chat, user.id)
        if not await self._may_act(user.id, convo_user, chat_id):
            return
        args = context.args or []
        if args and args != ["subagents"]:
            await message.reply_text("Use /weburl or /weburl subagents.")
            return
        include_subagents = args == ["subagents"]
        token = await self.agent.history.web_token(
            self.channel_name, convo_user, chat_id, include_subagents=include_subagents
        )
        base = self.agent._base_url()
        scope = "this chat and its subagents" if include_subagents else "this chat"
        text = f"🔗 Live transcript of {scope}:\n{base}/t/{token}"
        if include_subagents:
            text += "\n\nAnyone with this link can read delegated tasks and tool results."
        if "localhost" in base or "127.0.0.1" in base:
            text += (
                "\n\n<i>Set HUMUX_BASE_URL to the agent's public URL — this link "
                "only opens on the machine running the agent.</i>"
            )
        await message.reply_text(text, parse_mode="HTML", disable_web_page_preview=True)

    async def _on_approval_callback(self, update: Update, context) -> None:
        """Handle inline keyboard button presses for permission approvals."""
        query = update.callback_query
        user = update.effective_user
        chat = update.effective_chat
        if not query or not user:
            return
        await query.answer()  # Acknowledge the button press

        user_id = user.id
        # The pressed button rides the approval message, which lives in the same
        # topic as the turn — fold it so the resume routes back there (#183).
        msg = getattr(query, "message", None)
        folded = self._fold(chat, msg)
        if msg is not None and not hasattr(msg, "is_topic_message"):
            # An InaccessibleMessage (button older than ~48h) has lost its topic;
            # fall back to the sender's last known chat when that is a topic of
            # this same chat, so a Stop/Approve still reaches the topic's turn.
            prev = self._last_chat_for_user.get(user_id)
            if isinstance(prev, str) and prev.startswith(f"{folded}:"):
                folded = prev
        if folded is not None:
            self._last_chat_for_user[user_id] = folded
        # Same gate as an inbound turn (#129): a button press (approve/deny/cancel)
        # is an action in this chat, so a user the resolved agent bars here can't
        # drive it either. Resolve with the turn's own (convo_user, chat_id) keys.
        convo_user = self._convo_user_id(chat, user_id)
        chat_id = folded if folded is not None else user_id
        if not await self._may_act(user_id, convo_user, str(chat_id)):
            return

        data = query.data or ""

        if data.startswith((_APPROVE_PREFIX, _DENY_PREFIX, _ALWAYS_PREFIX)):
            # Decision made: the agent unblocks and resumes, so the placeholder
            # goes back to "Thinking…" (#147). A timeout has no button press and so
            # can't clear here — the label is corrected on the next approval or gone
            # when the turn ends; that 120s edge isn't worth agent-side plumbing.
            self._set_typing_waiting(chat_id, False)

        if data.startswith(_APPROVE_PREFIX):
            request_id = data[len(_APPROVE_PREFIX) :]
            resolved = self.agent.permissions.resolve_approval(request_id, True)
            await self._finalize_approval_response(query, resolved, "✅ Approved")

        elif data.startswith(_DENY_PREFIX):
            request_id = data[len(_DENY_PREFIX) :]
            resolved = self.agent.permissions.resolve_approval(request_id, False)
            await self._finalize_approval_response(query, resolved, "❌ Denied")

        elif data.startswith(_ALWAYS_PREFIX):
            request_id = data[len(_ALWAYS_PREFIX) :]
            resolved = self.agent.permissions.resolve_approval(request_id, True, always_allow=True)
            await self._finalize_approval_response(query, resolved, "♾️ Always allowed")

        elif data.startswith(_STOP_PREFIX):
            # Stop button (#146): resolve THIS pending prompt as denied so the
            # awaiting tool unblocks, then flag the turn to abort at the next round.
            # request_stop is keyed by the same (convo_user, chat_id) as the turn.
            request_id = data[len(_STOP_PREFIX) :]
            self.agent.permissions.resolve_approval(request_id, False)
            active = self.agent.request_stop(self.channel_name, str(convo_user), str(chat_id))
            label = "⏹️ Stopping…" if active else "⏹️ Stopped"
            await self._finalize_approval_response(query, True, label)

        elif data.startswith(_SUB_CANCEL_PREFIX):
            run_id = data[len(_SUB_CANCEL_PREFIX) :]
            ok = self.agent.subagents.cancel(run_id)
            label = "Cancelled" if ok else "Already finished / not found"
            await self._finalize_approval_response(query, True, label)

    # -- Outgoing ------------------------------------------------------------

    async def send(self, chat_id: int | str, text: str) -> None:
        """Send a message to a specific chat (used by scheduler, send_message tool, etc.).

        Long output is chunked to Telegram's 4096-char limit (#80); each chunk
        is a separate message rather than crashing the turn.
        """
        # Agent output is Markdown; render to Telegram HTML unless it already carries HTML tags.
        html_input = bool(_HTML_TAG_RE.search(text))
        cid, kw = self._route(chat_id)
        for chunk in _chunk(text):
            payload = chunk if html_input else to_telegram_html(chunk)
            try:
                await self.app.bot.send_message(cid, payload, parse_mode="HTML", **kw)
            except BadRequest as exc:
                if "parse entities" in str(exc).lower():
                    log.warning("Telegram HTML parse failed; sending as plain text: %s", exc)
                    await self.app.bot.send_message(cid, chunk, **kw)
                    continue
                raise

    async def react(self, chat_id: int | str, message_id: int, emoji: str) -> None:
        """Set an emoji reaction on a message (#70).

        ``emoji`` is a descriptive name from REACTION_EMOJI (validated by the
        caller). A folded "<chat>:<thread>" id is split to its base chat — a
        reaction targets a message, not a thread, so message_thread_id is dropped.
        Telegram only allows reactions on recent messages and rejects an unknown
        emoji; both surface as BadRequest, which is swallowed (a cosmetic ack must
        never fail a turn — issue #70 edge cases).
        """
        # A name from REACTION_EMOJI, or the emoji character itself (VS16 stripped:
        # "❤️" and "❤" are the same reaction to Telegram).
        char = REACTION_EMOJI.get(emoji)
        if char is None:
            raw = emoji.replace("\ufe0f", "")
            char = raw if raw in REACTION_CHARS else None
        if char is None:
            raise ValueError(f"Unsupported reaction: {emoji!r}")
        cid, _ = self._route(chat_id)
        # A deliberate reaction (the set_reaction tool) claims this message so the
        # "reaction" CoT mode won't clear it when the turn ends (#70 flw).
        self.__dict__.get("_cot_reacted", set()).discard((cid, int(message_id)))
        try:
            await self.app.bot.set_message_reaction(
                chat_id=cid, message_id=int(message_id), reaction=[ReactionTypeEmoji(emoji=char)]
            )
        except BadRequest as exc:
            # Expired (>24h), deleted, or an emoji this chat disallows — nothing to
            # recover, and a failed reaction must not break the reply.
            log.info("Reaction skipped on %s/%s: %s", cid, message_id, exc)

    async def unreact(self, chat_id: int | str, message_id: int) -> None:
        """Clear any reaction the bot set on a message (empty reaction list).

        Used by the "reaction" CoT feedback mode to drop the 👀 once the turn ends.
        Same swallow-BadRequest contract as ``react`` — a cosmetic clear never fails
        a turn.
        """
        cid, _ = self._route(chat_id)
        try:
            await self.app.bot.set_message_reaction(
                chat_id=cid, message_id=int(message_id), reaction=[]
            )
        except BadRequest as exc:
            log.info("Reaction clear skipped on %s/%s: %s", cid, message_id, exc)

    async def send_approval_request(
        self,
        user_id: str,
        request_id: str,
        description: str,
        image_path: str | None = None,
        chat_id: str | None = None,
    ) -> None:
        """Send a permission approval prompt with Approve/Deny inline buttons.

        When ``image_path`` is given (e.g. a browser screenshot), send it as a
        photo with the buttons so the user can watch and approve from their phone.
        ``chat_id`` is the asking turn's own chat (a folded topic id in a forum,
        #183) so the prompt lands in the conversation that triggered it; without
        it (older callers, subagent paths) fall back to the sender's last chat.
        """
        target_id = int(user_id)
        if not chat_id:
            chat_id = self._last_chat_for_user.get(target_id, target_id)
        keyboard = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("Approve", callback_data=f"{_APPROVE_PREFIX}{request_id}"),
                    InlineKeyboardButton("Deny", callback_data=f"{_DENY_PREFIX}{request_id}"),
                    InlineKeyboardButton(
                        "Always allow", callback_data=f"{_ALWAYS_PREFIX}{request_id}"
                    ),
                ],
                # Stop rides its own row (#146): aborts the WHOLE turn, not just this
                # one action — a different scope from the three per-action buttons, and
                # Telegram gives no button colour to signal that, so the row does.
                [InlineKeyboardButton("⛔ Stop", callback_data=f"{_STOP_PREFIX}{request_id}")],
            ]
        )
        text = f"Permission request:\n\n{description}"
        cid, kw = self._route(chat_id)
        # The agent is now blocked awaiting this decision — reflect that on the
        # placeholder so it stops claiming to think (#147).
        self._set_typing_waiting(chat_id, True)
        if image_path:
            try:
                with open(image_path, "rb") as photo:
                    # Telegram caption hard limit is 1024 chars.
                    await self.app.bot.send_photo(
                        cid, photo, caption=text[:1024], reply_markup=keyboard, **kw
                    )
                return
            except Exception:
                log.exception("Failed to send approval screenshot; falling back to text")
        # Chunk so a long prompt sends (#80); the keyboard rides the final piece.
        *head, last = _chunk(text)
        for piece in head:
            await self.app.bot.send_message(cid, piece, **kw)
        await self.app.bot.send_message(cid, last, reply_markup=keyboard, **kw)

    # -- Helpers -------------------------------------------------------------

    # Seconds the agent must keep working before the "Thinking…" placeholder is
    # posted — short enough to reassure on a slow turn, long enough that quick
    # replies (already covered by native typing dots) never flash a throwaway
    # bubble. Overridable in tests.
    _PLACEHOLDER_DELAY = 0.1

    @asynccontextmanager
    async def _typing(self, chat_id: int | str, message_id: int | None = None):
        """Keep a 'working' signal visible for the whole turn, on every client.

        Telegram Web (K) does not render the ``sendChatAction`` typing indicator
        that mobile and desktop show (#57), but it does render normal messages.
        So two signals run together:

        * the chat action, resent every 4s (it expires after ~5s) — native typing
          dots on clients that honour it;
        * a real, silent placeholder message ("🤔 Thinking…"), which every client
          renders and which doubles as a "the agent is thinking" (CoT) signal. It
          is posted only once the turn is slow and removed before the answer.
        """
        cid, kw = self._route(chat_id)

        async def _send_typing():
            try:
                while True:
                    await self.app.bot.send_chat_action(cid, action=ChatAction.TYPING, **kw)
                    await asyncio.sleep(4)
            except asyncio.CancelledError:
                pass

        turn_over = asyncio.Event()
        # State shared with the approval hooks (#147): while the agent is blocked on
        # a permission prompt it is waiting, not thinking, so the placeholder label
        # must say so instead of a stale "Thinking…". send_approval_request /
        # _on_approval_callback flip ``waiting`` and poke ``changed`` to re-render.
        # Keyed by the FOLDED id, not the routed base chat: two topics of one
        # forum group are separate conversations since #183 and can run turns
        # concurrently — a base-chat key would make them share (and clobber)
        # one placeholder state.
        # ponytail: one entry per conversation, assumes turns in a conversation
        # don't overlap (they're serialized by the per-chat lock anyway).
        state = {"waiting": False, "changed": asyncio.Event()}
        waits = self.__dict__.setdefault("_typing_waits", {})
        waits[str(chat_id)] = state

        async def _placeholder():
            # Wait out the delay; a turn that finishes first never posts (no flash).
            try:
                await asyncio.wait_for(turn_over.wait(), timeout=self._PLACEHOLDER_DELAY)
                return
            except TimeoutError:
                pass
            # disable_notification: deleting a message does NOT retract its push, so
            # a notifying placeholder would ping the user every turn. Keep it silent.
            # ponytail: static labels. Streaming the real per-step CoT would need a
            # progress callback threaded through agent.process() — add that if the
            # generic signal proves not enough.
            try:
                msg = await self.app.bot.send_message(
                    cid, _THINKING, disable_notification=True, **kw
                )
            except Exception:
                return  # send failed → nothing posted, nothing to re-render or delete
            shown = _THINKING
            # Re-render the label on each state change until the turn ends. A failed
            # edit is swallowed: a stale label is cosmetic, never worth a crash.
            while not turn_over.is_set():
                # Clear BEFORE reading state: a toggle that lands between the read
                # and the clear would otherwise be dropped (lost wakeup).
                state["changed"].clear()
                want = _WAITING_APPROVAL if state["waiting"] else _THINKING
                if want != shown:
                    try:
                        await self.app.bot.edit_message_text(
                            want, chat_id=cid, message_id=msg.message_id
                        )
                        shown = want
                    except Exception:
                        pass
                wakers = [
                    asyncio.ensure_future(turn_over.wait()),
                    asyncio.ensure_future(state["changed"].wait()),
                ]
                try:
                    await asyncio.wait(wakers, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for w in wakers:
                        w.cancel()
                    await asyncio.gather(*wakers, return_exceptions=True)
            try:
                await self.app.bot.delete_message(cid, msg.message_id)
            except Exception:
                pass

        async def _reaction():
            # "reaction" CoT mode (#70 follow-up): set 👀 on the triggering message
            # and clear it when the turn ends, in place of the text placeholder.
            # Same no-flash delay as the placeholder so instant turns don't blink a
            # reaction on and off. The approval-label toggle (_set_typing_waiting) is
            # a no-op here — a reaction can't carry the "waiting for approval" text;
            # the approval prompt message covers that on its own.
            try:
                await asyncio.wait_for(turn_over.wait(), timeout=self._PLACEHOLDER_DELAY)
                return
            except TimeoutError:
                pass
            # Mark this message as wearing the CoT 👀 so it's only cleared if the
            # agent didn't set its own reaction on it during the turn (react() drops
            # the mark). Set the eyes directly, not via react(), which would drop it.
            key = (cid, int(message_id))
            reacted = self.__dict__.setdefault("_cot_reacted", set())
            reacted.add(key)
            try:
                await self.app.bot.set_message_reaction(
                    chat_id=cid,
                    message_id=int(message_id),
                    reaction=[ReactionTypeEmoji(emoji=REACTION_EMOJI["eyes"])],
                )
            except BadRequest as exc:
                log.info("CoT reaction skipped on %s/%s: %s", cid, message_id, exc)
                reacted.discard(key)
                return
            await turn_over.wait()
            if key in reacted:  # not claimed by a deliberate reaction → clear ours
                reacted.discard(key)
                await self.unreact(cid, int(message_id))

        typing_task = asyncio.create_task(_send_typing(), name=f"tg-typing-{chat_id}")
        # The placeholder owns its full post→delete lifecycle and is signalled via
        # turn_over, never cancelled mid-send, so a turn that ends during the send
        # round-trip can't orphan the bubble (the bot would lose the id to delete).
        use_reaction = (
            getattr(getattr(self, "config", None), "cot_feedback", "placeholder") == "reaction"
            and message_id is not None
        )
        placeholder_task = asyncio.ensure_future(_reaction() if use_reaction else _placeholder())
        try:
            yield
        finally:
            turn_over.set()
            waits.pop(str(chat_id), None)
            typing_task.cancel()
            for t in (typing_task, placeholder_task):
                try:
                    await t
                except asyncio.CancelledError, Exception:
                    pass

    def _set_typing_waiting(self, chat_id: int | str, waiting: bool) -> None:
        """Flip the active turn's placeholder between "Thinking…" and "Waiting for
        your approval…" (#147). No-op when no turn is showing a placeholder for
        this chat (e.g. a subagent or admin-API approval with no _typing wrapper).
        Keyed by the folded conversation id — same key ``_typing`` stores (#183)."""
        state = self.__dict__.get("_typing_waits", {}).get(str(chat_id))
        if state is None:
            return
        state["waiting"] = waiting
        state["changed"].set()

    @asynccontextmanager
    async def _progress(self, chat_id: int | str):
        """Mirror an in-flight `browser.py explore` run into ONE edited message.

        explore writes a per-step line to data/browser/last/explore.status; we
        poll it and edit a single Telegram message in place (the chat equivalent
        of the CLI's self-updating spinner line). No-op when nothing is running.
        """
        # ponytail: the explore status file is a single global singleton, so only
        # the default bot mirrors it — otherwise a run triggered via one agent-bot
        # would bubble into every other bot's chat (#29). Per-run scoping (a status
        # path keyed by channel/profile) belongs in the browser tool — follow-up.
        if self.channel_name != "telegram":
            yield
            return
        status = Path("/app/data" if Path("/app/data").exists() else "data")
        status = status / "browser" / "last" / "explore.status"
        cid, kw = self._route(chat_id)  # split a folded "<chat>:<thread>" topic id
        message_id: int | None = None
        last = None

        async def _poll():
            nonlocal message_id, last
            while True:
                await asyncio.sleep(3)
                try:
                    if time.time() - status.stat().st_mtime > 10:
                        continue  # stale → no run active
                    text = "🌐 " + status.read_text().strip()[:120]
                except OSError:
                    continue
                if text == last:
                    continue  # Telegram rejects no-op edits
                last = text
                try:
                    if message_id is None:
                        msg = await self.app.bot.send_message(cid, text, **kw)
                        message_id = msg.message_id
                    else:
                        await self.app.bot.edit_message_text(
                            text, chat_id=cid, message_id=message_id
                        )
                except Exception:
                    pass  # transient edit/rate-limit error — keep polling

        task = asyncio.create_task(_poll(), name=f"tg-progress-{chat_id}")
        try:
            yield
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            if message_id is not None:  # tidy the progress message away
                try:
                    await self.app.bot.delete_message(cid, message_id)
                except Exception:
                    pass

    def _is_allowed(self, user_id: int) -> bool:
        if self.config.allowed_user_ids and user_id not in self.config.allowed_user_ids:
            log.warning("Ignoring message from unauthorized user %s", user_id)
            return False
        return True

    async def _may_act(self, sender_id: int, convo_user: str, chat_id: str) -> bool:
        """Gate who can make the bot reply/act: the bot-wide ACL (#29) plus the
        resolved agent's per-chat trigger/DM permissions (#129)."""
        if not self._is_allowed(sender_id):
            return False
        allowed = await self.agent.may_act_in_chat(
            self.channel_name, convo_user, chat_id, sender_id
        )
        if not allowed:
            log.info(
                "Per-chat settings block user %s in chat %s (%s)",
                sender_id,
                chat_id,
                self.channel_name,
            )
        return allowed

    async def _run_message_handler(self, handler, chat_id, kind: str, *, notify=True) -> None:
        """Detached inbound tasks must report failures instead of disappearing."""
        try:
            await handler
        except Exception:
            log.exception("Telegram %s message processing failed (chat=%s)", kind, chat_id)
            if notify:
                try:
                    await self.send(
                        chat_id, f"Sorry, I couldn't process that {kind} message. Please try again."
                    )
                except Exception:
                    log.exception("Could not send failure notification (chat=%s)", chat_id)

    async def _wait_for_voice_context(self, chat_id: int | str) -> None:
        """Keep later turns behind voice context without blocking other chats."""
        pending = self._voice_context_tasks.get(str(chat_id))
        if pending is not None:
            await asyncio.shield(pending)

    async def _handle_text(
        self,
        text: str,
        user_id: str,
        chat_id: int | str,
        respond: bool = True,
        addressed: bool = True,
        message_id: int | None = None,
    ) -> None:
        command = text.strip().split(maxsplit=1)
        if not command or command[0].lower().split("@")[0] != "/stop":
            await self._wait_for_voice_context(chat_id)
        # Respond-gate silent path (#30): record the turn for context, no typing
        # indicator, no reply.
        if not respond:
            await self.agent.process(
                message=text,
                channel=self.channel_name,
                user_id=str(user_id),
                chat_id=str(chat_id),
                respond=False,
            )
            return
        async with self._typing(chat_id, message_id), self._progress(chat_id):
            response = await self.agent.process(
                message=text,
                channel=self.channel_name,
                user_id=str(user_id),
                chat_id=str(chat_id),
                addressed=addressed,
                message_id=message_id,
            )
        await self._send_response(chat_id, response)

    async def _record_voice_for_context(
        self,
        file_id: str,
        user_id: str,
        chat_id: int | str,
        prefix: str,
        previous: asyncio.Task | None = None,
    ) -> None:
        """Transcribe an unaddressed voice note and record it for context only (#328).

        Nothing is sent to the chat — the respond-gate already decided this bot stays
        silent, so no typing indicator or progress bubble either. Every failure
        (download, no backend, an STT error — see #325 — or an empty transcript) is
        caught and recorded as a distinguishable placeholder, so a broken voice
        pipeline shows up in the history instead of looking like a voice note nobody
        mentioned.
        """
        if previous is not None:
            await asyncio.shield(previous)
        content = f"{prefix}{_VOICE_CONTEXT_FAILED}"
        try:
            file = await self.app.bot.get_file(file_id)
            audio_bytes = await file.download_as_bytearray()
            voice = self.voice
            if voice is None:
                raise RuntimeError("voice pipeline unavailable")
            transcript = (await voice.transcribe(bytes(audio_bytes))).strip()
        except Exception:
            log.exception(
                "Could not transcribe unaddressed voice note for context "
                "(chat=%s, file=%s) — recording placeholder",
                chat_id,
                file_id,
            )
        else:
            if transcript:
                log.info(
                    "Transcribed unaddressed voice note for context (chat=%s, %d bytes, "
                    "%d chars): %s",
                    chat_id,
                    len(audio_bytes),
                    len(transcript),
                    transcript[:200],
                )
                content = f"{prefix}[voice] {transcript}"
            else:
                log.warning(
                    "Unaddressed voice note transcribed empty (chat=%s) — recording placeholder",
                    chat_id,
                )
        try:
            await self.agent.process(
                message=content,
                channel=self.channel_name,
                user_id=str(user_id),
                chat_id=str(chat_id),
                respond=False,
            )
        except Exception:
            log.exception("Failed to record unaddressed voice note (chat=%s)", chat_id)

    async def _handle_voice(
        self,
        file_id: str,
        user_id: str,
        chat_id: int | str,
        prefix: str,
        message_id: int | None = None,
    ) -> None:
        await self._wait_for_voice_context(chat_id)
        async with self._typing(chat_id, message_id), self._progress(chat_id):
            voice = self.voice
            if not voice:
                await self.send(
                    chat_id, "Voice messages are not supported (voice pipeline not configured)."
                )
                return
            try:
                file = await self.app.bot.get_file(file_id)
                audio_bytes = await file.download_as_bytearray()
                log.info(
                    "Transcribing voice message from user %s (%d bytes)", user_id, len(audio_bytes)
                )
                transcript = await voice.transcribe(bytes(audio_bytes))
            except Exception:
                backend = "remote" if getattr(voice, "stt_api_base_url", "") else "local"
                log.exception(
                    "Voice download/transcription failed (chat=%s, file=%s, backend=%s)",
                    chat_id,
                    file_id,
                    backend,
                )
                await self.send(chat_id, "(could not transcribe voice)")
                return

            if not transcript.strip():
                await self.send(chat_id, "(could not transcribe voice)")
                return

            log.info("Transcript: %s", transcript[:200])

            content = f"[voice] {transcript}"
            if prefix:
                content = f"{prefix}{content}"
            response = await self.agent.process(
                message=content,
                channel=self.channel_name,
                user_id=str(user_id),
                chat_id=str(chat_id),
                message_id=message_id,
            )
        await self._send_response(chat_id, response)

    async def _handle_photo(
        self,
        file_ids: list[tuple[str, str | None]],
        caption: str,
        prefix: str,
        user_id: str,
        chat_id: int | str,
        message_id: int | None = None,
    ) -> None:
        from core.models import IMAGE_MIME_TYPES, Attachment

        await self._wait_for_voice_context(chat_id)
        async with self._typing(chat_id, message_id), self._progress(chat_id):
            attachments: list[Attachment] = []
            for file_id, mime_type in file_ids:
                file = await self.app.bot.get_file(file_id)
                data = bytes(await file.download_as_bytearray())
                # Telegram photos are always JPEG; documents carry their own mime.
                resolved_mime = mime_type or "image/jpeg"
                if resolved_mime not in IMAGE_MIME_TYPES:
                    log.info("Skipping non-image attachment: %s", resolved_mime)
                    continue
                attachments.append(Attachment(data=data, mime_type=resolved_mime))
                log.info(
                    "Downloaded image from user %s (%d bytes, %s)",
                    user_id,
                    len(data),
                    resolved_mime,
                )

            if not attachments:
                await self.send(
                    chat_id, "Sorry, I can only process image files (JPEG, PNG, GIF, WebP) for now."
                )
                return

            content = caption.strip()
            if prefix:
                content = f"{prefix}{content}" if content else prefix
            response = await self.agent.process(
                message=content,
                channel=self.channel_name,
                user_id=str(user_id),
                attachments=attachments,
                chat_id=str(chat_id),
                message_id=message_id,
            )
        await self._send_response(chat_id, response)

    async def _send_response(self, chat_id: int | str, response) -> None:
        """Send an AgentResponse back — each message (voice or text) in order,
        then any generated images (#202).

        A turn may deliver several messages (multiple text bubbles, text + voice,
        etc.); ``delivery_messages`` yields them in order, falling back to the flat
        text/voice fields for old-style responses. Text goes through ``send()`` so
        Markdown is rendered (HTML); photos are sent bare afterwards.
        """
        cid, kw = self._route(chat_id)
        images = [a for a in (getattr(response, "attachments", None) or []) if a.is_image]
        # Prefer the ordered messages list; tolerate a partial/old response object
        # (some callers/tests pass a bare text/voice pair) as the surrounding
        # getattr() style already does.
        delivery = getattr(response, "delivery_messages", None)
        if delivery is not None:
            pairs = [(m.text, m.voice) for m in delivery]
        else:
            text, voice = getattr(response, "text", "") or "", getattr(response, "voice", None)
            pairs = [(text, voice)] if (text or voice) else []
        sent = False
        for text, voice in pairs:
            # Isolate each bubble: a failure on a later message must not swallow the
            # ones already delivered (#202) — log and move on so the turn is at worst
            # partial, never aborted mid-way.
            try:
                if voice:
                    await self.app.bot.send_voice(cid, voice, **kw)
                    sent = True
                elif text:
                    await self.send(chat_id, text)
                    sent = True
            except Exception:
                log.exception("Failed to deliver a message bubble to chat_id=%s", chat_id)
        if not sent and not images:
            log.warning("Skipping empty response for chat_id=%s", chat_id)
        for att in images:
            await self.app.bot.send_photo(cid, att.data, **kw)
        # Out-of-band system notice (e.g. context compaction), sent separately.
        if getattr(response, "system_notice", None):
            await self.send(chat_id, response.system_notice)

    async def _finalize_approval_response(
        self, query: CallbackQuery, resolved: bool, label: str
    ) -> None:
        if not resolved:
            await query.edit_message_text("(approval request expired or already handled)")
            return
        try:
            await query.edit_message_text(f"{label}.")
            asyncio.create_task(self._delete_after_delay(query))
        except Exception:
            log.exception("Failed to update approval message")

    async def _delete_after_delay(self, query: CallbackQuery, delay: int = 30) -> None:
        """Delete message after a delay to keep chat clean (issue #62)."""
        await asyncio.sleep(delay)
        try:
            await query.message.delete()
        except Exception:
            pass
