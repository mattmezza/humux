"""Admin API — FastAPI app for health checks, config management, permissions,
memory inspection, log streaming, and agent lifecycle control.

Uses Jinja2 templates with HTMX for the UI. All endpoints (except /health,
/setup/*, /login, and /static/*) require Bearer token auth matching the
stored admin password hash.
"""

from __future__ import annotations

import asyncio
import collections
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import sys
import time
import urllib.parse
from base64 import urlsafe_b64encode
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, cast
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
import requests as http_requests
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
)
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment, FileSystemLoader
from pydantic import BaseModel, Field

from core.artifacts import ARTIFACT_CSP, NOT_FOUND_HTML, resolve, serving_base, valid_id
from core.compaction import effective_window
from core.config import CompactionConfig, search_ready
from core.config_store import ConfigStore
from core.decisions import typesafe_api_key
from core.goal_decomposition import classify_complexity, decompose_goal
from core.llm import LLMClient, get_sent_payload
from core.log_streams import current_stream, current_subagent
from core.prompt_builder import (
    build_prompt_sections,
)
from core.reasoning import PROVIDERS, discover_options
from core.tools import gh_token_secret_name, tool_env
from core.tools import registry as tool_registry
from core.transcript import to_entries
from core.wacli import WacliManager

if TYPE_CHECKING:
    from core.agent import AgentCore
    from core.history import ConversationHistory, WebShare
    from core.secret_store import SecretStore
    from core.skills import SkillsStore

log = logging.getLogger(__name__)

# An agent slug becomes part of a channel name (``telegram:<slug>``) and a URL
# path (``/admin/agents/<slug>``), so it must avoid ':' , '/' and whitespace.
# Capped at 64 chars so it can't bloat every channel string it is embedded in.
_VALID_SLUG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_SLUG_ERROR = "Slug must be 1-64 chars: letters, digits, '-' and '_' only (no spaces or ':')."

# ---------------------------------------------------------------------------
# Google OAuth 2.0 constants (for CalDAV calendar access)
# ---------------------------------------------------------------------------

_GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
_GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
_GOOGLE_CALENDAR_SCOPES = ["https://www.googleapis.com/auth/calendar"]
_GOOGLE_CONTACTS_SCOPES = ["https://www.googleapis.com/auth/contacts.readonly"]

# In-memory PKCE state (short-lived, per auth attempt)
_oauth_pending: dict[str, dict] = {}  # state -> {code_verifier, client_id, client_secret}


def _generate_pkce() -> tuple[str, str]:
    """Generate PKCE code_verifier and code_challenge (S256)."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode()).digest()
    challenge = urlsafe_b64encode(digest).rstrip(b"=").decode()
    return verifier, challenge


# ---------------------------------------------------------------------------
# Jinja2 template environment
# ---------------------------------------------------------------------------

_TEMPLATE_DIR = Path(__file__).parent / "templates"
_jinja_env = Environment(
    loader=FileSystemLoader(str(_TEMPLATE_DIR)),
    autoescape=True,
    auto_reload=True,
)


def _fmt_tokens(n: int) -> str:
    """Format a token count with a k/M/B/T suffix (thousand/million/billion/
    trillion — #199). ponytail: stops at trillion; token counts never reach
    quadrillion, so add another suffix here if that day ever comes."""
    scales = ((10**12, "T"), (10**9, "B"), (10**6, "M"), (10**3, "k"))
    for scale, suffix in scales:
        if n >= scale:
            return f"{n / scale:.2f}".rstrip("0").rstrip(".") + suffix
    return str(n)


def _fromjson(value: object) -> object:
    """Parse a JSON string, or return None if it isn't JSON (Inspect tab #99).

    OpenAI-shaped tool calls carry their arguments as a JSON-encoded *string*;
    the payload view parses them so they can be rendered as fields instead of
    one unreadable blob."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except Exception:
        return None


_jinja_env.globals["step_ctx"] = {}  # default empty dict for wizard templates
_jinja_env.globals["fmt_tokens"] = _fmt_tokens
_jinja_env.filters["fromjson"] = _fromjson


def _render(template_name: str, **ctx: object) -> HTMLResponse:
    """Render a Jinja2 template and return an HTMLResponse."""
    tmpl = _jinja_env.get_template(template_name)
    return HTMLResponse(tmpl.render(**ctx))


def _render_partial(template_name: str, **ctx: object) -> HTMLResponse:
    """Render a partial template (no base layout) for HTMX swaps."""
    tmpl = _jinja_env.get_template(template_name)
    return HTMLResponse(tmpl.render(**ctx))


def _chat_query(origin: tuple[str, str, str], run_id: str = "") -> str:
    channel, user_id, chat_id = origin
    params = {"channel": channel, "user_id": user_id, "chat_id": chat_id}
    if run_id:
        params["run_id"] = run_id
    return urllib.parse.urlencode(params)


def _admin_chat_url(origin: tuple[str, str, str], run_id: str = "") -> str:
    return f"/admin/chat?{_chat_query(origin, run_id)}"


def _render_transcript(
    messages_url: str,
    *,
    agent_name: str = "Chat",
    links: list[dict] | None = None,
    admin: bool = False,
) -> HTMLResponse:
    nonce = secrets.token_urlsafe(18)
    page = _render(
        "transcript.html",
        messages_url=messages_url,
        agent_name=agent_name,
        links=links or [],
        admin=admin,
        nonce=nonce,
    )
    page.headers["X-Robots-Tag"] = "noindex, nofollow"
    page.headers["Cache-Control"] = "no-store"
    page.headers["Referrer-Policy"] = "no-referrer"
    page.headers["Content-Security-Policy"] = (
        f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'"
    )
    return page


def _humanize_ts(ts_utc: str, now: datetime, tz: str = "UTC") -> str:
    """Relative "last active" label from a SQLite ``datetime('now')`` UTC string.

    Recent times read as just now / Nm / Nh / Nd ago; older than a week falls
    back to a date in the agent's timezone. "" in, "" out (a never-messaged chat).
    """
    if not ts_utc:
        return ""
    try:
        dt = datetime.strptime(ts_utc, "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
    except ValueError:
        return ts_utc
    delta = max(0.0, (now - dt).total_seconds())
    if delta < 60:
        return "just now"
    if delta < 3600:
        return f"{int(delta // 60)}m ago"
    if delta < 86400:
        return f"{int(delta // 3600)}h ago"
    if delta < 7 * 86400:
        return f"{int(delta // 86400)}d ago"
    try:
        return dt.astimezone(ZoneInfo(tz)).strftime("%Y-%m-%d")
    except ZoneInfoNotFoundError:
        return dt.strftime("%Y-%m-%d")


def _elide_image_data(value: object) -> object:
    """Return a copy of ``value`` with long base64 ``data`` fields replaced by a
    short placeholder, so a captured image payload doesn't bloat the Inspect view.
    Recurses through the message/block dict+list structure; leaves all else as-is.
    """
    if isinstance(value, dict):
        out: dict = {}
        for k, v in value.items():
            if k == "data" and isinstance(v, str) and len(v) > 256:
                out[k] = f"<{len(v)} base64 chars elided>"
            else:
                out[k] = _elide_image_data(v)
        return out
    if isinstance(value, list):
        return [_elide_image_data(v) for v in value]
    return value


def _is_vault_ref(value: str | None) -> bool:
    """True if a stored config value points at the infra vault (issue #35).

    Vault-managed credentials must never be echoed back into a form field — the
    tab/wizard shows a read-only note instead — so callers filter these out.
    """
    return bool(value) and str(value).startswith("${vault:")


async def _wizard_step_context(step: str, config_store: ConfigStore) -> dict[str, str]:
    """Fetch previously-saved config values relevant to a wizard step.

    Returns a flat dict of template variable names to values so that
    navigating *back* in the wizard pre-populates form fields.
    """
    ctx: dict[str, str] = {}
    if step == "llm":
        for key, var in (
            ("agent.llm_provider", "provider"),
            ("agent.anthropic_api_key", "anthropic_api_key"),
            ("agent.openai_api_key", "openai_api_key"),
            ("agent.openai_base_url", "openai_base_url"),
            ("agent.google_api_key", "google_api_key"),
            ("agent.google_base_url", "google_base_url"),
            ("agent.grok_api_key", "grok_api_key"),
            ("agent.grok_base_url", "grok_base_url"),
            ("agent.deepseek_api_key", "deepseek_api_key"),
            ("agent.deepseek_base_url", "deepseek_base_url"),
            ("agent.openrouter_api_key", "openrouter_api_key"),
            ("agent.openrouter_base_url", "openrouter_base_url"),
            ("agent.model", "model"),
        ):
            val = await config_store.get(key)
            # Don't pre-fill a form field with a ${vault:} reference (issue #35).
            if val and not _is_vault_ref(val):
                ctx[var] = val
    elif step == "identity":
        for key, var in (
            ("agent.name", "agent_name"),
            ("agent.owner_name", "owner_name"),
            ("agent.timezone", "timezone"),
        ):
            val = await config_store.get(key)
            if val:
                ctx[var] = val
    elif step == "agent":
        store = await _agent_store_from_config(config_store)
        # Plain dicts so the wizard template (Jinja) can read role/name.
        # The current default is offered as the "Default" radio, not a starter card.
        ctx["agents"] = [  # type: ignore[assignment]
            {"name": p.name, "role": p.role} for p in await store.list_agents() if not p.is_default
        ]
    elif step == "email":
        raw = await config_store.get("email.providers")
        if raw:
            try:
                providers = json.loads(raw)
                if providers and isinstance(providers, list) and providers:
                    p = providers[0]
                    ctx["email_name"] = p.get("name", "")
                    ctx["email_addr"] = p.get("email", "")
                    ctx["email_display_name"] = p.get("display_name", "")
                    ctx["email_imap_host"] = p.get("imap_host", "")
                    ctx["email_imap_port"] = p.get("imap_port", "993")
                    ctx["email_smtp_host"] = p.get("smtp_host", "")
                    ctx["email_smtp_port"] = p.get("smtp_port", "465")
                    ctx["email_login"] = p.get("login", "")
                    ctx["email_password"] = p.get("password", "")
            except json.JSONDecodeError, TypeError:
                pass
    elif step == "telegram":
        for key, var in (
            ("channels.telegram.bot_token", "bot_token"),
            ("channels.telegram.allowed_user_ids", "user_ids"),
        ):
            val = await config_store.get(key)
            if val and not _is_vault_ref(val):
                ctx[var] = val
    elif step == "browser":
        enabled = await config_store.get("tools.browser.enabled")
        if enabled is not None:
            ctx["browser_enabled"] = enabled
    elif step == "imagegen":
        enabled = await config_store.get("tools.imagegen.enabled")
        if enabled is not None:
            ctx["imagegen_enabled"] = enabled
        provider = await config_store.get("tools.imagegen.provider")
        if provider:
            ctx["imagegen_provider"] = provider
        # Auto-detect a reusable LLM key (OpenRouter/OpenAI) → zero-step setup (#55).
        openai_key = await config_store.get("agent.openai_api_key")
        openai_base = (await config_store.get("agent.openai_base_url") or "").lower()
        if openai_key:
            ctx["imagegen_reuse"] = "openrouter" if "openrouter" in openai_base else "openai"
    elif step == "calendar":
        raw = await config_store.get("calendar.providers")
        if raw:
            try:
                providers = json.loads(raw)
                if providers and isinstance(providers, list):
                    p = providers[0]
                    ctx["cal_name"] = p.get("name", "")
                    ctx["cal_url"] = p.get("url", "")
                    ctx["cal_username"] = p.get("username", "")
                    ctx["cal_password"] = p.get("password", "")
            except json.JSONDecodeError, IndexError:
                pass
    elif step == "search":
        val = await config_store.get("search.api_key")
        if val and not _is_vault_ref(val):
            ctx["tavily_key"] = val
        ctx["searxng_url"] = await config_store.get("search.searxng_url") or ""
        ctx["search_provider"] = await config_store.get("search.provider") or "tavily"
    elif step == "admin":
        val = await config_store.get("admin.password_hash")
        if val:
            ctx["admin_key"] = ""
    elif step == "secrets":
        import os as _os

        from core.secret_store import INFRA_VAULT_KEYS
        from core.vault import load_machine_key

        ctx["machine_key_present"] = bool(load_machine_key())  # type: ignore[assignment]
        ctx["env_seed_present"] = bool(  # type: ignore[assignment]
            _os.environ.get("ADMIN_PASSWORD") or _os.environ.get("ADMIN_API_KEY")
        )
        detected = []
        for cfg_key in INFRA_VAULT_KEYS:
            val = await config_store.get(cfg_key)
            if val and not val.startswith("${"):
                detected.append(cfg_key)
        ctx["detected_secrets"] = detected  # type: ignore[assignment]
    return ctx


async def _calendar_providers_context(config_store: ConfigStore) -> list[dict[str, str]]:
    raw = await config_store.get("calendar.providers")
    if not raw:
        return []
    try:
        providers = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(providers, list):
        return []
    cleaned: list[dict[str, str]] = []
    for p in providers:
        if not isinstance(p, dict):
            continue
        cleaned.append(
            {
                "name": str(p.get("name", "")),
                "url": str(p.get("url", "")),
                "username": str(p.get("username", "")),
                "password": str(p.get("password", "")),
            }
        )
    return cleaned


async def _email_account_names(config_store: ConfigStore) -> list[str]:
    """Names of the configured email accounts, for agent-binding UIs (#110)."""
    raw = await config_store.get("email.providers")
    if not raw:
        return []
    try:
        providers = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(providers, list):
        return []
    return [
        str(p.get("name", "")).strip()
        for p in providers
        if isinstance(p, dict) and str(p.get("name", "")).strip()
    ]


async def _contact_providers_context(config_store: ConfigStore) -> list[dict[str, str]]:
    raw = await config_store.get("contacts.providers")
    if not raw:
        return []
    try:
        providers = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(providers, list):
        return []
    cleaned: list[dict[str, str]] = []
    for p in providers:
        if not isinstance(p, dict):
            continue
        cleaned.append(
            {
                "name": str(p.get("name", "")),
                "type": str(p.get("type", "carddav")),
                "url": str(p.get("url", "")),
                "username": str(p.get("username", "")),
                "password": str(p.get("password", "")),
                "client_id": str(p.get("client_id", "")),
                "client_secret": str(p.get("client_secret", "")),
            }
        )
    return cleaned


def _render_wizard_step(
    step: str,
    steps: list[str],
    ctx: dict[str, str] | None = None,
) -> HTMLResponse:
    """Render a wizard step partial with OOB progress dots update."""
    step_html = _jinja_env.get_template(f"wizard/{step}.html").render(
        step_ctx=ctx or {},
    )
    progress_html = _jinja_env.get_template("wizard/progress.html").render(
        steps=steps, current_step=step
    )
    return HTMLResponse(step_html + progress_html)


# ---------------------------------------------------------------------------
# Shared mutable agent state
# ---------------------------------------------------------------------------


class AgentState:
    """Mutable container for the currently running agent."""

    def __init__(self, agent: AgentCore | None = None, status: str = "STOPPED"):
        self.agent: AgentCore | None = agent
        self.status: str = status


# ---------------------------------------------------------------------------
# Live voice-pipeline rebuild (#326)
# ---------------------------------------------------------------------------

# ``voice.*`` settings used to be startup-only: PATCH /config stored them, told
# the user "saved", and the running pipeline kept the old settings until the
# next restart — which is how a live instance ended up with dead STT for 48
# days.  A voice change now rebuilds the pipeline off the request thread and
# swaps it into the agent and every channel.  This object tracks that rebuild so
# the admin UI can report the truth (applying / applied / failed) instead of
# guessing.


class VoiceRebuildState:
    """Status of the background voice rebuild started by PATCH /config."""

    def __init__(self) -> None:
        self.status: str = "idle"  # idle | rebuilding | ok | failed
        self.error: str = ""
        self.generation: int = 0
        self.task: asyncio.Task | None = None


# Restart-required state that survives a page reload.  The banner used to be pure
# DOM state, so a dismissed (or reloaded) page forgot a still-pending restart.
class _RestartState:
    def __init__(self) -> None:
        self.keys: set[str] = set()  # config keys saved but only read at startup
        self.error: str = ""  # set when a live apply failed → restart is the way out


VOICE_REBUILD = VoiceRebuildState()
PENDING_RESTART = _RestartState()


def mark_restart_required(keys: set[str]) -> None:
    """Remember that ``keys`` need a restart to take effect (survives reloads)."""
    PENDING_RESTART.keys |= keys


def clear_restart_required() -> None:
    """Forget pending restarts — called after a successful agent (re)start."""
    PENDING_RESTART.keys.clear()
    PENDING_RESTART.error = ""


def restart_banner() -> dict:
    """Template context for the restart banner (rendered server-side, so it is
    still there after a reload)."""
    return {
        "restart_required": bool(PENDING_RESTART.keys or PENDING_RESTART.error),
        "restart_note": PENDING_RESTART.error,
    }


def _install_voice_pipeline(agent: AgentCore, pipeline: object) -> int:
    """Point the agent and every channel at ``pipeline``.

    Both references matter: the agent synthesizes its own replies through
    ``agent.voice``, while each channel transcribes incoming voice messages
    through ``self.voice``.  Swapping only one leaves half the pipeline stale.
    Returns the number of channels updated.
    """
    agent.voice = pipeline  # type: ignore[assignment]
    channels = getattr(agent, "channels", {}) or {}
    updated = 0
    for channel in channels.values():
        if hasattr(channel, "voice"):
            channel.voice = pipeline
            updated += 1
    return updated


async def _rebuild_voice_pipeline(
    agent: AgentCore, voice_cfg: object, generation: int, state: AgentState
) -> None:
    """Rebuild the pipeline in a worker thread, then swap it in.

    Construction is expensive (Whisper and Kokoro load eagerly), so it must not
    run on the request thread; the old pipeline keeps serving until the new one
    is ready.  A failure leaves the old pipeline in place and surfaces the
    restart banner instead of pretending the save applied.
    """
    from voice.pipeline import build_voice_pipeline

    previous = getattr(agent, "voice", None)
    try:
        pipeline = await asyncio.to_thread(build_voice_pipeline, voice_cfg, previous)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.exception("Voice pipeline rebuild failed — keeping the running pipeline")
        if generation == VOICE_REBUILD.generation:
            VOICE_REBUILD.status = "failed"
            VOICE_REBUILD.error = str(exc) or exc.__class__.__name__
            PENDING_RESTART.error = (
                f"Voice settings saved but could not be applied ({VOICE_REBUILD.error}) "
                "— restart the agent to load them."
            )
        return

    # A newer save (or an agent restart) superseded this rebuild — drop it.
    if generation != VOICE_REBUILD.generation or state.agent is not agent:
        log.info("Discarding superseded voice rebuild (generation %d)", generation)
        return

    updated = _install_voice_pipeline(agent, pipeline)
    VOICE_REBUILD.status = "ok"
    VOICE_REBUILD.error = ""
    log.info(
        "Voice pipeline rebuilt and swapped in (agent + %d channel(s)); enabled=%s",
        updated,
        pipeline is not None,
    )


def _schedule_voice_rebuild(agent: AgentCore, voice_cfg: object, state: AgentState) -> None:
    """Start a background voice rebuild, superseding any still running."""
    VOICE_REBUILD.generation += 1
    generation = VOICE_REBUILD.generation
    VOICE_REBUILD.status = "rebuilding"
    VOICE_REBUILD.error = ""
    PENDING_RESTART.error = ""
    previous = VOICE_REBUILD.task
    if previous is not None and not previous.done():
        previous.cancel()
    VOICE_REBUILD.task = asyncio.create_task(
        _rebuild_voice_pipeline(agent, voice_cfg, generation, state),
        name=f"voice-rebuild-{generation}",
    )


# ---------------------------------------------------------------------------
# In-memory ring buffer for recent log lines
# ---------------------------------------------------------------------------

# Structured entries (not formatted strings) so the Logs tab can filter by
# stream / level / time / text server-side (#75). 5000 lines ≈ a couple of MB and
# gives the stream/time filters enough history to be useful (the view still caps
# at the last 300 matches).
_LOG_BUFFER: collections.deque[dict] = collections.deque(maxlen=5000)

_LOG_INCLUDE_PREFIXES = ("core.", "channels.", "voice.", "tools.")
_LOG_INCLUDE_NAMES = {"core", "channels", "voice", "tools"}

# Model chain-of-thought logger (see core/llm.py). The admin log viewer styles
# lines from this logger distinctly; the template detects them by this name.
_REASONING_LOGGER = "core.llm.reasoning"

# Severity levels offered in the Logs tab filter, low → high.
_LOG_LEVELS = ["DEBUG", "INFO", "WARNING", "ERROR"]

# Timezone for log timestamps (updated after config loads, defaults to UTC).
_LOG_TIMEZONE: str = "UTC"


def set_log_timezone(tz_name: str | None) -> None:
    """Update the log timezone (called after config loads, #289)."""
    global _LOG_TIMEZONE
    if tz_name:
        _LOG_TIMEZONE = tz_name


def _should_capture_log_record(record: logging.LogRecord) -> bool:
    """Return True when a record should be visible in the admin log viewer."""
    name = record.name
    if name in _LOG_INCLUDE_NAMES:
        return True
    return name.startswith(_LOG_INCLUDE_PREFIXES)


def _stream_hue(stream: str) -> int:
    """A stable hue (0-359) for a stream name, so each agent's lines read in a
    consistent colour. Deterministic across restarts (no salted hash())."""
    return (sum(stream.encode()) * 47) % 360


class _BufferHandler(logging.Handler):
    """Logging handler that appends structured records to an in-memory deque."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if not _should_capture_log_record(record):
                return
            stream = current_stream()
            sub = current_subagent()
            message = record.getMessage()
            if sub:
                message = f"[subagent:{sub}] {message}"
            _LOG_BUFFER.append(
                {
                    "ts": record.created,
                    "time": datetime.fromtimestamp(
                        record.created, tz=ZoneInfo(_LOG_TIMEZONE)
                    ).strftime("%H:%M:%S"),
                    "level": record.levelname,
                    "levelno": record.levelno,
                    "name": record.name,
                    "stream": stream,
                    "hue": _stream_hue(stream),
                    "subagent": sub or "",
                    "message": message,
                    "is_reasoning": record.name == _REASONING_LOGGER,
                }
            )
        except Exception:
            pass


def _filter_log_entries(
    entries: list[dict],
    *,
    stream: str = "",
    level: str = "",
    q: str = "",
    since: str = "",
    until: str = "",
    subagent: str = "",
) -> list[dict]:
    """Apply the Logs tab filters. ``stream`` is a regex over the stream name;
    ``level`` is a minimum severity; ``q`` is a case-insensitive substring over
    the message; ``since``/``until`` are ``datetime-local`` bounds; ``subagent``
    is a case-insensitive substring over the emitting subagent's label. Each
    empty filter is a no-op, so the unfiltered case returns everything."""
    try:
        rx = re.compile(stream, re.IGNORECASE) if stream else None
    except re.error:
        rx = None  # a half-typed regex shouldn't blank the viewer
    minlevel = logging.getLevelName(level) if level in _LOG_LEVELS else 0
    ql = q.strip().lower()
    subl = subagent.strip().lower()
    lo = _parse_local_dt(since)
    hi = _parse_local_dt(until)
    out = []
    for e in entries:
        if rx and not rx.search(e["stream"]):
            continue
        if minlevel and e["levelno"] < minlevel:
            continue
        if ql and ql not in e["message"].lower() and ql not in e["name"].lower():
            continue
        if subl and subl not in (e.get("subagent") or "").lower():
            continue
        if lo is not None and e["ts"] < lo:
            continue
        if hi is not None and e["ts"] > hi:
            continue
        out.append(e)
    return out


def _parse_local_dt(value: str) -> float | None:
    """A ``datetime-local`` field (``2026-06-30T14:30``) → epoch seconds, or None."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return None


def install_log_buffer() -> None:
    """Attach the ring-buffer handler to the root logger.

    Also surface model chain-of-thought in the viewer: the reasoning logger is
    silent (WARNING) by default so it never spams server stdout, but the admin
    UI wants it. Bump it to INFO so its records reach the buffer, and filter it
    off the pre-existing console handlers so server logs stay clean.
    """
    root = logging.getLogger()
    logging.getLogger(_REASONING_LOGGER).setLevel(logging.INFO)

    def _drop_reasoning(record: logging.LogRecord) -> bool:
        return record.name != _REASONING_LOGGER

    for existing in root.handlers:  # console handler(s) from basicConfig
        existing.addFilter(_drop_reasoning)

    handler = _BufferHandler()  # added after, so it keeps the reasoning records
    root.addHandler(handler)


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class PermissionRuleIn(BaseModel):
    pattern: str
    level: str  # ALWAYS | ASK | NEVER


class ConfigPatchIn(BaseModel):
    values: dict[str, str]


class SetupStepIn(BaseModel):
    step: str
    values: dict[str, str] = {}


class SkillUpsertIn(BaseModel):
    name: str
    content: str


def _agent_public(agent) -> dict:
    """Agent as JSON for read-only APIs, with the bot token redacted (#29).

    Mirrors how the global Telegram token is redacted in config reads — the token
    is a secret and must not leave the server in cleartext (exports, list views).
    """
    from dataclasses import asdict, replace

    from core.agents import to_markdown
    from core.config_store import _redact

    safe = replace(agent, bot_token=_redact(agent.bot_token))
    return {**asdict(safe), "markdown": to_markdown(safe)}


# ---------------------------------------------------------------------------
# Inbound GitHub App webhooks (issue #210)
# ---------------------------------------------------------------------------

# Everything humux can turn into a task (#237). Agents opt into the
# non-default pairs via ``webhook_events``; everything else GitHub sends is
# ignored.
_GH_SUPPORTED_EVENTS: dict[str, frozenset[str]] = {
    "issues": frozenset({"opened", "reopened", "closed"}),
    "issue_comment": frozenset({"created"}),
    "pull_request": frozenset({"opened", "reopened", "synchronize"}),
    "pull_request_review_comment": frozenset({"created"}),
    "pull_request_review": frozenset({"submitted"}),
    "workflow_run": frozenset({"completed"}),
}
# Default wake set = the pre-#237 behavior (opened/created/reopened only), so
# existing agents don't start waking on closes/pushes/CI without opting in.
_GH_DEFAULT_EVENTS: dict[str, frozenset[str]] = {
    "issues": frozenset({"opened", "reopened"}),
    "issue_comment": frozenset({"created"}),
    "pull_request": frozenset({"opened", "reopened"}),
    "pull_request_review_comment": frozenset({"created"}),
}
_GH_WEBHOOK_KIND = {
    "issues": "issue",
    "issue_comment": "issue comment",
    "pull_request": "pull request",
    "pull_request_review_comment": "PR review comment",
    "pull_request_review": "PR review",
    "workflow_run": "workflow run",
}

# GitHub's issue-closing keywords: threads PR events into the linked issue's
# conversation ("Closes #12" in the PR body → chat github:<repo>#12) so issue
# discussion, PR, and reviews share one history (#237).
_GH_CLOSES_RE = re.compile(
    r"(?:clos(?:e|es|ed)|fix(?:es|ed)?|resolv(?:e|es|ed))\s*:?\s+#(\d+)", re.IGNORECASE
)


def _gh_event_filter(value: object) -> dict[str, frozenset[str]]:
    """The agent's ``webhook_events`` config as ``{event: allowed actions}``.

    Absent/malformed = the legacy default set. A dict picks exact pairs within
    what humux supports: ``{issues: [opened, closed]}`` wakes on those two only.
    Unknown events/actions are dropped silently (a typo wakes less, never more).
    """
    if not isinstance(value, dict):
        return _GH_DEFAULT_EVENTS
    out: dict[str, frozenset[str]] = {}
    for event, actions in value.items():
        supported = _GH_SUPPORTED_EVENTS.get(str(event).strip().lower())
        items = [actions] if isinstance(actions, str) else actions
        if not supported or not isinstance(items, list):
            continue
        picked = frozenset(str(a).strip().lower() for a in items) & supported
        if picked:
            out[str(event).strip().lower()] = picked
    return out


def _gh_auto_set(value: object) -> frozenset[str]:
    """``webhook_auto_events``: ``event`` / ``event.action`` keys that wake the
    agent WITHOUT an @-mention — role triggers (a reviewer must see
    ``pull_request.opened`` without being addressed) while the mention gate
    keeps guarding everything else (#237)."""
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, list):
        return frozenset()
    return frozenset(str(v).strip().lower() for v in items if v and str(v).strip())


# Recently seen X-GitHub-Delivery GUIDs — GitHub retries on timeout and the UI
# has a "Redeliver" button; without this, each replay runs a full autonomous
# turn (duplicate comments, duplicate actions). Bounded FIFO, process-local.
_GH_SEEN_DELIVERIES: collections.OrderedDict[str, None] = collections.OrderedDict()
_GH_SEEN_MAX = 1024
# Strong refs to in-flight webhook turns: the loop only holds a weak reference,
# so a fire-and-forget task could be garbage-collected mid-run.
_GH_TURN_TASKS: set[asyncio.Task] = set()

# Per-thread turn timestamps for the rate cap (#237): author gates stop loops,
# this stops storms — a runaway convention between allowlisted bots would
# otherwise burn tokens unbounded. chat_id -> [monotonic-ish epoch seconds].
_GH_THREAD_TURNS: dict[str, list[float]] = {}
_GH_RATE_DEFAULT = 20  # webhook turns per thread per hour
_GH_RATE_WINDOW = 3600.0

# Accepted-delivery WAL (#237): GitHub gets its 202 immediately and never
# retries, so a restart mid-turn silently loses the event. One JSON file per
# in-flight delivery, removed on completion (success OR handled failure — a
# handled failure frees the GUID for a manual Redeliver instead, because the
# turn's actions may have partially run). Replayed by
# :func:`replay_webhook_deliveries` at startup.
_GH_WAL_DIR = Path("data") / "webhook-wal"


def _gh_rate_exceeded(chat_id: str, limit: int) -> bool:
    """True when this thread already ran ``limit`` turns in the window.
    Records the turn otherwise. Prunes as it goes; the dict stays small because
    keys with no recent turns are dropped."""
    now = time.time()
    stale = [k for k, v in _GH_THREAD_TURNS.items() if all(now - t >= _GH_RATE_WINDOW for t in v)]
    for key in stale:
        del _GH_THREAD_TURNS[key]
    turns = [t for t in _GH_THREAD_TURNS.get(chat_id, []) if now - t < _GH_RATE_WINDOW]
    if len(turns) >= limit:
        _GH_THREAD_TURNS[chat_id] = turns
        return True
    turns.append(now)
    _GH_THREAD_TURNS[chat_id] = turns
    return False


def _gh_wal_write(delivery: str, record: dict) -> None:
    try:
        _GH_WAL_DIR.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", delivery)[:120]
        (_GH_WAL_DIR / f"{safe}.json").write_text(json.dumps(record))
    except OSError:  # WAL is belt-and-braces; never fail the delivery over it
        log.exception("webhook WAL write failed (delivery=%s)", delivery)


def _gh_wal_remove(delivery: str) -> None:
    try:
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", delivery)[:120]
        (_GH_WAL_DIR / f"{safe}.json").unlink(missing_ok=True)
    except OSError:
        pass


def _gh_ack_target(event: str, payload: dict, repo: str) -> str:
    """API path to react 👀 on for this event, or "" when there is nothing
    sensible to react to (#241). Reviews have no reactions API — fall back to
    the PR itself; workflow runs have no reactable surface at all."""
    comment = payload.get("comment") or {}
    if event == "issue_comment" and comment.get("id"):
        return f"repos/{repo}/issues/comments/{comment['id']}/reactions"
    if event == "pull_request_review_comment" and comment.get("id"):
        return f"repos/{repo}/pulls/comments/{comment['id']}/reactions"
    if event in {"issues", "pull_request", "pull_request_review"}:
        number = (payload.get("issue") or payload.get("pull_request") or {}).get("number")
        if number is not None:
            return f"repos/{repo}/issues/{number}/reactions"
    return ""


async def _execute_webhook_turn(
    core,
    secret_store,
    agent_name: str,
    gh: dict,
    task: str,
    chat_id: str,
    repo: str,
    delivery: str,
    ack: str = "",
) -> None:
    """Run one accepted webhook delivery as an autonomous agent turn.

    Shared by the live route and startup replay (which passes no ``ack`` — the
    event is long past by then). channel="system": autonomous background turn
    (auto-approved writes, no confirmation round-trips — nobody can answer one
    on a webhook). chat_id keeps per-thread continuity.
    """

    async def _mint() -> str | None:
        """Fresh installation token (cached ~1h in core.github_app); best-effort."""
        try:
            from core.tools import _agent_gh_token

            agent = await core.agents.get(agent_name)
            resolve = secret_store.infra_resolve if secret_store else (lambda _n: None)
            return _agent_gh_token(gh, agent_name, core.config, resolve) if agent else None
        except Exception:  # noqa: BLE001 — ack/digest are best-effort extras
            log.exception("webhook token mint failed (agent=%s)", agent_name)
            return None

    want_ack = bool(ack) and gh.get("webhook_ack", True)
    try:
        token = None
        if want_ack or gh.get("webhook_digest", True):
            token = await _mint()
        # 👀 ack (#241): a visible "an agent is on it" in the GitHub UI, with
        # the agent's own identity, before the (slow) turn runs.
        if want_ack and token:
            from core import github_digest

            await github_digest.ack_reaction(ack, token)
        # Thread digest (#237): the agent's history only holds turns IT was
        # woken for — prepend the current GitHub state of the thread so the
        # turn decides from facts, not from a partial memory. Best-effort:
        # no token / API down / disabled → the bare event, as before.
        if token and gh.get("webhook_digest", True):
            try:
                from core import github_digest

                number = chat_id.rsplit("#", 1)[-1]
                if number.isdigit():
                    digest = await github_digest.thread_digest(repo, int(number), token)
                    if digest:
                        task = f"{task}\n{digest}"
            except Exception:  # noqa: BLE001 — digest must never sink a turn
                log.exception("webhook digest failed (agent=%s chat=%s)", agent_name, chat_id)
        # The final reply is deliberately NOT delivered anywhere (#239): a
        # pinned/heuristic Telegram chat is out-of-band — the message lands in
        # a conversation whose history the agent doesn't share, so follow-ups
        # reference something it has no memory of. The turn's record lives on
        # GitHub and in the thread chat; the agent reaches the owner with
        # send_message when something genuinely needs them.
        # steerable (#266): if this thread's previous turn is still running, the
        # event (with its fresh digest) is injected INTO that turn between tool
        # rounds instead of queueing behind it — the working agent learns about
        # the new comment now, not after redoing the thread from stale premises.
        # If the turn finishes before draining it, the event runs as its own
        # turn, unchanged.
        response = await core.process(
            message=task,
            channel="system",
            user_id="github",
            chat_id=chat_id,
            agent_name=agent_name,
            steerable=True,
        )
        text = (response.text or "").strip()
        if text:
            log.debug("webhook turn reply discarded (agent=%s chat=%s)", agent_name, chat_id)
        if delivery:
            _gh_wal_remove(delivery)
        # Turn-done ack (#268): 🚀 on the same item the 👀 landed on — the
        # thread shows picked-up AND finished without tailing logs. For a
        # steered event this executor resumed only when the carrying turn
        # ended (it waits on the chat lock), so its own target closes at the
        # right moment too. Re-mint: a long turn can outlive the ~1h token.
        if want_ack:
            from core import github_digest

            token = await _mint()
            if token:
                await github_digest.ack_reaction(ack, token, content="rocket")
    except Exception:
        # Forget the GUID so GitHub's "Redeliver" can retry a failed turn (a
        # completed turn stays deduped). Drop the WAL entry too: the turn's
        # actions may have partially run, so replay must be a HUMAN decision
        # (Redeliver), never automatic.
        _GH_SEEN_DELIVERIES.pop(delivery, None)
        if delivery:
            _gh_wal_remove(delivery)
        log.exception("GitHub webhook turn failed (agent=%s)", agent_name)
        # Failure ack (#268): 😕 — the turn DIED, visible on the thread instead
        # of only in the logs. Best-effort like every reaction.
        if want_ack:
            from core import github_digest

            token = await _mint()
            if token:
                await github_digest.ack_reaction(ack, token, content="confused")


async def replay_webhook_deliveries(agent_state, secret_store) -> int:
    """Re-run webhook deliveries that were accepted but lost to a restart (#237).

    Called once at startup, after the agent core is up. Returns the number of
    deliveries replayed. A delivery whose agent is gone or has webhooks
    disabled is dropped (its WAL file removed) — config changed, the event is
    stale.
    """
    core = getattr(agent_state, "agent", None)
    if core is None or not _GH_WAL_DIR.is_dir():
        return 0
    replayed = 0
    for path in sorted(_GH_WAL_DIR.glob("*.json")):
        try:
            record = json.loads(path.read_text())
            agent = await core.agents.get(str(record.get("agent_name") or ""))
            gh = (agent.tool_config.get("gh") if agent and agent.enabled else None) or {}
            if not (gh.get("enabled") and gh.get("webhook_secret")):
                path.unlink(missing_ok=True)
                continue
            delivery = str(record.get("delivery") or "")
            if delivery:  # keep the GUID deduped across the replay
                _GH_SEEN_DELIVERIES[delivery] = None
            turn = asyncio.create_task(
                _execute_webhook_turn(
                    core,
                    secret_store,
                    str(record["agent_name"]),
                    gh,
                    str(record["task"]),
                    str(record["chat_id"]),
                    str(record.get("repo") or ""),
                    delivery,
                )
            )
            _GH_TURN_TASKS.add(turn)
            turn.add_done_callback(_GH_TURN_TASKS.discard)
            replayed += 1
        except Exception:  # noqa: BLE001 — one bad WAL file must not stop the rest
            log.exception("webhook WAL replay failed for %s", path.name)
            path.unlink(missing_ok=True)
    if replayed:
        log.info("Replayed %d webhook delivery(ies) from WAL", replayed)
    return replayed


def _github_sig_ok(secret: str, body: bytes, header: str | None) -> bool:
    """Verify GitHub's ``X-Hub-Signature-256`` HMAC over the raw body."""
    if not header or not header.startswith("sha256="):
        return False
    digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    # Compare as bytes: compare_digest raises on non-ASCII str input, and the
    # header is attacker-controlled.
    return hmac.compare_digest(header.removeprefix("sha256=").encode(), digest.encode())


def _github_event_task(
    event: str,
    payload: dict,
    allowed_authors: set[str] | None = None,
    mention: str = "",
    events: dict[str, frozenset[str]] | None = None,
    auto: frozenset[str] = frozenset(),
) -> tuple[str, str, str] | None:
    """Turn a webhook delivery into ``(task, chat_id, repo)``, or ``None`` to ignore.

    ``chat_id`` is the synthetic per-thread key ``github:<repo>#<n>`` so follow-up
    events on the same topic land in the same conversation (history continuity).
    ``n`` is the ISSUE a PR declares it closes when it does (#237): the issue
    discussion, its PR, and the PR's reviews are one unit of work — one thread.

    ``allowed_authors`` is the agent's ``webhook_users`` gate (lowercased logins):
    ``None`` = anyone, a set = only those senders (empty = nobody). Bot senders are
    dropped unless explicitly listed — the loop guard: our own App's actions echo
    back as webhook deliveries, and two bots answering each other never ends;
    naming another App's ``other[bot]`` is an explicit trust decision.

    ``mention`` is the App's GitHub handle (lowercased, no ``@``): when set, only
    events whose text actually mentions ``@handle`` wake the agent — except the
    ``auto`` set (``event`` / ``event.action`` keys), which wakes regardless — and
    events sent by ``handle[bot]`` itself are dropped unconditionally — the
    code-level self-loop guard (neither ``webhook_users`` nor ``auto`` overrides
    it).

    ``events`` is the agent's wake map from :func:`_gh_event_filter` (default:
    the legacy set).
    """
    action = str(payload.get("action") or "")
    if action not in (events or _GH_DEFAULT_EVENTS).get(event, frozenset()):
        return None
    sender = payload.get("sender") or {}
    login = str(sender.get("login") or "").strip().lower()
    if mention and login == f"{mention}[bot]":
        return None
    if allowed_authors is not None and login not in allowed_authors:
        return None
    if allowed_authors is None and sender.get("type") == "Bot":
        return None
    repo = (payload.get("repository") or {}).get("full_name") or ""
    if event == "workflow_run":
        # CI result: no issue/PR object — resolve the PR from the run itself.
        # Runs not tied to a PR (push to main, cron) have no thread to land in.
        run = payload.get("workflow_run") or {}
        prs = run.get("pull_requests") or []
        number = (prs[0] or {}).get("number") if prs else None
        item = {
            "title": f"{run.get('name') or 'workflow'} → {run.get('conclusion') or '?'}",
            "body": (
                f"Workflow '{run.get('name')}' concluded **{run.get('conclusion')}** "
                f"on branch '{run.get('head_branch')}' (PR #{number}).\n"
                f"Logs: {run.get('html_url') or ''}"
            ),
            "user": sender,
            "html_url": run.get("html_url") or "",
        }
    else:
        item = payload.get("issue") or payload.get("pull_request") or {}
        number = item.get("number")
    if not repo or number is None:
        return None
    comment = payload.get("comment") or payload.get("review") or {}
    body = str(comment.get("body") or item.get("body") or "")
    # Boundaries on both sides, hyphen-aware ((?![\w-]) not \b): "@my-agent"
    # must match neither "@my-agent-2" nor "ops@my-agent" (an email is not a
    # mention — GitHub requires the @ not be preceded by a word char).
    # Comment events check the COMMENT body only: matching the thread title too
    # would wake the agent on every later comment of a once-mentioning thread.
    if mention and event not in auto and f"{event}.{action}" not in auto:
        text = body if comment else f"{item.get('title') or ''}\n{body}"
        if not re.search(rf"(?<![\w-])@{re.escape(mention)}(?![\w-])", text, re.IGNORECASE):
            return None
    author = (comment.get("user") or item.get("user") or {}).get("login") or ""
    url = comment.get("html_url") or item.get("html_url") or ""
    # Thread key: a PR that closes an issue threads under THAT issue. The PR
    # body rides ``pull_request`` on PR events and ``issue`` on comment events
    # (GitHub represents a PR comment thread as an issue whose body is the
    # PR's). Plain issues have no closing keywords pointing elsewhere — a
    # stray "fixes #N" in an issue body must not re-thread it, hence PR-only.
    topic = number
    is_pr = bool(payload.get("pull_request")) or "pull_request" in (payload.get("issue") or {})
    if is_pr:
        linked = _GH_CLOSES_RE.search(str(item.get("body") or ""))
        if linked:
            topic = int(linked.group(1))
    headline = _GH_WEBHOOK_KIND[event]
    if event == "pull_request_review":
        headline += f" ({(payload.get('review') or {}).get('state') or ''})"
    # An installation token can't discover its own App slug, so tell the agent
    # who it is on GitHub when the handle is configured (#239).
    identity = f"You act on GitHub as @{mention}[bot]. " if mention else ""
    task = (
        f"[GitHub] New {headline} ({action}) in {repo}: "
        f"#{number} {item.get('title') or ''}\n"
        f"Author: @{author}\nURL: {url}\n"
        f"---\n{body[:4000]}\n---\n"
        f"Your GitHub App received this event. {identity}Act autonomously with the "
        "`gh` CLI (you are authenticated as your bot identity): investigate and, if "
        "a reply or action is warranted, do it. Your final reply here is discarded — "
        "it is not delivered to anyone. If the owner genuinely must know something, "
        "use the send_message tool."
    )
    return task, f"github:{repo}#{topic}", repo


# (channel_key, base_chat_id) -> (title, expiry_epoch). Titles come from live
# Telegram getChat lookups when the agent editor opens; 10 minutes is fresh
# enough for chat names and makes repeat opens free.
_CHAT_TITLE_TTL = 600
_chat_title_cache: dict[tuple[str, str], tuple[str, float]] = {}


async def _resolve_chat_titles(core, chats: list[dict]) -> None:
    """Best-effort human labels for Telegram chat ids, set as ``title`` in place.

    humux stores no chat names, so ask the running bot via ``getChat`` — all
    lookups concurrently, capped at 2s total, per-id 10-min TTL cache. Any
    failure (bot down, chat gone, timeout) just leaves the bare id, like today.
    """
    if core is None or not chats:
        return
    now = time.time()

    async def one(entry: dict) -> None:
        base = str(entry["chat_id"]).split(":", 1)[0]
        key = (entry["channel"], base)
        hit = _chat_title_cache.get(key)
        if hit and hit[1] > now:
            entry["title"] = hit[0]
            return
        bot = getattr(getattr(core.channels.get(entry["channel"]), "app", None), "bot", None)
        if bot is None:
            return
        try:
            chat = await bot.get_chat(base)
        except Exception:
            return
        names = [getattr(chat, "first_name", None), getattr(chat, "last_name", None)]
        title = (
            getattr(chat, "title", None)
            or getattr(chat, "username", None)
            or " ".join(filter(None, names))
        )
        if title:
            _chat_title_cache[key] = (title, now + _CHAT_TITLE_TTL)
            entry["title"] = title

    try:
        await asyncio.wait_for(asyncio.gather(*(one(e) for e in chats)), timeout=2)
    except Exception:  # noqa: BLE001 — labels are cosmetic, never fail the page
        pass


class AgentUpsertIn(BaseModel):
    name: str
    agent_name: str = ""
    role: str = ""
    voice: str = ""
    character: str = ""
    skills: list[str] = []
    tools: list[str] = []
    spawnable_agents: list[str] = []  # delegation trust list; empty = any agent
    secrets: list[str] = []
    bot_token: str = ""  # per-agent Telegram bot (#29); empty = no own bot
    allowed_user_ids: str = ""  # comma/newline-separated; empty = inherit global
    tool_config: dict = {}  # per-agent external-tool config (gh/browser) — #93
    email_accounts: list[dict] = []  # [{account, access_level, is_sender_identity}] — #110
    calendar_accounts: list[dict] = []  # [{account, access_level}] — #110
    contacts_accounts: list[dict] = []  # [{account, access_level}] — #110 (contacts)
    chat_settings: dict = {}  # {chat_id: {mode, users}} per-chat trigger/DM gate — #129
    group_chat: dict = {}  # {enabled, reply_when_addressed_only, ignore_bots} group rooms — #133
    # Per-agent LLM override {provider, model, thinking_level, max_tokens,
    # temperature}; {} = inherit the global LLM config.
    llm: dict = {}
    cot_feedback: str = "placeholder"  # Telegram thinking feedback: placeholder | reaction
    gh_token: str = ""  # this agent's GitHub PAT → infra vault; empty = leave unchanged
    raw: str = ""  # when set, the markdown doc is parsed instead of the fields above


class PasswordChangeIn(BaseModel):
    current_password: str
    new_password: str


class CalendarProvidersIn(BaseModel):
    providers: list[dict[str, str]]


class GoogleOAuthClientIn(BaseModel):
    client_id: str
    client_secret: str


class WhatsAppTestIn(BaseModel):
    pass


class ContactProvidersIn(BaseModel):
    providers: list[dict[str, str]]


class EmailProvidersIn(BaseModel):
    providers: list[dict[str, str]]


class EmailTestIn(BaseModel):
    """One email account to probe for IMAP + SMTP reachability (#110)."""

    imap_host: str = ""
    imap_port: str = "993"
    smtp_host: str = ""
    smtp_port: str = "465"
    login: str = ""
    email: str = ""
    password: str = ""


class CalendarTestIn(BaseModel):
    """One CalDAV account to probe for reachability (#110)."""

    url: str = ""
    username: str = ""
    password: str = ""


class PromptPreviewIn(BaseModel):
    message: str = ""
    include_memories: bool = True


class VoicePreviewIn(BaseModel):
    # Bounded so an authenticated admin can't request synthesis of megabytes of
    # text (RAM / worker-thread exhaustion). A preview is a short sample.
    voice: str = Field("", max_length=64)
    text: str = Field("Hi! This is a quick preview of this voice.", max_length=600)
    lang: str = Field("", max_length=16)  # Kokoro pronunciation override; "" = derive from voice


class STTTestIn(BaseModel):
    mode: str = Field("local", max_length=16)  # "local" or "remote"; anything else → local


class TypeSafeModelsIn(BaseModel):
    api_key: str = ""


# Bundled real speech; see voice/samples/README.md for provenance and license.
_STT_TEST_SAMPLE = Path(__file__).resolve().parent.parent / "voice/samples/test-stt.ogg"

# ---------------------------------------------------------------------------
# Auth dependency
# ---------------------------------------------------------------------------

_bearer = HTTPBearer(auto_error=False)


def _make_auth_dependency(
    config_store: ConfigStore,
    secret_store: SecretStore | None = None,
    *,
    require_configured_login: bool = False,
):
    """Return a FastAPI dependency that validates the admin API key.

    On a successful auth, if the agent secrets vault is still locked, the
    bearer password is used to unseal it (issue #19) — so the first admin page
    view after a boot caches the DEK for the agent runtime.
    """

    async def _check_auth(
        credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    ) -> None:
        setup_complete = await config_store.is_setup_complete()
        configured = (
            setup_complete
            and await config_store.get("admin.password_hash")
            and await config_store.get("admin.password_salt")
        )
        if not require_configured_login and not configured:
            return

        if (
            not configured
            or not credentials
            or not await config_store.verify_admin_password(credentials.credentials)
        ):
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

        # Auth passed — unseal the agent vault if it isn't already.
        if secret_store is not None and not secret_store.agent_unsealed():
            try:
                await secret_store.unseal_agent(credentials.credentials)
            except Exception:
                log.exception("Failed to unseal agent vault on auth")

    return _check_auth


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_admin_app(
    agent_state: AgentState,
    config_store: ConfigStore,
    lifespan=None,
    secret_store: SecretStore | None = None,
) -> tuple[FastAPI, object]:
    wacli = WacliManager()

    if lifespan is None:

        @asynccontextmanager
        async def _lifespan(app: FastAPI):  # noqa: ANN001
            yield
            await wacli.stop_auth()

        lifespan = _lifespan

    app = FastAPI(
        title="Personal Agent Admin",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.wacli = wacli

    # Mount static files
    static_dir = Path(__file__).parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # Serve the service worker from root so its scope covers "/" (the manifest
    # start_url). A SW served from /static/ only controls /static/ and can't make
    # the app installable. Public (no auth) so the browser can fetch it pre-login.
    @app.get("/sw.js", include_in_schema=False)
    async def service_worker() -> Response:
        return FileResponse(
            static_dir / "sw.js",
            media_type="text/javascript",
            headers={"Cache-Control": "no-cache"},
        )

    # ── Agent web artifacts (public files under {workspace}/artifacts/, issue #82) ──
    @app.get("/artifacts/{artifact_id}", response_model=None)
    async def artifact_root(artifact_id: str) -> Response:
        # Redirect to the trailing-slash form so relative links inside the
        # artifact (href="style.css", "img/logo.png") resolve under /artifacts/<slug>/.
        # Validate first so a malformed slug never reaches the Location header.
        if not valid_id(artifact_id):
            return HTMLResponse(NOT_FOUND_HTML, status_code=404)
        return RedirectResponse(f"/artifacts/{artifact_id}/", status_code=307)

    @app.get("/artifacts/{artifact_id}/{file_path:path}", response_model=None)
    async def serve_artifact(artifact_id: str, file_path: str = "") -> Response:
        """Serve a file from ``{workspace}/artifacts/<slug>/``. No auth — the slug
        is the only handle (artifacts are public shareables, issue #82).

        ``resolve`` blocks traversal/dotfiles/symlinks/hardlinks and anything
        outside the artifacts dir, so a sibling source file or a planted link to
        ``../.env`` can't leak. The CSP sandbox keeps artifact JS off the admin
        origin's localStorage; nosniff stops MIME-sniffing.
        """
        base = await serving_base(config_store)
        target = resolve(base, artifact_id, file_path) if base else None
        if target is None:
            return HTMLResponse(NOT_FOUND_HTML, status_code=404)
        return FileResponse(
            target,
            headers={
                "Content-Security-Policy": ARTIFACT_CSP,
                "X-Content-Type-Options": "nosniff",
            },
        )

    auth = _make_auth_dependency(config_store, secret_store)
    private_read_auth = _make_auth_dependency(
        config_store, secret_store, require_configured_login=True
    )

    # Public shares explicitly opt in to subagent runs. The admin viewer serves
    # the same UI with bearer-authenticated data.
    async def _shared_chat(token: str) -> tuple[ConversationHistory, WebShare]:
        history = await _history_from_config(config_store)
        share = await history.resolve_web_token(token)
        if share is None:
            raise HTTPException(404, "Chat not found")
        return history, share

    async def _transcript_metadata(
        history: ConversationHistory,
        origin: tuple[str, str, str],
        run_id: str,
        token: str = "",
        *,
        include_subagents: bool,
    ) -> tuple[str, list[dict]]:
        runs = await history.list_subagent_chats(origin) if include_subagents else []
        selected = next((run for run in runs if run["run_id"] == run_id), None)
        if run_id and selected is None:
            raise HTTPException(404, "Subagent chat not found")

        def chat_url(child_id: str = "") -> str:
            if token:
                return f"/t/{token}/subagents/{child_id}" if child_id else f"/t/{token}"
            return _admin_chat_url(origin, child_id)

        name = await history.get_chat_agent(*origin)
        name = name or await config_store.get("agent.name") or "Assistant"
        links = []
        if runs:
            links.append({"label": f"Main chat · {name}", "url": chat_url(), "current": not run_id})
            labels = collections.Counter(run["label"] for run in runs)
            for run in runs:
                label, child_id = run["label"], run["run_id"]
                links.append(
                    {
                        "label": f"{label} · {child_id}" if labels[label] > 1 else label,
                        "url": chat_url(child_id),
                        "current": child_id == run_id,
                    }
                )
        return selected["label"] if selected else name, links

    async def _transcript_feed(
        history: ConversationHistory,
        origin: tuple[str, str, str],
        run_id: str,
        after: int,
        token: str = "",
        *,
        include_subagents: bool,
    ) -> JSONResponse:
        name, links = await _transcript_metadata(
            history, origin, run_id, token, include_subagents=include_subagents
        )
        rows = (
            await history.subagent_transcript_rows(run_id, after=after)
            if run_id
            else await history.transcript_rows(*origin, after=after)
        )
        agent = agent_state.agent
        activity = agent.transcript_activity(origin, run_id) if agent is not None else None
        return JSONResponse(
            {
                "agent_name": name,
                "links": links,
                "activity": activity,
                "entries": to_entries(rows),
                "cursor": rows[-1]["id"] if rows else max(0, after),
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/t/{token}", response_model=None)
    @app.get("/t/{token}/subagents/{run_id}", response_model=None)
    async def transcript_page(token: str, run_id: str = "") -> Response:
        history, share = await _shared_chat(token)
        name, links = await _transcript_metadata(
            history, share.origin, run_id, token, include_subagents=share.include_subagents
        )
        path = f"/t/{token}/subagents/{run_id}" if run_id else f"/t/{token}"
        return _render_transcript(f"{path}/messages", agent_name=name, links=links)

    @app.get("/t/{token}/messages", response_model=None)
    @app.get("/t/{token}/subagents/{run_id}/messages", response_model=None)
    async def transcript_messages(token: str, run_id: str = "", after: int = 0) -> Response:
        history, share = await _shared_chat(token)
        return await _transcript_feed(
            history, share.origin, run_id, after, token, include_subagents=share.include_subagents
        )

    @app.get("/admin/chat")
    async def admin_transcript_page(
        channel: str = "", user_id: str = "", chat_id: str = "", run_id: str = ""
    ) -> HTMLResponse:
        # Top-level navigation cannot send the bearer header, so serve the
        # viewer shell and let its same-origin poll authenticate like the dashboard.
        query = _chat_query((channel, user_id, chat_id), run_id)
        return _render_transcript(f"/admin/chat/messages?{query}", admin=True)

    @app.get("/admin/chat/messages", dependencies=[Depends(private_read_auth)])
    async def admin_transcript_messages(
        channel: str = "", user_id: str = "", chat_id: str = "", run_id: str = "", after: int = 0
    ) -> JSONResponse:
        history = await _history_from_config(config_store)
        return await _transcript_feed(
            history, (channel, user_id, chat_id), run_id, after, include_subagents=True
        )

    async def _resolved_config():
        """Export the Config with ``${vault:NAME}`` references resolved.

        The infra vault owns migrated credentials (issue #35), so any code that
        reconstructs a live Config from the store — rebuilding the LLM/search
        clients, testing embeddings — must resolve vault refs or it would hand a
        literal ``${vault:…}`` string to a client. ``secret_store`` is absent in
        some unit tests; fall back to the unresolved export there.
        """
        if secret_store is not None:
            return await config_store.export_to_config(vault_resolve=secret_store.infra_resolve)
        return await config_store.export_to_config()

    # LLM provider credential keys that auto-migrate into the vault on save
    # (issue #114). Base URLs are not secrets and stay as plaintext config.
    _AUTOVAULT_KEYS = {
        "agent.anthropic_api_key",
        "agent.openai_api_key",
        "agent.google_api_key",
        "agent.grok_api_key",
        "agent.deepseek_api_key",
        "agent.openrouter_api_key",
        "decisions.api_key",
    }

    async def _preserve_vault_refs(values: dict) -> dict:
        """Guard vault-managed secret keys on write.

        * Auto-vault (issue #114): a freshly-typed LLM provider key is encrypted
          into the infra vault and its config value replaced with a
          ``${vault:NAME}`` reference, so no plaintext provider credential ever
          lands in the config store. Falls back to plaintext only when no
          machine key is configured.
        * Preserve (issue #35): once a credential lives in the vault its tab
          shows a read-only note that submits empty (or echoes the ref); dropping
          those writes stops them orphaning the ``${vault:NAME}`` reference. A
          real, freshly-typed value is always allowed through, so re-entering a
          key still works.
        """
        from core.secret_store import INFRA_VAULT_KEYS

        out = dict(values)
        for key, vname in INFRA_VAULT_KEYS.items():
            if key not in out:
                continue
            incoming = str(out[key])
            if incoming and not incoming.startswith("${"):
                if (
                    key in _AUTOVAULT_KEYS
                    and secret_store is not None
                    and secret_store.infra.available
                ):
                    await secret_store.set_infra_secret(
                        vname, incoming, f"saved from LLM settings ({key})"
                    )
                    out[key] = f"${{vault:{vname}}}"
                continue
            if _is_vault_ref(await config_store.get(key)):
                del out[key]
        return out

    # Keys managed by dedicated tabs — excluded from the generic Config tab.
    _IDENTITY_KEYS = {
        "agent.character",
        "agent.name",
        "agent.owner_name",
        "agent.timezone",
    }
    _LLM_KEYS = {
        "agent.llm_provider",
        "agent.anthropic_api_key",
        "agent.openai_api_key",
        "agent.openai_base_url",
        "agent.google_api_key",
        "agent.google_base_url",
        "agent.grok_api_key",
        "agent.grok_base_url",
        "agent.deepseek_api_key",
        "agent.deepseek_base_url",
        "agent.openrouter_api_key",
        "agent.openrouter_base_url",
        "agent.model",
        "decisions.api_key",
        # Retired settings can still exist in older config databases.
        "reply_decision.provider",
        "reply_decision.model",
        "reply_decision.thinking_level",
    }
    _SEARCH_PREFIX = "search."
    _MEMORY_PREFIX = "memory."
    _CHANNEL_PREFIX = "channels."
    _SCHEDULER_PREFIX = "scheduler."
    _CALENDAR_PREFIX = "calendar."
    _CONTACTS_PREFIX = "contacts."
    _YOU_PREFIX = "you."
    _VOICE_PREFIX = "voice."
    _HISTORY_PREFIX = "history."
    _EMAIL_PREFIX = "email."
    _PROMPT_PREFIX = "prompt."
    _TOOLS_PREFIX = "tools."
    _WORKSPACE_PREFIX = "workspace."
    _COMPACTION_PREFIX = "compaction."

    def _is_managed_key(key: str) -> bool:
        """Return True if this key is managed by a dedicated tab (not Config)."""
        if key in _IDENTITY_KEYS or key in _LLM_KEYS:
            return True
        for prefix in (
            _SEARCH_PREFIX,
            _MEMORY_PREFIX,
            _CHANNEL_PREFIX,
            _SCHEDULER_PREFIX,
            _CALENDAR_PREFIX,
            _CONTACTS_PREFIX,
            _YOU_PREFIX,
            _VOICE_PREFIX,
            _HISTORY_PREFIX,
            _EMAIL_PREFIX,
            _PROMPT_PREFIX,
            _TOOLS_PREFIX,
            _WORKSPACE_PREFIX,
            _COMPACTION_PREFIX,
        ):
            if key.startswith(prefix):
                return True
        return False

    # ── Health ──────────────────────────────────────────────────────────

    @app.get("/health")
    async def health() -> dict:
        agent = agent_state.agent
        setup_complete = await config_store.is_setup_complete()
        return {
            "status": "ok",
            "setup_complete": setup_complete,
            "agent_running": agent is not None and bool(agent.channels),
        }

    # ── Page routes (full HTML pages) ──────────────────────────────────

    @app.get("/login", response_class=HTMLResponse)
    async def login_page() -> HTMLResponse:
        """Login page for the admin dashboard."""
        return _render("login.html")

    @app.get("/setup", response_model=None)
    async def setup_page() -> Response:
        """Setup wizard page."""
        from core.config_store import SETUP_STEPS

        complete = await config_store.is_setup_complete()
        if complete:
            return RedirectResponse("/admin", status_code=302)

        step = await config_store.get_setup_step()
        step_ctx = await _wizard_step_context(step, config_store)
        return _render("setup.html", steps=SETUP_STEPS, current_step=step, step_ctx=step_ctx)

    @app.get("/admin", response_model=None)
    async def admin_page() -> Response:
        """Admin dashboard page."""
        setup_complete = await config_store.is_setup_complete()
        if not setup_complete:
            return RedirectResponse("/setup", status_code=302)
        owner_name = await config_store.get("agent.owner_name") or ""
        agent_name = await config_store.get("agent.name") or ""
        return _render(
            "dashboard.html",
            owner_name=owner_name,
            agent_name=agent_name,
            **restart_banner(),
        )

    @app.get("/admin/skills/new", response_model=None)
    async def admin_skill_new() -> Response:
        """New skill editor page."""
        setup_complete = await config_store.is_setup_complete()
        if not setup_complete:
            return RedirectResponse("/setup", status_code=302)
        return _render(
            "skill_editor.html",
            skill_name="",
            skill_content="",
            skill_origin="",
            is_new=True,
        )

    @app.get("/admin/skills/{name}", response_model=None)
    async def admin_skill_editor(name: str) -> Response:
        """Skill editor page."""
        setup_complete = await config_store.is_setup_complete()
        if not setup_complete:
            return RedirectResponse("/setup", status_code=302)
        store = await _skills_store_from_config(config_store)
        skill = await store.get_skill(name)
        if not skill:
            raise HTTPException(404, f"Skill not found: {name}")
        return _render(
            "skill_editor.html",
            skill_name=skill.get("name", ""),
            skill_content=skill.get("content", ""),
            skill_origin=skill.get("origin") or "",
            is_new=False,
        )

    async def _agent_editor_ctx() -> dict:
        """Shared context for the agent editor: all skills + gateable tools.

        A globally-disabled feature (e.g. artifacts) is dropped so its tool is
        hidden from the agent scope UI.
        """
        store = await _skills_store_from_config(config_store)
        # Skills carry a summary; tools get a short static blurb (#135) so the
        # editor can show what each does next to its checkbox.
        all_skills = [
            {"name": s["name"], "summary": s.get("summary", "")} for s in await store.list_skills()
        ]
        sub_enabled = await config_store.get("subagents.enabled")
        sub_on = sub_enabled is None or sub_enabled == "true"
        ig_on = (await config_store.get("tools.imagegen.enabled")) == "true"
        ws_on = (await config_store.get("workspace.enabled")) == "true" and bool(
            (await config_store.get("workspace.directory") or "").strip()
        )
        return {
            "all_skills": all_skills,
            "all_tools": [
                {"name": t, "desc": TOOL_DESCRIPTIONS.get(t, "")}
                for t in gateable_tools_for(
                    subagents_enabled=sub_on,
                    imagegen_enabled=ig_on,
                    workspace_enabled=ws_on,
                )
            ],
            # Global Voice (STT/TTS) settings — the editor's Identity tab now hosts
            # this panel (#135); it moved off the Agents list tab.
            **await _voice_context(),
            # External CLI tools that support a per-agent identity (#93). Only the
            # system-wide enabled ones are offered, so the registry stays the
            # source of truth for what exists.
            "tool_specs": [
                {"key": s.key, "label": s.label, "summary": s.summary}
                for s in tool_registry()
                if (await config_store.get(f"tools.{s.key}.enabled")) == "true"
            ],
            # Agent slugs offerable as a delegation trust list (spawnable_agents).
            "all_agents": [
                a.name for a in await (await _agent_store_from_config(config_store)).list_agents()
            ],
            "infra_available": bool(secret_store and secret_store.infra.available),
            # Existing infra-vault secret names an agent can reuse as its gh token
            # instead of storing its own copy (#93). Infra vault only (boot-unsealed,
            # so it resolves headless like the per-agent token does).
            "infra_names": (
                [r["name"] for r in await secret_store.list_infra_names()]
                if secret_store and secret_store.infra.available
                else []
            ),
            # Email/calendar accounts an agent can be bound to (#110). Names only —
            # the account registry (Email/Calendar tabs) is the source of truth.
            "available_email_accounts": await _email_account_names(config_store),
            "available_calendar_accounts": [
                p["name"] for p in await _calendar_providers_context(config_store) if p["name"]
            ],
            "available_contacts_accounts": [
                p["name"] for p in await _contact_providers_context(config_store) if p["name"]
            ],
            # Global LLM settings, shown as the "inherit" placeholders on the
            # per-agent LLM override tab.
            "llm_defaults": {
                "provider": (await config_store.get("agent.llm_provider")) or "anthropic",
                "model": (await config_store.get("agent.model")) or "",
                "thinking_level": (await config_store.get("agent.thinking_level")) or "",
                "max_tokens": (await config_store.get("agent.max_tokens")) or "16384",
                "max_tool_rounds": (await config_store.get("agent.max_tool_rounds")) or "100",
                "temperature": (await config_store.get("agent.temperature")) or "0.5",
            },
        }

    async def _agent_chats(name: str) -> list[dict]:
        """Telegram chats this agent participates in, for the per-chat settings
        UI (#129). A chat belongs to the agent when it resolves to it: the agent's
        own bot channel (``telegram:<name>``), a chat bound to it, or — when it is
        the default agent — an unbound default-bot chat. ``kind`` is ``group`` for
        a negative Telegram id, else ``dm``.
        """
        if not name:
            return []
        history = await _history_from_config(config_store)
        default = await (await _agent_store_from_config(config_store)).get_default()
        default_name = default.name if default else ""
        own = f"telegram:{name}"
        out: list[dict] = []
        seen: set[str] = set()
        for c in await history.list_chats():
            ch = c["channel"]
            if ch == own:
                owner = name
            elif ch == "telegram":
                owner = c["agent"] or default_name
            else:
                continue  # another agent's bot, or a non-Telegram channel
            if owner != name:
                continue
            cid = c["chat_id"] or c["user_id"]
            if not cid or cid in seen:
                continue
            seen.add(cid)
            kind = "group" if cid.split(":", 1)[0].startswith("-") else "dm"
            out.append(
                {
                    "chat_id": cid,
                    "kind": kind,
                    "channel": ch,
                    "last_active": c.get("last_active", ""),
                }
            )
        await _resolve_chat_titles(agent_state.agent, out)
        return out

    async def _agent_gh_token_set(name: str) -> bool:
        """Whether this agent already has a GitHub token in the infra vault (#93)."""
        if not name or secret_store is None or not secret_store.infra.available:
            return False
        try:
            return await secret_store.get_infra_secret(gh_token_secret_name(name)) is not None
        except Exception:
            return False

    @app.get("/admin/agents/new", response_model=None)
    async def admin_agent_new() -> Response:
        """New agent editor page."""
        if not await config_store.is_setup_complete():
            return RedirectResponse("/setup", status_code=302)
        from core.agents import Agent, to_markdown

        ctx = await _agent_editor_ctx()
        return _render(
            "agent_editor.html",
            is_new=True,
            agent=Agent(name=""),
            raw=to_markdown(Agent(name="")),
            gh_token_set=False,
            agent_chats=[],
            **ctx,
        )

    @app.get("/admin/agents/{name}", response_model=None)
    async def admin_agent_editor(name: str) -> Response:
        """Agent editor page."""
        if not await config_store.is_setup_complete():
            return RedirectResponse("/setup", status_code=302)
        from core.agents import to_markdown

        store = await _agent_store_from_config(config_store)
        agent = await store.get(name)
        if not agent:
            raise HTTPException(404, f"Agent not found: {name}")
        ctx = await _agent_editor_ctx()
        return _render(
            "agent_editor.html",
            is_new=False,
            agent=agent,
            raw=to_markdown(agent),
            gh_token_set=await _agent_gh_token_set(name),
            agent_chats=await _agent_chats(name),
            **ctx,
        )

    @app.get("/", response_model=None)
    async def root_redirect() -> RedirectResponse:
        """Redirect root to setup or admin based on state."""
        setup_complete = await config_store.is_setup_complete()
        if setup_complete:
            return RedirectResponse("/admin", status_code=302)
        return RedirectResponse("/setup", status_code=302)

    # ── HTMX partial routes ────────────────────────────────────────────

    @app.get("/partials/status", dependencies=[Depends(auth)])
    async def partial_status() -> HTMLResponse:
        """Status bar partial for the dashboard."""
        agent = agent_state.agent
        if agent:
            running = True
            channels = list(agent.channels.keys())
            scheduler_jobs = len(agent.scheduler.scheduler.get_jobs())
        else:
            running = False
            channels = []
            scheduler_jobs = 0
        status = agent_state.status
        if running and status not in ("STARTING", "RESTARTING", "STOPPING"):
            status = "RUNNING"
        return _render_partial(
            "partials/status.html",
            agent_name=await config_store.get("agent.name") or "humux",
            running=running,
            status=status,
            channels=channels,
            scheduler_jobs=scheduler_jobs,
        )

    @app.get("/partials/dashboard", dependencies=[Depends(auth)])
    async def partial_dashboard() -> HTMLResponse:
        """Dashboard overview with token usage and inference spend."""
        from core.metrics import TokenUsageStore

        agent = agent_state.agent
        if agent:
            running = True
            channels = list(agent.channels.keys())
            scheduler_jobs = len(agent.scheduler.scheduler.get_jobs())
        else:
            running = False
            channels = []
            scheduler_jobs = 0
        status = agent_state.status
        if running and status not in ("STARTING", "RESTARTING", "STOPPING"):
            status = "RUNNING"

        store = TokenUsageStore()
        tok_24h = await store.totals_since(24)
        tok_7d = await store.totals_since(24 * 7)
        tok_30d = await store.totals_since(24 * 30)
        spend_stats = await store.spend_totals()
        # One structure the overview cards toggle between client-side (#199 flw) —
        # no per-period refetch. Keyed by the period label the buttons use.
        token_stats = {"24h": tok_24h, "7d": tok_7d, "30d": tok_30d}

        # Recent log entries
        snapshot = list(_LOG_BUFFER)
        log_entries = _filter_log_entries(snapshot)[-20:]

        return _render_partial(
            "partials/dashboard.html",
            running=running,
            status=status,
            channels=channels,
            scheduler_jobs=scheduler_jobs,
            tok_24h=tok_24h,
            token_stats=token_stats,
            spend_stats=spend_stats,
            log_entries=log_entries,
        )

    @app.get("/version", dependencies=[Depends(auth)])
    async def version() -> HTMLResponse:
        """Latest release version from GitHub, linked to its release page."""
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(
                    "https://api.github.com/repos/mattmezza/humux/releases/latest",
                    headers={"Accept": "application/vnd.github.v3+json"},
                )
                if resp.is_success:
                    tag = resp.json().get("tag_name", "") or ""
                    url = f"https://github.com/mattmezza/humux/releases/tag/{tag}"
                    link = (
                        f'<a href="{url}" target="_blank"'
                        f' class="hover:text-accent transition-colors">{tag}</a>'
                    )
                    return HTMLResponse(link)
        except Exception:
            pass
        return HTMLResponse("dev")

    async def _voice_context() -> dict:
        """Global speech (STT/TTS) settings for the Voice card. Not per-agent —
        identity/character/accounts now live on the default agent row (#115 flw)."""
        from voice.pipeline import KOKORO_LANGUAGES, KOKORO_VOICES

        # Detect which local engines are importable (hidden when not installed)
        _stt_local = False
        _kokoro_local = False
        try:
            from faster_whisper import WhisperModel  # noqa: F401

            _stt_local = True
        except ImportError:
            pass
        try:
            from kokoro_onnx import Kokoro  # noqa: F401

            _kokoro_local = True
        except ImportError:
            pass

        return {
            "stt_model": await config_store.get("voice.stt_model") or "base",
            "stt_local_available": _stt_local,
            "tts_voice": await config_store.get("voice.tts_voice") or "en-US-AvaNeural",
            "tts_enabled": await config_store.get("voice.tts_enabled") or "true",
            "backend": await config_store.get("voice.backend") or "edge-tts",
            "kokoro_local_available": _kokoro_local,
            "tts_api_base_url": await config_store.get("voice.tts_api_base_url") or "",
            "stt_api_base_url": await config_store.get("voice.stt_api_base_url") or "",
            "kokoro_voice": await config_store.get("voice.kokoro.default_voice") or "af_bella",
            "kokoro_voices": KOKORO_VOICES,
            "kokoro_languages": KOKORO_LANGUAGES,
        }

    async def _agents_context() -> dict:
        """Context for the Agents tab: all agents, the default flagged one pinned
        first. The global voice card moved to the agent editor's Identity tab (#135)."""
        store = await _agent_store_from_config(config_store)
        agents = sorted(await store.list_agents(), key=lambda a: (not a.is_default, a.name))
        return {"agents": agents}

    @app.get("/partials/identity", dependencies=[Depends(auth)])
    async def partial_identity() -> HTMLResponse:
        """Global Voice settings fragment — the Voice tab (#135 follow-up)."""
        return _render_partial("partials/identity.html", **await _voice_context())

    @app.get("/partials/you", dependencies=[Depends(auth)])
    async def partial_you() -> HTMLResponse:
        """You tab partial — info about the user the assistant serves."""
        owner_name = await config_store.get("agent.owner_name") or ""
        timezone = await config_store.get("agent.timezone") or ""
        you_personalia = await config_store.get("you.personalia") or ""
        return _render_partial(
            "partials/you.html",
            owner_name=owner_name,
            timezone=timezone,
            you_personalia=you_personalia,
        )

    async def _render_permissions(scope: str = "") -> HTMLResponse:
        """Render the permissions tab for one scope (#100): "" = global default,
        else an agent slug whose own overrides are shown."""
        agent = agent_state.agent
        store = await _agent_store_from_config(config_store)
        agents = [p.name for p in await store.list_agents()]
        if agent:
            rules = agent.permissions.rules_for_scope(scope)
        elif scope:
            rules = {}
        else:
            from core.permissions import DEFAULT_RULES

            rules = dict(DEFAULT_RULES)
        return _render_partial("partials/permissions.html", rules=rules, scope=scope, agents=agents)

    @app.get("/partials/permissions", dependencies=[Depends(auth)])
    async def partial_permissions(scope: str = "") -> HTMLResponse:
        """Permissions tab partial."""
        return await _render_permissions(scope)

    @app.get("/partials/skills", dependencies=[Depends(auth)])
    async def partial_skills(
        offset: int = 0,
        limit: int = 25,
    ) -> HTMLResponse:
        """Skills tab partial with server-side pagination."""
        store = await _skills_store_from_config(config_store)
        skills = await store.list_skills(offset=offset, limit=limit)
        total = await store.count_skills()

        # Precompute pagination info for the template.
        total_pages = max(1, (total + limit - 1) // limit) if total > 0 else 1
        current_page = (offset // limit) + 1 if limit > 0 else 1

        # Build a list of visible page numbers for the nav bar.
        max_visible = 8
        half = max_visible // 2
        start_p = max(1, current_page - half)
        end_p = min(total_pages, start_p + max_visible - 1)
        start_p = max(1, end_p - max_visible + 1)
        page_numbers = list(range(start_p, end_p + 1))

        prev_offset = max(0, offset - limit) if offset > 0 else None
        next_offset = offset + limit if offset + limit < total else None

        return _render_partial(
            "partials/skills.html",
            skills=skills,
            total=total,
            offset=offset,
            limit=limit,
            total_pages=total_pages,
            current_page=current_page,
            page_numbers=page_numbers,
            prev_offset=prev_offset,
            next_offset=next_offset,
        )

    @app.get("/partials/agents", dependencies=[Depends(auth)])
    async def partial_agents() -> HTMLResponse:
        """Agents tab partial — the default agent pinned above the custom agents,
        the active-agent selector, and the global voice card (#115 flw)."""
        return _render_partial("partials/agents.html", **await _agents_context())

    @app.get("/partials/accounts-tabs", dependencies=[Depends(auth)])
    async def partial_accounts_tabs() -> HTMLResponse:
        """Accounts tab wrapper — Email + Calendars + Contacts sub-tabs.

        Thin shell; each sub-tab lazy-loads its own partial (/partials/email,
        /partials/calendars, /partials/contacts) via htmx.
        """
        return _render_partial("partials/accounts_tabs.html")

    @app.get("/partials/calendars", dependencies=[Depends(auth)])
    async def partial_calendars() -> HTMLResponse:
        """Calendars tab partial."""
        providers = await _calendar_providers_context(config_store)
        token_raw = await config_store.get("calendar.google_oauth_token")
        google_connected = bool(token_raw)
        client_id = await config_store.get("calendar.google_oauth_client_id") or ""
        client_secret = await config_store.get("calendar.google_oauth_client_secret") or ""
        has_oauth_creds = bool(client_id and client_secret)
        return _render_partial(
            "partials/calendars.html",
            providers=providers,
            google_connected=google_connected,
            google_client_id=client_id,
            has_oauth_creds=has_oauth_creds,
        )

    @app.get("/partials/contacts", dependencies=[Depends(auth)])
    async def partial_contacts() -> HTMLResponse:
        """Contacts tab partial."""
        providers = await _contact_providers_context(config_store)
        return _render_partial("partials/contacts.html", providers=providers)

    @app.get("/partials/email", dependencies=[Depends(auth)])
    async def partial_email() -> HTMLResponse:
        """Email tab partial."""
        raw = await config_store.get("email.providers") or "[]"
        try:
            providers = json.loads(raw)
        except json.JSONDecodeError, TypeError:
            providers = []
        return _render_partial("partials/email.html", providers=providers)

    @app.get("/partials/admin", dependencies=[Depends(auth)])
    async def partial_admin() -> HTMLResponse:
        """Admin tab partial."""
        return _render_partial("partials/admin.html")

    @app.get("/partials/llm", dependencies=[Depends(auth)])
    async def partial_llm() -> HTMLResponse:
        """LLM tab partial."""
        provider = await config_store.get("agent.llm_provider") or "anthropic"
        anthropic_api_key = await config_store.get("agent.anthropic_api_key") or ""
        openai_api_key = await config_store.get("agent.openai_api_key") or ""
        openai_base_url = await config_store.get("agent.openai_base_url") or ""
        google_api_key = await config_store.get("agent.google_api_key") or ""
        google_base_url = await config_store.get("agent.google_base_url") or ""
        grok_api_key = await config_store.get("agent.grok_api_key") or ""
        grok_base_url = await config_store.get("agent.grok_base_url") or ""
        deepseek_api_key = await config_store.get("agent.deepseek_api_key") or ""
        deepseek_base_url = await config_store.get("agent.deepseek_base_url") or ""
        openrouter_api_key = await config_store.get("agent.openrouter_api_key") or ""
        openrouter_base_url = await config_store.get("agent.openrouter_base_url") or ""
        # Vault-managed keys (issue #35): show a read-only "in vault" note instead
        # of the input, and don't ship the ref to the browser.
        anthropic_vaulted = _is_vault_ref(anthropic_api_key)
        openai_vaulted = _is_vault_ref(openai_api_key)
        google_vaulted = _is_vault_ref(google_api_key)
        grok_vaulted = _is_vault_ref(grok_api_key)
        deepseek_vaulted = _is_vault_ref(deepseek_api_key)
        openrouter_vaulted = _is_vault_ref(openrouter_api_key)
        model = await config_store.get("agent.model") or "claude-4-6-sonnet"
        max_tokens = await config_store.get("agent.max_tokens") or "16384"
        max_tool_rounds = await config_store.get("agent.max_tool_rounds") or "100"
        thinking_level = await config_store.get("agent.thinking_level") or ""
        temperature = await config_store.get("agent.temperature") or "0.5"
        extraction_provider = await config_store.get("memory.extraction_provider") or "deepseek"
        extraction_model = await config_store.get("memory.extraction_model") or "deepseek-v4-flash"
        consolidation_provider = (
            await config_store.get("memory.consolidation_provider") or "deepseek"
        )
        consolidation_model = (
            await config_store.get("memory.consolidation_model") or "deepseek-v4-flash"
        )
        extraction_thinking_level = await config_store.get("memory.extraction_thinking_level") or ""
        consolidation_thinking_level = (
            await config_store.get("memory.consolidation_thinking_level") or ""
        )
        gd_enabled = await config_store.get("goal_decomposition.enabled")
        gd_enabled = gd_enabled if gd_enabled is not None else "true"
        gd_provider = await config_store.get("goal_decomposition.provider") or "deepseek"
        gd_model = await config_store.get("goal_decomposition.model") or "deepseek-v4-flash"
        gd_thinking_level = await config_store.get("goal_decomposition.thinking_level") or ""
        rd_enabled = await config_store.get("reply_decision.enabled")
        rd_enabled = rd_enabled if rd_enabled is not None else "false"
        rd_group_only = await config_store.get("reply_decision.group_only")
        rd_group_only = rd_group_only if rd_group_only is not None else "true"
        rd_max_replies = await config_store.get("reply_decision.max_replies_per_window") or "6"
        rd_window_seconds = await config_store.get("reply_decision.window_seconds") or "120"
        compaction_provider = await config_store.get("compaction.provider") or "deepseek"
        compaction_model = await config_store.get("compaction.model") or "deepseek-v4-flash"
        compaction_thinking_level = await config_store.get("compaction.thinking_level") or ""
        vision_enabled = await config_store.get("vision.enabled")
        vision_enabled = vision_enabled if vision_enabled is not None else "false"
        vision_provider = await config_store.get("vision.provider") or "anthropic"
        vision_model = await config_store.get("vision.model") or "claude-haiku-4-5"
        return _render_partial(
            "partials/llm.html",
            provider=provider,
            anthropic_api_key="" if anthropic_vaulted else anthropic_api_key,
            anthropic_vaulted=anthropic_vaulted,
            openai_api_key="" if openai_vaulted else openai_api_key,
            openai_vaulted=openai_vaulted,
            openai_base_url=openai_base_url,
            google_api_key="" if google_vaulted else google_api_key,
            google_vaulted=google_vaulted,
            google_base_url=google_base_url,
            grok_api_key="" if grok_vaulted else grok_api_key,
            grok_vaulted=grok_vaulted,
            grok_base_url=grok_base_url,
            deepseek_api_key="" if deepseek_vaulted else deepseek_api_key,
            deepseek_vaulted=deepseek_vaulted,
            deepseek_base_url=deepseek_base_url,
            openrouter_api_key="" if openrouter_vaulted else openrouter_api_key,
            openrouter_vaulted=openrouter_vaulted,
            openrouter_base_url=openrouter_base_url,
            model=model,
            max_tokens=max_tokens,
            max_tool_rounds=max_tool_rounds,
            temperature=temperature,
            thinking_level=thinking_level,
            extraction_provider=extraction_provider,
            extraction_model=extraction_model,
            extraction_thinking_level=extraction_thinking_level,
            consolidation_provider=consolidation_provider,
            consolidation_model=consolidation_model,
            consolidation_thinking_level=consolidation_thinking_level,
            gd_enabled=gd_enabled,
            gd_provider=gd_provider,
            gd_model=gd_model,
            gd_thinking_level=gd_thinking_level,
            rd_enabled=rd_enabled,
            rd_group_only=rd_group_only,
            rd_max_replies=rd_max_replies,
            rd_window_seconds=rd_window_seconds,
            compaction_provider=compaction_provider,
            compaction_model=compaction_model,
            compaction_thinking_level=compaction_thinking_level,
            vision_enabled=vision_enabled,
            vision_provider=vision_provider,
            vision_model=vision_model,
            # History sub-tab (included into the LLM tab) needs its config too.
            **(await _history_ctx()),
        )

    async def _llm_providers_ctx() -> dict:
        """Vaulted flags + API keys for the LLM Providers sub-tab partial."""
        anthropic_key = await config_store.get("agent.anthropic_api_key") or ""
        openai_key = await config_store.get("agent.openai_api_key") or ""
        google_key = await config_store.get("agent.google_api_key") or ""
        grok_key = await config_store.get("agent.grok_api_key") or ""
        deepseek_key = await config_store.get("agent.deepseek_api_key") or ""
        openrouter_key = await config_store.get("agent.openrouter_api_key") or ""
        typesafe_key = await config_store.get("decisions.api_key") or ""
        return {
            "anthropic_api_key": "" if _is_vault_ref(anthropic_key) else anthropic_key,
            "anthropic_vaulted": _is_vault_ref(anthropic_key),
            "openai_api_key": "" if _is_vault_ref(openai_key) else openai_key,
            "openai_vaulted": _is_vault_ref(openai_key),
            "openai_base_url": await config_store.get("agent.openai_base_url") or "",
            "google_api_key": "" if _is_vault_ref(google_key) else google_key,
            "google_vaulted": _is_vault_ref(google_key),
            "google_base_url": await config_store.get("agent.google_base_url") or "",
            "grok_api_key": "" if _is_vault_ref(grok_key) else grok_key,
            "grok_vaulted": _is_vault_ref(grok_key),
            "grok_base_url": await config_store.get("agent.grok_base_url") or "",
            "deepseek_api_key": "" if _is_vault_ref(deepseek_key) else deepseek_key,
            "deepseek_vaulted": _is_vault_ref(deepseek_key),
            "deepseek_base_url": await config_store.get("agent.deepseek_base_url") or "",
            "openrouter_api_key": "" if _is_vault_ref(openrouter_key) else openrouter_key,
            "openrouter_vaulted": _is_vault_ref(openrouter_key),
            "openrouter_base_url": await config_store.get("agent.openrouter_base_url") or "",
            "typesafe_vault_ref": typesafe_key if _is_vault_ref(typesafe_key) else "",
            "typesafe_key_saved": bool(typesafe_key),
            "typesafe_env_key": bool(typesafe_api_key("")),
            "infra_vault_available": secret_store is not None and secret_store.infra.available,
        }

    @app.get("/partials/llm/inference", dependencies=[Depends(auth)])
    async def partial_llm_inference() -> HTMLResponse:
        """LLM Inference sub-tab content."""
        decisions = {
            "provider": await config_store.get("decisions.provider") or "",
            "model": await config_store.get("decisions.model") or "jev-latest",
            "voice": (await config_store.get("decisions.voice") or "true").lower() == "true",
            "reactions": (await config_store.get("decisions.reactions") or "true").lower()
            == "true",
        }
        return _render_partial("partials/llm_inference.html", decisions=decisions)

    @app.get("/partials/llm/providers", dependencies=[Depends(auth)])
    async def partial_llm_providers() -> HTMLResponse:
        """LLM Providers sub-tab content."""
        return _render_partial("partials/llm_providers.html", **(await _llm_providers_ctx()))

    @app.post("/llm/providers/typesafe/models", dependencies=[Depends(auth)])
    async def typesafe_models(body: TypeSafeModelsIn) -> dict:
        """Probe TypeSafe and list models using a draft key or the saved credential."""
        if not await config_store.is_setup_complete():
            raise HTTPException(403, "Complete setup to manage providers")
        api_key = body.api_key.strip()
        if not api_key:
            saved = await config_store.get("decisions.api_key") or ""
            api_key = typesafe_api_key(_resolve_secret_ref(saved))
        return await _list_models_typesafe(api_key)

    @app.get("/partials/llm/history", dependencies=[Depends(auth)])
    async def partial_llm_history() -> HTMLResponse:
        """LLM History sub-tab content."""
        return _render_partial("partials/llm_history.html", **(await _history_ctx()))

    def _browser_rules() -> list[dict]:
        """Per-domain browser `act` rules (excludes the generic default rule)."""
        agent = agent_state.agent
        if not agent:
            return []
        marker = "browser.py act*"
        out: list[dict] = []
        for pattern, level in agent.permissions.rules.items():
            if marker not in pattern:
                continue
            domain = pattern.split(marker, 1)[1].rstrip("*")
            if not domain:
                continue  # the generic "ask for all acts" default, not a per-domain rule
            out.append({"domain": domain, "pattern": pattern, "level": level})
        return out

    @app.get("/partials/tools", dependencies=[Depends(auth)])
    async def partial_tools() -> HTMLResponse:
        """Tools tab partial — manage optional external CLI tools (gh, browser)."""
        gh_enabled = await config_store.get("tools.gh.enabled")
        gh_enabled = gh_enabled if gh_enabled is not None else "false"
        gh_token = await config_store.get("tools.gh.token") or ""
        gh_token_vaulted = _is_vault_ref(gh_token)
        # GitHub App (#111) — App ID + Installation ID are non-secret; the PEM
        # private key is vault-backed like the PAT.
        gh_auth = await config_store.get("tools.gh.auth") or ""
        gh_app_id = await config_store.get("tools.gh.app_id") or ""
        gh_installation_id = await config_store.get("tools.gh.installation_id") or ""
        gh_private_key = await config_store.get("tools.gh.private_key") or ""
        gh_key_vaulted = _is_vault_ref(gh_private_key)

        browser_enabled = await config_store.get("tools.browser.enabled")
        browser_enabled = browser_enabled if browser_enabled is not None else "false"
        browser_headless = await config_store.get("tools.browser.headless")
        browser_headless = browser_headless if browser_headless is not None else "true"
        browser_cdp = await config_store.get("tools.browser.cdp_url") or ""
        browser_ua = await config_store.get("tools.browser.user_agent") or ""
        try:
            from tools.browser import cmd_profiles

            browser_profiles = cmd_profiles(None).get("profiles", [])
        except Exception:
            browser_profiles = []

        # Web search (issue: fold into the Tools tab). Config stays under the
        # search.* namespace — like artifacts.* / subagents.* which also live in
        # this tab — so no data migration; only the UI moved here.
        search_enabled = await config_store.get("search.enabled")
        search_enabled = search_enabled if search_enabled is not None else "false"
        search_provider = await config_store.get("search.provider") or "tavily"
        search_api_key = await config_store.get("search.api_key") or ""
        search_vaulted = _is_vault_ref(search_api_key)
        search_searxng_url = await config_store.get("search.searxng_url") or ""
        search_max_results = await config_store.get("search.max_results") or "5"

        # Web artifacts (issue #82) — only the public-serving toggle remains; the
        # files live under the workspace. Key may be absent on an old store.
        artifacts_enabled = await config_store.get("artifacts.enabled")
        artifacts_enabled = "false" if artifacts_enabled == "false" else "true"

        # Subagents (issue #15) — keys may be absent on a store seeded before the
        # feature existed, so fall back to the SubagentsConfig defaults.
        sub_enabled = await config_store.get("subagents.enabled")
        sub_enabled = sub_enabled if sub_enabled is not None else "true"
        sub_recursion = await config_store.get("subagents.recursion_depth") or "3"
        sub_steps = await config_store.get("subagents.max_steps") or "12"
        sub_tokens = await config_store.get("subagents.token_budget") or "100000"
        sub_concurrent = await config_store.get("subagents.max_concurrent") or "4"
        sub_fanout = await config_store.get("subagents.max_fanout") or "6"
        sub_spawns_turn = await config_store.get("subagents.max_spawns_per_turn") or "12"
        sub_turn_tokens = await config_store.get("subagents.turn_token_budget") or "400000"
        # Allowed "provider:model" overrides (#299) — stored as a JSON list,
        # edited as one entry per line.
        try:
            sub_allowed = "\n".join(
                json.loads(await config_store.get("subagents.allowed_models") or "[]")
            )
        except json.JSONDecodeError, TypeError:
            sub_allowed = ""
        # Image generation (issue #55).
        ig_enabled = await config_store.get("tools.imagegen.enabled")
        ig_enabled = ig_enabled if ig_enabled is not None else "false"
        ig_provider = await config_store.get("tools.imagegen.provider") or "openrouter"
        ig_model = await config_store.get("tools.imagegen.model") or ""
        ig_key = await config_store.get("tools.imagegen.api_key") or ""
        ig_key_vaulted = _is_vault_ref(ig_key)
        ig_daily = await config_store.get("tools.imagegen.daily_budget") or "0"
        ig_monthly = await config_store.get("tools.imagegen.monthly_budget") or "0"

        # Deep research (issue #293). One prefix fetch; fall back to the
        # pydantic defaults so they live in config.py only.
        from core.config import DeepResearchToolConfig

        dr_defaults = DeepResearchToolConfig()
        dr_stored = await config_store.get_many("tools.deep_research.")

        def dr_get(field: str) -> str:
            stored = dr_stored.get(f"tools.deep_research.{field}")
            return stored if stored is not None else str(getattr(dr_defaults, field)).lower()

        # WhatsApp tool (#97) — enable flag + wacli link status for the badge.
        wa_enabled = await config_store.get("tools.whatsapp.enabled")
        wa_enabled = wa_enabled if wa_enabled is not None else "false"
        wa_device_label = await config_store.get("tools.whatsapp.device_label") or ""
        try:
            wa_status = await wacli.auth_status()
        except Exception:
            wa_status = {"available": False, "authenticated": False}

        return _render_partial(
            "partials/tools.html",
            tools=tool_registry(),
            whatsapp_enabled=wa_enabled,
            whatsapp_device_label=wa_device_label,
            whatsapp_available=wa_status.get("available") is True,
            whatsapp_authenticated=wa_status.get("authenticated") is True,
            gh_enabled=gh_enabled,
            gh_auth=gh_auth,
            gh_token="" if gh_token_vaulted else gh_token,
            gh_token_vaulted=gh_token_vaulted,
            gh_app_id=gh_app_id,
            gh_installation_id=gh_installation_id,
            gh_private_key="" if gh_key_vaulted else gh_private_key,
            gh_key_vaulted=gh_key_vaulted,
            browser_enabled=browser_enabled,
            browser_headless=browser_headless,
            browser_cdp=browser_cdp,
            browser_ua=browser_ua,
            browser_profiles=browser_profiles,
            browser_rules=_browser_rules(),
            artifacts_enabled=artifacts_enabled,
            subagents_enabled=sub_enabled,
            subagents_recursion_depth=sub_recursion,
            subagents_max_steps=sub_steps,
            subagents_token_budget=sub_tokens,
            subagents_max_concurrent=sub_concurrent,
            subagents_max_fanout=sub_fanout,
            subagents_max_spawns_per_turn=sub_spawns_turn,
            subagents_turn_token_budget=sub_turn_tokens,
            subagents_allowed_models=sub_allowed,
            imagegen_enabled=ig_enabled,
            imagegen_provider=ig_provider,
            imagegen_model=ig_model,
            imagegen_api_key="" if ig_key_vaulted else ig_key,
            imagegen_key_vaulted=ig_key_vaulted,
            imagegen_daily_budget=ig_daily,
            imagegen_monthly_budget=ig_monthly,
            deep_research_enabled=dr_get("enabled"),
            deep_research_provider=dr_get("provider"),
            deep_research_model=dr_get("model"),
            deep_research_synth_provider=dr_get("synthesis_provider"),
            deep_research_synth_model=dr_get("synthesis_model"),
            deep_research_depth=dr_get("depth"),
            deep_research_max_sources=dr_get("max_sources"),
            deep_research_token_budget=dr_get("token_budget"),
            search_enabled=search_enabled,
            search_provider=search_provider,
            search_api_key="" if search_vaulted else search_api_key,
            search_vaulted=search_vaulted,
            search_searxng_url=search_searxng_url,
            search_max_results=search_max_results,
        )

    @app.get("/partials/workspace", dependencies=[Depends(auth)])
    async def partial_workspace() -> HTMLResponse:
        """Workspace tab partial — coding harness file tools (issue #76)."""
        ws_enabled = await config_store.get("workspace.enabled")
        ws_enabled = ws_enabled if ws_enabled is not None else "false"
        ws_directory = await config_store.get("workspace.directory") or ""
        return _render_partial(
            "partials/workspace.html",
            workspace_enabled=ws_enabled,
            workspace_directory=ws_directory,
        )

    # ── Inbound GitHub App webhook → agent turn (issue #210) ──
    # No admin auth: GitHub is the caller. The HMAC signature (per-agent
    # webhook_secret, resolved from the infra vault) IS the auth boundary.
    @app.post("/webhooks/github/{agent_name}", include_in_schema=False)
    async def github_webhook(agent_name: str, request: Request) -> Response:
        core = agent_state.agent
        if core is None:
            return Response("agent not running", status_code=503)
        agent = await core.agents.get(agent_name)
        # Inbound webhooks ride the agent's gh identity, so they honor the same
        # per-agent enabled flag as every other gh consumer (core/tools.py).
        gh = (agent.tool_config.get("gh") if agent and agent.enabled else None) or {}
        if not gh.get("enabled"):
            gh = {}
        secret_name = str(gh.get("webhook_secret") or "").strip()
        secret = secret_store.infra_resolve(secret_name) if secret_name and secret_store else None
        # Stream with a hard cap (GitHub's payload limit is 25 MB): this route is
        # unauthenticated, and Content-Length can be absent/lied about (chunked).
        body = b""
        async for chunk in request.stream():
            body += chunk
            if len(body) > 26_000_000:
                return Response("payload too large", status_code=413)
        # Uniform 401 whether the agent is unknown, has no webhook configured, or
        # the signature is wrong — probing the URL space leaks nothing about
        # which agents exist. The HMAC runs even without a secret (dummy key) so
        # response timing doesn't distinguish the cases either.
        sig_ok = _github_sig_ok(
            secret or "missing", body, request.headers.get("X-Hub-Signature-256")
        )
        if not secret or not sig_ok:
            return Response("unauthorized", status_code=401)
        event = request.headers.get("X-GitHub-Event", "")
        if event == "ping":  # GitHub's webhook-creation handshake
            return Response("pong")
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return Response("bad payload", status_code=400)
        if not isinstance(payload, dict):
            return Response("bad payload", status_code=400)

        # Normalize an allowlist value: None = unrestricted, a list restricts to
        # it (empty = nothing), lowercased. A scalar string (easy raw-frontmatter
        # mistake) is treated as a one-item list, not iterated char-by-char.
        def _allowlist(value: object) -> set[str] | None:
            if value is None:
                return None
            items = [value] if isinstance(value, str) else value
            return {str(v).strip().lower() for v in items if v and str(v).strip()}

        # Author gate (webhook_users): only these GitHub logins may wake the
        # agent. Anyone who can comment on an installed repo would otherwise
        # trigger an autonomous auto-approved-writes turn — untenable on a
        # public repo (prompt injection, token burn). The whole sender decision
        # (incl. the bot loop guard) lives in _github_event_task.
        # Mention gate (webhook_mention): when the App's handle is configured,
        # only events whose text @-mentions it wake the agent — except the
        # webhook_auto_events role triggers (#237).
        # Normalize: the handle is the bare App slug. A stored "@x" or "x[bot]"
        # (an easy config mistake) would break the self-loop guard — it compares
        # the sender to "<mention>[bot]", so "x[bot]" self-matches never (#244).
        mention = (
            str(gh.get("webhook_mention") or "").strip().lstrip("@").lower().removesuffix("[bot]")
        )
        parsed = _github_event_task(
            event,
            payload,
            _allowlist(gh.get("webhook_users")),
            mention=mention,
            events=_gh_event_filter(gh.get("webhook_events")),
            auto=_gh_auto_set(gh.get("webhook_auto_events")),
        )
        if parsed is None:
            return Response("ignored")
        task, chat_id, repo = parsed
        # Per-agent conversation (#244): a chat is keyed by (channel, user_id,
        # chat_id) with NO agent dimension, so two agents woken by the same
        # thread would share one history — each seeing the other's turns as its
        # own. Scope the key by agent; cross-agent visibility comes from the
        # thread digest, rebuilt from GitHub every turn.
        chat_id = chat_id.replace("github:", f"github:{agent_name}:", 1)
        # Repo gate — same semantics as github_repo_violation (core/tools.py).
        allowed_repos = _allowlist(gh.get("repos"))
        if allowed_repos is not None and repo.lower() not in allowed_repos:
            return Response("ignored")
        # Dedup AFTER the gates: a delivery rejected by a too-narrow allowlist
        # must stay redeliverable once the config is fixed.
        delivery = request.headers.get("X-GitHub-Delivery", "")
        if delivery:
            if delivery in _GH_SEEN_DELIVERIES:
                return Response("duplicate")  # retry/redelivery of a turn already run
            _GH_SEEN_DELIVERIES[delivery] = None
            while len(_GH_SEEN_DELIVERIES) > _GH_SEEN_MAX:
                _GH_SEEN_DELIVERIES.popitem(last=False)
        # Rate cap AFTER dedup (a duplicate must not count as a turn): the
        # storm backstop for threads where allowlisted bots trigger each other.
        try:
            limit = int(gh.get("webhook_rate_limit") or 0)
        except TypeError, ValueError:
            limit = 0
        if _gh_rate_exceeded(chat_id, limit if limit > 0 else _GH_RATE_DEFAULT):
            log.warning("webhook rate cap hit (agent=%s chat=%s)", agent_name, chat_id)
            return Response("rate limited")
        if delivery:
            _gh_wal_write(
                delivery,
                {
                    "agent_name": agent_name,
                    "task": task,
                    "chat_id": chat_id,
                    "repo": repo,
                    "delivery": delivery,
                },
            )

        # 200-class response immediately (GitHub's delivery timeout is ~10s);
        # the turn runs in the background like scheduler jobs. Keep a strong ref
        # until it finishes.
        turn = asyncio.create_task(
            _execute_webhook_turn(
                core,
                secret_store,
                agent_name,
                gh,
                task,
                chat_id,
                repo,
                delivery,
                ack=_gh_ack_target(event, payload, repo),
            )
        )
        _GH_TURN_TASKS.add(turn)
        turn.add_done_callback(_GH_TURN_TASKS.discard)
        return Response("accepted", status_code=202)

    @app.post("/tools/gh/test", dependencies=[Depends(auth)])
    async def test_gh_tool(request: Request) -> dict:
        """Verify GitHub auth — a PAT (default) or a GitHub App (#111)."""
        body = await request.json()
        if str(body.get("mode", "pat")).strip().lower() == "app":
            app_id = str(body.get("app_id", "")).strip()
            installation_id = str(body.get("installation_id", "")).strip()
            private_key = str(body.get("private_key", "")).strip()
            if not private_key:
                # Masked/vaulted key submits blank → verify with the stored one.
                stored = await config_store.get("tools.gh.private_key") or ""
                if _is_vault_ref(stored):
                    private_key = (await _resolved_config()).tools.gh.private_key
                else:
                    private_key = stored
            if not (app_id and installation_id and private_key):
                return {
                    "ok": False,
                    "error": "App ID, Installation ID and private key are required.",
                }
            from core import github_app

            try:
                info = await asyncio.to_thread(
                    github_app.test_installation, app_id, installation_id, private_key
                )
            except Exception as exc:  # noqa: BLE001 — surface any error to the UI
                return {"ok": False, "error": str(exc)}
            return {"ok": True, "login": info.get("login", ""), "repos": info.get("repos", [])}

        token = str(body.get("token", "")).strip()
        if not token:
            return {"ok": False, "error": "Token is required."}
        try:
            resp = await asyncio.to_thread(
                http_requests.get,
                "https://api.github.com/user",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": "2022-11-28",
                },
                timeout=10,
            )
        except Exception as exc:  # noqa: BLE001 — surface any network error to the UI
            return {"ok": False, "error": str(exc)}
        if resp.status_code == 200:
            login = resp.json().get("login", "")
            return {"ok": True, "login": login}
        if resp.status_code in (401, 403):
            return {
                "ok": False,
                "error": "Token rejected by GitHub (invalid or insufficient scope).",
            }
        return {"ok": False, "error": f"GitHub returned HTTP {resp.status_code}."}

    @app.post("/tools/imagegen/test", dependencies=[Depends(auth)])
    async def test_imagegen_tool(request: Request) -> dict:
        """Generate a sample image so the user confirms the integration works (#55)."""
        import base64 as _b64

        from core import imagegen as _ig

        body = await request.json()
        provider = str(body.get("provider", "openrouter")).strip().lower()
        model = str(body.get("model", "")).strip()
        api_key = str(body.get("api_key", "")).strip()
        if not api_key:
            # Reuse a stored/vaulted image key or the matching LLM key.
            cfg = await _resolved_config()
            api_key = cfg.tools.imagegen.api_key or _ig.llm_fallback_key(cfg, provider)
        if not api_key:
            return {
                "ok": False,
                "error": "An API key is required (or configure an LLM key to reuse).",
            }
        prompt = (
            str(body.get("prompt", "")).strip()
            or "a friendly robot waving hello, simple flat vector illustration"
        )
        try:
            data, mime = await _ig.generate_bytes(provider, model, api_key, prompt)
        except Exception as exc:  # noqa: BLE001 — surface any error to the UI
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "image_b64": _b64.b64encode(data).decode("ascii"), "mime": mime}

    @app.post("/tools/browser/test", dependencies=[Depends(auth)])
    async def test_browser_tool(request: Request) -> dict:
        """Load a page via the browser CLI to confirm Chromium works (and a profile)."""
        body = await request.json()
        url = str(body.get("url", "")).strip() or "https://example.com"
        profile = str(body.get("profile", "")).strip() or "default"
        root = Path(__file__).resolve().parent.parent
        # Subprocess, not in-process: the sync Playwright API can't run in this event loop.
        browser_cdp = (await config_store.get("tools.browser.cdp_url")) or ""
        test_env = {**os.environ, "BROWSER_HEADLESS": "1"}
        if browser_cdp:
            test_env["BROWSER_CDP_URL"] = browser_cdp
        try:
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "tools/browser.py",
                "read",
                "--url",
                url,
                "--profile",
                profile,
                cwd=str(root),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=test_env,
            )
            out, err = await asyncio.wait_for(proc.communicate(), timeout=60)
        except TimeoutError:
            return {"ok": False, "error": "Browser test timed out (60s)."}
        except Exception as exc:  # noqa: BLE001 — surface any error to the UI
            return {"ok": False, "error": str(exc)}
        try:
            data = json.loads(out.decode() or "{}")
        except json.JSONDecodeError:
            return {"ok": False, "error": (err.decode() or "no output")[:300]}
        if data.get("error"):
            return {"ok": False, "error": data["error"]}
        return {"ok": True, "title": data.get("title", ""), "url": data.get("url", "")}

    @app.post("/tools/browser/rules", dependencies=[Depends(auth)])
    async def add_browser_rule(request: Request) -> dict:
        """Pre-approve/ask/block browser actions on a domain (a permission rule)."""
        agent = agent_state.agent
        if not agent:
            raise HTTPException(503, "Agent not running")
        body = await request.json()
        domain = str(body.get("domain", "")).strip()
        level = str(body.get("level", "ALWAYS")).strip().upper()
        if not domain:
            return {"ok": False, "error": "Domain is required."}
        if level not in ("ALWAYS", "ASK", "NEVER"):
            level = "ASK"
        # Global default scope on purpose: a per-domain browser trust toggle applies
        # to every agent, not just one (#100 scoping is opt-in via the perms tab).
        agent.permissions.add_rule(f"bash:*browser.py act*{domain}*", level)
        return {"ok": True, "rules": _browser_rules()}

    @app.post("/tools/browser/rules/delete", dependencies=[Depends(auth)])
    async def delete_browser_rule(request: Request) -> dict:
        agent = agent_state.agent
        if not agent:
            raise HTTPException(503, "Agent not running")
        body = await request.json()
        pattern = str(body.get("pattern", ""))
        if pattern:
            agent.permissions.remove_rule(pattern)
        return {"ok": True, "rules": _browser_rules()}

    async def _fetch_memories_paginated(
        memory_db: str, tier: str, offset: int, limit: int, q: str | None = None
    ) -> tuple[list[dict], int]:
        """Fetch a paginated slice of memory entries with optional search.

        Returns (entries, total_count).
        """
        import aiosqlite

        entries: list[dict] = []
        total = 0
        if not Path(memory_db).exists():
            return entries, total

        from core.memory import MemoryStore

        await MemoryStore(db_path=memory_db)._ensure_schema()

        if tier == "long-term":
            cols = (
                "id, category, subject, content, source, confidence, created_at, updated_at, scope"
            )
            table = "long_term"
            base_where = ""
            order = "updated_at DESC"
        elif tier == "short-term":
            cols = "id, content, context, expires_at, created_at, scope"
            table = "short_term"
            base_where = "expires_at > datetime('now')"
            order = "created_at DESC"
        else:
            return entries, total

        search_clause = ""
        params: list[str] = []
        if q:
            like_q = f"%{q}%"
            if tier == "long-term":
                search_clause = "AND (content LIKE ? OR subject LIKE ? OR category LIKE ?)"
                params = [like_q, like_q, like_q]
            else:
                search_clause = "AND content LIKE ?"
                params = [like_q]

        where_parts = [p for p in [base_where] if p]
        where_clause = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""
        if search_clause and where_parts:
            where_clause += " " + search_clause.lstrip()
        elif search_clause:
            where_clause = "WHERE " + search_clause.lstrip("AND ")

        async with aiosqlite.connect(memory_db) as db:
            db.row_factory = aiosqlite.Row

            # Total count
            count_sql = f"SELECT COUNT(*) as cnt FROM {table} {where_clause}"
            cursor = await db.execute(count_sql, params)
            row = await cursor.fetchone()
            if row:
                total = row["cnt"]

            # Paginated rows
            data_sql = (
                f"SELECT {cols} FROM {table} {where_clause} ORDER BY {order} LIMIT ? OFFSET ?"
            )
            cursor = await db.execute(data_sql, params + [str(limit), str(offset)])
            entries = [dict(row) for row in await cursor.fetchall()]

        return entries, total

    async def _memory_context(
        view: str,
        offset: int = 0,
        limit: int = 25,
        q: str | None = None,
    ) -> dict:
        """Build shared context for a memory sub-tab partial."""

        async def _cfg(key: str, default: str) -> str:
            val = await config_store.get(key)
            return default if val is None or val == "" else str(val)

        async def _bool(key: str, default: str) -> str:
            val = await config_store.get(key)
            return default if val is None else str(val).lower()

        ctx: dict[str, object] = {
            "memory_view": view,
            "memory_offset": offset,
            "memory_limit": limit,
            "memory_q": q or "",
            "memory_long_term_limit": await _cfg("memory.long_term_limit", "50"),
            "emb_enabled": await _bool("memory.embedding.enabled", "true"),
            "emb_provider": await _cfg("memory.embedding.provider", "sidecar"),
            "emb_model": await _cfg("memory.embedding.model", "intfloat/multilingual-e5-small"),
            "emb_base_url": await _cfg("memory.embedding.base_url", ""),
            "emb_top_k": await _cfg("memory.embedding.injection_top_k", "12"),
            "emb_recall_top_k": await _cfg("memory.embedding.recall_top_k", "10"),
            "hygiene_enabled": await _bool("memory.hygiene_enabled", "true"),
            "default_importance": await _cfg("memory.default_importance", "5.0"),
            "archive_after_days": await _cfg("memory.archive_after_days", "90"),
            "archive_max_importance": await _cfg("memory.archive_max_importance", "4.0"),
            "archive_min_idle_days": await _cfg("memory.archive_min_idle_days", "45"),
            "hygiene_threshold": await _cfg("memory.hygiene_similarity_threshold", "0.45"),
        }
        # Agent slugs for the scope dropdown in the edit forms (#158).
        agent_store = await _agent_store_from_config(config_store)
        ctx["agent_slugs"] = [a.name for a in await agent_store.list_agents()]
        return ctx

    async def _render_memory_subtab(
        view: str = "settings",
        offset: int = 0,
        limit: int = 25,
        q: str | None = None,
    ) -> HTMLResponse:
        """Build a single memory sub-tab content partial (no nav wrapper)."""
        allowed_views = ("settings", "long-term", "short-term")
        if view not in allowed_views:
            view = "settings"

        ctx = await _memory_context(view, offset, limit, q)
        memory_db = await config_store.get("memory.db_path") or "data/memory.db"

        if view == "long-term":
            entries, total = await _fetch_memories_paginated(
                memory_db, "long-term", offset, limit, q
            )
            ctx["long_term"] = entries
            ctx["long_term_total"] = total
        elif view == "short-term":
            entries, total = await _fetch_memories_paginated(
                memory_db, "short-term", offset, limit, q
            )
            ctx["short_term"] = entries
            ctx["short_term_total"] = total

        template_name = "partials/memory_" + view.replace("-", "_") + ".html"
        return _render_partial(template_name, **ctx)

    @app.get("/partials/memory", dependencies=[Depends(auth)])
    async def partial_memory() -> HTMLResponse:
        """Memory tab wrapper — Settings | Long-term | Short-term sub-tabs.

        Thin shell; each sub-tab lazy-loads its own partial via htmx.
        """
        return _render_partial("partials/memory.html")

    @app.get("/partials/memory/settings", dependencies=[Depends(auth)])
    async def partial_memory_settings() -> HTMLResponse:
        """Memory Settings sub-tab content."""
        return await _render_memory_subtab(view="settings")

    @app.get("/partials/memory/long-term", dependencies=[Depends(auth)])
    async def partial_memory_long_term(
        offset: int = 0,
        limit: int = 25,
        q: str | None = None,
    ) -> HTMLResponse:
        """Long-term memory sub-tab content with pagination & search."""
        return await _render_memory_subtab(view="long-term", offset=offset, limit=limit, q=q)

    @app.get("/partials/memory/short-term", dependencies=[Depends(auth)])
    async def partial_memory_short_term(
        offset: int = 0,
        limit: int = 25,
        q: str | None = None,
    ) -> HTMLResponse:
        """Short-term memory sub-tab content with pagination & search."""
        return await _render_memory_subtab(view="short-term", offset=offset, limit=limit, q=q)

    async def _history_ctx() -> dict:
        """History + compaction config, shared by the History sub-tab of the LLM
        tab (included there) and the standalone /partials/history route."""
        c_enabled = await config_store.get("compaction.enabled")
        return {
            "compaction_enabled": c_enabled if c_enabled is not None else "true",
            "compaction_threshold_type": await config_store.get("compaction.threshold_type")
            or "percent",
            "compaction_threshold_percent": await config_store.get("compaction.threshold_percent")
            or "80",
            "compaction_threshold_tokens": await config_store.get("compaction.threshold_tokens")
            or "150000",
            "compaction_context_window": await config_store.get("compaction.context_window")
            or "200000",
            "compaction_keep_recent_turns": await config_store.get("compaction.keep_recent_turns")
            or "4",
        }

    @app.get("/partials/history", dependencies=[Depends(auth)])
    async def partial_history() -> HTMLResponse:
        """History tab partial."""
        return _render_partial("partials/history.html", **(await _history_ctx()))

    @app.get("/partials/logs", dependencies=[Depends(auth)])
    async def partial_logs() -> HTMLResponse:
        """Logs tab partial (filter controls + auto-refresh)."""
        return _render_partial("partials/logs.html", levels=_LOG_LEVELS)

    @app.get("/partials/logs-content", dependencies=[Depends(auth)])
    async def partial_logs_content(
        stream: str = "",
        level: str = "",
        q: str = "",
        since: str = "",
        until: str = "",
        subagent: str = "",
    ) -> HTMLResponse:
        """Filtered log lines for HTMX swap (#75). Filters: stream (regex), level
        (min severity), q (text), since/until (time range), subagent (label
        substring — lines emitted inside one subagent run)."""
        snapshot = list(_LOG_BUFFER)
        entries = _filter_log_entries(
            snapshot,
            stream=stream,
            level=level,
            q=q,
            since=since,
            until=until,
            subagent=subagent,
        )[-300:]
        # All stream names ever seen (not just the filtered slice) for the picker.
        streams = sorted({e["stream"] for e in snapshot})
        return _render_partial("partials/logs_content.html", entries=entries, streams=streams)

    # ── Jobs partial + API ─────────────────────────────────────────────

    def _get_job_store():
        """Get the JobStore, either from the running agent or create a standalone one."""
        agent = agent_state.agent
        if agent and agent.job_store:
            return agent.job_store
        from core.job_store import JobStore

        return JobStore(db_path="data/jobs.db")

    def _get_jobs_list(include_done: bool = False) -> list[dict]:
        """Build a list of job dicts from the JobStore + APScheduler next_run times.

        By default only live jobs (active/paused) are returned; pass
        ``include_done=True`` to also include completed/cancelled jobs.
        """
        store = _get_job_store()
        db_jobs = store.list_jobs_sync(include_done=include_done)
        agent = agent_state.agent

        # Build a map of APScheduler next_run times
        next_runs: dict[str, str] = {}
        if agent:
            for ap_job in agent.scheduler.scheduler.get_jobs():
                if ap_job.next_run_time:
                    next_runs[ap_job.id] = ap_job.next_run_time.strftime("%Y-%m-%d %H:%M")

        jobs = []
        for j in db_jobs:
            schedule = j.get("schedule", "cron")
            if schedule == "once":
                cron_display = f"once @ {j.get('run_at', '?')}"
            else:
                cron_display = j.get("cron", "")

            jobs.append(
                {
                    "id": j["id"],
                    "cron": cron_display,
                    "type": j["type"],
                    "task": j.get("task", ""),
                    "channel": j.get("channel", "telegram"),
                    "next_run": next_runs.get(j["id"], "(not scheduled)" if not agent else ""),
                    "status": j.get("status", "active"),
                    "schedule": schedule,
                    "raw_cron": j.get("cron", ""),
                    "run_at": j.get("run_at", ""),
                    "description": j.get("description", ""),
                    "created_by": j.get("created_by", ""),
                    "agent": j.get("agent", ""),
                }
            )
        return jobs

    async def _jobs_context(show_completed: bool = False) -> dict:
        """Shared context for jobs partials."""
        jobs = _get_jobs_list(include_done=show_completed)
        agent_running = agent_state.agent is not None
        return {
            "jobs": jobs,
            "agent_running": agent_running,
            "show_completed": show_completed,
        }

    @app.get("/partials/jobs", dependencies=[Depends(auth)])
    async def partial_jobs() -> HTMLResponse:
        """Jobs tab wrapper — Scheduled | Subagents sub-tabs.

        Thin shell; each sub-tab lazy-loads its own partial via htmx.
        """
        return _render_partial("partials/jobs.html")

    @app.get("/partials/jobs/scheduled", dependencies=[Depends(auth)])
    async def partial_jobs_scheduled(show_completed: bool = False) -> HTMLResponse:
        """Scheduled jobs sub-tab content."""
        return _render_partial(
            "partials/jobs_scheduled.html", **(await _jobs_context(show_completed))
        )

    @app.post("/jobs", dependencies=[Depends(auth)])
    async def upsert_job(request: Request) -> HTMLResponse:
        """Add or update a scheduled job. Returns refreshed jobs partial."""
        content_type = request.headers.get("content-type", "")
        if "application/x-www-form-urlencoded" in content_type:
            body = await request.form()
        else:
            body = await request.json()

        job_id = str(body.get("job_id", "")).strip()
        schedule = str(body.get("schedule", "cron")).strip()
        cron = str(body.get("cron", "")).strip()
        run_at = str(body.get("run_at", "")).strip()
        job_type = str(body.get("type", "agent")).strip()
        task = str(body.get("task", "")).strip()
        channel = str(body.get("channel", "telegram")).strip()
        description = str(body.get("description", "")).strip()
        agent = str(body.get("agent", "")).strip()

        if not job_id:
            raise HTTPException(400, "Job ID is required")
        if schedule not in ("cron", "once"):
            raise HTTPException(400, f"Invalid schedule type: {schedule}")
        if schedule == "cron":
            if not cron:
                raise HTTPException(400, "Cron schedule is required")
        else:
            if not run_at:
                raise HTTPException(400, "Run-at datetime is required for one-time jobs")
        if job_type not in ("agent", "agent_silent", "system", "memory_consolidation", "subagent"):
            raise HTTPException(400, f"Invalid job type: {job_type}")
        if job_type != "memory_consolidation" and not task:
            raise HTTPException(400, "Task is required for agent/system/subagent jobs")
        # Agent scopes who an agent job runs as (#101); meaningless for a raw
        # system command or memory consolidation, so don't persist a stray value.
        if job_type in ("system", "memory_consolidation"):
            agent = ""

        if schedule == "cron":
            from core.scheduler import _parse_cron

            try:
                _parse_cron(cron)
            except ValueError as exc:
                raise HTTPException(400, str(exc))
        else:
            # Validate the run_at datetime
            try:
                datetime.fromisoformat(run_at)
            except ValueError:
                raise HTTPException(400, f"Invalid datetime format: {run_at!r}. Use ISO format.")

        # Write to JobStore
        store = _get_job_store()
        await store.upsert_job(
            job_id=job_id,
            type=job_type,
            schedule=schedule,
            cron=cron if schedule == "cron" else None,
            run_at=run_at if schedule == "once" else None,
            task=task,
            channel=channel,
            status="active",
            created_by="admin",
            description=description,
            agent=agent,
        )

        # Sync with APScheduler if the agent is running
        agent = agent_state.agent
        if agent:
            await agent.scheduler.sync_job(job_id)

        log.info("Job %r upserted via admin: %s (%s)", job_id, cron, job_type)

        show_completed = str(body.get("show_completed", "")).strip().lower() in ("true", "on", "1")
        resp = _render_partial(
            "partials/jobs_scheduled.html", **(await _jobs_context(show_completed))
        )
        resp.headers["HX-Trigger"] = json.dumps({"showToast": f'Job "{job_id}" saved'})
        return resp

    @app.post("/jobs/delete", dependencies=[Depends(auth)])
    async def delete_job(request: Request) -> HTMLResponse:
        """Delete a scheduled job. Returns refreshed jobs partial."""
        content_type = request.headers.get("content-type", "")
        if "application/x-www-form-urlencoded" in content_type:
            body = await request.form()
        else:
            body = await request.json()

        job_id = str(body.get("job_id", "")).strip()
        if not job_id:
            raise HTTPException(400, "Missing 'job_id' in request body")

        store = _get_job_store()
        deleted = await store.delete_job(job_id)
        if not deleted:
            raise HTTPException(404, f"Job not found: {job_id}")

        # Remove from APScheduler if running
        agent = agent_state.agent
        if agent:
            await agent.scheduler.sync_job(job_id)

        log.info("Job %r deleted via admin", job_id)

        show_completed = str(body.get("show_completed", "")).strip().lower() in ("true", "on", "1")
        resp = _render_partial(
            "partials/jobs_scheduled.html", **(await _jobs_context(show_completed))
        )
        resp.headers["HX-Trigger"] = json.dumps({"showToast": f'Job "{job_id}" deleted'})
        return resp

    @app.post("/jobs/pause-resume", dependencies=[Depends(auth)])
    async def pause_resume_job(request: Request) -> HTMLResponse:
        """Toggle a job between active and paused status. Returns refreshed jobs partial."""
        content_type = request.headers.get("content-type", "")
        if "application/x-www-form-urlencoded" in content_type:
            body = await request.form()
        else:
            body = await request.json()

        job_id = str(body.get("job_id", "")).strip()
        if not job_id:
            raise HTTPException(400, "Missing 'job_id' in request body")

        store = _get_job_store()
        job = await store.get_job(job_id)
        if not job:
            raise HTTPException(404, f"Job not found: {job_id}")

        current_status = job.get("status", "")
        if current_status == "active":
            new_status = "paused"
        elif current_status == "paused":
            new_status = "active"
        else:
            raise HTTPException(400, f"Cannot pause/resume job in terminal state: {current_status}")

        await store.update_status(job_id, new_status)

        # Sync with APScheduler: paused jobs are removed, active ones re-registered
        agent = agent_state.agent
        if agent:
            await agent.scheduler.sync_job(job_id)

        action = "paused" if new_status == "paused" else "resumed"
        log.info("Job %r %s via admin", job_id, action)

        show_completed = str(body.get("show_completed", "")).strip().lower() in ("true", "on", "1")
        resp = _render_partial(
            "partials/jobs_scheduled.html", **(await _jobs_context(show_completed))
        )
        resp.headers["HX-Trigger"] = json.dumps({"showToast": f'Job "{job_id}" {action}'})
        return resp

    @app.post("/jobs/run", dependencies=[Depends(auth)])
    async def run_job_now(request: Request) -> HTMLResponse:
        """Trigger a job to run immediately. Returns a flash message."""
        agent = agent_state.agent
        if not agent:
            raise HTTPException(503, "Agent not running")
        content_type = request.headers.get("content-type", "")
        if "application/x-www-form-urlencoded" in content_type:
            body = await request.form()
        else:
            body = await request.json()

        job_id = str(body.get("job_id", "")).strip()
        if not job_id:
            raise HTTPException(400, "Missing 'job_id' in request body")

        # Look up the job in JobStore
        store = _get_job_store()
        job = await store.get_job(job_id)
        if not job:
            raise HTTPException(404, f"Job not found: {job_id}")

        import asyncio

        from core.scheduler import (
            run_agent_task,
            run_memory_consolidation,
            run_subagent_task,
            run_system_command,
        )

        job_type = job.get("type", "agent")
        task = job.get("task", "")
        channel_name = job.get("channel", "telegram")

        # Restore the originating agent + chat (issue #71) so a manual run
        # behaves exactly like the scheduled one (empty for pre-#71/admin jobs).
        agent = job.get("agent", "")
        origin_user_id = job.get("origin_user_id", "")
        origin_chat_id = job.get("origin_chat_id", "")

        if job_type in ("agent", "agent_silent"):
            silent = job_type == "agent_silent"
            asyncio.create_task(
                run_agent_task(
                    task=task,
                    channel=channel_name,
                    job_id=job_id,
                    silent=silent,
                    agent_name=agent,
                    origin_user_id=origin_user_id,
                    origin_chat_id=origin_chat_id,
                )
            )
        elif job_type == "system":
            asyncio.create_task(run_system_command(command=task))
        elif job_type == "memory_consolidation":
            asyncio.create_task(run_memory_consolidation())
        elif job_type == "subagent":
            asyncio.create_task(
                run_subagent_task(
                    agent_name=agent,
                    task=task,
                    channel=channel_name,
                    job_id=job_id,
                    origin_user_id=origin_user_id,
                    origin_chat_id=origin_chat_id,
                )
            )
        else:
            return HTMLResponse('<span class="alert-error">Unknown job type</span>')

        log.info("Job %r triggered manually via admin", job_id)
        return HTMLResponse(
            f'<span class="alert-success">Job &quot;{job_id}&quot; triggered — check logs '
            "for output</span>"
        )

    # ── Subagent runs (issue #15) ──────────────────────────────────────

    def _subagent_runs() -> list:
        """Live subagent runs from the running agent (newest first)."""
        agent = agent_state.agent
        if not agent:
            return []
        return agent.subagents.list_runs()

    def _subagent_groups(runs: list) -> list[dict]:
        """Bucket runs by ``group_id`` (siblings of one fan-out), newest bucket
        first; an ungrouped run is its own bucket. Order inside a bucket keeps
        list_runs' newest-first order."""
        groups: list[dict] = []
        index: dict[str, dict] = {}
        for r in runs:
            gid = getattr(r, "group_id", "") or ""
            key = gid or f"\0solo:{r.run_id}"
            g = index.get(key)
            if g is None:
                g = {"group_id": gid, "runs": []}
                index[key] = g
                groups.append(g)
            g["runs"].append(r)
        return groups

    @app.get("/partials/subagent-runs", dependencies=[Depends(private_read_auth)])
    async def partial_subagent_runs(channel: str = "", chat_id: str = "") -> HTMLResponse:
        """Subagent runs card grid — polled by the Inspect tab for live status.

        ``channel``/``chat_id`` narrow the panel to the runs originating from one
        conversation (the Inspect master list's per-context "runs" buttons); both
        empty shows every run. The filter is echoed back as ``qs`` so the panel's
        self-poll keeps it."""
        runs = _subagent_runs()
        # Labels come from every run, so a filtered child can still name a parent.
        labels = {r.run_id: (r.label or r.agent or r.run_id) for r in runs}
        if channel or chat_id:
            runs = [
                r
                for r in runs
                if (not channel or r.origin_channel == channel)
                and (not chat_id or r.origin_chat_id == chat_id)
            ]
        return _render_partial(
            "partials/subagent_runs.html",
            groups=_subagent_groups(runs),
            labels=labels,
            running_count=sum(1 for r in runs if r.status == "running"),
            agent_running=agent_state.agent is not None,
            qs=(
                "?" + urllib.parse.urlencode({"channel": channel, "chat_id": chat_id})
                if (channel or chat_id)
                else ""
            ),
        )

    @app.post("/subagents/cancel", dependencies=[Depends(auth)])
    async def cancel_subagent(
        request: Request, channel: str = "", chat_id: str = ""
    ) -> HTMLResponse:
        """Cancel a running subagent. Returns the refreshed runs partial,
        keeping any active per-context filter (the button posts to
        ``/subagents/cancel{qs}``, so the panel doesn't jump back to all runs)."""
        agent = agent_state.agent
        if not agent:
            raise HTTPException(503, "Agent not running")
        content_type = request.headers.get("content-type", "")
        if "application/x-www-form-urlencoded" in content_type:
            body = await request.form()
        else:
            body = await request.json()
        run_id = str(body.get("run_id", "")).strip()
        if not run_id:
            raise HTTPException(400, "Missing 'run_id' in request body")
        agent.subagents.cancel(run_id)
        log.info("Subagent %r cancelled via admin", run_id)
        return await partial_subagent_runs(channel=channel, chat_id=chat_id)

    @app.post("/subagents/continue", dependencies=[Depends(auth)])
    async def continue_subagent(
        request: Request, channel: str = "", chat_id: str = ""
    ) -> HTMLResponse:
        agent = agent_state.agent
        if not agent:
            raise HTTPException(503, "Agent not running")
        body = await request.form()
        result = await agent.continue_subagent(
            str(body.get("run_id", "")), {"background": True}, "", "", {}, admin=True
        )
        if result.get("error"):
            raise HTTPException(400, result["error"])
        return await partial_subagent_runs(channel=channel, chat_id=chat_id)

    # ── Config API ─────────────────────────────────────────────────────

    @app.get("/config", dependencies=[Depends(auth)])
    async def get_config() -> dict:
        data = await config_store.get_all_redacted()
        return {k: v for k, v in data.items() if not _is_managed_key(k)}

    @app.get("/config/character", dependencies=[Depends(auth)])
    async def get_character() -> dict:
        value = await config_store.get("agent.character") or ""
        return {"content": value}

    @app.post("/config/character", dependencies=[Depends(auth)])
    async def put_character(request: Request) -> dict:
        body = await request.json()
        content = body.get("content", "")
        await config_store.set("agent.character", content)
        return {"updated": "agent.character"}

    @app.get("/config/you-personalia", dependencies=[Depends(auth)])
    async def get_you_personalia() -> dict:
        value = await config_store.get("you.personalia") or ""
        return {"content": value}

    @app.post("/config/you-personalia", dependencies=[Depends(auth)])
    async def put_you_personalia(request: Request) -> dict:
        body = await request.json()
        content = body.get("content", "")
        await config_store.set("you.personalia", content)
        return {"updated": "you.personalia"}

    @app.get("/config/{section}", dependencies=[Depends(auth)])
    async def get_config_section(section: str) -> dict:
        return await config_store.get_section_redacted(section)

    @app.patch("/config", dependencies=[Depends(auth)])
    async def patch_config(body: ConfigPatchIn) -> dict:
        # Which keys actually changed — so restart_required only fires when a
        # restart-bound value really moved. A form may re-send unchanged keys
        # (e.g. History saves both mode (hot-applied) and max_turns every time).
        values = await _preserve_vault_refs(body.values)
        changed = {k: v for k, v in values.items() if str(await config_store.get(k)) != str(v)}
        await config_store.set_many(values)
        agent = agent_state.agent
        voice_changed = any(key.startswith("voice.") for key in changed)
        new_config = None
        if agent:
            try:
                new_config = await _resolved_config()
                agent.config = new_config
                # Rebuild the default-agent account bindings so a change on the
                # Agents tab (default agent) applies live, no restart (#110).
                agent._default_accounts = agent._build_default_accounts(new_config)
                agent.llm = LLMClient.from_agent_config(new_config.agent)
                agent.llm.temperature = new_config.agent.temperature  # #12: live temp update
                agent.executor.tool_env = tool_env(new_config)
                agent.history_mode = new_config.history.mode
                mem_cfg = new_config.memory
                agent.memory.long_term_limit = mem_cfg.long_term_limit
                # Rebuild the embedder (lazy — no model load here) and refresh the
                # Tier 3/4 lifecycle knobs so memory config changes apply live.
                agent.memory.embedder = agent._build_embedder()
                agent.memory.injection_top_k = mem_cfg.embedding.injection_top_k
                agent.memory.recall_top_k = mem_cfg.embedding.recall_top_k
                agent.memory.default_importance = mem_cfg.default_importance
                agent.memory.archive_after_days = mem_cfg.archive_after_days
                agent.memory.archive_max_importance = mem_cfg.archive_max_importance
                agent.memory.archive_min_idle_days = mem_cfg.archive_min_idle_days
                agent.memory.hygiene_enabled = mem_cfg.hygiene_enabled
                agent.memory.hygiene_similarity_threshold = mem_cfg.hygiene_similarity_threshold
                agent.search_enabled = search_ready(new_config.search)
                if agent.search_enabled and new_config.search.provider == "tavily":
                    from tavily import TavilyClient

                    agent.search_client = TavilyClient(api_key=new_config.search.api_key)
                else:
                    agent.search_client = None
            except Exception:
                log.exception("Failed to apply updated config to running agent")
            # Voice settings are live-applied by rebuilding the pipeline (in the
            # background — model loads are expensive) and swapping it into the
            # agent and every channel (#326).
            if voice_changed and new_config is not None:
                _schedule_voice_rebuild(agent, new_config.voice, agent_state)
        restart_bound = _restart_bound_keys(changed)
        if restart_bound:
            mark_restart_required(restart_bound)
        restart_required = bool(restart_bound)
        return {
            "updated": list(values.keys()),
            "restart_required": restart_required,
            # "scheduled" means the save is stored and the pipeline is being
            # rebuilt: the UI can watch /voice/rebuild-status for the real outcome.
            "voice_rebuild": (
                "scheduled" if agent and voice_changed and new_config is not None else "none"
            ),
        }

    @app.get("/voice/rebuild-status", dependencies=[Depends(auth)])
    async def voice_rebuild_status() -> dict:
        """Outcome of the background voice-pipeline rebuild (#326).

        PATCH /config returns as soon as the save is stored and the rebuild is
        scheduled; the Voice tab polls this until the pipeline is actually in
        effect, so "saved" only becomes "active" when it is true.
        """
        return {
            "status": VOICE_REBUILD.status,
            "error": VOICE_REBUILD.error,
            "restart_required": bool(PENDING_RESTART.keys or PENDING_RESTART.error),
        }

    @app.post("/voice/preview", dependencies=[Depends(auth)])
    async def voice_preview(body: VoicePreviewIn) -> Response:
        """Synthesize a short sample of the given voice and return the audio so
        the admin UI can play it (voice selection/testing, #84).  Edge-tts
        voices preview anytime; Kokoro voices need the Kokoro backend loaded."""
        agent = agent_state.agent
        pipeline = getattr(agent, "voice", None) if agent else None
        if pipeline is None:
            raise HTTPException(
                503, "Voice pipeline not loaded — enable TTS and restart the agent."
            )
        text = (body.text or "").strip() or "Hi! This is a quick preview of this voice."
        try:
            audio, mime = await pipeline.preview(text, body.voice.strip(), body.lang.strip())
        except Exception as exc:
            raise HTTPException(503, f"Preview failed: {exc}") from exc
        return Response(content=audio, media_type=mime)

    @app.post("/voice/test-stt", dependencies=[Depends(auth)])
    async def voice_test_stt(body: STTTestIn) -> dict:
        """Transcribe bundled speech through the normal pipeline, without TTS."""
        agent = agent_state.agent
        pipeline = getattr(agent, "voice", None) if agent else None
        if pipeline is None:
            raise HTTPException(
                503,
                "STT failed: voice pipeline not loaded — check voice settings "
                "and restart the agent.",
            )
        mode = "remote" if body.mode == "remote" else "local"
        try:
            audio = _STT_TEST_SAMPLE.read_bytes()
            if not audio:
                raise ValueError("bundled clip is empty")
        except (OSError, ValueError) as exc:
            raise HTTPException(
                503,
                "Test audio failed: bundled speech sample could not be loaded; "
                "STT was not tested. Restore voice/samples/test-stt.ogg.",
            ) from exc

        start = time.monotonic()
        try:
            text = await pipeline.transcribe(audio, mode=mode)
            if not text.strip():
                raise ValueError("No speech recognized in the bundled sample")
        except Exception as exc:
            return {
                "ok": False,
                "mode": mode,
                "error": f"STT failed: {str(exc) or type(exc).__name__}",
                "duration_ms": int((time.monotonic() - start) * 1000),
            }

        return {
            "ok": True,
            "mode": mode,
            "text": text,
            "duration_ms": int((time.monotonic() - start) * 1000),
            "model": pipeline.stt_model if mode == "local" else None,
        }

    @app.post("/debug/system-prompt/preview", dependencies=[Depends(auth)])
    async def system_prompt_preview(body: PromptPreviewIn) -> dict:
        message = body.message.strip()
        config = await _resolved_config()

        skills_store = await _skills_store_from_config(config_store)
        await skills_store.ensure_seeded()
        skills = await skills_store.list_skills()
        # Render via the shared helper so the preview matches the live prompt
        # (including the on-demand loading header), never drifting from it (#178).
        from core.skills import render_skills_index

        skills_index = render_skills_index(
            [
                {"name": name, "summary": str(skill.get("summary", "")).strip()}
                for skill in skills
                if (name := str(skill.get("name", "")).strip())
            ]
        )

        memories = ""
        if body.include_memories:
            query = message or None
            if agent_state.agent:
                memories = await agent_state.agent.memory.format_for_prompt(query=query)
            else:
                from core.memory import MemoryStore

                memories = await MemoryStore(
                    db_path=config.memory.db_path,
                    long_term_limit=config.memory.long_term_limit,
                ).format_for_prompt(query=query)

        decomposed_goal = None
        if message and config.goal_decomposition.enabled:
            try:
                if agent_state.agent and hasattr(agent_state.agent, "_background_llm"):
                    llm = agent_state.agent._background_llm(config.goal_decomposition.provider)
                else:
                    provider = config.goal_decomposition.provider
                    llm = LLMClient(
                        provider=provider,
                        api_key=getattr(config.agent, f"{provider}_api_key", ""),
                        base_url=getattr(
                            config.agent,
                            f"{provider}_base_url",
                            None,
                        ),
                    )
                gd_model = config.goal_decomposition.model
                is_complex = await classify_complexity(llm, gd_model, message)
                if is_complex:
                    decomposed_goal = await decompose_goal(llm, gd_model, message)
            except Exception:
                log.exception("Prompt preview decomposition failed")

        history_mode = config.history.mode
        if agent_state.agent and hasattr(agent_state.agent, "history_mode"):
            history_mode = cast(str, agent_state.agent.history_mode)

        sections = build_prompt_sections(
            config=config,
            history_mode=history_mode,
            skills_index=skills_index,
            memories=memories,
            decomposed_goal=decomposed_goal,
            secrets_available=secret_store is not None,
            include_memories=body.include_memories,
        )
        full_prompt = sections.full_prompt
        section_map = sections.as_dict()
        token_estimate = max(1, len(full_prompt) // 4) if full_prompt else 0
        return {
            "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "history_mode": history_mode,
            "token_estimate": token_estimate,
            "full_prompt": full_prompt,
            "sections": section_map,
            "lengths": {k: len(v or "") for k, v in section_map.items()},
            "flags": {
                "include_memories": body.include_memories,
                "decomposition_applied": decomposed_goal is not None,
            },
        }

    @app.get("/debug/system-prompt/recent", dependencies=[Depends(auth)])
    async def system_prompt_recent() -> dict:
        agent = agent_state.agent
        if not agent:
            return {"enabled": False, "items": []}
        agent_cfg = getattr(agent, "config", None)
        admin_cfg = getattr(agent_cfg, "admin", None)
        capture_cfg = bool(getattr(admin_cfg, "capture_prompts", False))
        enabled = capture_cfg and hasattr(agent, "get_recent_system_prompts")
        items = agent.get_recent_system_prompts() if enabled else []
        return {"enabled": enabled, "items": items}

    @app.post("/admin/password", dependencies=[Depends(auth)])
    async def change_admin_password(body: PasswordChangeIn) -> dict:
        current = body.current_password.strip()
        new_password = body.new_password.strip()
        if not current or not new_password:
            return {"ok": False, "error": "Both current and new passwords are required."}
        if not await config_store.verify_admin_password(current):
            return {"ok": False, "error": "Current password is incorrect."}
        # Re-wrap the agent vault DEK FIRST; only advance the admin password if
        # it succeeds, so a rewrap failure can never orphan the vault (new auth
        # password but DEK still wrapped under the old one).
        if secret_store is not None:
            try:
                await secret_store.rotate_password(current, new_password)
            except Exception:
                log.exception("Vault rewrap failed; aborting password change")
                return {
                    "ok": False,
                    "error": "Could not re-encrypt the secrets vault; password unchanged.",
                }
        await config_store.set_admin_password(new_password)
        return {"ok": True, "token": new_password}

    @app.post("/config/delete", dependencies=[Depends(auth)])
    async def delete_config(request: Request) -> HTMLResponse:
        """Delete a config key. Returns refreshed config partial for HTMX."""
        content_type = request.headers.get("content-type", "")
        if "application/x-www-form-urlencoded" in content_type:
            body = await request.form()
        else:
            body = await request.json()
        key = str(body.get("key", ""))
        if not key:
            raise HTTPException(400, "Missing 'key' in request body")
        deleted = await config_store.delete(key)
        if not deleted:
            raise HTTPException(404, f"Config key not found: {key}")
        # Return refreshed config partial
        data = await config_store.get_all_redacted()
        filtered = {k: v for k, v in data.items() if not _is_managed_key(k)}
        config_items = sorted(filtered.items())
        return _render_partial("partials/config.html", config_items=config_items)

    @app.post("/calendar/providers", dependencies=[Depends(auth)])
    async def save_calendar_providers(body: CalendarProvidersIn) -> dict:
        providers = []
        for p in body.providers:
            name = str(p.get("name", "")).strip()
            url = str(p.get("url", "")).strip()
            username = str(p.get("username", "")).strip()
            password = str(p.get("password", "")).strip()
            if not any([name, url, username, password]):
                continue
            providers.append(
                {
                    "name": name,
                    "url": url,
                    "username": username,
                    "password": password,
                }
            )
        await config_store.set("calendar.providers", json.dumps(providers))
        return {"ok": True}

    @app.post("/contacts/providers", dependencies=[Depends(auth)])
    async def save_contact_providers(body: ContactProvidersIn) -> dict:
        providers = []
        for p in body.providers:
            name = str(p.get("name", "")).strip()
            provider_type = str(p.get("type", "carddav")).strip() or "carddav"
            url = str(p.get("url", "")).strip()
            username = str(p.get("username", "")).strip()
            password = str(p.get("password", "")).strip()
            client_id = str(p.get("client_id", "")).strip()
            client_secret = str(p.get("client_secret", "")).strip()
            if not any([name, url, username, password, client_id, client_secret]):
                continue
            providers.append(
                {
                    "name": name,
                    "type": provider_type,
                    "url": url,
                    "username": username,
                    "password": password,
                    "client_id": client_id,
                    "client_secret": client_secret,
                }
            )
        await config_store.set("contacts.providers", json.dumps(providers))
        return {"ok": True}

    @app.post("/email/providers", dependencies=[Depends(auth)])
    async def save_email_providers(body: EmailProvidersIn) -> dict:
        """Save structured email (IMAP/SMTP) providers to the config store."""
        providers = []
        for p in body.providers:
            name = str(p.get("name", "")).strip()
            email = str(p.get("email", "")).strip()
            display_name = str(p.get("display_name", "")).strip()
            imap_host = str(p.get("imap_host", "")).strip()
            imap_port = str(p.get("imap_port", "993")).strip() or "993"
            smtp_host = str(p.get("smtp_host", "")).strip()
            smtp_port = str(p.get("smtp_port", "465")).strip() or "465"
            login = str(p.get("login", "")).strip()
            password = str(p.get("password", "")).strip()
            if not any([name, email, imap_host, smtp_host]):
                continue
            providers.append(
                {
                    "name": name,
                    "email": email,
                    "display_name": display_name,
                    "imap_host": imap_host,
                    "imap_port": imap_port,
                    "smtp_host": smtp_host,
                    "smtp_port": smtp_port,
                    "login": login,
                    "password": password,
                }
            )
        await config_store.set("email.providers", json.dumps(providers))
        return {"ok": True}

    def _resolve_secret_ref(value: str) -> str:
        """Expand a ${vault:NAME} reference for a connection test, so a vault-backed
        password can be verified without ever revealing it to the client (#110)."""
        if secret_store is None or "${vault:" not in value:
            return value
        from core.config import resolve_vault_vars

        return resolve_vault_vars(value, secret_store.infra_resolve)

    @app.post("/email/test", dependencies=[Depends(auth)])
    async def test_email_account(body: EmailTestIn) -> dict:
        """Probe IMAP + SMTP login for one account (#110). Returns per-protocol
        status; the password is resolved from the vault if it is a reference and
        is never echoed back."""
        import asyncio

        password = _resolve_secret_ref(body.password.strip())
        login = body.login.strip() or body.email.strip()

        def _probe() -> dict:
            import imaplib
            import smtplib

            out: dict = {"imap": None, "smtp": None}
            if body.imap_host.strip():
                try:
                    port = int(body.imap_port or 993)
                    with imaplib.IMAP4_SSL(body.imap_host.strip(), port, timeout=10) as m:
                        m.login(login, password)
                    out["imap"] = "ok"
                except Exception as exc:  # noqa: BLE001 — surface the reason to the admin
                    out["imap"] = f"error: {exc}"
            if body.smtp_host.strip():
                try:
                    port = int(body.smtp_port or 465)
                    with smtplib.SMTP_SSL(body.smtp_host.strip(), port, timeout=10) as s:
                        s.login(login, password)
                    out["smtp"] = "ok"
                except Exception as exc:  # noqa: BLE001
                    out["smtp"] = f"error: {exc}"
            return out

        result = await asyncio.to_thread(_probe)
        result["ok"] = all(v == "ok" for v in (result["imap"], result["smtp"]) if v is not None)
        return result

    @app.post("/calendar/test", dependencies=[Depends(auth)])
    async def test_calendar_account(body: CalendarTestIn) -> dict:
        """Probe CalDAV reachability for one account (#110): connect and count the
        calendars found. Vault-backed passwords resolve server-side."""
        import asyncio

        password = _resolve_secret_ref(body.password.strip())

        def _probe() -> dict:
            import caldav

            try:
                client = caldav.DAVClient(
                    url=body.url.strip(), username=body.username.strip(), password=password
                )
                cals = client.principal().calendars()
                return {"ok": True, "calendars": len(cals)}
            except Exception as exc:  # noqa: BLE001 — surface the reason to the admin
                return {"ok": False, "error": str(exc)}

        return await asyncio.to_thread(_probe)

    @app.post("/contacts/test", dependencies=[Depends(auth)])
    async def test_contacts_account(body: CalendarTestIn) -> dict:
        """Probe CardDAV/WebDAV reachability for one contacts account (#110): a
        PROPFIND against the address-book URL. Vault-backed passwords resolve
        server-side and are never echoed back."""
        import asyncio

        password = _resolve_secret_ref(body.password.strip())

        def _probe() -> dict:
            import requests

            from tools.contacts import _parse_propfind_hrefs

            try:
                url = body.url.strip().rstrip("/") + "/"
                dav_body = (
                    '<?xml version="1.0" encoding="utf-8"?>'
                    '<d:propfind xmlns:d="DAV:"><d:prop><d:getcontenttype/></d:prop></d:propfind>'
                )
                resp = requests.request(
                    "PROPFIND",
                    url,
                    data=dav_body,
                    auth=(body.username.strip(), password),
                    headers={"Depth": "1", "Content-Type": "application/xml; charset=utf-8"},
                    timeout=15,
                )
                resp.raise_for_status()
                vcards = [h for h in _parse_propfind_hrefs(resp.text) if h.lower().endswith(".vcf")]
                return {"ok": True, "contacts": len(vcards)}
            except Exception as exc:  # noqa: BLE001 — surface the reason to the admin
                return {"ok": False, "error": str(exc)}

        return await asyncio.to_thread(_probe)

    # ── Google Calendar OAuth 2.0 flow ─────────────────────────────────

    @app.post("/calendar/google/oauth/save-credentials", dependencies=[Depends(auth)])
    async def save_google_oauth_credentials(body: GoogleOAuthClientIn) -> dict:
        """Save Google OAuth client_id and client_secret to the config store."""
        await config_store.set("calendar.google_oauth_client_id", body.client_id.strip())
        await config_store.set("calendar.google_oauth_client_secret", body.client_secret.strip())
        return {"ok": True}

    async def _start_google_oauth(request: Request, *, scope: list[str], kind: str) -> dict:
        client_id = await config_store.get("calendar.google_oauth_client_id")
        client_secret = await config_store.get("calendar.google_oauth_client_secret")
        if not client_id or not client_secret:
            raise HTTPException(
                400,
                "Google OAuth client_id and client_secret must be configured first.",
            )

        code_verifier, code_challenge = _generate_pkce()
        state = secrets.token_urlsafe(32)

        callback_url = str(request.base_url).rstrip("/") + f"/google/oauth/callback?kind={kind}"

        _oauth_pending[state] = {
            "code_verifier": code_verifier,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": callback_url,
            "kind": kind,
        }

        params = {
            "client_id": client_id,
            "redirect_uri": callback_url,
            "response_type": "code",
            "scope": " ".join(scope),
            "access_type": "offline",
            "prompt": "consent",
            "code_challenge_method": "S256",
            "code_challenge": code_challenge,
            "state": state,
        }
        auth_url = f"{_GOOGLE_AUTH_URL}?{urllib.parse.urlencode(params)}"
        return {"auth_url": auth_url}

    @app.get("/calendar/google/oauth/start", dependencies=[Depends(auth)])
    async def google_oauth_start(request: Request) -> dict:
        """Initiate the Google OAuth 2.0 flow for calendars."""
        return await _start_google_oauth(request, scope=_GOOGLE_CALENDAR_SCOPES, kind="calendar")

    @app.get("/contacts/google/oauth/start", dependencies=[Depends(auth)])
    async def google_contacts_oauth_start(request: Request) -> dict:
        """Initiate the Google OAuth 2.0 flow for contacts."""
        return await _start_google_oauth(request, scope=_GOOGLE_CONTACTS_SCOPES, kind="contacts")

    @app.get("/google/oauth/callback")
    async def google_oauth_callback(
        kind: str = "calendar", code: str = "", state: str = "", error: str = ""
    ):
        """Handle the OAuth 2.0 callback from Google.

        This is opened in a popup window — no auth header needed since
        Google redirects the browser here directly.
        """
        if error:
            return HTMLResponse(
                f"<html><body><h2>Authorization failed: {error}</h2>"
                f"<script>window.opener && window.opener.postMessage("
                f"{{type:'google-oauth-error',error:'{error}'}},'*');"
                f"setTimeout(()=>window.close(),2000)</script></body></html>"
            )

        pending = _oauth_pending.pop(state, None)
        if not pending:
            return HTMLResponse(
                "<html><body><h2>Invalid or expired OAuth state.</h2>"
                "<p>Please try connecting again.</p></body></html>",
                status_code=400,
            )

        # Exchange the authorization code for tokens
        try:
            resp = http_requests.post(
                _GOOGLE_TOKEN_URL,
                data={
                    "code": code,
                    "client_id": pending["client_id"],
                    "client_secret": pending["client_secret"],
                    "redirect_uri": pending["redirect_uri"],
                    "grant_type": "authorization_code",
                    "code_verifier": pending["code_verifier"],
                },
                timeout=30,
            )
            resp.raise_for_status()
            token_data = resp.json()
        except Exception as exc:
            log.exception("Google OAuth token exchange failed")
            return HTMLResponse(
                f"<html><body><h2>Token exchange failed</h2><p>{exc}</p></body></html>",
                status_code=500,
            )

        if "refresh_token" not in token_data:
            return HTMLResponse(
                "<html><body><h2>No refresh token received</h2>"
                "<p>You may need to revoke access in your Google account and try again.</p>"
                "</body></html>",
                status_code=400,
            )

        # Save token to ConfigStore
        token_out = {
            "client_id": pending["client_id"],
            "client_secret": pending["client_secret"],
            "refresh_token": token_data["refresh_token"],
            "token_type": token_data.get("token_type", "Bearer"),
        }
        if token_data.get("access_token"):
            token_out["access_token"] = token_data["access_token"]
        if token_data.get("expires_in"):
            token_out["expires_in"] = token_data["expires_in"]
        if token_data.get("scope"):
            token_out["scope"] = token_data["scope"]
        if pending.get("kind") == "contacts" or kind == "contacts":
            await config_store.set("contacts.google_oauth_token", json.dumps(token_out))
            log.info("Google Contacts OAuth token saved to config store")
        else:
            await config_store.set("calendar.google_oauth_token", json.dumps(token_out))
            log.info("Google Calendar OAuth token saved to config store")

        title = (
            "Google Contacts connected!"
            if (pending.get("kind") == "contacts")
            else "Google Calendar connected!"
        )
        return HTMLResponse(
            f"<html><body><h2>{title}</h2>"
            "<p>You can close this window.</p>"
            "<script>window.opener && window.opener.postMessage("
            "{type:'google-oauth-success'},'*');"
            "setTimeout(()=>window.close(),2000)</script></body></html>"
        )

    @app.get("/calendar/google/oauth/status", dependencies=[Depends(auth)])
    async def google_oauth_status() -> dict:
        """Check if a Google OAuth token is stored."""
        token_raw = await config_store.get("calendar.google_oauth_token")
        has_token = bool(token_raw)
        client_id = await config_store.get("calendar.google_oauth_client_id") or ""
        return {"connected": has_token, "client_id": client_id}

    @app.get("/contacts/google/oauth/status", dependencies=[Depends(auth)])
    async def google_contacts_oauth_status() -> dict:
        """Check if a Google Contacts OAuth token is stored."""
        token_raw = await config_store.get("contacts.google_oauth_token")
        has_token = bool(token_raw)
        client_id = await config_store.get("calendar.google_oauth_client_id") or ""
        return {"connected": has_token, "client_id": client_id}

    # ── Permissions API ────────────────────────────────────────────────

    @app.get("/permissions", dependencies=[Depends(auth)])
    async def list_permissions(scope: str = "") -> dict:
        agent = agent_state.agent
        if not agent:
            raise HTTPException(503, "Agent not running")
        return {"scope": scope, "rules": agent.permissions.rules_for_scope(scope)}

    @app.post("/permissions", dependencies=[Depends(auth)])
    async def upsert_permission(request: Request) -> HTMLResponse:
        """Add/update a permission rule. Returns refreshed partial for HTMX."""
        agent = agent_state.agent
        if not agent:
            raise HTTPException(503, "Agent not running")
        body = await request.form()
        pattern = body.get("pattern", "")
        level = body.get("level", "ASK")
        scope = str(body.get("scope", ""))
        if pattern:
            agent.permissions.add_rule(str(pattern), str(level), scope)
        return await _render_permissions(scope)

    @app.post("/permissions/delete", dependencies=[Depends(auth)])
    async def delete_permission(request: Request) -> HTMLResponse:
        """Delete a permission rule. Returns refreshed partial for HTMX."""
        agent = agent_state.agent
        if not agent:
            raise HTTPException(503, "Agent not running")
        content_type = request.headers.get("content-type", "")
        if "application/x-www-form-urlencoded" in content_type:
            body = await request.form()
        else:
            body = await request.json()
        pattern = str(body.get("pattern", ""))
        scope = str(body.get("scope", ""))
        if pattern:
            agent.permissions.remove_rule(pattern, scope)
        return await _render_permissions(scope)

    # ── Skills API ────────────────────────────────────────────────────────

    @app.get("/skills", dependencies=[Depends(auth)])
    async def list_skills() -> dict:
        store = await _skills_store_from_config(config_store)
        skills = await store.list_skills()
        return {"count": len(skills), "skills": skills}

    @app.get("/skills/{name}", dependencies=[Depends(auth)])
    async def get_skill(name: str) -> dict:
        store = await _skills_store_from_config(config_store)
        skill = await store.get_skill(name)
        if not skill:
            raise HTTPException(404, f"Skill not found: {name}")
        return skill

    # WhatsApp wacli linking (#97): the tool's enable flag is `tools.whatsapp.enabled`
    # (saved via /config like the other tools); the routes below drive device auth and
    # sync from the Tools tab. WhatsApp is a tool now, not a channel.
    @app.post("/tools/whatsapp/test", dependencies=[Depends(auth)])
    async def test_channel_whatsapp(body: WhatsAppTestIn) -> dict:
        status = await wacli.auth_status()
        available = status.get("available") is True
        result: dict = {"ok": available, "response": status}
        if not available:
            result["error"] = (
                "wacli binary not found. "
                "Run 'make dev-wa' to install it, or set WACLI_BIN to its path."
            )
        return result

    @app.get("/tools/whatsapp/auth/status", dependencies=[Depends(auth)])
    async def whatsapp_auth_status() -> dict:
        status = await wacli.auth_status()
        return {"ok": True, **status}

    @app.post("/tools/whatsapp/auth/start", dependencies=[Depends(auth)])
    async def whatsapp_auth_start() -> dict:
        if not wacli.available():
            return {
                "ok": False,
                "available": False,
                "error": "wacli binary not found. Run 'make dev-wa' to install it, "
                "or set WACLI_BIN to its path.",
            }
        await wacli.start_auth()
        return {"ok": True, "available": True}

    @app.post("/tools/whatsapp/auth/stop", dependencies=[Depends(auth)])
    async def whatsapp_auth_stop() -> dict:
        await wacli.stop_auth()
        return {"ok": True}

    @app.get("/tools/whatsapp/auth/qr", dependencies=[Depends(auth)])
    async def whatsapp_auth_qr() -> dict:
        if not wacli.latest_qr:
            await wacli.fetch_latest_qr()
        if not wacli.latest_qr:
            raise HTTPException(404, "No QR available")
        return {"ok": True, "qr": wacli.latest_qr, "latest_qr_at": wacli.latest_qr_at}

    @app.post("/tools/whatsapp/auth/logout", dependencies=[Depends(auth)])
    async def whatsapp_auth_logout() -> dict:
        await wacli.logout()
        return {"ok": True}

    @app.post("/tools/whatsapp/sync", dependencies=[Depends(auth)])
    async def whatsapp_sync() -> dict:
        res = await wacli.sync_once()
        return {"ok": res.get("success") is True, "response": res}

    @app.post("/skills", dependencies=[Depends(auth)])
    async def upsert_skill(body: SkillUpsertIn) -> HTMLResponse:
        store = await _skills_store_from_config(config_store)
        name = body.name.strip()
        content = body.content.strip()
        if not name:
            raise HTTPException(400, "Skill name is required")
        if not content:
            raise HTTPException(400, "Skill content is required")
        try:
            await store.upsert_skill(name, content)
        except ValueError as exc:  # installed skill — read-only (#65)
            raise HTTPException(400, str(exc)) from exc
        skills = await store.list_skills(offset=0, limit=25)
        total = await store.count_skills()
        return _render_partial(
            "partials/skills.html",
            skills=skills,
            total=total,
            offset=0,
            limit=25,
        )

    @app.post("/skills/install", dependencies=[Depends(auth)])
    async def install_skill(request: Request) -> HTMLResponse:
        """Install an Agent Skills skill from a git repo (#65)."""
        content_type = request.headers.get("content-type", "")
        if "application/x-www-form-urlencoded" in content_type:
            body = await request.form()
        else:
            body = await request.json()
        url = str(body.get("url", "")).strip()
        path = str(body.get("path", "")).strip()
        if not url:
            raise HTTPException(400, "Missing 'url' in request body")
        store = await _skills_store_from_config(config_store)
        try:
            result = await store.install_from_git(url, path)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        skills = await store.list_skills(offset=0, limit=25)
        total = await store.count_skills()
        return _render_partial(
            "partials/skills.html",
            skills=skills,
            total=total,
            offset=0,
            limit=25,
            install_result=result,
        )

    @app.post("/skills/{name}/update", dependencies=[Depends(auth)])
    async def update_skill(name: str) -> HTMLResponse:
        """Re-install an installed skill from its recorded origin (#65)."""
        store = await _skills_store_from_config(config_store)
        try:
            result = await store.update_installed_skill(name)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        skills = await store.list_skills(offset=0, limit=25)
        total = await store.count_skills()
        return _render_partial(
            "partials/skills.html",
            skills=skills,
            total=total,
            offset=0,
            limit=25,
            install_result=result,
        )

    @app.post("/skills/delete", dependencies=[Depends(auth)])
    async def delete_skill(request: Request) -> HTMLResponse:
        content_type = request.headers.get("content-type", "")
        if "application/x-www-form-urlencoded" in content_type:
            body = await request.form()
        else:
            body = await request.json()
        name = str(body.get("name", "")).strip()
        if not name:
            raise HTTPException(400, "Missing 'name' in request body")
        store = await _skills_store_from_config(config_store)
        deleted = await store.delete_skill(name)
        if not deleted:
            raise HTTPException(404, f"Skill not found: {name}")
        skills = await store.list_skills(offset=0, limit=25)
        total = await store.count_skills()
        return _render_partial(
            "partials/skills.html",
            skills=skills,
            total=total,
            offset=0,
            limit=25,
        )

    @app.post("/skills/{name}/reset", dependencies=[Depends(auth)])
    async def reset_skill(name: str) -> HTMLResponse:
        """Reset a skill to its seed version (#182)."""
        store = await _skills_store_from_config(config_store)
        updated = await store.reset_skill_to_seed(name)
        if not updated:
            # Skill may have no seed file, or the file is unchanged.
            skill = await store.get_skill(name)
            if not skill:
                raise HTTPException(404, f"Skill not found: {name}")
        skills = await store.list_skills(offset=0, limit=25)
        total = await store.count_skills()
        return _render_partial(
            "partials/skills.html",
            skills=skills,
            total=total,
            offset=0,
            limit=25,
        )

    @app.post("/skills/validate", dependencies=[Depends(auth)])
    async def validate_skill(body: SkillUpsertIn) -> dict:
        """Validate skill content and return structured errors (#144)."""
        from core.skills import validate_skill_content

        errors = validate_skill_content(body.content)
        return {
            "valid": len(errors) == 0,
            "errors": [
                {
                    "line": e.line,
                    "message": e.message,
                    "severity": e.severity,
                }
                for e in errors
            ],
        }

    # ── Agents API ───────────────────────────────────────────────────

    async def _agents_partial() -> HTMLResponse:
        return _render_partial("partials/agents.html", **await _agents_context())

    @app.get("/agents", dependencies=[Depends(auth)])
    async def list_agents() -> dict:
        store = await _agent_store_from_config(config_store)
        agents = await store.list_agents()
        return {
            "count": len(agents),
            "agents": [_agent_public(p) for p in agents],
        }

    @app.get("/agents/{name}", dependencies=[Depends(auth)])
    async def get_agent(name: str) -> dict:
        store = await _agent_store_from_config(config_store)
        agent = await store.get(name)
        if not agent:
            raise HTTPException(404, f"Agent not found: {name}")
        return _agent_public(agent)

    @app.post("/agents", dependencies=[Depends(auth)])
    async def upsert_agent(body: AgentUpsertIn) -> HTMLResponse:
        from core.agents import (
            Agent,
            _as_account_list,
            _as_chat_settings,
            _as_group_chat,
            _as_int_list,
            _as_llm_config,
            _as_tool_config,
            parse_markdown,
        )

        name = body.name.strip()
        if not name:
            raise HTTPException(400, "Agent name is required")
        if not _VALID_SLUG.match(name):
            raise HTTPException(400, _SLUG_ERROR)
        # Raw markdown (power-user mode) wins over the structured fields.
        if body.raw.strip():
            agent = parse_markdown(body.raw, name=name)
        else:
            agent = Agent(
                name=name,
                agent_name=body.agent_name.strip(),
                role=body.role.strip(),
                voice=body.voice.strip(),
                character=body.character,
                skills=[s.strip() for s in body.skills if s.strip()],
                tools=[t.strip() for t in body.tools if t.strip()],
                spawnable_agents=[a.strip() for a in body.spawnable_agents if a.strip()],
                secrets=[s.strip() for s in body.secrets if s.strip()],
                bot_token=body.bot_token.strip(),
                allowed_user_ids=_as_int_list(body.allowed_user_ids),
                tool_config=_as_tool_config(body.tool_config),
                email_accounts=_as_account_list(body.email_accounts, sender=True),
                calendar_accounts=_as_account_list(body.calendar_accounts),
                contacts_accounts=_as_account_list(body.contacts_accounts),
                chat_settings=_as_chat_settings(body.chat_settings),
                group_chat=_as_group_chat(body.group_chat),
                llm=_as_llm_config(body.llm),
                cot_feedback=(body.cot_feedback.strip() or "placeholder"),
            )
        # A per-agent GitHub token goes into the infra vault (machine-key,
        # boot-unsealed so it works headless), namespaced per agent (#93). Empty
        # = leave any existing token untouched.
        if body.gh_token.strip():
            if secret_store is None or not secret_store.infra.available:
                raise HTTPException(
                    400,
                    "Set a master key in the Secrets tab before storing per-agent tokens.",
                )
            await secret_store.set_infra_secret(
                gh_token_secret_name(name),
                body.gh_token.strip(),
                f"GitHub token for agent {name}",
            )
        store = await _agent_store_from_config(config_store)
        await store.upsert(agent)
        return await _agents_partial()

    @app.post("/agents/default", dependencies=[Depends(auth)])
    async def make_default_agent(request: Request) -> HTMLResponse:
        """Designate an agent as the fallback default. Any agent can be the default;
        the ``is_default`` flag moves atomically (#115 flw). Shared with the running
        agent's store via the same DB, so the change is live."""
        content_type = request.headers.get("content-type", "")
        if "application/x-www-form-urlencoded" in content_type:
            body = await request.form()
        else:
            body = await request.json()
        name = str(body.get("name", "")).strip()
        if not name:
            raise HTTPException(400, "Missing 'name' in request body")
        store = await _agent_store_from_config(config_store)
        if not await store.set_default(name):
            raise HTTPException(404, f"Agent not found: {name}")
        return await _agents_partial()

    @app.post("/agents/enabled", dependencies=[Depends(auth)])
    async def set_agent_enabled(request: Request) -> HTMLResponse:
        """Kill-switch: turn an agent on/off. Off = it processes nothing (its
        Telegram bot goes silent). Live via the shared DB — the running agent
        re-reads the flag every turn (#115 flw)."""
        content_type = request.headers.get("content-type", "")
        if "application/x-www-form-urlencoded" in content_type:
            body = await request.form()
        else:
            body = await request.json()
        name = str(body.get("name", "")).strip()
        if not name:
            raise HTTPException(400, "Missing 'name' in request body")
        raw = body.get("enabled")  # JSON bool, or form string "true"/"false"
        enabled = raw is True or str(raw).strip().lower() in ("true", "1", "on", "yes")
        store = await _agent_store_from_config(config_store)
        if not await store.set_enabled(name, enabled):
            raise HTTPException(404, f"Agent not found: {name}")
        return await _agents_partial()

    @app.post("/agents/delete", dependencies=[Depends(auth)])
    async def delete_agent(request: Request) -> HTMLResponse:
        content_type = request.headers.get("content-type", "")
        if "application/x-www-form-urlencoded" in content_type:
            body = await request.form()
        else:
            body = await request.json()
        name = str(body.get("name", "")).strip()
        if not name:
            raise HTTPException(400, "Missing 'name' in request body")
        store = await _agent_store_from_config(config_store)
        if not await store.delete(name):
            raise HTTPException(404, f"Agent not found: {name}")
        return await _agents_partial()

    @app.post("/agents/rename", dependencies=[Depends(auth)])
    async def rename_agent(request: Request) -> HTMLResponse:
        """Change an agent's slug, cascading it to every store that keys off it.

        The slug is a foreign key without a DB constraint: per-chat bindings,
        private memory scope, scheduled jobs and the ``telegram:<slug>`` bot channel
        all reference it by value, so each is repointed here (#69). The is_default
        flag rides with the row, so a renamed default stays the default. An agent
        with its own bot needs an agent restart for the bot to re-register.
        """
        content_type = request.headers.get("content-type", "")
        if "application/x-www-form-urlencoded" in content_type:
            body = await request.form()
        else:
            body = await request.json()
        old = str(body.get("old", "")).strip()
        new = str(body.get("new", "")).strip()
        if not old or not new:
            raise HTTPException(400, "Missing 'old' or 'new' in request body")
        if old == new:
            return await _agents_partial()  # no-op
        if not _VALID_SLUG.match(new):
            raise HTTPException(400, _SLUG_ERROR)
        store = await _agent_store_from_config(config_store)
        if await store.get(old) is None:
            raise HTTPException(404, f"Agent not found: {old}")
        if await store.get(new) is not None:
            raise HTTPException(409, f"An agent named '{new}' already exists")
        # ponytail: best-effort cascade across the separate SQLite DBs — no cross-DB
        # transaction. The references are repointed first and the agents PK row is
        # renamed LAST, so if any step fails the old slug still fully resolves and the
        # whole rename is safe to retry (the ref updates are idempotent no-ops once
        # moved). A missed ref only ever falls back to the default identity, never
        # corrupts data.
        from core.history import WebShareRenameConflict
        from core.memory import MemoryStore

        history = await _history_from_config(config_store)
        try:
            await history.rename_agent(old, new)
        except WebShareRenameConflict as exc:
            raise HTTPException(409, str(exc)) from exc

        memory_db = await config_store.get("memory.db_path") or "data/memory.db"
        await MemoryStore(db_path=memory_db).rename_scope(old, new)
        await _get_job_store().rename_agent(old, new)
        await store.rename(old, new)
        # Re-register live scheduler jobs so a renamed agent's cron/once jobs fire
        # under the new slug + channel immediately, not only after a restart. Bot
        # channels still need a restart (they are created at startup).
        agent = agent_state.agent
        if agent is not None:
            await agent.scheduler.load_jobs()
        return await _agents_partial()

    # ── Inspect API (active contexts + last-sent LLM payload) ──────────────

    async def _inspect_partial() -> HTMLResponse:
        history = await _history_from_config(config_store)
        chats = await history.list_chats(include_subagents=True)
        tz = await config_store.get("agent.timezone") or "UTC"
        now = datetime.now(UTC)
        for c in chats:
            c["run_id"] = c["label"] = c["task"] = c["status"] = ""
            c["last_active_h"] = _humanize_ts(c.get("last_active", ""), now, tz)
        live_runs = {r.run_id: r for r in _subagent_runs()}
        for chat in await history.list_subagent_chats():
            run = live_runs.get(chat["run_id"])
            chat["task"] = chat["task"][:120]
            chat["status"] = run.status if run else ""
            chat["last_active_h"] = _humanize_ts(chat["started_at"], now, tz)
            chats.append(chat)
        return _render_partial("partials/inspect.html", chats=chats)

    @app.get("/partials/inspect-tabs", dependencies=[Depends(auth)])
    async def partial_inspect_tabs() -> HTMLResponse:
        """Inspect tab wrapper for Context, Chats and Logs."""
        return _render_partial("partials/inspect_tabs.html")

    @app.get("/partials/chats", dependencies=[Depends(private_read_auth)])
    async def partial_chats(
        page: Annotated[int, Query(ge=1, le=2**31 - 1)] = 1,
        q: Annotated[str, Query(max_length=256)] = "",
    ) -> HTMLResponse:
        """Page the live recent-first order; new activity can move chats between pages."""

        def origin_of(row: dict[str, str]) -> tuple[str, str, str]:
            return row["channel"], row["user_id"], row["chat_id"]

        history = await _history_from_config(config_store)
        page_size = 25
        offset = (page - 1) * page_size
        q = q.strip()
        if q:
            # Titles are resolved from Telegram, not stored in SQLite. An explicit
            # search must consider all titles and run labels before taking a page.
            chats = await history.list_chats(include_subagents=True)
            candidates = chats
        else:
            chats = await history.list_chats(
                include_subagents=True, limit=page_size + 1, offset=offset
            )
            if not chats and page > 1:
                # History may have been cleared since the page link was rendered.
                page = 1
                chats = await history.list_chats(include_subagents=True, limit=page_size + 1)
            candidates = chats[:page_size]

        await _resolve_chat_titles(
            agent_state.agent,
            [chat for chat in candidates if chat["channel"].split(":", 1)[0] == "telegram"],
        )
        origins = None if q else [origin_of(chat) for chat in candidates]
        subagents = collections.defaultdict(list)
        for run in await history.list_subagent_chats(origins=origins):
            subagents[origin_of(run)].append(run)

        if q:
            needle = q.casefold()
            matches = []
            for chat in chats:
                searchable = [chat.get("title", ""), *origin_of(chat), chat["agent"]]
                searchable.extend(run["label"] for run in subagents.get(origin_of(chat), ()))
                if needle in " ".join(searchable).casefold():
                    matches.append(chat)
            if offset >= len(matches):
                page, offset = 1, 0
            chats = matches[offset : offset + page_size + 1]

        has_next = len(chats) > page_size
        chats = chats[:page_size]
        tz = await config_store.get("agent.timezone") or "UTC"
        now = datetime.now(UTC)
        for chat in chats:
            origin = origin_of(chat)
            chat["url"] = _admin_chat_url(origin)
            chat["last_active_h"] = _humanize_ts(chat["last_active"], now, tz)
            for run in subagents.get(origin, ()):
                run["url"] = _admin_chat_url(origin, run["run_id"])
        response = _render_partial(
            "partials/chats.html",
            chats=chats,
            subagents=subagents,
            page=page,
            has_next=has_next,
            q=q,
            search_suffix=f"&{urllib.parse.urlencode({'q': q})}" if q else "",
        )
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/partials/inspect", dependencies=[Depends(private_read_auth)])
    async def partial_inspect() -> HTMLResponse:
        """Inspect tab partial — active contexts (most-recently-active first) and
        a master/detail view of the exact payload last sent to the LLM (#99)."""
        return await _inspect_partial()

    @app.get("/inspect/payload", dependencies=[Depends(private_read_auth)])
    async def inspect_payload(
        channel: str = "", user_id: str = "", chat_id: str = "", run_id: str = ""
    ) -> HTMLResponse:
        """Render the last-sent inference payload for one context (#99).

        Main turns use the live capture. Subagent runs save the capture in history."""
        if run_id:
            history = await _history_from_config(config_store)
            payload = await history.get_subagent_payload(channel, user_id, chat_id, run_id)
        else:
            payload = get_sent_payload((channel, user_id, chat_id, ""))
        meta: dict[str, object] | None = None
        system = ""
        messages: list = []
        tools: list = []
        pretty: str | None = None
        if payload:
            ts = payload.get("captured_at")
            captured = ""
            if ts:
                tz = await config_store.get("agent.timezone") or "UTC"
                try:
                    captured = datetime.fromtimestamp(float(ts), ZoneInfo(tz)).strftime(
                        "%Y-%m-%d %H:%M:%S %Z"
                    )
                except ZoneInfoNotFoundError:
                    captured = datetime.fromtimestamp(float(ts), UTC).isoformat()
            system = payload.get("system") or ""
            # Elide base64 image data so the detail pane never ships megabytes of
            # base64 (a sent photo) — the transcript shows "[image]" and the raw
            # view shows a placeholder, while every other field stays verbatim.
            messages = _elide_image_data(payload.get("messages") or [])
            tools = payload.get("tools") or []
            # Context size + % of the model's window (#116). context_tokens is the
            # real prompt size the provider reported for the last-sent request;
            # the window comes from the same map compaction uses (single source).
            usage = payload.get("usage") or {}
            context_tokens = int(usage.get("context_tokens") or 0)
            context_window = 0
            context_pct: float | None = None
            if context_tokens:
                try:
                    fallback = int(await config_store.get("compaction.context_window") or 200000)
                except TypeError, ValueError:
                    fallback = 200000
                context_window = effective_window(
                    CompactionConfig(context_window=fallback), payload.get("model") or ""
                )
                if context_window:
                    context_pct = round(context_tokens / context_window * 100, 1)
            meta = {
                "provider": payload.get("provider", ""),
                "model": payload.get("model", ""),
                "max_tokens": payload.get("max_tokens", ""),
                "n_messages": len(messages),
                "n_tools": len(tools),
                "captured_at": captured,
                "context_tokens": context_tokens,
                "context_window": context_window,
                "context_pct": context_pct,
            }
            pretty = json.dumps(
                {
                    "model": payload.get("model"),
                    "max_tokens": payload.get("max_tokens"),
                    "system": system,
                    "tools": tools,
                    "messages": messages,
                },
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        name = f"{channel}-{chat_id or 'default'}"
        if run_id:
            name = f"{name}-{run_id}"
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
        download_name = f"inspect-{safe or 'payload'}.json"
        return _render_partial(
            "partials/inspect_payload.html",
            meta=meta,
            system=system,
            messages=messages,
            tools=tools,
            pretty=pretty,
            download_name=download_name,
        )

    # ── Memory API ─────────────────────────────────────────────────────

    @app.get("/memory/long-term", dependencies=[Depends(auth)])
    async def list_long_term(
        subject: str | None = None,
        category: str | None = None,
    ) -> dict:
        agent = agent_state.agent
        if not agent:
            raise HTTPException(503, "Agent not running")
        import aiosqlite

        await agent.memory._ensure_schema()
        cols = "id, category, subject, content, source, confidence, created_at, updated_at, scope"
        query = f"SELECT {cols} FROM long_term"
        conditions = []
        params: list[str] = []
        if subject:
            conditions.append("subject = ?")
            params.append(subject)
        if category:
            conditions.append("category = ?")
            params.append(category)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY updated_at DESC"

        async with aiosqlite.connect(agent.memory.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(query, params)
            rows = [dict(row) for row in await cursor.fetchall()]
        return {"count": len(rows), "memories": rows}

    @app.get("/memory/short-term", dependencies=[Depends(auth)])
    async def list_short_term() -> dict:
        agent = agent_state.agent
        if not agent:
            raise HTTPException(503, "Agent not running")
        import aiosqlite

        await agent.memory._ensure_schema()
        async with aiosqlite.connect(agent.memory.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT id, content, context, expires_at, created_at, scope "
                "FROM short_term WHERE expires_at > datetime('now') "
                "ORDER BY created_at DESC"
            )
            rows = [dict(row) for row in await cursor.fetchall()]
        return {"count": len(rows), "memories": rows}

    @app.post("/memory/delete", dependencies=[Depends(auth)])
    async def delete_memory(request: Request) -> HTMLResponse:
        """Delete a memory entry. Returns refreshed memory partial for HTMX."""
        agent = agent_state.agent
        if not agent:
            raise HTTPException(503, "Agent not running")
        content_type = request.headers.get("content-type", "")
        if "application/x-www-form-urlencoded" in content_type:
            body = await request.form()
        else:
            body = await request.json()
        tier = str(body.get("tier", ""))
        memory_id_raw = body.get("memory_id")
        if tier not in ("long-term", "short-term"):
            raise HTTPException(400, "Tier must be 'long-term' or 'short-term'")
        if memory_id_raw is None:
            raise HTTPException(400, "Missing 'memory_id' in request body")
        # Coerce to int (form-encoded values arrive as strings)
        try:
            memory_id = int(cast(str, memory_id_raw))
        except TypeError, ValueError:
            raise HTTPException(400, "memory_id must be an integer")

        import aiosqlite

        table = "long_term" if tier == "long-term" else "short_term"
        await agent.memory._ensure_schema()
        async with aiosqlite.connect(agent.memory.db_path) as db:
            cursor = await db.execute(f"DELETE FROM {table} WHERE id = ?", (memory_id,))
            await db.commit()
            if cursor.rowcount == 0:
                raise HTTPException(404, f"Memory {memory_id} not found in {tier}")

        # Return refreshed sub-view based on the deleted tier
        return await _render_memory_subtab(view=tier)

    @app.post("/memory/update", dependencies=[Depends(auth)])
    async def update_memory(request: Request) -> HTMLResponse:
        """Edit a memory entry (#158). Returns refreshed memory partial for HTMX."""
        agent = agent_state.agent
        if not agent:
            raise HTTPException(503, "Agent not running")
        content_type = request.headers.get("content-type", "")
        if "x-www-form-urlencoded" in content_type:
            body = await request.form()
        else:
            body = await request.json()
        tier = str(body.get("tier", ""))
        if tier not in ("long-term", "short-term"):
            raise HTTPException(400, "Tier must be 'long-term' or 'short-term'")
        try:
            memory_id = int(cast(str, body.get("memory_id")))
        except TypeError, ValueError:
            raise HTTPException(400, "memory_id must be an integer")

        await agent.memory._ensure_schema()
        if tier == "long-term":
            rows = await agent.memory.update_long_term(
                memory_id,
                category=str(body.get("category", "fact")),
                subject=str(body.get("subject", "")),
                content=str(body.get("content", "")),
                scope=str(body.get("scope", "")),
            )
        else:
            # datetime-local sends "YYYY-MM-DDTHH:MM"; store SQLite's space form.
            expires = str(body.get("expires_at", "")).replace("T", " ")
            if len(expires) == 16:  # noqa: PLR2004 — no seconds → add them
                expires += ":00"
            rows = await agent.memory.update_short_term(
                memory_id,
                content=str(body.get("content", "")),
                scope=str(body.get("scope", "")),
                expires_at=expires,
            )
        if rows == 0:
            raise HTTPException(404, f"Memory {memory_id} not found in {tier}")
        # Return refreshed sub-view based on the updated tier
        return await _render_memory_subtab(view=tier)

    @app.get("/memory/embedding/status", dependencies=[Depends(auth)])
    async def embedding_status() -> dict:
        """Report embedding config + whether a local model is already on disk."""
        from core.embeddings import LOCAL_PROVIDERS

        config = await _resolved_config()
        emb = config.memory.embedding
        is_local = emb.provider in LOCAL_PROVIDERS
        model_ready: bool | None = None
        if is_local:
            cache = Path(emb.cache_dir)
            model_ready = cache.exists() and any(cache.rglob("*.onnx"))
        return {
            "enabled": emb.enabled,
            "provider": emb.provider,
            "model": emb.model,
            "local": is_local,
            "model_ready": model_ready,
            "cache_dir": emb.cache_dir,
        }

    @app.post("/memory/embedding/prefetch", dependencies=[Depends(auth)])
    async def embedding_prefetch() -> dict:
        """Download the local embedding model now (also done at Docker build)."""
        from core.embeddings import LOCAL_PROVIDERS, prefetch_local_model

        config = await _resolved_config()
        emb = config.memory.embedding
        if emb.provider not in LOCAL_PROVIDERS:
            raise HTTPException(400, "Prefetch only applies to the local embedding provider")
        try:
            dim = await asyncio.to_thread(prefetch_local_model, emb.model, emb.cache_dir)
        except Exception as exc:
            log.exception("Embedding model prefetch failed")
            raise HTTPException(500, f"Prefetch failed: {exc}") from exc
        return {"ok": True, "model": emb.model, "dimensions": dim, "cache_dir": emb.cache_dir}

    @app.post("/memory/embedding/test", dependencies=[Depends(auth)])
    async def embedding_test() -> dict:
        """Embed a few probe sentences and report dimension + a sanity cosine."""
        from core.embeddings import (
            LOCAL_PROVIDERS,
            EmbeddingClient,
            LocalEmbeddingClient,
            cosine_similarity,
        )

        config = await _resolved_config()
        emb = config.memory.embedding
        try:
            if emb.provider in LOCAL_PROVIDERS:
                client: object = LocalEmbeddingClient(model=emb.model, cache_dir=emb.cache_dir)
            else:
                cfg = config.agent
                api_key = emb.api_key or getattr(cfg, f"{emb.provider}_api_key", "")
                base_url = emb.base_url or getattr(cfg, f"{emb.provider}_base_url", "") or None
                if not api_key:
                    if not base_url:
                        raise HTTPException(
                            400, f"No API key configured for provider {emb.provider}"
                        )
                    # Keyless OpenAI-compatible endpoint (the sidecar default,
                    # #253) — same rule as AgentCore._build_embedder.
                    api_key = "none"
                client = EmbeddingClient(
                    provider=emb.provider,
                    api_key=api_key,
                    model=emb.model,
                    base_url=base_url,
                    dimensions=emb.dimensions,
                )
            probes = ["allergic to shellfish", "cannot eat prawns", "the weather is sunny today"]
            vecs = await client.embed(probes)  # type: ignore[attr-defined]
            if len(vecs) < 3 or not vecs[0]:
                raise HTTPException(500, "Embedding returned no vectors")
            return {
                "ok": True,
                "model": emb.model,
                "dimensions": len(vecs[0]),
                "similar_pair": round(cosine_similarity(vecs[0], vecs[1]), 3),
                "unrelated_pair": round(cosine_similarity(vecs[0], vecs[2]), 3),
            }
        except HTTPException:
            raise
        except Exception as exc:
            log.exception("Embedding test failed")
            raise HTTPException(500, f"Test failed: {exc}") from exc

    @app.post("/memory/consolidate", dependencies=[Depends(auth)])
    async def trigger_consolidation() -> HTMLResponse:
        agent = agent_state.agent
        if not agent:
            raise HTTPException(503, "Agent not running")
        result = await agent.memory.consolidate_and_cleanup(
            llm=agent._memory_llm(agent.config.memory.consolidation_provider),
            model=agent.config.memory.consolidation_model,
        )
        promoted = result.get("promoted_to_long_term", 0)
        expired = result.get("expired_deleted", 0)
        return HTMLResponse(
            f'<span class="alert-success">{promoted} promoted, {expired} expired deleted</span>'
        )

    # ── Logs API ───────────────────────────────────────────────────────

    @app.get("/logs", dependencies=[Depends(auth)])
    async def get_logs(lines: int = 100) -> dict:
        recent = list(_LOG_BUFFER)
        if lines < len(recent):
            recent = recent[-lines:]
        return {"count": len(recent), "lines": recent}

    # ── Agent status (JSON API) ──────────────────────────────────────

    @app.get("/agent/status", dependencies=[Depends(auth)])
    async def agent_status() -> dict:
        agent = agent_state.agent
        if not agent:
            return {
                "running": False,
                "status": agent_state.status,
                "channels": [],
                "scheduler_jobs": 0,
            }
        return {
            "running": True,
            "status": agent_state.status,
            "channels": list(agent.channels.keys()),
            "scheduler_jobs": len(agent.scheduler.scheduler.get_jobs()),
        }

    # NOTE: lifecycle POST endpoints (/agent/start, /agent/stop,
    # /agent/restart) are attached in core/main.py via
    # _attach_lifecycle_routes() so they can access _start_agent /
    # _stop_agent without circular imports.

    # ── Setup wizard ────────────────────────────────────────────────────

    @app.get("/setup/status")
    async def setup_status() -> dict:
        from core.config_store import SETUP_STEPS

        complete = await config_store.is_setup_complete()
        step = await config_store.get_setup_step()
        return {
            "complete": complete,
            "current_step": step,
            "steps": SETUP_STEPS,
        }

    @app.post("/setup/step")
    async def setup_save_step(request: Request) -> HTMLResponse:
        """Save config values for a setup step and advance. Returns the next step partial."""
        from core.config_store import SETUP_STEPS

        content_type = request.headers.get("content-type", "")

        if "application/x-www-form-urlencoded" in content_type:
            form_data = await request.form()
            step = str(form_data.get("step", ""))
            values = {}
            for key, val in form_data.items():
                if key.startswith("values[") and key.endswith("]"):
                    config_key = key[7:-1]
                    values[config_key] = str(val)
        else:
            body = await request.json()
            step = body.get("step", "")
            values = body.get("values", {})

        if values:
            # Same guard as the tabs: a wizard step re-submitted after migration
            # carries empty secret fields — don't let them clobber a ${vault:} ref.
            values = await _preserve_vault_refs(values)
            await config_store.set_many(values)
            log.info("Setup step %r: saved %d values", step, len(values))
            # Initialise the agent vault DEK from the admin password set in the
            # wizard (the plaintext is available here, before it is hashed at boot).
            if secret_store is not None and values.get("admin.api_key"):
                try:
                    await secret_store.ensure_wrapped_dek(values["admin.api_key"])
                except Exception:
                    log.exception("Failed to initialise agent vault DEK from wizard")

        if step not in SETUP_STEPS:
            raise HTTPException(400, f"Unknown step: {step}")
        await config_store.set_setup_step(step)

        ctx = await _wizard_step_context(step, config_store)
        return _render_wizard_step(step, SETUP_STEPS, ctx)

    @app.post("/setup/step/identity")
    async def setup_save_identity(request: Request) -> HTMLResponse:
        """Handle identity step form submission with default character seeding."""
        from core.config_store import SETUP_STEPS

        form_data = await request.form()
        agent_name = str(form_data.get("agent_name", "")).strip() or "Clio"
        owner_name = str(form_data.get("owner_name", "")).strip() or "User"
        timezone = str(form_data.get("timezone", "")).strip() or "UTC"

        values = {
            "agent.name": agent_name,
            "agent.owner_name": owner_name,
            "agent.timezone": timezone,
        }

        # Seed default character — identity + tone (personalia merged in, #98)
        today = datetime.now().strftime("%Y-%m-%d")
        values["agent.character"] = "\n".join(
            [
                "# Character",
                "",
                "## Tone",
                "",
                "- Be concise. Messages should be short and direct — no filler.",
                '- Be warm but not sycophantic. No "Great question!" or "Of course!". Just answer.',
                (
                    f"- When acting on {owner_name}'s behalf (emails, messages), match their "
                    "communication style."
                ),
                (
                    f"- When messaging {owner_name}'s contacts, always identify yourself unless "
                    "told otherwise."
                ),
                "",
                "## Decision-making",
                "",
                "- When unsure about an action, ask. When confident and pre-approved, just do it.",
                "- If multiple contacts match a name, present the options — never guess.",
                "- If a command fails, read the error and try to fix it before reporting back.",
                (
                    "- Prefer structured data (JSON output flags) over free-text parsing when "
                    "available."
                ),
                "",
                "## Language",
                "",
                "- Default to English.",
                "",
                "## Proactive behaviors",
                "",
                "When running scheduled tasks (morning briefing, email checks):",
                "- Be brief and scannable.",
                "- Only flag truly important items.",
                "- Group related information together.",
                "",
                "## Identity",
                "",
                f"- Name: {agent_name}",
                f"- Owner: {owner_name}",
                "- Role: Personal AI assistant",
                "",
                "## Capabilities",
                "",
                "- Conversational interaction via Telegram (text)",
                "- Can execute CLI commands via a whitelisted tool executor",
                "",
                "## Limitations",
                "",
                "- Cannot make phone calls",
                "- Cannot access websites or browse the internet",
                f"- Cannot access files on {owner_name}'s personal devices",
                (
                    f"- Always needs permission before sending messages or emails on {owner_name}'s"
                    " behalf"
                ),
                "",
                "## History",
                "",
                f"- {today}: Initial setup",
            ]
        )

        await config_store.set_many(values)
        log.info("Setup identity: saved %d values", len(values))

        next_step = "agent"
        await config_store.set_setup_step(next_step)
        ctx = await _wizard_step_context(next_step, config_store)
        return _render_wizard_step(next_step, SETUP_STEPS, ctx)

    @app.post("/setup/step/email")
    async def setup_save_email(request: Request) -> HTMLResponse:
        """Handle email step form submission."""
        from core.config_store import SETUP_STEPS

        form_data = await request.form()
        name = str(form_data.get("name", "")).strip()
        email_addr = str(form_data.get("email", "")).strip()
        display_name = str(form_data.get("display_name", "")).strip()
        imap_host = str(form_data.get("imap_host", "")).strip()
        imap_port = str(form_data.get("imap_port", "993")).strip() or "993"
        smtp_host = str(form_data.get("smtp_host", "")).strip()
        smtp_port = str(form_data.get("smtp_port", "465")).strip() or "465"
        login = str(form_data.get("login", "")).strip()
        password = str(form_data.get("password", "")).strip()

        values: dict[str, str] = {}
        if name and email_addr and imap_host and smtp_host:
            values["email.providers"] = json.dumps(
                [
                    {
                        "name": name,
                        "email": email_addr,
                        "display_name": display_name,
                        "imap_host": imap_host,
                        "imap_port": imap_port,
                        "smtp_host": smtp_host,
                        "smtp_port": smtp_port,
                        "login": login,
                        "password": password,
                    }
                ]
            )

        if values:
            await config_store.set_many(values)
            log.info("Setup email: saved %d values", len(values))

        next_step = "calendar"
        await config_store.set_setup_step(next_step)
        ctx = await _wizard_step_context(next_step, config_store)
        return _render_wizard_step(next_step, SETUP_STEPS, ctx)

    @app.post("/setup/step/calendar")
    async def setup_save_calendar(request: Request) -> HTMLResponse:
        """Handle calendar step form submission."""
        from core.config_store import SETUP_STEPS

        form_data = await request.form()
        cal_name = str(form_data.get("cal_name", "")).strip()
        cal_url = str(form_data.get("cal_url", "")).strip()
        cal_user = str(form_data.get("cal_username", "")).strip()
        cal_pass = str(form_data.get("cal_password", "")).strip()

        values = {}
        if cal_name and cal_url:
            values["calendar.providers"] = json.dumps(
                [{"name": cal_name, "url": cal_url, "username": cal_user, "password": cal_pass}]
            )

        if values:
            await config_store.set_many(values)
            log.info("Setup calendar: saved %d values", len(values))

        next_step = "search"
        await config_store.set_setup_step(next_step)
        ctx = await _wizard_step_context(next_step, config_store)
        return _render_wizard_step(next_step, SETUP_STEPS, ctx)

    @app.post("/setup/test-connection")
    async def test_connection(request: Request) -> dict:
        payload = await request.json()
        service = payload.get("service", "")

        if service == "anthropic":
            return await _test_anthropic(payload.get("api_key", ""))
        if service == "openai":
            model = (payload.get("model") or "").strip()
            if not model and await config_store.get("agent.llm_provider") == "openai":
                model = await config_store.get("agent.model")
            return await _test_openai(
                payload.get("api_key", ""),
                payload.get("base_url"),
                model=model or "gpt-4o-mini",
            )
        if service == "google":
            return await _test_openai(
                payload.get("api_key", ""),
                payload.get("base_url"),
                model="gemini-flash-latest",
                provider="google",
            )
        if service == "grok":
            return await _test_openai(
                payload.get("api_key", ""),
                payload.get("base_url"),
                model="grok-2-latest",
                provider="grok",
            )
        if service == "deepseek":
            return await _test_openai(
                payload.get("api_key", ""),
                payload.get("base_url"),
                model="deepseek-chat",
                provider="deepseek",
            )
        if service == "openrouter":
            return await _test_openai(
                payload.get("api_key", ""),
                payload.get("base_url") or "https://openrouter.ai/api/v1",
                model="openai/gpt-4o-mini",
                provider="openrouter",
            )
        if service == "telegram":
            return await _test_telegram(payload.get("bot_token", ""))
        if service == "tavily":
            return await _test_tavily(payload.get("api_key", ""))
        if service == "searxng":
            return await _test_searxng(payload.get("url", ""))
        return {"ok": False, "error": f"Unknown service: {service}"}

    @app.post("/setup/list-models")
    async def list_models(request: Request) -> dict:
        payload = await request.json()
        service = payload.get("service", "")
        api_key = payload.get("api_key", "")
        base_url = payload.get("base_url")

        if service == "anthropic":
            return await _list_models_anthropic(api_key)
        if service == "openai":
            return await _list_models_openai(api_key, base_url)
        if service == "google":
            return await _list_models_openai(api_key, base_url, strip_prefix="models/")
        if service in ("grok", "deepseek"):
            return await _list_models_openai(api_key, base_url)
        if service == "openrouter":
            return await _list_models_openai(api_key, base_url or "https://openrouter.ai/api/v1")
        return {"ok": False, "error": f"Unknown service: {service}"}

    @app.post("/setup/thinking-levels", dependencies=[Depends(auth)])
    async def thinking_levels(request: Request) -> dict:
        """Look up reasoning options for a configured provider and model."""
        payload = await request.json()
        service = payload.get("service", "")
        model = str(payload.get("model") or "").strip()
        if not isinstance(service, str) or service not in PROVIDERS:
            return {"ok": False, "error": "Unknown provider"}
        if not model:
            return {"ok": False, "error": "Enter a model id first"}

        # Keep saved credentials paired with the saved endpoint, including keys
        # that were moved into the infra vault. Explicit keys are used as a pair.
        api_key = payload.get("api_key")
        if api_key:
            base_url = payload.get("base_url")
        else:
            api_key = _resolve_secret_ref(await config_store.get(f"agent.{service}_api_key") or "")
            base_url = await config_store.get(f"agent.{service}_base_url")
        try:
            return await discover_options(service, api_key, base_url, model)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            message = "Could not load reasoning options from the provider"
            if status:
                message += f" (HTTP {status})"
            return {"ok": False, "error": message}

    # ── Secrets vault (issue #19, #35) ─────────────────────────────────
    # INFRA_VAULT_KEYS (core.secret_store) maps the single-value credential keys
    # to their vault names; migrate_config_to_infra_vault moves the plaintext.
    # Used by the wizard "import" step and the post-setup Secrets tab button
    # (provider blobs — email/calendar/contacts — are not auto-moved here).

    def _duration_fields(duration: str, until: str) -> tuple[str | None, int | None]:
        """Map a UI duration choice to (expires_at, max_uses)."""
        if duration == "once":
            return None, 1
        if duration == "until" and until.strip():
            return f"{until.strip()}T23:59:59+00:00", None
        return None, None

    async def _grant_agents(names: list[str], secret_name: str, grant: bool = True) -> None:
        agent_store = await _agent_store_from_config(config_store)
        for pname in names:
            pname = pname.strip()
            if not pname:
                continue
            p = await agent_store.get(pname)
            if not p:
                continue
            s = set(p.secrets)
            s.add(secret_name) if grant else s.discard(secret_name)
            p.secrets = sorted(s)
            await agent_store.upsert(p)

    async def _secrets_ctx() -> dict:
        from core.secret_store import INFRA_VAULT_KEYS

        agent_store = await _agent_store_from_config(config_store)
        agents = await agent_store.list_agents()
        meta = await secret_store.list_secret_meta()
        for m in meta:
            holders = [p.name for p in agents if m["name"] in p.secrets]
            m["holders"] = holders
            m["agents"] = "all" if m["shared"] else (", ".join(holders) if holders else "—")
        # Credential keys still holding a plaintext value (migratable to the vault).
        migratable = []
        for cfg_key in INFRA_VAULT_KEYS:
            val = await config_store.get(cfg_key)
            if val and not val.startswith("${"):
                migratable.append(cfg_key)
        return {
            "configured": True,
            "unsealed": secret_store.agent_unsealed(),
            "infra_available": secret_store.infra.available,
            "secrets": meta,
            "infra": await secret_store.list_infra_names(),
            "agents": [p.name for p in agents],
            "migratable": migratable,
        }

    def _no_vault_partial() -> HTMLResponse:
        return _render_partial("partials/secrets.html", configured=False)

    async def _vault_subtab(view: str) -> HTMLResponse:
        """Render a vault sub-tab content partial."""
        if secret_store is None:
            return _no_vault_partial()
        ctx = await _secrets_ctx()
        return _render_partial(f"partials/secrets_{view}.html", **ctx)

    @app.get("/partials/secrets", response_class=HTMLResponse, dependencies=[Depends(auth)])
    async def partial_secrets() -> HTMLResponse:
        """Vaults tab wrapper — Agents | Infra | Import sub-tabs.

        Thin shell; each sub-tab lazy-loads its own partial via htmx.
        """
        if secret_store is None:
            return _no_vault_partial()
        return _render_partial("partials/secrets.html", **(await _secrets_ctx()))

    @app.get("/partials/secrets/agents", response_class=HTMLResponse, dependencies=[Depends(auth)])
    async def partial_secrets_agents() -> HTMLResponse:
        """Vault Agents sub-tab content."""
        return await _vault_subtab("agents")

    @app.get("/partials/secrets/infra", response_class=HTMLResponse, dependencies=[Depends(auth)])
    async def partial_secrets_infra() -> HTMLResponse:
        """Vault Infra sub-tab content."""
        return await _vault_subtab("infra")

    @app.get("/partials/secrets/import", response_class=HTMLResponse, dependencies=[Depends(auth)])
    async def partial_secrets_import() -> HTMLResponse:
        """Vault Import sub-tab content."""
        return await _vault_subtab("import")

    @app.post("/admin/secrets/migrate", response_class=HTMLResponse, dependencies=[Depends(auth)])
    async def migrate_secrets() -> HTMLResponse:
        """Move any still-plaintext credentials onto the infra vault (issue #35).

        The non-destructive, post-setup counterpart of the wizard's import step:
        existing installs can collapse their scattered LLM/Telegram/Tavily/gh
        credentials into the vault without re-running setup. Idempotent.
        """
        if secret_store is None:
            return _no_vault_partial()
        from core.secret_store import migrate_config_to_infra_vault

        ctx = await _secrets_ctx()
        if not secret_store.infra.available:
            ctx["error"] = "No machine key configured (set HUMUX_MASTER_KEY or generate one)."
            return _render_partial("partials/secrets.html", **ctx)
        migrated = await migrate_config_to_infra_vault(config_store, secret_store)
        ctx = await _secrets_ctx()
        ctx["flash"] = (
            f"Migrated {len(migrated)} credential(s) into the vault."
            if migrated
            else "Nothing to migrate — all credentials already reference the vault."
        )
        return _render_partial("partials/secrets.html", **ctx)

    @app.post("/admin/secrets", response_class=HTMLResponse, dependencies=[Depends(auth)])
    async def add_secret(request: Request) -> HTMLResponse:
        if secret_store is None:
            return _no_vault_partial()
        form = await request.form()
        name = str(form.get("name", "")).strip()
        value = str(form.get("value", ""))
        from core.secret_store import valid_name

        if not valid_name(name):
            ctx = await _secrets_ctx()
            ctx["error"] = "Invalid name — use letters, digits, _ - : only."
            return _render_partial("partials/secrets.html", **ctx)
        if not secret_store.agent_unsealed():
            ctx = await _secrets_ctx()
            ctx["error"] = "Vault is locked — reload the page to unlock it with your password."
            return _render_partial("partials/secrets.html", **ctx)
        scope = str(form.get("scope", "this"))
        agents = str(form.get("agents", "")).replace("\n", ",").split(",")
        expires_at, max_uses = _duration_fields(
            str(form.get("duration", "forever")), str(form.get("until", ""))
        )
        await secret_store.set_secret(
            name,
            value,
            shared=(scope == "all"),
            description=str(form.get("description", "")),
            expires_at=expires_at,
            max_uses=max_uses,
        )
        if scope == "agents":
            await _grant_agents(agents, name)
        return _render_partial("partials/secrets.html", **(await _secrets_ctx()))

    @app.post("/admin/secrets/delete", response_class=HTMLResponse, dependencies=[Depends(auth)])
    async def delete_secret(request: Request) -> HTMLResponse:
        if secret_store is None:
            return _no_vault_partial()
        form = await request.form()
        name = str(form.get("name", "")).strip()
        if await secret_store.delete_secret(name):
            log.info("Agent secret %r deleted via admin", name)
        return _render_partial("partials/secrets.html", **(await _secrets_ctx()))

    @app.post("/admin/secrets/grant", response_class=HTMLResponse, dependencies=[Depends(auth)])
    async def grant_secret(request: Request) -> HTMLResponse:
        if secret_store is None:
            return _no_vault_partial()
        form = await request.form()
        name = str(form.get("name", "")).strip()
        agent = str(form.get("agent", "")).strip()
        grant = str(form.get("grant", "true")) == "true"
        await _grant_agents([agent], name, grant=grant)
        return _render_partial("partials/secrets.html", **(await _secrets_ctx()))

    @app.post("/admin/secrets/infra", response_class=HTMLResponse, dependencies=[Depends(auth)])
    async def add_infra_secret(request: Request) -> HTMLResponse:
        if secret_store is None:
            return _no_vault_partial()
        form = await request.form()
        name = str(form.get("name", "")).strip()
        from core.secret_store import valid_name

        if not secret_store.infra.available:
            ctx = await _secrets_ctx()
            ctx["error"] = "No machine key configured (set HUMUX_MASTER_KEY or generate one)."
            return _render_partial("partials/secrets.html", **ctx)
        if not valid_name(name):
            ctx = await _secrets_ctx()
            ctx["error"] = "Invalid infra secret name."
            return _render_partial("partials/secrets.html", **ctx)
        await secret_store.set_infra_secret(
            name, str(form.get("value", "")), str(form.get("description", ""))
        )
        return _render_partial("partials/secrets.html", **(await _secrets_ctx()))

    @app.post(
        "/admin/secrets/infra/delete", response_class=HTMLResponse, dependencies=[Depends(auth)]
    )
    async def delete_infra_secret(request: Request) -> HTMLResponse:
        if secret_store is None:
            return _no_vault_partial()
        form = await request.form()
        name = str(form.get("name", "")).strip()
        if await secret_store.delete_infra_secret(name):
            log.info("Infra secret %r deleted via admin", name)
        return _render_partial("partials/secrets.html", **(await _secrets_ctx()))

    # -- Secure-link credential fill flow --
    @app.get("/vault/request/{token}", dependencies=[Depends(auth)])
    async def vault_request_detail(token: str) -> dict:
        if secret_store is None:
            raise HTTPException(404, "Vault not configured")
        req = await secret_store.get_request(token)
        if not req:
            raise HTTPException(404, "Request not found or expired")
        return {
            "name": req["name"],
            "reason": req["reason"],
            "agent": req["agent"],
            "suggested_scope": req["suggested_scope"],
        }

    @app.get("/vault/fill/{token}", response_class=HTMLResponse)
    async def vault_fill_page(token: str) -> HTMLResponse:
        # The page shell is public; details + submit require admin auth (the
        # page fetches them with the stored bearer, like the rest of the UI).
        return _render("vault_fill.html", token=token)

    @app.post("/vault/fill/{token}", dependencies=[Depends(auth)])
    async def vault_fill_submit(token: str, request: Request) -> dict:
        if secret_store is None:
            raise HTTPException(404, "Vault not configured")
        req = await secret_store.get_request(token)
        if not req:
            raise HTTPException(404, "Request not found or expired")
        if not secret_store.agent_unsealed():
            return {"ok": False, "error": "Vault is locked."}
        form = await request.form()
        name = req["name"]
        # Structured if any login field beyond a bare value/password is present.
        fields = {
            k: str(form.get(k, ""))
            for k in ("username", "password", "url", "totp")
            if str(form.get(k, "")).strip()
        }
        bare = str(form.get("value", ""))
        value: str | dict
        if fields and not (len(fields) == 1 and "password" in fields and not bare):
            value = fields
        else:
            value = bare or fields.get("password", "")
        scope = str(form.get("scope", "this"))
        agents = str(form.get("agents", "")).replace("\n", ",").split(",")
        expires_at, max_uses = _duration_fields(
            str(form.get("duration", "forever")), str(form.get("until", ""))
        )
        # "This agent only" with no requesting agent (base agent) is incoherent —
        # it would orphan the secret (no owner, no grant, not shared → never resolvable).
        # Treat it as global so the agent that asked can actually use it.
        shared = scope == "all" or (scope == "this" and not req["agent"])
        await secret_store.set_secret(
            name,
            value,
            shared=shared,
            owner=f"agent:{req['agent']}" if req["agent"] else "",
            description=req["reason"][:200],
            expires_at=expires_at,
            max_uses=max_uses,
        )
        if scope == "agents":
            await _grant_agents(agents, name)
        elif scope == "this" and req["agent"]:
            await _grant_agents([req["agent"]], name)
        await secret_store.resolve_request(token)
        return {"ok": True, "name": name}

    # -- Bitwarden import --
    @app.post(
        "/admin/secrets/import/parse", response_class=HTMLResponse, dependencies=[Depends(auth)]
    )
    async def import_parse(request: Request) -> HTMLResponse:
        if secret_store is None:
            return _no_vault_partial()
        from core.secret_store import parse_bitwarden_export

        form = await request.form()
        upload = form.get("file")
        try:
            raw = await upload.read() if hasattr(upload, "read") else str(upload).encode()
            data = json.loads(raw)
            items = parse_bitwarden_export(data)
        except Exception as exc:
            ctx = await _secrets_ctx()
            ctx["error"] = f"Could not parse export: {exc}"
            return _render_partial("partials/secrets.html", **ctx)
        agent_store = await _agent_store_from_config(config_store)
        return _render_partial(
            "partials/secrets_import.html",
            items=items,
            agents=[p.name for p in await agent_store.list_agents()],
        )

    @app.post(
        "/admin/secrets/import/commit", response_class=HTMLResponse, dependencies=[Depends(auth)]
    )
    async def import_commit(request: Request) -> HTMLResponse:
        if secret_store is None:
            return _no_vault_partial()
        if not secret_store.agent_unsealed():
            ctx = await _secrets_ctx()
            ctx["error"] = "Vault is locked."
            return _render_partial("partials/secrets.html", **ctx)
        form = await request.form()
        selected = form.getlist("selected")
        scope = str(form.get("scope", "this"))
        agents = str(form.get("agents", "")).replace("\n", ",").split(",")
        count = 0
        for name in selected:
            value = {
                "username": str(form.get(f"username__{name}", "")),
                "password": str(form.get(f"password__{name}", "")),
                "url": str(form.get(f"url__{name}", "")),
                "totp": str(form.get(f"totp__{name}", "")),
            }
            value = {k: v for k, v in value.items() if v}
            if not value:
                continue
            store_val = value if len(value) > 1 else next(iter(value.values()))
            await secret_store.set_secret(name, store_val, shared=(scope == "all"))
            if scope == "agents":
                await _grant_agents(agents, name)
            count += 1
        ctx = await _secrets_ctx()
        ctx["flash"] = f"Imported {count} secret(s)."
        return _render_partial("partials/secrets.html", **ctx)

    # -- Wizard: master key + import-from-.env --
    @app.post("/setup/step/secrets")
    async def setup_save_secrets(request: Request) -> HTMLResponse:
        from core.config_store import SETUP_STEPS
        from core.vault import generate_and_save_machine_key

        # Wizard-only endpoint: refuse once setup is complete so it can't be used
        # post-setup to (re)generate a machine key or migrate config.
        if await config_store.is_setup_complete():
            raise HTTPException(403, "Setup already complete")

        form = await request.form()
        action = str(form.get("action", ""))
        if action == "generate" and secret_store is not None:
            key = generate_and_save_machine_key()
            secret_store.infra = type(secret_store.infra)(key)  # reload infra vault
        elif action == "import" and secret_store is not None:
            from core.secret_store import migrate_config_to_infra_vault

            await migrate_config_to_infra_vault(config_store, secret_store)
        ctx = await _wizard_step_context("secrets", config_store)
        return _render_wizard_step("secrets", SETUP_STEPS, ctx)

    return app, auth


async def _skills_store_from_config(config_store: ConfigStore) -> SkillsStore:
    from core.skills import SkillsStore

    skills_db_path = await config_store.get("agent.skills_db_path") or "data/skills.db"
    skills_dir = await config_store.get("agent.skills_dir") or "skills/"
    installed_dir = await config_store.get("agent.skills_installed_dir") or "data/skills"
    return SkillsStore(db_path=skills_db_path, seed_dir=skills_dir, installed_dir=installed_dir)


async def _agent_store_from_config(config_store: ConfigStore):
    from core.agents import AgentStore, default_agent_from_values

    db_path = await config_store.get("agent.agents_db_path") or "data/agents.db"
    seed_dir = await config_store.get("agent.agents_dir") or "agents/"
    # Seed the base ``default`` agent from config if absent (shared DB with the
    # running agent) so the admin UI always shows it, even before first boot.
    default_identity = default_agent_from_values(
        character=await config_store.get("agent.character") or "",
        agent_name=await config_store.get("agent.name") or "",
        email_accounts=await config_store.get("agent.email_accounts") or "",
        calendar_accounts=await config_store.get("agent.calendar_accounts") or "",
        contacts_accounts=await config_store.get("agent.contacts_accounts") or "",
    )
    return AgentStore(db_path=db_path, seed_dir=seed_dir, default_identity=default_identity)


async def _history_from_config(config_store: ConfigStore) -> ConversationHistory:
    from core.history import ConversationHistory

    db_path = await config_store.get("history.db_path") or "data/history.db"
    return ConversationHistory(db_path=db_path)


# Config keys the running agent only reads at startup, so a change to them via
# PATCH /config takes effect only after an agent restart. Everything else is
# hot-applied in patch_config (agent.config swap + llm/memory/search/voice
# rebuild).  Channels are saved through their own routes (always restart-bound)
# and handled client-side, so they are not listed here.
_RESTART_BOUND_KEYS = {"history.max_turns"}


def _restart_bound_keys(values: dict) -> set[str]:
    """The subset of ``values`` the running agent reads only at startup.

    ``voice.*`` used to be here; PATCH /config now rebuilds the pipeline in the
    background instead (#326), so only the history window is left.
    """
    return {key for key in values if key in _RESTART_BOUND_KEYS}


def _config_requires_restart(values: dict) -> bool:
    """True if any saved key needs a restart to take effect."""
    return bool(_restart_bound_keys(values))


# Function-tools that an agent may scope. The vault tools and ``recall_memory``/
# ``remember`` are intentionally excluded — always available (memory is injected
# for every agent, scope-filtered). Kept here (not imported from core.agent)
# to avoid pulling the agent's heavy import graph into the admin app.
GATEABLE_TOOLS = [
    "bash",
    "send_email",
    "reply_email",
    "send_message",
    "set_reaction",
    "create_calendar_event",
    "search_contacts",
    "create_contact",
    "web_search",
    "deep_research",
    "manage_jobs",
    "spawn_subagent",
    "spawn_subagents",
    "generate_image",
    "read",
    "write",
    "edit",
]

_WORKSPACE_TOOLS = (
    "read",
    "write",
    "edit",
)

# One-line blurbs for the per-agent Tool scope UI (#135), so each checkbox says
# what it does. Keyed by the gateable tool name; unlisted tools show no blurb.
TOOL_DESCRIPTIONS = {
    "bash": "Run shell commands on the host (guarded; risky ones ask first).",
    "send_email": "Compose and send email from a bound account.",
    "reply_email": "Reply within an existing email thread.",
    "send_message": "Send a chat message to a Telegram/WhatsApp conversation.",
    "set_reaction": "React to a message with an emoji.",
    "create_calendar_event": "Create events on a bound calendar.",
    "search_contacts": "Look up people in a bound address book.",
    "create_contact": "Add a contact to a bound address book.",
    "web_search": "Search the web (needs the Web search tool enabled).",
    "deep_research": "Multi-step web research with a synthesized, cited report.",
    "manage_jobs": "Schedule, list and cancel the agent's own jobs.",
    "spawn_subagent": "Delegate a scoped subtask to a child agent.",
    "spawn_subagents": "Fan out several subtasks to parallel subagents.",
    "generate_image": "Generate images and send them as photos.",
    "read": "Read a file inside the workspace.",
    "write": "Create or overwrite a file inside the workspace.",
    "edit": "Edit a file inside the workspace (multi-edit).",
}


def gateable_tools_for(
    subagents_enabled: bool = True,
    imagegen_enabled: bool = True,
    workspace_enabled: bool = True,
) -> list[str]:
    """GATEABLE_TOOLS minus tools whose feature is globally disabled."""
    out = list(GATEABLE_TOOLS)
    if not subagents_enabled:
        out = [t for t in out if t not in ("spawn_subagent", "spawn_subagents")]
    if not imagegen_enabled:
        out = [t for t in out if t != "generate_image"]
    if not workspace_enabled:
        out = [t for t in out if t not in _WORKSPACE_TOOLS]
    return out


# ---------------------------------------------------------------------------
# Connection test helpers
# ---------------------------------------------------------------------------


async def _test_anthropic(api_key: str) -> dict:
    if not api_key:
        return {"ok": False, "error": "API key is empty"}
    try:
        from anthropic import AsyncAnthropic

        client = AsyncAnthropic(api_key=api_key)
        response = await client.messages.create(
            model="claude-haiku-4-5",
            max_tokens=16,
            messages=[{"role": "user", "content": "Say 'ok'"}],
        )
        text = ""
        for block in response.content:
            text = getattr(block, "text", "")
            if text:
                break
        return {"ok": True, "response": text}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


async def _test_openai(
    api_key: str, base_url: str | None, *, model: str, provider: str = "openai"
) -> dict:
    if not api_key:
        return {"ok": False, "error": "API key is empty"}
    try:
        client = LLMClient(provider, api_key, base_url)
        text = await client.generate_text(
            model=model, prompt="Say 'ok'", max_tokens=128 if provider == "openai" else 16
        )
        return {"ok": True, "response": text}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


async def _list_models_anthropic(api_key: str) -> dict:
    if not api_key:
        return {"ok": False, "error": "API key is empty"}
    try:
        from anthropic import AsyncAnthropic

        client = AsyncAnthropic(api_key=api_key)
        ids: list[str] = []
        async for model in client.models.list(limit=1000):
            mid = getattr(model, "id", "")
            if mid:
                ids.append(mid)
        return {"ok": True, "models": ids}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


async def _list_models_openai(
    api_key: str, base_url: str | None, strip_prefix: str | None = None
) -> dict:
    if not api_key:
        return {"ok": False, "error": "API key is empty"}
    try:
        import importlib

        module = importlib.import_module("openai")
        client_class = cast(Any, getattr(module, "AsyncOpenAI"))
        client = cast(Any, client_class)(api_key=api_key, base_url=base_url or None)
        resp = await client.models.list()
        ids = []
        for model in resp.data:
            mid = getattr(model, "id", "")
            if strip_prefix and mid.startswith(strip_prefix):
                mid = mid[len(strip_prefix) :]
            if mid:
                ids.append(mid)
        ids.sort()
        return {"ok": True, "models": ids}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


async def _list_models_typesafe(api_key: str) -> dict:
    if not api_key or api_key.startswith("${"):
        return {"ok": False, "error": "TypeSafe API key is missing"}
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.get(
                "https://api.typesafe.ai/v1/models", headers={"Authorization": f"Bearer {api_key}"}
            )
            response.raise_for_status()
            body = response.json()
    except httpx.HTTPStatusError as exc:
        return {"ok": False, "error": f"TypeSafe returned HTTP {exc.response.status_code}"}
    except httpx.RequestError:
        return {"ok": False, "error": "Could not connect to TypeSafe"}
    except ValueError:
        return {"ok": False, "error": "TypeSafe returned an invalid model list"}
    models = body.get("models") if isinstance(body, dict) else None
    if not isinstance(models, list):
        return {"ok": False, "error": "TypeSafe returned an invalid model list"}
    return {
        "ok": True,
        "models": [
            model["name"]
            for model in models
            if isinstance(model, dict) and isinstance(model.get("name"), str) and model["name"]
        ],
    }


async def _test_telegram(bot_token: str) -> dict:
    if not bot_token:
        return {"ok": False, "error": "Bot token is empty"}
    try:
        import httpx

        async with httpx.AsyncClient() as client:
            resp = await client.get(f"https://api.telegram.org/bot{bot_token}/getMe")
            data = resp.json()
            if data.get("ok"):
                bot_info = data["result"]
                return {
                    "ok": True,
                    "bot_name": bot_info.get("first_name", ""),
                    "bot_username": bot_info.get("username", ""),
                }
            return {"ok": False, "error": data.get("description", "Unknown error")}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


async def _test_tavily(api_key: str) -> dict:
    if not api_key:
        return {"ok": False, "error": "API key is empty"}
    try:
        import asyncio

        from tavily import TavilyClient

        client = TavilyClient(api_key=api_key)
        result = await asyncio.to_thread(client.search, query="test", max_results=1)
        return {"ok": True, "results": len(result.get("results", []))}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


async def _test_searxng(url: str) -> dict:
    if not url.strip():
        return {"ok": False, "error": "Instance URL is empty"}
    try:
        import httpx

        base = url.strip().rstrip("/")
        async with httpx.AsyncClient(timeout=httpx.Timeout(15.0)) as client:
            resp = await client.get(
                f"{base}/search",
                params={"q": "test", "format": "json"},
            )
            resp.raise_for_status()
            data = resp.json()
        return {"ok": True, "results": len(data.get("results", []))}
    except Exception as exc:
        # A 403/JSON error usually means the instance hasn't enabled the JSON format.
        return {"ok": False, "error": f"{exc} (is JSON format enabled in settings.yml?)"}
