"""LLM client abstraction for multiple providers."""

from __future__ import annotations

import asyncio
import contextvars
import importlib
import json
import logging
import random
import re
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, cast
from urllib.parse import urlsplit

from anthropic import APIError as AnthropicAPIError
from anthropic import AsyncAnthropic

from core import metrics
from core.pricing import usd_amount
from core.reasoning import DEFAULT_BASE_URLS, normalize_setting, reasoning_kwargs

log = logging.getLogger(__name__)

# Typed API errors from both provider SDKs (auth, 4xx, 5xx, timeout…), caught at
# the turn boundary so a failed model call reaches the user instead of dying in
# the channel layer (#317). openai is imported lazily, like the client itself, so
# an anthropic-only install still loads this module.
try:
    from openai import APIError as _OpenAIAPIError
    from openai import BadRequestError as _OpenAIBadRequestError
except ImportError:  # pragma: no cover - openai is declared in pyproject
    _OPENAI_BAD_REQUEST_ERRORS: tuple[type[Exception], ...] = ()
    PROVIDER_API_ERRORS: tuple[type[Exception], ...] = (AnthropicAPIError,)
else:
    _OPENAI_BAD_REQUEST_ERRORS = (_OpenAIBadRequestError,)
    PROVIDER_API_ERRORS = (AnthropicAPIError, _OpenAIAPIError)

# Dedicated logger for model chain-of-thought. Silent by default (WARNING);
# the CLI bumps it to INFO to stream reasoning live without spamming server logs.
reasoning_log = logging.getLogger("core.llm.reasoning")
reasoning_log.setLevel(logging.WARNING)

# ── Inference-payload capture (admin Inspect tab, #99) ─────────────────────
# Last full request sent to the model, per conversation context — the exact
# system prompt + history window + tool defs that ran. The bounded in-memory
# capture serves live turns. Subagent contexts also provide a durable writer.
# Context key = (channel, user_id, chat_id, run_id) — the ConversationHistory
# triple plus a subagent run id ("" for a main turn), so a fan-out of children
# is inspectable per run instead of clobbering the parent's slot.
_capture_ctx: contextvars.ContextVar = contextvars.ContextVar("humux_llm_capture_ctx", default=None)
_capture_writer: contextvars.ContextVar[Callable[[dict[str, Any]], Awaitable[None]] | None] = (
    contextvars.ContextVar("humux_llm_capture_writer", default=None)
)
# The agent slug whose turn is running, so token usage can be attributed per
# agent for the dashboard (#199 flw). Empty = unknown (subagents/system tasks).
_usage_agent: contextvars.ContextVar = contextvars.ContextVar("humux_llm_usage_agent", default="")
_LAST_SENT: OrderedDict[tuple[str, str, str, str], dict[str, Any]] = OrderedDict()
_CAPTURE_CAP = 100  # ponytail: LRU cap; bump if you watch >100 live chats


def set_capture_context(
    ctx: tuple[str, str, str, str] | None,
    *,
    persist: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
) -> Any:
    """Bind the conversation context that generate() should record under.

    Pass ``None`` to suppress capture entirely. Returns a token for
    :func:`reset_capture_context`."""
    return _capture_ctx.set(ctx), _capture_writer.set(persist)


def reset_capture_context(token: Any) -> None:
    ctx_token, writer_token = token
    _capture_ctx.reset(ctx_token)
    _capture_writer.reset(writer_token)


def set_usage_agent(name: str) -> Any:
    """Bind the agent slug that token usage this turn is attributed to (#199 flw).
    Returns a token for :func:`reset_usage_agent`."""
    return _usage_agent.set(name or "")


def reset_usage_agent(token: Any) -> None:
    _usage_agent.reset(token)


def record_sent_payload(ctx: tuple[str, str, str, str] | None, payload: dict[str, Any]) -> None:
    """Store ``payload`` as the last-sent request for ``ctx`` (no-op if None)."""
    if ctx is None:
        return
    _LAST_SENT[ctx] = payload
    _LAST_SENT.move_to_end(ctx)
    while len(_LAST_SENT) > _CAPTURE_CAP:
        _LAST_SENT.popitem(last=False)


def get_sent_payload(ctx: tuple[str, str, str, str]) -> dict[str, Any] | None:
    return _LAST_SENT.get(ctx)


async def _persist_sent_payload(payload: dict[str, Any]) -> None:
    persist = _capture_writer.get()
    if persist is not None:
        try:
            await persist(payload)
        except Exception:
            log.exception("Failed to persist inference payload for %s", _capture_ctx.get())


def list_captured() -> list[tuple[str, str, str, str]]:
    """Keys of the in-memory payload cache, newest first."""
    return list(reversed(_LAST_SENT.keys()))


def clear_captured() -> None:
    """Drop all captured payloads (used by tests)."""
    _LAST_SENT.clear()


# Transport-level resilience (#fan-out): concurrent subagents hitting one
# provider will surface 429s/5xxs that today's serial calls never did. A short
# jittered retry on the SDK call itself; deliberately NOT an automatic re-run of
# a failed subagent (that would double spend invisibly — the model can retry a
# failed child from the fan-out result instead).
_RETRY_STATUSES = {429, 500, 502, 503, 504, 529}
_RETRY_ATTEMPTS = 3


async def _call_with_retries(fn):
    """Await ``fn()`` retrying transient provider errors with jittered backoff.

    Both SDKs raise typed errors carrying ``status_code``; anything else (auth,
    bad request, timeout) propagates immediately.
    """
    for attempt in range(_RETRY_ATTEMPTS):
        try:
            return await fn()
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status not in _RETRY_STATUSES or attempt >= _RETRY_ATTEMPTS - 1:
                raise
            delay = (2**attempt) * 0.5 * (1 + random.random())
            logging.getLogger(__name__).warning(
                "LLM call failed with %s; retrying in %.1fs (%d/%d)",
                status,
                delay,
                attempt + 1,
                _RETRY_ATTEMPTS,
            )
            await asyncio.sleep(delay)


# Models with the same ID can sit behind different OpenAI-compatible servers.
_OPENAI_TOKEN_PARAMETERS: OrderedDict[tuple[str, str], str] = OrderedDict()
_OPENAI_TOKEN_PARAMETER_CACHE_CAP = 256
_OPENAI_API_HOSTS = {"api.openai.com", "us.api.openai.com", "eu.api.openai.com"}
_OPENROUTER_API_HOSTS = {"openrouter.ai", "us.openrouter.ai", "eu.openrouter.ai"}
_PRICING_HOSTS = {provider: {urlsplit(url).hostname} for provider, url in DEFAULT_BASE_URLS.items()}
_PRICING_HOSTS.update(
    openai=_OPENAI_API_HOSTS, openrouter=_OPENROUTER_API_HOSTS, anthropic={"api.anthropic.com"}
)
_OPENAI_RESPONSES_MODELS = re.compile(r"gpt-6\.2-(?:sol|astra)(?:-\d{4}-\d{2}-\d{2})?")
_RESPONSES_ITEMS = "_openai_response_items"


def _token_parameter_rejected(exc: Any, parameter: str) -> bool:
    if exc.param is not None and exc.param != parameter:
        return False
    message = exc.message.lower()
    if exc.code in {"unsupported_parameter", "unknown_parameter", "unrecognized_parameter"}:
        return exc.param == parameter or parameter in message
    return parameter in message and any(
        phrase in message
        for phrase in (
            "unsupported parameter",
            "unknown parameter",
            "unrecognized parameter",
            "not supported",
            "unexpected keyword argument",
        )
    )


_ANTHROPIC_MODEL_ALIASES = {
    "claude-4-5-haiku": "claude-haiku-4-5",
}

# Vision-capable model heuristic — single source of truth for "can this model
# read images natively". Mirrored client-side by modelSupportsVision() in the
# admin UI (api/templates/base.html + wizard/llm.html); keep the two in sync.
# ponytail: substring heuristic, extend as model ids change. The fallback only
# engages when this returns False, so a wrong "True" just means no captioning.
_VISION_TEXT_ONLY = ("deepseek",)  # families with no image input
_VISION_CAPABLE_PATTERNS = (
    "claude",
    "gpt-4o",
    "gpt-4.1",
    "gpt-5",
    "gpt-6.2-",
    "o1",
    "o3",
    "o4",
    "gemini",
    "grok-4",
    "grok-2-vision",
    "vision",
    "llava",
    "pixtral",
)


def model_supports_vision(provider: str, model: str) -> bool:
    """True when (provider, model) accepts image input natively."""
    mid = (model or "").lower()
    if not mid:
        return False
    if any(p in mid for p in _VISION_TEXT_ONLY):
        return False
    # Anthropic and Google line-ups have no text-only chat models, so trust the
    # provider even for an unrecognized id; others fall back to name patterns.
    if _normalize_provider(provider) in ("anthropic", "google"):
        return True
    return any(p in mid for p in _VISION_CAPABLE_PATTERNS)


@dataclass
class LLMToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[LLMToolCall]
    reasoning: str = ""  # model chain-of-thought, when the provider exposes it
    raw: object | None = None
    # Token usage for the request, when the provider reports it. Keys:
    # input_tokens, output_tokens, cache_read_input_tokens,
    # cache_creation_input_tokens, context_tokens (= full prompt size).
    usage: dict[str, int] | None = None
    # True when the provider stopped at the output-token limit (Anthropic
    # stop_reason == "max_tokens" / OpenAI "length" or "max_output_tokens").
    # The agent loop surfaces this instead of running a half-built tool call.
    truncated: bool = False


def _anthropic_usage(response: Any) -> dict[str, int] | None:
    u = getattr(response, "usage", None)
    if u is None:
        return None
    inp = getattr(u, "input_tokens", 0) or 0
    out = getattr(u, "output_tokens", 0) or 0
    cache_read = getattr(u, "cache_read_input_tokens", 0) or 0
    cache_creation = getattr(u, "cache_creation_input_tokens", 0) or 0
    # The true context size is the uncached input plus everything served
    # from / written to the cache this request.
    return {
        "input_tokens": inp,
        "output_tokens": out,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_creation,
        "context_tokens": inp + cache_read + cache_creation,
    }


def _openai_usage(response: Any) -> dict[str, int] | None:
    u = getattr(response, "usage", None)
    if u is None:
        return None
    prompt = getattr(u, "prompt_tokens", 0) or 0
    completion = getattr(u, "completion_tokens", 0) or 0
    details = getattr(u, "prompt_tokens_details", None)
    cache_hit = getattr(u, "prompt_cache_hit_tokens", None)
    if cache_hit is None:
        cache_hit = getattr(details, "cached_tokens", 0) or 0
    return {
        "input_tokens": prompt,
        "output_tokens": completion,
        "cache_read_input_tokens": cache_hit,
        "cache_creation_input_tokens": getattr(details, "cache_write_tokens", 0) or 0,
        "context_tokens": prompt,
    }


def _responses_usage(response: Any) -> dict[str, int] | None:
    usage = response.usage
    if usage is None:
        return None
    details = usage.input_tokens_details
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cache_read_input_tokens": getattr(details, "cached_tokens", 0) or 0,
        "cache_creation_input_tokens": getattr(details, "cache_write_tokens", 0) or 0,
        "context_tokens": usage.input_tokens,
    }


def _openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted = []
    for tool in tools:
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": tool.get("name", ""),
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema", {}),
                },
            }
        )
    return converted


def _openai_tool_arguments(arguments: str) -> dict[str, Any]:
    try:
        parsed = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _responses_message(role: str, parts: list[dict[str, Any]]) -> dict[str, Any]:
    # Stored Anthropic assistant text becomes a plain assistant message.
    if role == "assistant":
        return {"role": role, "content": "\n\n".join(p["text"] for p in parts if "text" in p)}
    return {"role": role, "content": parts}


def _responses_input(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate stored messages and replay native output in its original order."""
    items: list[dict[str, Any]] = []
    if system:
        items.append({"role": "developer", "content": system})
    for message in messages:
        if output := message.get(_RESPONSES_ITEMS):
            items.extend(output)
            continue
        role = message["role"]
        content = message.get("content")
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message["tool_call_id"],
                    "output": content or "",
                }
            )
            continue

        if isinstance(content, list):
            parts: list[dict[str, Any]] = []
            for block in content:
                kind = block.get("type")
                if kind == "text":
                    parts.append({"type": "input_text", "text": block["text"]})
                elif kind in ("image_url", "image"):
                    if kind == "image_url":
                        image = block["image_url"]
                        url, detail = image["url"], image.get("detail", "auto")
                    else:
                        source = block["source"]
                        url = f"data:{source['media_type']};base64,{source['data']}"
                        detail = "auto"
                    parts.append({"type": "input_image", "image_url": url, "detail": detail})
                elif kind in ("tool_use", "tool_result"):
                    # Anthropic sessions can have tool results interleaved with user text.
                    if parts:
                        items.append(_responses_message(role, parts))
                        parts = []
                    if kind == "tool_use":
                        items.append(
                            {
                                "type": "function_call",
                                "call_id": block["id"],
                                "name": block["name"],
                                "arguments": json.dumps(block["input"]),
                            }
                        )
                    else:
                        items.append(
                            {
                                "type": "function_call_output",
                                "call_id": block["tool_use_id"],
                                "output": block["content"],
                            }
                        )
            if parts:
                items.append(_responses_message(role, parts))
        elif content:
            items.append({"role": role, "content": content})
        for call in message.get("tool_calls") or []:
            items.append(
                {
                    "type": "function_call",
                    "call_id": call["id"],
                    **call["function"],
                }
            )
    return items


def _as_content_blocks(content: Any) -> list[dict[str, Any]]:
    """Normalise a message ``content`` to a list of content-part blocks."""
    if isinstance(content, list):
        return content
    return [{"type": "text", "text": content if isinstance(content, str) else str(content)}]


def _coalesce_user_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge consecutive same-role messages so the array alternates user/assistant.

    Group multi-agent rooms (#30) record every message they see — including ones
    the bot stays silent on — so the replayed history can hold several user turns
    in a row before the bot's reply. Multi-message replies (#202) likewise store
    one assistant row per delivered bubble, so a turn can leave several plain-text
    assistant rows in a row. Anthropic requires strict user/assistant alternation,
    so this normalises the array right before the API call instead of making every
    caller track it.

    User runs merge whether string or multimodal (string → blank-line join, else
    concatenated content-part blocks). Assistant runs merge only when BOTH sides
    are plain strings (the shape multi-message history produces); an assistant turn
    carrying content blocks (tool_use) is left untouched — those never appear
    back-to-back, and merging them would corrupt the tool_use/tool_result pairing.
    """
    out: list[dict[str, Any]] = []
    for msg in messages:
        prev = out[-1] if out else None
        role = msg.get("role")
        if prev and prev.get("role") == role == "user":
            pc, cc = prev.get("content"), msg.get("content")
            if isinstance(pc, str) and isinstance(cc, str):
                merged: Any = f"{pc}\n\n{cc}"
            else:
                merged = _as_content_blocks(pc) + _as_content_blocks(cc)
            out[-1] = {**prev, "content": merged}
        elif (
            prev
            and prev.get("role") == role == "assistant"
            and isinstance(prev.get("content"), str)
            and isinstance(msg.get("content"), str)
            and _RESPONSES_ITEMS not in prev
            and _RESPONSES_ITEMS not in msg
        ):
            out[-1] = {**prev, "content": f"{prev['content']}\n\n{msg['content']}"}
        else:
            out.append(dict(msg))
    return out


def _normalize_provider(provider: str) -> str:
    value = (provider or "").strip().lower()
    return value or "anthropic"


def _normalize_model(provider: str, model: str) -> str:
    value = (model or "").strip()
    if provider == "anthropic":
        return _ANTHROPIC_MODEL_ALIASES.get(value, value)
    return value


class LLMClient:
    def __init__(
        self,
        provider: str,
        api_key: str,
        base_url: str | None = None,
        thinking_level: str = "",
    ):
        self.provider = _normalize_provider(provider)
        self.thinking_level = normalize_setting(thinking_level) or ""
        self.base_url = base_url
        # Sampling temperature (#12). None = use the provider default. Set by the
        # caller on the main agent client; applied via _sampling_kwargs().
        self.temperature: float | None = None
        self._client: Any
        if self.provider == "anthropic":
            self._client = AsyncAnthropic(api_key=api_key, timeout=60)
            self.base_url = str(self._client.base_url)
        else:
            resolved_base = base_url or (
                DEFAULT_BASE_URLS.get(self.provider) if self.provider != "openai" else None
            )
            try:
                module = importlib.import_module("openai")
                client_class = cast(Any, getattr(module, "AsyncOpenAI"))
            except Exception as exc:
                raise RuntimeError("openai package is required for this provider") from exc
            client_kwargs: dict[str, Any] = {
                "api_key": api_key,
                "base_url": resolved_base or None,
                "timeout": 60,
            }
            self._client = cast(Any, client_class)(**client_kwargs)  # type: ignore[call-arg]
            self.base_url = str(self._client.base_url)

    async def _record_usage(self, model: str, response: Any, usage: dict[str, int] | None) -> None:
        if usage is None:
            return
        host = urlsplit(self.base_url or "").hostname
        provider = self.provider
        # Older configurations could connect to OpenRouter as "OpenAI compatible".
        if host in _OPENROUTER_API_HOSTS:
            provider = "openrouter"
        native = host in _PRICING_HOSTS.get(provider, ())
        pricing_model = ""
        if native:
            actual_model = getattr(response, "model", None)
            pricing_model = model
            if isinstance(actual_model, str) and actual_model:
                pricing_model = actual_model
        cost = None
        if provider == "openrouter" and native:
            cost = usd_amount(getattr(response.usage, "cost", None))
            if cost is not None and getattr(response.usage, "is_byok", False) is True:
                details = getattr(response.usage, "cost_details", None)
                if isinstance(details, dict):
                    cost += usd_amount(details.get("upstream_inference_cost")) or 0.0

        uncached = usage["input_tokens"]
        cache_read = usage["cache_read_input_tokens"]
        cache_write = usage["cache_creation_input_tokens"]
        if self.provider != "anthropic":
            uncached = max(0, uncached - cache_read - cache_write)
        await metrics.record_usage(
            provider=provider,
            model=model,
            input_tokens=uncached,
            output_tokens=usage["output_tokens"],
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=cache_write,
            agent=_usage_agent.get(),
            cost_usd=cost,
            pricing_model=pricing_model,
        )

    def _uses_openai_responses(self, model: str) -> bool:
        # OpenAI's GPT-6.2 models require Responses for function calling.
        # OpenAI-compatible servers can serve the same model IDs via Chat Completions.
        return (
            self.provider == "openai"
            and urlsplit(self.base_url or DEFAULT_BASE_URLS["openai"]).hostname in _OPENAI_API_HOSTS
            and _OPENAI_RESPONSES_MODELS.fullmatch(model) is not None
        )

    def _token_limit_kwargs(self, max_tokens: int) -> dict[str, int]:
        parameter = "max_completion_tokens" if self.provider == "openai" else "max_tokens"
        return {parameter: max_tokens}

    async def _create_chat_completion(self, *, model: str, max_tokens: int, **kwargs: Any) -> Any:
        create = self._client.chat.completions.create
        limits = self._token_limit_kwargs(max_tokens)
        if self.provider != "openai":
            return await create(model=model, **limits, **kwargs)

        cache_key = (self.base_url, model)
        parameter = _OPENAI_TOKEN_PARAMETERS.get(cache_key, next(iter(limits)))
        try:
            return await create(model=model, **{parameter: max_tokens}, **kwargs)
        except _OPENAI_BAD_REQUEST_ERRORS as exc:
            if not _token_parameter_rejected(exc, parameter):
                raise
            alternate = (
                "max_tokens" if parameter == "max_completion_tokens" else "max_completion_tokens"
            )
            response = await create(model=model, **{alternate: max_tokens}, **kwargs)
            _OPENAI_TOKEN_PARAMETERS[cache_key] = alternate
            _OPENAI_TOKEN_PARAMETERS.move_to_end(cache_key)
            if len(_OPENAI_TOKEN_PARAMETERS) > _OPENAI_TOKEN_PARAMETER_CACHE_CAP:
                _OPENAI_TOKEN_PARAMETERS.popitem(last=False)
            return response

    def _reasoning_kwargs(self, model: str = "") -> dict[str, Any]:
        return reasoning_kwargs(self.provider, self.base_url, model, self.thinking_level)

    def _sampling_kwargs(self, model: str) -> dict[str, Any]:
        """Suppress custom temperature while Anthropic thinking is enabled."""
        kwargs = self._reasoning_kwargs(model)
        thinking = kwargs.get("thinking")
        if self.temperature is not None and (
            thinking is None or thinking["type"] == "disabled"
        ):
            kwargs["temperature"] = self.temperature
        return kwargs

    @classmethod
    def from_agent_config(cls, config) -> LLMClient:
        provider = _normalize_provider(getattr(config, "llm_provider", "anthropic"))
        thinking = getattr(config, "thinking_level", "")
        if provider == "anthropic":
            return cls(provider, getattr(config, "anthropic_api_key", ""), thinking_level=thinking)
        if provider == "openai":
            return cls(
                provider,
                getattr(config, "openai_api_key", ""),
                getattr(config, "openai_base_url", ""),
                thinking_level=thinking,
            )
        if provider == "google":
            return cls(
                provider,
                getattr(config, "google_api_key", ""),
                getattr(config, "google_base_url", ""),
                thinking_level=thinking,
            )
        if provider == "grok":
            return cls(
                provider,
                getattr(config, "grok_api_key", ""),
                getattr(config, "grok_base_url", ""),
                thinking_level=thinking,
            )
        if provider == "deepseek":
            return cls(
                provider,
                getattr(config, "deepseek_api_key", ""),
                getattr(config, "deepseek_base_url", ""),
                thinking_level=thinking,
            )
        if provider == "openrouter":
            # OpenAI-compatible; empty base_url falls back to the provider default.
            return cls(
                provider,
                getattr(config, "openrouter_api_key", ""),
                getattr(config, "openrouter_base_url", ""),
                thinking_level=thinking,
            )
        return cls("anthropic", getattr(config, "anthropic_api_key", ""), thinking_level=thinking)

    async def generate(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int = 4096,
    ) -> LLMResponse:
        resolved_model = _normalize_model(self.provider, model)
        use_responses = self._uses_openai_responses(resolved_model)
        # Collapse any run of consecutive user turns (group rooms record silent
        # turns between replies, #30) so the array honours strict alternation.
        messages = _coalesce_user_messages(messages)
        if not use_responses:
            for message in messages:
                message.pop(_RESPONSES_ITEMS, None)
        # Snapshot the exact request for the Inspect tab (#99). Shallow-copy the
        # lists so the caller's later mutations (tool-result ping-pong) don't edit
        # what we stored; each generate() overwrites, so the slot holds last-sent.
        # We keep a reference so the real token usage from the response can be
        # backfilled below (#116) — the Inspect tab shows context size + % window.
        payload = {
            "captured_at": time.time(),
            "provider": self.provider,
            "model": resolved_model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": list(messages),
            "tools": list(tools),
        }
        record_sent_payload(_capture_ctx.get(), payload)
        await _persist_sent_payload(payload)
        if self.provider == "anthropic":
            client_any = cast(Any, self._client)
            messages_client = cast(Any, getattr(client_any, "messages"))  # type: ignore[attr-defined]
            # Mark the (static) system prompt as a cache breakpoint so the
            # tools + system prefix is cached and not reprocessed every turn.
            system_param: Any = system
            if system:
                system_param = [
                    {
                        "type": "text",
                        "text": system,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            response = await _call_with_retries(
                lambda: messages_client.create(
                    model=resolved_model,
                    **self._token_limit_kwargs(max_tokens),
                    system=cast(Any, system_param),
                    messages=cast(Any, messages),
                    tools=cast(Any, tools),
                    **self._sampling_kwargs(resolved_model),
                )
            )
            tool_calls = []
            text_parts = []
            reasoning_parts = []
            for block in response.content:
                block_any = cast(Any, block)
                if getattr(block_any, "type", None) == "tool_use":
                    tool_calls.append(
                        LLMToolCall(
                            id=getattr(block_any, "id", ""),
                            name=getattr(block_any, "name", ""),
                            arguments=getattr(block_any, "input", {}),
                        )
                    )
                if getattr(block_any, "type", None) == "text":
                    text_parts.append(getattr(block_any, "text", ""))
                if getattr(block_any, "type", None) == "thinking":
                    reasoning_parts.append(getattr(block_any, "thinking", ""))
            reasoning = "\n".join(p for p in reasoning_parts if p).strip()
            if reasoning:
                reasoning_log.info("%s", reasoning)
            usage = _anthropic_usage(response)
            await self._record_usage(resolved_model, response, usage)
            payload["usage"] = usage  # backfill real context size for Inspect (#116)
            await _persist_sent_payload(payload)
            return LLMResponse(
                text="\n".join(text_parts).strip(),
                tool_calls=tool_calls,
                reasoning=reasoning,
                raw=response.content,
                usage=usage,
                truncated=getattr(response, "stop_reason", None) == "max_tokens",
            )

        generate = self._generate_openai_response if use_responses else self._generate_chat
        result = await generate(resolved_model, system, messages, tools, max_tokens)
        if result.reasoning:
            reasoning_log.info("%s", result.reasoning)
        payload["usage"] = result.usage  # backfill real context size for Inspect (#116)
        await _persist_sent_payload(payload)
        return result

    async def _generate_chat(
        self,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> LLMResponse:
        openai_tools = _openai_tools(tools)
        full_messages = [{"role": "system", "content": system}, *messages]
        # The OpenAI schema rejects an empty `tools` array, so a deliberately
        # tool-free call (vision captioning, a subagent's wrap-up round) has to
        # omit the field entirely rather than send [].
        tool_kwargs = {"tools": cast(Any, openai_tools)} if openai_tools else {}

        response = await _call_with_retries(
            lambda: self._create_chat_completion(
                model=model,
                max_tokens=max_tokens,
                messages=cast(Any, full_messages),
                **tool_kwargs,
                **self._reasoning_kwargs(model),
            )
        )
        usage = _openai_usage(response)
        await self._record_usage(model, response, usage)
        message = response.choices[0].message
        tool_calls = [
            LLMToolCall(
                call.id, call.function.name, _openai_tool_arguments(call.function.arguments)
            )
            for call in message.tool_calls or []
        ]
        # DeepSeek/others expose CoT as message.reasoning_content (or .reasoning).
        reasoning = (
            getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None) or ""
        ).strip()
        return LLMResponse(
            text=(message.content or "").strip(),
            tool_calls=tool_calls,
            reasoning=reasoning,
            raw=message.model_dump(exclude_none=True),
            usage=usage,
            truncated=getattr(response.choices[0], "finish_reason", None) == "length",
        )

    async def _generate_openai_response(
        self,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> LLMResponse:
        # Keep existing tool schemas in non-strict mode (including optional properties).
        function_tools = [
            {"type": "function", **tool["function"], "strict": False}
            for tool in _openai_tools(tools)
        ]
        chat_reasoning = self._reasoning_kwargs(model)
        effort = chat_reasoning.get("reasoning_effort") or chat_reasoning.get("extra_body", {}).get(
            "reasoning_effort"
        )
        # Low is the minimum for GPT-6.2. A previous model may have used none or minimal.
        if effort in ("none", "minimal"):
            effort = "low"
        reasoning_kwargs = {"reasoning": {"effort": effort}} if effort else {}
        input_items = _responses_input(system, messages)
        response = await _call_with_retries(
            lambda: self._client.responses.create(
                model=model,
                input=input_items,
                **({"tools": function_tools} if function_tools else {}),
                max_output_tokens=max_tokens,
                store=False,
                include=["reasoning.encrypted_content"],
                **reasoning_kwargs,
            )
        )
        usage = _responses_usage(response)
        await self._record_usage(model, response, usage)
        truncated = getattr(response.incomplete_details, "reason", None) == "max_output_tokens"
        text = response.output_text.strip()
        tool_calls = []
        # Keep the stored message readable by the transcript and retain the native
        # items for the next stateless request, including encrypted reasoning.
        raw: dict[str, Any] = {"role": "assistant", "content": text or None, _RESPONSES_ITEMS: []}
        for item in response.output:
            if getattr(item, "status", None) in ("incomplete", "in_progress"):
                continue
            raw[_RESPONSES_ITEMS].append(item.model_dump(exclude_none=True))
            if item.type == "function_call":
                tool_calls.append(
                    LLMToolCall(item.call_id, item.name, _openai_tool_arguments(item.arguments))
                )
                raw.setdefault("tool_calls", []).append(
                    {
                        "type": "function",
                        "id": item.call_id,
                        "function": {"name": item.name, "arguments": item.arguments},
                    }
                )
        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            raw=raw,
            usage=usage,
            truncated=truncated,
        )

    def assistant_message(self, response: LLMResponse) -> dict[str, Any]:
        if self.provider == "anthropic":
            return {"role": "assistant", "content": response.raw or response.text}
        if isinstance(response.raw, dict):
            return response.raw
        return {"role": "assistant", "content": response.text}

    def tool_result_messages(self, tool_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self.provider == "anthropic":
            return [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": r.get("tool_use_id", ""),
                            "content": r.get("content", ""),
                        }
                        for r in tool_results
                    ],
                }
            ]
        return [
            {
                "role": "tool",
                "tool_call_id": r.get("tool_use_id", ""),
                "content": r.get("content", ""),
            }
            for r in tool_results
        ]

    async def generate_text(self, *, model: str, prompt: str, max_tokens: int = 1024) -> str:
        resolved_model = _normalize_model(self.provider, model)
        if self._uses_openai_responses(resolved_model):
            response = await self._generate_openai_response(
                resolved_model, "", [{"role": "user", "content": prompt}], [], max_tokens
            )
            return response.text
        if self.provider == "anthropic":
            client_any = cast(Any, self._client)
            messages_client = cast(Any, getattr(client_any, "messages"))  # type: ignore[attr-defined]
            response = await messages_client.create(
                model=resolved_model,
                **self._token_limit_kwargs(max_tokens),
                messages=cast(Any, [{"role": "user", "content": prompt}]),
                **self._sampling_kwargs(resolved_model),
            )
            await self._record_usage(resolved_model, response, _anthropic_usage(response))
            for block in response.content:
                block_any = cast(Any, block)
                if getattr(block_any, "type", None) == "text":
                    return str(getattr(block_any, "text", "")).strip()
            return ""

        response = await self._create_chat_completion(
            model=resolved_model,
            max_tokens=max_tokens,
            messages=cast(Any, [{"role": "user", "content": prompt}]),
            **self._reasoning_kwargs(resolved_model),
        )
        await self._record_usage(resolved_model, response, _openai_usage(response))
        return (response.choices[0].message.content or "").strip()
