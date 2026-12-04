"""Remote inference backend — OpenAI-compatible APIs (Ollama, vLLM, OpenRouter, etc.)."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse

import httpx

from natshell.inference.engine import CompletionResult, EngineInfo, StreamChunk, ToolCall

logger = logging.getLogger(__name__)

# Retry config for transient failures
_MAX_RETRIES = 2
_MAX_429_RETRIES = 4
_RETRY_BACKOFF = 1.0  # seconds; doubles each retry
_MAX_RETRY_AFTER = 60.0  # cap Retry-After header waits

# HTTP status codes that merit automatic backoff + retry
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504, 529})

# Known error strings that indicate the prompt exceeded the model's context window.
# Covers Ollama, OpenAI, vLLM, and other OpenAI-compatible servers.
_CONTEXT_OVERFLOW_PATTERNS = (
    "context length",
    "context_length",
    "maximum context",
    "token limit",
    "too many tokens",
    "prompt is too long",
    "num_ctx",
    "request too large",
)


class ContextOverflowError(ConnectionError):
    """The remote API rejected the request because the prompt exceeds the model's context window."""


class AuthenticationError(ConnectionError):
    """The remote API rejected the request due to a missing or invalid API key (401/403)."""


def _extract_error_body(body: str) -> str:
    """Extract a human-readable message from an OpenAI/Ollama error response body.

    Ollama and OpenAI-compatible APIs return errors in the form:
        {"error": {"message": "...", "type": "api_error", ...}}
    or sometimes:
        {"error": "plain string"}

    Returns the extracted message (truncated to 500 chars) if parseable,
    otherwise the first 500 chars of the raw body.
    """
    if not body:
        return ""
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, ValueError):
        return body[:500]
    err = data.get("error") if isinstance(data, dict) else None
    if isinstance(err, dict):
        msg = err.get("message")
        if isinstance(msg, str) and msg:
            return msg[:500]
    elif isinstance(err, str) and err:
        return err[:500]
    return body[:500]


def _parse_retry_after(value: str | None) -> float | None:
    """Parse an HTTP ``Retry-After`` header (delta-seconds or HTTP-date).

    Returns a non-negative delay in seconds clamped to ``_MAX_RETRY_AFTER``,
    or ``None`` if the header is missing or unparseable.
    """
    if not value:
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        secs = float(raw)
        if secs != secs:  # NaN
            return None
        return max(0.0, min(secs, _MAX_RETRY_AFTER))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, min(delta, _MAX_RETRY_AFTER))
    except (TypeError, ValueError, OverflowError):
        return None


def _compute_retry_delay(attempt: int, retry_after: float | None = None) -> float:
    """Return the sleep duration before retry *attempt* (0-based)."""
    if retry_after is not None:
        return max(0.0, min(retry_after, _MAX_RETRY_AFTER))
    base = _RETRY_BACKOFF * (2 ** attempt)
    jitter = random.uniform(0.0, 0.25 * base)
    return min(base + jitter, _MAX_RETRY_AFTER)


def _classify_http_status_error(
    exc: httpx.HTTPStatusError,
) -> tuple[bool, int, float | None, Exception]:
    """Translate an ``HTTPStatusError`` into ``(retryable, status, retry_after, err)``."""
    status = exc.response.status_code
    raw_body = exc.response.text if exc.response else ""
    body = _extract_error_body(raw_body)

    if status in (400, 413):
        body_lower = body.lower()
        if any(pat in body_lower for pat in _CONTEXT_OVERFLOW_PATTERNS):
            err = ContextOverflowError(
                f"Prompt exceeds model context window (HTTP {status}): {body}"
            )
            err.__cause__ = exc
            return False, status, None, err

    if status in (401, 403):
        err = AuthenticationError(
            f"API key is missing or incorrect (HTTP {status}). "
            "Check your NATSHELL_API_KEY environment variable "
            "or api_key in ~/.config/natshell/config.toml"
        )
        err.__cause__ = exc
        return False, status, None, err

    err = ConnectionError(f"Remote API error {status}: {body}")
    err.__cause__ = exc
    if status in _RETRYABLE_STATUS_CODES:
        retry_after = _parse_retry_after(exc.response.headers.get("retry-after"))
        return True, status, retry_after, err
    return False, status, None, err


class RemoteEngine:
    """LLM inference via a remote OpenAI-compatible API."""

    def __init__(self, base_url: str, model: str, api_key: str = "", n_ctx: int = 0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.n_ctx = n_ctx
        # Use a short connect timeout but generous read timeout;
        # per-request read timeout is scaled in chat_completion() based on max_tokens.
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=30.0, read=300.0, write=30.0, pool=30.0),
        )
        logger.info(f"Remote engine: {base_url} model={model}")

        # Warn if sending API key over plaintext HTTP to a non-localhost host
        if api_key:
            parsed = urlparse(self.base_url)
            if parsed.scheme == "http" and parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
                logger.warning(
                    "API key configured over HTTP (not HTTPS) to %s — "
                    "credentials will be sent in plaintext.",
                    base_url,
                )

    def _build_request(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        temperature: float,
        max_tokens: int,
        *,
        stream: bool,
    ) -> tuple[str, dict[str, Any], dict[str, str], httpx.Timeout]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        # Scale read timeout for large generations: assume >=10 tok/s + 60s overhead.
        # Pool timeout must match — the server may be busy processing before it
        # starts sending the response.
        read_timeout = max(300.0, max_tokens / 10.0 + 60.0)
        req_timeout = httpx.Timeout(
            connect=30.0, read=read_timeout, write=30.0, pool=read_timeout,
        )
        url = f"{self.base_url}/chat/completions"
        return url, payload, headers, req_timeout

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> CompletionResult:
        """Send a chat completion request to the remote API."""
        url, payload, headers, req_timeout = self._build_request(
            messages, tools, temperature, max_tokens, stream=False,
        )

        # Retry on transient connection failures, 5xx, and 429 rate limits.
        attempt = 0
        rate_limit_retries = 0
        while True:
            retry_after: float | None = None
            is_rate_limit = False
            try:
                response = await self.client.post(
                    url, json=payload, headers=headers, timeout=req_timeout,
                )
                response.raise_for_status()
                break  # success
            except httpx.ConnectError as e:
                last_exc: Exception = ConnectionError(
                    f"Cannot connect to {self.base_url} — is the server running?"
                )
                last_exc.__cause__ = e
            except httpx.ConnectTimeout as e:
                last_exc = ConnectionError(
                    f"Connection to {self.base_url} timed out."
                )
                last_exc.__cause__ = e
            except (httpx.ReadTimeout, httpx.PoolTimeout) as e:
                last_exc = ConnectionError(
                    f"Request to {self.base_url} timed out waiting for response "
                    f"({type(e).__name__})."
                )
                last_exc.__cause__ = e
            except httpx.HTTPStatusError as e:
                retryable, status, retry_after, translated = _classify_http_status_error(e)
                if not retryable:
                    raise translated from e
                last_exc = translated
                is_rate_limit = status == 429

            if is_rate_limit:
                if rate_limit_retries >= _MAX_429_RETRIES:
                    raise last_exc
                delay = _compute_retry_delay(rate_limit_retries, retry_after=retry_after)
                rate_limit_retries += 1
                logger.warning(
                    "Remote rate limit (429, retry %d/%d): %s — retrying in %.1fs",
                    rate_limit_retries, _MAX_429_RETRIES, last_exc, delay,
                )
                await asyncio.sleep(delay)
            else:
                if attempt >= _MAX_RETRIES:
                    raise last_exc
                delay = _compute_retry_delay(attempt, retry_after=retry_after)
                attempt += 1
                logger.warning(
                    "Remote request failed (attempt %d/%d): %s — retrying in %.1fs",
                    attempt, _MAX_RETRIES + 1, last_exc, delay,
                )
                await asyncio.sleep(delay)

        data = response.json()
        return self._parse_response(data)

    async def stream_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> AsyncIterator[StreamChunk | CompletionResult]:
        """Stream SSE text deltas, then yield the parsed :class:`CompletionResult`.

        Conforms to :class:`natshell.inference.engine.StreamingEngine`.
        Retries transient connection / HTTP errors (including ``429`` with
        ``Retry-After``) before the first delta is emitted; once streaming has
        begun, SSE comments (e.g. OpenRouter keep-alives) are ignored and
        fragmented tool-call argument deltas are reassembled by index before
        running the standard :meth:`_parse_response` pipeline.
        """
        url, payload, headers, req_timeout = self._build_request(
            messages, tools, temperature, max_tokens, stream=True,
        )

        attempt = 0
        rate_limit_retries = 0
        while True:
            retry_after: float | None = None
            is_rate_limit = False
            emitted_any = False
            content_parts: list[str] = []
            tool_call_accum: dict[int, dict[str, Any]] = {}
            finish_reason = "stop"
            usage: dict[str, Any] = {}

            try:
                async with self.client.stream(
                    "POST", url, json=payload, headers=headers, timeout=req_timeout,
                ) as response:
                    if response.status_code >= 400:
                        await response.aread()
                        response.raise_for_status()

                    async for raw_line in response.aiter_lines():
                        line = raw_line.strip()
                        # Skip blank lines and SSE keep-alive comments (e.g. OpenRouter)
                        if not line or line.startswith(":"):
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        if data_str == "[DONE]":
                            break

                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            logger.debug("Ignoring malformed SSE JSON chunk: %s", data_str[:200])
                            continue

                        if not isinstance(chunk, dict):
                            continue

                        # Some gateways (e.g. OpenRouter) emit an inline JSON error payload
                        # over an HTTP 200 SSE stream.
                        if "error" in chunk and not chunk.get("choices"):
                            raise ConnectionError(
                                f"Remote API stream error: {_extract_error_body(data_str)}"
                            )

                        if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                            usage = chunk["usage"]

                        choices = chunk.get("choices") or []
                        if not choices or not isinstance(choices[0], dict):
                            continue
                        choice = choices[0]

                        fr = choice.get("finish_reason")
                        if fr:
                            finish_reason = fr

                        delta = choice.get("delta")
                        if not isinstance(delta, dict):
                            continue

                        text = delta.get("content")
                        if isinstance(text, str) and text:
                            content_parts.append(text)
                            emitted_any = True
                            yield StreamChunk(text=text)

                        for tc_delta in delta.get("tool_calls") or []:
                            if not isinstance(tc_delta, dict):
                                continue
                            idx = tc_delta.get("index", 0)
                            if not isinstance(idx, int):
                                idx = 0
                            slot = tool_call_accum.setdefault(
                                idx, {"id": "", "name": "", "arguments": []}
                            )
                            if tc_delta.get("id"):
                                slot["id"] = tc_delta["id"]
                            func = tc_delta.get("function")
                            if isinstance(func, dict):
                                if func.get("name"):
                                    slot["name"] += func["name"]
                                if func.get("arguments") is not None:
                                    slot["arguments"].append(str(func["arguments"]))

                # Stream completed cleanly — emit canonical terminal CompletionResult.
                assembled_tool_calls = [
                    {
                        "id": tc["id"] or str(uuid.uuid4())[:8],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": "".join(tc["arguments"]),
                        },
                    }
                    for _, tc in sorted(tool_call_accum.items())
                ]
                message_obj: dict[str, Any] = {
                    "content": "".join(content_parts) or None,
                }
                if assembled_tool_calls:
                    message_obj["tool_calls"] = assembled_tool_calls

                yield self._parse_response(
                    {
                        "choices": [
                            {
                                "message": message_obj,
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": usage,
                    }
                )
                return

            except httpx.ConnectError as e:
                last_exc: Exception = ConnectionError(
                    f"Cannot connect to {self.base_url} — is the server running?"
                )
                last_exc.__cause__ = e
            except httpx.ConnectTimeout as e:
                last_exc = ConnectionError(
                    f"Connection to {self.base_url} timed out."
                )
                last_exc.__cause__ = e
            except (httpx.ReadTimeout, httpx.PoolTimeout) as e:
                last_exc = ConnectionError(
                    f"Request to {self.base_url} timed out waiting for response "
                    f"({type(e).__name__})."
                )
                last_exc.__cause__ = e
            except httpx.HTTPStatusError as e:
                retryable, status, retry_after, translated = _classify_http_status_error(e)
                if not retryable:
                    raise translated from e
                last_exc = translated
                is_rate_limit = status == 429

            # Never retry after partial chunks were already yielded to the caller.
            if emitted_any:
                raise last_exc

            if is_rate_limit:
                if rate_limit_retries >= _MAX_429_RETRIES:
                    raise last_exc
                delay = _compute_retry_delay(rate_limit_retries, retry_after=retry_after)
                rate_limit_retries += 1
                logger.warning(
                    "Remote stream rate limit (429, retry %d/%d): %s — retrying in %.1fs",
                    rate_limit_retries, _MAX_429_RETRIES, last_exc, delay,
                )
                await asyncio.sleep(delay)
            else:
                if attempt >= _MAX_RETRIES:
                    raise last_exc
                delay = _compute_retry_delay(attempt, retry_after=retry_after)
                attempt += 1
                logger.warning(
                    "Remote stream failed (attempt %d/%d): %s — retrying in %.1fs",
                    attempt, _MAX_RETRIES + 1, last_exc, delay,
                )
                await asyncio.sleep(delay)

    def _parse_response(self, data: dict) -> CompletionResult:
        """Parse OpenAI-format response."""
        try:
            choice = data["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as exc:
            logger.warning("Malformed API response: %s", exc)
            return CompletionResult(
                content=None, tool_calls=[], finish_reason="error",
                prompt_tokens=0, completion_tokens=0,
            )
        finish_reason = choice.get("finish_reason", "stop")

        content = message.get("content")
        tool_calls: list[ToolCall] = []

        if message.get("tool_calls"):
            for tc in message["tool_calls"]:
                func = tc.get("function", {})
                name = func.get("name", "")
                if not name:
                    logger.warning(
                        "Skipping tool call with empty name (id=%s, args=%s)",
                        tc.get("id", "?"), func.get("arguments", ""),
                    )
                    continue
                raw_args = func.get("arguments", "{}")
                if isinstance(raw_args, dict):
                    args = raw_args
                elif not raw_args:
                    args = {}
                else:
                    try:
                        parsed = json.loads(raw_args)
                        args = parsed if isinstance(parsed, dict) else {}
                    except json.JSONDecodeError:
                        logger.warning(
                            "Invalid JSON in tool call arguments for %s: %s",
                            name, raw_args,
                        )
                        args = {}

                tool_calls.append(
                    ToolCall(
                        id=tc.get("id", str(uuid.uuid4())[:8]),
                        name=name,
                        arguments=args,
                    )
                )

        if tool_calls:
            logger.debug(
                "Parsed %d tool call(s): %s",
                len(tool_calls), [tc.name for tc in tool_calls],
            )

        # Strip <think> tags from content (Qwen3/3.5/3.8 and reasoning models)
        if content:
            original = content
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip() or None
            if content is None and original:
                logger.debug("Content was entirely <think> tags — stripped to None")

        usage = data.get("usage", {})
        return CompletionResult(
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
        )

    def engine_info(self) -> EngineInfo:
        return EngineInfo(
            engine_type="remote",
            model_name=self.model,
            base_url=self.base_url,
            n_ctx=self.n_ctx,
        )

    async def close(self) -> None:
        await self.client.aclose()
