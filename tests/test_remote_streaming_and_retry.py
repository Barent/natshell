"""Tests for RemoteEngine retries, SSE streaming, headless --stats-file, and prompt batching."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from natshell.agent.context import SystemContext
from natshell.agent.loop import AgentLoop
from natshell.agent.system_prompt import build_system_prompt
from natshell.config import AgentConfig, SafetyConfig
from natshell.headless import run_headless, run_headless_plan
from natshell.inference.engine import (
    CompletionResult,
    EngineInfo,
    StreamChunk,
    StreamingEngine,
    ToolCall,
)
from natshell.inference.remote import (
    _MAX_RETRY_AFTER,
    AuthenticationError,
    ContextOverflowError,
    RemoteEngine,
    _parse_retry_after,
)
from natshell.safety.classifier import SafetyClassifier
from natshell.tools.registry import create_default_registry


def _make_response(
    status_code: int,
    *,
    json_body: dict | None = None,
    text: str | None = None,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    if json_body is not None:
        return httpx.Response(status_code, json=json_body, headers=headers, request=req)
    return httpx.Response(status_code, text=text or "", headers=headers, request=req)


class _FakeStreamResponse:
    """Minimal async context-manager response mimicking ``httpx.Response`` for SSE tests."""

    def __init__(
        self,
        status_code: int = 200,
        lines: list[str] | None = None,
        text: str = "",
        headers: dict[str, str] | None = None,
        fail_after_lines: int | None = None,
    ) -> None:
        self.status_code = status_code
        self._lines = lines or []
        self.text = text
        self.headers = httpx.Headers(headers or {})
        self.request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
        self._fail_after_lines = fail_after_lines

    async def aread(self) -> bytes:
        return self.text.encode("utf-8")

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            resp = httpx.Response(
                self.status_code,
                text=self.text,
                headers=dict(self.headers),
                request=self.request,
            )
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}", request=self.request, response=resp
            )

    async def aiter_lines(self):
        for i, line in enumerate(self._lines):
            if self._fail_after_lines is not None and i >= self._fail_after_lines:
                raise httpx.ReadTimeout("stream stalled")
            yield line


# ─── Retry-After parsing ──────────────────────────────────────────────────────


class TestRetryAfterParsing:
    def test_delta_seconds(self):
        assert _parse_retry_after("5") == 5.0
        assert _parse_retry_after("1.5") == 1.5
        assert _parse_retry_after("0") == 0.0

    def test_capped_at_max(self):
        assert _parse_retry_after("9999") == _MAX_RETRY_AFTER

    def test_negative_clamped_to_zero(self):
        assert _parse_retry_after("-3") == 0.0

    def test_http_date_future(self):
        future = datetime.now(timezone.utc) + timedelta(seconds=10)
        parsed = _parse_retry_after(format_datetime(future, usegmt=True))
        assert parsed is not None
        assert 5.0 <= parsed <= 12.0

    def test_invalid_or_missing(self):
        assert _parse_retry_after(None) is None
        assert _parse_retry_after("") is None
        assert _parse_retry_after("not-a-date") is None


# ─── RemoteEngine chat_completion retries ─────────────────────────────────────


class TestRemoteRetries:
    async def test_429_retries_respecting_retry_after_and_succeeds(self):
        engine = RemoteEngine(base_url="https://openrouter.ai/api/v1", model="test", api_key="k")
        sleep_calls: list[float] = []

        async def _fake_sleep(delay: float) -> None:
            sleep_calls.append(delay)

        responses = [
            _make_response(
                429,
                json_body={"error": {"message": "Rate limit exceeded"}},
                headers={"Retry-After": "3"},
            ),
            _make_response(
                429,
                json_body={"error": {"message": "Rate limit exceeded"}},
                headers={"Retry-After": "7"},
            ),
            _make_response(
                200,
                json_body={
                    "choices": [{"message": {"content": "Recovered!"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            ),
        ]
        engine.client.post = AsyncMock(side_effect=responses)

        try:
            with patch("natshell.inference.remote.asyncio.sleep", side_effect=_fake_sleep):
                result = await engine.chat_completion([{"role": "user", "content": "hi"}])
            assert result.content == "Recovered!"
            assert sleep_calls == [3.0, 7.0]
            assert engine.client.post.call_count == 3
        finally:
            await engine.close()

    async def test_529_overloaded_retries_and_succeeds(self):
        engine = RemoteEngine(base_url="https://openrouter.ai/api/v1", model="test")
        responses = [
            _make_response(529, json_body={"error": {"message": "Overloaded"}}),
            _make_response(
                200,
                json_body={
                    "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                    "usage": {},
                },
            ),
        ]
        engine.client.post = AsyncMock(side_effect=responses)

        try:
            with patch("natshell.inference.remote.asyncio.sleep", new_callable=AsyncMock):
                result = await engine.chat_completion([{"role": "user", "content": "hi"}])
            assert result.content == "OK"
            assert engine.client.post.call_count == 2
        finally:
            await engine.close()

    async def test_429_exhaustion_raises_connection_error(self):
        engine = RemoteEngine(base_url="https://openrouter.ai/api/v1", model="test")
        engine.client.post = AsyncMock(
            return_value=_make_response(
                429, json_body={"error": {"message": "Too many requests"}}
            )
        )

        try:
            with patch("natshell.inference.remote.asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(ConnectionError, match="429"):
                    await engine.chat_completion([{"role": "user", "content": "hi"}])
            assert engine.client.post.call_count == 5  # initial + 4 rate-limit retries
        finally:
            await engine.close()

    async def test_401_does_not_retry(self):
        engine = RemoteEngine(base_url="https://openrouter.ai/api/v1", model="test")
        engine.client.post = AsyncMock(
            return_value=_make_response(401, json_body={"error": {"message": "Bad key"}})
        )

        try:
            with pytest.raises(AuthenticationError):
                await engine.chat_completion([{"role": "user", "content": "hi"}])
            assert engine.client.post.call_count == 1
        finally:
            await engine.close()

    async def test_context_overflow_does_not_retry(self):
        engine = RemoteEngine(base_url="https://openrouter.ai/api/v1", model="test")
        engine.client.post = AsyncMock(
            return_value=_make_response(
                400, json_body={"error": {"message": "maximum context length exceeded"}}
            )
        )

        try:
            with pytest.raises(ContextOverflowError):
                await engine.chat_completion([{"role": "user", "content": "hi"}])
            assert engine.client.post.call_count == 1
        finally:
            await engine.close()

    def test_parse_response_accepts_dict_arguments(self):
        engine = RemoteEngine(base_url="http://localhost:11434/v1", model="test")
        result = engine._parse_response(
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "function": {
                                        "name": "execute_shell",
                                        "arguments": {"command": "ls -la"},
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4},
            }
        )
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].arguments == {"command": "ls -la"}


# ─── RemoteEngine SSE stream_completion ───────────────────────────────────────


class TestRemoteStreaming:
    def test_satisfies_streaming_protocol(self):
        engine = RemoteEngine(base_url="https://openrouter.ai/api/v1", model="m")
        assert isinstance(engine, StreamingEngine)

    async def test_streams_text_ignores_sse_comments_and_captures_usage(self):
        engine = RemoteEngine(base_url="https://openrouter.ai/api/v1", model="m", api_key="k")
        sse_lines = [
            ": OPENROUTER PROCESSING",
            "",
            'data: {"choices":[{"delta":{"reasoning":"internal thought"}}]}',
            'data: {"choices":[{"delta":{"content":"Hello "}}]}',
            'data: {"choices":[{"delta":{"content":"world!"}}]}',
            "data: "
            + json.dumps(
                {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 42, "completion_tokens": 9},
                }
            ),
            "data: [DONE]",
        ]

        @asynccontextmanager
        async def _fake_stream(*args, **kwargs):
            assert kwargs["json"]["stream"] is True
            assert kwargs["json"]["stream_options"] == {"include_usage": True}
            yield _FakeStreamResponse(200, lines=sse_lines)

        engine.client.stream = _fake_stream  # type: ignore[method-assign]

        try:
            items = [
                item
                async for item in engine.stream_completion([{"role": "user", "content": "hi"}])
            ]
            chunks = [i.text for i in items if isinstance(i, StreamChunk)]
            results = [i for i in items if isinstance(i, CompletionResult)]
            assert chunks == ["Hello ", "world!"]
            assert len(results) == 1
            assert results[0].content == "Hello world!"
            assert results[0].prompt_tokens == 42
            assert results[0].completion_tokens == 9
            assert results[0].finish_reason == "stop"
        finally:
            await engine.close()

    async def test_reassembles_fragmented_tool_calls(self):
        engine = RemoteEngine(base_url="https://openrouter.ai/api/v1", model="m")
        sse_lines = [
            "data: "
            + json.dumps(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_a",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": '{"path":',
                                        },
                                    }
                                ]
                            }
                        }
                    ]
                }
            ),
            "data: "
            + json.dumps(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": '"README.md"}'}}
                                ]
                            }
                        }
                    ]
                }
            ),
            "data: "
            + json.dumps(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 1,
                                        "id": "call_b",
                                        "function": {
                                            "name": "list_directory",
                                            "arguments": "{}",
                                        },
                                    }
                                ]
                            }
                        }
                    ]
                }
            ),
            'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}',
            "data: [DONE]",
        ]

        @asynccontextmanager
        async def _fake_stream(*args, **kwargs):
            yield _FakeStreamResponse(200, lines=sse_lines)

        engine.client.stream = _fake_stream  # type: ignore[method-assign]

        try:
            items = [
                item
                async for item in engine.stream_completion([{"role": "user", "content": "check"}])
            ]
            assert len(items) == 1
            result = items[0]
            assert isinstance(result, CompletionResult)
            assert result.finish_reason == "tool_calls"
            assert len(result.tool_calls) == 2
            assert result.tool_calls[0].id == "call_a"
            assert result.tool_calls[0].name == "read_file"
            assert result.tool_calls[0].arguments == {"path": "README.md"}
            assert result.tool_calls[1].id == "call_b"
            assert result.tool_calls[1].name == "list_directory"
            assert result.tool_calls[1].arguments == {}
        finally:
            await engine.close()

    async def test_stream_retries_429_before_first_chunk(self):
        engine = RemoteEngine(base_url="https://openrouter.ai/api/v1", model="m")
        attempts = 0

        @asynccontextmanager
        async def _fake_stream(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                yield _FakeStreamResponse(
                    429,
                    text='{"error":{"message":"slow down"}}',
                    headers={"Retry-After": "1"},
                )
            else:
                yield _FakeStreamResponse(
                    200,
                    lines=[
                        'data: {"choices":[{"delta":{"content":"ok"}}]}',
                        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
                        "data: [DONE]",
                    ],
                )

        engine.client.stream = _fake_stream  # type: ignore[method-assign]

        try:
            with patch("natshell.inference.remote.asyncio.sleep", new_callable=AsyncMock):
                items = [
                    item
                    async for item in engine.stream_completion([{"role": "user", "content": "hi"}])
                ]
            assert attempts == 2
            assert isinstance(items[-1], CompletionResult)
            assert items[-1].content == "ok"
        finally:
            await engine.close()

    async def test_stream_does_not_retry_after_partial_chunk_yielded(self):
        engine = RemoteEngine(base_url="https://openrouter.ai/api/v1", model="m")
        attempts = 0

        @asynccontextmanager
        async def _fake_stream(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            yield _FakeStreamResponse(
                200,
                lines=[
                    'data: {"choices":[{"delta":{"content":"partial"}}]}',
                    'data: {"choices":[{"delta":{"content":"never reached"}}]}',
                ],
                fail_after_lines=1,
            )

        engine.client.stream = _fake_stream  # type: ignore[method-assign]

        try:
            with pytest.raises(ConnectionError, match="timed out"):
                async for _ in engine.stream_completion([{"role": "user", "content": "hi"}]):
                    pass
            assert attempts == 1
        finally:
            await engine.close()

    async def test_stream_raises_on_inline_error_event(self):
        engine = RemoteEngine(base_url="https://openrouter.ai/api/v1", model="m")

        @asynccontextmanager
        async def _fake_stream(*args, **kwargs):
            yield _FakeStreamResponse(
                200,
                lines=['data: {"error":{"message":"Provider disconnected mid-stream"}}'],
            )

        engine.client.stream = _fake_stream  # type: ignore[method-assign]

        try:
            with pytest.raises(ConnectionError, match="Provider disconnected mid-stream"):
                async for _ in engine.stream_completion([{"role": "user", "content": "hi"}]):
                    pass
        finally:
            await engine.close()


# ─── Headless --stats-file ────────────────────────────────────────────────────


def _make_mock_agent(responses: list[CompletionResult]) -> AgentLoop:
    engine = AsyncMock()
    engine.chat_completion = AsyncMock(side_effect=responses)
    engine.engine_info = lambda: EngineInfo(
        engine_type="remote",
        model_name="google/gemini-2.5-pro",
        base_url="https://openrouter.ai/api/v1",
        n_ctx=131072,
    )
    tools = create_default_registry()
    safety = SafetyClassifier(SafetyConfig(mode="confirm", always_confirm=[], blocked=[]))
    agent = AgentLoop(
        engine=engine,
        tools=tools,
        safety=safety,
        config=AgentConfig(max_steps=10, temperature=0.3, max_tokens=2048),
    )
    agent.initialize(
        SystemContext(hostname="bench", distro="Linux", kernel="6.0", username="tester")
    )
    return agent


class TestHeadlessStatsFile:
    async def test_run_headless_writes_stats_file(self, tmp_path: Path):
        agent = _make_mock_agent(
            [
                CompletionResult(
                    tool_calls=[
                        ToolCall(id="1", name="execute_shell", arguments={"command": "echo ok"})
                    ],
                    prompt_tokens=100,
                    completion_tokens=20,
                ),
                CompletionResult(
                    content="All done.",
                    prompt_tokens=150,
                    completion_tokens=15,
                ),
            ]
        )
        stats_path = tmp_path / "nested" / "run.stats.json"
        code = await run_headless(agent, "echo ok", stats_file=stats_path)
        assert code == 0
        assert stats_path.is_file()

        data = json.loads(stats_path.read_text(encoding="utf-8"))
        assert data["mode"] == "headless"
        assert data["exit_code"] == 0
        assert data["had_error"] is False
        assert data["tool_calls"] == 1
        assert data["response_chars"] == len("All done.")
        assert data["engine"]["engine_type"] == "remote"
        assert data["engine"]["model_name"] == "google/gemini-2.5-pro"
        assert data["stats"]["steps"] == 2
        assert data["stats"]["total_prompt_tokens"] == 250
        assert data["stats"]["total_completion_tokens"] == 35

    async def test_run_headless_writes_stats_on_error(self, tmp_path: Path):
        agent = _make_mock_agent([])
        agent.engine.chat_completion = AsyncMock(side_effect=RuntimeError("boom"))
        stats_path = tmp_path / "err.stats.json"

        code = await run_headless(agent, "fail", stats_file=stats_path)
        assert code == 1
        data = json.loads(stats_path.read_text(encoding="utf-8"))
        assert data["exit_code"] == 1
        assert data["had_error"] is True

    async def test_run_headless_plan_writes_stats_file(self, tmp_path: Path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        plan_content = "# Demo Plan\n\n## Step 1: Init\nCreate file.\n"
        agent = _make_mock_agent(
            [
                CompletionResult(
                    tool_calls=[
                        ToolCall(
                            id="1",
                            name="write_file",
                            arguments={"path": "PLAN.md", "content": plan_content},
                        )
                    ],
                    prompt_tokens=80,
                    completion_tokens=40,
                ),
                CompletionResult(content="Plan ready.", prompt_tokens=120, completion_tokens=10),
            ]
        )
        stats_path = tmp_path / "plan.stats.json"
        code = await run_headless_plan(
            agent, "create demo plan", auto_approve=True, stats_file=stats_path
        )
        assert code == 0
        data = json.loads(stats_path.read_text(encoding="utf-8"))
        assert data["mode"] == "plan"
        assert data["exit_code"] == 0
        assert data["tool_calls"] == 1
        assert data["stats"]["total_prompt_tokens"] == 200


# ─── System prompt batching rule ──────────────────────────────────────────────


class TestSystemPromptBatchingGuidance:
    def test_large_context_allows_readonly_batching(self):
        ctx = SystemContext(hostname="h", distro="Linux", kernel="6.0", username="u")
        prompt = build_system_prompt(ctx, compact=False)
        assert "mutating shell commands ONE AT A TIME" in prompt
        assert "read-only lookups" in prompt

    def test_compact_context_stays_strict_serial(self):
        ctx = SystemContext(hostname="h", distro="Linux", kernel="6.0", username="u")
        prompt = build_system_prompt(ctx, compact=True)
        assert "One command at a time" in prompt
        assert "batched" not in prompt
