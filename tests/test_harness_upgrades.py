"""Tests for modern harness upgrades:
1. True live (un-buffered) streaming across LocalEngine, AgentLoop, and tool_dispatch
2. Per-session ToolContext isolation across concurrent asyncio tasks
3. OS-level sandboxing (bwrap / Seatbelt) + config parsing
4. Repo-root AGENTS.md / CLAUDE.md project instruction discovery
5. Lifecycle hooks (pre_tool_use, post_tool_use, stop) + config parsing
6. MCP client manager (direct + lazy tool registration) + config parsing
7. Managed llama-server backend + config parsing
"""

from __future__ import annotations

import asyncio
import sys
import threading
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from natshell.agent.context import SystemContext
from natshell.agent.events import EventType
from natshell.agent.hooks import HookRule, HookRunner, HooksConfig
from natshell.agent.loop import AgentLoop
from natshell.agent.repetition_guard import RepetitionGuard
from natshell.agent.system_prompt import build_system_prompt
from natshell.agent.tool_dispatch import dispatch_tool_batch
from natshell.agent.working_memory import (
    find_project_instructions,
    load_project_instructions,
)
from natshell.config import AgentConfig, SafetyConfig, load_config
from natshell.inference.engine import CompletionResult, EngineInfo, StreamChunk, ToolCall
from natshell.inference.llama_server import LlamaServerEngine, build_llama_server_argv
from natshell.mcp_client import McpClientManager, McpServerConfig, _ConnectedServer
from natshell.safety.classifier import Risk, SafetyClassifier
from natshell.safety.sandbox import SandboxConfig, wrap_command
from natshell.tools.context import ToolContext
from natshell.tools.file_tracker import get_tracker
from natshell.tools.registry import ToolDefinition, ToolRegistry, ToolResult

# ── 1. True live (un-buffered) streaming ────────────────────────────────────


class TestLiveStreaming:
    async def test_local_engine_streams_before_iterator_completes(self):
        """LocalEngine.stream_completion must yield the first chunk while the
        producer thread is still blocked waiting to produce the second chunk."""
        gate = threading.Event()
        first_seen = False

        def slow_stream(*args: Any, **kwargs: Any):
            yield {"choices": [{"delta": {"content": "first"}}]}
            # Block until the async consumer receives "first" and opens the gate
            assert gate.wait(timeout=3.0), "Consumer never received first chunk live!"
            yield {"choices": [{"delta": {"content": " second"}, "finish_reason": "stop"}]}

        mock_llm = MagicMock()
        mock_llm.create_chat_completion = slow_stream
        fake_llama_cpp = MagicMock(
            Llama=MagicMock(return_value=mock_llm),
            LlamaRAMCache=MagicMock(return_value=MagicMock()),
        )

        with (
            patch.dict(sys.modules, {"llama_cpp": fake_llama_cpp}),
            patch("natshell.gpu.gpu_backend_available", return_value=False),
            patch("natshell.gpu.best_gpu_index", return_value=0),
        ):
            from natshell.inference.local import LocalEngine

            engine = LocalEngine(
                "/tmp/fake-4B.gguf", n_ctx=4096, n_gpu_layers=0, prompt_cache=False
            )

        chunks: list[str] = []
        terminal: CompletionResult | None = None
        async for item in engine.stream_completion([{"role": "user", "content": "hi"}]):
            if isinstance(item, StreamChunk):
                chunks.append(item.text)
                if item.text == "first":
                    first_seen = True
                    gate.set()
            elif isinstance(item, CompletionResult):
                terminal = item

        assert first_seen
        assert chunks == ["first", " second"]
        assert terminal is not None
        assert terminal.content == "first second"

    async def test_agent_loop_yields_thinking_token_before_stream_ends(self):
        """AgentLoop must yield THINKING_TOKEN live while stream_completion is in flight."""
        gate = asyncio.Event()

        class GatedEngine:
            def engine_info(self) -> EngineInfo:
                return EngineInfo(engine_type="local", model_name="gated", n_ctx=32768)

            async def chat_completion(self, **kwargs: Any) -> CompletionResult:
                return CompletionResult(content="fallback")

            async def stream_completion(self, **kwargs: Any):
                yield StreamChunk(text="live-chunk")
                await asyncio.wait_for(gate.wait(), timeout=3.0)
                yield CompletionResult(content="live-chunk done")

        tools = ToolRegistry()
        safety = SafetyClassifier(SafetyConfig(mode="danger", blocked=[]))
        agent = AgentLoop(engine=GatedEngine(), tools=tools, safety=safety, config=AgentConfig())
        agent.initialize(SystemContext(hostname="h", distro="d", kernel="6", username="u"))

        seen_token = False
        seen_response = False
        async for ev in agent.handle_user_message("hello"):
            if ev.type == EventType.THINKING_TOKEN and ev.data == "live-chunk":
                seen_token = True
                gate.set()
            elif ev.type == EventType.RESPONSE:
                seen_response = True

        assert seen_token
        assert seen_response

    async def test_agent_loop_yields_tool_output_before_tool_completes(self):
        """TOOL_OUTPUT chunks must arrive live while a streaming tool is still running."""
        gate = asyncio.Event()

        class OneToolEngine:
            def __init__(self) -> None:
                self.calls = 0

            def engine_info(self) -> EngineInfo:
                return EngineInfo(engine_type="local", model_name="m", n_ctx=32768)

            async def chat_completion(self, **kwargs: Any) -> CompletionResult:
                self.calls += 1
                if self.calls == 1:
                    return CompletionResult(
                        tool_calls=[
                            ToolCall(id="1", name="execute_shell", arguments={"command": "x"})
                        ]
                    )
                return CompletionResult(content="done")

        tools = ToolRegistry()
        tools.register(
            ToolDefinition(
                name="execute_shell",
                description="sh",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
            ),
            AsyncMock(return_value=ToolResult(output="full")),
        )

        async def gated_stream(args: dict[str, Any], on_chunk):
            on_chunk("line1\n")
            await asyncio.wait_for(gate.wait(), timeout=3.0)
            on_chunk("line2\n")
            return ToolResult(output="line1\nline2\n", exit_code=0)

        tools.register_streaming("execute_shell", gated_stream)
        safety = SafetyClassifier(SafetyConfig(mode="danger", blocked=[]))
        agent = AgentLoop(engine=OneToolEngine(), tools=tools, safety=safety, config=AgentConfig())
        agent.initialize(SystemContext(hostname="h", distro="d", kernel="6", username="u"))

        chunks: list[str] = []
        async for ev in agent.handle_user_message("run", stream_output=True):
            if ev.type == EventType.TOOL_OUTPUT:
                chunks.append(ev.data)
                if ev.data == "line1\n":
                    gate.set()

        assert chunks == ["line1\n", "line2\n"]

    async def test_parallel_batch_exchanges_preserve_batch_order(self):
        """Even if the second parallel tool finishes before the first, exchanges
        must be appended in deterministic batch order."""
        tools = ToolRegistry()

        async def slow_tool(path: str = ".") -> ToolResult:
            if path == "slow":
                await asyncio.sleep(0.05)
            return ToolResult(output=f"out:{path}")

        tools.register(
            ToolDefinition(
                name="list_directory",
                description="ls",
                parameters={"type": "object", "properties": {"path": {"type": "string"}}},
            ),
            slow_tool,
        )
        safety = SafetyClassifier(SafetyConfig(mode="danger", blocked=[]))
        guard = RepetitionGuard()
        exchanges: list[str] = []

        await dispatch_tool_batch(
            [
                ToolCall(id="a", name="list_directory", arguments={"path": "slow"}),
                ToolCall(id="b", name="list_directory", arguments={"path": "fast"}),
            ],
            tools=tools,
            safety=safety,
            guard=guard,
            confirm_callback=None,
            append_exchange=lambda tc, content: exchanges.append(tc.id),
        )
        assert exchanges == ["a", "b"]


# ── 2. Per-session ToolContext isolation ────────────────────────────────────


class TestToolContextIsolation:
    async def test_concurrent_tasks_have_isolated_trackers_and_limits(self, tmp_path: Path):
        f1 = tmp_path / "a.txt"
        f1.write_text("hello\n")

        ctx_a = ToolContext()
        ctx_a.configure_limits(max_output_chars=500, read_file_lines=10)
        ctx_b = ToolContext()
        ctx_b.configure_limits(max_output_chars=9000, read_file_lines=500)

        results: dict[str, Any] = {}

        async def task_a():
            with ctx_a.activate():
                get_tracker().record_read(str(f1), truncated=True)
                await asyncio.sleep(0.02)
                allowed, _ = get_tracker().can_edit(str(f1))
                results["a_allowed"] = allowed
                results["a_limit"] = ctx_a.limits.max_output_chars

        async def task_b():
            with ctx_b.activate():
                await asyncio.sleep(0.01)
                # Must NOT see task_a's partial read!
                allowed, _ = get_tracker().can_edit(str(f1))
                results["b_allowed"] = allowed
                results["b_limit"] = ctx_b.limits.max_output_chars

        await asyncio.gather(task_a(), task_b())
        assert results["a_allowed"] is False
        assert results["b_allowed"] is True
        assert results["a_limit"] == 500
        assert results["b_limit"] == 9000


# ── 3. OS-level sandboxing ──────────────────────────────────────────────────


class TestSandbox:
    def test_off_mode_leaves_argv_unchanged(self, tmp_path: Path):
        argv = ["bash", "-c", "echo hi"]
        wrapped, err = wrap_command(argv, str(tmp_path), SandboxConfig(backend="off"))
        assert wrapped == argv
        assert err is None

    def test_bwrap_wraps_with_ro_root_writable_cwd_and_unshare_net(self, tmp_path: Path):
        extra = tmp_path / "extra"
        extra.mkdir()
        cfg = SandboxConfig(
            backend="bwrap",
            writable_paths=[str(extra)],
            allow_network=False,
        )
        with patch("natshell.safety.sandbox.shutil.which", return_value="/usr/bin/bwrap"):
            wrapped, err = wrap_command(["bash", "-c", "ls"], str(tmp_path), cfg)

        assert err is None
        assert wrapped[0] == "bwrap"
        assert "--ro-bind" in wrapped
        assert "--unshare-net" in wrapped
        assert "--bind" in wrapped
        assert str(extra.resolve()) in wrapped
        assert wrapped[-3:] == ["bash", "-c", "ls"]

    def test_bwrap_allow_network_omits_unshare_net(self, tmp_path: Path):
        cfg = SandboxConfig(backend="bwrap", allow_network=True)
        with patch("natshell.safety.sandbox.shutil.which", return_value="/usr/bin/bwrap"):
            wrapped, err = wrap_command(["bash", "-c", "ls"], str(tmp_path), cfg)
        assert err is None
        assert "--unshare-net" not in wrapped

    def test_seatbelt_generates_sbpl_profile(self, tmp_path: Path):
        cfg = SandboxConfig(backend="seatbelt", allow_network=False)
        with patch("natshell.safety.sandbox.shutil.which", return_value="/usr/bin/sandbox-exec"):
            wrapped, err = wrap_command(["bash", "-c", "ls"], str(tmp_path), cfg)
        assert err is None
        assert wrapped[0] == "sandbox-exec"
        assert wrapped[1] == "-p"
        assert "(deny network*)" in wrapped[2]
        assert str(tmp_path.resolve()) in wrapped[2]
        assert wrapped[-3:] == ["bash", "-c", "ls"]

    def test_strict_mode_errors_when_backend_missing(self, tmp_path: Path):
        cfg = SandboxConfig(backend="bwrap", strict=True)
        with patch("natshell.safety.sandbox.shutil.which", return_value=None):
            _, err = wrap_command(["bash", "-c", "ls"], str(tmp_path), cfg)
        assert err is not None
        assert "bwrap" in err

    def test_config_loads_sandbox_table(self, tmp_path: Path):
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text(
            '[safety.sandbox]\nbackend = "bwrap"\nallow_network = true\nstrict = true\n'
            'writable_paths = ["/var/tmp"]\n'
        )
        cfg = load_config(cfg_file)
        sc = cfg.safety.sandbox_config()
        assert sc.backend == "bwrap"
        assert sc.allow_network is True
        assert sc.strict is True
        assert sc.writable_paths == ["/var/tmp"]


# ── 4. Repo-root AGENTS.md discovery ────────────────────────────────────────


class TestAgentsMdDiscovery:
    def test_prefers_agents_md_over_claude_md(self, tmp_path: Path):
        (tmp_path / ".git").mkdir()
        (tmp_path / "CLAUDE.md").write_text("claude instructions")
        (tmp_path / "AGENTS.md").write_text("agents instructions")
        sub = tmp_path / "src" / "pkg"
        sub.mkdir(parents=True)

        found = find_project_instructions(sub)
        assert found == tmp_path / "AGENTS.md"
        loaded = load_project_instructions(sub)
        assert loaded is not None
        assert loaded.content == "agents instructions"

    def test_falls_back_to_claude_md_when_no_agents_md(self, tmp_path: Path):
        (tmp_path / ".git").mkdir()
        (tmp_path / "CLAUDE.md").write_text("claude only")
        loaded = load_project_instructions(tmp_path)
        assert loaded is not None
        assert loaded.source == tmp_path / "CLAUDE.md"

    def test_system_prompt_injects_project_instructions(self):
        ctx = SystemContext(hostname="h", distro="d", kernel="6", username="u")
        prompt = build_system_prompt(
            ctx,
            compact=False,
            project_instructions="Always run pytest.",
            project_instructions_path="/repo/AGENTS.md",
        )
        assert "<project_instructions>" in prompt
        assert "Always run pytest." in prompt
        assert "/repo/AGENTS.md" in prompt

        compact_prompt = build_system_prompt(
            ctx,
            compact=True,
            project_instructions="Always run pytest.",
        )
        assert "<project_instructions>" not in compact_prompt


# ── 5. Lifecycle hooks ──────────────────────────────────────────────────────


class TestLifecycleHooks:
    async def test_pre_tool_hook_exit_2_blocks_execution(self):
        runner = HookRunner(
            HooksConfig(
                pre_tool_use=[
                    HookRule(matcher="execute_shell", command='echo "forbidden" >&2; exit 2')
                ]
            )
        )
        res = await runner.run_pre_tool("execute_shell", {"command": "ls"})
        assert res.blocked is True
        assert "forbidden" in res.reason

        # Non-matching tool is allowed
        res_other = await runner.run_pre_tool("read_file", {"path": "a.py"})
        assert res_other.blocked is False

    async def test_pre_tool_hook_json_block(self):
        runner = HookRunner(
            HooksConfig(
                pre_tool_use=[
                    HookRule(
                        command='printf \'{"decision":"block","reason":"policy violation"}\''
                    )
                ]
            )
        )
        res = await runner.run_pre_tool("write_file", {"path": "x"})
        assert res.blocked is True
        assert res.reason == "policy violation"

    async def test_post_tool_hook_appends_feedback_in_dispatch(self):
        tools = ToolRegistry()
        tools.register(
            ToolDefinition(
                name="list_directory",
                description="ls",
                parameters={"type": "object", "properties": {}},
            ),
            AsyncMock(return_value=ToolResult(output="a.py")),
        )
        safety = SafetyClassifier(SafetyConfig(mode="danger", blocked=[]))
        guard = RepetitionGuard()
        runner = HookRunner(
            HooksConfig(post_tool_use=[HookRule(command='echo "lint: OK"')])
        )
        exchanges: list[str] = []
        await dispatch_tool_batch(
            [ToolCall(id="1", name="list_directory", arguments={})],
            tools=tools,
            safety=safety,
            guard=guard,
            confirm_callback=None,
            append_exchange=lambda tc, content: exchanges.append(content),
            hook_runner=runner,
        )
        assert len(exchanges) == 1
        assert "[Post-tool hook]" in exchanges[0]
        assert "lint: OK" in exchanges[0]

    def test_config_loads_hooks(self, tmp_path: Path):
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text(
            '[[hooks.pre_tool_use]]\nmatcher = "edit_file"\ncommand = "echo check"\ntimeout = 10\n'
            '[[hooks.post_tool_use]]\ncommand = "ruff check ."\n'
            '[[hooks.stop]]\ncommand = "echo done"\n'
        )
        cfg = load_config(cfg_file)
        assert isinstance(cfg.hooks, HooksConfig)
        assert len(cfg.hooks.pre_tool_use) == 1
        assert cfg.hooks.pre_tool_use[0].matcher == "edit_file"
        assert cfg.hooks.pre_tool_use[0].timeout == 10
        assert len(cfg.hooks.post_tool_use) == 1
        assert len(cfg.hooks.stop) == 1


# ── 6. MCP client manager ───────────────────────────────────────────────────


class TestMcpClientManager:
    async def test_direct_and_lazy_tool_registration_and_safety(self):
        mgr = McpClientManager()

        fake_session = AsyncMock()
        fake_block = MagicMock(text="mcp result text")
        fake_session.call_tool = AsyncMock(
            return_value=MagicMock(content=[fake_block], isError=False)
        )

        mgr._connected["docs"] = _ConnectedServer(
            config=McpServerConfig(
                name="docs", command="echo", lazy=False, requires_confirmation=True
            ),
            session=fake_session,
            tools=[
                {
                    "name": "search",
                    "description": "Search docs",
                    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                }
            ],
        )
        mgr._connected["big"] = _ConnectedServer(
            config=McpServerConfig(name="big", command="echo", lazy=True),
            session=fake_session,
            tools=[
                {
                    "name": "tool_a",
                    "description": "Tool A",
                    "parameters": {"type": "object", "properties": {}},
                },
                {
                    "name": "tool_b",
                    "description": "Tool B",
                    "parameters": {"type": "object", "properties": {}},
                },
            ],
        )

        registry = ToolRegistry()
        count = mgr.register_tools(registry)
        # 1 direct tool + 2 lazy meta-tools (mcp_list_tools, mcp_call_tool)
        assert count == 3
        assert "mcp_docs_search" in registry.tool_names
        assert "mcp_list_tools" in registry.tool_names
        assert "mcp_call_tool" in registry.tool_names

        # Fail-closed safety classification
        safety = SafetyClassifier(
            SafetyConfig(mode="confirm", blocked=[]),
            confirm_required=registry.confirm_required_tools(),
        )
        assert safety.classify_tool_call("mcp_docs_search", {"q": "hi"}) == Risk.CONFIRM
        assert safety.classify_tool_call("mcp_list_tools", {}) == Risk.SAFE
        assert (
            safety.classify_tool_call("mcp_call_tool", {"server": "big", "tool": "tool_a"})
            == Risk.CONFIRM
        )

        # Execute direct and lazy tools
        res1 = await registry.execute("mcp_docs_search", {"q": "hi"})
        assert res1.exit_code == 0
        assert res1.output == "mcp result text"

        res_list = await registry.execute("mcp_list_tools", {})
        assert "tool_a" in res_list.output and "tool_b" in res_list.output

        res_call = await registry.execute(
            "mcp_call_tool", {"server": "big", "tool": "tool_a", "arguments": {}}
        )
        assert res_call.exit_code == 0
        assert res_call.output == "mcp result text"

    def test_config_loads_mcp_servers(self, tmp_path: Path):
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text(
            '[mcp.servers.fs]\ncommand = "npx"\nargs = ["-y", "server-fs"]\n'
            'lazy = true\nrequires_confirmation = true\n'
        )
        cfg = load_config(cfg_file)
        assert len(cfg.mcp.servers) == 1
        srv = cfg.mcp.servers[0]
        assert srv.name == "fs"
        assert srv.command == "npx"
        assert srv.args == ["-y", "server-fs"]
        assert srv.lazy is True


# ── 7. Managed llama-server backend ─────────────────────────────────────────


class TestLlamaServerBackend:
    def test_build_argv_includes_jinja_ctx_and_gpu_flags(self):
        argv = build_llama_server_argv(
            "/usr/local/bin/llama-server",
            "/models/qwen3.5-9b.gguf",
            port=18080,
            n_ctx=32768,
            n_threads=8,
            n_gpu_layers=-1,
            main_gpu=1,
            extra_args=["--flash-attn"],
        )
        assert argv[0] == "/usr/local/bin/llama-server"
        assert "--jinja" in argv
        assert "-c" in argv and "32768" in argv
        assert "-ngl" in argv and "999" in argv
        assert "-mg" in argv and "1" in argv
        assert "--flash-attn" in argv

    async def test_llama_server_engine_lifecycle(self):
        fake_proc = MagicMock()
        fake_proc.poll.return_value = None
        fake_proc.returncode = 0

        fake_resp = MagicMock(status_code=200)
        fake_http_client = MagicMock()
        fake_http_client.__enter__.return_value = fake_http_client
        fake_http_client.__exit__.return_value = None
        fake_http_client.get.return_value = fake_resp

        with (
            patch(
                "natshell.inference.llama_server.find_llama_server",
                return_value="/usr/bin/llama-server",
            ),
            patch("natshell.inference.llama_server.subprocess.Popen", return_value=fake_proc),
            patch("natshell.inference.llama_server.httpx.Client", return_value=fake_http_client),
        ):
            engine = LlamaServerEngine("/tmp/qwen3.5-9b.gguf", n_ctx=32768)
            assert engine.engine_info().engine_type == "local"
            assert engine.engine_info().n_ctx == 32768
            await engine.close()
            fake_proc.terminate.assert_called_once()

    def test_config_loads_model_backend(self, tmp_path: Path):
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text(
            '[model]\nbackend = "llama-server"\nllama_server_bin = "/opt/llama-server"\n'
            'llama_server_args = ["--flash-attn"]\n'
        )
        cfg = load_config(cfg_file)
        assert cfg.model.backend == "llama-server"
        assert cfg.model.llama_server_bin == "/opt/llama-server"
        assert cfg.model.llama_server_args == ["--flash-attn"]
