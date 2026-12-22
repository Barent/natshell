"""Tests for OS sandbox escape hatches (per-command unsandboxed retry/sudo + /sandbox command)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from natshell.agent.repetition_guard import RepetitionGuard
from natshell.agent.tool_dispatch import dispatch_tool_call
from natshell.commands import handle_sandbox
from natshell.config import SafetyConfig
from natshell.inference.engine import ToolCall
from natshell.safety.classifier import SafetyClassifier
from natshell.safety.sandbox import (
    SandboxConfig,
    is_sandbox_active,
    is_sandbox_permission_error,
    is_unsandboxed,
    unsandboxed,
    wrap_command,
)
from natshell.tools.context import ToolContext
from natshell.tools.registry import ToolDefinition, ToolRegistry, ToolResult


class TestSandboxBypassPrimitive:
    def test_unsandboxed_context_manager_bypasses_and_restores(self, tmp_path):
        cfg = SandboxConfig(backend="bwrap")
        with patch("shutil.which", return_value="/usr/bin/bwrap"):
            wrapped, err = wrap_command(["bash", "-c", "id"], str(tmp_path), cfg)
            assert err is None
            assert wrapped[0] == "bwrap"
            assert is_sandbox_active(cfg) is True

            with unsandboxed():
                assert is_unsandboxed() is True
                assert is_sandbox_active(cfg) is False
                bypassed, err2 = wrap_command(["bash", "-c", "id"], str(tmp_path), cfg)
                assert err2 is None
                assert bypassed == ["bash", "-c", "id"]

            assert is_unsandboxed() is False
            assert is_sandbox_active(cfg) is True

    def test_is_sandbox_permission_error(self):
        assert is_sandbox_permission_error(0, "Read-only file system") is False
        assert is_sandbox_permission_error(1, "") is False
        assert is_sandbox_permission_error(
            1, "touch: cannot touch '/etc/foo': Read-only file system"
        ) is True
        assert is_sandbox_permission_error(
            1, "sudo: effective uid is not 0, is /usr/bin/sudo on a nosuid fs"
        ) is True
        assert is_sandbox_permission_error(1, "curl: (7) Network is unreachable") is True
        assert is_sandbox_permission_error(1, "syntax error near unexpected token") is False


def _make_shell_registry(handler):
    reg = ToolRegistry()
    reg.register(
        ToolDefinition(
            name="execute_shell",
            description="shell",
            parameters={
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        ),
        handler,
    )
    return reg


class TestDispatchSandboxEscape:
    async def test_sudo_in_sandbox_requires_unsandboxed_approval(self):
        seen_unsandboxed: list[bool] = []
        prompted_cmds: list[str] = []

        async def fake_shell(command: str) -> ToolResult:
            seen_unsandboxed.append(is_unsandboxed())
            return ToolResult(output="ok", exit_code=0)

        async def approve(tc: ToolCall) -> bool:
            prompted_cmds.append(tc.arguments["command"])
            return True

        reg = _make_shell_registry(fake_shell)
        safety = SafetyClassifier(SafetyConfig(mode="danger", blocked=[]))
        guard = RepetitionGuard()
        exchanges: list[tuple[ToolCall, str]] = []

        ctx = ToolContext(sandbox_config=SandboxConfig(backend="bwrap"))
        with ctx.activate():
            tc = ToolCall(id="1", name="execute_shell", arguments={"command": "sudo apt update"})
            out = await dispatch_tool_call(
                tc,
                tools=reg,
                safety=safety,
                guard=guard,
                confirm_callback=approve,
                append_exchange=lambda c, r: exchanges.append((c, r)),
            )

        assert prompted_cmds == ["[UNSANDBOXED] sudo apt update"]
        assert seen_unsandboxed == [True]
        assert is_unsandboxed() is False
        assert out.tool_result is not None and out.tool_result.exit_code == 0

    async def test_sudo_in_sandbox_blocked_without_confirm_callback(self):
        called = False

        async def fake_shell(command: str) -> ToolResult:
            nonlocal called
            called = True
            return ToolResult(output="ok", exit_code=0)

        reg = _make_shell_registry(fake_shell)
        safety = SafetyClassifier(SafetyConfig(mode="danger", blocked=[]))
        guard = RepetitionGuard()
        exchanges: list[tuple[ToolCall, str]] = []

        ctx = ToolContext(sandbox_config=SandboxConfig(backend="bwrap"))
        with ctx.activate():
            tc = ToolCall(id="1", name="execute_shell", arguments={"command": "sudo apt update"})
            await dispatch_tool_call(
                tc,
                tools=reg,
                safety=safety,
                guard=guard,
                confirm_callback=None,
                append_exchange=lambda c, r: exchanges.append((c, r)),
            )

        assert called is False
        assert "BLOCKED" in exchanges[0][1]

    async def test_post_exec_sandbox_error_offers_unsandboxed_retry(self):
        attempts: list[bool] = []
        prompted: list[str] = []

        async def fake_shell(command: str) -> ToolResult:
            unsb = is_unsandboxed()
            attempts.append(unsb)
            if not unsb:
                return ToolResult(error="Read-only file system", exit_code=1)
            return ToolResult(output="written", exit_code=0)

        async def approve(tc: ToolCall) -> bool:
            prompted.append(tc.arguments["command"])
            return True

        reg = _make_shell_registry(fake_shell)
        safety = SafetyClassifier(SafetyConfig(mode="confirm", blocked=[]))
        guard = RepetitionGuard()
        exchanges: list[tuple[ToolCall, str]] = []

        ctx = ToolContext(sandbox_config=SandboxConfig(backend="bwrap"))
        with ctx.activate():
            tc = ToolCall(id="1", name="execute_shell", arguments={"command": "touch /etc/test"})
            out = await dispatch_tool_call(
                tc,
                tools=reg,
                safety=safety,
                guard=guard,
                confirm_callback=approve,
                append_exchange=lambda c, r: exchanges.append((c, r)),
            )

        assert attempts == [False, True]
        assert prompted == ["[RETRY UNSANDBOXED] touch /etc/test"]
        assert out.tool_result is not None and out.tool_result.output == "written"


class TestSandboxSlashCommand:
    def test_sandbox_toggle_off_on_and_net(self):
        agent = MagicMock()
        agent.tool_context = ToolContext(sandbox_config=SandboxConfig(backend="bwrap"))
        conv = MagicMock()

        handle_sandbox(agent, conv, "off")
        assert agent.tool_context.sandbox_config.backend == "off"

        handle_sandbox(agent, conv, "on")
        assert agent.tool_context.sandbox_config.backend == "bwrap"

        handle_sandbox(agent, conv, "net on")
        assert agent.tool_context.sandbox_config.allow_network is True

        handle_sandbox(agent, conv, "net off")
        assert agent.tool_context.sandbox_config.allow_network is False

        handle_sandbox(agent, conv, "seatbelt")
        assert agent.tool_context.sandbox_config.backend == "seatbelt"

        handle_sandbox(agent, conv, "status")
        assert conv.mount.call_count == 6
