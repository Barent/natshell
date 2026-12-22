"""Lifecycle hooks — user-configured shell commands on agent events.

Supports four lifecycle events configured under ``[hooks]`` in ``config.toml``:

* ``pre_tool_use``  — runs before a tool executes (after safety/confirm).
  Exit code ``2`` or JSON stdout ``{"decision": "block", "reason": "..."}``
  blocks the tool call and feeds the reason back to the model.
* ``post_tool_use`` — runs after a tool completes.  Any stdout (or JSON
  ``{"additional_context": "..."}``) is appended to the tool result so the
  model sees formatter/linter/test feedback immediately.
* ``stop``          — runs when an agent turn finishes.
* ``session_start`` — runs when a session initializes.

Each hook receives a JSON event payload on ``stdin`` and runs with the same
sensitive-variable-filtered environment as ``execute_shell``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

from natshell.platform import is_windows
from natshell.tools.execute_shell import _filtered_env

logger = logging.getLogger(__name__)

# Maximum bytes of hook stdout fed back to the model
_MAX_HOOK_OUTPUT_CHARS = 2000


@dataclass
class HookRule:
    """A single lifecycle hook entry."""

    command: str
    matcher: str = ""  # Optional regex matched against tool_name
    timeout: int = 15

    def matches(self, tool_name: str = "") -> bool:
        """Return True if this hook applies to *tool_name*."""
        if not self.matcher:
            return True
        try:
            return bool(re.search(self.matcher, tool_name))
        except re.error:
            logger.warning("Invalid hook matcher regex %r — skipping", self.matcher)
            return False


@dataclass
class HooksConfig:
    """Collection of configured lifecycle hooks by event."""

    pre_tool_use: list[HookRule] = field(default_factory=list)
    post_tool_use: list[HookRule] = field(default_factory=list)
    stop: list[HookRule] = field(default_factory=list)
    session_start: list[HookRule] = field(default_factory=list)

    @property
    def has_any(self) -> bool:
        return bool(
            self.pre_tool_use
            or self.post_tool_use
            or self.stop
            or self.session_start
        )


@dataclass
class HookResult:
    """Aggregated outcome from running matching hooks for one event."""

    blocked: bool = False
    reason: str = ""
    additional_context: str = ""


def _parse_hook_json(stdout: str) -> dict[str, Any] | None:
    """Parse stdout as a JSON object if it looks like one, else None."""
    text = stdout.strip()
    if not text.startswith("{"):
        return None
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except (json.JSONDecodeError, ValueError):
        return None


async def _exec_hook(
    rule: HookRule,
    payload: dict[str, Any],
) -> tuple[int, str, str]:
    """Run one hook command with JSON *payload* on stdin."""
    env = _filtered_env()
    env["NATSHELL_HOOK_EVENT"] = str(payload.get("event", ""))
    if payload.get("tool_name"):
        env["NATSHELL_TOOL_NAME"] = str(payload["tool_name"])

    if is_windows():
        argv = ["powershell", "-NoProfile", "-NonInteractive", "-Command", rule.command]
    else:
        argv = ["bash", "-c", rule.command]

    stdin_bytes = json.dumps(payload, default=str).encode("utf-8")
    timeout = max(1, min(int(rule.timeout or 15), 120))

    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd=os.getcwd(),
        )
        stdout_b, stderr_b = await asyncio.wait_for(
            proc.communicate(input=stdin_bytes),
            timeout=timeout,
        )
        return (
            proc.returncode or 0,
            stdout_b.decode("utf-8", errors="replace"),
            stderr_b.decode("utf-8", errors="replace"),
        )
    except asyncio.TimeoutError:
        try:
            proc.kill()
            await proc.wait()
        except Exception:
            pass
        logger.warning("Hook timed out after %ds: %s", timeout, rule.command)
        return 124, "", f"Hook timed out after {timeout}s"
    except Exception as exc:
        logger.warning("Hook execution failed (%s): %s", rule.command, exc)
        return 1, "", str(exc)


class HookRunner:
    """Executes configured lifecycle hooks safely without breaking the loop."""

    def __init__(self, config: HooksConfig | None = None) -> None:
        self.config = config or HooksConfig()

    async def run_pre_tool(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> HookResult:
        """Run matching ``pre_tool_use`` hooks. Stops on first block."""
        if not self.config.pre_tool_use:
            return HookResult()

        payload = {
            "event": "pre_tool_use",
            "tool_name": tool_name,
            "arguments": arguments,
            "cwd": os.getcwd(),
        }
        notes: list[str] = []
        for rule in self.config.pre_tool_use:
            if not rule.matches(tool_name):
                continue
            rc, stdout, stderr = await _exec_hook(rule, payload)
            parsed = _parse_hook_json(stdout)
            if parsed is not None:
                if parsed.get("decision") == "block":
                    reason = str(parsed.get("reason") or stderr.strip() or "Blocked by hook")
                    return HookResult(blocked=True, reason=reason)
                ctx = parsed.get("additional_context")
                if isinstance(ctx, str) and ctx.strip():
                    notes.append(ctx.strip())
                continue

            if rc == 2:
                reason = (stderr.strip() or stdout.strip() or "Blocked by pre_tool_use hook")
                return HookResult(blocked=True, reason=reason)
            if rc != 0:
                logger.warning(
                    "pre_tool_use hook exited %d (non-blocking): %s",
                    rc,
                    stderr.strip() or rule.command,
                )
            elif stdout.strip():
                notes.append(stdout.strip())

        combined = "\n".join(notes)[:_MAX_HOOK_OUTPUT_CHARS]
        return HookResult(blocked=False, additional_context=combined)

    async def run_post_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        exit_code: int,
        output: str,
        error: str,
    ) -> HookResult:
        """Run matching ``post_tool_use`` hooks and collect feedback text."""
        if not self.config.post_tool_use:
            return HookResult()

        payload = {
            "event": "post_tool_use",
            "tool_name": tool_name,
            "arguments": arguments,
            "exit_code": exit_code,
            "output": output[:4000],
            "error": error[:2000],
            "cwd": os.getcwd(),
        }
        notes: list[str] = []
        for rule in self.config.post_tool_use:
            if not rule.matches(tool_name):
                continue
            rc, stdout, stderr = await _exec_hook(rule, payload)
            parsed = _parse_hook_json(stdout)
            if parsed is not None:
                ctx = parsed.get("additional_context")
                if isinstance(ctx, str) and ctx.strip():
                    notes.append(ctx.strip())
                continue
            text = stdout.strip() or (stderr.strip() if rc != 0 else "")
            if text:
                notes.append(text)

        combined = "\n".join(notes)[:_MAX_HOOK_OUTPUT_CHARS]
        return HookResult(additional_context=combined)

    async def run_stop(self, steps_used: int, final_response: str = "") -> HookResult:
        """Run ``stop`` hooks when an agent turn finishes."""
        if not self.config.stop:
            return HookResult()

        payload = {
            "event": "stop",
            "steps_used": steps_used,
            "final_response": final_response[:4000],
            "cwd": os.getcwd(),
        }
        notes: list[str] = []
        for rule in self.config.stop:
            rc, stdout, stderr = await _exec_hook(rule, payload)
            if stdout.strip():
                notes.append(stdout.strip())
            elif rc != 0 and stderr.strip():
                logger.warning("stop hook exited %d: %s", rc, stderr.strip())
        return HookResult(additional_context="\n".join(notes)[:_MAX_HOOK_OUTPUT_CHARS])

    async def run_session_start(self, cwd: str | None = None) -> HookResult:
        """Run ``session_start`` hooks."""
        if not self.config.session_start:
            return HookResult()

        payload = {
            "event": "session_start",
            "cwd": cwd or os.getcwd(),
        }
        notes: list[str] = []
        for rule in self.config.session_start:
            rc, stdout, stderr = await _exec_hook(rule, payload)
            if stdout.strip():
                notes.append(stdout.strip())
            elif rc != 0 and stderr.strip():
                logger.warning("session_start hook exited %d: %s", rc, stderr.strip())
        return HookResult(additional_context="\n".join(notes)[:_MAX_HOOK_OUTPUT_CHARS])
