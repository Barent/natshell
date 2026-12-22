"""Per-session ToolContext — isolates mutable tool state across concurrent loops.

Historically, tools shared process-global mutable state:
- ``execute_shell`` output truncation limits and step-scaling baseline
- ``read_file`` default line limits
- ``edit_file`` preview limits
- ``FileReadTracker`` read/partial state
- OS sandbox configuration

``ToolContext`` packages all of these into a per-session container bound to
the current asyncio task via :class:`contextvars.ContextVar`.  When an
``AgentLoop`` activates its ``ToolContext``, every tool call made within that
task reads its own isolated limits, file tracker, and sandbox config —
enabling concurrent sessions, subagents, or daemon workers without state
bleeding across tasks.

When no ``ToolContext`` is active (e.g. direct unit tests or standalone tool
invocations), tools transparently fall back to their historical module-level
defaults.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator

from natshell.tools.file_tracker import FileReadTracker
from natshell.tools.limits import ToolLimits

_MIN_OUTPUT_CHARS = 200


@dataclass
class ToolContext:
    """Isolated runtime state for one agent session or subagent."""

    limits: ToolLimits = field(default_factory=ToolLimits)
    base_max_output_chars: int = 4000
    file_tracker: FileReadTracker = field(default_factory=FileReadTracker)
    sandbox_config: Any = None  # SandboxConfig | None (avoids circular import)

    def configure_limits(self, max_output_chars: int, read_file_lines: int) -> None:
        """Set context-scaled baseline limits for this session."""
        clamped = max(_MIN_OUTPUT_CHARS, max_output_chars)
        self.base_max_output_chars = clamped
        self.limits.max_output_chars = clamped
        self.limits.read_file_lines = read_file_lines

    def apply_step_scaling(self, step: int, max_steps: int) -> None:
        """Progressively tighten output limits for this session only."""
        if max_steps <= 0:
            return
        scale = max(0.3, 1.0 - 0.7 * (step / max_steps))
        self.limits.max_output_chars = max(
            _MIN_OUTPUT_CHARS, int(self.base_max_output_chars * scale)
        )

    def reset_tracker(self) -> None:
        """Clear this session's file read tracking state."""
        self.file_tracker.clear()

    @contextmanager
    def activate(self) -> Iterator[ToolContext]:
        """Bind this ToolContext to the current asyncio task / thread."""
        token = _current_context.set(self)
        try:
            yield self
        finally:
            _current_context.reset(token)


_current_context: ContextVar[ToolContext | None] = ContextVar(
    "natshell_tool_context", default=None
)


def set_tool_context(ctx: ToolContext) -> Any:
    """Bind *ctx* as the active ToolContext and return the ContextVar token."""
    return _current_context.set(ctx)


def reset_tool_context(token: Any) -> None:
    """Restore the previous ToolContext using *token*."""
    _current_context.reset(token)


def get_tool_context() -> ToolContext | None:
    """Return the active per-session ToolContext, or None if none is bound."""
    return _current_context.get()
