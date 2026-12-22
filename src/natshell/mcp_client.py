"""MCP (Model Context Protocol) client manager for NatShell.

Connects to external stdio MCP servers configured under ``[mcp.servers.<name>]``
in ``config.toml`` and registers their tools into NatShell's :class:`ToolRegistry`.

Designed for local-first models:
* Fail-closed by default (``requires_confirmation = true`` on remote tools).
* Supports ``lazy = true`` per server so large MCP tool catalogs do not bloat
  small 4K–16K context windows — lazy servers are accessed via two tiny
  meta-tools (``mcp_list_tools`` and ``mcp_call_tool``) instead of injecting
  every schema into the system prompt.
* Gracefully degrades when the optional ``mcp`` package is not installed.
"""

from __future__ import annotations

import asyncio
import logging
import re
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from natshell.tools.registry import ToolDefinition, ToolRegistry, ToolResult

logger = logging.getLogger(__name__)

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _sanitize_name(raw: str) -> str:
    return _SAFE_NAME_RE.sub("_", raw).strip("_") or "tool"


@dataclass
class McpServerConfig:
    """Configuration for one external stdio MCP server."""

    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    lazy: bool = False
    requires_confirmation: bool = True
    timeout: int = 30


@dataclass
class _ConnectedServer:
    config: McpServerConfig
    session: Any  # mcp.ClientSession
    tools: list[dict[str, Any]] = field(default_factory=list)


def _extract_mcp_result(response: Any) -> ToolResult:
    """Convert an MCP ``CallToolResult`` into a NatShell :class:`ToolResult`."""
    content_blocks = getattr(response, "content", None) or []
    is_error = bool(getattr(response, "isError", False))

    parts: list[str] = []
    for block in content_blocks:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            parts.append(text)
        elif isinstance(block, dict) and isinstance(block.get("text"), str):
            parts.append(block["text"])
        else:
            parts.append(str(block))

    joined = "\n".join(parts)
    if is_error:
        return ToolResult(output="", error=joined or "MCP tool returned an error", exit_code=1)
    return ToolResult(output=joined, exit_code=0)


class McpClientManager:
    """Lifecycle manager for external MCP server connections."""

    def __init__(self, servers: list[McpServerConfig] | None = None) -> None:
        self._configs: list[McpServerConfig] = [
            s for s in (servers or []) if s.enabled and s.command
        ]
        self._stack = AsyncExitStack()
        self._connected: dict[str, _ConnectedServer] = {}
        self._closed = False

    @property
    def connected_servers(self) -> list[str]:
        return list(self._connected.keys())

    async def connect_all(self) -> list[str]:
        """Connect to all enabled MCP servers.

        Returns a list of warning/error strings for any servers that failed
        to start (never raises so NatShell startup stays resilient).
        """
        if not self._configs:
            return []

        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError:
            msg = (
                "MCP servers are configured but the 'mcp' package is not installed. "
                "Install with: pip install 'natshell[mcp]'"
            )
            logger.warning(msg)
            return [msg]

        errors: list[str] = []
        for cfg in self._configs:
            try:
                params = StdioServerParameters(
                    command=cfg.command,
                    args=cfg.args,
                    env=cfg.env or None,
                )
                read_stream, write_stream = await asyncio.wait_for(
                    self._stack.enter_async_context(stdio_client(params)),
                    timeout=cfg.timeout,
                )
                session = await self._stack.enter_async_context(
                    ClientSession(read_stream, write_stream)
                )
                await asyncio.wait_for(session.initialize(), timeout=cfg.timeout)
                listed = await asyncio.wait_for(session.list_tools(), timeout=cfg.timeout)
                raw_tools = getattr(listed, "tools", None) or []
                tool_dicts: list[dict[str, Any]] = []
                for t in raw_tools:
                    schema = getattr(t, "inputSchema", None) or {
                        "type": "object",
                        "properties": {},
                    }
                    tool_dicts.append(
                        {
                            "name": getattr(t, "name", ""),
                            "description": getattr(t, "description", "") or "",
                            "parameters": schema,
                        }
                    )
                self._connected[cfg.name] = _ConnectedServer(
                    config=cfg, session=session, tools=tool_dicts
                )
                logger.info(
                    "Connected to MCP server %r (%d tools, lazy=%s)",
                    cfg.name,
                    len(tool_dicts),
                    cfg.lazy,
                )
            except Exception as exc:
                msg = f"Failed to connect to MCP server '{cfg.name}': {exc}"
                logger.warning(msg)
                errors.append(msg)

        return errors

    async def call_tool(
        self, server_name: str, tool_name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        """Invoke *tool_name* on a connected MCP server."""
        conn = self._connected.get(server_name)
        if conn is None:
            return ToolResult(
                error=f"MCP server '{server_name}' is not connected.",
                exit_code=1,
            )
        try:
            response = await asyncio.wait_for(
                conn.session.call_tool(tool_name, arguments),
                timeout=conn.config.timeout,
            )
            return _extract_mcp_result(response)
        except asyncio.TimeoutError:
            return ToolResult(
                error=(
                    f"MCP tool '{server_name}.{tool_name}' timed out after "
                    f"{conn.config.timeout}s."
                ),
                exit_code=124,
            )
        except Exception as exc:
            return ToolResult(
                error=f"MCP tool '{server_name}.{tool_name}' failed: {exc}",
                exit_code=1,
            )

    def register_tools(self, registry: ToolRegistry) -> int:
        """Register connected MCP tools into *registry*.

        Non-lazy servers register each tool as ``mcp_<server>_<tool>``.
        Lazy servers are exposed via ``mcp_list_tools`` + ``mcp_call_tool`` so
        they consume only 2 tool slots regardless of catalog size.

        Returns the number of tool definitions registered.
        """
        registered = 0
        has_lazy = False

        for server_name, conn in self._connected.items():
            if conn.config.lazy:
                has_lazy = True
                continue

            safe_server = _sanitize_name(server_name)
            for t in conn.tools:
                remote_name = t["name"]
                if not remote_name:
                    continue
                reg_name = f"mcp_{safe_server}_{_sanitize_name(remote_name)}"
                defn = ToolDefinition(
                    name=reg_name,
                    description=f"[MCP:{server_name}] {t['description']}".strip(),
                    parameters=t["parameters"],
                    requires_confirmation=conn.config.requires_confirmation,
                )

                def _make_handler(srv: str, tname: str):
                    async def _handler(**kwargs: Any) -> ToolResult:
                        return await self.call_tool(srv, tname, kwargs)

                    return _handler

                registry.register(defn, _make_handler(server_name, remote_name))
                registered += 1

        if has_lazy:
            self._register_lazy_meta_tools(registry)
            registered += 2

        return registered

    def _register_lazy_meta_tools(self, registry: ToolRegistry) -> None:
        """Register ``mcp_list_tools`` and ``mcp_call_tool`` for lazy servers."""
        lazy_names = [
            name for name, conn in self._connected.items() if conn.config.lazy
        ]

        async def _list_tools(server: str = "") -> ToolResult:
            lines: list[str] = []
            targets = [server] if server else lazy_names
            for srv in targets:
                conn = self._connected.get(srv)
                if conn is None:
                    lines.append(f"Server '{srv}' not found.")
                    continue
                lines.append(f"## MCP Server: {srv}")
                for t in conn.tools:
                    lines.append(f"- {t['name']}: {t['description']}")
            return ToolResult(output="\n".join(lines) or "(no lazy MCP tools)")

        async def _call_tool(
            server: str, tool: str, arguments: dict[str, Any] | None = None
        ) -> ToolResult:
            return await self.call_tool(server, tool, arguments or {})

        registry.register(
            ToolDefinition(
                name="mcp_list_tools",
                description=(
                    f"List available tools on lazy MCP servers ({', '.join(lazy_names)})."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "server": {
                            "type": "string",
                            "description": "Optional server name to filter by.",
                        }
                    },
                },
                requires_confirmation=False,
            ),
            _list_tools,
        )
        registry.register(
            ToolDefinition(
                name="mcp_call_tool",
                description=(
                    f"Call a tool on a lazy MCP server ({', '.join(lazy_names)}). "
                    "Use mcp_list_tools first to discover tool names and parameters."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "server": {"type": "string", "description": "MCP server name."},
                        "tool": {"type": "string", "description": "Tool name on the server."},
                        "arguments": {
                            "type": "object",
                            "description": "JSON arguments for the tool.",
                        },
                    },
                    "required": ["server", "tool"],
                },
                requires_confirmation=True,
            ),
            _call_tool,
        )

    async def close(self) -> None:
        """Close all connected MCP server sessions cleanly."""
        if self._closed:
            return
        self._closed = True
        self._connected.clear()
        try:
            await self._stack.aclose()
        except Exception:
            logger.debug("Error closing MCP client stack", exc_info=True)
