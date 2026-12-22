"""Standalone slash-command handlers extracted from app.py."""

from __future__ import annotations

from textual.containers import ScrollableContainer

from natshell.agent.loop import AgentLoop
from natshell.ui import clipboard
from natshell.ui.widgets import HelpMessage, SystemMessage, _escape


def show_help(conversation: ScrollableContainer) -> None:
    """Show available slash commands."""
    help_text = (
        "[bold]Available Commands[/]\n\n"
        "  [bold cyan]/help[/]                  Show this help message\n"
        "  [bold cyan]/skills[/]               List available skills\n"
        "  [bold cyan]/skills show <name>[/]   Show a skill's full instructions\n"
        "  [bold cyan]/skills enable <name>[/] Enable a skill\n"
        "  [bold cyan]/skills disable <name>[/] Disable a skill\n"
        "  [bold cyan]/clear[/]                 Clear chat and model context\n"
        "  [bold cyan]/compact[/]               Compact context, keeping key facts\n"
        "  [bold cyan]/cmd <command>[/]         Execute a shell command directly\n"
        "  [bold cyan]/exeplan <file>[/]        Preview a multi-step plan\n"
        "  [bold cyan]/exeplan run <file>[/]    Execute all plan steps\n"
        "  [bold cyan]/plan <description>[/]    Generate a multi-step plan\n"
        "  [bold cyan]/model[/]                 Show current engine/model info\n"
        "  [bold cyan]/model list[/]            List models on remote server\n"
        "  [bold cyan]/model use <name>[/]      Switch to a remote model\n"
        "  [bold cyan]/model switch[/]          Switch local model (or Ctrl+P)\n"
        "  [bold cyan]/model local[/]           Switch back to local model\n"
        "  [bold cyan]/model default <name>[/]  Save default remote model\n"
        "  [bold cyan]/model download[/]         Download a bundled model tier\n"
        "  [bold cyan]/profile[/]               List configuration profiles\n"
        "  [bold cyan]/profile <name>[/]        Apply a configuration profile\n"
        "  [bold cyan]/keys[/]                  Show keyboard shortcuts\n"
        "  [bold cyan]/history[/]               Show conversation context size\n"
        "  [bold cyan]/memory[/]                Show working memory content\n"
        "  [bold cyan]/memory reload[/]         Re-read agents.md from disk\n"
        "  [bold cyan]/memory clear[/]          Clear working memory file\n"
        "  [bold cyan]/memory path[/]           Show memory file path\n"
        "  [bold cyan]/undo[/]                  Undo last file edit or write\n"
        "  [bold cyan]/sandbox [on|off|...][/] Toggle or inspect OS sandboxing\n"
        "  [bold cyan]/save [name][/]           Save current session\n"
        "  [bold cyan]/load [id][/]             Load a saved session\n"
        "  [bold cyan]/sessions[/]              List saved sessions\n"
        "  [bold cyan]/exit[/]                  Exit NatShell (or type exit)\n\n"
        "[bold]Copy & Paste[/]\n\n"
        "  Drag to select text, then [bold cyan]Ctrl+C[/] to copy.\n"
        "  Click [bold cyan]\U0001f4cb[/] on any message to copy it.\n"
        "  [bold cyan]Ctrl+E[/] or [bold cyan]\U0001f4cb Copy Chat[/] to copy entire chat.\n"
        "  [bold cyan]Ctrl+Shift+V[/] or terminal paste to paste.\n"
        f"  Clipboard: [bold cyan]{clipboard.backend_name()}[/]\n\n"
        "[dim]Tip: Use /cmd when you know the exact command to run.[/]"
    )
    conversation.mount(HelpMessage(help_text))


async def compact_chat(agent: AgentLoop, conversation: ScrollableContainer) -> None:
    """Compact conversation context, keeping key facts."""
    # Dry-run to preview what will happen
    preview = await agent.compact_now(dry_run=True)
    if not preview["compacted"]:
        conversation.mount(SystemMessage("Nothing to compact — conversation is too short."))
        return

    # Actually compact (may invoke the LLM summarizer tier when enabled —
    # R2-5 — and falls back to the extractive summary on failure)
    stats = await agent.compact_now()

    conversation.remove_children()
    saved_tokens = stats["before_tokens"] - stats["after_tokens"]
    dropped_msgs = stats["before_msgs"] - stats["after_msgs"]
    summary_lines = [
        "[bold]Context compacted[/]\n",
        f"  Messages: {stats['before_msgs']} \u2192 {stats['after_msgs']}"
        f" ({dropped_msgs} dropped)",
        f"  Tokens:   ~{stats['before_tokens']} \u2192 ~{stats['after_tokens']}"
        f" (~{saved_tokens} freed)",
    ]
    if stats["summary"]:
        summary_lines.append(f"\n[dim]Preserved facts:[/]\n{_escape(stats['summary'])}")
    conversation.mount(SystemMessage("\n".join(summary_lines)))


def show_history_info(agent: AgentLoop, conversation: ScrollableContainer) -> None:
    """Show conversation context size and context window usage."""
    msg_count = len(agent.messages)
    char_count = sum(len(str(m.get("content", ""))) for m in agent.messages)

    parts = [f"Conversation: {msg_count} messages, ~{char_count} chars"]

    cm = agent._context_manager
    if cm:
        used = cm.estimate_tokens(agent.messages)
        budget = cm.context_budget
        pct = min(100, int(used / budget * 100)) if budget > 0 else 0
        bar_len = 20
        filled = int(bar_len * pct / 100)
        bar = "\u2588" * filled + "\u2591" * (bar_len - filled)

        if pct >= 90:
            color = "red"
        elif pct >= 70:
            color = "yellow"
        else:
            color = "green"

        parts.append(f"  Context: [{color}]{bar}[/] {pct}% ({used}/{budget} tokens)")

        if cm.trimmed_count > 0:
            parts.append(f"  Trimmed: {cm.trimmed_count} messages compressed")

    conversation.mount(SystemMessage("\n".join(parts)))


def show_memory(
    agent: AgentLoop,
    conversation: ScrollableContainer,
    subcommand: str = "",
) -> None:
    """Handle /memory subcommands."""
    from pathlib import Path

    from natshell.agent.working_memory import (
        effective_memory_chars,
        find_memory_file,
        load_working_memory,
        memory_file_path,
        should_inject_memory,
    )

    sub = subcommand.strip().lower()

    if sub == "path":
        path = memory_file_path(Path.cwd())
        exists = path.is_file()
        status = "exists" if exists else "does not exist yet"
        conversation.mount(SystemMessage(f"Memory path: {path} ({status})"))
        return

    if sub == "clear":
        path = find_memory_file(Path.cwd())
        if path is None:
            conversation.mount(SystemMessage("No memory file found — nothing to clear."))
            return
        try:
            path.write_text("", encoding="utf-8")
            agent.reload_working_memory()
            conversation.mount(SystemMessage(f"Cleared: {path}"))
        except OSError as exc:
            conversation.mount(SystemMessage(f"Error clearing memory: {exc}"))
        return

    if sub == "reload":
        content = agent.reload_working_memory()
        if content:
            conversation.mount(SystemMessage(
                f"[bold]Memory reloaded[/] ({len(content)} chars)\n\n"
                f"{_escape(content[:2000])}"
            ))
        else:
            conversation.mount(SystemMessage(
                "No working memory found (or context too small to inject)."
            ))
        return

    # Default: show current memory
    try:
        n_ctx = agent.engine.engine_info().n_ctx or 4096
    except (AttributeError, TypeError):
        n_ctx = 4096

    budget = effective_memory_chars(n_ctx)
    mem = load_working_memory(Path.cwd(), max_chars=budget)
    if mem is None:
        target = memory_file_path(Path.cwd())
        conversation.mount(SystemMessage(
            f"No working memory found.\n"
            f"The agent will create it at: {target}\n"
            f"Or create it yourself: write anything to that file."
        ))
        return

    injected = should_inject_memory(n_ctx)
    status = "injected into prompt" if injected else f"NOT injected (n_ctx={n_ctx} < 16384)"
    scope = "project-local" if mem.is_project_local else "global"
    lines = [
        f"[bold]Working Memory[/] ({scope}, {len(mem.content)}/{budget} chars, {status})",
        f"  Source: {mem.source}",
        "",
        _escape(mem.content[:2000]),
    ]
    if len(mem.content) > 2000:
        lines.append(f"\n[dim]... ({len(mem.content) - 2000} more chars)[/]")
    conversation.mount(SystemMessage("\n".join(lines)))


def show_skills(
    skill_registry: object,
    conversation: ScrollableContainer,
    args: str = "",
    config: object = None,
) -> None:
    """Handle /skills subcommands."""
    from natshell.skills import SkillRegistry

    if not isinstance(skill_registry, SkillRegistry):
        conversation.mount(SystemMessage("Skill system not initialized."))
        return

    args = args.strip()

    if not args:
        rows = []
        for s in sorted(skill_registry.all(), key=lambda x: x.name):
            state = "disabled" if s.name in skill_registry._disabled else "enabled"
            rows.append(f"  {s.name:<16} [{s.source:<7}] {state:<8} {s.description}")
        text = "Available skills:\n" + ("\n".join(rows) if rows else "  (none)")
        conversation.mount(SystemMessage(text))
        return

    parts = args.split(maxsplit=1)
    sub = parts[0].lower()
    name = parts[1].strip() if len(parts) > 1 else ""

    if sub == "show":
        if not name:
            conversation.mount(SystemMessage("Usage: /skills show <name>"))
            return
        body = skill_registry.load_body(name)
        if body is None:
            conversation.mount(SystemMessage(f"Unknown skill: {name!r}"))
        else:
            conversation.mount(SystemMessage(f"[bold]Skill: {name}[/]\n\n{_escape(body)}"))
        return

    if sub in {"enable", "disable"} and name:
        skill = skill_registry.get(name)
        if skill is None:
            conversation.mount(SystemMessage(f"Unknown skill: {name!r}"))
            return
        if sub == "disable":
            changed = skill_registry.disable(name)
        else:
            changed = skill_registry.enable(name)

        if not changed:
            conversation.mount(SystemMessage(f"Skill {name!r} is already {sub}d."))
            return

        # Persist to user config
        try:
            from natshell.config import save_skills_disabled

            save_skills_disabled(sorted(skill_registry._disabled))
            conversation.mount(SystemMessage(
                f"Skill {name!r} {sub}d and saved to config."
            ))
        except Exception as exc:
            conversation.mount(SystemMessage(f"Skill {name!r} {sub}d (config save failed: {exc})."))
        return

    conversation.mount(SystemMessage(
        "Usage: /skills | /skills show <name> | /skills enable <name> | /skills disable <name>"
    ))


def handle_undo(conversation: ScrollableContainer) -> None:
    """Undo the last file edit or write by restoring from backup."""
    from natshell.backup import get_backup_manager

    success, message = get_backup_manager().undo_last()
    conversation.mount(SystemMessage(message))


def handle_sandbox(
    agent: AgentLoop,
    conversation: ScrollableContainer,
    args: str = "",
) -> None:
    """Handle ``/sandbox`` subcommands to inspect or toggle OS sandboxing at runtime."""
    from dataclasses import replace

    from natshell.safety.sandbox import (
        VALID_SANDBOX_BACKENDS,
        SandboxConfig,
        detect_sandbox_backend,
    )

    cfg: SandboxConfig = agent.tool_context.sandbox_config or SandboxConfig()
    tokens = args.strip().lower().split()
    sub = tokens[0] if tokens else "status"

    def _status_text(c: SandboxConfig) -> str:
        detected = detect_sandbox_backend() or "none detected"
        paths = ", ".join(c.writable_paths) if c.writable_paths else "(workspace + /tmp)"
        return (
            f"[bold]OS Sandbox[/]\n"
            f"  Backend:        [bold cyan]{c.backend}[/] (host available: {detected})\n"
            f"  Network:        {'allowed' if c.allow_network else 'blocked'}\n"
            f"  Strict:         {'yes' if c.strict else 'no'}\n"
            f"  Writable paths: {_escape(paths)}"
        )

    if sub == "status":
        conversation.mount(SystemMessage(_status_text(cfg)))
        return

    if sub == "off":
        if cfg.backend != "off":
            agent.tool_context._prev_sandbox_backend = cfg.backend  # type: ignore[attr-defined]
        new_cfg = replace(cfg, backend="off")
        agent.tool_context.sandbox_config = new_cfg
        conversation.mount(
            SystemMessage(
                "OS sandbox [bold yellow]disabled[/] for this session. "
                "Use [bold cyan]/sandbox on[/] to re-enable."
            )
        )
        return

    if sub == "on":
        prev = getattr(agent.tool_context, "_prev_sandbox_backend", None)
        target = prev if prev and prev != "off" else "auto"
        new_cfg = replace(cfg, backend=target)
        agent.tool_context.sandbox_config = new_cfg
        conversation.mount(
            SystemMessage(
                f"OS sandbox [bold green]enabled[/] (backend: [bold cyan]{target}[/])."
            )
        )
        return

    if sub in VALID_SANDBOX_BACKENDS:
        if sub != "off":
            agent.tool_context._prev_sandbox_backend = sub  # type: ignore[attr-defined]
        new_cfg = replace(cfg, backend=sub)
        agent.tool_context.sandbox_config = new_cfg
        conversation.mount(
            SystemMessage(f"OS sandbox backend set to [bold cyan]{sub}[/] for this session.")
        )
        return

    if sub == "net" and len(tokens) >= 2 and tokens[1] in ("on", "off"):
        allow = tokens[1] == "on"
        new_cfg = replace(cfg, allow_network=allow)
        agent.tool_context.sandbox_config = new_cfg
        state = "allowed" if allow else "blocked"
        conversation.mount(
            SystemMessage(f"OS sandbox network access [bold cyan]{state}[/] for this session.")
        )
        return

    conversation.mount(
        SystemMessage(
            "Usage: /sandbox [status|on|off|auto|bwrap|seatbelt|net on|net off]"
        )
    )
