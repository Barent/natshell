"""OS-level command sandboxing — bubblewrap (Linux) and Seatbelt (macOS).

Provides opt-in kernel-enforced filesystem and network isolation for
``execute_shell`` (both blocking and streaming paths).  When enabled:

* **Linux (`bwrap`)**: bind-mounts the host root read-only, exposes ``/dev``
  and ``/proc``, and grants write access only to the current workspace
  directory, ``/tmp``, and any configured ``writable_paths``.  Drops network
  access via ``--unshare-net`` unless ``allow_network = true``.
* **macOS (`seatbelt`)**: wraps execution with ``sandbox-exec -p <profile>``
  allowing reads broadly (for system binaries/libs) while restricting writes
  to the current workspace, ``/tmp``, ``/private/tmp``, and configured
  ``writable_paths``.

Configured via ``[safety] sandbox = "off" | "auto" | "bwrap" | "seatbelt"``
or the ``[safety.sandbox]`` table in ``config.toml``.
"""

from __future__ import annotations

import logging
import os
import shutil
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from natshell.platform import is_linux, is_macos

logger = logging.getLogger(__name__)

VALID_SANDBOX_BACKENDS = frozenset({"off", "auto", "bwrap", "seatbelt"})

_unsandboxed_var: ContextVar[bool] = ContextVar("natshell_unsandboxed", default=False)

_SANDBOX_ERROR_PATTERNS = (
    "read-only file system",
    "operation not permitted",
    "nosuid",
    "no new privs",
    "network is unreachable",
    "temporary failure in name resolution",
    "could not resolve host",
)


def is_unsandboxed() -> bool:
    """Return True when the current task is inside an ``unsandboxed()`` scope."""
    return _unsandboxed_var.get()


@contextmanager
def unsandboxed() -> Iterator[None]:
    """Temporarily bypass OS sandboxing for an explicitly approved command."""
    token = _unsandboxed_var.set(True)
    try:
        yield
    finally:
        _unsandboxed_var.reset(token)


def is_sandbox_active(config: SandboxConfig | None) -> bool:
    """Return True if *config* enables sandboxing and it is not currently bypassed."""
    if is_unsandboxed() or config is None or config.backend == "off":
        return False
    return True


def is_sandbox_permission_error(exit_code: int, stderr: str) -> bool:
    """Heuristic check for shell failures caused by OS sandbox restrictions."""
    if exit_code == 0 or not stderr:
        return False
    lower = stderr.lower()
    return any(pat in lower for pat in _SANDBOX_ERROR_PATTERNS)


@dataclass
class SandboxConfig:
    """Configuration for OS-level shell sandboxing."""

    backend: str = "off"  # "off" | "auto" | "bwrap" | "seatbelt"
    writable_paths: list[str] = field(default_factory=list)
    allow_network: bool = False
    strict: bool = False  # If True, error instead of falling back when unavailable


def detect_sandbox_backend() -> str | None:
    """Return the available OS sandbox backend for this platform, or None."""
    if is_linux() and shutil.which("bwrap"):
        return "bwrap"
    if is_macos() and shutil.which("sandbox-exec"):
        return "seatbelt"
    return None


def _sbpl_escape(path: str) -> str:
    """Escape a filesystem path for an SBPL string literal."""
    return path.replace("\\", "\\\\").replace('"', '\\"')


def _build_bwrap_argv(
    argv: list[str],
    cwd: str,
    config: SandboxConfig,
) -> list[str]:
    """Wrap *argv* in a bubblewrap (bwrap) invocation."""
    resolved_cwd = str(Path(cwd).resolve())
    cmd: list[str] = [
        "bwrap",
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        "--proc", "/proc",
        "--bind", "/tmp", "/tmp",
        "--bind", resolved_cwd, resolved_cwd,
        "--chdir", resolved_cwd,
        "--die-with-parent",
    ]
    for extra in config.writable_paths:
        expanded = str(Path(extra).expanduser().resolve())
        if os.path.exists(expanded):
            cmd.extend(["--bind", expanded, expanded])
    if not config.allow_network:
        cmd.append("--unshare-net")
    cmd.append("--")
    cmd.extend(argv)
    return cmd


def _build_seatbelt_profile(cwd: str, config: SandboxConfig) -> str:
    """Build a macOS Seatbelt (SBPL) profile scoped to *cwd* + writable_paths."""
    resolved_cwd = str(Path(cwd).resolve())
    write_paths = [resolved_cwd, "/tmp", "/private/tmp", "/dev/null"]
    for extra in config.writable_paths:
        write_paths.append(str(Path(extra).expanduser().resolve()))

    write_clauses = " ".join(
        f'(subpath "{_sbpl_escape(p)}")' for p in write_paths
    )
    net_clause = "(allow network*)" if config.allow_network else "(deny network*)"
    return (
        "(version 1) "
        "(deny default) "
        "(allow process*) "
        "(allow sysctl-read) "
        "(allow mach-lookup) "
        "(allow file-read*) "
        f"(allow file-write* {write_clauses}) "
        f"{net_clause}"
    )


def _build_seatbelt_argv(
    argv: list[str],
    cwd: str,
    config: SandboxConfig,
) -> list[str]:
    """Wrap *argv* in a macOS ``sandbox-exec`` invocation."""
    profile = _build_seatbelt_profile(cwd, config)
    return ["sandbox-exec", "-p", profile, *argv]


def wrap_command(
    argv: list[str],
    cwd: str,
    config: SandboxConfig | None,
) -> tuple[list[str], str | None]:
    """Wrap *argv* with the configured OS sandbox.

    Returns ``(wrapped_argv, error_message)``.  When ``error_message`` is not
    ``None`` (only possible when ``config.strict`` is True and the backend is
    unavailable), the caller must refuse execution and return the error.
    """
    if is_unsandboxed() or config is None or config.backend == "off":
        return argv, None

    backend = config.backend
    if backend == "auto":
        detected = detect_sandbox_backend()
        if detected is None:
            msg = (
                "OS sandbox requested (auto) but neither 'bwrap' (Linux) nor "
                "'sandbox-exec' (macOS) is available on PATH."
            )
            if config.strict:
                return argv, msg
            logger.warning("%s Running unsandboxed.", msg)
            return argv, None
        backend = detected

    if backend == "bwrap":
        if not shutil.which("bwrap"):
            msg = "OS sandbox backend 'bwrap' is not installed or not on PATH."
            if config.strict:
                return argv, msg
            logger.warning("%s Running unsandboxed.", msg)
            return argv, None
        return _build_bwrap_argv(argv, cwd, config), None

    if backend == "seatbelt":
        if not shutil.which("sandbox-exec"):
            msg = "OS sandbox backend 'sandbox-exec' is not available on this host."
            if config.strict:
                return argv, msg
            logger.warning("%s Running unsandboxed.", msg)
            return argv, None
        return _build_seatbelt_argv(argv, cwd, config), None

    msg = f"Unknown sandbox backend: {backend!r}"
    if config.strict:
        return argv, msg
    logger.warning("%s Running unsandboxed.", msg)
    return argv, None

